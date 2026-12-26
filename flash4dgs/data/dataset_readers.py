"""Dynamic scene JSON reader, initial point cloud loading/generation, and scene normalization."""

import json
import math
import os
from typing import NamedTuple, Optional

import numpy as np
from PIL import Image

from flash4dgs.utils.graphics_utils import BasicPointCloud, focal2fov, getWorld2View2
from flash4dgs.utils.ply_io import read_ply, write_ply
from flash4dgs.model.sh_utils import C0


class _ViewMeta(NamedTuple):
    """Metadata for a single view loaded from transforms_{train,test}.json."""

    uid: int
    R: np.ndarray
    T: np.ndarray
    fov_x: float
    fov_y: float
    image_path: str
    image_name: str
    width: int
    height: int
    is_test: bool
    time: float
    cx: Optional[float]
    cy: Optional[float]


class _SceneData(NamedTuple):
    """Parsed dynamic scene splits, initial point cloud, and camera normalization."""

    train_cameras: list
    test_cameras: list
    is_nerf_synthetic: bool
    initial_cloud: BasicPointCloud
    cloud_file: str
    scene_bounds: dict


def _read_transforms_json(scene_root, filename, extension, is_test):
    """Parse one transforms_*.json file into a list of _ViewMeta records without decoding pixels."""
    json_path = os.path.join(scene_root, filename)
    try:
        with open(json_path, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
    except OSError as exc:
        raise OSError(f"cannot read transforms file {json_path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"malformed JSON in {json_path}: {exc}") from exc

    if not isinstance(payload, dict):
        raise ValueError(f"{json_path}: top-level JSON value must be an object")

    if payload.get("camera_angle_x") is not None:
        file_fov_x = float(payload["camera_angle_x"])
    elif payload.get("w") is not None and payload.get("fl_x") is not None:
        file_fov_x = focal2fov(float(payload["fl_x"]), float(payload["w"]))
    else:
        raise ValueError(f"{json_path}: expected 'camera_angle_x' or both 'w' and 'fl_x'")

    default_cx = None if payload.get("cx") is None else float(payload["cx"])
    default_cy = None if payload.get("cy") is None else float(payload["cy"])

    frames = payload.get("frames")
    if not isinstance(frames, list):
        raise ValueError(f"{json_path}: missing or invalid 'frames' list")

    pose_cache = {}
    views = []
    for idx, frame in enumerate(frames):
        if not isinstance(frame, dict) or "file_path" not in frame or "transform_matrix" not in frame:
            raise ValueError(f"{json_path}: frame {idx} must define 'file_path' and 'transform_matrix'")

        image_path = os.path.normpath(os.path.join(scene_root, str(frame["file_path"]) + extension))
        image_name = os.path.splitext(os.path.basename(image_path))[0]
        try:
            with Image.open(image_path) as im:
                width, height = im.size
        except Exception as exc:
            raise RuntimeError(f"cannot read image header {image_path}: {exc}") from exc

        raw_mat = frame["transform_matrix"]
        try:
            mat_key = tuple(float(v) for row in raw_mat for v in row)
        except TypeError as exc:
            raise ValueError(f"{json_path}: frame {idx} has malformed transform_matrix") from exc

        pose = pose_cache.get(mat_key)
        if pose is None:
            c2w = np.asarray(raw_mat, dtype=np.float64)
            if c2w.shape != (4, 4):
                raise ValueError(
                    f"{json_path}: frame {idx} transform_matrix has shape {c2w.shape}, expected (4, 4)"
                )
            c2w = c2w.copy()
            # OpenGL/Blender camera axes (+Y up, +Z back) -> COLMAP axes (+Y down, +Z forward).
            c2w[:3, 1:3] *= -1.0
            w2c = np.linalg.inv(c2w)
            rot_t = np.ascontiguousarray(w2c[:3, :3].T)
            trans = np.ascontiguousarray(w2c[:3, 3])
            pose = (rot_t, trans)
            pose_cache[mat_key] = pose
        rot_t, trans = pose

        if frame.get("fl_x") is not None:
            fl_x = float(frame["fl_x"])
            fl_y = float(frame["fl_y"]) if frame.get("fl_y") is not None else fl_x
            fov_x = focal2fov(fl_x, width)
            fov_y = focal2fov(fl_y, height)
        else:
            fov_x = file_fov_x
            focal_px = width / (2.0 * math.tan(0.5 * fov_x))
            fov_y = focal2fov(focal_px, height)

        cx = default_cx if frame.get("cx") is None else float(frame["cx"])
        cy = default_cy if frame.get("cy") is None else float(frame["cy"])
        timestamp = float(frame.get("time", 0.0))

        views.append(
            _ViewMeta(
                uid=idx,
                R=rot_t,
                T=trans,
                fov_x=fov_x,
                fov_y=fov_y,
                image_path=image_path,
                image_name=image_name,
                width=int(width),
                height=int(height),
                is_test=is_test,
                time=timestamp,
                cx=cx,
                cy=cy,
            )
        )
    return views


def _filter_by_frame_limit(views, num_frames):
    """Keep views whose '<camera>_<frame>' integer suffix is strictly less than num_frames."""
    kept = []
    for view in views:
        prefix, sep, suffix = view.image_name.rpartition("_")
        if not sep or not prefix or not suffix or not (suffix.isascii() and suffix.isdigit()):
            raise ValueError(
                f"--num_frames needs '<camera>_<frame>' image names; "
                f"got '{view.image_name}'. This scene is not frame-indexed."
            )
        if int(suffix) < num_frames:
            kept.append(view)
    return kept


def _compute_normalization(train_views, scene_root):
    """Compute camera-center mean translation and 1.1x max radius across training views."""
    if not train_views:
        raise ValueError(f"{scene_root}: no training cameras available to compute scene radius")
    center_cache = {}
    centers = []
    for view in train_views:
        key = (view.R.tobytes(), view.T.tobytes())
        center = center_cache.get(key)
        if center is None:
            w2v = getWorld2View2(view.R, view.T)
            center = np.linalg.inv(w2v)[:3, 3]
            center_cache[key] = center
        centers.append(center)
    stacked = np.stack(centers, axis=0)
    mean_center = stacked.mean(axis=0)
    max_dist = float(np.max(np.linalg.norm(stacked - mean_center, axis=1)))
    return {"translate": -mean_center, "radius": 1.1 * max_dist}


def readNerfSyntheticInfo(
    path,
    white_background,
    depths="",
    eval=True,
    extension=".png",
    num_pts=100000,
    num_frames=-1,
):
    """Load dynamic transforms_{train,test}.json scene metadata, normalization, and points3d.ply."""
    if depths:
        raise ValueError(f"depth maps are not supported (got depths={depths!r})")

    print(f"Reading training transforms from {os.path.join(path, 'transforms_train.json')}")
    train_views = _read_transforms_json(path, "transforms_train.json", extension, is_test=False)
    print(f"Reading test transforms from {os.path.join(path, 'transforms_test.json')}")
    test_views = _read_transforms_json(path, "transforms_test.json", extension, is_test=True)

    if num_frames > 0:
        train_views = _filter_by_frame_limit(train_views, int(num_frames))
        test_views = _filter_by_frame_limit(test_views, int(num_frames))
        print(
            f"Kept frames 0..{int(num_frames) - 1}: "
            f"{len(train_views)} train, {len(test_views)} test cameras"
        )

    max_time = max((v.time for v in (*train_views, *test_views)), default=0.0)
    if max_time > 0.0:
        train_views = [v._replace(time=v.time / max_time) for v in train_views]
        test_views = [v._replace(time=v.time / max_time) for v in test_views]

    if not eval:
        train_views.extend(test_views)
        test_views = []

    nerf_normalization = _compute_normalization(train_views, path)

    ply_path = os.path.join(path, "points3d.ply")
    if not os.path.exists(ply_path):
        count = int(num_pts)
        print(f"Generating random point cloud ({count} points) at {ply_path}")
        # Preserve exact two-block legacy NumPy RNG draw sequence for seed parity.
        xyz = np.random.random((count, 3)) * 2.6 - 1.3
        sh_offsets = np.random.random((count, 3)) / 255.0
        rgb_u8 = ((sh_offsets * C0 + 0.5) * 255.0).astype(np.uint8)
        xyz_f32 = xyz.astype(np.float32)
        normals_f32 = np.zeros((count, 3), dtype=np.float32)
        write_ply(
            ply_path,
            (
                ("x", xyz_f32[:, 0]),
                ("y", xyz_f32[:, 1]),
                ("z", xyz_f32[:, 2]),
                ("nx", normals_f32[:, 0]),
                ("ny", normals_f32[:, 1]),
                ("nz", normals_f32[:, 2]),
                ("red", rgb_u8[:, 0]),
                ("green", rgb_u8[:, 1]),
                ("blue", rgb_u8[:, 2]),
            ),
        )

    ply = read_ply(ply_path)
    try:
        points = np.stack((ply["x"], ply["y"], ply["z"]), axis=1).astype(np.float32)
        colors = np.stack((ply["red"], ply["green"], ply["blue"]), axis=1).astype(np.float64) / 255.0
        normals = np.stack((ply["nx"], ply["ny"], ply["nz"]), axis=1).astype(np.float32)
    except KeyError as exc:
        raise ValueError(f"{ply_path}: missing required point cloud property {exc}") from exc

    pcd = BasicPointCloud(points=points, colors=colors, normals=normals)
    return _SceneData(
        train_cameras=train_views,
        test_cameras=test_views,
        is_nerf_synthetic=True,
        initial_cloud=pcd,
        cloud_file=ply_path,
        scene_bounds=nerf_normalization,
    )


sceneLoadTypeCallbacks = {"Blender": readNerfSyntheticInfo}
