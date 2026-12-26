"""Scene container managing dynamic camera splits, artifacts, and Gaussian model persistence."""

import json
import math
import os
import random
import shutil

import numpy as np

from scene.dataset_readers import sceneLoadTypeCallbacks
from scene.packed_state import (
    invalidate_stale_csa_artifacts,
    invalidate_stale_packed,
    packed_load_override,
    should_load_packed,
)
from utils import camera_utils

__all__ = [
    "GaussianModel",
    "Scene",
    "invalidate_stale_csa_artifacts",
    "invalidate_stale_packed",
    "packed_load_override",
    "should_load_packed",
]


def __getattr__(name):
    # Lazy re-export avoids importing GaussianModel for pure data/cache tools.
    if name == "GaussianModel":
        from scene.gaussian_model import GaussianModel

        globals()["GaussianModel"] = GaussianModel
        return GaussianModel
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _latest_iteration(point_cloud_root):
    """Return the highest integer suffix after '_' among directories in point_cloud_root."""
    if not os.path.isdir(point_cloud_root):
        raise FileNotFoundError(f"point_cloud directory not found: {point_cloud_root}")
    found = []
    for entry in os.listdir(point_cloud_root):
        full = os.path.join(point_cloud_root, entry)
        if not os.path.isdir(full):
            continue
        _, sep, tail = entry.rpartition("_")
        if sep and tail.isascii() and tail.isdigit():
            found.append(int(tail))
    if not found:
        raise FileNotFoundError(f"no saved iteration directories found under {point_cloud_root}")
    return max(found)


def _resolve_load_iteration(model_path, load_iteration):
    """Resolve an explicit or latest (-1) checkpoint iteration, or return None for a fresh run."""
    if not load_iteration:
        return None
    if load_iteration == -1:
        return _latest_iteration(os.path.join(model_path, "point_cloud"))
    return int(load_iteration)


def _write_cameras_json(out_path, cam_infos):
    """Serialize unshuffled test-then-train camera metadata into cameras.json."""
    pose_cache = {}
    records = []
    for idx, cam in enumerate(cam_infos):
        key = (cam.R.tobytes(), cam.T.tobytes())
        cached = pose_cache.get(key)
        if cached is None:
            w2c = np.eye(4, dtype=np.float64)
            w2c[:3, :3] = np.transpose(cam.R)
            w2c[:3, 3] = cam.T
            c2w = np.linalg.inv(w2c)
            cached = (
                [float(v) for v in c2w[:3, 3]],
                [[float(v) for v in row] for row in c2w[:3, :3]],
            )
            pose_cache[key] = cached
        position, rotation = cached
        fy = float(cam.height / (2.0 * math.tan(0.5 * cam.fov_y)))
        fx = float(cam.width / (2.0 * math.tan(0.5 * cam.fov_x)))
        records.append(
            {
                "id": idx,
                "img_name": cam.image_name,
                "width": int(cam.width),
                "height": int(cam.height),
                "position": position,
                "rotation": rotation,
                "fy": fy,
                "fx": fx,
            }
        )
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(records, fh)


class Scene:
    """Dynamic scene loader, camera split manager, and model checkpoint coordinator."""

    def __init__(
        self,
        args,
        gaussians,
        load_iteration=None,
        shuffle=True,
        resolution_scales=(1.0,),
        skip_train_cameras=False,
    ):
        self.model_path = args.model_path
        self.gaussians = gaussians
        self.loaded_iter = _resolve_load_iteration(self.model_path, load_iteration)
        self._camera_splits = {"train": {}, "test": {}}
        if self.loaded_iter is not None:
            print(f"Loading trained model at iteration {self.loaded_iter}")

        transforms_train = os.path.join(args.source_path, "transforms_train.json")
        if not os.path.exists(transforms_train):
            raise FileNotFoundError(
                f"missing {transforms_train}: dynamic transforms_train.json scenes are required; "
                "static COLMAP scenes are unsupported"
            )

        print(f"Detected dynamic scene at {args.source_path}")
        scene_info = sceneLoadTypeCallbacks["Blender"](
            args.source_path,
            args.white_background,
            "",
            args.eval,
            num_pts=int(getattr(args, "num_random_pts", 100000)),
            num_frames=int(getattr(args, "num_frames", -1)),
        )

        if not self.loaded_iter:
            os.makedirs(self.model_path, exist_ok=True)
            shutil.copyfile(scene_info.cloud_file, os.path.join(self.model_path, "input.ply"))
            unshuffled = [*scene_info.test_cameras, *scene_info.train_cameras]
            _write_cameras_json(os.path.join(self.model_path, "cameras.json"), unshuffled)

        if shuffle:
            random.shuffle(scene_info.train_cameras)
            random.shuffle(scene_info.test_cameras)

        self.cameras_extent = float(scene_info.scene_bounds["radius"])
        extent_override = float(getattr(args, "scene_extent", -1.0))
        if extent_override > 0.0:
            print(f"[scene] extent override {self.cameras_extent:.3f} -> {extent_override:.3f}")
            self.cameras_extent = extent_override

        for scale in resolution_scales:
            if skip_train_cameras:
                train_split = []
            else:
                print(f"Loading training cameras (scale {scale})")
                train_split = camera_utils.cameraList_from_camInfos(
                    scene_info.train_cameras, scale, args, scene_info.is_nerf_synthetic, False
                )
            self._camera_splits["train"][scale] = train_split
            print(f"Loading test cameras (scale {scale})")
            self._camera_splits["test"][scale] = camera_utils.cameraList_from_camInfos(
                scene_info.test_cameras, scale, args, scene_info.is_nerf_synthetic, True
            )

        if self.loaded_iter:
            pc_dir = os.path.join(self.model_path, "point_cloud", f"iteration_{self.loaded_iter}")
            cps_path = os.path.join(pc_dir, "cps_model.npz")
            packed_path = cps_path if os.path.exists(cps_path) else os.path.join(pc_dir, "packed_model.npz")
            if os.path.exists(packed_path) and should_load_packed(pc_dir):
                print(f"Loading packed mixed-order model at {packed_path}")
                self.gaussians.load_packed(packed_path)
            else:
                self.gaussians.load_ply(os.path.join(pc_dir, "point_cloud.ply"))
        else:
            self.gaussians.create_from_pcd(
                scene_info.initial_cloud, scene_info.train_cameras, self.cameras_extent
            )

    def save(self, iteration):
        """Write point_cloud.ply for the given iteration and drop superseded CSA/packed artifacts."""
        pc_dir = os.path.join(self.model_path, "point_cloud", f"iteration_{iteration}")
        self.gaussians.save_ply(os.path.join(pc_dir, "point_cloud.ply"))
        invalidate_stale_csa_artifacts(pc_dir, self.gaussians.csa_levels is not None)

    def getTrainCameras(self, scale=1.0):
        return self._camera_splits["train"][scale]

    def getTestCameras(self, scale=1.0):
        return self._camera_splits["test"][scale]
