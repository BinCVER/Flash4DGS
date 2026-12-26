"""Convert LLFF poses_bounds.npy and N3DV frames into transforms_train.json and transforms_test.json."""

import argparse
import glob
import json
import math
import os

import numpy as np


def rotmat(a, b):
    """Return the (3, 3) float64 rotation matrix mapping 3-vector a onto 3-vector b."""
    u = np.asarray(a, dtype=np.float64)
    w = np.asarray(b, dtype=np.float64)
    u = u / np.linalg.norm(u)
    w = w / np.linalg.norm(w)
    cross = np.cross(u, w)
    dot = float(np.dot(u, w))
    skew = np.array(
        [
            [0.0, -cross[2], cross[1]],
            [cross[2], 0.0, -cross[0]],
            [-cross[1], cross[0], 0.0],
        ],
        dtype=np.float64,
    )
    denom = float(np.dot(cross, cross)) + 1e-10
    return np.eye(3, dtype=np.float64) + skew + (skew @ skew) * ((1.0 - dot) / denom)


def closest_point_2_lines(oa, da, ob, db):
    """Return (midpoint, weight) for the closest point between two backward half-lines."""
    p1 = np.asarray(oa, dtype=np.float64)
    p2 = np.asarray(ob, dtype=np.float64)
    e1 = np.asarray(da, dtype=np.float64)
    e2 = np.asarray(db, dtype=np.float64)
    e1 = e1 / np.linalg.norm(e1)
    e2 = e2 / np.linalg.norm(e2)
    h = np.cross(e1, e2)
    weight = float(np.dot(h, h))
    delta = p2 - p1
    denom = weight + 1e-10
    lam1 = min(0.0, float(np.linalg.det(np.stack((delta, e2, h), axis=0))) / denom)
    lam2 = min(0.0, float(np.linalg.det(np.stack((delta, e1, h), axis=0))) / denom)
    midpoint = 0.5 * (p1 + lam1 * e1 + p2 + lam2 * e2)
    return midpoint, weight


def _main():
    parser = argparse.ArgumentParser(description="Convert N3DV LLFF poses_bounds.npy to transforms JSONs")
    parser.add_argument("path", help="N3DV scene directory containing poses_bounds.npy and images/")
    parser.add_argument("--fps", type=float, default=30.0, help="Frame rate used to convert frame indices to time")
    args = parser.parse_args()

    scene_dir = args.path
    pattern = os.path.join(scene_dir, "images", "cam*_*.png")
    matched = glob.glob(pattern)
    if not matched:
        raise FileNotFoundError(f"no images matching {pattern}")

    rel_paths = sorted(os.path.relpath(p, scene_dir).replace(os.sep, "/") for p in matched)
    by_cam = {}
    for rel in rel_paths:
        cam_id = os.path.basename(rel)[:5]
        by_cam.setdefault(cam_id, []).append(rel)
    cam_ids = sorted(by_cam)

    pb_path = os.path.join(scene_dir, "poses_bounds.npy")
    if not os.path.isfile(pb_path):
        raise FileNotFoundError(f"missing poses_bounds.npy at {pb_path}")
    pb = np.load(pb_path).astype(np.float64)
    if pb.ndim != 2 or pb.shape[1] < 15:
        raise ValueError(f"{pb_path}: expected 2D array with >= 15 columns, got shape {pb.shape}")
    n_cams = int(pb.shape[0])
    if n_cams != len(cam_ids):
        raise ValueError(f"{pb_path}: row count {n_cams} does not match {len(cam_ids)} unique cameras")
    print(f"[INFO] {len(rel_paths)} images, {n_cams} cameras")

    raw_poses = pb[:, :15].reshape(n_cams, 3, 5)
    height = float(raw_poses[0, 0, 4])
    width = float(raw_poses[0, 1, 4])
    focal = float(raw_poses[0, 2, 4])
    cx = float(math.floor(width / 2.0))
    cy = float(math.floor(height / 2.0))

    poses = np.empty((n_cams, 4, 4), dtype=np.float64)
    for i in range(n_cams):
        mat = raw_poses[i, :, :4]
        c2w = np.eye(4, dtype=np.float64)
        c2w[:3, 0] = mat[:, 1]
        c2w[:3, 1] = mat[:, 0]
        c2w[:3, 2] = -mat[:, 2]
        c2w[:3, 3] = mat[:, 3]
        c2w[:3, 1:3] *= -1.0
        c2w = c2w[[1, 0, 2, 3], :]
        c2w[2, :] *= -1.0
        poses[i] = c2w

    up = poses[:, :3, 1].sum(axis=0)
    up = up / np.linalg.norm(up)
    rot_up = np.eye(4, dtype=np.float64)
    rot_up[:3, :3] = rotmat(up, np.array([0.0, 0.0, 1.0], dtype=np.float64))
    poses = rot_up @ poses

    total_weight = 0.0
    total_pos = np.zeros(3, dtype=np.float64)
    for i in range(n_cams):
        for j in range(i + 1, n_cams):
            pt, wt = closest_point_2_lines(
                poses[i, :3, 3],
                poses[i, :3, 2],
                poses[j, :3, 3],
                poses[j, :3, 2],
            )
            if wt > 0.01:
                total_pos += pt * wt
                total_weight += wt
    if total_weight > 0.0:
        poses[:, :3, 3] -= total_pos / total_weight

    avg_radius = float(np.linalg.norm(poses[:, :3, 3], axis=-1).mean())
    if avg_radius > 0.0:
        poses[:, :3, 3] *= 4.0 / avg_radius
    print(f"[INFO] H={height} W={width} fl={focal}, avg radius {avg_radius:.3f}")

    train_frames = []
    test_frames = []
    fps = float(args.fps)
    for cam_idx, cam_id in enumerate(cam_ids):
        mat_list = poses[cam_idx].tolist()
        target = test_frames if cam_idx == 0 else train_frames
        for rel in by_cam[cam_id]:
            file_path = rel[:-4]
            frame_idx = int(os.path.basename(file_path)[-4:])
            target.append(
                {
                    "file_path": file_path,
                    "transform_matrix": mat_list,
                    "time": frame_idx / fps,
                }
            )

    header = {
        "w": width,
        "h": height,
        "fl_x": focal,
        "fl_y": focal,
        "cx": cx,
        "cy": cy,
    }
    for split, frames in (("train", train_frames), ("test", test_frames)):
        out_path = os.path.join(scene_dir, f"transforms_{split}.json")
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump({**header, "frames": frames}, fh, indent=1)
        print(f"[INFO] wrote {out_path} ({len(frames)} frames)")


if __name__ == "__main__":
    _main()
