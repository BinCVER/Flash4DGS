"""N3DV (Neural 3D Video) -> Blender+time transforms, standalone.

Distills the pose logic of RT-4DGS scripts/n3v2blender.py (LLFF
poses_bounds -> NGP-convention c2w, recentering, 4/avglen rescale,
cam00 = test) without its COLMAP dense-initialization tail, which needs
a COLMAP binary we do not have; the training pipeline initializes from
random points exactly as it does for D-NeRF.

Usage: python scripts/n3v_to_transforms.py data/N3V/cook_spinach
Expects <path>/poses_bounds.npy and <path>/images/cam??_%04d.png.
"""
import argparse
import glob
import json
import os

import numpy as np


def rotmat(a, b):
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v = np.cross(a, b)
    c = np.dot(a, b)
    s = np.linalg.norm(v)
    kmat = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + kmat + kmat.dot(kmat) * ((1 - c) / (s ** 2 + 1e-10))


def closest_point_2_lines(oa, da, ob, db):
    da = da / np.linalg.norm(da)
    db = db / np.linalg.norm(db)
    c = np.cross(da, db)
    denom = np.linalg.norm(c) ** 2
    t = ob - oa
    ta = np.linalg.det([t, db, c]) / (denom + 1e-10)
    tb = np.linalg.det([t, da, c]) / (denom + 1e-10)
    if ta > 0:
        ta = 0
    if tb > 0:
        tb = 0
    return (oa + ta * da + ob + tb * db) * 0.5, denom


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("path")
    parser.add_argument("--fps", type=float, default=30.0)
    args = parser.parse_args()

    images = sorted(
        os.path.relpath(p, args.path).replace("\\", "/")
        for p in glob.glob(os.path.join(args.path, "images", "cam*_*.png")))
    cams = sorted(set(os.path.basename(im)[:5] for im in images))

    poses_bounds = np.load(os.path.join(args.path, "poses_bounds.npy"))
    N = poses_bounds.shape[0]
    assert N == len(cams), (N, len(cams))
    print(f"[INFO] {len(images)} images, {N} cameras")

    poses = poses_bounds[:, :15].reshape(-1, 3, 5)
    H, W, fl = poses[0, :, -1]

    # LLFF [down right back] -> [right up back] etc., as in n3v2blender.
    poses = np.concatenate(
        [poses[..., 1:2], poses[..., 0:1], -poses[..., 2:3], poses[..., 3:4]], -1)
    last_row = np.tile(np.array([0, 0, 0, 1]), (len(poses), 1, 1))
    poses = np.concatenate([poses, last_row], axis=1)
    poses[:, 0:3, 1] *= -1
    poses[:, 0:3, 2] *= -1
    poses = poses[:, [1, 0, 2, 3], :]
    poses[:, 2, :] *= -1

    up = poses[:, 0:3, 1].sum(0)
    up = up / np.linalg.norm(up)
    R = np.pad(rotmat(up, [0, 0, 1]), [0, 1])
    R[-1, -1] = 1
    poses = R @ poses

    totw, totp = 0.0, np.zeros(3)
    for i in range(N):
        mf = poses[i, :3, :]
        for j in range(i + 1, N):
            mg = poses[j, :3, :]
            p, w = closest_point_2_lines(mf[:, 3], mf[:, 2], mg[:, 3], mg[:, 2])
            if w > 0.01:
                totp += p * w
                totw += w
    totp /= totw
    poses[:, :3, 3] -= totp
    avglen = np.linalg.norm(poses[:, :3, 3], axis=-1).mean()
    poses[:, :3, 3] *= 4.0 / avglen
    print(f"[INFO] H={H} W={W} fl={fl}, avg radius {avglen:.3f}")

    train_frames, test_frames = [], []
    for i, cam in enumerate(cams):
        frames = [{
            "file_path": im.rsplit(".", 1)[0],
            "transform_matrix": poses[i].tolist(),
            "time": int(os.path.basename(im).rsplit(".", 1)[0][-4:]) / args.fps,
        } for im in images if os.path.basename(im).startswith(cam)]
        (test_frames if i == 0 else train_frames).extend(frames)

    base = {"w": W, "h": H, "fl_x": fl, "fl_y": fl,
            "cx": W // 2, "cy": H // 2}
    for split, frames in (("train", train_frames), ("test", test_frames)):
        out = dict(base, frames=frames)
        out_path = os.path.join(args.path, f"transforms_{split}.json")
        with open(out_path, "w") as f:
            json.dump(out, f, indent=1)
        print(f"[INFO] wrote {out_path} ({len(frames)} frames)")


if __name__ == "__main__":
    main()
