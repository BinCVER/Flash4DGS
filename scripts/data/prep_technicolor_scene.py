"""Technicolor light-field video -> this repo's N3DV-style layout.

Protocol of Spacetime Gaussians (Li et al., CVPR 2024) and Ex4DGS: the 4x4 rig
(16 cameras, 2048 x 1088, already undistorted by the dataset), 50 frames per
model, camera 10 held out, full resolution.  The raw folder holds
``<Scene>_undist_<frame:05d>_<cam:02d>.png`` and ``cameras_parameters.txt``
(one row per camera: fx cx cy ? ? qw qx qy qz tx ty tz, world->camera in
COLMAP's convention, as read by STG's pre_technicolor.py).  Because every
camera has its own intrinsics and our layout carries one pinhole model, all
views are resampled to the common target K = median focal, centred principal
point (an exact operation for a pure change of intrinsics).

Output: data/technicolor/<Scene>/{images/cam??_%04d.png, transforms_{train,test}.json}
Then: python scripts/data/n3v_colmap_init.py data/technicolor/<Scene> [--dense]

Usage: python scripts/data/prep_technicolor_scene.py <raw_scene_dir> [--out data/technicolor/<Scene>] [--frames 50]
"""
import argparse
import csv
import glob
import json
import os
import re
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from n3v_to_transforms import closest_point_2_lines, rotmat  # noqa: E402


def qvec2rotmat(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * z * w, 2 * x * z + 2 * y * w],
        [2 * x * y + 2 * z * w, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * x * w],
        [2 * x * z - 2 * y * w, 2 * y * z + 2 * x * w, 1 - 2 * x * x - 2 * y * y]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raw")
    ap.add_argument("--out", default=None)
    ap.add_argument("--frames", type=int, default=50)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--test-cam", type=int, default=10)
    ap.add_argument("--start", type=int, default=None,
                    help="first frame index (default: the Spacetime Gaussians range of the "
                         "scene, else the first frame present)")
    a = ap.parse_args()
    raw = a.raw.rstrip("/\\")
    scene = os.path.basename(raw)
    out = a.out or os.path.join("data", "technicolor", scene)
    os.makedirs(os.path.join(out, "images"), exist_ok=True)

    cams = []
    with open(os.path.join(raw, "cameras_parameters.txt")) as f:
        for i, row in enumerate(csv.reader(f, delimiter=" ")):
            if i == 0:
                continue
            row = [float(c) for c in row if c.strip() != ""]
            # user guide: f cu cv ar sk qw qx qy qz tx ty tz; K = [[f, sk, cu], [0, ar*f, cv], [0, 0, 1]]
            cams.append(dict(fx=row[0], fy=row[0] * row[3], sk=row[4], cx=row[1], cy=row[2],
                             q=row[5:9], t=row[9:12]))
    n_cam = len(cams)
    files = sorted(glob.glob(os.path.join(raw, f"{scene}_undist_*_*.png")))
    frames = sorted({int(re.search(r"_undist_(\d+)_", f).group(1)) for f in files})
    # Spacetime Gaussians (script/pre_technicolor.py) per-scene 50-frame windows
    STG_START = {"Birthday": 151, "Fabien": 51, "Painter": 100, "Theater": 51,
                 "Train": 151, "Trains": 151}
    start = a.start if a.start is not None else STG_START.get(scene, frames[0])
    frames = [f for f in frames if f >= start][:a.frames]
    assert len(frames) == a.frames, f"only {len(frames)} frames from {start} in {raw}"
    print(f"[prep] {scene}: {n_cam} cameras, frames {frames[0]}..{frames[-1]} -> 0..{a.frames - 1}, test cam{a.test_cam:02d}")

    probe = cv2.imread(files[0])
    H, W = probe.shape[:2]
    f_t = float(np.median([c["fx"] for c in cams]))
    Kt = np.array([[f_t, 0, W / 2.0], [0, f_t, H / 2.0], [0, 0, 1.0]])
    # test camera first (cam00 = held out), the others in rig order
    order = [a.test_cam] + [i for i in range(n_cam) if i != a.test_cam]
    poses = []
    for new_idx, ci in enumerate(order):
        c = cams[ci]
        Kc = np.array([[c["fx"], c["sk"], c["cx"]], [0, c["fy"], c["cy"]], [0, 0, 1.0]])
        Hm = Kt @ np.linalg.inv(Kc)                      # pure intrinsic change
        for k, fr in enumerate(frames):
            dst = os.path.join(out, "images", f"cam{new_idx:02d}_{k:04d}.png")
            if os.path.exists(dst):
                continue
            src = os.path.join(raw, f"{scene}_undist_{fr:05d}_{ci:02d}.png")
            img = cv2.imread(src)
            if img is None:
                # a frame the archive itself delivers truncated is left out of the split
                print(f"[prep] WARNING unreadable {src}: frame {k} of cam{new_idx:02d} skipped")
                continue
            warped = cv2.warpPerspective(img, Hm, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            cv2.imwrite(dst, warped)
        n_written = len(glob.glob(os.path.join(out, "images", f"cam{new_idx:02d}_*.png")))
        print(f"[prep] cam{ci:02d} -> cam{new_idx:02d}: {n_written} frames")
        R = qvec2rotmat(c["q"]); t = np.array(c["t"])
        w2c = np.eye(4); w2c[:3, :3] = R; w2c[:3, 3] = t
        c2w = np.linalg.inv(w2c)
        c2w[0:3, 2] *= -1; c2w[0:3, 1] *= -1; c2w = c2w[[1, 0, 2, 3], :]; c2w[2, :] *= -1
        poses.append(c2w)
    P = np.stack(poses)
    up = P[:, 0:3, 1].sum(0); up /= np.linalg.norm(up)
    Rup = np.pad(rotmat(up, [0, 0, 1]), [0, 1]); Rup[-1, -1] = 1
    P = Rup @ P
    totw, totp = 0.0, np.zeros(3)
    for i in range(len(P)):
        for j in range(i + 1, len(P)):
            p_, w_ = closest_point_2_lines(P[i, :3, 3], P[i, :3, 2], P[j, :3, 3], P[j, :3, 2])
            if w_ > 0.01:
                totp += p_ * w_; totw += w_
    if totw > 0:
        totp /= totw; P[:, :3, 3] -= totp
    else:
        # the 4x4 rig's cameras are parallel within ~2 deg, so no ray pair defines a
        # focus point; the calibration origin (1.3-1.8 m in front of the rig) is the scene
        print("[prep] parallel rig: keeping the calibration origin as the scene centre")
    avglen = np.linalg.norm(P[:, :3, 3], axis=-1).mean(); P[:, :3, 3] *= 4.0 / avglen
    base = {"w": W, "h": H, "fl_x": f_t, "fl_y": f_t, "cx": W // 2, "cy": H // 2}
    tr, te = [], []
    for new_idx in range(len(order)):
        have = sorted(glob.glob(os.path.join(out, "images", f"cam{new_idx:02d}_*.png")))
        fr = [{"file_path": f"images/cam{new_idx:02d}_{k:04d}", "transform_matrix": P[new_idx].tolist(),
               "time": k / a.fps} for k in range(a.frames)
              if os.path.join(out, "images", f"cam{new_idx:02d}_{k:04d}.png") in have]
        (te if new_idx == 0 else tr).extend(fr)
    for split, frames_ in (("train", tr), ("test", te)):
        json.dump(dict(base, frames=frames_), open(os.path.join(out, f"transforms_{split}.json"), "w"), indent=1)
    print(f"[prep] W={W} H={H} fl={f_t:.2f}, avg radius {avglen:.3f}; wrote {len(tr)} train / {len(te)} test frames")
    print("PREP_TECHNICOLOR_DONE", out)


if __name__ == "__main__":
    main()
