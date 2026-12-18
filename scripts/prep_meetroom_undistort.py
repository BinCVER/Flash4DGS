"""MeetRoom (StreamRF) -> undistorted N3DV-style layout.

3DGStream reports that undistortion is critical on MeetRoom (13 Azure Kinect
colour cameras, 1280 x 720, 300 frames).  The released assets carry only LLFF
``poses_bounds.npy`` (no distortion model), so per-camera OPENCV intrinsics,
distortion and poses are estimated with COLMAP (pycolmap) on the first frame
of every camera, each camera is rectified to ONE pinhole target (median focal,
centred principal point, optionally zoomed so no blank border remains) so the
layout keeps a single intrinsic as ``data/N3V`` does, and all frames of every
camera are remapped.  cam00 stays the held-out view.

Input : data/meetroom/<scene>/images/camNN_%04d.png   (scripts/meet_prep.sh)
Output: <out>/{images/camNN_%04d.png, transforms_{train,test}.json, calibration.json}
Then  : python scripts/n3v_colmap_init.py <out> --dense

Usage: python scripts/prep_meetroom_undistort.py data/meetroom/<scene> [--out data/meetroom_u/<scene>]
       [--fps 30] [--zoom auto|1.0] [--mask]
"""
import argparse
import glob
import json
import os
import re
import shutil
import sys
import tempfile

import cv2
import numpy as np
import pycolmap

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from n3v_to_transforms import closest_point_2_lines, rotmat  # noqa: E402


def quat_wxyz_to_R(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * z * w, 2 * x * z + 2 * y * w],
        [2 * x * y + 2 * z * w, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * x * w],
        [2 * x * z - 2 * y * w, 2 * y * z + 2 * x * w, 1 - 2 * x * x - 2 * y * y]])


def w2c_of(image):
    """4x4 world->camera of a pycolmap Image across API generations."""
    if hasattr(image, "cam_from_world"):
        cfw = image.cam_from_world
        cfw = cfw() if callable(cfw) else cfw
        if hasattr(cfw, "matrix"):
            M = np.asarray(cfw.matrix(), dtype=np.float64)
        else:
            q = np.asarray(cfw.rotation.quat, dtype=np.float64)  # x, y, z, w
            M = np.hstack([quat_wxyz_to_R([q[3], q[0], q[1], q[2]]),
                           np.asarray(cfw.translation, dtype=np.float64)[:, None]])
    else:
        M = np.hstack([quat_wxyz_to_R(np.asarray(image.qvec, dtype=np.float64)),
                       np.asarray(image.tvec, dtype=np.float64)[:, None]])
    w2c = np.eye(4)
    w2c[:3] = M[:3]
    return w2c


def sfm_first_frame(src_images, names, work):
    """COLMAP SfM with one OPENCV camera per image; returns {name: (params, w2c)}."""
    imgdir = os.path.join(work, "images")
    os.makedirs(imgdir)
    for n in names:
        shutil.copy2(os.path.join(src_images, n), os.path.join(imgdir, n))
    db = os.path.join(work, "db.db")
    reader = pycolmap.ImageReaderOptions()
    reader.camera_model = "OPENCV"
    pycolmap.extract_features(db, imgdir, camera_mode=pycolmap.CameraMode.PER_IMAGE,
                              reader_options=reader)
    pycolmap.match_exhaustive(db)
    sparse = os.path.join(work, "sparse")
    os.makedirs(sparse)
    maps = pycolmap.incremental_mapping(db, imgdir, sparse)
    assert maps, "COLMAP produced no reconstruction"
    rec = max(maps.values(), key=lambda r: r.num_reg_images())
    print(f"[undist] SfM registered {rec.num_reg_images()}/{len(names)} cameras, "
          f"{rec.num_points3D()} points")
    assert rec.num_reg_images() == len(names), "not every camera registered"
    out = {}
    for img in rec.images.values():
        cam = rec.cameras[img.camera_id]
        params = np.asarray(cam.params, dtype=np.float64)
        assert len(params) == 8, f"expected OPENCV params, got {len(params)} ({cam.model})"
        out[img.name] = (params, w2c_of(img))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    ap.add_argument("--out", default=None)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--zoom", default="auto",
                    help="focal scale of the common pinhole target: 'auto' = smallest "
                         "scale >= 1 for which every camera's rectified frame has no blank "
                         "pixel, or a number")
    ap.add_argument("--mask", action="store_true",
                    help="write RGBA frames whose alpha marks the valid (non-blank) field")
    a = ap.parse_args()
    src = a.scene.rstrip("/\\")
    name = os.path.basename(src)
    out = a.out or os.path.join("data", "meetroom_u", name)
    os.makedirs(os.path.join(out, "images"), exist_ok=True)
    src_images = os.path.join(src, "images")
    first = sorted(glob.glob(os.path.join(src_images, "cam??_0000.png")))
    cams = [os.path.basename(f) for f in first]
    n_frames = len(glob.glob(os.path.join(src_images, "cam00_*.png")))
    probe = cv2.imread(first[0])
    H, W = probe.shape[:2]
    print(f"[undist] {name}: {len(cams)} cameras, {n_frames} frames, {W}x{H}")

    calib_path = os.path.join(out, "calibration.json")
    if os.path.exists(calib_path):
        calib = json.load(open(calib_path))
        est = {k: (np.array(v["params"]), np.array(v["w2c"])) for k, v in calib["cameras"].items()}
        print("[undist] reusing", calib_path)
    else:
        work = tempfile.mkdtemp(prefix="meet_undist_")
        est = sfm_first_frame(src_images, cams, work)
        shutil.rmtree(work, ignore_errors=True)

    # common pinhole target: median focal (zoomed), centred principal point
    f_med = float(np.median([(p[0] + p[1]) / 2 for p, _ in est.values()]))

    def maps_for(params, f_t):
        K = np.array([[params[0], 0, params[2]], [0, params[1], params[3]], [0, 0, 1.0]])
        D = np.array(params[4:8])
        Kt = np.array([[f_t, 0, W / 2.0], [0, f_t, H / 2.0], [0, 0, 1.0]])
        return cv2.initUndistortRectifyMap(K, D, None, Kt, (W, H), cv2.CV_32FC1)

    def blank_fraction(params, f_t):
        m1, m2 = maps_for(params, f_t)
        inside = (m1 >= 0) & (m1 <= W - 1) & (m2 >= 0) & (m2 <= H - 1)
        return 1.0 - inside.mean()

    if a.zoom == "auto":
        zoom = 1.0
        while zoom < 1.5 and max(blank_fraction(p, f_med * zoom) for p, _ in est.values()) > 1e-4:
            zoom = round(zoom + 0.01, 2)
    else:
        zoom = float(a.zoom)
    f_t = f_med * zoom
    worst = max(blank_fraction(p, f_t) for p, _ in est.values())
    print(f"[undist] median focal {f_med:.2f}, zoom {zoom:.2f} -> f {f_t:.2f}; "
          f"worst blank fraction {worst:.4f}")
    for c in cams:
        p = est[c]
        print(f"[undist] {c[:5]}: f=({p[0][0]:.1f},{p[0][1]:.1f}) c=({p[0][2]:.1f},{p[0][3]:.1f}) "
              f"k1={p[0][4]:+.4f} k2={p[0][5]:+.4f} p1={p[0][6]:+.5f} p2={p[0][7]:+.5f}")

    json.dump({"source": src, "W": W, "H": H, "f_target": f_t, "zoom": zoom,
               "cameras": {k: {"params": v[0].tolist(), "w2c": v[1].tolist()} for k, v in est.items()}},
              open(calib_path, "w"), indent=1)

    poses = []
    for c in cams:
        params, w2c = est[c]
        cam_id = c[:5]
        done = len(glob.glob(os.path.join(out, "images", f"{cam_id}_*.png"))) >= n_frames
        if not done:
            m1, m2 = maps_for(params, f_t)
            valid = None
            if a.mask:
                ones = np.full((H, W), 255, np.uint8)
                valid = cv2.remap(ones, m1, m2, interpolation=cv2.INTER_NEAREST,
                                  borderMode=cv2.BORDER_CONSTANT)
                valid = (valid > 250).astype(np.uint8) * 255
            for k in range(n_frames):
                img = cv2.imread(os.path.join(src_images, f"{cam_id}_{k:04d}.png"))
                und = cv2.remap(img, m1, m2, interpolation=cv2.INTER_CUBIC,
                                borderMode=cv2.BORDER_CONSTANT)
                if valid is not None:
                    und = np.dstack([und, valid])
                cv2.imwrite(os.path.join(out, "images", f"{cam_id}_{k:04d}.png"), und)
            print(f"[undist] {cam_id}: {n_frames} frames rectified")
        c2w = np.linalg.inv(w2c)
        # COLMAP camera axes -> NGP/Blender (colmap2nerf.py), as n3v_to_transforms does after LLFF
        c2w[0:3, 2] *= -1
        c2w[0:3, 1] *= -1
        c2w = c2w[[1, 0, 2, 3], :]
        c2w[2, :] *= -1
        poses.append(c2w)
    P = np.stack(poses)
    up = P[:, 0:3, 1].sum(0)
    up /= np.linalg.norm(up)
    Rup = np.pad(rotmat(up, [0, 0, 1]), [0, 1])
    Rup[-1, -1] = 1
    P = Rup @ P
    totw, totp = 0.0, np.zeros(3)
    for i in range(len(P)):
        for j in range(i + 1, len(P)):
            p_, w_ = closest_point_2_lines(P[i, :3, 3], P[i, :3, 2], P[j, :3, 3], P[j, :3, 2])
            if w_ > 0.01:
                totp += p_ * w_
                totw += w_
    totp /= totw
    P[:, :3, 3] -= totp
    avglen = np.linalg.norm(P[:, :3, 3], axis=-1).mean()
    P[:, :3, 3] *= 4.0 / avglen
    base = {"w": W, "h": H, "fl_x": f_t, "fl_y": f_t, "cx": W / 2.0, "cy": H / 2.0}
    tr, te = [], []
    for i, c in enumerate(cams):
        cam_id = c[:5]
        fr = [{"file_path": f"images/{cam_id}_{k:04d}", "transform_matrix": P[i].tolist(),
               "time": k / a.fps} for k in range(n_frames)]
        (te if cam_id == "cam00" else tr).extend(fr)
    for split, frames_ in (("train", tr), ("test", te)):
        json.dump(dict(base, frames=frames_), open(os.path.join(out, f"transforms_{split}.json"), "w"), indent=1)
    print(f"[undist] wrote {len(tr)} train / {len(te)} test frames, avg radius {avglen:.3f}")
    print("PREP_MEETROOM_U_DONE", out)


if __name__ == "__main__":
    main()
