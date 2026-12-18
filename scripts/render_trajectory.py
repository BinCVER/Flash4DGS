"""Render a trained model along a smooth camera path and encode it to video.

The N3DV rig is two horizontal rows of cameras facing the scene, so the path
that shows off motion without leaving the training manifold is a serpentine
loop: along the top row, down to the bottom row, back along it, and up again.
Positions are interpolated with a closed Catmull-Rom spline through the real
camera centres; orientations are slerped between the real rotations, which
stay close to each other because the rig is convergent. Time advances linearly
across the clip, so the scene plays forward while the viewpoint travels.

Run: python scripts/render_trajectory.py <model_dir> [--frames 300] [--fps 30]
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np
import torch
import torchvision
from scipy.spatial.transform import Rotation, Slerp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gaussian_renderer import render
from scripts.benchmark_fps import load_model
from utils.graphics_utils import getWorld2View2


def poses_from_json(path):
    """One (name, C2W rotation, centre) per distinct camera, sorted by name."""
    seen = {}
    for e in json.load(open(path)):
        name = e["img_name"].rsplit("_", 1)[0]
        seen.setdefault(name, (np.array(e["rotation"]), np.array(e["position"])))
    return seen


def serpentine(names, centres):
    """Order the rig into a closed loop: top row one way, bottom row the other.

    The rows separate cleanly on the vertical axis -- whichever axis has a
    bimodal spread -- and within a row the cameras are ordered by the axis they
    sweep along.
    """
    pts = np.stack([centres[n] for n in names])
    spread = pts.std(0)
    vert = int(np.argmin(spread))          # two discrete heights -> least spread
    sweep = int(np.argmax(spread))
    mid = pts[:, vert].mean()
    top = sorted((n for n in names if centres[n][vert] >= mid),
                 key=lambda n: -centres[n][sweep])
    bottom = sorted((n for n in names if centres[n][vert] < mid),
                    key=lambda n: centres[n][sweep])
    return top + bottom


def catmull_rom_closed(points, n_out):
    """Sample a closed Catmull-Rom spline through `points`."""
    k = len(points)
    out = []
    for i in range(n_out):
        u = (i / n_out) * k
        seg = int(np.floor(u)) % k
        t = u - np.floor(u)
        p0, p1, p2, p3 = (points[(seg - 1) % k], points[seg % k],
                          points[(seg + 1) % k], points[(seg + 2) % k])
        out.append(0.5 * ((2 * p1) + (-p0 + p2) * t
                          + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t
                          + (-p0 + 3 * p1 - 3 * p2 + p3) * t * t * t))
    return np.stack(out)


def set_pose(cam, rot_c2w, centre):
    """Point an existing camera somewhere else, recomputing what __init__ did."""
    w2c = np.eye(4)
    w2c[:3, :3] = rot_c2w
    w2c[:3, 3] = centre
    w2c = np.linalg.inv(w2c)
    R, T = w2c[:3, :3].transpose(), w2c[:3, 3]
    cam.world_view_transform = torch.tensor(
        getWorld2View2(R, T, cam.trans, cam.scale)).transpose(0, 1).cuda()
    cam.full_proj_transform = (
        cam.world_view_transform.unsqueeze(0).bmm(
            cam.projection_matrix.unsqueeze(0))).squeeze(0)
    cam.camera_center = cam.world_view_transform.inverse()[3, :3]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model_dir")
    p.add_argument("--iteration", type=int, default=30000)
    p.add_argument("--frames", type=int, default=300)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--loops", type=float, default=1.0,
                   help="times round the camera loop over the clip")
    p.add_argument("--out", default=None)
    p.add_argument("--keep_frames", action="store_true")
    a = p.parse_args()

    out = a.out or os.path.join(a.model_dir, "trajectory.mp4")
    frame_dir = os.path.splitext(out)[0] + "_frames"
    os.makedirs(frame_dir, exist_ok=True)

    with torch.no_grad():
        gaussians, pipe, views = load_model(a.model_dir, a.iteration)
        background = torch.tensor([0.0, 0.0, 0.0], device="cuda")

        poses = poses_from_json(os.path.join(a.model_dir, "cameras.json"))
        names = serpentine(sorted(poses), {n: poses[n][1] for n in poses})
        centres = np.stack([poses[n][1] for n in names])
        rots = Rotation.from_matrix(np.stack([poses[n][0] for n in names]))

        n = a.frames
        path = catmull_rom_closed(centres, int(n / a.loops))
        # Slerp needs the loop closed explicitly, and keys spanning the samples.
        keys = np.arange(len(names) + 1)
        slerp = Slerp(keys, Rotation.concatenate([rots, rots[0:1]]))

        cam = views[0]
        print(f"{len(names)} rig cameras -> {n} frames at {a.fps} fps "
              f"({cam.image_width}x{cam.image_height}, "
              f"{gaussians.get_xyz.shape[0]:,} Gaussians)")

        for i in range(n):
            u = (i / n) * a.loops * len(names)
            set_pose(cam, slerp([u % len(names)]).as_matrix()[0],
                     path[int((i / n) * len(path)) % len(path)])
            cam.time = i / max(n - 1, 1)
            img = render(cam, gaussians, pipe, background)["render"].clamp(0, 1)
            torchvision.utils.save_image(
                img, os.path.join(frame_dir, f"{i:05d}.png"))
            if (i + 1) % 50 == 0:
                print(f"  {i + 1}/{n}", flush=True)

    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(a.fps),
         "-i", os.path.join(frame_dir, "%05d.png"),
         "-c:v", "libx264", "-crf", "17", "-pix_fmt", "yuv420p", out],
        check=True)
    print(f"wrote {out} ({os.path.getsize(out) / 1e6:.1f} MB)")

    if not a.keep_frames:
        for f in os.listdir(frame_dir):
            os.remove(os.path.join(frame_dir, f))
        os.rmdir(frame_dir)


if __name__ == "__main__":
    main()
