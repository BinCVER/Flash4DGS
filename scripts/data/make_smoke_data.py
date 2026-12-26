"""Generate a tiny synthetic D-NeRF-format scene for pipeline smoke tests.

A textured disc orbits the origin over t in [0, 1], rendered as flat RGBA
sprites from cameras on a ring. This is NOT a benchmark -- it exists so
`train.py --dynamic` can be exercised end to end (data loading with time,
4D densification, 4DSH degree ramp, batch training) without the 4 GB
D-NeRF download.

Usage: python scripts/data/make_smoke_data.py [out_dir] [--frames N]
"""
import argparse
import json
import math
import os

import numpy as np
from PIL import Image

RES = 64
CAM_RADIUS = 4.0
FOVX = 0.6911112070083618  # camera_angle_x used by the Blender scenes


def pose_lookat_origin(azimuth, elevation=0.5):
    # OpenGL/Blender convention (Y up, -Z forward), as transforms_*.json expect.
    cx = CAM_RADIUS * math.cos(azimuth) * math.cos(elevation)
    cy = CAM_RADIUS * math.sin(azimuth) * math.cos(elevation)
    cz = CAM_RADIUS * math.sin(elevation)
    eye = np.array([cx, cy, cz])
    forward = -eye / np.linalg.norm(eye)
    world_up = np.array([0.0, 0.0, 1.0])
    right = np.cross(forward, world_up)
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    c2w = np.eye(4)
    c2w[:3, 0] = right
    c2w[:3, 1] = up
    c2w[:3, 2] = -forward
    c2w[:3, 3] = eye
    return c2w


def sphere_center(t):
    # One half-orbit plus a vertical bounce over the sequence.
    ang = math.pi * t
    return np.array([0.8 * math.cos(ang), 0.8 * math.sin(ang),
                     0.4 * math.sin(2 * math.pi * t)])


def render_frame(c2w, t):
    """Rasterize the moving unit-sphere billboard with a trivial pinhole model."""
    w2c = np.linalg.inv(c2w)
    center_w = np.append(sphere_center(t), 1.0)
    center_c = w2c @ center_w
    # OpenGL camera looks along -Z.
    depth = -center_c[2]
    focal = 0.5 * RES / math.tan(0.5 * FOVX)
    px = focal * center_c[0] / depth + RES / 2
    py = -focal * center_c[1] / depth + RES / 2
    radius_px = focal * 0.35 / depth

    yy, xx = np.mgrid[0:RES, 0:RES]
    dist2 = (xx - px) ** 2 + (yy - py) ** 2
    mask = dist2 <= radius_px ** 2
    img = np.zeros((RES, RES, 4), dtype=np.uint8)
    # Time- and position-varying color so the temporal SH bands see signal.
    color = np.array([120 + 120 * t, 200 - 150 * t, 80 + 60 * math.sin(6 * t)])
    img[mask, :3] = np.clip(color, 0, 255).astype(np.uint8)
    img[mask, 3] = 255
    return img


def write_split(root, split, times, azimuths):
    frames = []
    os.makedirs(os.path.join(root, split), exist_ok=True)
    for i, (t, az) in enumerate(zip(times, azimuths)):
        c2w = pose_lookat_origin(az)
        name = f"r_{i:03d}"
        Image.fromarray(render_frame(c2w, t)).save(
            os.path.join(root, split, name + ".png"))
        frames.append({
            "file_path": f"./{split}/{name}",
            "time": float(t),
            "transform_matrix": c2w.tolist(),
        })
    with open(os.path.join(root, f"transforms_{split}.json"), "w") as f:
        json.dump({"camera_angle_x": FOVX, "frames": frames}, f, indent=1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", nargs="?", default="data/dnerf_smoke")
    parser.add_argument("--frames", type=int, default=24)
    args = parser.parse_args()

    rng = np.random.default_rng(0)
    n = args.frames
    train_times = np.linspace(0.0, 1.0, n)
    train_azimuths = rng.uniform(0, 2 * math.pi, n)
    test_times = np.linspace(0.05, 0.95, max(4, n // 6))
    test_azimuths = rng.uniform(0, 2 * math.pi, len(test_times))

    write_split(args.out, "train", train_times, train_azimuths)
    write_split(args.out, "test", test_times, test_azimuths)
    print(f"smoke scene written to {args.out}: {n} train / "
          f"{len(test_times)} test frames at {RES}x{RES}")


if __name__ == "__main__":
    main()
