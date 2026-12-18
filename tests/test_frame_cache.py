"""Cached and uncached camera loading must produce identical pixels.

Builds a small cache from real N3DV frames, then compares every tensor a
training step can see (GT image, alpha, dimensions) against the live decode
path, and checks that the cached tensor really is memory-mapped rather than
a resident copy.
"""
import gc as _gc
import json
import os
import shutil
import sys
import tempfile
import types

import numpy as np
from PIL import Image
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import scene  # noqa: E402,F401  (package must load before its submodules)
from scene.dataset_readers import sceneLoadTypeCallbacks  # noqa: E402
from utils.camera_utils import cameraList_from_camInfos, loadCam  # noqa: E402

# ModelParams.extract() absolutizes source_path before any reader sees it, and
# dataset_readers joins it twice; mirror that here or the second join breaks.
SCENE = os.path.abspath(
    sys.argv[1] if len(sys.argv) > 1 else "data/N3V/cook_spinach")
N_FRAMES = 6


def make_args(source_path, rebuild=False):
    return types.SimpleNamespace(
        source_path=source_path, resolution=2, white_background=False,
        data_device="cpu", train_test_exp=False, cache_images_uint8=True,
        rebuild_frame_cache=rebuild, depths="")


def _make_synthetic_rgb_scene(root, n_frames):
    os.makedirs(os.path.join(root, "train"), exist_ok=True)
    os.makedirs(os.path.join(root, "test"), exist_ok=True)
    rng = np.random.default_rng(7)
    train_frames = []
    for i in range(n_frames):
        arr = rng.integers(0, 256, size=(32, 48, 3), dtype=np.uint8)
        Image.fromarray(arr).save(os.path.join(root, "train", f"r_{i:03d}.png"))
        train_frames.append({
            "file_path": f"./train/r_{i:03d}",
            "time": float(i / max(1, n_frames - 1)),
            "transform_matrix": np.eye(4).tolist(),
        })
    Image.fromarray(rng.integers(0, 256, size=(32, 48, 3), dtype=np.uint8)).save(
        os.path.join(root, "test", "r_000.png"))
    for split, frames in (("train", train_frames), ("test", [{
            "file_path": "./test/r_000", "time": 0.0, "transform_matrix": np.eye(4).tolist()}])):
        with open(os.path.join(root, f"transforms_{split}.json"), "w", encoding="utf-8") as f:
            json.dump({"camera_angle_x": 0.7, "frames": frames}, f)


def main():
    tmp_scene = None
    scene_dir = SCENE
    if not os.path.exists(os.path.join(scene_dir, "transforms_train.json")):
        tmp_scene = tempfile.mkdtemp(prefix="frame_cache_scene_")
        _make_synthetic_rgb_scene(tmp_scene, N_FRAMES)
        scene_dir = tmp_scene

    tmp = tempfile.mkdtemp(prefix="frame_cache_test_")
    os.environ.pop("GS_FRAME_CACHE", None)
    os.environ["FLASH4DGS_FRAME_CACHE"] = tmp
    try:
        info = sceneLoadTypeCallbacks["Blender"](
            scene_dir, False, "", True, extension=".png", num_pts=1000)
        cams = info.train_cameras[:N_FRAMES]
        assert cams, "no training cameras found"
        args = make_args(scene_dir)

        # Live path: force uncached path via distinct cache directory.
        live_args = make_args(scene_dir)
        live_args.cache_images_uint8 = True
        os.environ["FLASH4DGS_FRAME_CACHE"] = os.path.join(tmp, "unused")
        live = []
        for i, c in enumerate(cams):
            live.append(loadCam(live_args, i, c, 1.0, False, False))

        os.environ["FLASH4DGS_FRAME_CACHE"] = tmp
        built = cameraList_from_camInfos(cams, 1.0, args, False, False)
        mapped = cameraList_from_camInfos(cams, 1.0, args, False, False)

        for i, (a, b, c) in enumerate(zip(live, built, mapped)):
            assert a.image_width == b.image_width == c.image_width
            assert a.image_height == b.image_height == c.image_height
            ga, gb, gc = a.original_image, b.original_image, c.original_image
            assert ga.shape == gb.shape == gc.shape, (ga.shape, gb.shape)
            assert torch.equal(ga, gb), f"built frame {i} differs from live"
            assert torch.equal(ga, gc), f"mapped frame {i} differs from live"
            assert a.alpha_mask is None and c.alpha_mask is None
            assert ga.dtype == torch.float32
            assert float(ga.max()) <= 1.0 and float(ga.min()) >= 0.0

        entry = [f for f in os.listdir(tmp) if f.endswith(".npy")][0]
        ptr = mapped[0]._gt_u8.data_ptr()
        assert not mapped[0]._gt_u8.is_cuda
        if os.path.exists("/proc/self/maps"):
            inside = False
            with open("/proc/self/maps", encoding="utf-8") as maps:
                for line in maps:
                    if entry not in line:
                        continue
                    lo, hi = (int(x, 16) for x in line.split()[0].split("-"))
                    inside = inside or lo <= ptr < hi
            assert inside, "cached tensor is not backed by the mapped cache file"

        got = mapped[1].original_image
        assert got.dtype == torch.float32
        assert got.data_ptr() != mapped[1]._gt_u8.data_ptr(), \
            "original_image aliases the read-only mapping"
        before = mapped[1]._gt_u8.clone()
        got.mul_(2.0)
        assert torch.equal(before, mapped[1]._gt_u8), "cache was mutated"

        order = [3, 0, 4, 1, 5, 2][:len(cams)]
        shuffled = cameraList_from_camInfos(
            [cams[i] for i in order], 1.0, args, False, False)
        for position, source in enumerate(order):
            assert torch.equal(
                shuffled[position].original_image, live[source].original_image), \
                f"shuffled position {position} served frame {source}'s pixels"

        entries = [f for f in os.listdir(tmp) if f.endswith(".npy")]
        assert len(entries) == 1, entries
        size = os.path.getsize(os.path.join(tmp, entry))
        expected = N_FRAMES * 3 * live[0].image_height * live[0].image_width
        assert abs(size - expected) < 4096, (size, expected)
        print(f"frame cache parity OK on {N_FRAMES} frames "
              f"({live[0].image_width}x{live[0].image_height}, "
              f"{size / 2**20:.1f} MiB cache)")
        del built, mapped, shuffled
        _gc.collect()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        if tmp_scene is not None:
            shutil.rmtree(tmp_scene, ignore_errors=True)


if __name__ == "__main__":
    main()
