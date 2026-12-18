"""Build the frame cache for scenes that are not training yet.

Decoding a scene's frames takes hours on the 9p-mounted dataset volume while
the GPU sits idle; running this alongside an unrelated training run overlaps
that read with compute. It touches neither CUDA nor the model, only the
decode path the trainer would run itself.

Usage: python scripts/prebuild_frame_cache.py <scene_dir> [<scene_dir> ...]
"""
import os
import sys
import types

sys.path.insert(0, os.getcwd())

import scene  # noqa: F401  (package must load before its submodules)
from scene.dataset_readers import sceneLoadTypeCallbacks
from utils import frame_cache
from utils.camera_utils import _decode_u8


def main():
    for raw in sys.argv[1:]:
        path = os.path.abspath(raw)
        args = types.SimpleNamespace(
            source_path=path, resolution=int(os.environ.get("GS_PREBUILD_RESOLUTION", "2")),
            white_background=False, train_test_exp=False, rebuild_frame_cache=False)
        info = sceneLoadTypeCallbacks["Blender"](
            path, False, "", True, extension=".png", num_pts=1)
        for split, cams in (("train", info.train_cameras),
                            ("test", info.test_cameras)):
            if not cams:
                continue
            frame_cache.open_or_build(
                cams, 1.0, args, split, info.is_nerf_synthetic,
                lambda p: _decode_u8(args, p, 1.0, info.is_nerf_synthetic))
        print(f"[prebuild] {os.path.basename(path)} done")


if __name__ == "__main__":
    main()
