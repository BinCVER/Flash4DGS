"""--num_frames must renormalize the kept frames onto the full time axis.

The failure this guards against is silent: filter the cameras *after*
max_time is taken and a 50-frame run still trains, still converges and still
reports a believable PSNR -- but its timestamps occupy the first sixth of
[0,1], so most of the temporal Fourier support and the initial temporal
extent go unused, and the model is not solving the problem a 50-frame
baseline solves. Only the time axis reveals it.

Run: python tests/test_num_frames.py [scene_path]
"""
import json
import os
import shutil
import sys
import tempfile

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flash4dgs.data.dataset_readers import readNerfSyntheticInfo

# ModelParams.extract() absolutises source_path, and the reader relies on that.
SCENE = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else "data/N3V/sear_steak")
N = 50


def _make_synthetic_n3dv_transforms(root, total_frames=300, n_train_cams=20):
    import io
    frames_dir = os.path.join(root, "frames")
    os.makedirs(frames_dir, exist_ok=True)
    buf = io.BytesIO()
    Image.fromarray(np.zeros((1, 1, 3), dtype=np.uint8)).save(buf, format="PNG")
    raw_png = buf.getvalue()
    for t in range(total_frames):
        with open(os.path.join(frames_dir, f"c_{t:04d}.png"), "wb") as f:
            f.write(raw_png)
    mat = np.eye(4).tolist()
    train_frames = [
        {"file_path": f"./frames/c_{t:04d}", "time": float(t), "transform_matrix": mat}
        for _ in range(n_train_cams) for t in range(total_frames)
    ]
    test_frames = [
        {"file_path": f"./frames/c_{t:04d}", "time": float(t), "transform_matrix": mat}
        for t in range(total_frames)
    ]
    for split, frames in (("train", train_frames), ("test", test_frames)):
        with open(os.path.join(root, f"transforms_{split}.json"), "w", encoding="utf-8") as f:
            json.dump({"camera_angle_x": 0.7, "frames": frames}, f)


def times_of(info):
    return sorted({c.time for c in info.train_cameras + info.test_cameras})


_tmp_scene = None
if not os.path.exists(os.path.join(SCENE, "transforms_train.json")):
    _tmp_scene = tempfile.mkdtemp(prefix="num_frames_test_")
    _make_synthetic_n3dv_transforms(_tmp_scene)
    SCENE = _tmp_scene


def load(num_frames):
    return readNerfSyntheticInfo(SCENE, False, "", True, num_pts=1000,
                                 num_frames=num_frames)


try:
    full = load(-1)
    sub = load(N)
finally:
    if _tmp_scene is not None:
        shutil.rmtree(_tmp_scene, ignore_errors=True)

full_t, sub_t = times_of(full), times_of(sub)

# The subset keeps N distinct instants, one per frame, on 20 train + 1 test camera.
assert len(sub_t) == N, f"expected {N} distinct times, got {len(sub_t)}"
assert len(sub.train_cameras) == 20 * N, len(sub.train_cameras)
assert len(sub.test_cameras) == N, len(sub.test_cameras)

# The point of the exercise: the subset spans the whole axis, exactly as the
# full sequence does. If the filter ran after normalization this would be
# ~0.164 and everything downstream would quietly be wrong.
assert abs(sub_t[0] - 0.0) < 1e-9, sub_t[0]
assert abs(sub_t[-1] - 1.0) < 1e-9, f"subset spans only [0, {sub_t[-1]:.4f}]"
assert abs(full_t[0] - 0.0) < 1e-9 and abs(full_t[-1] - 1.0) < 1e-9

# Uniform spacing, so frame j sits at j/(N-1) the way frame j of the full
# sequence sits at j/299.
step = sub_t[1] - sub_t[0]
assert all(abs((b - a) - step) < 1e-9 for a, b in zip(sub_t, sub_t[1:])), "uneven"
assert abs(step - 1.0 / (N - 1)) < 1e-9, step

# The full sequence must be untouched by the new argument.
assert len(full_t) == 300, len(full_t)
assert len(full.train_cameras) == 20 * 300 and len(full.test_cameras) == 300

print(f"ok: {N} frames -> {len(sub.train_cameras)} train / "
      f"{len(sub.test_cameras)} test, times span "
      f"[{sub_t[0]:.3f}, {sub_t[-1]:.3f}] step {step:.5f}")
print(f"ok: full sequence untouched -> {len(full_t)} instants, "
      f"[{full_t[0]:.3f}, {full_t[-1]:.3f}]")
