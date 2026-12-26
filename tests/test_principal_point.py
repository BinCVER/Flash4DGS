"""Self-check: the off-centre projection matrix lands 3D points where the pinhole
model K [R | t] puts them (index coordinates, i.e. COLMAP pixel - 0.5), for the
full 3DGS chain world_view_transform^T . projection_matrix^T and ndc2Pix.
Run: python tests/test_principal_point.py
"""
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from flash4dgs.utils.graphics_utils import getProjectionMatrix, getWorld2View2, focal2fov  # noqa: E402

rng = np.random.default_rng(0)
W, H, f, cx, cy = 2048, 1088, 2351.3, 1027.6, 587.9
q = rng.normal(size=4); q /= np.linalg.norm(q)
w, x, y, z = q
R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
              [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
              [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])   # world -> camera
t = rng.normal(size=3)
P = getProjectionMatrix(0.01, 100.0, focal2fov(f, W), focal2fov(f, H), 2 * cx / W - 1, 2 * cy / H - 1)
wv = torch.tensor(getWorld2View2(R.T, t)).transpose(0, 1)          # Camera stores R transposed
full = wv.unsqueeze(0).bmm(P.transpose(0, 1).unsqueeze(0)).squeeze(0)
X = rng.normal(size=(2000, 3)) * 2
Xc = (R @ X.T).T + t
ok = Xc[:, 2] > 0.5
X, Xc = X[ok], Xc[ok]
u_ref = f * Xc[:, 0] / Xc[:, 2] + cx - 0.5
v_ref = f * Xc[:, 1] / Xc[:, 2] + cy - 0.5
hom = torch.tensor(np.c_[X, np.ones(len(X))], dtype=torch.float64) @ full.double()
ndc = hom[:, :2] / hom[:, 3:4]
u = ((ndc[:, 0] + 1) * W - 1) * 0.5
v = ((ndc[:, 1] + 1) * H - 1) * 0.5
err = max(float((u - torch.tensor(u_ref)).abs().max()), float((v - torch.tensor(v_ref)).abs().max()))
assert err < 1e-2, err   # float32 projection chain: ~2e-3 px on a 2048-px frame
print(f"principal-point projection ok: {len(X)} points, max pixel error {err:.2e}; "
      f"centred fallback offset {(2 * (W / 2) / W - 1):.1f}")
