"""Contract tests for CSA on the linearized 4DSH band chain (needs CUDA).

Pins the pieces the smoke run cannot reach quickly:
- chain arithmetic (band_scalars / active_scalars / rest_coeff_count),
- row->band mapping on the chain,
- the dense next-band probe exposing the TEMPORAL block: a model with
  every level at 3 (angular full) must produce nonzero gradients in
  rest rows 15..30 (the T1 block) and zero beyond.

Run: python tests/test_fourdsh_bands.py
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from flash4dgs.model.gaussian_model import GaussianModel
from flash4dgs.utils.graphics_utils import BasicPointCloud
from flash4dgs.model.fourdsh import (band_chain, band_rows, rest_coeff_count,
                             set_band_chain)


class _Opt:
    percent_dense = 0.01
    position_lr_init = 0.00016
    position_lr_final = 0.0000016
    position_lr_delay_mult = 0.01
    position_lr_max_steps = 30_000
    feature_lr = 0.0025
    opacity_lr = 0.05
    scaling_lr = 0.005
    rotation_lr = 0.001
    exposure_lr_init = 0.01
    exposure_lr_final = 0.001
    exposure_lr_delay_steps = 0
    exposure_lr_delay_mult = 0.0
    iterations = 30_000
    position_t_lr_init = -1.0
    optimizer_type = "default"
    backbone = "fastgs"
    lowfeature_lr = 0.0025
    highfeature_lr = 0.005
    mult = 0.5
    fastgs_unstride_sh = True
    fastgs_active_sh_adam = False


class _Cam:
    image_name = "r_000"


class _Pipe:
    convert_SHs_python = False
    python_sh_highdeg = False
    compute_cov3D_python = False
    debug = False
    antialiasing = False


def make_model(n=512):
    torch.manual_seed(0)
    np.random.seed(0)
    model = GaussianModel(3, gaussian_dim=4, time_duration=(0.0, 1.0),
                          rot_4d=True, sh_degree_t=2)
    pts = np.random.rand(n, 3) * 2 - 1
    pcd = BasicPointCloud(points=pts, colors=np.random.rand(n, 3),
                          normals=np.zeros((n, 3)))
    model.create_from_pcd(pcd, [_Cam()], 1.0)
    model.training_setup(_Opt())
    return model


def test_chain_arithmetic():
    m = make_model()
    from flash4dgs.growth.appearance_allocator import active_scalars, band_scalars
    assert band_chain() == (3, 5, 7, 16, 16)
    assert [band_rows(l) for l in (1, 2, 3, 4, 5)] == [3, 5, 7, 16, 16]
    assert [rest_coeff_count(d) for d in range(6)] == [0, 3, 8, 15, 31, 47]
    assert band_scalars(4) == 48 and band_scalars(5) == 48
    levels = torch.tensor([0, 3, 4, 5])
    assert active_scalars(levels) == 3 * (0 + 15 + 31 + 47)
    assert m.csa_chain_cap == 5
    rb = m._csa_row_bands()
    assert rb.shape[0] == 47
    assert rb[0].item() == 1 and rb[14].item() == 3
    assert rb[15].item() == 4 and rb[30].item() == 4
    assert rb[31].item() == 5 and rb[46].item() == 5
    # Allocation events evaluate levels + 1 for EVERY point, including points
    # already at the chain cap; the table lookups must saturate, not
    # device-assert (N3DV crash once the first point committed T2).
    from flash4dgs.model.fourdsh import band_rows_tensor, rest_prefix_tensor
    capped_next = torch.tensor([1, 5, 6])
    assert band_rows_tensor(capped_next).tolist() == [3, 16, 16]
    assert rest_prefix_tensor(capped_next).tolist() == [3, 47, 47]
    print("chain arithmetic OK")


def test_active_level_decomposition():
    m = make_model()
    m.csa_levels = torch.full((m.get_xyz.shape[0],), 5,
                              dtype=torch.uint8, device="cuda")
    m._csa_apply_active_level(5)
    assert m.active_sh_degree == 3 and m.active_sh_degree_t == 2
    m._csa_apply_active_level(4)
    assert m.active_sh_degree == 3 and m.active_sh_degree_t == 1
    m._csa_apply_active_level(2)
    assert m.active_sh_degree == 2 and m.active_sh_degree_t == 0
    print("active-level decomposition OK")


def make_camera(model, time=0.4):
    from flash4dgs.utils.graphics_utils import getProjectionMatrix

    class Cam:
        pass

    cam = Cam()
    cam.image_height, cam.image_width = 128, 128
    fov = 0.8
    cam.FoVx = cam.FoVy = fov
    world_view = torch.tensor([
        [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 4.0], [0, 0, 0, 1],
    ], dtype=torch.float32, device="cuda").T.contiguous()
    proj = getProjectionMatrix(0.01, 100.0, fov, fov).T.contiguous().cuda()
    cam.world_view_transform = world_view
    cam.full_proj_transform = world_view @ proj
    cam.camera_center = world_view.inverse()[3, :3]
    cam.time = time
    cam.image_name = "probe"
    return cam


def test_dense_probe_reaches_temporal_block():
    from flash4dgs.rendering.renderer import FLASH4DGS_RASTERIZER_AVAILABLE
    if not FLASH4DGS_RASTERIZER_AVAILABLE:
        print("temporal-block CUDA render sub-test skipped (rasterizer not built; "
              "run: cd rasterizer && python setup.py build_ext --inplace)")
        return
    from flash4dgs.rendering.renderer import render
    m = make_model()
    m.csa_storage = "dense"
    n = m.get_xyz.shape[0]
    # Angular prefix full everywhere; probe must open the T1 block.
    m.csa_levels = torch.full((n,), 3, dtype=torch.uint8, device="cuda")
    m._csa_apply_active_level(3)
    m._csa_invalidate_active_row_cache()
    with torch.no_grad():
        m._features_rest[:, 15:, :] = 0.0  # probe invariant: candidates zero
    m.csa_apply_value_mask()

    # Dense storage piggybacks the probe on the ordinary render/backward:
    # the next-band gradient lands in the inactive rows of _features_rest.
    cam = make_camera(m)
    pkg = render(cam, m, _Pipe(), torch.zeros(3, device="cuda"),
                 csa_dense_probe_next_band=True)
    loss = pkg["render"].mean()
    loss.backward()
    grad = m._features_rest.grad
    assert grad is not None
    t1 = grad[:, 15:31, :].abs().sum().item()
    t2 = grad[:, 31:, :].abs().sum().item()
    ang = grad[:, :15, :].abs().sum().item()
    print(f"probe grads: angular {ang:.3e}, T1 {t1:.3e}, T2 {t2:.3e}")
    assert t1 > 0.0, "T1 block received no probe gradient"
    assert t2 == 0.0, "T2 must stay closed when probing level 3 -> 4"
    print("dense probe reaches the temporal block OK")


if __name__ == "__main__":
    test_chain_arithmetic()
    test_active_level_decomposition()
    test_dense_probe_reaches_temporal_block()
    print("ALL CSA 4D CHAIN TESTS PASSED")
