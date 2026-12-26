"""Contract tests for KNN (CPU/CUDA), PLY I/O, SH, alpha compositing, and off-centre cameras."""

import math
import os
import sys
import tempfile
import types

import numpy as np
from PIL import Image
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flash4dgs.data.camera_utils import loadCam  # noqa: E402
from flash4dgs.model.fourdsh import real_sh_basis  # noqa: E402
from flash4dgs.utils.graphics_utils import focal2fov  # noqa: E402
from flash4dgs.utils.knn import dist_knn3  # noqa: E402
from flash4dgs.utils.ply_io import read_ply, write_ply  # noqa: E402
from flash4dgs.model.sh_utils import C0, RGB2SH, eval_sh  # noqa: E402


def _brute_knn3_f64(pts):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    p = pts.to(device=dev, dtype=torch.float64)
    n = int(p.shape[0])
    if n == 0:
        return torch.empty((0,), dtype=torch.float64)
    if n == 1:
        return torch.zeros((1,), dtype=torch.float64)
    k = min(3, n - 1)
    out = torch.empty((n,), dtype=torch.float64, device=dev)
    for lo in range(0, n, 512):
        hi = min(lo + 512, n)
        d = torch.cdist(p[lo:hi], p, p=2.0, compute_mode="donot_use_mm_for_euclid_dist")
        idx = torch.arange(lo, hi, device=dev)
        d[idx - lo, idx] = float("inf")
        out[lo:hi] = (d.topk(k, dim=1, largest=False).values ** 2).mean(dim=1)
    return out.cpu()


def _knn_cases():
    gen = torch.Generator().manual_seed(0)
    rand = torch.randn((1000, 3), generator=gen, dtype=torch.float32) + 1e4
    xy = torch.randn((1000, 2), generator=gen, dtype=torch.float32) * 2.0
    z = 0.3 * torch.sin(xy[:, 0]) * torch.cos(xy[:, 1]) + 1e-4 * torch.randn((1000,), generator=gen)
    surf = torch.cat((xy, z[:, None]), dim=1)
    c_pts = [torch.randn((300, 3), generator=gen) * 0.1 + torch.tensor(c) for c in ((0.0, 0.0, 0.0), (2.0, 0.0, 0.0), (0.0, 2.0, 0.0))]
    outliers = torch.randn((20, 3), generator=gen) * 1000.0
    clusters = torch.cat((*c_pts, outliers), dim=0)
    dup_block = torch.tensor([[1.5, -2.0, 0.5]], dtype=torch.float32).repeat(5000, 1)
    dup_mix = torch.cat((dup_block, torch.randn((200, 3), generator=gen) + torch.tensor([1.5, -2.0, 0.5])), dim=0)
    t = torch.linspace(0.0, 10.0, 800, dtype=torch.float32) ** 1.5
    line = t[:, None] * torch.tensor([[1.0, -2.0, 0.5]])
    g = torch.arange(10, dtype=torch.float32)
    lattice = torch.stack(torch.meshgrid(g, g, g, indexing="ij"), dim=-1).reshape(-1, 3)
    cases = [
        ("random", rand), ("surface", surf), ("clusters_outliers", clusters),
        ("dup_5000_mix", dup_mix), ("line", line), ("lattice", lattice),
        ("random_f64", torch.randn((400, 3), generator=gen, dtype=torch.float64)),
    ]
    for count in (0, 1, 2, 3, 4, 5):
        cases.append((f"n={count}", torch.randn((count, 3), generator=gen, dtype=torch.float32)))
    return cases, dup_block


def test_knn():
    cases, dup_only = _knn_cases()
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for name, pts in cases:
        ref = _brute_knn3_f64(pts)
        for dev in devices:
            got = dist_knn3(pts.to(dev))
            assert got.device.type == dev and got.dtype == pts.dtype and got.shape == (pts.shape[0],), (name, dev)
            assert torch.allclose(got.cpu().double(), ref, rtol=1e-5, atol=0.0), (name, dev)
    for dev in devices:
        got_d = dist_knn3(dup_only.to(dev))
        assert got_d.shape == (5000,) and torch.all(got_d == 0.0)


def test_ply(tmp):
    mixed = {
        "x": np.array([1.25, -2.5, 0.0], dtype=np.float32),
        "red": np.array([0, 127, 255], dtype=np.uint8),
        "tag": np.array([-3, 7, 12], dtype=np.int16),
        "w": np.array([0.1, 0.2, 0.3], dtype=np.float64),
    }
    p_mix = os.path.join(tmp, "mixed.ply")
    write_ply(p_mix, mixed)
    got = read_ply(p_mix)
    assert list(got.keys()) == list(mixed.keys())
    for k, exp in mixed.items():
        assert got[k].dtype == exp.dtype and np.array_equal(got[k], exp)

    p_uni = os.path.join(tmp, "uniform.ply")
    uni = {f"c{i}": np.arange(5, dtype=np.float32) + i for i in range(4)}
    write_ply(p_uni, uni)
    assert all(np.array_equal(read_ply(p_uni)[k], v) for k, v in uni.items())

    p_empty = os.path.join(tmp, "empty.ply")
    write_ply(p_empty, {"x": np.empty((0,), dtype=np.float32)})
    assert read_ply(p_empty)["x"].shape == (0,)

    p_txt = os.path.join(tmp, "mesh.ply")
    with open(p_txt, "w", encoding="ascii") as fh:
        fh.write(
            "ply\nformat ascii 1.0\ncomment mesh\n"
            "element vertex 3\nproperty float x\nproperty float y\n"
            "element face 2\nproperty list uchar int vertex_indices\nproperty float area\n"
            "end_header\n0 1\n2 3\n4 5\n3 0 1 2 0.5\n4 2 1 0 2 1.25\n"
        )
    assert np.allclose(read_ply(p_txt)["x"], [0.0, 2.0, 4.0])
    f_skip = read_ply(p_txt, element="face", include_lists=False)
    assert list(f_skip.keys()) == ["area"] and np.allclose(f_skip["area"], [0.5, 1.25])
    faces = read_ply(p_txt, element="face", include_lists=True)
    assert np.array_equal(faces["vertex_indices"][0], np.array([0, 1, 2], dtype=np.int32))
    assert np.array_equal(faces["vertex_indices"][1], np.array([2, 1, 0, 2], dtype=np.int32))


def test_sh():
    assert abs(C0 - 0.5 / math.sqrt(math.pi)) < 1e-15
    rgb = torch.tensor([0.0, 0.5, 1.0], dtype=torch.float64)
    assert torch.allclose(RGB2SH(rgb) * C0 + 0.5, rgb, atol=1e-12)
    gen = torch.Generator().manual_seed(1)
    dirs = torch.randn((64, 3), generator=gen, dtype=torch.float64)
    dirs = dirs / dirs.norm(dim=-1, keepdim=True)
    sh = torch.randn((64, 3, 25), generator=gen, dtype=torch.float64)
    for deg in range(5):
        ref = torch.einsum("nb,ncb->nc", real_sh_basis(dirs, deg), sh[..., : (deg + 1) ** 2])
        assert torch.allclose(eval_sh(deg, sh, dirs), ref, rtol=1e-12, atol=1e-12)
        assert np.allclose(eval_sh(deg, sh.numpy(), dirs.numpy()), ref.numpy(), rtol=1e-12, atol=1e-12)


def test_compositing_and_camera(tmp):
    rgba = np.zeros((16, 24, 4), dtype=np.uint8)
    rgba[:, :8], rgba[:, 8:16], rgba[:, 16:] = [200, 100, 50, 0], [200, 100, 50, 128], [200, 100, 50, 255]
    img_path = os.path.join(tmp, "rgba.png")
    Image.fromarray(rgba, mode="RGBA").save(img_path)

    w, h, focal, cx, cy = 24, 16, 31.5, 15.5, 6.25
    c, s = math.cos(0.65), math.sin(0.65)
    rot_w2c = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    t_w2c = np.array([0.4, -0.3, 3.2])
    info = types.SimpleNamespace(
        uid=0, R=rot_w2c.T, T=t_w2c, fov_x=focal2fov(focal, w), fov_y=focal2fov(focal, h),
        image_path=img_path, image_name="rgba", width=w, height=h, time=0.25, cx=cx, cy=cy,
    )
    raw = rgba.astype(np.float64) / 255.0
    for white_bg in (False, True):
        args = types.SimpleNamespace(resolution=1, white_background=white_bg, data_device="cpu", cache_images_uint8=False)
        cam = loadCam(args, 0, info, 1.0, True, False)
        bg = 1.0 if white_bg else 0.0
        exp_u8 = ((raw[:, :, :3] * raw[:, :, 3:4] + (1.0 - raw[:, :, 3:4]) * bg) * 255.0).astype(np.uint8)
        assert cam.alpha_mask is None
        assert torch.equal(cam.original_image, torch.from_numpy(exp_u8.transpose(2, 0, 1)).float() / 255.0)

    s_args = types.SimpleNamespace(resolution=2, white_background=False, data_device="cpu", cache_images_uint8=True)
    cam = loadCam(s_args, 0, info, 1.0, True, False)
    assert cam.world_view_transform is loadCam(s_args, 1, info, 1.0, True, False).world_view_transform
    assert (cam.image_width, cam.image_height) == (12, 8)
    pts_w = np.random.default_rng(2).normal(size=(128, 3))
    pts_c = (rot_w2c @ pts_w.T).T + t_w2c
    pts_w, pts_c = pts_w[pts_c[:, 2] > 0.5], pts_c[pts_c[:, 2] > 0.5]
    assert len(pts_c) > 20
    hom = torch.tensor(np.c_[pts_w, np.ones(len(pts_w))], dtype=torch.float64) @ cam.full_proj_transform.cpu().double()
    ndc = hom[:, :2] / hom[:, 3:4]
    u, v = ((ndc[:, 0] + 1.0) * cam.image_width - 1.0) * 0.5, ((ndc[:, 1] + 1.0) * cam.image_height - 1.0) * 0.5
    assert float((u - torch.tensor((focal / 2.0) * pts_c[:, 0] / pts_c[:, 2] + cx / 2.0 - 0.5)).abs().max()) < 1e-4
    assert float((v - torch.tensor((focal / 2.0) * pts_c[:, 1] / pts_c[:, 2] + cy / 2.0 - 0.5)).abs().max()) < 1e-4
    assert np.allclose(cam.camera_center.cpu().numpy(), -rot_w2c.T @ t_w2c, atol=1e-5)


def test_train_parser_help():
    import train

    parser, _, _, _ = train._build_parser()
    help_text = parser.format_help()
    assert "--dynamic" in help_text and "--verified_growth" in help_text
    assert "23%" in help_text and "cycle[s % 11]" in help_text
    assert "(4D models: 3)" in help_text and "--feature_lr" not in help_text


def _assert_exits(fn, *needles):
    try:
        fn()
    except SystemExit as exc:
        msg = str(exc)
        for needle in needles:
            assert needle in msg, f"expected {needle!r} in {msg!r}"
    else:
        raise AssertionError(f"expected SystemExit containing {needles!r}")


def test_review_guards(tmp):
    import argparse
    import train
    from flash4dgs.config.arguments import OptimizationParams
    from scripts.data import prebuild_frame_cache
    from flash4dgs.training.opacity import OpacityController
    from flash4dgs.training.options import validate_training_options
    from flash4dgs.training.resume import reconcile_restored_csa

    # 1. validate_training_options requires sh_degree == 3.
    _assert_exits(
        lambda: validate_training_options(types.SimpleNamespace(dynamic=True, sh_degree=2), types.SimpleNamespace()),
        "--sh_degree", "3",
    )
    assert validate_training_options(types.SimpleNamespace(dynamic=True, sh_degree=3), types.SimpleNamespace()) == 1

    # 3. Resumed Mip filters must match CLI; equal values keep bound cameras.
    _assert_exits(
        lambda: train._check_restored_mip_filters(
            types.SimpleNamespace(mip_kernel_size=0.1, mip_filter_3d=True),
            types.SimpleNamespace(mip_kernel_size=-1.0, mip_filter_3d=False),
        ),
        "0.1", "True", "pass the same options",
    )
    mip_model = types.SimpleNamespace(mip_kernel_size=0.1, mip_filter_3d=True, mip_cameras=["cam0"])
    train._check_restored_mip_filters(mip_model, types.SimpleNamespace(mip_kernel_size=0.1, mip_filter_3d=True))
    assert mip_model.mip_cameras == ["cam0"]

    # 4. Verified growth refuses resuming a checkpoint without csa_levels.
    g_no_lv = types.SimpleNamespace(csa_levels=None, csa_storage="dense")
    sched = types.SimpleNamespace(csa_on=True, active_sh_adam=False, appearance_only=False)
    _assert_exits(lambda: reconcile_restored_csa(g_no_lv, types.SimpleNamespace(), sched, 5000), "per-Gaussian levels")

    # 6. feature_lr is removed from OptimizationParams.
    opt_parser = argparse.ArgumentParser()
    opt_group = OptimizationParams(opt_parser)
    assert not hasattr(opt_group, "feature_lr") and "--feature_lr" not in opt_parser.format_help()
    assert hasattr(opt_group, "lowfeature_lr") and hasattr(opt_group, "highfeature_lr")

    # 7. prebuild_frame_cache stops on a scene without points3d.ply and continues to no other.
    s1, s2 = os.path.join(tmp, "scene_a"), os.path.join(tmp, "scene_b")
    os.makedirs(s1)
    os.makedirs(s2)
    _assert_exits(lambda: prebuild_frame_cache.main([s1, s2]), "prepare the scene first")
    assert not os.path.exists(os.path.join(s1, "points3d.ply")) and not os.path.exists(os.path.join(s2, "points3d.ply"))

    # 9. opacity_reset_interval == 0 disables periodic resets and size threshold without ZeroDivisionError.
    op_opt = types.SimpleNamespace(
        opacity_max=0.0, opacity_reset_interval=0, opacity_decay_visible=0.0, opacity_decay=0.0,
        iterations=1000, densify_from_iter=500, densify_until_iter=1000, densification_interval=100,
    )
    ctrl = OpacityController(op_opt, types.SimpleNamespace(white_background=False), None, False, False, ())
    assert not ctrl.should_reset(600, op_opt, False) and ctrl.should_reset(500, op_opt, True)
    assert train._densify_size_threshold(600, op_opt) is None
    assert train._densify_size_threshold(3100, types.SimpleNamespace(opacity_reset_interval=3000)) == 20


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp_dir:
        test_knn()
        test_ply(tmp_dir)
        test_sh()
        test_compositing_and_camera(tmp_dir)
        test_review_guards(tmp_dir)
    test_train_parser_help()
    print("ALL DATA HELPER TESTS PASSED")
