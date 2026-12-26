"""Numerical and contract tests for the 4D batch Gaussian rasterizer against a double-precision reference.

Run from any directory without PYTHONPATH:
    python external/batch-rast/test_kernel.py [names of checks]
"""
import ctypes
import gc
import math
import os
import sys
from types import SimpleNamespace
from typing import NamedTuple

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))
for _path in (_HERE, _ROOT):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import torch  # noqa: E402

if not torch.cuda.is_available():
    print("test_kernel requires a CUDA GPU.", file=sys.stderr)
    sys.exit(1)

try:
    import diff_gaussian_rasterization_batch as batch  # noqa: E402
except Exception as _exc:
    print(f"test_kernel requires the built diff_gaussian_rasterization_batch extension: {_exc}", file=sys.stderr)
    sys.exit(1)

from fused_ssim import fused_ssim  # noqa: E402

import batch_render  # noqa: E402
from batch_step import BatchStep, add_densification_stats, step_gradients  # noqa: E402
from scene.gaussian_model import GaussianModel  # noqa: E402
from utils.graphics_utils import getProjectionMatrix  # noqa: E402

NAMES = ("_xyz", "_t", "_scaling", "_scaling_t", "_rotation", "_rotation_r", "_opacity", "_features_dc")
BACKGROUND = torch.tensor([0.1, 0.4, 0.8], dtype=torch.float32, device="cuda")
BLACK = torch.zeros(3, dtype=torch.float32, device="cuda")
PIPE = SimpleNamespace()

SH_C0 = 0.28209479177387814
SH_C1 = 0.4886025119029199
SH_C2 = (
    1.0925484305920792,
    -1.0925484305920792,
    0.31539156525252005,
    -1.0925484305920792,
    0.5462742152960396,
)
SH_C3 = (
    -0.5900435899266435,
    2.890611442640554,
    -0.4570457994644658,
    0.3731763325901154,
    -0.4570457994644658,
    1.445305721320277,
    -0.5900435899266435,
)
LEVEL_ROWS = (0, 3, 8, 15, 31, 47)


class DoubleResult(NamedTuple):
    image: torch.Tensor
    axis_ratio: torch.Tensor
    visible: torch.Tensor
    counts: torch.Tensor
    ndc: torch.Tensor
    lam_max: torch.Tensor


# ---- Helpers: options, scenes, cameras, and kernel wrappers ----------------


def training_args():
    """Minimal training options naming only fields read by GaussianModel.training_setup."""
    return SimpleNamespace(
        percent_dense=0.01,
        position_lr_init=0.00016,
        position_lr_final=0.0000016,
        position_lr_delay_mult=0.01,
        position_lr_max_steps=30_000,
        opacity_lr=0.05,
        scaling_lr=0.005,
        rotation_lr=0.001,
        fastgs_unstride_sh=True,
    )


def every_level(n):
    return torch.arange(n, device="cuda").remainder(6).to(torch.uint8)


def no_level(n):
    return torch.zeros(n, dtype=torch.uint8, device="cuda")


def relative(a, b):
    return float((a.double() - b.double()).abs().mean() / b.double().abs().mean().clamp_min(1e-30))


def raises(message, call):
    try:
        call()
    except (RuntimeError, ValueError) as error:
        assert message in str(error), f"expected {message!r} in {str(error)!r}"
    else:
        raise AssertionError(f"no error raised containing {message!r}")


def clear_grads(model):
    for name in (*NAMES, "_features_rest", "_sh_packed"):
        param = getattr(model, name, None)
        if isinstance(param, torch.nn.Parameter):
            param.grad = None


def make_model(n, spread, scale, opacity, levels, seed=0, scale_range=0.6):
    """n random 4D Gaussians in a box of half-size `spread` around the origin."""
    torch.manual_seed(seed)
    model = GaussianModel(3, gaussian_dim=4, time_duration=(0.0, 1.0), rot_4d=True, sh_degree_t=2)
    model.spatial_lr_scale = 1.0
    spread_t = torch.as_tensor(spread, device="cuda", dtype=torch.float32)
    values = {
        "_xyz": (torch.rand(n, 3, device="cuda") * 2.0 - 1.0) * spread_t,
        "_t": torch.rand(n, 1, device="cuda") * 1.4 - 0.2,
        "_scaling": math.log(scale) + scale_range * torch.randn(n, 3, device="cuda"),
        "_scaling_t": math.log(0.4) + 0.5 * torch.randn(n, 1, device="cuda"),
        "_rotation": torch.randn(n, 4, device="cuda"),
        "_rotation_r": torch.randn(n, 4, device="cuda"),
        "_opacity": opacity + torch.randn(n, 1, device="cuda"),
        "_features_dc": 0.8 * torch.randn(n, 1, 3, device="cuda"),
        "_features_rest": 0.08 * torch.randn(n, 47, 3, device="cuda"),
    }
    # Bias 4D rotations near identity so most splats do not tilt purely into time.
    for name in ("_rotation", "_rotation_r"):
        values[name][:, 0] += 3.0
    for name, value in values.items():
        setattr(model, name, torch.nn.Parameter(value.contiguous().requires_grad_(True)))
    model.max_radii2D = torch.zeros(n, device="cuda")
    model.training_setup(training_args())
    model.csa_init_levels(levels(n))
    return model


def make_crowd(n, spread, scale, opacity, levels=no_level, seed=0):
    """Equal-scale axis-aligned Gaussians alive across all test timestamps."""
    model = make_model(n, spread, scale, 0.0, levels, seed=seed, scale_range=0.0)
    with torch.no_grad():
        model._scaling_t.fill_(math.log(10.0))
        model._opacity.fill_(math.log(opacity / (1.0 - opacity)))
        unit = torch.tensor([1.0, 0.0, 0.0, 0.0], device="cuda")
        model._rotation.copy_(unit)
        model._rotation_r.copy_(unit)
    return model


def make_dim_scene(levels=every_level):
    """400 splats behind two large opaque splats that leave roughly 0.2-0.4% transmittance."""
    model = make_model(400, 1.0, 0.25, 0.0, levels, scale_range=0.2)
    with torch.no_grad():
        model._xyz[:2] = torch.tensor([[0.0, 0.0, -2.0], [0.0, 0.0, -2.1]], device="cuda")
        model._scaling[:2] = math.log(5.0)
        model._scaling_t[:2] = math.log(10.0)
        model._opacity[:2] = 3.0
    return model


def make_camera(width, height, yaw, time, distance=4.0, fov_x=0.9, stretch=1.0, centre=(0.0, 0.0)):
    c, s = math.cos(yaw), math.sin(yaw)
    fov_y = 2.0 * math.atan(math.tan(fov_x * 0.5) * height / width * stretch)
    view = torch.tensor(
        [[c, 0.0, s, 0.1], [0.0, 1.0, 0.0, -0.05], [-s, 0.0, c, distance], [0.0, 0.0, 0.0, 1.0]],
        dtype=torch.float32,
        device="cuda",
    ).T.contiguous()
    projection = getProjectionMatrix(0.01, 100.0, fov_x, fov_y, *centre).T.contiguous().cuda()
    return SimpleNamespace(
        image_width=int(width),
        image_height=int(height),
        FoVx=float(fov_x),
        FoVy=float(fov_y),
        time=float(time),
        image_name=f"view_{yaw:.2f}_{time:.2f}",
        world_view_transform=view,
        full_proj_transform=view @ projection,
        camera_center=view.inverse()[3, :3].contiguous(),
    )


def default_cameras(width=250, height=187):
    return [make_camera(width, height, yaw, time) for yaw, time in ((0.0, 0.2), (0.5, 0.9), (-0.4, 0.0), (2.9, 0.55))]


def smooth_weights(cameras, seed=5):
    """Smooth-plus-noise pixel gradients mimicking a real photometric loss."""
    torch.manual_seed(seed)
    h, w = cameras[0].image_height, cameras[0].image_width
    coarse = torch.randn(len(cameras), 3, 24, 32, device="cuda")
    weights = torch.nn.functional.interpolate(coarse, (h, w), mode="bilinear")
    return (weights + 0.3 * torch.randn_like(weights)) / (3.0 * h * w)


def draw(model, cameras, depth_scale=4.0, missing_rows=0, background=BACKGROUND, **filters):
    if model._features_rest.grad is not None:
        model._features_rest.grad = None
    compact = model.csa_compact_sh()
    assert compact is not None, "test model must support csa_compact_sh()"
    cap = batch_render.level_cap(model)
    duration = batch_render.time_duration(model)
    return batch.draw(
        batch.camera_views(cameras, background.device),
        cameras[0].image_height,
        cameras[0].image_width,
        [getattr(model, name) for name in NAMES],
        compact.rows[missing_rows:],
        compact.levels,
        compact.row_ptr,
        cap,
        duration,
        float(model.fastgs_mult),
        depth_scale,
        background.tolist(),
        **filters,
    )


def complete_draw(model, cameras, depth_scale=4.0, background=BACKGROUND, **filters):
    for _ in range(6):
        images = draw(model, cameras, depth_scale=depth_scale, background=background, **filters)
        if batch.complete():
            return images
    raise AssertionError("the pair room never sufficed")


def batched(model, cameras, weights, depth_scale=4.0, background=BACKGROUND, **filters):
    for attempt in range(6):
        images = draw(model, cameras, depth_scale=depth_scale, background=background, **filters)
        images.grad = weights
        gradients, rest, statistics = batch.backward(images)
        if batch.complete():
            return images.detach(), gradients + [rest], statistics, attempt
    raise AssertionError("the pair room never sufficed")


def busy():
    """Keep the GPU occupied ~100 ms so subsequent stream work must wait."""
    work = torch.rand(8192, 8192, device="cuda")
    for _ in range(4):
        work @ work


# ---- Double-precision reference renderer -----------------------------------


def quaternion_product(p, q):
    """Hamilton product of (w, x, y, z) quaternions."""
    a, u, b, v = p[..., :1], p[..., 1:], q[..., :1], q[..., 1:]
    return torch.cat([a * b - (u * v).sum(-1, keepdim=True), a * v + b * u + torch.linalg.cross(u, v)], dim=-1)


def principal_axes(rotation, rotation_r):
    """(n, 4, 4): column k is axis k in (x, y, z, t); stored quaternions are (w, z, y, x)."""
    left, right = (
        (q * (q * q).sum(dim=-1, keepdim=True).clamp_min(1e-24).rsqrt())[:, None, [0, 3, 2, 1]]
        for q in (rotation, rotation_r)
    )
    units = torch.eye(4, dtype=rotation.dtype, device=rotation.device)[None, [1, 2, 3, 0]].expand(len(rotation), 4, 4)
    conjugate = right * torch.tensor([1.0, -1.0, -1.0, -1.0], dtype=rotation.dtype, device=rotation.device)
    turned = quaternion_product(quaternion_product(conjugate.expand_as(units), units), left.expand_as(units))
    return turned[..., [1, 2, 3, 0]].transpose(1, 2)


def clamped_rays(model, cameras):
    """Mask of Gaussians whose projected centre lies beyond 1.3 * tan(FoV/2) in at least one view."""
    s = torch.exp(torch.cat([model._scaling, model._scaling_t], dim=1)).double()
    m = s[:, None] * principal_axes(model._rotation.double(), model._rotation_r.double())
    drift = (m[:, :3] * m[:, 3:4]).sum(2) / (m[:, 3] ** 2).sum(1, keepdim=True)
    clamped = torch.zeros(len(s), dtype=torch.bool, device="cuda")
    for camera in cameras:
        mean = model._xyz.double() + (float(camera.time) - model._t.double()) * drift
        p = torch.cat([mean, torch.ones_like(mean[:, :1])], dim=1) @ camera.world_view_transform[:, :3].double()
        limit = torch.tensor([1.3 * math.tan(camera.FoVx * 0.5), 1.3 * math.tan(camera.FoVy * 0.5)],
                             dtype=torch.float64, device="cuda")
        safe_z = torch.where(p[:, 2:3] > 0.2, p[:, 2:3], torch.ones_like(p[:, 2:3]))
        clamped |= (p[:, 2] > 0.2) & ((p[:, :2] / safe_z).abs() > limit).any(1)
    return clamped


def _sh_rest_basis(dirs):
    """15-term real SH rest basis (l = 1..3) matching instantgs/common/gaussian.cuh."""
    x, y, z = dirs[:, 0], dirs[:, 1], dirs[:, 2]
    xx, yy, zz = x * x, y * y, z * z
    xy, yz, xz = x * y, y * z, x * z
    return torch.stack((
        SH_C1 * (-y),
        SH_C1 * z,
        SH_C1 * (-x),
        SH_C2[0] * xy,
        SH_C2[1] * yz,
        SH_C2[2] * (2.0 * zz - xx - yy),
        SH_C2[3] * xz,
        SH_C2[4] * (xx - yy),
        SH_C3[0] * (y * (3.0 * xx - yy)),
        SH_C3[1] * (xy * z),
        SH_C3[2] * (y * (4.0 * zz - xx - yy)),
        SH_C3[3] * (z * (2.0 * zz - 3.0 * xx - 3.0 * yy)),
        SH_C3[4] * (x * (4.0 * zz - xx - yy)),
        SH_C3[5] * (z * (xx - yy)),
        SH_C3[6] * (x * (xx - 3.0 * yy)),
    ), dim=1)


def _eval_color_double(xyz, t, dc, keep, camera, rest, levels, row_ptr, level_cap, time_duration, override_color):
    if override_color is not None:
        return override_color[keep].clamp(min=0.0)
    result = SH_C0 * dc[keep, 0]
    if rest is not None and rest.shape[0] > 0 and level_cap > 0 and keep.numel() > 0:
        eff_l = levels[keep].to(torch.long).clamp(0, int(level_cap))
        if bool((eff_l > 0).any()):
            campos = camera.camera_center.to(dtype=xyz.dtype, device=xyz.device)
            delta = xyz[keep] - campos[None]
            inv_len = (delta * delta).sum(dim=-1, keepdim=True).clamp_min(1e-24).rsqrt()
            dirs = delta * inv_len
            b15 = _sh_rest_basis(dirs)
            omega = (2.0 * math.pi) / float(time_duration)
            theta = omega * (float(camera.time) - t[keep, 0])
            c1 = torch.cos(theta)
            c2 = 2.0 * c1 * c1 - 1.0
            basis47 = torch.cat(
                (b15, (SH_C0 * c1).unsqueeze(1), c1[:, None] * b15, (SH_C0 * c2).unsqueeze(1), c2[:, None] * b15),
                dim=1,
            )
            row_table = torch.tensor(LEVEL_ROWS, dtype=torch.long, device=xyz.device)
            n_used = row_table[eff_l]
            slots = torch.arange(47, dtype=torch.long, device=xyz.device)[None]
            valid = slots < n_used[:, None]
            flat_idx = (row_ptr[keep].to(torch.long)[:, None] + slots).clamp(max=rest.shape[0] - 1)
            coeffs = torch.where(valid[:, :, None], rest[flat_idx], 0.0)
            result = result + (basis47[:, :, None] * coeffs).sum(dim=1)
    return (result + 0.5).clamp(min=0.0)


def draw_double(
    parameters,
    camera,
    rest=None,
    levels=None,
    row_ptr=None,
    level_cap=0,
    time_duration=1.0,
    background=BACKGROUND,
    smoothing=None,
    mip_variance=-1.0,
    marked=None,
    override_color=None,
):
    """Double-precision 4D Gaussian renderer matching instantgs/fourd and instantgs/rasterizer."""
    double, W, H = torch.float64, camera.image_width, camera.image_height
    xyz, t, scaling, scaling_t, rotation, rotation_r, opacity, dc = parameters
    device = xyz.device
    n = xyz.shape[0]

    s = torch.exp(torch.cat([scaling, scaling_t], dim=1))
    m = s[:, None] * principal_axes(rotation, rotation_r)
    cov = m @ m.transpose(1, 2)
    dt = float(camera.time) - t[:, 0]
    cov_tt = cov[:, 3, 3]
    cov_xt = cov[:, :3, 3]
    marginal = torch.exp(-0.5 * dt * dt / cov_tt)
    mean = xyz + (dt / cov_tt)[:, None] * cov_xt
    w = m[:, :3] - (cov_xt / cov_tt[:, None])[:, :, None] * m[:, 3:4]

    shrink = torch.ones(n, dtype=double, device=device)
    if smoothing is not None:
        f = smoothing.to(dtype=double, device=device).reshape(-1).clamp_min(0.0)
        filtered = torch.cat([w, f[:, None, None] * torch.eye(3, dtype=double, device=device)], dim=2)
        det_v = torch.linalg.det(w @ w.transpose(1, 2))
        det_vf = torch.linalg.det(filtered @ filtered.transpose(1, 2))
        shrink = torch.where(f > 0.0, (det_v.clamp_min(0.0) / det_vf.clamp_min(1e-300)).sqrt(), shrink)
        w = filtered

    view = camera.world_view_transform.to(dtype=double, device=device).T
    proj = camera.full_proj_transform.to(dtype=double, device=device).T
    homogeneous = torch.cat([mean, torch.ones_like(t)], dim=1)
    p = homogeneous @ view[:3].T
    c = homogeneous @ proj.T
    tan_x, tan_y = math.tan(camera.FoVx * 0.5), math.tan(camera.FoVy * 0.5)
    safe_hw = torch.where(c[:, 3].abs() > 1e-12, c[:, 3], torch.ones_like(c[:, 3]))
    ndc = torch.stack([c[:, 0] / safe_hw, c[:, 1] / safe_hw], dim=1)
    if ndc.requires_grad:
        ndc.retain_grad()
    px = 0.5 * ((ndc[:, 0] + 1.0) * W - 1.0)
    py = 0.5 * ((ndc[:, 1] + 1.0) * H - 1.0)

    safe_z = torch.where(p[:, 2] > 0.2, p[:, 2], torch.ones_like(p[:, 2]))
    cx = (p[:, 0] / safe_z).clamp(-1.3 * tan_x, 1.3 * tan_x)
    cy = (p[:, 1] / safe_z).clamp(-1.3 * tan_y, 1.3 * tan_y)
    row0 = (W / (2.0 * tan_x) / safe_z)[:, None] * (view[0, :3] - cx[:, None] * view[2, :3])
    row1 = (H / (2.0 * tan_y) / safe_z)[:, None] * (view[1, :3] - cy[:, None] * view[2, :3])
    u0 = torch.einsum("ni,nik->nk", row0, w)
    u1 = torch.einsum("ni,nik->nk", row1, w)
    s0_xx, s0_xy, s0_yy = (u0 * u0).sum(1), (u0 * u1).sum(1), (u1 * u1).sum(1)
    added = 0.3 if mip_variance < 0.0 else float(mip_variance)
    A, B, C = s0_xx + added, s0_xy, s0_yy + added
    det = A * C - B * B
    if mip_variance >= 0.0:
        det_s0 = (s0_xx * s0_yy - s0_xy * s0_xy).clamp_min(0.0)
        shrink = shrink * (det_s0 / det.clamp_min(1e-300)).sqrt()
    peak = torch.sigmoid(opacity[:, 0]) * marginal * shrink

    middle = 0.5 * (A + C)
    half = ((A - C) ** 2 * 0.25 + B * B).sqrt()
    lam_max = (middle + half).detach()
    axis_ratio = ((middle + half) / (middle - half).clamp_min(1e-300)).sqrt().detach()

    alive = (marginal > 0.05) & (p[:, 2] > 0.2) & (c[:, 3].abs() > 0.0) & (det > 0.0) & (peak > 0.0)
    keep = alive.nonzero()[:, 0]
    keep = keep[p[keep, 2].argsort(stable=True)]

    visible = torch.zeros(n, dtype=torch.bool, device=device)
    counts = torch.zeros(n, dtype=torch.int64, device=device)
    bg = background.to(dtype=double, device=device)
    if keep.numel() == 0:
        anchor = sum((param.sum() * 0.0 for param in parameters if param.requires_grad), torch.tensor(0.0, dtype=double, device=device))
        if rest is not None and rest.requires_grad:
            anchor = anchor + rest.sum() * 0.0
        if override_color is not None and override_color.requires_grad:
            anchor = anchor + override_color.sum() * 0.0
        return DoubleResult(bg[:, None, None].expand(3, H, W).clone() + anchor, axis_ratio, visible, counts, ndc, lam_max)

    y, x = torch.meshgrid(torch.arange(H, dtype=double, device=device), torch.arange(W, dtype=double, device=device), indexing="ij")
    dx = px[keep, None] - x.flatten()[None]
    dy = py[keep, None] - y.flatten()[None]
    safe_det = det[keep, None].clamp_min(1e-300)
    a, b, d = C[keep, None] / safe_det, -B[keep, None] / safe_det, A[keep, None] / safe_det
    alpha = peak[keep, None] * torch.exp(-0.5 * (a * dx * dx + 2.0 * b * dx * dy + d * dy * dy))
    alpha = torch.where(alpha.detach() >= 1.0 / 255.0, alpha, 0.0).clamp(max=0.99)
    after = torch.cumprod(1.0 - alpha, dim=0)
    live = after.detach() >= 1e-4  # Stop before blending any splat leaving transmittance < 1e-4.
    weight = alpha * torch.cat([torch.ones_like(alpha[:1]), after[:-1]], dim=0) * live
    color = _eval_color_double(xyz, t, dc, keep, camera, rest, levels, row_ptr, level_cap, time_duration, override_color)
    through = torch.where(live, 1.0 - alpha, 1.0).prod(dim=0)
    visible[keep] = (weight.detach() > 0.0).any(dim=1)
    if marked is not None:
        counts[keep] = ((weight.detach() > 0.0) & marked.flatten()[None]).sum(dim=1)
    image = (color.T @ weight + bg[:, None] * through).reshape(3, H, W)
    return DoubleResult(image, axis_ratio, visible, counts, ndc, lam_max)


def run_double_batch(model, cameras, weights, background=BACKGROUND, smoothing=None, mip_variance=-1.0):
    """Run draw_double over cameras, accumulating gradients on 8 parameters + compact SH rest."""
    if model._features_rest.grad is not None:
        model._features_rest.grad = None
    compact = model.csa_compact_sh()
    assert compact is not None
    cap = batch_render.level_cap(model)
    duration = batch_render.time_duration(model)
    params = [getattr(model, name).detach().double().requires_grad_() for name in NAMES]
    rest_d = compact.rows.detach().double().requires_grad_()
    n = params[0].shape[0]
    images = []
    ratio = torch.zeros(n, dtype=torch.float64, device="cuda")
    seen = torch.zeros(n, dtype=torch.bool, device="cuda")
    screen_norm = torch.zeros(n, dtype=torch.float64, device="cuda")
    max_lam = torch.zeros(n, dtype=torch.float64, device="cuda")
    for camera, weight in zip(cameras, weights):
        res = draw_double(
            params,
            camera,
            rest=rest_d,
            levels=compact.levels,
            row_ptr=compact.row_ptr,
            level_cap=cap,
            time_duration=duration,
            background=background,
            smoothing=smoothing,
            mip_variance=mip_variance,
        )
        (res.image * weight.double()).sum().backward()
        images.append(res.image.detach())
        ratio = torch.maximum(ratio, torch.where(res.visible, res.axis_ratio, 0.0))
        seen = seen | res.visible
        max_lam = torch.maximum(max_lam, torch.where(res.visible, res.lam_max, 0.0))
        if res.ndc.grad is not None:
            screen_norm = screen_norm + res.ndc.grad.norm(dim=1)
    grads = [p.grad.detach() for p in params] + [rest_d.grad.detach() if rest_d.grad is not None else torch.zeros_like(rest_d)]
    radii = torch.where(seen, torch.ceil(3.0 * max_lam.sqrt()), 0.0).to(torch.int64)
    return torch.stack(images), grads, ratio, seen, compact, screen_norm, radii


def bucket_grad_errors(truth_grads, got_grads, compact, picked, skipped=()):
    """Return (median_dict, mean_dict) for the 8 params and active SH rest rows over `picked`."""
    med_err, mean_err = {}, {}
    for name, truth, got in zip(NAMES, truth_grads[:8], got_grads[:8]):
        key = name.strip("_")
        if key in skipped:
            continue
        assert torch.isfinite(got).all(), f"{key} gradient is not finite"
        t_sel = truth[picked].flatten(1)
        g_sel = got.double().reshape(truth.shape)[picked].flatten(1)
        size = t_sel.norm(dim=1)
        nonzero = size > 0.0
        if bool(nonzero.any()):
            med_err[key] = float(((g_sel[nonzero] - t_sel[nonzero]).norm(dim=1) / size[nonzero]).median())
            mean_err[key] = float((g_sel - t_sel).abs().mean() / t_sel.abs().mean().clamp_min(1e-30))
    truth_rest, got_rest = truth_grads[8], got_grads[8]
    assert torch.isfinite(got_rest).all(), "rest gradient is not finite"
    if truth_rest.numel() > 0 and "rest" not in skipped:
        n = truth_grads[0].shape[0]
        lengths = (compact.row_ptr[1:] - compact.row_ptr[:-1]).long()
        owners = torch.repeat_interleave(torch.arange(n, device="cuda"), lengths)
        t_sq = torch.zeros(n, dtype=torch.float64, device="cuda")
        d_sq = torch.zeros(n, dtype=torch.float64, device="cuda")
        t_sq.index_add_(0, owners, (truth_rest ** 2).sum(dim=1))
        d_sq.index_add_(0, owners, ((got_rest.double() - truth_rest) ** 2).sum(dim=1))
        active = picked & (t_sq > 0.0)
        if bool(active.any()):
            med_err["rest"] = float((d_sq[active].sqrt() / t_sq[active].sqrt()).median())
            row_sel = picked[owners]
            if bool(row_sel.any()) and truth_rest[row_sel].abs().sum() > 0.0:
                mean_err["rest"] = float(
                    (got_rest.double()[row_sel] - truth_rest[row_sel]).abs().mean()
                    / truth_rest[row_sel].abs().mean().clamp_min(1e-30)
                )
    return med_err, mean_err


def judge_against_double(
    model,
    cameras,
    weights,
    med_limit,
    mean_limit,
    thin_med_limit=0.05,
    thin_mean_limit=0.15,
    image_limit=3e-4,
    background=BACKGROUND,
    smoothing=None,
    mip_variance=-1.0,
    skipped=(),
    check_fp32=True,
    overall_mean_only=False,
):
    """Compare batch forward+backward against draw_double and assert image & gradient bounds."""
    model.fastgs_mult = 1.0  # Keep every pixel above 1/255 so tile bounds match draw_double.
    truth_img, truth_grads, ratio, seen, compact, _, _ = run_double_batch(
        model, cameras, weights, background=background, smoothing=smoothing, mip_variance=mip_variance
    )
    got_img, got_grads, _, _ = batched(
        model, cameras, weights, background=background, smoothing=smoothing, mip_variance=mip_variance
    )
    diff = (got_img.double() - truth_img).abs()
    img_mean, img_max = float(diff.mean()), float(diff.max())
    assert img_mean < image_limit, f"image mean error {img_mean:.2e} >= {image_limit:.2e}"
    if check_fp32:
        assert (got_img != got_img.half()).float().mean() > 0.5, "image only has FP16 precision"

    if overall_mean_only:
        all_mask = torch.ones_like(seen)
        _, mean_all = bucket_grad_errors(truth_grads, got_grads, compact, all_mask, skipped=skipped)
        worst_mean = max(mean_all.values()) if mean_all else 0.0
        assert worst_mean < mean_limit, f"overall mean grad error {worst_mean:.2e} >= {mean_limit:.2e}: {mean_all}"
        return img_mean, img_max, 0.0, worst_mean, 0.0, 0.0

    med_normal = mean_normal = med_thin = mean_thin = 0.0
    for low, high, m_lim, mn_lim, is_thin in (
        (1.0, 100.0, med_limit, mean_limit, False),
        (100.0, float("inf"), thin_med_limit, thin_mean_limit, True),
    ):
        picked = seen & (ratio >= low) & (ratio < high)
        if int(picked.sum()) < 5:
            continue
        med_d, mean_d = bucket_grad_errors(truth_grads, got_grads, compact, picked, skipped=skipped)
        w_med = max(med_d.values()) if med_d else 0.0
        w_mean = max(mean_d.values()) if mean_d else 0.0
        if is_thin:
            med_thin, mean_thin = w_med, w_mean
        else:
            med_normal, mean_normal = w_med, w_mean
        assert w_med < m_lim, f"ratio [{low}, {high}) median grad error {w_med:.2e} >= {m_lim:.2e}: {med_d}"
        if mn_lim is not None:
            assert w_mean < mn_lim, f"ratio [{low}, {high}) mean grad error {w_mean:.2e} >= {mn_lim:.2e}: {mean_d}"
    return img_mean, img_max, med_normal, mean_normal, med_thin, mean_thin


# ---- Check functions (each prints one line of numbers and asserts) ---------


def check_precision_views():
    """Images and all 8 parameter + SH gradients across 1 to 4 views with different times."""
    cameras = default_cameras(250, 187)
    model = make_model(250, 1.0, 0.05, 0.0, every_level, scale_range=0.2)
    worst = [0.0, 0.0, 0.0, 0.0]
    for views in (1, 2, 3, 4):
        w = smooth_weights(cameras[:views], seed=5 + views)
        im, ix, md, mn, _, _ = judge_against_double(model, cameras[:views], w, 5e-3, 1.5e-2)
        worst = [max(a, b) for a, b in zip(worst, (im, ix, md, mn))]
    # Also verify no-SH-row model (level 0 everywhere).
    plain = make_model(250, 1.0, 0.05, 0.0, no_level, scale_range=0.2)
    im, ix, md, mn, _, _ = judge_against_double(plain, cameras[:2], smooth_weights(cameras[:2], seed=9), 5e-3, 1.5e-2)
    worst = [max(a, b) for a, b in zip(worst, (im, ix, md, mn))]
    print(f"precision_views (1..4 views, SH 0..5): img mean {worst[0]:.1e} max {worst[1]:.1e} | "
          f"grad med {worst[2]:.1e} mean {worst[3]:.1e}", flush=True)


def check_precision_lenses():
    """Non-tile-multiple image sizes and off-centre principal points with distinct FoV/stretch."""
    model = make_model(250, 1.0, 0.05, 0.0, every_level, scale_range=0.2)
    cases = (
        default_cameras(137, 99)[:2],
        default_cameras(311, 203)[:2],
        [
            make_camera(250, 187, 0.0, 0.2, fov_x=0.9, stretch=1.1, centre=(0.2, -0.1)),
            make_camera(250, 187, 0.5, 0.9, fov_x=0.6, stretch=0.9, centre=(-0.15, 0.25)),
        ],
    )
    worst = [0.0, 0.0, 0.0, 0.0]
    for idx, cams in enumerate(cases):
        im, ix, md, mn, _, _ = judge_against_double(model, cams, smooth_weights(cams, seed=10 + idx), 5e-3, 1.5e-2)
        worst = [max(a, b) for a, b in zip(worst, (im, ix, md, mn))]
    print(f"precision_lenses (137x99, 311x203, off-centre): img mean {worst[0]:.1e} max {worst[1]:.1e} | "
          f"grad med {worst[2]:.1e} mean {worst[3]:.1e}", flush=True)


def check_precision_needles():
    """Long thin splats judged against double precision, split by axis ratio 1..100 and 100..inf."""
    cameras = default_cameras(250, 187)[:2]
    needles = make_model(400, 1.0, 0.03, 0.0, every_level, seed=1, scale_range=3.0)
    im, ix, md_n, mn_n, md_t, mn_t = judge_against_double(
        needles, cameras, smooth_weights(cameras, seed=5),
        med_limit=1.5e-2, mean_limit=5e-2, thin_med_limit=5e-2, thin_mean_limit=1.5e-1,
    )
    assert md_t > 0.0, "expected at least 5 thin splats with axis ratio >= 100"
    print(f"precision_needles: img mean {im:.1e} max {ix:.1e} | ratio 1..100 med {md_n:.1e} mean {mn_n:.1e} | "
          f"ratio 100..inf med {md_t:.1e} mean {mn_t:.1e}", flush=True)


def check_precision_crowd():
    """Dim crowd behind opaque splats, opaque stacks, deep tile-split (coloured & black bg), max-alpha splat."""
    cams = default_cameras(250, 187)[:2]
    w2 = smooth_weights(cams, seed=5)
    im_d, _, md_d, mn_d, _, _ = judge_against_double(
        make_dim_scene(every_level), cams, w2, med_limit=3e-2, mean_limit=1e-1, image_limit=3e-4,
    )
    # Opaque stacks where pixels hit T < 1e-4 early across split and unsplit tiles.
    mn_stack = 0.0
    for n in (200, 300):
        stack = make_model(n, 1.0, 2.0, 3.0, every_level, seed=n)
        _, _, _, mn_s, _, _ = judge_against_double(
            stack, cams, w2, med_limit=1.0, mean_limit=5e-2, image_limit=1e-3, overall_mean_only=True,
        )
        mn_stack = max(mn_stack, mn_s)
    # Deep tile-split scene (> 256 splats in central tiles -> multi-block split) on coloured and black bg.
    deep_cams = default_cameras(137, 99)[:2]
    deep_w = smooth_weights(deep_cams, seed=7)
    deep = make_model(1_200, (0.12, 0.12, 0.5), 0.02, -4.8, every_level, seed=2)
    im_c, _, _, mn_c, _, _ = judge_against_double(
        deep, deep_cams, deep_w, med_limit=1.0, mean_limit=1e-1, image_limit=5e-4,
        background=BACKGROUND, overall_mean_only=True,
    )
    im_b, _, _, mn_b, _, _ = judge_against_double(
        deep, deep_cams, deep_w, med_limit=1.0, mean_limit=1e-1, image_limit=5e-4,
        background=BLACK, check_fp32=False, overall_mean_only=True,
    )
    # Single splat above alpha clamp 0.99: colour grad is exact while saturated geometry grads vanish.
    sat = make_crowd(1, 0.1, 20.0, 0.9999)
    sat.fastgs_mult = 1.0
    t_img, t_grads, _, _, _, _, _ = run_double_batch(sat, cams, w2)
    g_img, g_grads, _, _ = batched(sat, cams, w2)
    sat_img = float((g_img.double() - t_img).abs().mean())
    sat_dc = relative(g_grads[7], t_grads[7])
    assert sat_img < 1e-3 and sat_dc < 5e-3, f"max-alpha splat off: img {sat_img:.2e}, dc {sat_dc:.2e}"
    print(f"precision_crowd: dim img {im_d:.1e} med {md_d:.1e} mean {mn_d:.1e} | stack mean {mn_stack:.1e} | "
          f"deep col/blk img {im_c:.1e}/{im_b:.1e} mean {mn_c:.1e}/{mn_b:.1e} | max-alpha dc {sat_dc:.1e}", flush=True)


def check_precision_lifetimes():
    """Gaussians outliving the scene 300x against double precision, plus 1e-11 instant splats."""
    cameras = default_cameras(250, 187)[:2]
    lasting = make_model(350, 1.0, 0.05, 0.0, every_level, scale_range=0.2)
    with torch.no_grad():
        lasting._scaling_t.fill_(math.log(300.0))
    # dL/d(scaling_t) is nearly zero here (cancelling remainder of large terms), matching reference.
    im, _, md, mn, _, _ = judge_against_double(
        lasting, cameras, smooth_weights(cameras, seed=5),
        med_limit=1e-2, mean_limit=3e-2, skipped=("scaling_t",),
    )
    instant = make_crowd(200, 1.0, 0.05, 0.5)
    with torch.no_grad():
        instant._t.fill_(cameras[0].time)
        instant._scaling_t.fill_(math.log(1e-11))
    w_inst = torch.randn(1, 3, 187, 250, device="cuda") / (3.0 * 187 * 250)
    grads = batched(instant, cameras[:1], w_inst)[1]
    assert all(torch.isfinite(g).all() for g in grads), "instant-splat gradients are not finite"
    assert grads[0].any(), "instant splats were not drawn"
    print(f"precision_lifetimes: 300x img {im:.1e} med {md:.1e} mean {mn:.1e} | 1e-11 finite xyz norm "
          f"{float(grads[0].norm()):.1e}", flush=True)


def check_precision_huge():
    """25x spears, clamped-ray large splats, cameras among Gaussians, and >16-tile-row large splats."""
    cameras = default_cameras(250, 187)
    spears = make_crowd(60, 1.0, 1e-3, 0.88)
    with torch.no_grad():
        spears._scaling[:, 0] = math.log(100.0)
        spears._rotation.copy_(torch.randn(60, 4, device="cuda"))
        spears._rotation_r.copy_(spears._rotation)  # Equal quaternions rotate space without tilting into time.
    im_sp, _, _, _, md_sp, mn_sp = judge_against_double(
        spears, cameras[:2], smooth_weights(cameras[:2], seed=5),
        med_limit=0.3, mean_limit=None, thin_med_limit=0.3, thin_mean_limit=None, image_limit=2e-3,
    )
    # Clamped rays: centres far outside 1.3 * tan(FoV/2), judged directly against double precision.
    large = make_model(300, 1.0, 2.0, -2.0, every_level, seed=0)
    large.fastgs_mult = 1.0
    torch.manual_seed(5)
    w_clamp = torch.randn(len(cameras), 3, 187, 250, device="cuda") / (3.0 * 187 * 250)
    _, t_grads, _, _, compact, _, _ = run_double_batch(large, cameras, w_clamp)
    _, g_grads, _, _ = batched(large, cameras, w_clamp)
    picked = clamped_rays(large, cameras)
    assert int(picked.sum()) > 10, f"too few clamped rays ({int(picked.sum())}) to judge"
    _, clamp_err = bucket_grad_errors(t_grads, g_grads, compact, picked)
    worst_clamp = max(clamp_err.values())
    assert worst_clamp < 2e-2, f"clamped-ray mean grad error {worst_clamp:.2e} >= 2e-2: {clamp_err}"
    # Cameras inside the cloud (near-plane clipping).
    among_cams = [make_camera(250, 187, yaw, 0.2, distance=1.0) for yaw in (0.0, 0.5)]
    among = make_model(300, 1.0, 0.04, 0.0, every_level, seed=4, scale_range=0.2)
    im_am, _, md_am, mn_am, _, _ = judge_against_double(
        among, among_cams, smooth_weights(among_cams, seed=6), med_limit=1e-2, mean_limit=3e-2, image_limit=5e-4,
    )
    # > 16 tile rows on 1352x1014: 3 draws exercise the dedicated uncounted large-splat emit kernel.
    big_cams = [make_camera(1352, 1014, yaw, 0.2) for yaw in (0.0, 0.5)]
    w_big = torch.randn(2, 3, 1014, 1352, device="cuda") / (3.0 * 1014 * 1352)
    big_diff = 0.0
    for seed in (0, 0, 3):
        big = make_model(300, 1.0, 2.0, -2.0, every_level, seed=seed)
        got_big, grads_big, _, _ = batched(big, big_cams, w_big)
        assert all(torch.isfinite(g).all() for g in grads_big)
        if seed == 3:
            singles = torch.cat([batched(big, [c], w_big[i:i + 1])[0] for i, c in enumerate(big_cams)], dim=0)
            big_diff = float((got_big - singles).abs().max())
            assert big_diff < 1e-3 and float((got_big - singles).abs().mean()) < 1e-5, (
                f"large-image multi-view differs from single-view by max {big_diff:.2e}"
            )
    print(f"precision_huge: spears img {im_sp:.1e} med {md_sp:.1e} mean {mn_sp:.1e} | "
          f"clamped ({int(picked.sum())}) mean {worst_clamp:.1e} | among img {im_am:.1e} med {md_am:.1e} | "
          f"1352x1014 diff {big_diff:.1e}", flush=True)


def check_depth_ordering():
    """Thin depth slab ordered from front and back against double precision, plus depth_scale invariance."""
    slab = make_model(300, (1.0, 1.0, 3e-4), 0.04, 0.0, every_level, scale_range=0.2)
    with torch.no_grad():
        slab._t.fill_(0.5)
    cams_small = [make_camera(250, 187, yaw, 0.5) for yaw in (0.0, math.pi)]
    im, _, md, mn, _, _ = judge_against_double(
        slab, cams_small, smooth_weights(cams_small, seed=5), med_limit=1e-2, mean_limit=3e-2, image_limit=1e-3,
    )
    # Depth scale only places sort-key quantization steps: tie-ranking must keep images bit-identical.
    wide_slab = make_model(10_000, (1.0, 1.0, 3e-4), 0.02, 0.0, every_level, scale_range=0.2)
    with torch.no_grad():
        wide_slab._t.fill_(0.5)
    cams_wide = [make_camera(1000, 748, yaw, 0.5) for yaw in (0.0, math.pi)]
    zeros = torch.zeros(2, 3, 748, 1000, device="cuda")
    ref = batched(wide_slab, cams_wide, zeros, depth_scale=4.0)[0]
    bad_pixels = 0
    for scale in (0.004, 0.4, 4000.0):
        img = batched(wide_slab, cams_wide, zeros, depth_scale=scale)[0]
        bad_pixels += int((img != ref).any(dim=1).sum())
    assert bad_pixels == 0, f"{bad_pixels} pixels depended on depth_scale"
    print(f"depth_ordering: slab img {im:.1e} med {md:.1e} mean {mn:.1e} | depth_scale 0.004..4000 diff {bad_pixels} px",
          flush=True)


def check_statistics():
    """backward() ViewStatistics vs single-view draws (exact views/radii, close screen_norm) and double precision."""
    cameras = [
        make_camera(250, 187, 0.0, 0.2, fov_x=0.9, stretch=1.1, centre=(0.15, -0.1)),
        make_camera(250, 187, 0.5, 0.9, fov_x=0.7, stretch=0.95, centre=(-0.1, 0.2)),
        make_camera(250, 187, -0.4, 0.0),
        make_camera(250, 187, 2.9, 0.55),
    ]
    # Part 1: multi-view vs single-view consistency on 4,000 mixed-level splats (views/radii exact).
    big = make_model(4_000, 1.0, 0.025, 0.0, every_level)
    w4 = smooth_weights(cameras, seed=11)
    single_norm = torch.zeros(4_000, dtype=torch.float32, device="cuda")
    single_views = torch.zeros(4_000, dtype=torch.int32, device="cuda")
    single_radii = torch.zeros(4_000, dtype=torch.int32, device="cuda")
    for i, cam in enumerate(cameras):
        _, _, st, _ = batched(big, [cam], w4[i:i + 1])
        single_norm = single_norm + st.screen_norm
        single_views = single_views + st.views
        single_radii = torch.maximum(single_radii, st.radii)
    images = complete_draw(big, cameras)
    drawn_views = batch.drawn(images).sum(dim=0).to(torch.int32)
    images.grad = w4
    _, _, batch_stats = batch.backward(images)
    assert batch.complete()
    assert torch.equal(batch_stats.views, single_views), "multi-view views != sum of single-view views"
    assert torch.equal(batch_stats.views, drawn_views), "backward views != drawn().sum(0)"
    assert torch.equal(batch_stats.radii, single_radii), "multi-view radii != max of single-view radii"
    # Colours and transmittances are FP16 and crowded tiles split into other blocks in a multi-view draw,
    # so screen_norm rounding differs slightly (~2e-4) from summing four single-view draws.
    norm_sv = relative(batch_stats.screen_norm, single_norm)
    assert norm_sv < 1e-3, f"multi-view screen_norm differs from single-view sum by {norm_sv:.2e}"

    # Part 2: screen_norm and radii judged directly against double precision.
    small = make_model(300, 1.0, 0.05, 0.0, every_level, scale_range=0.2)
    small.fastgs_mult = 1.0
    w_small = smooth_weights(cameras[:3], seed=12)
    _, _, _, seen, _, truth_norm, _ = run_double_batch(small, cameras[:3], w_small)
    # Kernel radii include every drawn view; the reference only counts views with a blended pixel.
    small_radii = torch.zeros(300, dtype=torch.int32, device="cuda")
    radii_max_diff = 0
    for i, cam in enumerate(cameras[:3]):
        w_view = w_small[i:i + 1]
        _, _, _, seen_v, _, _, truth_r = run_double_batch(small, [cam], w_view)
        _, _, st_v = batched(small, [cam], w_view)[:3]
        assert bool(seen_v.any()), f"view {i} saw no splats"
        diff_v = int((st_v.radii[seen_v].long() - truth_r[seen_v]).abs().max())
        assert diff_v <= 1, f"view {i} radius differed from double precision by {diff_v} px"
        radii_max_diff = max(radii_max_diff, diff_v)
        small_radii = torch.maximum(small_radii, st_v.radii)
    _, _, got_stats = batched(small, cameras[:3], w_small)[:3]
    norm_d_mean = relative(got_stats.screen_norm[seen], truth_norm[seen])
    norm_nz = seen & (truth_norm > 0.0)
    norm_d_med = float(
        ((got_stats.screen_norm[norm_nz].double() - truth_norm[norm_nz]).abs() / truth_norm[norm_nz]).median()
    )
    assert norm_d_med < 5e-3 and norm_d_mean < 1e-2, f"screen_norm vs double off: med {norm_d_med:.2e}, mean {norm_d_mean:.2e}"
    assert torch.equal(got_stats.radii, small_radii), "3-view radii != max of single-view radii"
    print(f"statistics: sv views/radii exact, norm {norm_sv:.1e} | double norm med {norm_d_med:.1e} mean {norm_d_mean:.1e} "
          f"radii max {radii_max_diff} px (3v exact)", flush=True)


def check_counts():
    """count_blended & drawn per view vs double precision and single-view, mask algebra, life cutoff, cameras."""
    cameras = default_cameras(250, 187)
    torch.manual_seed(3)
    h, w = cameras[0].image_height, cameras[0].image_width
    mask4 = torch.rand(4, h, w, device="cuda") < 0.3
    mask4[:, h // 3:h // 2, w // 4:w // 2] = True
    mask4[:, h // 2:h // 2 + 20] = False

    # 1. Multi-view vs double precision, exact single-view equality, mask algebra, and backward non-interference.
    model = make_model(250, 1.0, 0.05, 0.0, every_level, scale_range=0.2)
    model.fastgs_mult = 1.0
    images = complete_draw(model, cameras)
    counts = batch.count_blended(images, mask4)
    drawn = batch.drawn(images)
    assert counts.dtype == torch.int32 and counts.shape == (4, 250)
    assert drawn.dtype == torch.bool and drawn.shape == (4, 250)
    assert not counts[~drawn].any(), "undrawn splat has non-zero count"
    assert torch.equal(batch.count_blended(images, mask4.to(torch.uint8) * 7), counts), "non-zero uint8 mask mismatch"
    everything = batch.count_blended(images, torch.ones_like(mask4))
    assert torch.equal(everything, counts + batch.count_blended(images, ~mask4)), "complementary masks do not sum to full"
    assert not batch.count_blended(images, torch.zeros_like(mask4)).any(), "zero mask produced non-zero counts"
    weights = smooth_weights(cameras, seed=13)
    images.grad = weights.clone()
    after, rest, stats = batch.backward(images)
    assert torch.equal(stats.views, drawn.sum(dim=0).to(torch.int32)), "drawn() and backward() disagree"
    plain, again = (batched(model, cameras, weights)[1] for _ in range(2))
    changed, usual = (max(relative(a, b) for a, b in zip(other, plain) if b.numel()) for other in (after + [rest], again))
    assert changed < 1e-5 + 3.0 * usual, f"counting perturbed gradients by {changed:.2e} (atomic noise {usual:.2e})"

    single_counts = torch.cat([batch.count_blended(complete_draw(model, [c]), mask4[i:i + 1]) for i, c in enumerate(cameras)])
    assert torch.equal(counts, single_counts), "multi-view counts != stacked single-view counts"
    params_d = [getattr(model, name).detach().double() for name in NAMES]
    truth_counts = torch.stack([draw_double(params_d, c, marked=m).counts for c, m in zip(cameras, mask4)])
    err_round = float((counts.long() - truth_counts).abs().sum() / truth_counts.sum().clamp_min(1))
    assert err_round <= 2e-3, f"round counts off double precision by {err_round:.2e}"

    # render(..., metric_map=..., get_flag=True) matches count_blended.
    with torch.no_grad():
        rendered_counts = batch_render.render(cameras[0], model, PIPE, BACKGROUND, metric_map=mask4[0].int(), get_flag=True)[
            "accum_metric_counts"
        ]
    assert torch.equal(rendered_counts, counts[0]), "render(metric_map) != count_blended"

    # 2. Opaque stack & deep tile-split (ending and non-ending) counts against double precision.
    deep_cams = default_cameras(137, 99)[:2]
    deep_mask = torch.rand(2, 99, 137, device="cuda") < 0.4
    worst_deep = 0.0
    for sc in (
        make_model(250, 1.0, 2.0, 3.0, every_level, seed=20),
        make_model(900, (0.12, 0.12, 0.5), 0.1, -3.0, every_level, seed=21),
        make_model(1_100, (0.12, 0.12, 0.5), 0.02, -4.8, every_level, seed=22),
    ):
        sc.fastgs_mult = 1.0
        got_c = batch.count_blended(complete_draw(sc, deep_cams), deep_mask)
        p_d = [getattr(sc, name).detach().double() for name in NAMES]
        tr_c = torch.stack([draw_double(p_d, c, marked=m).counts for c, m in zip(deep_cams, deep_mask)])
        err_c = float((got_c.long() - tr_c).abs().sum() / tr_c.sum().clamp_min(1))
        worst_deep = max(worst_deep, err_c)
        assert err_c <= 2e-2, f"opaque/deep counts off double precision by {err_c:.2e}"

    # 3. Exact 0.05 temporal life threshold.
    life_model = make_model(4_000, 1.0, 0.03, 3.0, no_level)
    scales = torch.exp(torch.cat([life_model._scaling, life_model._scaling_t], dim=1)).double()
    life = (scales * principal_axes(life_model._rotation.double(), life_model._rotation_r.double())[:, 3]).norm(dim=1)
    t_weight = torch.tensor([0.04995, 0.05005], dtype=torch.float64, device="cuda").repeat(2_000)
    life_model._t.data = (cameras[0].time - (-2.0 * t_weight.log()).sqrt() * life).float()[:, None]
    life_drawn = batch.drawn(complete_draw(life_model, cameras[:1]))[0]
    dead_drawn, alive_drawn = int(life_drawn[0::2].sum()), int(life_drawn[1::2].sum())
    assert dead_drawn == 0 and alive_drawn > 600, f"life cutoff 0.05 failed: {dead_drawn} dead, {alive_drawn} alive"

    # 4. Camera tensor layouts (contiguous, strided with NaN padding, CPU, float64) and in-place move.
    cam_names = ("world_view_transform", "full_proj_transform", "camera_center")

    def copy_cam(cam, device="cuda", dtype=torch.float32, spread=False):
        wv, fp, cc = (getattr(cam, name).to(device=device, dtype=dtype).contiguous().clone() for name in cam_names)
        if spread:
            pad = torch.full((3, 4, 4), math.nan, device=device, dtype=dtype)
            pad[1] = wv.T
            wv = pad.permute(1, 2, 0).contiguous()[..., 1].T
            fp = fp.T.contiguous().T
            cc = torch.stack([cc, cc * math.nan], dim=1)[:, 0]
        return SimpleNamespace(**{**vars(cam), **dict(zip(cam_names, (wv, fp, cc)))})

    cam_model = make_model(8_000, 1.0, 0.02, 0.0, every_level)
    cam_w = smooth_weights(cameras, seed=14)
    truth_img, plain_g, _, _ = batched(cam_model, cameras, cam_w)
    cam_usual = max(relative(a, b) for a, b in zip(batched(cam_model, cameras, cam_w)[1], plain_g))
    for label, opts in (
        ("contiguous", {}),
        ("spread", {"spread": True}),
        ("cpu", {"device": "cpu"}),
        ("float64", {"dtype": torch.float64}),
    ):
        img_c, g_c, _, _ = batched(cam_model, [copy_cam(c, **opts) for c in cameras], cam_w)
        assert torch.equal(img_c, truth_img), f"camera layout {label}: image changed"
        diff_g = max(relative(a, b) for a, b in zip(g_c, plain_g))
        assert diff_g < 1e-5 + 3.0 * cam_usual, f"camera layout {label}: grad diff {diff_g:.2e} (noise {cam_usual:.2e})"
    moved, other = copy_cam(cameras[0]), cameras[1]
    with torch.no_grad():
        frozen = batch_render.freeze(cam_model, PIPE, BACKGROUND)
        first, second = frozen(moved).clone(), frozen(copy_cam(other))
        for name in cam_names:
            getattr(moved, name).copy_(getattr(other, name))
        moved.time = other.time
        assert torch.equal(frozen(moved), second) and not torch.equal(first, second), "in-place camera move ignored"
    print(f"counts: round err {err_round:.1e} deep/opaque {worst_deep:.1e} | sv exact | "
          f"life 0.04995/0.05005 {dead_drawn}/{alive_drawn} | 4 cam layouts exact", flush=True)


def check_filters():
    """3D smoothing and 2D Mip variance (alone and combined) on small, needles, and long-lived splats."""
    cameras = default_cameras(250, 187)[:2]
    weights = smooth_weights(cameras, seed=5)
    small = make_model(300, 1.0, 0.012, 0.0, every_level, scale_range=0.5)
    thin = make_model(300, 1.0, 0.02, 0.0, every_level, seed=1, scale_range=2.5)
    lasting = make_model(300, 1.0, 0.05, 0.0, every_level, scale_range=0.2)
    with torch.no_grad():
        lasting._scaling_t.fill_(math.log(30.0))
    torch.manual_seed(6)
    smoothing = (torch.rand(300, device="cuda") * 0.03).contiguous()

    cases = (
        ("none", small, None, -1.0, 5e-3, 1.5e-2),
        ("2D", small, None, 0.5, 5e-3, 1.5e-2),
        ("3D", small, smoothing, -1.0, 5e-3, 1.5e-2),
        ("both", small, smoothing, 0.2, 5e-3, 1.5e-2),
        ("thin-2D", thin, None, 0.5, 2e-2, 6e-2),
        ("thin-both", thin, smoothing, 0.2, 2e-2, 6e-2),
        ("long-both", lasting, smoothing, 0.2, 5e-2, 1.5e-1),
    )
    worst_img = worst_med = worst_render = 0.0
    for tag, model, sm, mip, m_lim, mn_lim in cases:
        im, _, md_n, _, md_t, _ = judge_against_double(
            model, cameras, weights, med_limit=m_lim, mean_limit=mn_lim,
            thin_med_limit=max(m_lim, 5e-2), thin_mean_limit=max(mn_lim, 1.5e-1),
            smoothing=sm, mip_variance=mip,
        )
        worst_img = max(worst_img, im)
        worst_med = max(worst_med, md_n, md_t)
        # Verify batch_render.render forwards mip_kernel_size and filter_3D identically.
        model.mip_kernel_size, model.mip_filter_3d, model.filter_3D = mip, sm is not None, sm
        with torch.no_grad():
            via_render = torch.stack([batch_render.render(c, model, PIPE, BACKGROUND)["render"] for c in cameras])
            via_draw = complete_draw(model, cameras, smoothing=sm, mip_variance=mip)
        model.mip_kernel_size, model.mip_filter_3d, model.filter_3D = -1.0, False, None
        rdiff = float((via_render - via_draw).abs().max())
        worst_render = max(worst_render, rdiff)
        assert rdiff < 1e-4, f"filters ({tag}): render() forwarded different filters (diff {rdiff:.2e})"
    print(f"filters (7 cases, 3D/2D/both): worst img {worst_img:.1e} grad med {worst_med:.1e} | "
          f"render() max diff {worst_render:.1e}", flush=True)


def check_settings():
    """level_cap, override_color, backgrounds, and model settings in render() and freeze() vs double precision."""
    camera = default_cameras(250, 187)[0]
    model = make_model(300, 1.0, 0.05, 0.0, every_level, scale_range=0.2)
    model.fastgs_mult = 1.0
    w1 = smooth_weights([camera], seed=15)[0]

    def double_img(bg=BACKGROUND, scale_mod=1.0, override=None):
        params = [getattr(model, name).detach().double() for name in NAMES]
        if scale_mod != 1.0:
            log_m = math.log(scale_mod)
            params[2] = params[2] + log_m
            params[3] = params[3] + log_m
        clear_grads(model)
        compact = model.csa_compact_sh()
        sm = model.get_filter_3D() if model.mip_filter_3d else None
        return draw_double(
            params,
            camera,
            rest=compact.rows.detach().double(),
            levels=compact.levels,
            row_ptr=compact.row_ptr,
            level_cap=batch_render.level_cap(model),
            time_duration=batch_render.time_duration(model),
            background=bg,
            smoothing=sm,
            mip_variance=float(model.mip_kernel_size),
            override_color=None if override is None else override.detach().double(),
        ).image

    # 1. Level caps 0..5: images match double precision, freeze == render, inactive rows get zero grad.
    worst_cap_img = 0.0
    row_grid = torch.arange(47, device="cuda")[None]
    counts_t = torch.tensor(LEVEL_ROWS, device="cuda")
    for deg, deg_t in ((0, 0), (1, 0), (2, 0), (3, 0), (3, 1), (3, 2)):
        model.active_sh_degree, model.active_sh_degree_t = deg, deg_t
        clear_grads(model)
        out = batch_render.render(camera, model, PIPE, BACKGROUND)
        (out["render"] * w1).sum().backward()
        with torch.no_grad():
            frozen = batch_render.freeze(model, PIPE, BACKGROUND)(camera)
        assert torch.equal(frozen, out["render"].detach()), f"freeze != render at SH ({deg}, {deg_t})"
        eff_l = model.csa_levels.long().clamp(max=batch_render.level_cap(model))
        above = row_grid >= counts_t[eff_l][:, None]
        if bool(above.any()):
            assert model._features_rest.grad[above].abs().max() == 0.0, f"rows above cap ({deg}, {deg_t}) got grad"
        err = float((out["render"].detach().double() - double_img()).abs().mean())
        worst_cap_img = max(worst_cap_img, err)
        assert err < 5e-4, f"level_cap ({deg}, {deg_t}) image error {err:.2e}"
    model.active_sh_degree, model.active_sh_degree_t = 3, 2

    # 2. override_color image & gradient against double precision.
    torch.manual_seed(16)
    colors = torch.rand(300, 3, device="cuda")
    with torch.no_grad():
        ov_img = batch_render.render(camera, model, PIPE, BACKGROUND, override_color=colors)["render"]
        ov_err = float((ov_img.double() - double_img(override=colors)).abs().mean())
    assert ov_err < 5e-4, f"override_color image error {ov_err:.2e}"
    c_leaf = torch.ones(300, 3, device="cuda", requires_grad=True)
    out_c = batch_render.render(camera, model, PIPE, BACKGROUND, override_color=c_leaf)["render"]
    got_ov_g = torch.autograd.grad((out_c * w1).sum(), c_leaf)[0]
    c_d = torch.ones(300, 3, dtype=torch.float64, device="cuda", requires_grad=True)
    t_ov_img = draw_double([getattr(model, name).detach().double() for name in NAMES], camera, override_color=c_d).image
    truth_ov_g = torch.autograd.grad((t_ov_img * w1.double()).sum(), c_d)[0]
    ov_grad_err = relative(got_ov_g, truth_ov_g)
    assert ov_grad_err < 1e-2, f"override_color grad error {ov_grad_err:.2e}"

    # 3. Backgrounds (coloured, black, and in-place mutation testing version cache) in render() and freeze().
    bg_mut = BACKGROUND.clone()
    worst_bg = 0.0
    for rgb in ((0.1, 0.4, 0.8), (0.0, 0.0, 0.0), (0.65, 0.2, 0.3)):
        bg_mut.copy_(torch.tensor(rgb, device="cuda"))
        with torch.no_grad():
            r_img = batch_render.render(camera, model, PIPE, bg_mut)["render"]
            f_img = batch_render.freeze(model, PIPE, bg_mut)(camera)
        assert torch.equal(f_img, r_img), f"freeze != render for background {rgb}"
        err = float((r_img.double() - double_img(bg=bg_mut)).abs().mean())
        worst_bg = max(worst_bg, err)
        assert err < 5e-4, f"background {rgb} image error {err:.2e}"

    # 4. Model settings changing the image in render() and freeze().
    with torch.no_grad():
        plain = batch_render.render(camera, model, PIPE, BACKGROUND)["render"]
    filters = (0.03 * torch.rand(300, device="cuda")).contiguous()
    setting_cases = (
        ("2D-mip", {"mip_kernel_size": 0.5}, 1.0),
        ("3D-smooth", {"mip_filter_3d": True, "filter_3D": filters}, 1.0),
        ("duration", {"time_duration": (0.5, 1.8)}, 1.0),
        ("sh-deg2", {"active_sh_degree": 2}, 1.0),
        ("scale-0.3", {}, 0.3),
        ("scale-1.7", {}, 1.7),
    )
    worst_set = 0.0
    for tag, edits, smod in setting_cases:
        saved = {k: getattr(model, k) for k in edits}
        for k, v in edits.items():
            setattr(model, k, v)
        with torch.no_grad():
            new = batch_render.render(camera, model, PIPE, BACKGROUND, scaling_modifier=smod)["render"]
            frozen = batch_render.freeze(model, PIPE, BACKGROUND, scaling_modifier=smod)(camera)
            truth = double_img(scale_mod=smod)
        for k, v in saved.items():
            setattr(model, k, v)
        err = float((new.double() - truth).abs().mean())
        effect = float((new - plain).abs().mean())
        worst_set = max(worst_set, err)
        assert torch.equal(frozen, new), f"setting {tag}: freeze != render"
        assert effect > 1e-4 and err < 5e-4 and err < 0.2 * effect, f"setting {tag}: err {err:.2e}, effect {effect:.2e}"

    # 5. Return dict contract, clamp_output, loss scaling (1e6), and dense probe bounds.
    with torch.no_grad():
        pkg = batch_render.render(camera, model, PIPE, BACKGROUND)
        assert not pkg["render"].requires_grad
        assert torch.equal(pkg["visibility_filter"][:, 0], (pkg["radii"] > 0).nonzero()[:, 0])
        assert batch_render.render(camera, model, PIPE, BACKGROUND, want_visibility=False)["visibility_filter"] is None
        clamped = batch_render.render(camera, model, PIPE, BACKGROUND, clamp_output=True)["render"]
        assert torch.equal(clamped, pkg["render"].clamp(0.0, 1.0))
        model.fastgs_mult = 0.5
        half_r = batch_render.render(camera, model, PIPE, BACKGROUND)["render"]
        half_f = batch_render.freeze(model, PIPE, BACKGROUND)(camera)
        assert torch.equal(half_f, half_r)
        model.fastgs_mult = 1.0

    leaves = [getattr(model, name) for name in NAMES] + [model._features_rest]
    target = torch.rand_like(pkg["render"])
    one = torch.autograd.grad((batch_render.render(camera, model, PIPE, BACKGROUND)["render"] - target).abs().mean(), leaves)
    big = torch.autograd.grad(
        (batch_render.render(camera, model, PIPE, BACKGROUND)["render"] - target).abs().mean() * 1e6, leaves
    )
    scale_err = max(relative(b / 1e6, a) for a, b in zip(one, big) if a.abs().sum() > 0)
    assert scale_err < 1e-3, f"1e6 loss scaling grad drift {scale_err:.2e}"

    probe_img = batch_render.render(camera, model, PIPE, BACKGROUND, csa_probe_next_band=True)["render"]
    probe_grad = torch.autograd.grad((probe_img - target).abs().mean(), model._features_rest)[0]
    lv = model.csa_levels.long()
    below, above = counts_t[lv], counts_t[(lv + 1).clamp(max=5)]
    assert probe_grad[row_grid >= above[:, None]].abs().max() == 0.0, "dense probe leaked above next level"
    assert probe_grad[(row_grid >= below[:, None]) & (row_grid < above[:, None])].abs().max() > 0.0, "dense probe empty"
    print(f"settings: cap img {worst_cap_img:.1e} | override img {ov_err:.1e} grad {ov_grad_err:.1e} | "
          f"bg {worst_bg:.1e} | 6 settings {worst_set:.1e} | 1e6 scale {scale_err:.1e}", flush=True)


def check_packed():
    """Packed CSR rows match dense storage on images, gradients, probing, level edits, and frozen detachment."""
    camera = default_cameras(250, 187)[0]
    dense = make_model(8_000, 1.0, 0.02, 0.0, every_level, seed=3)
    packed = make_model(8_000, 1.0, 0.02, 0.0, every_level, seed=3)
    packed.csa_pack_dense_storage()
    counts_t = torch.tensor(LEVEL_ROWS, device="cuda")
    row_grid = torch.arange(47, device="cuda")[None]
    torch.manual_seed(17)
    target = torch.rand(3, camera.image_height, camera.image_width, device="cuda")

    def rows_of(lv):
        return row_grid < counts_t[lv.long()][:, None]

    def compare(label, used, leaf, **opts):
        imgs, grads = [], []
        for m, r_leaf, extra in ((dense, dense._features_rest, opts), (dense, dense._features_rest, opts), (packed, leaf, {})):
            img = batch_render.render(camera, m, PIPE, BACKGROUND, **extra)["render"]
            imgs.append(img.detach())
            leaves = [getattr(m, name) for name in NAMES] + [r_leaf]
            gs = torch.autograd.grad((img - target).abs().mean(), leaves)
            if m is dense:
                assert gs[-1][~used].abs().max() == 0.0, f"packed ({label}): inactive dense row got grad"
                grads.append((*gs[:8], gs[-1][used]))
            else:
                grads.append(gs)
        assert torch.equal(imgs[2], imgs[0]), f"packed ({label}): image differs from dense"
        assert grads[2][-1].shape == grads[0][-1].shape, f"packed ({label}): SH row count differs"
        worst = 0.0
        for plain, again, got in zip(*grads):
            changed, usual = relative(got, plain), relative(again, plain)
            worst = max(worst, changed)
            assert changed < 1e-5 + 3.0 * usual, f"packed ({label}): grad diff {changed:.2e} (noise {usual:.2e})"
        return imgs[0], worst

    before, err_init = compare("as-is", rows_of(packed.csa_levels), packed._sh_packed)
    probe = packed.csa_begin_probe_packed()
    _, err_probe = compare("probe", rows_of((packed.csa_levels + 1).clamp(max=5)), probe, csa_probe_next_band=True)
    packed.csa_end_probe_packed()
    with torch.no_grad():
        for m in (dense, packed):
            assert torch.equal(batch_render.freeze(m, PIPE, BACKGROUND)(camera), before), "freeze() differs from render()"
    new_levels = (packed.csa_levels + 2) % 6
    new_rest = 0.08 * torch.randn_like(dense._features_rest)
    dense._features_rest.data.copy_(new_rest)
    dense.csa_init_levels(new_levels)
    packed.csa_init_levels_packed(new_levels, dense_source=new_rest)
    after, err_edit = compare("re-leveled", rows_of(new_levels), packed._sh_packed)
    assert not torch.equal(before, after), "level change had no effect on image"
    # freeze() on a dense model packs up to level_cap and detaches from _features_rest.
    dense.active_sh_degree, dense.active_sh_degree_t = 2, 0
    with torch.no_grad():
        frozen = batch_render.freeze(dense, PIPE, BACKGROUND)
        plain = batch_render.render(camera, dense, PIPE, BACKGROUND)["render"]
        dense._features_rest.data.zero_()
        assert torch.equal(frozen(camera), plain), "freeze() still reads mutated dense _features_rest"
    print(f"packed: images bit-exact | grad diff init {err_init:.1e} probe {err_probe:.1e} re-level {err_edit:.1e}", flush=True)


def check_freeze_lifecycle():
    """freeze() equals render() bit-for-bit before, inside, and after Gaussian life (dense & packed) + post-freeze grads."""
    torch.manual_seed(19)
    n = 300
    dense = make_model(n, 0.8, 0.05, 0.2, every_level, seed=19, scale_range=0.2)
    with torch.no_grad():
        # Confine all Gaussians near t=0.5 with tiny temporal scale so t=0.0 and t=1.0 are strictly dead.
        dense._t.copy_(torch.rand(n, 1, device="cuda") * 0.2 + 0.4)
        dense._scaling_t.copy_(torch.log(torch.rand(n, 1, device="cuda") * 0.02 + 0.02))
    packed = make_model(n, 0.8, 0.05, 0.2, every_level, seed=19, scale_range=0.2)
    with torch.no_grad():
        packed._t.copy_(dense._t)
        packed._scaling_t.copy_(dense._scaling_t)
    packed.csa_pack_dense_storage()

    cam_before = make_camera(250, 187, 0.0, 0.0)
    cam_mid = make_camera(250, 187, 0.0, 0.5)
    cam_after = make_camera(250, 187, 0.0, 1.0)
    w = smooth_weights([cam_mid], seed=20)[0]
    post_diff = 0.0
    for bg in (BACKGROUND, BLACK):
        bg_img = bg[:, None, None].expand(3, 187, 250)
        for tag, model in (("dense", dense), ("packed", packed)):
            clear_grads(model)
            pre = batch_render.render(cam_mid, model, PIPE, bg)["render"]
            (pre * w).sum().backward()
            pre_xyz = model._xyz.grad.detach().clone()
            with torch.no_grad():
                frozen = batch_render.freeze(model, PIPE, bg)
                for phase, cam, pure_bg in (("before", cam_before, True), ("mid", cam_mid, False), ("after", cam_after, True)):
                    normal = batch_render.render(cam, model, PIPE, bg)["render"]
                    frz = frozen(cam)
                    assert torch.equal(frz, normal), f"freeze != render ({tag}, {phase})"
                    assert torch.equal(frz, bg_img) == pure_bg, f"unexpected background state ({tag}, {phase})"
            clear_grads(model)
            post = batch_render.render(cam_mid, model, PIPE, bg)["render"]
            (post * w).sum().backward()
            sh_leaf = model._sh_packed if tag == "packed" else model._features_rest
            assert torch.equal(post.detach(), pre.detach()), f"post-freeze image changed ({tag})"
            assert model._xyz.grad.abs().sum() > 0.0 and sh_leaf.grad.abs().sum() > 0.0, f"missing post-freeze grads ({tag})"
            post_diff = max(post_diff, relative(model._xyz.grad, pre_xyz))
            assert post_diff < 1e-4, f"post-freeze grad drift {post_diff:.2e} ({tag})"
    print(f"freeze_lifecycle (before/mid/after, dense & packed, col & blk): bit-exact | post-freeze grad diff {post_diff:.1e}",
          flush=True)


def check_pair_room():
    """Pair-room overflow is announced by complete() and produces accurate images & gradients on the second draw."""
    cameras = default_cameras(250, 187)
    batch.release()
    small = make_model(400, 1.0, 0.001, 0.0, every_level, seed=1, scale_range=0.0)
    zeros = torch.zeros(4, 3, 187, 250, device="cuda")
    for _ in range(3):
        batched(small, cameras, zeros)
    larger = make_model(400, 1.0, 0.25, 0.0, every_level, seed=2, scale_range=0.2)
    larger.fastgs_mult = 1.0
    weights = smooth_weights(cameras, seed=21)
    first = draw(larger, cameras)
    assert not batch.complete(), "overflowing first draw was reported complete"
    second = draw(larger, cameras)
    second.grad = weights
    grads, rest, _ = batch.backward(second)
    assert batch.complete(), "second draw still overflowed pair room"
    assert not torch.equal(first.detach(), second.detach()), "overflowing draw was indistinguishable from complete draw"
    truth_img, truth_grads, ratio, seen, compact, _, _ = run_double_batch(larger, cameras, weights)
    im_err = float((second.detach().double() - truth_img).abs().mean())
    med_d, mean_d = bucket_grad_errors(truth_grads, grads + [rest], compact, seen & (ratio < 100.0))
    w_med, w_mean = max(med_d.values()), max(mean_d.values())
    assert im_err < 5e-4 and w_med < 1e-2 and w_mean < 3e-2, f"second draw inaccurate: img {im_err:.2e}, med {w_med:.2e}, mean {w_mean:.2e}"

    # Also exercise 20,000-splat pair-room growth as in the reference.
    batch.release()
    small20 = make_model(20_000, 1.0, 0.001, 0.0, every_level, seed=3)
    for _ in range(3):
        batched(small20, cameras, zeros)
    big20 = make_model(20_000, 1.0, 0.05, 0.0, every_level, seed=4)
    draw(big20, cameras)
    assert not batch.complete(), "20k overflowing draw was reported complete"
    img20 = draw(big20, cameras)
    assert batch.complete(), "20k second draw did not fit"
    sv20 = torch.cat([complete_draw(big20, [c]) for c in cameras], dim=0)
    diff20 = float((img20.detach() - sv20.detach()).abs().max())
    assert diff20 < 1e-3 and float((img20.detach() - sv20.detach()).abs().mean()) < 1e-5, (
        f"20k second draw differs from single-view by max {diff20:.2e}"
    )
    print(f"pair_room: overflow->redraw ok in 1 retry | img {im_err:.1e} grad med {w_med:.1e} mean {w_mean:.1e} | 20k diff {diff20:.1e}",
          flush=True)


def check_memory():
    """Module releases stale pair room, survives tight budgets, cleans up on backward OOM, and drops freed models."""
    batch.release()
    gc.collect()
    torch.cuda.empty_cache()

    cameras = [make_camera(1352, 1014, yaw, 0.2) for yaw in (0.0, 0.5)]
    weights = torch.zeros(2, 3, 1014, 1352, device="cuda")
    few = make_model(300, 1.0, 0.3, -2.0, every_level)
    many = make_model(20_000, 1.0, 0.02, 0.0, every_level)
    heavy = make_model(20_000, 1.0, 0.2, 0.0, every_level)

    def measure(*runs):
        batch.release()
        for model, count in runs:
            for _ in range(count):
                batched(model, cameras, weights)
        return torch.cuda.memory_allocated() / 2 ** 20

    alone = measure((many, 3))
    after_few = measure((few, 3), (many, 3))
    after_heavy = measure((heavy, 1), (many, 500))
    assert after_few < alone + 512, f"large-splat room kept: {after_few:.0f} vs {alone:.0f} MiB"
    assert after_heavy < alone + 512, f"heavy-draw room kept after 500 draws: {after_heavy:.0f} vs {alone:.0f} MiB"

    before = torch.cuda.get_per_process_memory_fraction() if hasattr(torch.cuda, "get_per_process_memory_fraction") else 1.0
    total = torch.cuda.get_device_properties(0).total_memory

    def fits(room_mib, exact):
        batch.release()
        torch.cuda.empty_cache()
        frac = (torch.cuda.memory_reserved() + room_mib * 2 ** 20) / total
        if frac > 1.0:
            return False
        torch.cuda.set_per_process_memory_fraction(frac)
        try:
            for _ in range(6):
                if exact:
                    batch.release()
                batched(heavy, cameras, weights)
        except torch.OutOfMemoryError:
            return False
        finally:
            torch.cuda.set_per_process_memory_fraction(before)
        return True

    room = next(r for r in range(256, 4608, 256) if fits(r, exact=True))
    assert fits(room + 64, exact=False), f"tight-budget fallback failed at {room + 64} MiB"

    # Backward OOM must release the draw's room and leave no pending draw.
    batch.release()
    free = torch.cuda.memory_allocated()
    images = draw(heavy, cameras)
    images.grad = weights
    torch.cuda.empty_cache()
    torch.cuda.set_per_process_memory_fraction(min(1.0, torch.cuda.memory_reserved() / total))
    filler = []
    try:
        raises("out of memory", lambda: [filler.append(torch.empty(2 ** 21, device="cuda")) for _ in range(4000)])
        raises("out of memory", lambda: batch.backward(images))
    finally:
        torch.cuda.set_per_process_memory_fraction(before)
        del images, filler
    assert torch.cuda.memory_allocated() < free + 2 ** 20, "failed backward kept draw memory"
    raises("nothing has been drawn", batch.complete)

    # Freed model must not be pinned by module caches.
    del few, many, heavy
    temp = make_model(200_000, 1.0, 0.002, 0.0, no_level)
    batched(temp, cameras, weights)
    size = sum(getattr(temp, name).numel() * 4 for name in (*NAMES, "_features_rest"))
    held = torch.cuda.memory_allocated()
    del temp
    gc.collect()
    freed = held - torch.cuda.memory_allocated()
    assert freed >= size, f"deleted model stayed pinned: freed {freed / 2**20:.0f} < {size / 2**20:.0f} MiB"
    batch.release()
    torch.cuda.empty_cache()
    print(f"memory: alone {alone:.0f} after_few {after_few:.0f} after_500 {after_heavy:.0f} MiB | "
          f"tight room {room} MiB | OOM+GC freed {freed / 2**20:.0f} MiB", flush=True)


def check_nothing_visible():
    """All Gaussians behind cameras or dead in time yield exact background and zero gradients/statistics."""
    model = make_model(2_000, 0.5, 0.02, 0.0, every_level)
    behind = [make_camera(250, 187, 0.0, 0.5, distance=-4.0)] * 2
    dead = [make_camera(250, 187, 0.0, 20.0, distance=4.0)] * 2
    ones = torch.ones(2, 3, 187, 250, device="cuda")
    mask = torch.ones(2, 187, 250, dtype=torch.bool, device="cuda")
    max_bg_err = 0.0
    for cams in (behind, dead):
        for bg in (BACKGROUND, BLACK):
            images = complete_draw(model, cams, background=bg)
            assert not batch.drawn(images).any(), "invisible scene reported drawn splats"
            assert not batch.count_blended(images, mask).any(), "invisible scene reported blended counts"
            images.grad = ones
            grads, rest, stats = batch.backward(images)
            assert batch.complete()
            err = float((images.detach() - bg[:, None, None]).abs().max())
            max_bg_err = max(max_bg_err, err)
            assert err < 1e-3, f"empty scene background error {err:.2e}"
            assert not any(g.any() for g in (*grads, rest)), "empty scene produced non-zero gradients"
            assert not any(v.any() for v in stats), "empty scene produced non-zero statistics"
    print(f"nothing_visible (behind & dead, col & blk): max bg err {max_bg_err:.1e} | all grads/stats/counts zero",
          flush=True)


def check_faults():
    """Error messages for stale images, faults, mutated tensors, wrong args, stream/CUDA isolation, and crowd limits."""
    cameras = default_cameras(250, 187)
    model = make_model(20_000, 1.0, 0.02, 0.0, every_level)
    ones = torch.ones(4, 3, 187, 250, device="cuda")
    mean = 1.0 / ones.numel()

    def step(factor):
        grads = batched(model, cameras, factor * mean * ones)[1]
        torch.cuda.synchronize()
        return [g / factor for g in grads]

    def same(a, b):
        return all((x - y).abs().sum() < 5e-3 * x.abs().sum().clamp_min(1e-30) for x, y in zip(a, b))

    base = step(1.0)
    older, newer = draw(model, cameras), draw(model, cameras)
    older.grad = newer.grad = mean * ones
    mask = torch.ones(4, 187, 250, dtype=torch.bool, device="cuda")
    raises("draw again", lambda: batch.backward(older))
    raises("draw again", lambda: batch.count_blended(older, mask))
    raises("draw again", lambda: batch.drawn(older))
    batch.backward(newer)
    raises("draw again", lambda: batch.backward(newer))

    for factor in (2.0 ** 14, 2.0 ** 17, 2.0 ** 28, float("nan")):
        raises("mean over the pixels", lambda f=factor: (step(f), step(1.0)))
    for factor in (1.0, 1.0 / 16.0, 4096.0):
        assert same(base, step(factor)), f"wrong gradients at factor {factor}"

    def trigger_fault():
        im = draw(model, cameras)
        im.grad = float("nan") * ones
        busy()
        batch.backward(im)

    trigger_fault()
    torch.cuda.synchronize()
    raises("mean over the pixels", batch.complete)
    raises("nothing has been drawn", batch.complete)
    trigger_fault()
    batch.release()
    step(1.0)

    # Mutated parameter or camera tensor between draw and backward.
    im = draw(model, cameras)
    im.grad = mean * ones
    with torch.no_grad():
        model._scaling.mul_(1.0)
    raises("changed since the draw", lambda: batch.backward(im))
    cam_copy = make_camera(250, 187, 0.0, 0.2)
    for attr in ("world_view_transform", "full_proj_transform", "camera_center"):
        im_c = complete_draw(model, [cam_copy])
        im_c.grad = torch.ones_like(im_c) / im_c.numel()
        getattr(cam_copy, attr).mul_(1.0)
        raises("changed since the draw", lambda: batch.backward(im_c))

    # Wrong arguments across batch.draw, batch_render, and BatchStep.
    raises("SH rows", lambda: draw(model, cameras, missing_rows=5))
    try:
        draw(model, cameras + cameras[:1])
    except (RuntimeError, ValueError):
        pass
    else:
        raise AssertionError("expected error for > MAX_VIEWS views")
    static = SimpleNamespace(gaussian_dim=3)
    raises("4D", lambda: batch_render.render(cameras[0], static, PIPE, BACKGROUND))
    raises("4D", lambda: batch_render.freeze(static, PIPE, BACKGROUND))
    raises("use_trained_exp", lambda: batch_render.render(cameras[0], model, PIPE, BACKGROUND, use_trained_exp=True))
    raises("unsupported render arguments", lambda: batch_render.render(cameras[0], model, PIPE, BACKGROUND, bogus=True))
    clear_grads(model)
    raises("compact_sh", lambda: batch_render.render(
        cameras[0], model, PIPE, BACKGROUND, compact_sh=model.csa_compact_sh(), csa_probe_next_band=True
    ))
    packed = make_model(64, 1.0, 0.05, 0.0, every_level)
    packed.csa_pack_dense_storage()
    raises("_csa_probe_packed", lambda: batch_render.render(cameras[0], packed, PIPE, BACKGROUND, csa_probe_next_band=True))
    packed.max_sh_degree = 2
    raises("--sh_degree 3", lambda: batch_render.render(cameras[0], packed, PIPE, BACKGROUND))
    raises("batch step expects", lambda: BatchStep(model, [cameras[0], make_camera(137, 99, 0.0, 0.2)], BACKGROUND, 0.2))
    del packed

    # Failed CUDA call from another library (Linux /proc/self/maps) and cross-stream isolation.
    if os.path.exists("/proc/self/maps"):
        with open("/proc/self/maps", encoding="utf-8") as maps:
            lib = next((line.split()[-1] for line in maps if "libcudart" in line), None)
        if lib is not None:
            cudart = ctypes.CDLL(lib)

            def failed_cuda():
                assert cudart.cudaMalloc(ctypes.byref(ctypes.c_void_p()), ctypes.c_size_t(1 << 50)), "2^50 allocated"

            real_fwd = batch._C.forward
            batch._C.forward = lambda *args: failed_cuda() or real_fwd(*args)
            try:
                batch.release()
                im_iso = draw(model, cameras)
            finally:
                batch._C.forward = real_fwd
            im_iso.grad = mean * ones
            failed_cuda()
            late, rest, _ = batch.backward(im_iso)
            assert same(base, late + [rest]), "external CUDA error disturbed draw"

    other_stream = torch.cuda.Stream(priority=-1)
    im_s = draw(model, cameras)
    im_s.grad = mean * ones
    busy()
    late, rest, _ = batch.backward(im_s)
    with torch.cuda.stream(other_stream):
        batched(model, cameras[::-1], mean * ones)
        torch.cuda.synchronize()
    assert same(base, late + [rest]), "cross-stream draw disturbed previous backward"
    del model

    # Crowd limits: > 131,070 Gaussians in one tile and > 2^28 total pairs.
    def crowd_step(m, cams):
        z = torch.zeros(len(cams), 3, cams[0].image_height, cams[0].image_width, device="cuda")
        res = batched(m, cams, z)
        torch.cuda.synchronize()
        return res

    tile = make_crowd(400_000, (0.08, 0.08, 0.1), 1e-4, 0.0045)
    with torch.no_grad():
        tile._xyz += torch.tensor([0.07, 0.2123, 0.0], device="cuda")
    raises("Gaussians of one tile", lambda: (crowd_step(tile, cameras[:1]), crowd_step(tile, cameras[:1])))
    del tile
    batch.release()
    torch.cuda.empty_cache()

    big_cams = [make_camera(1352, 1014, yaw, 0.2) for yaw in (0.0, 0.5, -0.4, 2.9)]
    huge_pairs = make_crowd(200_000, 0.1, 50.0, 0.5)
    free = torch.cuda.memory_allocated()
    raises("pair count", lambda: crowd_step(huge_pairs, big_cams))
    assert torch.cuda.memory_allocated() < free + 2 ** 25, "failed pair-count draw kept its memory"
    small_crowd = make_crowd(200_000, 0.1, 0.001, 0.5)
    for _ in range(3):
        crowd_step(small_crowd, big_cams)
    raises("pair count", lambda: crowd_step(huge_pairs, big_cams))
    mid_crowd = make_crowd(200_000, 1.0, 0.03, 0.5)
    for m, count in ((mid_crowd, 3), (small_crowd, 300)):
        for _ in range(count):
            crowd_step(m, big_cams)
    del mid_crowd
    held = torch.cuda.memory_allocated()
    draw(huge_pairs, big_cams)
    assert not batch.complete(), "impossible pair draw reported complete"
    for _ in range(3):
        crowd_step(small_crowd, big_cams)
    assert torch.cuda.memory_allocated() < held + 2 ** 26, "impossible draw restored large pair room"
    del huge_pairs, small_crowd
    batch.release()
    torch.cuda.empty_cache()
    print("faults: stale/overflow/NaN/mutated/args/stream/tile-crowd/pair-cap all raised cleanly (18 checks)", flush=True)


def check_step():
    """BatchStep with 1, 4, 5, 8 views vs per-view render()+loss: loss, grads, stats, bytes/floats, alpha_mask, finish."""
    yaws_times = (
        (0.0, 0.2), (0.5, 0.9), (-0.4, 0.0), (2.9, 0.55),
        (1.1, 0.35), (-1.2, 0.75), (2.1, 0.12), (-2.3, 0.85),
    )
    cameras = [make_camera(250, 187, yaw, time) for yaw, time in yaws_times]
    model = make_model(4_000, 1.0, 0.025, 0.0, every_level, seed=25)
    torch.manual_seed(26)
    u8_photos = [torch.randint(0, 256, (3, 187, 250), dtype=torch.uint8) for _ in cameras]
    flt_photos = [torch.rand(3, 187, 250, dtype=torch.float32) for _ in cameras]
    masks = [(torch.rand(1, 187, 250) > 0.25).float() for _ in cameras]
    lam = 0.2

    def configure(use_u8, mask_mode):
        for i, cam in enumerate(cameras):
            cam._gt_u8 = u8_photos[i] if use_u8 else None
            cam.original_image = flt_photos[i]
            if mask_mode == "all":
                cam.alpha_mask = masks[i]
            elif mask_mode == "mixed":
                cam.alpha_mask = masks[i] if (i % 2 == 0) else None
            else:
                cam.alpha_mask = None

    def grab_grads(m, compact):
        sh_leaf = compact.rows if compact is not None else (m._sh_packed if m.csa_storage == "packed" else m._features_rest)
        out = [getattr(m, name).grad.detach().clone() for name in NAMES] + [sh_leaf.grad.detach().clone()]
        clear_grads(m)
        if compact is not None:
            compact.rows.grad = None
        return out

    def compare_step(m, chosen, use_u8, mask_mode, use_compact):
        configure(use_u8, mask_mode)
        step = BatchStep(m, chosen, BACKGROUND, lam)
        m.batch_depth_scale = step.depth_scale

        # Per-view reference via batch_render.render() + per-view L1/SSIM loss.
        clear_grads(m)
        ref_compact = m.csa_compact_sh() if use_compact else None
        ref_l1 = ref_loss = 0.0
        ref_views = torch.zeros(m._xyz.shape[0], dtype=torch.int32, device="cuda")
        for cam in chosen:
            pkg = batch_render.render(cam, m, PIPE, BACKGROUND, want_visibility=False, compact_sh=ref_compact)
            ref_views = ref_views + pkg["radii"]
            shown = pkg["render"][None]
            if cam.alpha_mask is not None:
                shown = shown * cam.alpha_mask.to(device="cuda", dtype=torch.float32)[None]
            photo = (cam._gt_u8.to(device="cuda", dtype=torch.float32) / 255.0 if use_u8
                     else cam.original_image.to(device="cuda", dtype=torch.float32))[None]
            p_l1 = (shown - photo).abs().mean()
            p_loss = (1.0 - lam) * p_l1 + lam * (1.0 - fused_ssim(shown, photo))
            (p_loss / len(chosen)).backward()
            ref_l1 += float(p_l1) / len(chosen)
            ref_loss += float(p_loss) / len(chosen)
        ref_grads = grab_grads(m, ref_compact)

        # Single-view BatchStep reference for exact pixel radii and scaled screen_norm.
        sv_norm = torch.zeros(m._xyz.shape[0], dtype=torch.float32, device="cuda")
        sv_radii = torch.zeros(m._xyz.shape[0], dtype=torch.int32, device="cuda")
        sv_views = torch.zeros(m._xyz.shape[0], dtype=torch.int32, device="cuda")
        for cam in chosen:
            clear_grads(m)
            c_one = m.csa_compact_sh() if use_compact else None
            _, _, st1 = step(m, [cam], c_one)
            sv_norm = sv_norm + st1.screen_norm / len(chosen)
            sv_radii = torch.maximum(sv_radii, st1.radii)
            sv_views = sv_views + st1.views
            clear_grads(m)

        got_compact = m.csa_compact_sh() if use_compact else None
        got_l1, got_loss_n, stats = step(m, chosen, got_compact)
        got_loss = float(got_loss_n) * len(chosen)
        t_grad_snap = m._t.grad.detach().clone()
        got_grads = grab_grads(m, got_compact)

        l1_err = abs(float(got_l1) - ref_l1) / max(abs(ref_l1), 1e-30)
        loss_err = abs(got_loss - ref_loss) / max(abs(ref_loss), 1e-30)
        grad_err = max(relative(b, a) for a, b in zip(ref_grads, got_grads) if a.abs().sum() > 0)
        norm_err = relative(stats.screen_norm, sv_norm)
        assert l1_err < 1e-4 and loss_err < 1e-4, f"BatchStep ({len(chosen)}v): l1 {l1_err:.2e}, loss {loss_err:.2e}"
        assert grad_err < 5e-3, f"BatchStep ({len(chosen)}v): grad err {grad_err:.2e}"
        assert torch.equal(stats.views, ref_views) and torch.equal(stats.views, sv_views), "BatchStep views mismatch"
        assert torch.equal(stats.radii, sv_radii), "BatchStep radii mismatch"
        assert norm_err < 5e-3, f"BatchStep ({len(chosen)}v): screen_norm err {norm_err:.2e}"
        return loss_err, grad_err, norm_err, stats, t_grad_snap

    worst_loss = worst_grad = worst_norm = 0.0
    # 1, 4, 5, 8 views covering uint8 bytes, float images, alpha_mask (all & mixed), compact/dense/packed.
    for n_views, use_u8, mask_mode, use_compact in (
        (1, True, None, True),
        (4, True, None, True),
        (5, False, "mixed", True),
        (8, True, "all", False),
    ):
        le, ge, ne, stats, t_grad_snap = compare_step(model, cameras[:n_views], use_u8, mask_mode, use_compact)
        worst_loss, worst_grad, worst_norm = max(worst_loss, le), max(worst_grad, ge), max(worst_norm, ne)
        if n_views == 5:
            # Verify step_gradients and add_densification_stats against exact formulas.
            model._t.grad = t_grad_snap
            model.max_radii2D.zero_()
            model.xyz_gradient_accum.zero_()
            model.t_gradient_accum.zero_()
            model.denom.zero_()
            seen, radii, sg, tg = step_gradients(model, stats, n_views)
            add_densification_stats(model, seen, radii, sg, tg)
            exp_sg = torch.where(seen, stats.screen_norm * n_views / stats.views.clamp_min(1), stats.screen_norm).unsqueeze(1)
            exp_tg = torch.where(seen, t_grad_snap[:, 0] * n_views / stats.views.clamp_min(1), t_grad_snap[:, 0]).unsqueeze(1)
            assert torch.equal(model.max_radii2D, torch.where(seen, radii.float(), 0.0))
            assert torch.allclose(model.xyz_gradient_accum, torch.where(seen.unsqueeze(1), exp_sg, 0.0))
            assert torch.allclose(model.t_gradient_accum, torch.where(seen.unsqueeze(1), exp_tg, 0.0))
            assert torch.equal(model.denom, seen.unsqueeze(1).to(model.denom.dtype))
            model._t.grad = None

    # Packed storage on 5 views with float photos and alpha_mask.
    packed = make_model(4_000, 1.0, 0.025, 0.0, every_level, seed=25)
    packed.csa_pack_dense_storage()
    le, ge, ne, _, _ = compare_step(packed, cameras[:5], False, "all", False)
    worst_loss, worst_grad, worst_norm = max(worst_loss, le), max(worst_grad, ge), max(worst_norm, ne)
    del packed

    # Fault in the last step: check() raises, finish() zeroes all gradients (including _features_rest).
    configure(True, None)
    step = BatchStep(model, cameras[:3], BACKGROUND, lam)
    step.lambda_dssim = float("nan")
    real_bwd = batch.backward
    batch.backward = lambda im: (busy(), real_bwd(im))[1]
    try:
        clear_grads(model)
        step(model, cameras[:3], model.csa_compact_sh())
        raises("mean over the pixels", step.check)
        clear_grads(model)
        step(model, cameras[:3], model.csa_compact_sh())
    finally:
        batch.backward = real_bwd
    model._features_rest.grad = torch.ones_like(model._features_rest)
    step.finish(model)
    assert all(getattr(model, name).grad is None for name in (*NAMES, "_features_rest")), "finish() kept faulty grads"
    print(f"step (1,4,5,8v, bytes/floats, mask, compact/dense/packed): loss {worst_loss:.1e} grad {worst_grad:.1e} "
          f"norm {worst_norm:.1e} | views/radii exact", flush=True)


CHECKS = {
    "precision_views": check_precision_views,
    "precision_lenses": check_precision_lenses,
    "precision_needles": check_precision_needles,
    "precision_crowd": check_precision_crowd,
    "precision_lifetimes": check_precision_lifetimes,
    "precision_huge": check_precision_huge,
    "depth_ordering": check_depth_ordering,
    "statistics": check_statistics,
    "counts": check_counts,
    "filters": check_filters,
    "settings": check_settings,
    "packed": check_packed,
    "freeze_lifecycle": check_freeze_lifecycle,
    "pair_room": check_pair_room,
    "memory": check_memory,
    "nothing_visible": check_nothing_visible,
    "faults": check_faults,
    "step": check_step,
}


def main():
    chosen = sys.argv[1:] or list(CHECKS)
    unknown = [name for name in chosen if name not in CHECKS]
    if unknown:
        print(f"unknown check(s): {', '.join(unknown)}; available: {', '.join(CHECKS)}", file=sys.stderr)
        sys.exit(2)
    for name in chosen:
        CHECKS[name]()
    print(f"test_kernel ({' '.join(chosen)}) PASS", flush=True)


if __name__ == "__main__":
    main()
