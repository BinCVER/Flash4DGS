"""Verify the Compact Prefix Storage (CPS) SH layout of flash4dgs_rasterizer against dense layout.

The kernel reads each Gaussian's active coefficient rows either from a dense
(N, R, 3) tensor at a fixed stride or from a packed (T, 3) buffer through CPS
offsets.  Both layouts must draw the same image and return the same gradients:
1. Forward: bit-identical images and radii, on the static 3D and the 4D path.
2. Backward: the packed SH gradient equals the dense gradient at the active
   rows, the dense gradient is exactly zero at the inactive rows, and every
   other gradient agrees.
3. The binding refuses a packed buffer without per-Gaussian levels, and a
   dense tensor handed over with CPS offsets.

Usage:
    python tests/test_flash4dgs_cps.py
"""
import math

import torch

try:
    import flash4dgs_rasterizer as fastgs
except ImportError:
    try:
        import diff_gaussian_rasterization_fastgs as fastgs
    except ImportError:
        fastgs = None

FGSettings = getattr(fastgs, "GaussianRasterizationSettings", None)
FGRasterizer = getattr(fastgs, "GaussianRasterizer", None)

torch.manual_seed(0)
DEVICE = "cuda"
N = 4000
W = H = 160
TIMESTAMP = 0.37
DURATION = 1.0
ROWS_3D = (0, 3, 8, 15)           # rest rows of angular degrees 0..3
ROWS_4D = (0, 3, 8, 15, 31, 47)   # rest rows of chain levels 0..5 (A1,A2,A3,T1,T2)
GEOMETRY = ("means", "scales", "rot", "opacity", "dc")
GEOMETRY_4D = GEOMETRY + ("ts", "scales_t", "rot_r")


def make_camera():
    # Simple camera at z=-4 looking at origin (world +z toward camera).
    fovx = fovy = 0.8
    tanx, tany = math.tan(fovx / 2), math.tan(fovy / 2)
    world_view = torch.tensor([
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 1, 4.0],
        [0, 0, 0, 1],
    ], dtype=torch.float32, device=DEVICE).T.contiguous()
    znear, zfar = 0.01, 100.0
    top = tany * znear
    right = tanx * znear
    proj = torch.zeros(4, 4, device=DEVICE)
    proj[0, 0] = znear / right
    proj[1, 1] = znear / top
    proj[2, 2] = zfar / (zfar - znear)
    proj[3, 2] = 1.0
    proj[2, 3] = -(zfar * znear) / (zfar - znear)
    full_proj = (world_view.unsqueeze(0).bmm(proj.T.contiguous().unsqueeze(0))).squeeze(0)
    campos = world_view.inverse()[3, :3]
    return tanx, tany, world_view, full_proj, campos


def make_cloud(rows, four_d):
    """Random Gaussians with a random level each; dense rest rows beyond the
    level are zero, and the packed buffer holds the active prefixes in order."""
    cloud = dict(
        means=(torch.rand(N, 3, device=DEVICE) - 0.5) * 2.0,
        scales=torch.rand(N, 3, device=DEVICE) * 0.03 + 0.01,
        rot=torch.nn.functional.normalize(torch.randn(N, 4, device=DEVICE), dim=1),
        opacity=torch.rand(N, 1, device=DEVICE) * 0.8 + 0.1,
        dc=torch.rand(N, 1, 3, device=DEVICE) * 0.5)
    if four_d:
        cloud.update(
            ts=torch.rand(N, 1, device=DEVICE),
            scales_t=torch.rand(N, 1, device=DEVICE) * 0.4 + 0.1,
            rot_r=torch.nn.functional.normalize(torch.randn(N, 4, device=DEVICE), dim=1))
    levels = torch.randint(0, len(rows), (N,), device=DEVICE, dtype=torch.uint8)
    lengths = torch.tensor(rows, device=DEVICE)[levels.long()]
    active = torch.arange(rows[-1], device=DEVICE)[None, :] < lengths[:, None]
    rest = torch.randn(N, rows[-1], 3, device=DEVICE) * 0.05 * active[..., None]
    row_ptr = torch.zeros(N + 1, dtype=torch.int32, device=DEVICE)
    row_ptr[1:] = torch.cumsum(lengths, dim=0)
    packed = rest[active].contiguous()   # row-major: Gaussian by Gaussian, CSR order
    assert packed.shape[0] == int(row_ptr[-1])
    return cloud, levels, active, rest, packed, row_ptr


def render(cloud, levels, shs, row_ptr=None, requires_grad=False):
    four_d = "ts" in cloud
    params = {k: v.clone().requires_grad_(requires_grad) for k, v in cloud.items()}
    shs = shs.clone().requires_grad_(requires_grad)
    tanx, tany, view, proj, campos = make_camera()
    settings = FGSettings(
        image_height=H, image_width=W, tanfovx=tanx, tanfovy=tany,
        bg=torch.zeros(3, device=DEVICE), scale_modifier=1.0,
        viewmatrix=view, projmatrix=proj, sh_degree=3, campos=campos,
        mult=0.5, prefiltered=False, debug=False, get_flag=False,
        metric_map=torch.zeros(H * W, dtype=torch.int, device=DEVICE),
        sh_degrees=levels, timestamp=TIMESTAMP, time_duration=DURATION,
        sh_degree_t=2 if four_d else 0, sh_row_ptr=row_ptr)
    extra = dict(ts=params["ts"], scales_t=params["scales_t"],
                 rotations_r=params["rot_r"]) if four_d else {}
    image, radii, _ = FGRasterizer(raster_settings=settings)(
        means3D=params["means"],
        means2D=torch.zeros(N, 4, device=DEVICE, requires_grad=True),
        opacities=params["opacity"], scales=params["scales"],
        rotations=params["rot"], dc=params["dc"], shs=shs, **extra)
    return image, radii, params, shs


def rel_err(a, b):
    return (a - b).abs().max().item() / max(b.abs().max().item(), 1e-12)


def check_layouts(name, rows, four_d):
    cloud, levels, active, rest, packed, row_ptr = make_cloud(rows, four_d)

    with torch.no_grad():
        img_d, radii_d, _, _ = render(cloud, levels, rest)
        img_p, radii_p, _, _ = render(cloud, levels, packed, row_ptr)
        img_0, _, _, _ = render(cloud, torch.zeros_like(levels), rest)
    assert img_d.abs().sum() > 0, "empty render"
    assert not torch.equal(img_d, img_0), "the optional rows do not reach the image"
    assert torch.equal(radii_d, radii_p), "radii differ between layouts"
    assert torch.equal(img_d, img_p), (
        f"images differ between layouts: max {(img_d - img_p).abs().max().item():.3e}")

    weight = torch.rand(3, H, W, device=DEVICE)
    img_d, _, par_d, rest_d = render(cloud, levels, rest, requires_grad=True)
    (img_d * weight).sum().backward()
    img_p, _, par_p, packed_p = render(cloud, levels, packed, row_ptr, requires_grad=True)
    (img_p * weight).sum().backward()
    assert packed_p.grad.shape == packed.shape
    assert rest_d.grad[~active].abs().max().item() == 0.0, "dense gradient on inactive rows"
    assert rest_d.grad[active].abs().max().item() > 0, "no SH gradient"
    # Backward accumulates pixel gradients with atomics, so repeated runs
    # agree to rounding, not to the bit.
    errs = {"rest": rel_err(packed_p.grad, rest_d.grad[active])}
    for key in (GEOMETRY_4D if four_d else GEOMETRY):
        errs[key] = rel_err(par_p[key].grad, par_d[key].grad)
    worst = max(errs.values())
    assert worst < 1e-4, f"gradients differ between layouts: {errs}"
    share = packed.shape[0] / rest[:, :, 0].numel()
    print(f"{name}: images bit-identical, {packed.shape[0]:,} of {rest[:, :, 0].numel():,} rows "
          f"packed ({100 * share:.1f}%), worst gradient rel. error {worst:.1e}")


def test_binding_rejects_inconsistent_layouts():
    cloud, levels, active, rest, packed, row_ptr = make_cloud(ROWS_4D, True)
    for label, kwargs in (
            ("packed rows without levels", dict(levels=None, shs=packed, row_ptr=row_ptr)),
            ("dense tensor with CSR offsets", dict(levels=levels, shs=rest, row_ptr=row_ptr)),
            ("offsets of the wrong length", dict(levels=levels, shs=packed, row_ptr=row_ptr[:-1].contiguous()))):
        try:
            with torch.no_grad():
                render(cloud, **kwargs)
        except RuntimeError:
            continue
        raise AssertionError(f"binding accepted {label}")
    print("binding rejects packed rows without levels, dense rows with offsets, short offsets")


if __name__ == "__main__":
    if fastgs is None:
        print("SKIP: flash4dgs_rasterizer CUDA extension is not built in this environment")
        raise SystemExit(0)
    assert getattr(fastgs, "PACKED_CPS_SH_AVAILABLE", getattr(fastgs, "PACKED_CSR_SH_AVAILABLE", False)), (
        f"{fastgs.__file__} was built without the CPS SH layout")
    print("rasterizer:", fastgs.__file__)
    check_layouts("static 3D", ROWS_3D, False)
    check_layouts("4D", ROWS_4D, True)
    test_binding_rejects_inconsistent_layouts()
    print("PACKED_CPS_OK")
