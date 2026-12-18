"""Verify the forward-only 4D inference path of flash4dgs_rasterizer against the training path.

GaussianInferenceRasterizer draws a frame without the state a backward pass
reads and, for a 4D model, from a slice baked once per model.  It must draw the
pixels GaussianRasterizer draws:
1. Bit-identical images on the static 3D and the 4D path, for the dense layout
   with and without per-Gaussian levels and for the Compact Prefix Storage (CPS)
   layout, with a non-zero background.
2. 4D: the baked slice and the per-frame slice agree to the bit at timestamps
   before, inside and after the Gaussians' lifetimes.
3. The training rasterizer, which shares the kernels, still draws the same
   image afterwards and its backward pass still returns gradients.

Usage:
    python tests/test_flash4dgs_inference.py
"""
import os
import sys
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    import flash4dgs_rasterizer as fastgs
except ImportError:
    try:
        import diff_gaussian_rasterization_fastgs as fastgs
    except ImportError:
        fastgs = None

GaussianInferenceRasterizer = getattr(fastgs, "GaussianInferenceRasterizer", None)
FGSettings = getattr(fastgs, "GaussianRasterizationSettings", None)
FGRasterizer = getattr(fastgs, "GaussianRasterizer", None)

from test_flash4dgs_cps import (
    DEVICE, DURATION, H, N, ROWS_3D, ROWS_4D, W, make_camera, make_cloud)

BACKGROUND = (0.2, 0.5, 0.7)
TIMESTAMPS = (0.02, 0.37, 0.93)


def render_training(cloud, levels, shs, row_ptr, timestamp, requires_grad=False):
    four_d = "ts" in cloud
    params = {k: v.clone().requires_grad_(requires_grad) for k, v in cloud.items()}
    tanx, tany, view, proj, campos = make_camera()
    settings = FGSettings(
        image_height=H, image_width=W, tanfovx=tanx, tanfovy=tany,
        bg=torch.tensor(BACKGROUND, device=DEVICE), scale_modifier=1.0,
        viewmatrix=view, projmatrix=proj, sh_degree=3, campos=campos,
        mult=0.5, prefiltered=False, debug=False, get_flag=False,
        metric_map=torch.zeros(H * W, dtype=torch.int, device=DEVICE),
        sh_degrees=levels, timestamp=timestamp, time_duration=DURATION,
        sh_degree_t=2 if four_d else 0, sh_row_ptr=row_ptr)
    extra = dict(ts=params["ts"], scales_t=params["scales_t"],
                 rotations_r=params["rot_r"]) if four_d else {}
    image, _, _ = FGRasterizer(raster_settings=settings)(
        means3D=params["means"],
        means2D=torch.zeros(N, 4, device=DEVICE, requires_grad=True),
        opacities=params["opacity"], scales=params["scales"],
        rotations=params["rot"], dc=params["dc"], shs=shs, **extra)
    return image, params


def render_inference(cloud, levels, shs, row_ptr, timestamp, bake):
    four_d = "ts" in cloud
    tanx, tany, view, proj, campos = make_camera()
    rasterizer = GaussianInferenceRasterizer(
        means3D=cloud["means"], opacities=cloud["opacity"], dc=cloud["dc"],
        shs=shs, scales=cloud["scales"], rotations=cloud["rot"],
        sh_degree=3, mult=0.5, sh_degrees=levels, sh_row_ptr=row_ptr,
        ts=cloud.get("ts"), scales_t=cloud.get("scales_t"),
        rotations_r=cloud.get("rot_r"), time_duration=DURATION,
        sh_degree_t=2 if four_d else 0, bake=bake)
    return rasterizer(torch.tensor(BACKGROUND, device=DEVICE), view, proj,
                      campos, tanx, tany, H, W, timestamp)


def check_path(name, rows, four_d):
    cloud, levels, _, rest, packed, row_ptr = make_cloud(rows, four_d)
    layouts = (("dense, per-Gaussian levels", levels, rest, None),
               ("dense, global degree", None, rest, None),
               ("packed (CSR)", levels, packed, row_ptr))
    drawn = 0
    for timestamp in (TIMESTAMPS if four_d else TIMESTAMPS[:1]):
        for label, lv, shs, ptr in layouts:
            with torch.no_grad():
                reference, _ = render_training(cloud, lv, shs, ptr, timestamp)
                images = {False: render_inference(cloud, lv, shs, ptr, timestamp, False)}
                if four_d:
                    images[True] = render_inference(cloud, lv, shs, ptr, timestamp, True)
                again, _ = render_training(cloud, lv, shs, ptr, timestamp)
            assert (reference - torch.tensor(BACKGROUND, device=DEVICE)[:, None, None]).abs().sum() > 0, "empty render"
            for bake, image in images.items():
                assert image.shape == reference.shape and not image.requires_grad
                assert torch.equal(image, reference), (
                    f"{name}, {label}, t={timestamp}, bake={bake}: inference image differs, "
                    f"max {(image - reference).abs().max().item():.3e}")
            assert torch.equal(again, reference), "training image changed after an inference draw"
            drawn += len(images)
    image, params = render_training(cloud, levels, rest, None, TIMESTAMPS[1], requires_grad=True)
    image.sum().backward()
    for key, value in params.items():
        assert value.grad is not None and torch.isfinite(value.grad).all(), f"no gradient for {key}"
    assert params["means"].grad.abs().max().item() > 0, "zero gradient"
    print(f"{name}: {drawn} inference images bit-identical to the training rasterizer "
          f"({len(layouts)} layouts{', baked and per-frame slice, ' + str(len(TIMESTAMPS)) + ' timestamps' if four_d else ''}); "
          f"backward intact")


def test_binding_rejects_inconsistent_inputs():
    cloud, levels, _, rest, packed, row_ptr = make_cloud(ROWS_4D, True)
    short = {k: (v[:-1].contiguous() if k == "opacity" else v) for k, v in cloud.items()}
    for label, args in (
            ("packed rows without levels", (cloud, None, packed, row_ptr)),
            ("dense tensor with CSR offsets", (cloud, levels, rest, row_ptr)),
            ("an opacity tensor of the wrong length", (short, levels, rest, None))):
        try:
            with torch.no_grad():
                render_inference(*args, TIMESTAMPS[1], True)
        except RuntimeError:
            continue
        raise AssertionError(f"binding accepted {label}")
    print("binding rejects packed rows without levels, dense rows with offsets, a short opacity tensor")


if __name__ == "__main__":
    if fastgs is None:
        print("SKIP: flash4dgs_rasterizer CUDA extension is not built in this environment")
        raise SystemExit(0)
    assert fastgs.INFERENCE_RENDER_AVAILABLE, (
        f"{fastgs.__file__} was built without the inference path")
    print("rasterizer:", fastgs.__file__)
    check_path("static 3D", ROWS_3D, False)
    check_path("4D", ROWS_4D, True)
    test_binding_rejects_inconsistent_inputs()
    print("INFERENCE_OK")
