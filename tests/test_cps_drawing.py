"""CUDA tests for dense vs packed 4DSH drawing, gradients, and frozen inference."""

import os
import sys
from types import SimpleNamespace

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flash4dgs.model.gaussian_model import GaussianModel

from flash4dgs.rendering.renderer import FLASH4DGS_RASTERIZER_AVAILABLE, freeze, render
from flash4dgs.utils.general_utils import inverse_sigmoid
from flash4dgs.utils.graphics_utils import getProjectionMatrix

GEOM_DC_PARAMS = (
    "_xyz", "_t", "_scaling", "_scaling_t", "_rotation", "_rotation_r", "_opacity", "_features_dc"
)


def _make_camera(time_val, height=64, width=64):
    fov = 0.8
    world_view = torch.tensor(
        [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 4.0], [0.0, 0.0, 0.0, 1.0]],
        dtype=torch.float32,
        device="cuda",
    ).T.contiguous()
    proj = getProjectionMatrix(0.01, 100.0, fov, fov).T.contiguous().cuda()
    return SimpleNamespace(
        image_height=height,
        image_width=width,
        FoVx=fov,
        FoVy=fov,
        world_view_transform=world_view,
        full_proj_transform=world_view @ proj,
        camera_center=world_view.inverse()[3, :3],
        time=float(time_val),
        image_name=f"view_{time_val:.2f}",
    )


def _make_models(n=256, seed=17):
    torch.manual_seed(seed)
    device = torch.device("cuda")
    # Tight scales and centres in [0.4, 0.6] keep all Gaussians dead at t=0.05 and t=0.95.
    raw = {
        "_xyz": torch.rand((n, 3), device=device) * 1.6 - 0.8,
        "_t": torch.rand((n, 1), device=device) * 0.2 + 0.4,
        "_scaling": torch.log(torch.rand((n, 3), device=device) * 0.04 + 0.04),
        "_scaling_t": torch.log(torch.rand((n, 1), device=device) * 0.02 + 0.02),
        "_rotation": torch.randn((n, 4), device=device),
        "_rotation_r": torch.randn((n, 4), device=device),
        "_opacity": inverse_sigmoid(torch.rand((n, 1), device=device) * 0.5 + 0.3),
        "_features_dc": torch.randn((n, 1, 3), device=device) * 0.5,
        "_features_rest": torch.randn((n, 47, 3), device=device) * 0.2,
    }
    levels = (torch.arange(n, device=device) % 6).to(torch.uint8)

    dense = GaussianModel(3, gaussian_dim=4, time_duration=(0.0, 1.0), rot_4d=True, sh_degree_t=2)
    packed = GaussianModel(3, gaussian_dim=4, time_duration=(0.0, 1.0), rot_4d=True, sh_degree_t=2)
    for model in (dense, packed):
        for name, tensor in raw.items():
            setattr(model, name, torch.nn.Parameter(tensor.clone().contiguous().requires_grad_(True)))
        model.csa_init_levels(levels.clone())
    packed.csa_pack_dense_storage()
    return dense, packed


def _clear_grads(model):
    for name in (*GEOM_DC_PARAMS, "_features_rest", "_sh_packed"):
        param = getattr(model, name, None)
        if isinstance(param, torch.nn.Parameter):
            param.grad = None


def _draw_and_backward(cam, model, pipe, bg, weight):
    _clear_grads(model)
    image = render(cam, model, pipe, bg)["render"]
    (image * weight).sum().backward()
    grads = {name: getattr(model, name).grad.detach().clone() for name in GEOM_DC_PARAMS}
    sh_leaf = model._sh_packed if model.csa_storage == "packed" else model._features_rest
    return image.detach(), grads, sh_leaf.grad.detach().clone()


def main():
    if not torch.cuda.is_available():
        raise SystemExit("test_cps_drawing requires CUDA")
    if not FLASH4DGS_RASTERIZER_AVAILABLE:
        raise SystemExit("test_cps_drawing requires the built rasterizer")

    pipe = SimpleNamespace()
    bg = torch.tensor([0.2, 0.45, 0.7], dtype=torch.float32, device="cuda")
    dense, packed = _make_models()
    cam_before, cam_mid, cam_after = _make_camera(0.05), _make_camera(0.50), _make_camera(0.95)
    weight = torch.randn((3, cam_mid.image_height, cam_mid.image_width), device="cuda")

    # 1. Packed storage matches dense storage bit-for-bit on images and agrees on gradients.
    img_dense, grads_dense, rest_grad_dense = _draw_and_backward(cam_mid, dense, pipe, bg, weight)
    img_packed, grads_packed, rest_grad_packed = _draw_and_backward(cam_mid, packed, pipe, bg, weight)
    bg_img = bg[:, None, None].expand_as(img_dense)
    assert not torch.equal(img_dense, bg_img), "mid-life draw produced pure background"
    assert torch.equal(img_dense, img_packed), "packed image differs from dense image"

    for name in GEOM_DC_PARAMS:
        assert grads_dense[name].abs().sum().item() > 0.0, f"{name} received zero gradient"
        assert torch.allclose(grads_dense[name], grads_packed[name], rtol=1e-4, atol=1e-5), (
            f"gradient mismatch on {name}"
        )
    active_mask = dense.csa_row_mask()
    assert torch.count_nonzero(rest_grad_dense[~active_mask]) == 0, "inactive dense SH rows got gradient"
    active_dense_grad = rest_grad_dense.reshape(-1, 3)[packed._sh_scatter_idx]
    assert rest_grad_packed.abs().sum().item() > 0.0, "packed SH rows received zero gradient"
    assert torch.allclose(active_dense_grad, rest_grad_packed, rtol=1e-4, atol=1e-5), (
        "packed SH gradient disagrees with active dense SH gradient"
    )

    # 2. Frozen draws match normal draws bit-for-bit before, inside, and after Gaussian life.
    for label, model in (("dense", dense), ("packed", packed)):
        frozen_draw = freeze(model, pipe, bg)
        for tag, cam, expect_bg in (
            ("before", cam_before, True),
            ("inside", cam_mid, False),
            ("after", cam_after, True),
        ):
            with torch.no_grad():
                normal_img = render(cam, model, pipe, bg)["render"]
            frozen_img = frozen_draw(cam)
            assert torch.equal(frozen_img, normal_img), f"{label} frozen vs normal mismatch ({tag})"
            is_pure_bg = torch.equal(frozen_img, bg_img)
            assert is_pure_bg == expect_bg, f"{label} unexpected background state ({tag})"

    # 3. Normal draws after frozen draws still produce gradients for both storages.
    for label, model, ref_grads, ref_sh in (
        ("dense", dense, grads_dense, rest_grad_dense),
        ("packed", packed, grads_packed, rest_grad_packed),
    ):
        post_img, post_grads, post_sh = _draw_and_backward(cam_mid, model, pipe, bg, weight)
        assert torch.equal(post_img, img_dense), f"{label} post-frozen image changed"
        for name in GEOM_DC_PARAMS:
            assert torch.isfinite(post_grads[name]).all() and post_grads[name].abs().sum().item() > 0.0
            assert torch.allclose(post_grads[name], ref_grads[name], rtol=1e-4, atol=1e-5), (
                f"{label} post-frozen gradient mismatch on {name}"
            )
        assert torch.isfinite(post_sh).all() and post_sh.abs().sum().item() > 0.0
        assert torch.allclose(post_sh, ref_sh, rtol=1e-4, atol=1e-5), f"{label} post-frozen SH grad mismatch"
        if label == "dense":
            assert torch.count_nonzero(post_sh[~active_mask]) == 0, "post-frozen inactive SH rows got grad"

    print("ALL CPS DRAWING TESTS PASSED")


if __name__ == "__main__":
    main()
