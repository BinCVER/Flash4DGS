"""Offline evaluation renderer CLI, model-argument loader, and render-backend re-exports."""

from argparse import ArgumentParser
import os
import sys

from PIL import Image
import torch
from tqdm import tqdm

from arguments import ModelParams, PipelineParams, get_combined_args
from gaussian_renderer import GaussianModel, render, require_rasterizer
from render_backend import (
    BACKEND_CONFIG_FILENAME,
    configure_render_backend,
    load_backend_config,
    resolve_backend_config,
    restore_csa_render_state,
    restore_prefix_render_state,
)
from scene import Scene
from training.options import bind_mip_filters
from utils.general_utils import safe_state

__all__ = [
    "BACKEND_CONFIG_FILENAME",
    "configure_render_backend",
    "load_backend_config",
    "load_model_args",
    "resolve_backend_config",
    "restore_csa_render_state",
    "restore_prefix_render_state",
]


def load_model_args(model_dir, prog="render.py"):
    """Load saved cfg_args from model_dir and return extracted (model_params, pipeline_params)."""
    saved_argv = sys.argv
    sys.argv = [prog, "-m", model_dir]
    try:
        parser = ArgumentParser(description="Model parameter loader")
        model = ModelParams(parser, sentinel=True)
        pipeline = PipelineParams(parser)
        combined = get_combined_args(parser)
    finally:
        sys.argv = saved_argv
    return model.extract(combined), pipeline.extract(combined)


def _save_rgb_png(tensor, out_path):
    """Write a (3, H, W) float tensor in [0, 1] as an 8-bit RGB PNG with half-up rounding."""
    hwc = (
        tensor.detach()
        .clamp(0.0, 1.0)
        .mul(255.0)
        .add_(0.5)
        .clamp_(0.0, 255.0)
        .to(device="cpu", dtype=torch.uint8)
        .permute(1, 2, 0)
        .numpy()
    )
    Image.fromarray(hwc, mode="RGB").save(out_path)


def _render_split(model_path, split_name, iteration, views, gaussians, pipeline, background):
    """Render every view in one split and save both rendered and ground-truth PNGs."""
    split_root = os.path.join(model_path, split_name, f"ours_{iteration}")
    renders_dir = os.path.join(split_root, "renders")
    gt_dir = os.path.join(split_root, "gt")
    os.makedirs(renders_dir, exist_ok=True)
    os.makedirs(gt_dir, exist_ok=True)

    for idx, view in enumerate(tqdm(views, desc=f"Rendering {split_name}")):
        rendered = render(view, gaussians, pipeline, background, clamp_output=True)["render"]
        gt = view.original_image[:3]
        fname = f"{idx:05d}.png"
        _save_rgb_png(rendered, os.path.join(renders_dir, fname))
        _save_rgb_png(gt, os.path.join(gt_dir, fname))


def _main():
    parser = ArgumentParser(description="Render evaluation views of a trained 4D model")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--iteration", type=int, default=-1)
    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument("--skip_test", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--backbone", choices=("flash4dgs",), default=None)
    parser.add_argument("--tile_mult", "--mult", "--fastgs_mult", dest="fastgs_mult", type=float, default=None)

    args = get_combined_args(parser)
    model_path = getattr(args, "model_path", None)
    if not model_path:
        sys.exit("A trained model directory (-m / --model_path) is required.")
    try:
        require_rasterizer()
    except RuntimeError as exc:
        sys.exit(str(exc))
    print(f"Rendering {model_path}")
    safe_state(args.quiet)

    dataset = model.extract(args)
    pipe = pipeline.extract(args)
    config = load_backend_config(dataset.model_path)
    backend, mult = resolve_backend_config(
        dataset.model_path,
        cli_backend=getattr(args, "backbone", None),
        cli_fastgs_mult=getattr(args, "fastgs_mult", None),
        config=config,
    )

    if not bool(getattr(dataset, "dynamic", False)):
        sys.exit("Only 4D dynamic models are supported (--dynamic is required).")

    mip_filter_3d = bool(getattr(dataset, "mip_filter_3d", False))
    with torch.no_grad():
        gaussians = GaussianModel(
            dataset.sh_degree,
            gaussian_dim=4,
            time_duration=(0.0, 1.0),
            rot_4d=True,
            sh_degree_t=int(getattr(dataset, "sh_degree_t", 2)),
        )
        scene = Scene(
            dataset,
            gaussians,
            load_iteration=args.iteration,
            shuffle=False,
            skip_train_cameras=args.skip_train and not mip_filter_3d,
        )
        bind_mip_filters(dataset, scene, gaussians)
        configure_render_backend(gaussians, backend, mult)
        restore_csa_render_state(gaussians, dataset.model_path, scene.loaded_iter, config)
        print(f"Rendering backend: {backend} (mult={mult:g})")

        bg_vals = [1.0, 1.0, 1.0] if dataset.white_background else [0.0, 0.0, 0.0]
        bg_device = "cuda" if torch.cuda.is_available() else "cpu"
        background = torch.tensor(bg_vals, dtype=torch.float32, device=bg_device)

        if not args.skip_train:
            _render_split(
                dataset.model_path,
                "train",
                scene.loaded_iter,
                scene.getTrainCameras(),
                gaussians,
                pipe,
                background,
            )
        if not args.skip_test:
            _render_split(
                dataset.model_path,
                "test",
                scene.loaded_iter,
                scene.getTestCameras(),
                gaussians,
                pipe,
                background,
            )


if __name__ == "__main__":
    _main()
