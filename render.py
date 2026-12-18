#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import torch
from scene import Scene
import os
import json
import math
import numpy as np
from tqdm import tqdm
from os import makedirs
from gaussian_renderer import render, FLASH4DGS_RASTERIZER_AVAILABLE
import torchvision
from utils.general_utils import safe_state
from argparse import ArgumentParser
from arguments import ModelParams, PipelineParams, get_combined_args
from gaussian_renderer import GaussianModel
try:
    from diff_gaussian_rasterization import SparseGaussianAdam
    SPARSE_ADAM_AVAILABLE = True
except:
    SPARSE_ADAM_AVAILABLE = False


BACKEND_CONFIG_FILENAME = "backend_config.json"


def load_backend_config(model_path):
    """Load the optional training-backend sidecar from a model directory."""
    path = os.path.join(model_path, BACKEND_CONFIG_FILENAME)
    if not os.path.exists(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            config = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"cannot read backend config {path}: {exc}") from exc
    if not isinstance(config, dict):
        raise RuntimeError(f"backend config {path} must contain a JSON object")
    return config


def resolve_backend_config(model_path, cli_backend=None, cli_fastgs_mult=None,
                           config=None):
    """Resolve sidecar values, with explicit CLI values taking precedence."""
    config = load_backend_config(model_path) if config is None else config
    backend = cli_backend if cli_backend is not None else config.get("backbone", "flash4dgs")
    backend = str(backend).lower()
    if backend in ("flash4dgs", "fastgs"):
        backend = "flash4dgs"
    if backend not in {"3dgs", "flash4dgs"}:
        raise RuntimeError(
            f"unsupported rendering backend {backend!r}; expected 'flash4dgs' or '3dgs'")

    sidecar_mult = config.get("tile_mult", config.get("fastgs_mult", config.get("mult", 0.5)))
    fastgs_mult = cli_fastgs_mult if cli_fastgs_mult is not None else sidecar_mult
    try:
        fastgs_mult = float(fastgs_mult)
    except (TypeError, ValueError) as exc:
        raise RuntimeError(f"invalid FastGS multiplier {fastgs_mult!r}") from exc
    if not math.isfinite(fastgs_mult) or fastgs_mult <= 0:
        raise RuntimeError(f"FastGS multiplier must be finite and positive, got {fastgs_mult}")
    return backend, fastgs_mult


def configure_render_backend(gaussians, backend, fastgs_mult):
    """Restore the renderer state that is not represented in the saved PLY."""
    if backend in ("flash4dgs", "fastgs") and not FLASH4DGS_RASTERIZER_AVAILABLE:
        raise RuntimeError(
            "model requests Flash4DGS rasterizer, but flash4dgs_rasterizer "
            "is not available on PYTHONPATH (build submodules/flash4dgs-rasterizer)")
    gaussians.backbone = "flash4dgs" if backend in ("flash4dgs", "fastgs") else backend
    gaussians.fastgs = backend in ("flash4dgs", "fastgs")
    gaussians.fastgs_mult = float(fastgs_mult)


def restore_pipeline_render_state(pipeline, config=None):
    """Restore renderer flags absent from the legacy ``cfg_args`` file."""
    config = config or {}
    if bool(config.get("python_sh_highdeg", False)):
        pipeline.python_sh_highdeg = True
    return pipeline


def restore_csa_render_state(gaussians, model_path, iteration, config=None):
    """Restore per-Gaussian CSA levels and reassert the dense value mask."""
    config = config or {}
    pc_dir = os.path.join(model_path, "point_cloud", f"iteration_{iteration}")
    pref_path = os.path.join(pc_dir, "prefix_levels.npy")
    levels_path = pref_path if os.path.exists(pref_path) else os.path.join(pc_dir, "csa_levels.npy")
    csa_enabled = bool(config.get("verified_growth", config.get("csa", False)))
    # The backend manifest owns method identity. A stale level sidecar left in
    # a reused output directory must never turn a native baseline into CSA.
    if not csa_enabled:
        return False
    if not os.path.exists(levels_path):
        raise RuntimeError(
            f"backend config marks this as a CSA model, but {levels_path} is missing")

    levels_np = np.load(levels_path)
    if levels_np.ndim != 1 or levels_np.shape[0] != gaussians.get_xyz.shape[0]:
        raise RuntimeError(
            f"CSA level shape {levels_np.shape} does not match "
            f"{gaussians.get_xyz.shape[0]} Gaussians")
    if not np.issubdtype(levels_np.dtype, np.integer):
        raise RuntimeError(f"CSA levels in {levels_path} must be integer-valued")
    max_level = int(levels_np.max()) if levels_np.size else 0
    # On the 4D linearized band chain the level ceiling is angular + temporal
    # (csa_chain_cap), not the angular degree alone.
    model_max = int(getattr(gaussians, "csa_chain_cap", gaussians.max_sh_degree))
    configured_max = int(config.get("max_band", config.get("csa_max_band", model_max)))
    if max_level > configured_max or max_level > model_max:
        raise RuntimeError(
            f"CSA level {max_level} exceeds configured/model maximum "
            f"{configured_max}/{model_max}")

    levels = torch.as_tensor(
        levels_np, dtype=torch.uint8, device=gaussians.get_xyz.device)
    if getattr(gaussians, "csa_storage", "dense") == "packed":
        if (gaussians.csa_levels is None
                or not torch.equal(gaussians.csa_levels.to(torch.uint8), levels)):
            raise RuntimeError(
                "packed_model.npz levels disagree with csa_levels.npy")
    else:
        gaussians.csa_storage = "dense"
        gaussians.csa_init_levels(levels)
    print(f"[Flash4DGS] Restored prefix band levels from {levels_path} (max band {max_level})")
    return True


def render_set(model_path, name, iteration, views, gaussians, pipeline, background, train_test_exp, separate_sh):
    render_path = os.path.join(model_path, name, "ours_{}".format(iteration), "renders")
    gts_path = os.path.join(model_path, name, "ours_{}".format(iteration), "gt")

    makedirs(render_path, exist_ok=True)
    makedirs(gts_path, exist_ok=True)

    for idx, view in enumerate(tqdm(views, desc="Rendering progress")):
        rendering = render(
            view, gaussians, pipeline, background,
            use_trained_exp=train_test_exp, separate_sh=separate_sh,
            clamp_output=True)["render"]
        gt = view.original_image[0:3, :, :]

        if train_test_exp:
            rendering = rendering[..., rendering.shape[-1] // 2:]
            gt = gt[..., gt.shape[-1] // 2:]

        torchvision.utils.save_image(rendering, os.path.join(render_path, '{0:05d}'.format(idx) + ".png"))
        torchvision.utils.save_image(gt, os.path.join(gts_path, '{0:05d}'.format(idx) + ".png"))

def render_sets(dataset : ModelParams, iteration : int, pipeline : PipelineParams,
                skip_train : bool, skip_test : bool, separate_sh: bool,
                backend="3dgs", fastgs_mult=0.5, backend_config=None):
    with torch.no_grad():
        if bool(getattr(dataset, "dynamic", False)):
            # RT-4DGS model shape is restored from cfg_args (ModelParams).
            gaussians = GaussianModel(
                dataset.sh_degree, gaussian_dim=4, time_duration=(0.0, 1.0),
                rot_4d=True, sh_degree_t=int(getattr(dataset, "sh_degree_t", 2)))
        else:
            gaussians = GaussianModel(dataset.sh_degree)
        scene = Scene(dataset, gaussians, load_iteration=iteration, shuffle=False,
                      skip_train_cameras=skip_train)
        configure_render_backend(gaussians, backend, fastgs_mult)
        restore_pipeline_render_state(pipeline, backend_config)
        restore_csa_render_state(
            gaussians, dataset.model_path, scene.loaded_iter, backend_config)
        print(f"Rendering backend: {backend}"
              + (f" (mult={fastgs_mult:g})" if backend in ("flash4dgs", "fastgs") else ""))

        bg_color = [1,1,1] if dataset.white_background else [0, 0, 0]
        background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

        if not skip_train:
             render_set(dataset.model_path, "train", scene.loaded_iter, scene.getTrainCameras(), gaussians, pipeline, background, dataset.train_test_exp, separate_sh)

        if not skip_test:
             render_set(dataset.model_path, "test", scene.loaded_iter, scene.getTestCameras(), gaussians, pipeline, background, dataset.train_test_exp, separate_sh)

if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Testing script parameters")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument("--skip_test", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--backbone", choices=("flash4dgs", "fastgs", "3dgs"), default=None,
                        help="override backend_config.json for this render")
    parser.add_argument("--tile_mult", "--mult", "--fastgs_mult", dest="fastgs_mult",
                        type=float, default=None,
                        help="override the FastGS Compact-Box multiplier")
    args = get_combined_args(parser)
    print("Rendering " + args.model_path)

    # Initialize system state (RNG)
    safe_state(args.quiet)

    backend_config = load_backend_config(args.model_path)
    backend, fastgs_mult = resolve_backend_config(
        args.model_path, getattr(args, "backbone", None),
        getattr(args, "fastgs_mult", None), backend_config)
    render_sets(model.extract(args), args.iteration, pipeline.extract(args),
                args.skip_train, args.skip_test, SPARSE_ADAM_AVAILABLE,
                backend=backend, fastgs_mult=fastgs_mult,
                backend_config=backend_config)

restore_prefix_render_state = restore_csa_render_state
