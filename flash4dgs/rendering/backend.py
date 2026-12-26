import json
import math
import os

import numpy as np
import torch

from flash4dgs.rendering.renderer import require_rasterizer


BACKEND_CONFIG_FILENAME = "backend_config.json"


def load_backend_config(model_path):
    """Load the optional training-backend sidecar from a model directory."""
    path = os.path.join(model_path, BACKEND_CONFIG_FILENAME)
    if not os.path.exists(path):
        print(f"[Flash4DGS] {path} is missing: drawing with tile multiplier 0.5 "
              "(VRU models are trained with 1.0)")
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
    if backend != "flash4dgs":
        raise RuntimeError(
            f"unsupported rendering backend {backend!r}; expected 'flash4dgs'")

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
    if backend in ("flash4dgs", "fastgs"):
        require_rasterizer()
    gaussians.backbone = "flash4dgs" if backend in ("flash4dgs", "fastgs") else backend
    gaussians.fastgs = backend in ("flash4dgs", "fastgs")
    gaussians.fastgs_mult = float(fastgs_mult)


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


restore_prefix_render_state = restore_csa_render_state
