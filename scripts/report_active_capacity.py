"""Active optional rows of a saved Flash4DGS/uniform model, two ways.

  model:      sum_i N_row(l_i) / (47 n)                      (Table `controlled`, "model")
  image-wtd:  sum_i w_i N_row(l_i) / (47 sum_i w_i)          ("image-wtd.", Eq. blendweight)

w_i is the accumulated blending weight of primitive i over `--views` held-out
frames spread over the sequence (gradient of the summed image with respect to a
constant per-primitive colour, as in dc_intervention.py).

Usage: python scripts/report_active_capacity.py <model_dir> [<model_dir> ...]
       [--iteration 30000] [--views 24] [--json out.json]
"""
import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.getcwd())

from flash4dgs.model.gaussian_model import GaussianModel  # noqa: E402
from flash4dgs.rendering.renderer import render  # noqa: E402
from flash4dgs.config.arguments import load_model_args  # noqa: E402
from flash4dgs.rendering.backend import (configure_render_backend, load_backend_config,  # noqa: E402
                                         resolve_backend_config, restore_csa_render_state)
from flash4dgs.data.scene import Scene  # noqa: E402
from flash4dgs.training.options import bind_mip_filters  # noqa: E402

ROWS = [0, 3, 8, 15, 31, 47]


def load(model_dir, iteration):
    """Load a saved 4D model, pipeline parameters, and scene for capacity reporting."""
    dataset, pipe = load_model_args(model_dir, "report_active_capacity.py")
    config = load_backend_config(dataset.model_path)
    backend, mult = resolve_backend_config(dataset.model_path, config=config)
    gaussians = GaussianModel(dataset.sh_degree, gaussian_dim=4, time_duration=(0.0, 1.0),
                              rot_4d=True, sh_degree_t=int(getattr(dataset, "sh_degree_t", 2)))
    mip_filter_3d = bool(getattr(dataset, "mip_filter_3d", False))
    scn = Scene(dataset, gaussians, load_iteration=iteration, shuffle=False,
                skip_train_cameras=not mip_filter_3d)
    bind_mip_filters(dataset, scn, gaussians)
    configure_render_backend(gaussians, backend, mult)
    if not restore_csa_render_state(gaussians, dataset.model_path, scn.loaded_iter, config):
        # Native uniform baseline without a level sidecar: every row active.
        gaussians.csa_levels = torch.full((gaussians.get_xyz.shape[0],), 5,
                                          dtype=torch.uint8, device="cuda")
    return gaussians, pipe, scn


def measure(model_dir, iteration, n_views):
    """Compute unweighted and blending-weight-weighted active optional SH row shares."""
    gaussians, pipe, scn = load(model_dir, iteration)
    bg = torch.tensor([0.0, 0.0, 0.0], device="cuda")
    views = scn.getTestCameras()
    step = max(1, len(views) // n_views)
    views = views[::step][:n_views]
    n = gaussians.get_xyz.shape[0]
    weight = torch.zeros(n, device="cuda")
    for view in views:
        colors = torch.ones((n, 3), device="cuda", requires_grad=True)
        render(view, gaussians, pipe, bg, override_color=colors)["render"].sum().backward()
        weight += colors.grad[:, 0].detach()
    levels = gaussians.csa_levels.long()
    rows = torch.tensor(ROWS, device="cuda", dtype=torch.float32)[levels]
    model_frac = float(rows.mean() / 47.0)
    image_frac = float((weight * rows).sum() / (47.0 * weight.sum().clamp(min=1e-9)))
    hist = torch.bincount(levels, minlength=6).tolist()
    return {"n": int(n), "views": len(views), "model": model_frac, "image": image_frac,
            "levels_hist": hist}


def main():
    """Report model and image-weighted active SH capacity for each saved model."""
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dirs", nargs="+")
    ap.add_argument("--iteration", type=int, default=30000)
    ap.add_argument("--views", type=int, default=24)
    ap.add_argument("--json", default=None)
    a, _ = ap.parse_known_args()
    out = {}
    if a.json and os.path.exists(a.json):
        out = json.load(open(a.json))
    for d in a.model_dirs:
        key = d.rstrip("/")
        r = measure(d, a.iteration, a.views)
        out[key] = r
        print(f"{key}: n={r['n']:,} model {100 * r['model']:.1f}%  image-wtd {100 * r['image']:.1f}%  "
              f"levels {r['levels_hist']}", flush=True)
        if a.json:
            json.dump(out, open(a.json, "w"), indent=1)
        torch.cuda.empty_cache()
    print("CAPACITY_DONE")


if __name__ == "__main__":
    main()
