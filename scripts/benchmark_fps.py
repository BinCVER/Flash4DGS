"""Rendering throughput, measured the way Spacetime Gaussians measures it.

Adopting a published baseline's protocol is the only way our FPS number
means anything next to theirs: 4DGS reports 114 FPS but ships no timing
code and names no GPU, whereas STG's test.py is explicit, so we follow it.

Their protocol (SpacetimeGaussians/test.py and its renderer):
  * four passes over every test camera;
  * the first eleven frames of each pass are discarded as warmup;
  * each frame is timed individually between torch.cuda.synchronize()
    calls, covering rasterizer-settings construction, appearance
    evaluation and the rasterizer call, but not ground-truth loading,
    image writing or metrics;
  * the reported figure is the mean over the kept frames.

Two additions. With several models given, the passes interleave. The GPU's
clocks fall as it heats -- five scenes measured back to back gave
576/580/446/505/658 FPS while a comparable model measured alone on a cool
card gave 722 -- so interleaving spreads that drift over every model
instead of penalizing whichever runs last.

And the GPU multiplies matrices for a second before each pass, outside the
clock. The driver slows down a card that has been idle, for example while the
photos were decoded, and raises the clock only once the card looks busy:
after about 0.3 s, which is half of a run of four passes, or not at all while
a small model keeps the card waiting most of the time. One N3DV model read
2070 and 2609 FPS from a sleeping card, 3848 and 3861 FPS with the matrices.

--aligned 1 narrows the timed region to what the baseline times: their
screenspace buffer is allocated before their first synchronize and their
visibility mask is taken after their last one, while ours allocates two
buffers and calls .nonzero() inside. Without it our number is pessimistic;
with it the two timed regions correspond operation for operation.

--rasterizer ex4dgs times the same models through the rasterizer Ex4DGS ships
(diff_gaussian_rasterization_df, its fork of the mip-splatting kernel), following
Ex4DGS's gaussian_renderer.render step for step: the 4D Gaussian is conditioned
on the frame time in Python (conditional mean and covariance, temporal marginal
on the opacity), the 4DSH colour is evaluated in Python (eval_shfs_4d, the torch
reference of our CUDA path) and the kernel receives precomputed covariances and
colours; the per-frame buffers Ex4DGS allocates inside its render (screen-space
means, flow direction, sub-pixel offsets) are allocated inside the timed region
too, and kernel_size / min_depth / max_depth take Ex4DGS's defaults (0.1, 0.2,
300).  --rasterizer both interleaves both paths in one session.  --check 1 first
renders every tenth test frame once per path and prints PSNR against the ground
truth and between the two paths, so a wrong slicing cannot hide behind a fast
number.

--cps 1 (or legacy --packed 1) switches every model that carries per-Gaussian
levels to Compact Prefix Storage (CPS) after loading: the dense (N, 47, 3)
coefficient tensor is released and the Flash4DGS kernel reads each Gaussian's
active rows from the CPS buffer.  It needs a Flash4DGS rasterizer build with
CPS layout support; models without levels (Uniform 4DSH) store every row and
stay dense.

--frozen 1 draws through renderer.freeze_flash4dgs_render
(rasterizer/batch_render.freeze): static model inputs (detached
contiguous raw parameters with scaling_modifier applied, active SH rows packed
into CPS order when given dense storage with levels, background tuple, 3D/2D
Mip filter settings, and precomputed camera-tone scale) are prepared once
before the clock starts, and each frame draws through the batch rasterizer
without autograd.  The pixels are bit-identical to the default render() path
(--check 1 compares them with the ground truth all the same).

Usage: python scripts/benchmark_fps.py <model_dir> [<model_dir> ...]
       [--passes 4] [--warmup 11] [--iteration 7000] [--aligned 1]
       [--rasterizer flash4dgs|ex4dgs|both] [--kernel_size 0.1] [--check 1]
       [--cps 1] [--frozen 1]
Every flag takes a value, so it is --aligned 1, never a bare --aligned.
"""
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.getcwd())

from flash4dgs.model.gaussian_model import GaussianModel  # noqa: E402
from flash4dgs.rendering.renderer import render  # noqa: E402
from flash4dgs.config.arguments import load_model_args  # noqa: E402
from flash4dgs.rendering.backend import (configure_render_backend, load_backend_config,  # noqa: E402
                                         resolve_backend_config, restore_csa_render_state)
from flash4dgs.data.scene import Scene  # noqa: E402
from flash4dgs.training.options import bind_mip_filters  # noqa: E402


def load_model(model_dir, iteration):
    """Load a saved 4D model, pipeline parameters, held-out test views, and background."""
    dataset, pipe = load_model_args(model_dir, "benchmark_fps.py")
    config = load_backend_config(dataset.model_path)
    backend, mult = resolve_backend_config(dataset.model_path, config=config)
    gaussians = GaussianModel(
        dataset.sh_degree, gaussian_dim=4, time_duration=(0.0, 1.0),
        rot_4d=True, sh_degree_t=int(getattr(dataset, "sh_degree_t", 2)))
    mip_filter_3d = bool(getattr(dataset, "mip_filter_3d", False))
    scn = Scene(dataset, gaussians, load_iteration=iteration, shuffle=False,
                skip_train_cameras=not mip_filter_3d)
    bind_mip_filters(dataset, scn, gaussians)
    configure_render_backend(gaussians, backend, mult)
    restore_csa_render_state(gaussians, dataset.model_path, scn.loaded_iter, config)
    bg_vals = [1.0, 1.0, 1.0] if getattr(dataset, "white_background", False) else [0.0, 0.0, 0.0]
    background = torch.tensor(bg_vals, dtype=torch.float32, device="cuda")
    return gaussians, pipe, scn.getTestCameras(), background


def pack_for_render(gaussians):
    """Keep only the active coefficient rows resident (CPS); False if the
    model has no per-Gaussian prefix levels and therefore stays dense."""
    from flash4dgs.rendering.renderer import FLASH4DGS_CPS_AVAILABLE
    if not FLASH4DGS_CPS_AVAILABLE:
        sys.exit("[fps] --cps 1 needs the rasterizer built "
                 "(run: cd rasterizer && python setup.py build_ext --inplace)")
    if gaussians.csa_levels is None or gaussians.csa_units is not None:
        return False
    gaussians.csa_pack_dense_storage()
    return True


def frozen_render_fn(gaussians, pipe, background):
    """Render closure of the inference path: the model is bound once, a call
    passes the camera and returns the image."""
    from flash4dgs.rendering.renderer import (FLASH4DGS_INFERENCE_AVAILABLE,
                                   freeze_flash4dgs_render)
    if not FLASH4DGS_INFERENCE_AVAILABLE:
        sys.exit("[fps] --frozen 1 needs the rasterizer built "
                 "(run: cd rasterizer && python setup.py build_ext --inplace)")
    return freeze_flash4dgs_render(gaussians, pipe, background)


def require_idle(flags, max_util=25, max_mem_mib=4000):
    """Refuse to measure on a busy card.

    A training job sharing the GPU changes the answer by more than the
    effect being measured: the same model read 243.8 FPS against a
    training run at 82% utilization and 658 under a different protocol on
    an idle card, so a number taken here is not interpretable at all.
    """
    if "--allow-busy" in flags:
        return
    import statistics
    import subprocess
    # A desktop keeps roughly 1.5 GB resident and blips a few percent, so the
    # thresholds sit well above that and below a training run (80%, 7-13 GB);
    # the median of three samples ignores the blips.
    utils, mems = [], []
    try:
        for _ in range(3):
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=30).stdout.strip()
            u, m = (int(x) for x in out.split(",")[:2])
            utils.append(u)
            mems.append(m)
            time.sleep(1)
        util, mem = statistics.median(utils), statistics.median(mems)
    except Exception as exc:                       # no nvidia-smi, no guard
        print(f"[fps] could not read GPU state ({exc}); measuring anyway")
        return
    if util > max_util or mem > max_mem_mib:
        sys.exit(
            f"[fps] GPU is busy ({util}% utilization, {mem} MiB in use); "
            f"throughput measured now would reflect the other job. Wait for "
            f"it, or pass --allow-busy 1 to override.")


def aligned_render_fn(gaussians, pipe, views, background):
    """Render closure whose timed work matches the STG baseline's.

    Skips the blocking visibility nonzero() call and display clamping inside
    the timed region so the timed work matches the baseline operation for
    operation.
    """
    def render_one(view):
        """Render one view without visibility extraction or display clamping."""
        return render(view, gaussians, pipe, background,
                      want_visibility=False,
                      clamp_output=False)
    return render_one


def ex4dgs_render_fn(gaussians, pipe, views, background, kernel_size=0.1,
                     min_depth=0.2, max_depth=300.0):
    """Render closure through Ex4DGS's rasterizer, mirroring its render().

    Ex4DGS (its gaussian_renderer/__init__.py) conditions its Gaussians on the
    frame time in Python, lets the kernel evaluate the angular SH, allocates
    the screen-space, flow and sub-pixel buffers per frame, and calls
    diff_gaussian_rasterization_df (its fork of the mip-splatting kernel) with
    kernel_size 0.1 and the dataset's near/far (0.2 / 300).  The same sequence
    for our 4D model, with the RT-4DGS conditioning: the frame-independent
    part (conditional 3D covariance cov_xx - cov_xt cov_xt^T / cov_tt, the mean
    drift direction cov_xt / cov_tt, the temporal variance) is computed once
    per model, like Ex4DGS's static per-model state; per frame, inside the
    clock, the Gaussians alive at t are selected (temporal marginal > 0.05,
    the rule the RT-4DGS / FastGS 4D kernels apply in CUDA), their mean
    drifts by (t - mu_t), the opacity takes the marginal, the 4DSH
    coefficients collapse to 16 angular coefficients with
    cos(2 pi k (mu_t - t) / L) weights, and the kernel does the rest.  These
    per-frame quantities equal the model's reference slicing helpers exactly
    (checked to 0 difference).  Note the kernel multiplies every opacity by
    its mip-splatting compensation sqrt(det0/det1), which our models were not
    trained with: the images lose ~3 dB against the ground truth, the timing
    does not depend on it.
    """
    from diff_gaussian_rasterization_df import (
        GaussianRasterizationSettings as DFSettings,
        GaussianRasterizer as DFRasterizer)
    from flash4dgs.utils.general_utils import build_scaling_rotation_4d, strip_symmetric

    pc = gaussians
    duration = float(pc.time_duration[1] - pc.time_duration[0])
    height, width = int(views[0].image_height), int(views[0].image_width)
    n_ang = (pc.max_sh_degree + 1) ** 2
    n_t = int(pc.active_sh_degree_t) + 1
    # frame-independent state
    L = build_scaling_rotation_4d(pc.get_scaling_xyzt, pc._rotation, pc._rotation_r)
    cov4 = L @ L.transpose(1, 2)
    cov11, cov12, cov_t = cov4[:, :3, :3], cov4[:, :3, 3], cov4[:, 3, 3:4]
    cond = cov11 - (cov12[:, :, None] @ cov12[:, None, :]) / cov_t[:, :, None]
    # fp32 rounding of cov12^2 / cov_t leaves 2-4% of the conditional covariances
    # slightly indefinite (one negative eigenvalue); our kernels draw those and so
    # does the vanilla kernel (dropping them costs 1.6 dB of agreement).  A few per
    # ten thousand are indefinite enough (two negative eigenvalues, negative trace)
    # to project to a negative-definite 2D covariance: the vanilla kernel then gets
    # a NaN radius, converts it to INT_MIN, books a full tile rectangle it never
    # writes, and the sort reads garbage (illegal memory access).  RT-4DGS guards
    # this with "(int)radius <= 0.4"; here the same Gaussians are removed once.
    import numpy as np
    eig = np.linalg.eigvalsh(cond.double().cpu().numpy())                  # (N, 3)
    ok = torch.from_numpy(((eig < 0).sum(1) < 2) & (eig.sum(1) > 0)).cuda()
    keep = ok & torch.isfinite(cond).all(2).all(1) & torch.isfinite(cov12 / cov_t).all(1)
    dropped = int((~keep).sum())
    if dropped:
        print(f"[ex4dgs path] {dropped} of {keep.numel()} Gaussians ({100 * dropped / keep.numel():.3f}%) "
              f"have an indefinite conditional covariance the vanilla kernel cannot bin; dropped")
    idx = keep.nonzero(as_tuple=True)[0]
    cov3D = strip_symmetric(cond[idx]).contiguous()
    drift = (cov12[idx] / cov_t[idx]).contiguous()                         # (N, 3)
    cov_t = cov_t[idx].contiguous()
    mu_t, xyz, opacity0 = pc.get_t[idx].contiguous(), pc.get_xyz[idx].contiguous(), pc.get_opacity[idx].contiguous()
    n = xyz.shape[0]
    feats = pc.get_features[idx, :n_ang * n_t, :].reshape(n, n_t, n_ang * 3).contiguous()
    ks = torch.arange(n_t, dtype=torch.float32, device="cuda")[None, :]   # (1, n_t)
    sh_degree = int(pc.active_sh_degree)

    def render_one(view):
        """Slice the 4D model at view.time and render through Ex4DGS's rasterizer."""
        t = float(view.time)
        dt = t - mu_t                                                    # (N, 1)
        marginal = torch.exp(-0.5 * dt * dt / cov_t)
        # The 4D kernels (RT-4DGS and our FastGS port, forward.cu "mask =
        # marginal_t > 0.05") draw only the Gaussians alive at t; a 3D kernel
        # cannot apply that rule itself, so the visible set is selected here,
        # per frame, inside the clock.
        sel = (marginal[:, 0] > 0.05).nonzero(as_tuple=True)[0]
        dt, marginal = dt[sel], marginal[sel]
        means3D = xyz[sel] + drift[sel] * dt
        opacity = opacity0[sel] * marginal
        weights = torch.cos(2.0 * math.pi * ks * (-dt) / duration)       # (M, n_t)
        shs = torch.bmm(weights[:, None, :], feats[sel]).view(-1, n_ang, 3)
        cov = cov3D[sel]
        screenspace = torch.zeros_like(means3D) + 0
        flow = torch.zeros_like(means3D) + 0
        subpixel = torch.zeros((height, width, 2), dtype=torch.float32,
                               device="cuda")
        settings = DFSettings(
            image_height=height, image_width=width,
            tanfovx=math.tan(view.FoVx * 0.5), tanfovy=math.tan(view.FoVy * 0.5),
            kernel_size=kernel_size, subpixel_offset=subpixel, bg=background,
            scale_modifier=1.0, viewmatrix=view.world_view_transform,
            projmatrix=view.full_proj_transform, sh_degree=sh_degree,
            campos=view.camera_center, prefiltered=False,
            min_depth=min_depth, max_depth=max_depth, debug=False)
        out = DFRasterizer(raster_settings=settings)(
            means3D=means3D, means2D=screenspace, dir3D=flow, opacities=opacity,
            shs=shs, cov3D_precomp=cov)
        return out[0]
    return render_one


def check_render(label, gaussians, pipe, views, background, fns, stride=10):
    """PSNR of every path against the ground truth (and between paths) on
    every `stride`-th test frame, so the timed renders are known to be right."""
    def psnr(a, b):
        """Whole-image PSNR in dB between two [0, 1] tensors."""
        return float(-10.0 * torch.log10(((a - b) ** 2).mean()))
    names = list(fns)
    acc = {n: [] for n in names}
    cross = []
    for view in views[::stride]:
        gt = view.original_image[0:3].cuda().clamp(0, 1)
        imgs = {}
        for n in names:
            img = fns[n](view) if fns[n] is not None else render(
                view, gaussians, pipe, background)
            if isinstance(img, dict):      # render()/render_fastgs return a dict
                img = img["render"]
            imgs[n] = img.clamp(0, 1)
            acc[n].append(psnr(imgs[n], gt))
        if len(names) == 2:
            cross.append(psnr(imgs[names[0]], imgs[names[1]]))
    line = "  ".join(f"{n}: {sum(v) / len(v):.2f} dB" for n, v in acc.items())
    if cross:
        line += f"  |  {names[0]} vs {names[1]}: {sum(cross) / len(cross):.2f} dB"
    print(f"[check] {label:44s} {len(views[::stride])} frames  {line}")


WAKE_SECONDS = 1.0


def wake_gpu():
    """Bring an idle GPU up to its full clock; nothing is left in its queue."""
    block = torch.ones(2048, 2048, device="cuda")
    end = time.perf_counter() + WAKE_SECONDS
    while time.perf_counter() < end:
        torch.mm(block, block)
        torch.cuda.synchronize()


def timed_pass(gaussians, pipe, views, background, warmup, render_fn=None):
    """One pass over the cameras; returns the kept per-frame seconds."""
    kept = []
    for idx, view in enumerate(views):
        torch.cuda.synchronize()
        start = time.perf_counter()
        if render_fn is None:
            render(view, gaussians, pipe, background)
        else:
            render_fn(view)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        if idx > warmup - 1:
            kept.append(elapsed)
    return kept


def main():
    """Run interleaved STG-protocol FPS measurements across one or more models."""
    argv = sys.argv[1:]
    flags, dirs, i = {}, [], 0
    while i < len(argv):                  # a flag consumes its value, so that
        if argv[i].startswith("--"):      # "--passes 4" cannot leave "4"
            flags[argv[i]] = argv[i + 1]  # sitting in the model list
            i += 2
        else:
            dirs.append(argv[i])
            i += 1

    def opt(flag, default):
        """Parse an integer flag value or return its default."""
        return int(flags.get(flag, default))
    passes, warmup = opt("--passes", 4), opt("--warmup", 11)
    iteration = opt("--iteration", 30000)

    aligned = "--aligned" in flags and flags["--aligned"] not in ("0", "false")
    rasterizer = flags.get("--rasterizer", "flash4dgs")
    if rasterizer == "fastgs":
        rasterizer = "flash4dgs"
    if rasterizer not in ("flash4dgs", "ex4dgs", "both"):
        sys.exit(f"[fps] --rasterizer must be flash4dgs, ex4dgs or both, got {rasterizer!r}")
    paths = ["flash4dgs", "ex4dgs"] if rasterizer == "both" else [rasterizer]
    kernel_size = float(flags.get("--kernel_size", 0.1))
    check = "--check" in flags and flags["--check"] not in ("0", "false")
    packed = (("--cps" in flags and flags["--cps"] not in ("0", "false"))
              or ("--packed" in flags and flags["--packed"] not in ("0", "false")))
    frozen = "--frozen" in flags and flags["--frozen"] not in ("0", "false")

    require_idle(flags)
    loaded, samples = [], {(d, r): [] for d in dirs for r in paths}
    csr = set()
    with torch.no_grad():
        for d in dirs:
            loaded.append((d,) + load_model(d, iteration))
            if packed and pack_for_render(loaded[-1][1]):
                csr.add(d)
        fns = {}
        for d, g, p, v, bg in loaded:
            if frozen:
                fns[(d, "flash4dgs")] = frozen_render_fn(g, p, bg)
            else:
                fns[(d, "flash4dgs")] = aligned_render_fn(g, p, v, bg) if aligned else None
            # The Ex4DGS path imports Ex4DGS's rasterizer; build it only on request.
            fns[(d, "ex4dgs")] = (ex4dgs_render_fn(g, p, v, bg, kernel_size)
                                  if "ex4dgs" in paths else None)
        if check:
            for d, g, p, v, bg in loaded:
                check_render("/".join(d.rstrip("/").split("/")[-2:]), g, p, v, bg,
                             {r: fns[(d, r)] for r in paths})
        for _ in range(passes):
            for d, gaussians, pipe, views, bg in loaded:
                for r in paths:
                    wake_gpu()
                    samples[(d, r)] += timed_pass(
                        gaussians, pipe, views, bg, warmup, fns[(d, r)])

    scope = ("timed region matched to the baseline's: buffers preallocated, "
             "no visibility nonzero()" if aligned else
             "the full render call")
    if frozen:
        scope = ("the frozen draw: frame-independent inputs prepared before "
                 "the clock, drawn without autograd")
    print(f"device: {torch.cuda.get_device_name(0)}; STG protocol: "
          f"{passes} passes, {warmup} warmup frames per pass, mean of "
          f"per-frame times around {scope}; GPU woken by {WAKE_SECONDS:g} s of "
          f"matrix products before each pass; ex4dgs path = "
          f"diff_gaussian_rasterization_df with python-side 4D slicing and 4DSH "
          f"colours, per-frame buffers inside the clock, kernel_size {kernel_size:g}")
    for d, gaussians, pipe, views, _ in loaded:
        for r in paths:
            s = samples[(d, r)]
            mean_ms = 1000.0 * sum(s) / len(s)
            label = "/".join(d.rstrip("/").split("/")[-2:])
            tag = f"[{r}]" if len(paths) > 1 or r != "flash4dgs" else ""
            if r == "flash4dgs" and d in csr:
                tag = "[cps]"
            if r == "flash4dgs" and frozen:
                tag = "[cps,frozen]" if d in csr else "[frozen]"
            print(f"{label:44s} {tag:8s} {1000.0 / mean_ms:7.1f} FPS  "
                  f"({mean_ms:.2f} ms over {len(s)} frames, "
                  f"{gaussians.get_xyz.shape[0]:,} Gaussians, "
                  f"{views[0].image_width}x{views[0].image_height})")


if __name__ == "__main__":
    main()
