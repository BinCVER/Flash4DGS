"""Validation of option combinations, automatic schedules and Mip filter binding."""

import math
import sys
from dataclasses import dataclass
from typing import Set, Tuple

from flash4dgs.utils.training_resume import (
    scheduled_densification_iterations,
    scheduled_fastgs_final_prunes,
)


@dataclass
class TrainingSchedule:
    """Resolved mode flags and scheduled topology boundaries for one run."""

    dynamic_batch: int
    appearance_only: bool
    csa_on: bool
    warm_start: bool
    dynamic_csa: bool
    online_growth: bool
    active_sh_adam: bool
    topology_overlap: bool
    prune_schedule: str
    densification_iterations: Tuple[int, ...]
    fastgs_final_prune_iterations: Tuple[int, ...]
    topology_boundaries: Tuple[int, ...]
    dense_sh_iterations: Set[int]


def resolve_schedule_options(dataset, opt):
    """Normalize option aliases and resolve -1 schedule sentinels before logging run_config."""
    if not bool(getattr(dataset, "dynamic", False)):
        sys.exit("--dynamic is required; only dynamic 4D scenes are supported")
    if str(getattr(opt, "backbone", "flash4dgs")).lower() == "fastgs":
        opt.backbone = "flash4dgs"
    if str(getattr(opt, "csa_storage", "dense")).lower() == "cps":
        opt.csa_storage = "packed"
    prune_schedule = str(getattr(opt, "fastgs_final_prune_schedule", "scaled"))
    if prune_schedule not in ("scaled", "legacy"):
        sys.exit("--fastgs_final_prune_schedule is scaled or legacy")
    # The scaled schedule: FastGS final prunes on a schedule scaled to the run
    # (flash4dgs/config/arguments.py); with it the densification window and the
    # position-lr decay follow --iterations too, where left at -1.
    final_prunes = (str(getattr(opt, "backbone", "flash4dgs")) in ("flash4dgs", "fastgs")
                    and not bool(getattr(opt, "fastgs_skip_final_prunes", False))
                    and int(opt.appearance_only_iter) <= 0
                    and prune_schedule == "scaled")
    if int(opt.densify_until_iter) < 0:
        opt.densify_until_iter = (min(15_000, int(opt.iterations) // 2)
                                  if final_prunes else 15_000)
        print(f"[densify] densification until iteration {opt.densify_until_iter}"
              + (f" (half of --iterations {int(opt.iterations)}, at most 15000; FastGS final prunes at "
                 f"{list(scheduled_fastgs_final_prunes(opt.densify_until_iter, opt.iterations)) or 'none'})"
                 if final_prunes else ""))
    if int(opt.position_lr_max_steps) < 0:
        # Follows --iterations only where final prunes fall in the run (the
        # compressed 30k schedule); a run that keeps densifying to its end, or
        # any run of 30k or more, keeps the 30000 of before.
        lr_follows = final_prunes and bool(scheduled_fastgs_final_prunes(
            opt.densify_until_iter, opt.iterations, prune_schedule))
        opt.position_lr_max_steps = min(30_000, int(opt.iterations)) if lr_follows else 30_000
        print(f"[lr] position lr decays over {opt.position_lr_max_steps} iterations"
              + (f" (follows --iterations {int(opt.iterations)}, at most 30000)" if lr_follows else ""))
    if str(getattr(opt, "rig_guard", "auto")) == "off":
        # Recorded as the code before the guard recorded an unguarded run.
        opt.rig_guard_radius, opt.rig_guard_drift = 0.0, 0.0
    return prune_schedule


def validate_training_options(dataset, opt):
    """Validate backbone, optimizer, batch size and densification-cap combinations."""
    if not bool(getattr(dataset, "dynamic", False)):
        sys.exit("--dynamic is required; only dynamic 4D scenes are supported")
    if int(getattr(dataset, "sh_degree", 3)) != 3:
        sys.exit("--sh_degree must be 3; the 4D batch rasterizer supports angular degree 3 only")
    if str(getattr(opt, "backbone", "flash4dgs")) not in ("flash4dgs", "fastgs"):
        sys.exit("--dynamic requires --backbone flash4dgs")
    if str(getattr(opt, "optimizer_type", "default")) != "default":
        sys.exit("--dynamic requires --optimizer_type default")
    if float(getattr(opt, "lambda_rigid", 0.0)) != 0.0:
        sys.exit("--lambda_rigid must be 0")
    dynamic_batch = int(getattr(opt, "batch_size", 1))
    if dynamic_batch < 1:
        sys.exit("--batch_size must be >= 1")
    if bool(getattr(opt, "densify_cap_growth_only", False)):
        if int(opt.densify_until_num_points) < 0:
            sys.exit("--densify_cap_growth_only needs --densify_until_num_points")
        if str(getattr(opt, "backbone", "flash4dgs")) in ("flash4dgs", "fastgs") \
                and not bool(getattr(opt, "fastgs_stock_densify", False)):
            # The VCD densifier selects growth from its own scores, which this
            # switch does not gate, so the ceiling would stop bounding memory.
            sys.exit("--densify_cap_growth_only needs --fastgs_stock_densify "
                     "on the FastGS backbone")
    return dynamic_batch


def validate_csa_options(dataset, opt, gaussians, appearance_only, dynamic_csa,
                         warm_start, online_growth, active_sh_adam,
                         checkpoint_iterations, checkpoint):
    """Validate all CSA/Flash4DGS appearance-growth option combinations."""
    uniform_level = int(opt.csa_uniform_level)
    init_level = int(opt.csa_init_level)
    max_band = int(opt.csa_max_band)
    band_cap = int(gaussians.csa_chain_cap)
    if max_band < 0 or max_band > band_cap:
        sys.exit(f"--max_band must be in [0, {band_cap}] "
                 "(angular degree, plus the temporal blocks on the 4D "
                 "chain)")
    if uniform_level < -1:
        sys.exit("--csa_uniform_level must be -1 (dynamic) or non-negative")
    if uniform_level > max_band:
        sys.exit("--csa_uniform_level cannot exceed --max_band")
    if init_level < 0 or init_level > max_band:
        sys.exit("--csa_init_level must be in [0, --max_band]")
    if str(opt.csa_init_mode) not in ("zero", "checkpoint_energy"):
        sys.exit("--csa_init_mode must be 'zero' or 'checkpoint_energy'")
    if str(opt.csa_allocator) not in ("v4", "exchange"):
        sys.exit("--csa_allocator must be 'v4' or 'exchange'")
    if not math.isclose(
            float(opt.lambda_dssim), 0.2,
            rel_tol=0.0, abs_tol=1e-12):
        sys.exit(
            "CSA experiments are locked to the standard 3DGS loss: "
            "--lambda_dssim 0.2")
    if float(getattr(opt, "depth_l1_weight_init", 0.0)) != 0.0 \
            or float(getattr(opt, "depth_l1_weight_final", 0.0)) != 0.0:
        sys.exit(
            "CSA experiments use only the standard 3DGS image loss; "
            "set --depth_l1_weight_init 0 "
            "--depth_l1_weight_final 0")
    if str(opt.csa_probe_stat) not in ("mean", "cross"):
        sys.exit("--csa_probe_stat must be 'mean' or 'cross'")
    if str(opt.csa_probe_batch) not in ("streaming", "frozen"):
        sys.exit("--csa_probe_batch must be 'streaming' or 'frozen'")
    if str(opt.csa_probe_stat) == "cross":
        if int(opt.csa_window_views) < 2:
            sys.exit("cross-view csa_probe_stat requires "
                     "--csa_window_views >= 2")
        if not 0.0 <= float(opt.csa_probe_coherence_min) <= 1.0:
            sys.exit("--csa_probe_coherence_min must be in [0, 1]")
        if str(opt.csa_probe_batch) != "frozen":
            sys.exit("cross-view csa_probe_stat requires "
                     "--csa_probe_batch frozen so all W gradients share "
                     "one model snapshot")
    if str(opt.csa_pareto_gate) not in (
            "relative", "strict", "epsilon", "loss"):
        sys.exit(
            "--csa_pareto_gate must be 'relative', 'strict', 'epsilon', "
            "or 'loss'")
    for name in ("csa_pareto_gain", "csa_pareto_epsilon"):
        value = float(getattr(opt, name))
        if not math.isfinite(value) or value < 0.0:
            sys.exit(f"--{name} must be finite and non-negative")
    if str(opt.csa_pareto_gate) == "epsilon" \
            and float(opt.csa_pareto_gain) \
            <= float(opt.csa_pareto_epsilon):
        sys.exit("--csa_pareto_gate epsilon requires "
                 "--csa_pareto_gain > --csa_pareto_epsilon")
    if str(opt.csa_pareto_gate) in ("epsilon", "loss"):
        if str(opt.csa_allocator) != "v4" \
                or str(opt.csa_objective) != "train" \
                or str(opt.csa_probe_stat) != "cross" \
                or str(opt.csa_probe_batch) != "frozen":
            sys.exit("--csa_pareto_gate epsilon requires "
                     "--csa_allocator v4/probation --csa_objective train "
                     "--csa_probe_stat cross --csa_probe_batch frozen "
                     "with the ordinary 3DGS loss")
        if str(opt.csa_allocator) == "v4" \
                and str(opt.csa_score) != "linear":
            sys.exit("v4 epsilon gating requires --csa_score linear")
        if str(opt.csa_allocator) == "v4" \
                and int(opt.csa_shortlist) > 0:
            sys.exit("v4 epsilon gating requires --csa_shortlist <= 0")
    if str(opt.csa_allocator) == "v4" \
            and str(opt.csa_pareto_gate) not in ("epsilon", "loss"):
        sys.exit(
            "v4 uses the no-grad epsilon rule or the relative loss gate; "
            "set --csa_pareto_gate epsilon or loss")
    band_units = str(getattr(opt, "csa_band_units", "prefix"))
    if band_units not in ("prefix", "split_gated", "split_free"):
        sys.exit("--csa_band_units must be prefix, split_gated or split_free")
    if band_units != "prefix" and (
            not dynamic_csa or str(opt.csa_allocator) != "v4"
            or str(opt.csa_storage) != "dense" or not bool(dataset.dynamic)
            or int(opt.csa_max_band) != 5 or str(opt.csa_init_mode) != "zero"
            or not bool(getattr(opt, "fastgs_stock_densify", False))
            or active_sh_adam
            or checkpoint_iterations or checkpoint
            or not str(getattr(opt, "csa_unit_cycle", "")).strip()):
        sys.exit("split band units need 4D v4 dense online growth to band 5, "
                 "zero init, --fastgs_stock_densify, no active-row Adam, no "
                 "checkpoints, and --csa_unit_cycle")
    topology_overlap = (
        dynamic_csa
        and not appearance_only
        and int(opt.csa_start_iter) < int(opt.densify_until_iter)
    )
    if topology_overlap and not online_growth:
        sys.exit("only monotone non-warm v4/probation CSA may overlap "
                 "topology-changing densification; exchange/warm-start need "
                 "csa_start_iter >= densify_until_iter")
    if topology_overlap and str(opt.csa_storage) != "dense":
        sys.exit("online CSA during densification needs --csa_storage dense; "
                 "export packed storage after training")
    initial_topology_level = (
        uniform_level if uniform_level >= 0 else init_level)
    if not appearance_only and str(opt.csa_storage) == "packed" \
            and initial_topology_level > 0 \
            and int(opt.densify_until_iter) > int(opt.densify_from_iter):
        sys.exit("nonzero dynamic CSA initialization cannot use packed storage "
                 "while topology is changing; use dense and export packed later")
    if warm_start and not dynamic_csa:
        sys.exit("--csa_warm_start requires dynamic CSA "
                 "(--csa_uniform_level -1)")
    if warm_start and init_level != 0:
        sys.exit("--csa_warm_start requires --csa_init_level 0")
    if warm_start:
        # The warm-up phase holds full dense coefficients, which the packed
        # CSR layout cannot represent while topology is still changing.
        if str(opt.csa_storage) != "dense":
            sys.exit("--csa_warm_start needs --csa_storage dense "
                     "(export the packed artifact afterwards)")
        if appearance_only:
            sys.exit("--csa_warm_start is for end-to-end runs; the frozen "
                     "protocol already starts from a trained checkpoint")
    return topology_overlap


def resolve_sh_and_schedule(dataset, opt, gaussians, prune_schedule,
                            dynamic_batch, checkpoint, checkpoint_iterations):
    """Resolve CSA flags, active-SH Adam mode and scheduled topology boundaries."""
    # Frozen-geometry protocol (method_v4): load a converged point cloud from
    # the model path and optimize appearance (dc + SH) only.
    appearance_only = int(opt.appearance_only_iter) > 0
    csa_on = bool(opt.csa)
    warm_start = csa_on and bool(opt.csa_warm_start)
    dynamic_csa = csa_on and int(opt.csa_uniform_level) < 0
    online_growth = (
        dynamic_csa
        and str(opt.csa_allocator) == "v4"
        and not warm_start
        and not appearance_only
    )
    fastgs_on = str(getattr(opt, "backbone", "flash4dgs")) in ("flash4dgs", "fastgs")
    # "auto" is no request: the model uses the active rows wherever it can.
    active_sh_adam = str(getattr(opt, "fastgs_active_sh_adam", "auto")) == "on"
    if str(getattr(opt, "fastgs_active_sh_adam", "auto")) == "auto" and (
            bool(opt.csa_warm_start) or str(opt.csa_growth_rule) == "learned_mask"
            or int(opt.csa_uniform_level) >= int(gaussians.csa_chain_cap)):
        # These modes keep every SH row open, for half of the run or all of it.
        # Gathering the rows then costs more time and memory than plain Adam.
        opt.fastgs_active_sh_adam = "off"
    if active_sh_adam and not (
            fastgs_on
            and csa_on
            and str(opt.csa_storage) == "dense"
            and str(getattr(opt, "optimizer_type", "default")) == "default"):
        sys.exit("--fastgs_active_sh_adam on requires --backbone fastgs --csa "
                 "--csa_storage dense and --optimizer_type default")
    if not appearance_only and int(opt.densification_interval) <= 0:
        sys.exit("--densification_interval must be positive")
    densification_iterations = (
        scheduled_densification_iterations(
            opt.densify_from_iter,
            opt.densify_until_iter,
            opt.densification_interval,
            opt.iterations)
        if not appearance_only else ())
    fastgs_final_prune_iterations = (
        scheduled_fastgs_final_prunes(
            opt.densify_until_iter, opt.iterations, prune_schedule)
        if fastgs_on and not appearance_only
        and not bool(getattr(opt, "fastgs_skip_final_prunes", False)) else ())
    topology_boundaries = tuple(sorted(set(
        densification_iterations + fastgs_final_prune_iterations)))
    # Steps that form the dense SH gradient even where the views can draw from
    # the compact rows (GaussianModel.csa_compact_sh): topology edits carry it
    # over to the new tensors before the optimizer step, and the last iteration
    # has no optimizer step.
    dense_sh_iterations = {int(opt.iterations), *topology_boundaries}
    topology_overlap = False
    if csa_on:
        topology_overlap = validate_csa_options(
            dataset, opt, gaussians, appearance_only, dynamic_csa,
            warm_start, online_growth, active_sh_adam,
            checkpoint_iterations, checkpoint)
    if densification_iterations and not bool(getattr(opt, "fastgs_stock_densify", False)):
        print("[densify] without --stock_densify Gaussians are cloned but never split; "
              "the reported recipes use --stock_densify")
    return TrainingSchedule(
        dynamic_batch=dynamic_batch,
        appearance_only=appearance_only,
        csa_on=csa_on,
        warm_start=warm_start,
        dynamic_csa=dynamic_csa,
        online_growth=online_growth,
        active_sh_adam=active_sh_adam,
        topology_overlap=topology_overlap,
        prune_schedule=prune_schedule,
        densification_iterations=densification_iterations,
        fastgs_final_prune_iterations=fastgs_final_prune_iterations,
        topology_boundaries=topology_boundaries,
        dense_sh_iterations=dense_sh_iterations,
    )


def bind_mip_filters(dataset, scene, gaussians):
    """Bind Mip-Splatting 2D/3D filter flags and unique training poses on the model."""
    # Mip-Splatting filters: bind the flags and the training cameras (3D filter)
    gaussians.mip_kernel_size = float(getattr(dataset, "mip_kernel_size", -1.0))
    gaussians.mip_filter_3d = bool(getattr(dataset, "mip_filter_3d", False))
    if gaussians.mip_filter_3d:
        # the filter depends on poses/intrinsics only: one camera per unique
        # pose (N3DV: 20 rigs x 300 frames -> 20), so the refresh stays cheap
        seen, uniq = set(), []
        for cam in scene.getTrainCameras():
            key = (tuple(round(float(v), 6) for v in cam.R.ravel()),
                   tuple(round(float(v), 6) for v in cam.T.ravel()),
                   int(cam.image_width), int(cam.image_height))
            if key not in seen:
                seen.add(key)
                uniq.append(cam)
        gaussians.mip_cameras = uniq
        print(f"[mip] 3D smoothing filter on ({len(uniq)} unique training poses)")
    if gaussians.mip_kernel_size >= 0:
        print(f"[mip] 2D filter kernel_size={gaussians.mip_kernel_size}")
