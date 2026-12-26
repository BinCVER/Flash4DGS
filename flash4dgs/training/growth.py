"""CSA / Flash4DGS SH initialization, warm start, growth driver setup and loop hooks."""

import hashlib
import json
import os
import sys

import numpy as np
import torch


def init_csa_levels(gaussians, opt, schedule):
    """Initialize per-Gaussian SH levels and storage mode on the model before training_setup."""
    if not schedule.csa_on:
        return
    from flash4dgs.growth.appearance_allocator import (
        CoefficientBudget,
        active_scalars,
        initial_allocation_from_checkpoint,
    )
    gaussians.csa_storage = str(opt.csa_storage)
    uniform_level = int(opt.csa_uniform_level)
    init_level = int(opt.csa_init_level)
    if schedule.appearance_only:
        # Keep the dense checkpoint coefficients reachable for the
        # allocator (initial allocation + reference-update diagnostic).
        gaussians.csa_reference_rest_cpu = gaussians._features_rest.detach().cpu()
    if uniform_level >= 0:
        gaussians.csa_init_uniform(uniform_level, seed_from_dense=uniform_level > 0)
        if str(getattr(opt, "csa_fixed_levels", "")):
            # Fixed-allocation refit (Fig. allocation-controls): adopt a saved level
            # map on the frozen checkpoint, zero every optional row, keep DC.
            if not schedule.appearance_only or uniform_level != 0:
                sys.exit("--csa_fixed_levels needs --appearance_only_iter and "
                         "--csa_uniform_level 0")
            fixed = torch.from_numpy(
                np.load(str(opt.csa_fixed_levels)).astype("uint8"))
            if int(fixed.numel()) != int(gaussians.get_xyz.shape[0]):
                sys.exit("--csa_fixed_levels: level count does not match the model")
            if int(fixed.max()) > int(opt.csa_max_band):
                sys.exit("--csa_fixed_levels: a level exceeds --csa_max_band")
            gaussians._features_rest.data.zero_()
            gaussians.csa_init_levels(fixed.to(gaussians.get_xyz.device))
            print(f"[Flash4DGS] fixed levels from {opt.csa_fixed_levels}: histogram "
                  f"{torch.bincount(fixed.long(), minlength=6).tolist()}")
    elif opt.csa_init_mode == "checkpoint_energy":
        if not schedule.appearance_only:
            sys.exit("csa_init_mode=checkpoint_energy needs --appearance_only_iter")
        if int(opt.csa_budget_scalars) > 0:
            budget = int(opt.csa_budget_scalars)
        else:
            budget = CoefficientBudget.from_fraction(
                int(gaussians.get_xyz.shape[0]), int(opt.csa_max_band),
                float(opt.csa_budget_frac)).budget
        init_levels = initial_allocation_from_checkpoint(
            gaussians, budget, int(opt.csa_max_band))
        print(f"[Flash4DGS] checkpoint-energy init: {active_scalars(init_levels)}"
              f"/{budget} scalars "
              f"({active_scalars(init_levels) / max(budget, 1):.3f} utilization)")
    else:
        if str(getattr(opt, "csa_band_units", "prefix")) != "prefix":
            from flash4dgs.model.fourdsh import unit_prefix
            gaussians.csa_units = unit_prefix(
                gaussians._features_rest.shape[0], init_level,
                gaussians._features_rest.device)
        gaussians.csa_init_uniform(init_level, seed_from_dense=False)
    # Warm-start and no-budget online growth both preserve the parent's
    # current appearance across clone/split topology. The old
    # capacity-neutral child policy belongs only to the budgeted exchange
    # protocol after hand-off.
    gaussians.csa_topology_inherit = schedule.warm_start or schedule.online_growth


def log_init_state_hash(gaussians, csa_on):
    """Print the SHA-256 of initial model parameters for cross-arm initialization checks."""
    if not csa_on:
        return
    # Common-initialization check across ablation arms (logging only).
    init_hash = hashlib.sha256()
    for name in ("_xyz", "_features_dc", "_features_rest", "_opacity",
                 "_scaling", "_rotation", "_t", "_scaling_t", "_rotation_r"):
        value = getattr(gaussians, name, None)
        if torch.is_tensor(value):
            init_hash.update(value.detach().cpu().numpy().tobytes())
    print(f"[INIT] state sha256 {init_hash.hexdigest()} "
          f"points {gaussians.get_xyz.shape[0]}")


def freeze_appearance_only(gaussians, opt, appearance_only):
    """Zero learning rates of geometry/motion parameter groups under --appearance_only_iter."""
    if not appearance_only:
        return
    frozen_groups = {"xyz", "opacity", "scaling", "rotation",
                     "t", "scaling_t", "rotation_r"}   # 4D motion frozen too
    for group in gaussians.optimizer.param_groups:
        if group.get("name") in frozen_groups:
            group["lr"] = 0.0
    print(f"[appearance-only] loaded iteration {opt.appearance_only_iter}; "
          f"geometry/opacity/topology frozen, uniform_level={opt.csa_uniform_level}")


def create_growth_driver(opt, gaussians, pipe, background, model_path, scene,
                         first_iter, checkpoint, checkpoint_driver_state):
    """Construct, restore and configure AppearanceGrowthDriver when dynamic CSA is active."""
    if not (bool(opt.csa) and int(opt.csa_uniform_level) < 0):
        return None
    from flash4dgs.growth.appearance_allocator import AppearanceGrowthDriver
    sh_driver = AppearanceGrowthDriver(
        opt, gaussians, pipe, background, model_path, train_test_exp=False)
    if checkpoint_driver_state is not None:
        sh_driver.load_state_dict(checkpoint_driver_state)
        sh_driver.validate_active_trial_model(gaussians)
    else:
        if sh_driver.probe_batch_mode == "frozen":
            sh_driver.align_fresh_start_after(first_iter)
        if checkpoint is not None:
            print("[Flash4DGS] warning: legacy checkpoint has no allocator state; "
                  "budget/probe/patience resume from defaults")
    sh_driver.configure_scene(scene)
    if sh_driver.probe_batch_mode == "frozen" and checkpoint is None:
        # Planned allocation events (state independent), saved for the record.
        plan, it = [], int(sh_driver.next_frozen_probe_iter)
        while it < int(getattr(opt, "csa_growth_end_iter", 0) or opt.iterations):
            plan.append(it)
            it = int(sh_driver._next_frozen_probe_completion(it))
        with open(os.path.join(model_path, "allocation_event_plan.json"), "w") as f:
            json.dump({"events": plan, "count": len(plan)}, f)
        print(f"[Flash4DGS] planned events: {len(plan)} "
              f"({plan[0] if plan else None}..{plan[-1] if plan else None})")
    queue_stats = sh_driver.build_view_queue(scene)
    if queue_stats is not None:
        print(f"[Flash4DGS] observation queue: {queue_stats['events']} events drawn before training, "
              f"{queue_stats['observations_redrawn']} observations redrawn in "
              f"{queue_stats['events_redrawn']} events (same event, cameras within "
              f"{opt.csa_view_queue_camera_gap:g} rig diameters and "
              f"{opt.csa_view_queue_frame_gap} frames)")
    print(f"[Flash4DGS] allocator '{opt.csa_allocator}' active: "
          + (f"budget {sh_driver.allocator.budget.budget} scalars "
             f"({opt.csa_budget_frac if int(opt.csa_budget_scalars) <= 0 else 'absolute'}), "
             if opt.csa_allocator == "exchange"
             else f"lambda_sh {opt.csa_lambda_sh}, ")
          + f"L={opt.csa_max_band}, shortlist {opt.csa_shortlist}, "
          f"init SH{opt.csa_init_level}, window {opt.csa_window_views} views "
          f"every {opt.csa_probe_every} iters")
    return sh_driver


class GrowthController:
    """Loop state for CSA/Flash4DGS SH training mode, warm start, driver and level saving."""

    def __init__(self, opt, gaussians, pipe, background, model_path, scene,
                 schedule, first_iter, checkpoint, checkpoint_driver_state):
        """Log active-row SH mode, build AppearanceGrowthDriver and initialize warm_level."""
        from flash4dgs.rendering.renderer import compact_sh_supported
        from flash4dgs.growth.appearance_allocator import SH_GRADIENT_RULES
        self.csa_on = schedule.csa_on
        self.warm_start = schedule.warm_start
        self.dense_sh_iterations = schedule.dense_sh_iterations
        self.active_rows = gaussians._csa_active_sh_adam_supported()
        self.compact_rows = bool(
            self.active_rows and gaussians.fastgs_unstride_sh
            and compact_sh_supported(gaussians, pipe)
            and str(opt.csa_growth_rule) not in SH_GRADIENT_RULES)
        if self.csa_on:
            print("[CSA] SH training (--fastgs_active_sh_adam): "
                  + ("gradient and Adam on the active rows only" if self.compact_rows
                     else "Adam on the active rows only, dense gradient" if self.active_rows
                     else "packed storage, which holds the active rows only" if gaussians.csa_storage == "packed"
                     else "dense gradient and dense Adam"))
        self.sh_driver = create_growth_driver(
            opt, gaussians, pipe, background, model_path, scene,
            first_iter, checkpoint, checkpoint_driver_state)
        self.warm_level = (
            int(gaussians.csa_levels.max().item())
            if self.warm_start and gaussians.csa_levels is not None
            and gaussians.csa_levels.numel() > 0
            else 0
        )

    def warm_start_step(self, iteration, opt, scene, gaussians, pipe, background):
        """Advance progressive SH warm-up and perform the rank-cut at csa_start_iter."""
        # Warm start: mirror that ramp with a uniform level so the pre-growth
        # phase is bit-for-bit vanilla 3DGS, then rank-cut at csa_start_iter.
        if not (self.warm_start and iteration <= int(opt.csa_start_iter)):
            return
        # Warm up all the way to csa_max_band so the rank-cut can seed the
        # high bands from a trained degree-L checkpoint by saliency.
        if iteration % 1000 == 0 and self.warm_level < int(opt.csa_max_band):
            self.warm_level += 1
            gaussians.csa_init_uniform(self.warm_level, seed_from_dense=True)
        if iteration == int(opt.csa_start_iter):
            from flash4dgs.growth.appearance_allocator import (
                active_scalars,
                initial_allocation_from_checkpoint,
                rendered_band_saliency,
            )
            gaussians.csa_reference_rest_cpu = gaussians._features_rest.detach().cpu()
            # A fractional B_init is defined on the completed spatial
            # scaffold, not the sparse point cloud that existed when the
            # driver was constructed. Fix it once at handoff; the driver
            # then checkpoints this absolute target for exact resumes.
            if self.sh_driver is None:
                raise RuntimeError("CSA warm-start requires an active allocator driver")
            warm_budget = self.sh_driver.allocator.set_handoff_budget(
                int(gaussians.get_xyz.shape[0]))
            warm_scores = None
            if opt.csa_warm_criterion == "saliency":
                from flash4dgs.data.gt_upload import load_gt
                cams = list(scene.getTrainCameras())
                picked = cams[:: max(1, len(cams) // int(opt.csa_warm_views))]
                picked = picked[: int(opt.csa_warm_views)]
                warm_scores = rendered_band_saliency(
                    gaussians, picked, [load_gt(c) for c in picked],
                    pipe, background, int(opt.csa_max_band),
                    use_trained_exp=False,
                    lambda_dssim=float(opt.lambda_dssim))
            cut = initial_allocation_from_checkpoint(
                gaussians, warm_budget, int(opt.csa_max_band), scores=warm_scores)
            # Retained coefficients keep both their value and their Adam moments --
            # they are the same parameter still training. Only the DROPPED rows
            # get their moments cleared, matching their zeroed value.
            gaussians.csa_zero_inactive_moments()
            gaussians.csa_reference_rest_cpu = None
            gaussians.csa_topology_inherit = False
            print(f"[Flash4DGS] warm start: rank-cut at iter {iteration} to "
                  f"{active_scalars(cut)}/{warm_budget} scalars, "
                  f"mean degree {cut.float().mean():.4f}")

    def compact_sh_for_step(self, iteration, gaussians, pipe):
        """Return a CompactSh leaf for this step when active-row SH gradients apply, else None."""
        from flash4dgs.rendering.renderer import compact_sh_supported
        if iteration not in self.dense_sh_iterations \
                and not (self.sh_driver is not None and self.sh_driver.reads_sh_grad) \
                and compact_sh_supported(gaussians, pipe):
            return gaussians.csa_compact_sh()
        return None

    def after_backward(self, gaussians):
        """Zero inactive SH gradients and feed gradient-based growth rules after backward."""
        if self.csa_on:
            # FastGS may carry pending gradients across 16/32/64 iterations.
            # Mask every backward, including a final checkpoint iteration on
            # which no optimizer step runs, so inactive rows can never enter a
            # checkpoint with counterfactual gradients attached. Active-row Adam
            # does not need the mask; a driver that reads the gradient does.
            gaussians.csa_zero_inactive_grads(
                force=self.sh_driver is not None and self.sh_driver.reads_sh_grad)
        if self.sh_driver is not None:
            self.sh_driver.accumulate_appearance_gradients(gaussians)

    def on_iteration(self, iteration, scene, gaussians):
        """Run the CSA probe pass and scheduled allocation event outside torch.no_grad()."""
        if self.sh_driver is not None:
            self.sh_driver.on_iteration(iteration, scene, gaussians)

    def save_levels(self, model_path, iteration, gaussians):
        """Persist prefix_levels.npy and csa_levels.npy alongside a saved point cloud."""
        if self.csa_on:
            pc_out = os.path.join(model_path, "point_cloud", "iteration_{}".format(iteration))
            gaussians.csa_save_levels(os.path.join(pc_out, "prefix_levels.npy"))
            gaussians.csa_save_levels(os.path.join(pc_out, "csa_levels.npy"))
