"""Point-ceiling latching, camera-support gating, densification dispatch and FastGS final prunes."""

import torch

from .rig import rig_cameras


def ceiling_skips(event, first, opt, gaussians, densification_iterations, white_background):
    """The line stating what the point ceiling skips from iteration ``first`` to the end of the densification
    window, counted with the conditions of the loop's densification block (the latch closes all of it)."""
    window = range(first, min(int(opt.densify_until_iter) - 1, int(opt.iterations)) + 1)
    decay = float(getattr(opt, "opacity_decay", 0.0))
    interval, start = int(opt.opacity_reset_interval), int(opt.densify_from_iter)
    densify = sum(1 for i in densification_iterations if i >= first)
    resets = sum(1 for i in window if (decay == 0.0 and interval != 0 and i % interval == 0)
                 or (bool(white_background) and i == start))
    decays = sum(1 for i in window if decay != 0.0 and i % 50 == 0 and i > start)
    what = (f"{densify} scheduled densifications, {decays} opacity decay steps and {resets} opacity resets"
            if decay != 0.0 else f"{densify} scheduled densifications and {resets} opacity resets")
    return (f"[densify] point ceiling {int(opt.densify_until_num_points)} {event} "
            f"({gaussians.get_xyz.shape[0]} points): skips {what} of this run")


class DensificationController:
    """Loop state for point-ceiling latching, camera-support filtering, densification and final prunes."""

    def __init__(self, opt, scene, gaussians, schedule, first_iter, rig_guard_on,
                 checkpoint_training_state, white_background):
        """Initialize camera-support views and restore any checkpointed point-ceiling latch."""
        self.densification_iterations = schedule.densification_iterations
        self.fastgs_final_prune_iterations = schedule.fastgs_final_prune_iterations
        self.cap_growth_only = bool(getattr(opt, "densify_cap_growth_only", False))
        self.densify_min_cameras = int(getattr(opt, "densify_min_cameras", 0))
        self.support_views = None
        self.support_candidates = 0
        if self.densify_min_cameras > 0:
            _, support_labels, _, _, support_views = rig_cameras(scene)
            self.support_views = (support_views[0].cuda(), support_views[1].cuda())
            print(f"[densify] clone/split only where at least {self.densify_min_cameras} of the "
                  f"{len(support_labels)} training cameras see the Gaussian's centre")

        # Point ceiling reached (see the densification block); part of the
        # checkpoint, because after a guard prune the count alone no longer says
        # so. It is taken over only by a run with the guard on and under the same
        # ceiling. Without the guard nothing in the window lowers the count, so the
        # count decides from the first step, exactly as before the latch existed;
        # with another ceiling the count decides again too, and without a ceiling
        # (-1) there is nothing to latch. Checkpoints written before the ceiling
        # was stored carry the latch alone; a guarded run with a ceiling takes it
        # over whatever that ceiling is now, with a warning.
        stored_latch = bool(checkpoint_training_state.get("cap_latched", False))
        self.cap_latched = (
            rig_guard_on and stored_latch
            and int(opt.densify_until_num_points) >= 0
            and int(checkpoint_training_state.get(
                "cap_ceiling", opt.densify_until_num_points))
            == int(opt.densify_until_num_points))
        if stored_latch and first_iter < int(opt.densify_until_iter) and not schedule.appearance_only \
                and not self.cap_growth_only:
            if self.cap_latched:
                if "cap_ceiling" not in checkpoint_training_state:
                    print(f"[densify] WARNING: the checkpoint records that the point ceiling was reached "
                          f"but not which ceiling; it is taken as --densify_until_num_points "
                          f"({int(opt.densify_until_num_points)})")
                print(ceiling_skips(
                    f"reached before the checkpoint at iteration {first_iter}",
                    first_iter + 1, opt, gaussians,
                    self.densification_iterations, white_background))
            elif not rig_guard_on:
                print(f"[densify] NOTE: the checkpoint's run had reached its point ceiling; without the "
                      + ("rig guard and with no ceiling in this run, densification runs to the end of "
                         "the window"
                         if int(opt.densify_until_num_points) < 0 else
                         "rig guard the point count decides again")
                      + f" ({gaussians.get_xyz.shape[0]} points, "
                      f"ceiling {int(opt.densify_until_num_points)})")
            else:
                print(f"[densify] NOTE: the checkpoint's run had reached its point ceiling "
                      f"({checkpoint_training_state.get('cap_ceiling', 'not recorded')}); "
                      + ("this run has none, so densification runs to the end of the window"
                         if int(opt.densify_until_num_points) < 0 else
                         f"under this run's ceiling {int(opt.densify_until_num_points)} the point "
                         f"count decides again")
                      + f" ({gaussians.get_xyz.shape[0]} points)")

    def check_window(self, iteration, opt, gaussians, appearance_only,
                     checkpoint, first_iter, white_background):
        """Update the point-ceiling latch and return (in_window, over_cap) for this iteration."""
        # Upstream 4DGS exposes the same point ceiling (its N3DV configs
        # leave it off); dense CSA storage needs it, since appearance
        # parameters and their Adam state scale with the point count and
        # the card has no headroom past a few million.
        # --densify_cap_growth_only keeps the stats, the prune and the reset
        # running past the cap and suppresses clone/split alone, via an
        # infinite densification threshold.
        over_cap = (opt.densify_until_num_points >= 0
                    and gaussians.get_xyz.shape[0]
                    >= opt.densify_until_num_points)
        # Without --densify_cap_growth_only the ceiling ends this block for
        # good: the rig guard prunes outside this block, and without the latch
        # each of its prunes would switch growth, the size prunes and the
        # opacity reset back on at unpredictable iterations.
        if over_cap and not self.cap_growth_only and not self.cap_latched:
            self.cap_latched = True
            if iteration < opt.densify_until_iter and not appearance_only:
                print("\n" + ceiling_skips(
                    f"reached before the checkpoint at iteration {iteration - 1}"
                    if checkpoint and iteration == first_iter
                    else f"reached at iteration {iteration}",
                    iteration, opt, gaussians,
                    self.densification_iterations, white_background))
        in_window = (
            iteration < opt.densify_until_iter
            and not appearance_only
            and ((not over_cap and not self.cap_latched) or self.cap_growth_only)
        )
        return in_window, over_cap

    def filter_camera_support(self, opt, gaussians):
        """Zero gradient accumulators for Gaussians seen by fewer than --densify_min_cameras cameras."""
        if self.support_views is None:
            return
        # --densify_min_cameras: a Gaussian whose centre fewer than
        # m training cameras see is not cloned or split this round
        # (its gradient statistics are cleared; the prune still
        # judges it). The accumulators restart after every event.
        few = gaussians.camera_support(*self.support_views) < self.densify_min_cameras
        mean_grad = (gaussians.xyz_gradient_accum / gaussians.denom).nan_to_num(0.0)
        self.support_candidates += int((few & (mean_grad.norm(dim=-1)
                                               >= opt.densify_grad_threshold)).sum().item())
        gaussians.xyz_gradient_accum[few] = 0.0
        if getattr(gaussians, "xyz_gradient_accum_abs", None) is not None \
                and gaussians.xyz_gradient_accum_abs.shape[0] == few.shape[0]:
            gaussians.xyz_gradient_accum_abs[few] = 0.0

    def log_support_held_back(self, iteration, opt):
        """Print the 1000-iteration count of candidates held back by --densify_min_cameras."""
        if self.support_views is not None and iteration <= int(opt.densify_until_iter):
            print(f"[densify] at {iteration}: {self.support_candidates} clone/split candidates "
                  f"held back since the last line (centre in fewer than {self.densify_min_cameras} "
                  f"training cameras)")
            self.support_candidates = 0

    def densify_step(self, iteration, opt, scene, gaussians, pipe, background,
                     radii, size_threshold, over_cap, sh_driver=None,
                     on_after_densify=None):
        """Execute stock or FastGS VCD/VCP densification and notify the SH driver and VRAM watchdog."""
        if sh_driver is not None:
            sh_driver.assert_topology_safe(iteration, "densification/prune")
        # Over the ceiling with --densify_cap_growth_only: no gradient passes an
        # infinite threshold, so clone and split select nothing and only the prune runs.
        grow_thresh = (float("inf") if (over_cap and self.cap_growth_only)
                       else opt.densify_grad_threshold)
        if bool(getattr(opt, "fastgs_stock_densify", False)):
            # 4D: VCD/VCP starves growth (multi-view consistency dilutes across
            # timestamps; VCP removes on net), while the Flash4DGS kernel is
            # still wanted for its CSA hooks. Use the stock gradient-threshold
            # densifier instead.
            topology_owners = gaussians.densify_and_prune(
                grow_thresh, 0.005,
                scene.cameras_extent, size_threshold, radii)
        else:
            # VCD/VCP: score Gaussians by how consistently they cover badly
            # reconstructed pixels across a sample of views, then use that one
            # score for both densify and prune.
            from flash4dgs.training.fast_utils import compute_gaussian_score_fastgs, sampling_cameras
            cams = sampling_cameras(list(scene.getTrainCameras()))
            importance_score, pruning_score = compute_gaussian_score_fastgs(
                cams, gaussians, pipe, background, opt, DENSIFY=True)
            topology_owners = gaussians.densify_and_prune_fastgs(
                size_threshold, 0.005, scene.cameras_extent, radii, opt,
                importance_score=importance_score, pruning_score=pruning_score)
        if sh_driver is not None:
            sh_driver.after_densification(iteration, gaussians, topology_owners)
        if on_after_densify is not None:
            on_after_densify(iteration)

    def final_prune_step(self, iteration, opt, scene, gaussians, pipe, background,
                         sh_driver=None):
        """Run a scheduled post-densification FastGS multi-view-consistency prune."""
        # Official FastGS runs a final multi-view-consistency prune every
        # 3k iterations after densification ends (scaled for shorter runs).
        # Keep the CSA allocator's per-point cooldown state aligned with the
        # returned keep mask.
        if iteration not in self.fastgs_final_prune_iterations:
            return
        if sh_driver is not None:
            sh_driver.assert_topology_safe(iteration, "FastGS final prune")
        from flash4dgs.training.fast_utils import compute_gaussian_score_fastgs, sampling_cameras
        cams = sampling_cameras(list(scene.getTrainCameras()))
        _, pruning_score = compute_gaussian_score_fastgs(
            cams, gaussians, pipe, background, opt)
        min_opacity = float(getattr(opt, "fastgs_final_prune_opacity", 0.1))
        keep_mask = gaussians.final_prune_fastgs(min_opacity, pruning_score)
        if sh_driver is not None:
            sh_driver.after_pruning(keep_mask, gaussians)
