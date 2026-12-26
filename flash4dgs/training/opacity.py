"""Opacity reset/decay resolution, post-step clamping and schedule mismatch warnings."""

import math
import sys

from .rig import rig_not_fixed

# --opacity_decay_visible auto: the factor measured on N3DV at 15k (11-21/22: 0.998 matched 0.999 in PSNR with
# 25-28% fewer Gaussians on coffee_martini and flame_salmon).
OPACITY_DECAY_VISIBLE_AUTO = 0.998


def opacity_lr_state(opt):
    """The resolved opacity reset / decay and position-lr horizon, as stored in a checkpoint.

    A reset interval at or past the end of the densification window means no
    reset (and no world-size prune) in it, whatever its value, so it is stored
    as None: two no-reset runs of different lengths compare equal.
    """
    interval = int(opt.opacity_reset_interval)
    return {"opacity_reset_interval": interval if 0 < interval < int(opt.densify_until_iter) else None,
            "opacity_decay_visible": float(getattr(opt, "opacity_decay_visible", 0.0)),
            "position_lr_max_steps": int(opt.position_lr_max_steps)}


class OpacityController:
    """Resolve automatic opacity reset/decay rules and enforce per-step opacity bounds."""

    def __init__(self, opt, dataset, scene, appearance_only, rig_guard_on,
                 fastgs_final_prune_iterations):
        """Validate --opacity_max and resolve --opacity_reset_interval / --opacity_decay_visible."""
        opacity_max = float(getattr(opt, "opacity_max", 0.0))
        if not 0.0 <= opacity_max < 1.0:
            sys.exit("--opacity_max must lie in [0, 1) (0 = off)")
        self.opacity_logit_max = math.log(opacity_max / (1.0 - opacity_max)) if opacity_max > 0.0 else None
        if self.opacity_logit_max is not None:
            print(f"[opacity] every opacity is held at or below {opacity_max:g} after each optimizer step")

        # --opacity_reset_interval / --opacity_decay_visible auto (-1, the defaults): no periodic reset and a decay
        # of the drawn Gaussians where that was measured (N3DV, 15k, guard on, scaled schedule); elsewhere the
        # earlier reset every 3000 iterations and no decay. Given explicitly, either is used as given and the other
        # takes its earlier default.
        reset_auto = int(opt.opacity_reset_interval) < 0
        decay_auto = float(getattr(opt, "opacity_decay_visible", 0.0)) < 0.0
        if reset_auto or decay_auto:
            why_not = (
                "--opacity_reset_interval is given" if not reset_auto else
                "--opacity_decay_visible is given" if not decay_auto else
                "measured with --backbone fastgs --fastgs_stock_densify only"
                if not bool(getattr(opt, "fastgs_stock_densify", False)) else
                "--appearance_only_iter freezes the topology" if appearance_only else
                "--opacity_decay replaces the reset" if float(getattr(opt, "opacity_decay", 0.0)) != 0.0 else
                "the rig guard is off" if not rig_guard_on else
                "no FastGS final prune falls in the run" if not fastgs_final_prune_iterations else
                "measured on runs of at most 15000 iterations" if int(opt.iterations) > 15000 else None)
            if why_not is None:
                rig = rig_not_fixed(scene, True)
                why_not = f"not a fixed rig ({rig})" if rig else None
            if decay_auto:
                opt.opacity_decay_visible = OPACITY_DECAY_VISIBLE_AUTO if why_not is None else 0.0
            if reset_auto:
                # Past the run, never 0 (the loop divides by it): neither the reset nor the world-size
                # prune, which starts after the first interval, fires (as --opacity_reset_interval 100000).
                opt.opacity_reset_interval = (max(int(opt.iterations), int(opt.densify_until_iter)) + 1
                                              if why_not is None else 3000)
            print("[opacity] auto: " + (
                f"no periodic opacity reset (nor the world-size prune after the first interval); the "
                f"Gaussians a batch draws decay by {float(opt.opacity_decay_visible):g} per iteration instead"
                if why_not is None else
                (f"opacity reset every {int(opt.opacity_reset_interval)} iterations" if reset_auto else
                 "no decay of drawn Gaussians") + f" ({why_not})"))

        self.decay_visible = float(getattr(opt, "opacity_decay_visible", 0.0))
        if self.decay_visible != 0.0 and not 0.0 < self.decay_visible < 1.0:
            sys.exit("--opacity_decay_visible is a factor in (0, 1) (0 = off)")
        if self.decay_visible > 0.0:
            print(f"[opacity] the Gaussians a batch draws lose a factor {self.decay_visible:g} of opacity per "
                  f"iteration from {int(opt.densify_from_iter)} to {int(opt.densify_until_iter)}")
            if 0 < int(opt.opacity_reset_interval) < int(opt.densify_until_iter):
                print("[opacity] WARNING: the periodic opacity reset and --opacity_decay_visible both run in "
                      "the densification window (a combination never measured)")
        self.opacity_decay = float(getattr(opt, "opacity_decay", 0.0))

        if not appearance_only and int(opt.iterations) < int(opt.densify_until_iter):
            # The model is saved at the END of an iteration and evaluated before
            # that iteration's densification. A run that stops inside the
            # densification window therefore saves a model its last evaluation
            # never saw. Stated, not changed: runs that continue from a checkpoint
            # of such a run rely on the last iteration having densified. (Here,
            # after the opacity auto resolution, so the interval is the one used.)
            last_iteration = int(opt.iterations)
            last_densifies = (last_iteration > int(opt.densify_from_iter)
                              and last_iteration % int(opt.densification_interval) == 0)
            last_resets = ((self.opacity_decay == 0.0
                            and int(opt.opacity_reset_interval) > 0
                            and last_iteration % int(opt.opacity_reset_interval) == 0)
                           or (bool(dataset.white_background)
                               and last_iteration == int(opt.densify_from_iter)))
            last_decays = (self.opacity_decay != 0.0 and last_iteration % 50 == 0
                           and last_iteration > int(opt.densify_from_iter))
            last_decays_visible = self.decay_visible > 0.0 and last_iteration > int(opt.densify_from_iter)
            if last_densifies or last_resets or last_decays or last_decays_visible:
                print(f"[train] NOTE: --iterations {last_iteration} is below --densify_until_iter "
                      f"{int(opt.densify_until_iter)}: unless the point ceiling has ended "
                      f"densification by then, iteration {last_iteration} still "
                      + " and ".join(
                          text for text, on in (("densifies", last_densifies),
                                                ("resets every opacity", last_resets),
                                                ("decays every opacity", last_decays),
                                                ("decays the opacity of the Gaussians it draws",
                                                 last_decays_visible)) if on)
                      + f" after its evaluation, so the model saved at {last_iteration} is not the "
                      f"evaluated one. --densify_until_iter {last_iteration} ends densification "
                      f"with the run.")

    def warn_checkpoint_mismatches(self, opt, checkpoint, checkpoint_training_state,
                                   fastgs_final_prune_iterations):
        """Warn when a resumed run's densification schedule or opacity/lr settings differ from the checkpoint."""
        if checkpoint is None:
            return
        # The window and the final prunes follow --iterations and
        # --fastgs_final_prune_schedule, so a resumed run can differ from the
        # run that wrote the checkpoint; say so.
        stored_schedule = checkpoint_training_state.get("schedule")
        current_schedule = {"densify_until_iter": int(opt.densify_until_iter),
                            "final_prunes": list(fastgs_final_prune_iterations)}
        if stored_schedule is None:
            print(f"[densify] NOTE: the checkpoint does not record its densification window and final "
                  f"prunes; this run densifies until {current_schedule['densify_until_iter']} and prunes "
                  f"at {current_schedule['final_prunes'] or 'no iteration'}")
        elif stored_schedule != current_schedule:
            print(f"[densify] WARNING: the checkpoint's run densified until "
                  f"{stored_schedule['densify_until_iter']} with final prunes at "
                  f"{stored_schedule['final_prunes'] or 'no iteration'}; this run continues with "
                  f"{current_schedule['densify_until_iter']} and "
                  f"{current_schedule['final_prunes'] or 'no final prune'}")
        # Opacity reset / decay and the position-lr horizon follow --iterations,
        # the guard and the rig too (auto defaults): say when a resumed run
        # resolves them differently from the run that wrote the checkpoint.
        stored_opacity = checkpoint_training_state.get("opacity_lr")
        current_opacity = opacity_lr_state(opt)
        if stored_opacity is not None and stored_opacity != current_opacity:
            print(f"[opacity] WARNING: the checkpoint's run had {stored_opacity}; this run continues with "
                  f"{current_opacity}")

    def should_decay_visible(self, iteration, opt):
        """Whether --opacity_decay_visible applies to Gaussians drawn in this iteration."""
        return self.decay_visible > 0.0 and iteration > opt.densify_from_iter

    def should_reset(self, iteration, opt, white_background):
        """Whether the periodic opacity reset runs at this iteration."""
        return ((self.opacity_decay == 0.0
                 and int(opt.opacity_reset_interval) > 0
                 and iteration % int(opt.opacity_reset_interval) == 0)
                or (bool(white_background) and iteration == opt.densify_from_iter))

    def should_decay_all(self, iteration, opt):
        """Whether StopThePop global opacity decay runs at this iteration."""
        return self.opacity_decay != 0.0 and iteration % 50 == 0 and iteration > opt.densify_from_iter

    def clamp_after_step(self, gaussians):
        """Clamp raw opacity logits in place when --opacity_max is enabled."""
        if self.opacity_logit_max is not None:
            # --opacity_max: in place, so the Adam moments survive.
            gaussians._opacity.data.clamp_(max=self.opacity_logit_max)
