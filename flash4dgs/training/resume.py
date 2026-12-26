"""Checkpoint contract validation, loading, resume reconciliation and serialization."""

import math
import sys

import torch

from flash4dgs.utils.training_resume import (
    capture_camera_stack,
    capture_rng_state,
    restore_camera_stack,
    restore_rng_state,
)

from .opacity import opacity_lr_state


STANDARD_3DGS_LOSS_CONTRACT = {
    "schema_version": 1,
    "objective": "3dgs_rgb",
    "lambda_l1": 0.8,
    "lambda_dssim": 0.2,
    "depth_l1_weight_init": 0.0,
    "depth_l1_weight_final": 0.0,
    "metric_gradients": False,
}


def _loss_contract(opt):
    """Build the checkpoint loss-contract dictionary for the current optimization options."""
    lambda_dssim = float(opt.lambda_dssim)
    depth_init = float(getattr(opt, "depth_l1_weight_init", 0.0))
    depth_final = float(getattr(opt, "depth_l1_weight_final", 0.0))
    return {
        "schema_version": 1,
        "objective": (
            "3dgs_rgb"
            if depth_init == 0.0 and depth_final == 0.0
            else "3dgs_rgb_plus_depth"),
        "lambda_l1": 1.0 - lambda_dssim,
        "lambda_dssim": lambda_dssim,
        "depth_l1_weight_init": depth_init,
        "depth_l1_weight_final": depth_final,
        "metric_gradients": False,
    }


def _validate_csa_checkpoint_loss_contract(training_state):
    """Verify that a checkpoint resumed with CSA carries the unchanged standard 3DGS loss contract."""
    contract = training_state.get("loss_contract")
    if contract != STANDARD_3DGS_LOSS_CONTRACT:
        raise ValueError(
            "CSA resume requires an explicit unchanged 3DGS loss_contract; "
            f"found {contract!r}. Legacy/unknown checkpoints must be "
            "attested or retrained, not treated as clean forks")
    conversion = training_state.get("checkpoint_conversion")
    if conversion is None:
        return
    if not isinstance(conversion, dict):
        raise TypeError("checkpoint_conversion provenance must be a dict")
    dropped = conversion.get("dropped_state", ())
    if isinstance(dropped, str):
        dropped = [dropped]
    if "csa_driver" not in set(dropped):
        return
    source_contract = conversion.get("source_loss_contract")
    source_sha256 = conversion.get("source_sha256")
    history_free = conversion.get("history_free")
    driver_contract = conversion.get("source_driver_contract", {})
    if not (
            history_free is True
            and source_contract == STANDARD_3DGS_LOSS_CONTRACT
            and isinstance(source_sha256, str)
            and len(source_sha256) == 64
            and driver_contract == {
                "objective": "train",
                "lambda_dssim": 0.2,
            }):
        raise ValueError(
            "checkpoint discarded CSA driver state without proof that the "
            "source used the standard 3DGS loss and had no allocation history")


def load_checkpoint_payload(checkpoint, csa_on):
    """Load and validate a training checkpoint payload before calling gaussians.restore()."""
    # Training checkpoints contain optimizer/RNG metadata in addition to
    # tensors. They are trusted local artifacts explicitly supplied through
    # --start_checkpoint, so opt out of PyTorch 2.6's tensor-only loader.
    checkpoint_payload = torch.load(checkpoint, weights_only=False)
    if not isinstance(checkpoint_payload, (tuple, list)) \
            or len(checkpoint_payload) < 2:
        raise ValueError(f"invalid checkpoint payload in {checkpoint}")
    model_params, first_iter = checkpoint_payload[:2]
    checkpoint_training_state = {}
    checkpoint_driver_state = None
    if len(checkpoint_payload) >= 3 and isinstance(checkpoint_payload[2], dict):
        checkpoint_training_state = checkpoint_payload[2]
        training_state_version = int(
            checkpoint_training_state.get("version", 0))
        if training_state_version > 4:
            raise ValueError(
                f"unsupported training checkpoint state version "
                f"{training_state_version}")
        exact_fields = (
            "rng_state", "viewpoint_stack", "camera_pool_phase")
        present_exact = [
            name in checkpoint_training_state for name in exact_fields]
        if any(present_exact) and not all(present_exact):
            raise ValueError(
                "checkpoint must contain RNG state, viewpoint stack, and "
                "camera pool phase together")
        checkpoint_driver_state = checkpoint_training_state.get("csa_driver")
    if csa_on:
        _validate_csa_checkpoint_loss_contract(checkpoint_training_state)
    return model_params, first_iter, checkpoint_training_state, checkpoint_driver_state


def check_restored_t_lr(gaussians, t_step_record):
    """Warn when a restored checkpoint's temporal-centre learning rate differs from --t_step_frames."""
    # restore() loads the checkpoint's optimizer state, its "t" learning rate included.
    t_lr_now = next((float(group["lr"]) for group in gaussians.optimizer.param_groups
                     if group.get("name") == "t"), None)
    if t_step_record is not None and t_lr_now is not None \
            and not math.isclose(t_lr_now, t_step_record["lr"], rel_tol=1e-6):
        print(f"[t step] WARNING: the checkpoint's t_mean lr {t_lr_now:g} is kept (this run resolved "
              f"{t_step_record['lr']:g}): the checkpoint was trained with another --t_step_frames")
        t_step_record["lr_in_effect"] = t_lr_now


def reconcile_restored_csa(gaussians, opt, schedule, first_iter):
    """Reconcile restored CSA storage/levels with the current invocation's CSA flags."""
    if not schedule.csa_on and gaussians.csa_levels is not None:
        # A dense CSA checkpoint may be resumed deliberately as a uniform-SH
        # control. Keeping its stale per-point levels is unsafe even though the
        # ordinary training loop no longer masks by them: FastGS pruning keeps
        # row metadata in lockstep and recomputes active_sh_degree from
        # csa_levels, which silently drops the resumed control back to the old
        # mixed-order maximum. Once CSA is disabled, the dense coefficient
        # tensor and active_sh_degree are the complete rendering contract.
        if gaussians.csa_storage == "packed":
            sys.exit("cannot disable CSA while resuming packed SH storage; "
                     "resume/export a dense checkpoint first")
        gaussians.csa_levels = None
        gaussians._csa_row_bands_cache = None
        gaussians._csa_invalidate_active_row_cache()
        print("[Flash4DGS] disabled on resume: cleared stale dense csa_levels so "
              "uniform SH scheduling remains authoritative")
    if schedule.csa_on:
        if gaussians.csa_levels is None:
            sys.exit(
                "the checkpoint has no per-Gaussian levels; verified growth starts "
                "from scratch or from a checkpoint of a run with verified growth"
            )
        # Check the actual restored storage as well as the requested CLI
        # storage. Checkpoint metadata is authoritative and may switch the
        # model to packed CSR after the pre-restore validation above.
        if schedule.active_sh_adam and gaussians.csa_storage != "dense":
            sys.exit("--fastgs_active_sh_adam on cannot resume a packed CSA "
                     "checkpoint; use its dense training checkpoint")
        remaining_topology = (
            not schedule.appearance_only
            and first_iter < int(opt.densify_until_iter)
        )
        restored_nonzero = (
            gaussians.csa_levels is not None
            and gaussians.csa_levels.numel() > 0
            and int(gaussians.csa_levels.max().item()) > 0
        )
        if remaining_topology and gaussians.csa_storage == "packed" \
                and (schedule.topology_overlap or restored_nonzero):
            sys.exit("restored packed CSA state cannot overlap remaining "
                     "densification; resume the dense checkpoint instead")
        gaussians.csa_topology_inherit = (
            (schedule.warm_start and first_iter < int(opt.csa_start_iter))
            or schedule.online_growth)


def restore_camera_pool_and_rng(scene, checkpoint, checkpoint_training_state):
    """Restore the remaining camera stack, validate camera_pool_phase, and restore global RNGs last."""
    current_camera_pool = list(scene.getTrainCameras())
    current_camera_pool_phase = "ordinary-all"
    if "viewpoint_stack" in checkpoint_training_state:
        viewpoint_stack = restore_camera_stack(
            current_camera_pool,
            checkpoint_training_state["viewpoint_stack"])
    else:
        viewpoint_stack = current_camera_pool.copy()
    saved_camera_pool_phase = checkpoint_training_state.get(
        "camera_pool_phase")
    if saved_camera_pool_phase is not None:
        if saved_camera_pool_phase not in (
                "ordinary-all", "growth-restricted", "calibration-all"):
            raise ValueError(
                f"invalid checkpoint camera pool phase "
                f"{saved_camera_pool_phase!r}")
        if saved_camera_pool_phase != current_camera_pool_phase:
            raise ValueError(
                "checkpoint camera pool phase disagrees with the resumed "
                f"iteration: saved={saved_camera_pool_phase!r}, "
                f"expected={current_camera_pool_phase!r}")
    if checkpoint is not None:
        if "rng_state" in checkpoint_training_state:
            # Restore last, after model/scene/driver construction has consumed
            # any startup randomness. The next minibatch now continues exactly
            # from the checkpoint boundary.
            restore_rng_state(checkpoint_training_state["rng_state"])
        else:
            print("[checkpoint] warning: legacy checkpoint has no global RNG "
                  "or remaining camera-stack state; resume is not "
                  "trajectory-exact")
    return viewpoint_stack, current_camera_pool_phase


def build_training_state(opt, viewpoint_stack, camera_pool_phase, cap_latched,
                         rig_config, fastgs_final_prune_iterations,
                         camera_tone=None, sh_driver=None):
    """Build the version-4 training_state dictionary stored inside a training checkpoint."""
    training_state = {
        "version": 4,
        "loss_contract": _loss_contract(opt),
        "rng_state": capture_rng_state(),
        "viewpoint_stack": capture_camera_stack(viewpoint_stack),
        "camera_pool_phase": camera_pool_phase,
        "cap_latched": bool(cap_latched),
        "cap_ceiling": int(opt.densify_until_num_points),
        "rig_guard": rig_config,
        "schedule": {"densify_until_iter": int(opt.densify_until_iter),
                     "final_prunes": list(fastgs_final_prune_iterations)},
        "opacity_lr": opacity_lr_state(opt),
    }
    if camera_tone is not None:
        tone_state = camera_tone.state_dict()
        if tone_state is not None:
            training_state["camera_tone"] = tone_state
    if sh_driver is not None:
        training_state["csa_driver"] = sh_driver.state_dict()
    return training_state
