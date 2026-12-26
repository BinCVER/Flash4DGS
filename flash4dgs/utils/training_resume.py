"""Small, serialization-safe helpers for exact training checkpoint resumes."""

import math
import random

import numpy as np
import torch


def camera_identity(camera):
    """Return a camera identity that is stable across process restarts."""
    image_name = getattr(camera, "image_name", None)
    if image_name is not None:
        return str(image_name)
    uid = getattr(camera, "uid", None)
    if uid is not None:
        return f"uid:{uid}"
    raise ValueError(
        "training checkpoints require cameras with image_name or uid")


def capture_rng_state():
    """Capture every global RNG used by the training loop."""
    return {
        "version": 1,
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": (
            torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None),
    }


def restore_rng_state(state):
    """Restore a state produced by :func:`capture_rng_state`."""
    if not isinstance(state, dict):
        raise TypeError("training RNG state must be a dict")
    version = int(state.get("version", 0))
    if version != 1:
        raise ValueError(f"unsupported training RNG state version {version}")
    required = {"python", "numpy", "torch_cpu", "torch_cuda"}
    missing = sorted(required - set(state))
    if missing:
        raise ValueError(f"training RNG state misses fields {missing}")

    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    cpu_state = state["torch_cpu"]
    if not torch.is_tensor(cpu_state):
        raise TypeError("torch CPU RNG state must be a tensor")
    torch.set_rng_state(cpu_state.cpu())

    cuda_state = state["torch_cuda"]
    if cuda_state is None:
        if torch.cuda.is_available():
            raise ValueError(
                "checkpoint has no CUDA RNG state but CUDA is active")
        return
    if not torch.cuda.is_available():
        raise ValueError(
            "checkpoint contains CUDA RNG state but CUDA is unavailable")
    if not isinstance(cuda_state, (list, tuple)) \
            or not all(torch.is_tensor(value) for value in cuda_state):
        raise TypeError("torch CUDA RNG state must be a tensor list")
    if len(cuda_state) != torch.cuda.device_count():
        raise ValueError(
            "checkpoint CUDA RNG device count differs from the current process")
    torch.cuda.set_rng_state_all([value.cpu() for value in cuda_state])


def capture_camera_stack(viewpoint_stack):
    """Serialize the exact remaining without-replacement camera stack."""
    names = [camera_identity(camera) for camera in viewpoint_stack]
    if len(set(names)) != len(names):
        raise ValueError("remaining viewpoint stack contains duplicate cameras")
    return names


def restore_camera_stack(cameras, saved_names):
    """Resolve a serialized remaining stack against the current scene."""
    if not isinstance(saved_names, (list, tuple)) \
            or not all(isinstance(name, str) for name in saved_names):
        raise TypeError("saved viewpoint stack must be a string list")
    if len(set(saved_names)) != len(saved_names):
        raise ValueError("saved viewpoint stack contains duplicate cameras")

    by_name = {}
    for camera in cameras:
        name = camera_identity(camera)
        if name in by_name:
            raise ValueError(f"duplicate current camera identity {name!r}")
        by_name[name] = camera
    missing = [name for name in saved_names if name not in by_name]
    if missing:
        raise ValueError(
            f"saved viewpoint cameras are unavailable in the current pool: {missing}")
    return [by_name[name] for name in saved_names]


def scheduled_fastgs_final_prunes(densify_until_iter, iterations, schedule="scaled"):
    """Return the exact final-prune iterations used by the FastGS loop.

    The FastGS schedule belongs to a 30k run: after the densification window,
    a prune every 3k iterations from the first multiple of 3k above
    max(15k, densify_until_iter), up to 27k. With schedule "scaled" (the
    default, --fastgs_final_prune_schedule) a shorter run gets that schedule
    scaled to its length (half of it for the earliest start, a tenth for the
    spacing): 15k iterations with densify_until_iter 7500 prune at 9000,
    10500, 12000 and 13500. A run of 30k iterations or more is the same under
    both schedules. "legacy" is the schedule before the scaling, whatever the
    run length (a 15k run with densify_until_iter 10000 then has no final
    prune, as the MeetRoom/Technicolor recipes had).
    """
    if schedule not in ("scaled", "legacy"):
        raise ValueError(f"unknown FastGS final-prune schedule {schedule!r}")
    iterations = int(iterations)
    scale = min(1.0, iterations / 30_000) if schedule == "scaled" else 1.0
    unit = max(1, int(round(3_000 * scale)))
    start = max(int(round(15_000 * scale)), int(densify_until_iter))
    stop = min(30_000, iterations)
    first = ((start // unit) + 1) * unit
    return tuple(range(first, stop, unit))


def scheduled_densification_iterations(densify_from_iter, densify_until_iter,
                                       densification_interval, iterations):
    """Return every iteration that can execute densify-and-prune.

    This mirrors ``train.py`` exactly: training iterations are one-based, the
    lower bound is strict, the upper bound is exclusive, and an event occurs
    only on an interval multiple.
    """
    interval = int(densification_interval)
    if interval <= 0:
        raise ValueError("densification_interval must be positive")
    first_candidate = max(1, int(densify_from_iter) + 1)
    first = first_candidate + (-first_candidate) % interval
    stop = min(int(densify_until_iter), int(iterations) + 1)
    if first >= stop:
        return ()
    return tuple(range(first, stop, interval))




# --t_step_frames auto: the step of the official 4DGS code on a 30 fps capture
# (position_lr_init 1.6e-4 x a scene extent of 2.5, on a time axis in seconds).
T_STEP_FRAMES_AUTO = 0.012


def resolve_t_step(mode, explicit_lr, position_lr_init, spatial_lr_scale, frame_times,
                   not_a_rig=None, camera_of_view=None):
    """Resolve --t_step_frames: the Adam step of the temporal centres, in frames.

    The temporal centre of a 4D Gaussian is trained with the learning rate
    ``position_t_lr_init * spatial_lr_scale`` on the time axis of the scene,
    and a negative ``position_t_lr_init`` stands for ``position_lr_init``. The
    official 4DGS code has the same expression on an axis in seconds: 0.0118 to
    0.0122 frame per step on the six N3V scenes (30 fps, extent 2.46 to 2.54).
    This code's axis is [0, 1] over the whole clip, where the expression is a
    step of position_lr_init * spatial_lr_scale * (frames - 1) frame (0.0004 *
    (frames - 1) at an extent of 2.5): 0.12 frame on a 300-frame clip, ten times
    the official one, which blurred fast content over time on N3DV (six scenes
    at 15k iterations).

    ``mode``: "auto" lowers the step to T_STEP_FRAMES_AUTO frame on a fixed
    multi-camera rig whose earlier step is larger (the 300-frame clips); it
    keeps the earlier rule where that step is not larger (short clips) and
    where the cameras are not a fixed rig (a monocular sequence has a unit axis
    in the official code too). "off" is the earlier rule everywhere; a positive
    number of frames is used on any clip. ``explicit_lr`` >= 0
    (--position_t_lr_init) is used as given, whatever the mode.
    ``frame_times``: the timestamps of the training views. ``not_a_rig``: why
    the cameras are not a fixed rig, or None when they are (a callable is
    evaluated only for "auto"). ``camera_of_view``: the camera index of every
    training view, in the order of ``frame_times`` (a callable is evaluated
    only where "auto" lowers the step); on a rig the cameras share the clip's
    timestamps, and a clip with far more distinct timestamps than any one camera
    has (unsynchronised or jittered timestamps) is refused, since its frame
    spacing is ambiguous.

    Returns (position_t_lr_init to train with, record). Where the earlier rule
    applies the first value is ``explicit_lr`` itself, so the optimizer is
    built by the same computation as before.
    """
    mode = str(mode).strip().lower()
    explicit_lr = float(explicit_lr)
    scale = float(spatial_lr_scale)
    if not (math.isfinite(scale) and scale > 0.0):
        raise ValueError(f"spatial_lr_scale must be positive, got {spatial_lr_scale!r}")
    rounded = [round(float(value), 9) for value in frame_times]
    times = sorted(set(rounded))
    spacing = (times[-1] - times[0]) / (len(times) - 1) if len(times) > 1 else 0.0

    def in_frames(lr_init):
        return float(lr_init) * scale / spacing if spacing > 0.0 else None

    record = {"mode": mode, "frames": len(times), "frame_spacing": spacing}
    if explicit_lr >= 0.0:
        record.update(rule="position_t_lr_init", position_t_lr_init=explicit_lr,
                      step_frames=in_frames(explicit_lr))
        return explicit_lr, record
    earlier = in_frames(position_lr_init)
    if mode == "off":
        step, why = None, "--t_step_frames off"
    elif mode == "auto":
        step = T_STEP_FRAMES_AUTO
        if spacing <= 0.0:
            why = "fewer than two training timestamps"
        else:
            reason = not_a_rig() if callable(not_a_rig) else not_a_rig
            why = f"not a fixed rig ({reason})" if reason else None
        if why is None and earlier <= step:
            why = f"the earlier step, {earlier:.4g} frame, is not larger than {step:g}"
        if why is None and camera_of_view is not None:
            cameras = camera_of_view() if callable(camera_of_view) else camera_of_view
            per_camera = {}
            for value, camera in zip(rounded, cameras):
                per_camera.setdefault(camera, set()).add(value)
            most = max((len(values) for values in per_camera.values()), default=0)
            if len(times) > 1.5 * most:
                raise ValueError(
                    f"--t_step_frames auto: the training cameras do not share their timestamps ({len(times)} "
                    f"distinct timestamps, at most {most} on one camera), so the frame spacing is ambiguous; "
                    "give --position_t_lr_init or --t_step_frames off")
    else:
        try:
            step = float(mode)
        except ValueError:
            raise ValueError(f"--t_step_frames is auto, off or a number of frames, got {mode!r}") from None
        if not (math.isfinite(step) and step > 0.0):
            raise ValueError(f"--t_step_frames must be a positive number of frames, got {mode!r}")
        if spacing <= 0.0:
            raise ValueError("--t_step_frames needs at least two training timestamps")
        why = None
    if why is not None:
        record.update(rule="position_lr_init", why=why, position_t_lr_init=explicit_lr,
                      step_frames=earlier)
        return explicit_lr, record
    lr_init = step * spacing / scale
    record.update(rule="frames", position_t_lr_init=lr_init, step_frames=step,
                  earlier_step_frames=earlier)
    return lr_init, record


def apply_t_step(opt, gaussians, train_cameras, dynamic_on, not_a_rig=None, camera_of_view=None):
    """train.py: resolve --t_step_frames for a run, before its optimizer is built.

    Sets ``opt.position_t_lr_init`` and returns (record, log line). Returns
    (None, None) and changes nothing where the option does not apply: not a
    dynamic run, a 3D model, or a model without spatial_lr_scale (loaded from a
    saved iteration, whose position and time rates are zero). ``record["lr"]``
    is the learning rate the "t" group is built with. Raises ValueError for an
    invalid --t_step_frames.
    """
    scale = float(getattr(gaussians, "spatial_lr_scale", 0.0) or 0.0)
    if not (dynamic_on and int(getattr(gaussians, "gaussian_dim", 3)) == 4 and scale > 0.0):
        return None, None
    lr_init, record = resolve_t_step(
        getattr(opt, "t_step_frames", "off"), getattr(opt, "position_t_lr_init", -1.0),
        opt.position_lr_init, scale,
        [float(getattr(cam, "time", 0.0) or 0.0) for cam in train_cameras],
        not_a_rig=not_a_rig, camera_of_view=camera_of_view)
    opt.position_t_lr_init = lr_init
    record["lr"] = (lr_init if lr_init >= 0.0 else float(opt.position_lr_init)) * scale
    step = record["step_frames"]
    if record["rule"] == "frames":
        line = (f"t_mean moves {step:g} frame per Adam step (--t_step_frames {record['mode']}: lr "
                f"{record['lr']:g} on the time axis, {record['frames']} frames; position_lr_init would give "
                f"{record['earlier_step_frames']:g} frame)")
    elif record["rule"] == "position_t_lr_init":
        line = (f"--position_t_lr_init {lr_init:g} is given"
                + (f": {step:g} frame per Adam step" if step is not None else ""))
    else:
        line = ("t_mean is trained with position_lr_init"
                + (f", {step:g} frame per Adam step" if step is not None else "") + f" ({record['why']})")
    return record, "[t step] " + line

scheduled_flash4dgs_final_prunes = scheduled_fastgs_final_prunes
