"""Run metadata files (run_config, run_invocations, backend_config, run_resolved), TensorBoard and buffered losses."""

import atexit
import hashlib
import json
import os
import sys
import time
import uuid

import torch


def write_run_records(args, opt, pipe, testing_iterations, saving_iterations,
                      checkpoint_iterations, checkpoint, seed,
                      native_sh_max_degree=5, per_gaussian_sh_available=True):
    """Persist run_config.json (first-writer-wins), append run_invocations.jsonl and write backend_config.json."""
    # cfg_args is a legacy render-time ModelParams file, not a reproducibility
    # record. Persist every effective parameter group and the scheduling
    # arguments separately. Keep the first observed invocation immutable while
    # appending later fresh/resume/re-entry invocations to a JSONL history.
    run_config = {
        "schema_version": 1,
        "invocation_kind": "resume" if checkpoint is not None else "fresh",
        "argv": list(sys.argv),
        "model": dict(vars(args)),
        "optimization": dict(vars(opt)),
        "pipeline": dict(vars(pipe)),
        "runtime": {
            "test_iterations": list(testing_iterations),
            "save_iterations": list(saving_iterations),
            "checkpoint_iterations": list(checkpoint_iterations),
            "start_checkpoint": checkpoint,
            "training_seed": int(seed),
        },
    }
    run_config_path = os.path.join(args.model_path, "run_config.json")
    run_config_tmp = (
        run_config_path + f".{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        # Publish only a fully written file. The hard-link claim is atomic and
        # first-writer-wins, so concurrent launches cannot overwrite one
        # another and an interrupted dump can leave only a disposable temp.
        with open(run_config_tmp, "x", encoding="utf-8") as config_file:
            json.dump(run_config, config_file, indent=2, sort_keys=True)
            config_file.write("\n")
            config_file.flush()
            os.fsync(config_file.fileno())
        os.link(run_config_tmp, run_config_path)
    except FileExistsError:
        pass
    finally:
        if os.path.exists(run_config_tmp):
            os.unlink(run_config_tmp)
    with open(os.path.join(args.model_path, "run_invocations.jsonl"), "a",
              encoding="utf-8") as history_file:
        history_file.write(json.dumps(run_config, sort_keys=True) + "\n")
    # render.py cannot reconstruct OptimizationParams from cfg_args (which
    # intentionally contains only ModelParams). Persist the renderer contract
    # explicitly so evaluation uses the same backend as training.
    native_fastgs_sh = (
        str(getattr(opt, "backbone", "flash4dgs")) in ("flash4dgs", "fastgs")
        and int(native_sh_max_degree) >= int(args.sh_degree)
    )
    backend_config = {
        "schema_version": 1,
        "backbone": str(getattr(opt, "backbone", "flash4dgs")),
        "fastgs_mult": float(getattr(opt, "mult", 0.5)),
        "fastgs_aggressive_pruning": bool(
            getattr(opt, "fastgs_aggressive_pruning", False)),
        "verified_growth": bool(getattr(opt, "csa", False)),
        "max_band": int(getattr(opt, "csa_max_band", args.sh_degree)),
        "tile_mult": float(getattr(opt, "mult", 0.5)),
        "csa": bool(getattr(opt, "csa", False)),
        "csa_storage": str(getattr(opt, "csa_storage", "dense")),
        "csa_max_band": int(getattr(opt, "csa_max_band", args.sh_degree)),
        "python_sh_highdeg": False,
        "sh_evaluation_policy": (
            "fastgs_native_dense_per_gaussian_sh"
            if native_fastgs_sh and per_gaussian_sh_available
            else "torch_above_cuda_sh5"
        ),
        "output_policy": "backend_native_train_clamped_export",
    }
    with open(os.path.join(args.model_path, "backend_config.json"), "w",
              encoding="utf-8") as config_file:
        json.dump(backend_config, config_file, indent=2, sort_keys=True)
        config_file.write("\n")


def keep_tb_file_open(tb_writer):
    """Register atexit close and keep TensorBoard's event file open to avoid per-event open/close stalls."""
    # TensorBoard opens and closes its file for every event, 10 ms on a WSL
    # mount: its thread falls behind, and a full queue stops the training.
    # So let it write to a file that stays open.
    atexit.register(tb_writer.close)
    events = tb_writer.file_writer.event_writer
    try:
        events._async_writer._writer._writer = open(events._file_name, "ab")
    except AttributeError:
        pass  # another version of TensorBoard: slower, the same events


def append_run_resolved(model_path, first_iter, opt, fastgs_final_prune_iterations,
                        rig_config, undrawn_on, camera_tone_on, active_rows,
                        compact_rows, t_step_record):
    """Append the scene-resolved settings of this invocation to run_resolved.jsonl."""
    # run_config.json and run_invocations.jsonl are written before the scene
    # exists, so they hold "auto" / -1 for what is resolved from the scene; this
    # appends what this invocation actually trains with (one line per run or resume).
    with open(os.path.join(model_path, "run_resolved.jsonl"), "a", encoding="utf-8") as resolved_file:
        resolved_file.write(json.dumps({
            "argv": list(sys.argv), "first_iter": int(first_iter),
            "densify_until_iter": int(opt.densify_until_iter),
            "final_prunes": list(fastgs_final_prune_iterations),
            "position_lr_max_steps": int(opt.position_lr_max_steps),
            "opacity_reset_interval": int(opt.opacity_reset_interval),
            "opacity_decay_visible": float(getattr(opt, "opacity_decay_visible", 0.0)),
            "rig_guard": rig_config, "rig_guard_undrawn": bool(undrawn_on),
            "camera_tone": bool(camera_tone_on),
            "active_sh_adam": bool(active_rows), "compact_sh": bool(compact_rows),
            "t_step": t_step_record}) + "\n")


class LossRecorder:
    """Buffer per-step GPU losses to avoid per-iteration syncs, track EMA, timing and observation hash."""

    def __init__(self, tb_writer):
        """Initialize buffered loss state, wall clock, view hash and atexit flush handler."""
        self.tb_writer = tb_writer
        self.ema_loss = 0.0
        self.unread_losses = []   # (iteration, L1, total) still on the GPU
        self.observation_hash = hashlib.sha256()   # training-view sequence, compared across arms
        self.train_wall_t0 = time.perf_counter()
        # Registered after tb_writer.close so a run stopping between log steps flushes first.
        atexit.register(self.flush_unread)

    def record_view(self, camera):
        """Feed one drawn training camera name into the view-sequence SHA-256."""
        self.observation_hash.update(str(camera.image_name).encode())

    def record_step(self, iteration, l1_tensor, loss_tensor, flush_now):
        """Buffer detached step losses and flush them together when ``flush_now`` is true."""
        # .item() waits for the GPU, which then idles while the next step is
        # issued: read ten iterations back together. The live viewer shows
        # the loss of every iteration. The set holds the last iteration and
        # the topology edits, which wait for the GPU and may stop the run.
        self.unread_losses.append((iteration, l1_tensor.detach(), loss_tensor.detach()))
        if not flush_now:
            return False, None
        values = torch.stack([value for row in self.unread_losses for value in row[1:3]]).tolist()
        last_loss = None
        for (step, _, _), l1_value, loss_value in zip(self.unread_losses, values[::2], values[1::2]):
            self.ema_loss = 0.4 * loss_value + 0.6 * self.ema_loss
            last_loss = loss_value
            if self.tb_writer is not None:
                self.tb_writer.add_scalar('train_loss_patches/l1_loss', l1_value, step)
                self.tb_writer.add_scalar('train_loss_patches/total_loss', loss_value, step)
        self.unread_losses.clear()
        return True, last_loss

    def flush_unread(self):
        """Write any buffered GPU losses to TensorBoard at process exit."""
        if not self.unread_losses or self.tb_writer is None:
            return
        for step, l1_value, loss_value in self.unread_losses:
            self.tb_writer.add_scalar('train_loss_patches/l1_loss', l1_value, step)
            self.tb_writer.add_scalar('train_loss_patches/total_loss', loss_value, step)
        self.unread_losses.clear()

    def elapsed_seconds(self):
        """Wall-clock seconds elapsed since the training loop began."""
        return time.perf_counter() - self.train_wall_t0

    def log_final_summary(self):
        """Print the loop wall time and training-view sequence SHA-256 before final evaluation."""
        print(f"\n[TIMING] train_seconds "
              f"{self.elapsed_seconds():.1f} (loop, before final eval)")
        print(f"[OBS] training-view sequence sha256 "
              f"{self.observation_hash.hexdigest()}")
