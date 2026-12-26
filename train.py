"""Training entry point, setup sequence, periodic evaluation, and optimization loop for 4D Flash4DGS."""

import os

# OpenMP reads OMP_WAIT_POLICY once when torch loads; spinning threads slow cached-frame uploads.
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

import argparse
import math
import random
import sys
import time
import uuid
from typing import Any, List, Optional, Set, Tuple

# Import torch before numpy so torch's bundled libstdc++ initializes first.
import torch
from tqdm import tqdm

try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:
    SummaryWriter = None

from flash4dgs.config.arguments import ModelParams, OptimizationParams, PipelineParams
from flash4dgs.config.own_options import CLI_OWN_OPTIONS
from flash4dgs.model.gaussian_model import GaussianModel
from flash4dgs.data.scene import Scene
from flash4dgs.data.gt_upload import load_gt
from flash4dgs.rendering.renderer import (
    BUILD_RASTERIZER_CMD,
    FLASH4DGS_NATIVE_SH_MAX_DEGREE,
    FLASH4DGS_PER_GAUSSIAN_SH_AVAILABLE,
    render,
    require_rasterizer,
)
from flash4dgs.training.densify import DensificationController
from flash4dgs.training.growth import (
    GrowthController,
    freeze_appearance_only,
    init_csa_levels,
    log_init_state_hash,
)
from flash4dgs.training.opacity import OpacityController
from flash4dgs.training.options import (
    bind_mip_filters,
    resolve_schedule_options,
    resolve_sh_and_schedule,
    validate_training_options,
)
from flash4dgs.training.records import (
    LossRecorder,
    append_run_resolved,
    keep_tb_file_open,
    write_run_records,
)
from flash4dgs.training.resume import (
    build_training_state,
    check_restored_t_lr,
    load_checkpoint_payload,
    reconcile_restored_csa,
    restore_camera_pool_and_rng,
)
from flash4dgs.training.rig import RigGuard, rig_cameras, rig_cloud_start, rig_not_fixed
from flash4dgs.training.tone import CameraToneController
from flash4dgs.training.vram import VramWatchdog
from flash4dgs.utils.general_utils import safe_state
from flash4dgs.utils.image_utils import psnr
from flash4dgs.training.live_viewer import LiveViewerServer
from flash4dgs.utils.loss_utils import l1_loss
from flash4dgs.utils.training_resume import apply_t_step


def _build_parser() -> Tuple[argparse.ArgumentParser, ModelParams, OptimizationParams, PipelineParams]:
    """Assemble the CLI parser with all option groups and top-level runtime flags."""
    parser = argparse.ArgumentParser(description="Train a 4D Flash4DGS scene.")
    model_params = ModelParams(parser)
    opt_params = OptimizationParams(parser)
    pipe_params = PipelineParams(parser)

    parser.add_argument("--detect_anomaly", action="store_true", default=False)
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[7_000, 30_000])
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[7_000, 30_000])
    parser.add_argument("--quiet", action="store_true", default=False)
    parser.add_argument("--disable_viewer", action="store_true", default=False)
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--start_checkpoint", type=str, default=None)

    for spec in CLI_OWN_OPTIONS:
        if isinstance(spec.default, bool):
            parser.add_argument(
                f"--{spec.name}", action="store_true", default=spec.default, help=spec.explanation
            )
        else:
            kwargs = {"type": type(spec.default), "default": spec.default, "help": spec.explanation}
            if spec.choices is not None:
                kwargs["choices"] = spec.choices
            parser.add_argument(f"--{spec.name}", **kwargs)

    return parser, model_params, opt_params, pipe_params


def _open_output_dir(
    model_cfg: argparse.Namespace,
    opt_cfg: argparse.Namespace,
    pipe_cfg: argparse.Namespace,
    test_iters: List[int],
    save_iters: List[int],
    ckpt_iters: List[int],
    start_ckpt: Optional[str],
    seed: int,
):
    """Create the output directory, write cfg_args and run records, and open TensorBoard."""
    if not model_cfg.model_path:
        job_id = os.environ.get("OAR_JOB_ID")
        run_id = job_id[:10] if job_id else str(uuid.uuid4())[:10]
        model_cfg.model_path = os.path.join("./output/", run_id)

    print(f"Output directory: {model_cfg.model_path}")
    os.makedirs(model_cfg.model_path, exist_ok=True)

    cfg_path = os.path.join(model_cfg.model_path, "cfg_args")
    with open(cfg_path, "w", encoding="utf-8") as handle:
        handle.write(str(argparse.Namespace(**vars(model_cfg))))

    write_run_records(
        model_cfg, opt_cfg, pipe_cfg, test_iters, save_iters, ckpt_iters, start_ckpt, seed,
        native_sh_max_degree=FLASH4DGS_NATIVE_SH_MAX_DEGREE,
        per_gaussian_sh_available=FLASH4DGS_PER_GAUSSIAN_SH_AVAILABLE,
    )

    if SummaryWriter is None:
        print("TensorBoard is unavailable; skipping TensorBoard logging.")
        return None

    tb_writer = SummaryWriter(model_cfg.model_path, max_queue=1 << 20, flush_secs=10)
    keep_tb_file_open(tb_writer)
    return tb_writer


def _check_restored_mip_filters(model: Any, model_cfg: argparse.Namespace) -> None:
    """Stop when a restored checkpoint's Mip filter flags differ from the CLI options."""
    ckpt_kernel = float(getattr(model, "mip_kernel_size", -1.0))
    ckpt_3d = bool(getattr(model, "mip_filter_3d", False))
    cli_kernel = float(getattr(model_cfg, "mip_kernel_size", -1.0))
    cli_3d = bool(getattr(model_cfg, "mip_filter_3d", False))
    if not math.isclose(ckpt_kernel, cli_kernel, rel_tol=1e-6, abs_tol=1e-9) or ckpt_3d != cli_3d:
        sys.exit(
            f"checkpoint Mip filters (mip_kernel_size={ckpt_kernel:g}, mip_filter_3d={ckpt_3d}) "
            f"differ from CLI (mip_kernel_size={cli_kernel:g}, mip_filter_3d={cli_3d}); "
            "pass the same options"
        )


def _densify_size_threshold(step: int, opt_cfg: argparse.Namespace) -> Optional[int]:
    """Enable screen/world-size pruning only after a positive opacity-reset interval."""
    interval = int(opt_cfg.opacity_reset_interval)
    return 20 if interval > 0 and step > interval else None


def _load_model_and_scene(
    model_cfg: argparse.Namespace,
    opt_cfg: argparse.Namespace,
    prune_schedule: str,
    ckpt_iters: List[int],
    start_ckpt: Optional[str],
):
    """Build the 4D model and scene, initialize optimizers/CSA, and apply any checkpoint restore."""
    batch_size = validate_training_options(model_cfg, opt_cfg)
    model = GaussianModel(
        model_cfg.sh_degree,
        opt_cfg.optimizer_type,
        gaussian_dim=4,
        time_duration=(0.0, 1.0),
        rot_4d=True,
        sh_degree_t=int(model_cfg.sh_degree_t),
        t_init_fraction=float(model_cfg.t_init_fraction),
    )
    schedule = resolve_sh_and_schedule(
        model_cfg, opt_cfg, model, prune_schedule, batch_size, start_ckpt, ckpt_iters
    )

    if schedule.appearance_only:
        scene = Scene(model_cfg, model, load_iteration=int(opt_cfg.appearance_only_iter))
    else:
        scene = Scene(model_cfg, model)

    bind_mip_filters(model_cfg, scene, model)
    init_csa_levels(model, opt_cfg, schedule)

    try:
        t_step_record, t_step_log = apply_t_step(
            opt_cfg,
            model,
            scene.getTrainCameras(),
            True,
            not_a_rig=lambda: rig_not_fixed(scene, True),
            camera_of_view=lambda: rig_cameras(scene)[3],
        )
    except ValueError as err:
        sys.exit(str(err))
    if t_step_log:
        print(t_step_log)

    model.training_setup(opt_cfg)
    log_init_state_hash(model, schedule.csa_on)

    resumed_iter = 0
    ckpt_train_state = {}
    ckpt_driver_state = None
    if start_ckpt is not None:
        loaded_params, resumed_iter, ckpt_train_state, ckpt_driver_state = (
            load_checkpoint_payload(start_ckpt, schedule.csa_on)
        )
        model.restore(loaded_params, opt_cfg)
        _check_restored_mip_filters(model, model_cfg)
        check_restored_t_lr(model, t_step_record)

    freeze_appearance_only(model, opt_cfg, schedule.appearance_only)
    reconcile_restored_csa(model, opt_cfg, schedule, resumed_iter)
    return scene, model, schedule, resumed_iter, ckpt_train_state, ckpt_driver_state, t_step_record


def _sample_view_batch(pool: list, all_cameras: list, batch_size: int, recorder: LossRecorder) -> list:
    """Draw ``batch_size`` training views without replacement per epoch and record view order."""
    batch_views = []
    for _ in range(batch_size):
        if not pool:
            pool.extend(all_cameras)
        camera = pool.pop(random.randint(0, len(pool) - 1))
        batch_views.append(camera)
        recorder.record_view(camera)
    return batch_views


def _evaluate_periodic(
    step: int,
    scene: Scene,
    model: GaussianModel,
    pipe_cfg: argparse.Namespace,
    background: torch.Tensor,
    test_set: Set[int],
    first_test_iter: Optional[int],
    step_ms: Optional[float],
    tb_writer: Any,
    viewer: Optional[LiveViewerServer],
) -> None:
    """Log step duration and, on scheduled test iterations, evaluate held-out and sampled train views."""
    if tb_writer is not None and step_ms is not None:
        tb_writer.add_scalar("iter_time", step_ms, step)
    if step not in test_set:
        return

    torch.cuda.empty_cache()

    train_cameras = scene.getTrainCameras()
    sampled_train = (
        [train_cameras[idx % len(train_cameras)] for idx in (5, 10, 15, 20, 25)]
        if train_cameras
        else []
    )
    for split_name, cameras in (("test", scene.getTestCameras()), ("train", sampled_train)):
        if not cameras:
            continue
        l1_total = torch.zeros((), dtype=torch.float64, device=background.device)
        psnr_total = torch.zeros((), dtype=torch.float64, device=background.device)
        for view_idx, camera in enumerate(cameras):
            pred = render(camera, model, pipe_cfg, background)["render"].clamp(0.0, 1.0)
            gt = load_gt(camera).clamp(0.0, 1.0)
            if tb_writer is not None and view_idx < 5:
                tb_writer.add_images(
                    f"{split_name}_view_{camera.image_name}/render",
                    pred.unsqueeze(0),
                    global_step=step,
                )
                if step == first_test_iter:
                    tb_writer.add_images(
                        f"{split_name}_view_{camera.image_name}/ground_truth",
                        gt.unsqueeze(0),
                        global_step=step,
                    )
            l1_total += l1_loss(pred, gt).mean().to(torch.float64)
            psnr_total += psnr(pred, gt).mean().to(torch.float64)

        count = len(cameras)
        mean_l1 = float((l1_total / count).item())
        mean_psnr = float((psnr_total / count).item())
        print(f"\n[eval iter {step}] {split_name}: L1 {mean_l1:.6f}  PSNR {mean_psnr:.4f}")
        if viewer is not None:
            viewer.on_eval(step, split_name, mean_psnr, mean_l1)
        if tb_writer is not None:
            tb_writer.add_scalar(f"{split_name}/loss_viewpoint - l1_loss", mean_l1, step)
            tb_writer.add_scalar(f"{split_name}/loss_viewpoint - psnr", mean_psnr, step)

    if tb_writer is not None:
        tb_writer.add_histogram("scene/opacity_histogram", model.get_opacity, step)
        tb_writer.add_scalar("total_points", model.get_xyz.shape[0], step)
    torch.cuda.empty_cache()


def _load_batch_step():
    """Verify the CUDA rasterizer and import batch_step training helpers."""
    try:
        require_rasterizer()
    except RuntimeError as exc:
        sys.exit(str(exc))
    try:
        from batch_step import BatchStep, add_densification_stats, decay_opacity, step_gradients
    except ImportError as exc:
        sys.exit(
            f"Flash4DGS batch training step failed to import ({type(exc).__name__}: {exc}); "
            f"install fused-ssim and build the kernel in place with: {BUILD_RASTERIZER_CMD}"
        )
    return BatchStep, add_densification_stats, decay_opacity, step_gradients


def _run_training(
    model_cfg: argparse.Namespace,
    opt_cfg: argparse.Namespace,
    pipe_cfg: argparse.Namespace,
    test_iters: List[int],
    save_iters: List[int],
    ckpt_iters: List[int],
    start_ckpt: Optional[str],
    seed: int,
    viewer: Optional[LiveViewerServer],
) -> None:
    """Wire all training controllers and execute the 4D Flash4DGS optimization loop."""
    BatchStep, add_densification_stats, decay_opacity, step_gradients = _load_batch_step()
    prune_schedule = resolve_schedule_options(model_cfg, opt_cfg)
    validate_training_options(model_cfg, opt_cfg)
    if start_ckpt is not None and not os.path.isfile(start_ckpt):
        sys.exit(f"checkpoint file not found: {start_ckpt}")
    tb_writer = _open_output_dir(
        model_cfg, opt_cfg, pipe_cfg, test_iters, save_iters, ckpt_iters, start_ckpt, seed
    )
    scene, model, schedule, resumed_iter, ckpt_train_state, ckpt_driver_state, t_step_record = (
        _load_model_and_scene(model_cfg, opt_cfg, prune_schedule, ckpt_iters, start_ckpt)
    )

    bg_rgb = [1.0, 1.0, 1.0] if model_cfg.white_background else [0.0, 0.0, 0.0]
    background = torch.tensor(bg_rgb, dtype=torch.float32, device="cuda")
    step_start = torch.cuda.Event(enable_timing=True)
    step_end = torch.cuda.Event(enable_timing=True)

    # Controller order matters: opacity and densifier read rig.enabled, and rig.bind / tone
    # attach state to the model and cameras before growth and run_resolved inspect them.
    vram = VramWatchdog(scene.model_path, opt_cfg.vram_abort_gb)
    rig = RigGuard(opt_cfg, model_cfg, scene, schedule.appearance_only, schedule.csa_on)
    opacity = OpacityController(
        opt_cfg, model_cfg, scene, schedule.appearance_only, rig.enabled,
        schedule.fastgs_final_prune_iterations,
    )
    rig.warn_checkpoint_mismatch(start_ckpt, ckpt_train_state)
    opacity.warn_checkpoint_mismatches(
        opt_cfg, start_ckpt, ckpt_train_state, schedule.fastgs_final_prune_iterations
    )
    densifier = DensificationController(
        opt_cfg, scene, model, schedule, resumed_iter, rig.enabled,
        ckpt_train_state, model_cfg.white_background,
    )
    rig.bind(scene, model, opt_cfg, model_cfg.model_path)
    tone = CameraToneController(
        opt_cfg, scene, model, schedule.appearance_only, start_ckpt, ckpt_train_state
    )
    growth = GrowthController(
        opt_cfg, model, pipe_cfg, background, model_cfg.model_path, scene,
        schedule, resumed_iter, start_ckpt, ckpt_driver_state,
    )

    append_run_resolved(
        model_cfg.model_path, resumed_iter, opt_cfg, schedule.fastgs_final_prune_iterations,
        rig.config, rig.undrawn_on, tone.enabled, growth.active_rows, growth.compact_rows,
        t_step_record,
    )

    # Restore global RNG state last so startup allocations never perturb resumed draws.
    camera_pool, pool_phase = restore_camera_pool_and_rng(scene, start_ckpt, ckpt_train_state)
    batch_step = BatchStep(model, scene.getTrainCameras(), background, opt_cfg.lambda_dssim)

    total_iters = opt_cfg.iterations
    progress = tqdm(total=total_iters, initial=min(resumed_iter, total_iters), desc="Training")
    recorder = LossRecorder(tb_writer)

    if viewer is not None:
        scene_root = model_cfg.source_path or model_cfg.model_path
        scene_name = os.path.basename(os.path.normpath(scene_root))
        viewer.configure_scene(
            scene, model, total_iters, scene_name=scene_name, sh_driver=growth.sh_driver
        )

    loop_start = resumed_iter + 1
    batch_size = schedule.dynamic_batch
    test_set = set(test_iters)
    first_test_iter = test_iters[0] if test_iters else None
    save_set = set(save_iters)
    ckpt_set = set(ckpt_iters)

    def save_model(iteration: int) -> None:
        with torch.no_grad():
            scene.save(iteration)
            growth.save_levels(scene.model_path, iteration, model)
            tone.save(scene.model_path)

    def save_on_abort(iteration: int) -> None:
        progress.close()
        batch_step.check()
        save_model(iteration)

    def check_vram_after_densify(iteration: int) -> None:
        vram.abort_if_over(iteration, save_on_abort, where=" (after densify)")

    try:
        for step in range(loop_start, total_iters + 1):
            # 1. Start GPU step timer.
            step_start.record()

            # 2-4. Learning-rate decay, uniform SH ramp, or CSA warm-start handoff.
            if not schedule.appearance_only:
                model.update_learning_rate(step)
            if step % 1000 == 0 and not schedule.csa_on:
                model.oneupSHdegree()
            growth.warm_start_step(step, opt_cfg, scene, model, pipe_cfg, background)

            # 5. Sample B training views without replacement per epoch.
            step_cameras = _sample_view_batch(
                camera_pool, scene.getTrainCameras(), batch_size, recorder
            )

            # 6-7. Invalidate Mip 3D smoothing cache and select compact SH rows if active.
            if model.mip_filter_3d and step % 100 == 0:
                model.filter_3D = None
            compact_sh = growth.compact_sh_for_step(step, model, pipe_cfg)

            # 8-10. Batch forward/loss/backward, gradient statistics, and CSA post-backward hook.
            mean_l1, scaled_loss, view_stats = batch_step(model, step_cameras, compact_sh)
            seen_mask, radii, screen_grad, time_grad = step_gradients(model, view_stats, batch_size)
            growth.after_backward(model)

            # 11. Stop GPU step timer before bookkeeping, evaluation, topology edits, and stepping.
            step_end.record()

            # 12. Logging, evaluation, densification/pruning, and optimizer step.
            with torch.no_grad():
                flush_now = (
                    step % 10 == 0
                    or step in schedule.dense_sh_iterations
                    or viewer is not None
                )
                _, latest_loss = recorder.record_step(step, mean_l1, scaled_loss, flush_now)

                if step % 10 == 0:
                    progress.set_postfix(loss=f"{recorder.ema_loss:.7f}")
                    progress.update(10)
                    vram_bytes = vram.used_bytes()
                    if step % 1000 == 0:
                        vram.log_usage(step, model.get_xyz.shape[0], vram_bytes)
                        densifier.log_support_held_back(step, opt_cfg)
                        rig.log_census(step, model, opt_cfg, tb_writer)
                        tone.log_summary(step)
                    vram.abort_if_over(step, save_on_abort, vram_bytes)

                if step == total_iters:
                    progress.close()
                    torch.cuda.synchronize()
                    recorder.log_final_summary()

                if tb_writer is not None and flush_now:
                    step_end.synchronize()
                    step_ms = step_start.elapsed_time(step_end)
                else:
                    step_ms = None
                _evaluate_periodic(
                    step, scene, model, pipe_cfg, background,
                    test_set, first_test_iter, step_ms, tb_writer, viewer,
                )

                in_window, over_cap = densifier.check_window(
                    step, opt_cfg, model, schedule.appearance_only,
                    start_ckpt, loop_start, model_cfg.white_background,
                )
                if in_window:
                    add_densification_stats(model, seen_mask, radii, screen_grad, time_grad)
                    if opacity.should_decay_visible(step, opt_cfg):
                        decay_opacity(model, seen_mask, opacity.decay_visible)
                    if step > opt_cfg.densify_from_iter and step % opt_cfg.densification_interval == 0:
                        densifier.filter_camera_support(opt_cfg, model)
                        torch.cuda.empty_cache()
                        size_threshold = _densify_size_threshold(step, opt_cfg)
                        densifier.densify_step(
                            step, opt_cfg, scene, model, pipe_cfg, background, radii,
                            size_threshold, over_cap, sh_driver=growth.sh_driver,
                            on_after_densify=check_vram_after_densify,
                        )
                    if opacity.should_reset(step, opt_cfg, model_cfg.white_background):
                        model.reset_opacity()
                    if opacity.should_decay_all(step, opt_cfg):
                        model.decay_opacity(opacity.opacity_decay)

                densifier.final_prune_step(
                    step, opt_cfg, scene, model, pipe_cfg, background, sh_driver=growth.sh_driver
                )

                if step < total_iters:
                    model.optimizer_step(step, compact_sh=compact_sh)
                    tone.step(step)
                    opacity.clamp_after_step(model)

            # 13. Verification-gated SH band probing and allocation (requires autograd).
            growth.on_iteration(step, scene, model)

            # 14. Rig-guard prune (one iteration before interval multiples and the final step).
            rig.step(step, opt_cfg, model, sh_driver=growth.sh_driver)

            # 15. Scheduled model save.
            if step in save_set:
                batch_step.check()
                print(f"\nSaving Gaussians at iteration {step}")
                save_model(step)

            # 16. Live browser viewer telemetry and snapshot streaming.
            if viewer is not None:
                viewer.on_iteration(
                    step, total_iters, latest_loss, float(recorder.ema_loss),
                    recorder.elapsed_seconds(), model, sh_driver=growth.sh_driver,
                )

            # 17. Scheduled full training checkpoint.
            if step in ckpt_set:
                batch_step.check()
                print(f"\nSaving checkpoint at iteration {step}")
                train_state = build_training_state(
                    opt_cfg, camera_pool, pool_phase, densifier.cap_latched, rig.config,
                    schedule.fastgs_final_prune_iterations, camera_tone=tone,
                    sh_driver=growth.sh_driver,
                )
                ckpt_path = os.path.join(scene.model_path, f"chkpnt{step}.pth")
                torch.save((model.capture(), step, train_state), ckpt_path)
    finally:
        batch_step.finish(model)
        progress.close()

    if viewer is not None:
        viewer.mark_complete(model, total_iters, recorder.elapsed_seconds())


def main(argv: Optional[List[str]] = None) -> None:
    """CLI entry point for 4D Flash4DGS training."""
    parser, model_params, opt_params, pipe_params = _build_parser()
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)

    _load_batch_step()

    save_iterations = [*args.save_iterations, args.iterations]
    print(f"Starting training for model path: {args.model_path}")
    safe_state(args.quiet, seed=args.seed)

    viewer = None
    if not args.disable_viewer and args.live_port > 0:
        viewer = LiveViewerServer(
            host=args.live_ip, port=args.live_port, interval_sec=args.live_interval
        )
        viewer.start()

    torch.autograd.set_detect_anomaly(args.detect_anomaly)

    model_cfg = model_params.extract(args)
    opt_cfg = opt_params.extract(args)
    pipe_cfg = pipe_params.extract(args)

    try:
        _run_training(
            model_cfg, opt_cfg, pipe_cfg, args.test_iterations, save_iterations,
            args.checkpoint_iterations, args.start_checkpoint, args.seed, viewer,
        )
        print("\nTraining finished.")
        if viewer is not None and args.live_keep_alive:
            shown_host = "127.0.0.1" if viewer.host == "0.0.0.0" else viewer.host
            print(
                f"[Flash4DGS live] Training finished; keeping "
                f"http://{shown_host}:{viewer.port} alive (Ctrl+C to exit)."
            )
            while True:
                time.sleep(1.0)
    except KeyboardInterrupt:
        print("\nTraining interrupted by user.")
    finally:
        if viewer is not None:
            viewer.close()


if __name__ == "__main__":
    main()
