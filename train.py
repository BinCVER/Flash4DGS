#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import json
import math
import os
import re
import time
import torch
import numpy as np      # after torch, as before: numpy first loads another libstdc++ into the process
from random import randint
from utils.loss_utils import l1_loss, ssim
from gaussian_renderer import (
    FASTGS_NATIVE_SH_MAX_DEGREE,
    FASTGS_PER_GAUSSIAN_SH_AVAILABLE,
    network_gui,
    render,
)
import sys
from scene import Scene, GaussianModel
from utils.general_utils import safe_state, get_expon_lr_func
from utils.training_resume import (
    capture_camera_stack,
    capture_rng_state,
    apply_t_step,
    restore_camera_stack,
    restore_rng_state,
    scheduled_densification_iterations,
    scheduled_fastgs_final_prunes,
)
import uuid
from tqdm import tqdm
from utils.image_utils import psnr
from argparse import ArgumentParser, Namespace
from arguments import ModelParams, PipelineParams, OptimizationParams
try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_FOUND = True
except ImportError:
    TENSORBOARD_FOUND = False

try:
    from fused_ssim import fused_ssim
    FUSED_SSIM_AVAILABLE = True
except:
    FUSED_SSIM_AVAILABLE = False

try:
    from diff_gaussian_rasterization import SparseGaussianAdam
    SPARSE_ADAM_AVAILABLE = True
except:
    SPARSE_ADAM_AVAILABLE = False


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
    lambda_dssim = float(opt.lambda_dssim)
    depth_init = float(opt.depth_l1_weight_init)
    depth_final = float(opt.depth_l1_weight_final)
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






# What the rig-guard census counts when the guard itself is off: the N3DV
# setting, so that an unguarded run's log is comparable with a guarded one.
RIG_CENSUS = {"radius": 0.5, "drift": 1.5, "reach": 1.25}
# --opacity_decay_visible auto: the factor measured on N3DV at 15k (11-21/22: 0.998 matched 0.999 in PSNR with
# 25-28% fewer Gaussians on coffee_martini and flame_salmon).
OPACITY_DECAY_VISIBLE_AUTO = 0.998


def rig_cameras(scene):
    """The distinct poses among the training cameras: the physical cameras of a rig.

    Returns (centres (C, 3) on the GPU, one label per camera, the timestamps of
    all training views, the camera index of every training view in the order
    of scene.getTrainCameras(), views). Two views are one camera when their
    poses agree to six decimals. A camera is labelled by its image name
    without the trailing frame number (cam01_0000 -> cam01), when all its
    views agree on that and the labels of all cameras differ; with one image
    per camera by the full name; otherwise c00, c01, ... in the order of the
    poses. The cameras are ordered by label, or by pose, so an index means the
    same camera whatever order the seed shuffles the training views into.
    views = (world-to-view matrices (C, 4, 4) as Camera.world_view_transform,
    tangents of the half fields of view (C, 2)): GaussianModel.set_rig_guard.
    """
    index, first, times, keys, seen = {}, [], [], [], []
    for cam in scene.getTrainCameras():
        times.append(float(getattr(cam, "time", 0.0) or 0.0))
        key = (tuple(round(float(v), 6) for v in cam.R.ravel()),
               tuple(round(float(v), 6) for v in cam.T.ravel()))
        if key not in index:
            index[key] = len(first)
            first.append(cam)
            seen.append(set())
        keys.append(key)
        seen[index[key]].add(os.path.basename(str(cam.image_name)))
    stripped = [{re.sub(r"[_\-]?\d+$", "", name) for name in names} for names in seen]
    names = [next(iter(s)) if len(s) == 1 else "" for s in stripped]
    if (len(set(names)) < len(names) or not all(names)) and len(first) == len(keys):
        names = [next(iter(s)) for s in seen]      # one image per camera (cam01, cam02): the digits are the camera
    named = len(set(names)) == len(names) and all(names)
    poses = list(index)                # in the order of first appearance, as ``first``
    order = sorted(range(len(first)),
                   key=(lambda i: names[i]) if named else (lambda i: poses[i]))
    rank = {old: new for new, old in enumerate(order)}
    cams = [first[i] for i in order]
    labels = ([names[i] for i in order] if named
              else [f"c{i:02d}" for i in range(len(cams))])       # names do not identify the cameras
    centers = torch.stack([cam.camera_center.detach().float().cpu() for cam in cams]).cuda()
    world_view = torch.stack([cam.world_view_transform.detach().float().cpu() for cam in cams])
    tan_half = torch.tensor([[math.tan(0.5 * float(cam.FoVx)), math.tan(0.5 * float(cam.FoVy))]
                             for cam in cams])
    assignment = [rank[index[key]] for key in keys]
    return centers, labels, times, assignment, (world_view, tan_half)


def rig_not_fixed(scene, dynamic_on):
    """Why the training cameras are not a fixed multi-camera rig, or None when they are.

    A rig (N3DV, MeetRoom, Technicolor): a dynamic scene, at most 64 distinct
    training poses, every pose seen at two or more timestamps. A monocular
    sequence (D-NeRF: one view per pose) or a static capture is not one.
    """
    if not dynamic_on:
        return "a static scene, not a multi-camera video"
    _, labels, _, assignment, _ = rig_cameras(scene)
    if len(labels) > 64:
        return f"{len(labels)} distinct training poses, more than 64"
    fewest = min(np.bincount(np.asarray(assignment, dtype=np.int64), minlength=len(labels)).tolist())
    if fewest < 2:
        return f"a training pose seen at {fewest} timestamp(s): a moving camera, not a rig"
    return None


def rig_cloud_start(points, centers):
    """Distance at which a point cloud starts, seen from a set of camera centres.

    The 0.1% quantile (kth smallest, k = round(n / 1000), at least 1) of the
    points' distance to their nearest centre. Below 1500 points the nearest
    point decides (k = 1); a single stray stops deciding at 1500 points, two
    at 2501, three at 3500.
    """
    nearest = torch.cat([
        torch.cdist(chunk, centers).min(dim=1).values
        for chunk in points.split(1 << 20)])
    return float(nearest.kthvalue(
        max(1, int(round(1e-3 * nearest.numel())))).values.item())


def configure_rig_guard(scene, gaussians, opt, model_path, enforce, undrawn=False):
    """Bind the training rig to the model for the rig guard and its log.

    All three lengths are multiples of S = rig_cloud_start of the initial
    point cloud: taken from the training cameras and the initial
    reconstruction alone. S says where the reconstruction starts, which is
    not where the scene starts (see the note above
    GaussianModel.set_rig_guard).

    Returns the census thresholds (radius, drift, reach) in scene units, or
    None when the initial cloud is not available and the guard is off. With
    ``enforce`` the model prunes at --rig_guard_radius / --rig_guard_drift /
    --rig_guard_reach (GaussianModel.rig_guard_prune); without it nothing is
    ever removed and the census counts at RIG_CENSUS.
    """
    init_path = os.path.join(model_path, "input.ply")
    if not os.path.exists(init_path):
        if enforce:
            sys.exit(f"the rig guard is defined on the initial point cloud, and "
                     f"{init_path} does not exist")
        return None
    centers, names, times, _, views = rig_cameras(scene)
    from plyfile import PlyData
    vertex = PlyData.read(init_path)["vertex"]
    points = torch.from_numpy(np.stack(
        [vertex["x"], vertex["y"], vertex["z"]], axis=1).astype(np.float32)).cuda()
    cloud_start = rig_cloud_start(points, centers)
    factors = ({"radius": float(opt.rig_guard_radius), "drift": float(opt.rig_guard_drift),
                "reach": float(opt.rig_guard_reach)} if enforce else dict(RIG_CENSUS))
    radius, drift, reach = (factors[k] * cloud_start for k in ("radius", "drift", "reach"))
    gaussians.set_rig_guard(
        centers, radius if enforce else 0.0, drift if enforce else 0.0, reach,
        time_range=(min(times), max(times)) if times else (0.0, 1.0), labels=names,
        views=views, undrawn=enforce and undrawn,
        frames=times if enforce and undrawn else None)
    what = (f"{centers.shape[0]} training cameras, extent {float(scene.cameras_extent):.3f}, "
            f"initial cloud starts at {cloud_start:.3f}: "
            + (f"near radius {radius:.3f}" if radius > 0.0 else "near rule off") + ", "
            + (f"sweep = path over {drift:.3f} within {reach:.3f} of a camera"
               if drift > 0.0 else "sweep rule off"))
    if enforce:
        print(f"[rig guard] {what}; every {int(opt.rig_guard_interval)} iterations from "
              f"{int(opt.densify_from_iter)} to the end")
        if points.shape[0] < 5000:
            print(f"[rig guard] WARNING: the initial cloud has {points.shape[0]} points; "
                  f"its start is then set by very few of them (by the nearest one below 1500)")
        if cloud_start < 0.1 * float(scene.cameras_extent):
            print(f"[rig guard] WARNING: the initial cloud starts {cloud_start:.3f} from a "
                  f"camera, under a tenth of the rig's extent: every length above is tiny "
                  f"and the guard will find next to nothing; check the cloud for points at "
                  f"the cameras")
    else:
        print(f"[rig guard] off; the census counts at the reference setting ({what})")
    # A rule that is off still gets counted at the reference setting.
    census = (radius if radius > 0.0 else RIG_CENSUS["radius"] * cloud_start,
              drift if drift > 0.0 else RIG_CENSUS["drift"] * cloud_start,
              reach if reach > 0.0 else RIG_CENSUS["reach"] * cloud_start)
    return census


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


def new_rig_pruned():
    """What the rig guard removed since the last census line (near_in_view: None until a pass reports it)."""
    return {"near": 0, "sweep": 0, "outside": 0, "between": 0, "opacity": 0.0, "near_in_view": None,
            "owners": {}}


def training(
        dataset, opt, pipe, testing_iterations, saving_iterations,
        checkpoint_iterations, checkpoint, debug_from, seed=0, live_viewer=None):

    if not SPARSE_ADAM_AVAILABLE and opt.optimizer_type == "sparse_adam":
        sys.exit(f"Trying to use sparse adam but it is not installed, please install the correct rasterizer using pip install [3dgs_accel].")
    if str(getattr(opt, "backbone", "flash4dgs")).lower() == "fastgs":
        opt.backbone = "flash4dgs"
    if str(getattr(opt, "csa_storage", "dense")).lower() == "cps":
        opt.csa_storage = "packed"
    prune_schedule = str(getattr(opt, "fastgs_final_prune_schedule", "scaled"))
    if prune_schedule not in ("scaled", "legacy"):
        sys.exit("--fastgs_final_prune_schedule is scaled or legacy")
    # The scaled schedule: FastGS final prunes on a schedule scaled to the run
    # (arguments/__init__.py); with it the densification window and the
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

    first_iter = 0
    checkpoint_training_state = {}
    checkpoint_driver_state = None
    tb_writer = prepare_output_and_logger(
        dataset,
        opt,
        pipe,
        testing_iterations,
        saving_iterations,
        checkpoint_iterations,
        checkpoint,
        debug_from,
        seed,
    )
    # 4D reconstruction (v5): --dynamic selects the RT-4DGS backbone with the
    # D-NeRF protocol (true 4D Gaussians, 4DSH appearance, batch training).
    dynamic_on = bool(getattr(dataset, "dynamic", False))
    if dynamic_on:
        if str(getattr(opt, "backbone", "flash4dgs")) not in ("flash4dgs", "fastgs"):
            sys.exit("--dynamic requires --backbone flash4dgs")
        if str(opt.optimizer_type) != "default":
            sys.exit("--dynamic requires --optimizer_type default")
        if float(getattr(opt, "lambda_rigid", 0.0)) != 0.0:
            sys.exit("--lambda_rigid must be 0")
        from gaussian_renderer import FLASH4DGS_RASTERIZER_AVAILABLE, FastGSRasterizationSettings as _FGSettings
        if not FLASH4DGS_RASTERIZER_AVAILABLE or "timestamp" not in _FGSettings._fields:
            sys.exit("--dynamic requires the 4D-enabled Flash4DGS CUDA rasterizer "
                     "(build submodules/flash4dgs-rasterizer)")
        gaussians = GaussianModel(
            dataset.sh_degree, opt.optimizer_type,
            gaussian_dim=4, time_duration=(0.0, 1.0), rot_4d=True,
            sh_degree_t=int(getattr(dataset, "sh_degree_t", 2)),
            t_init_fraction=float(getattr(dataset, "t_init_fraction", -1.0)))
    else:
        gaussians = GaussianModel(dataset.sh_degree, opt.optimizer_type)
    dynamic_batch = int(getattr(opt, "batch_size", 1)) if dynamic_on else 1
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
    active_sh_adam = bool(getattr(opt, "fastgs_active_sh_adam", False))
    if active_sh_adam and not (
            fastgs_on
            and csa_on
            and str(opt.csa_storage) == "dense"
            and str(opt.optimizer_type) == "default"):
        sys.exit("--fastgs_active_sh_adam requires --backbone fastgs --csa "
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

    def ceiling_skips(event, first):
        """The line stating what the point ceiling skips from iteration ``first`` to the end of the densification
        window, counted with the conditions of the loop's densification block (the latch closes all of it)."""
        window = range(first, min(int(opt.densify_until_iter) - 1, int(opt.iterations)) + 1)
        decay = float(getattr(opt, "opacity_decay", 0.0))
        interval, start = int(opt.opacity_reset_interval), int(opt.densify_from_iter)
        densify = sum(1 for i in densification_iterations if i >= first)
        resets = sum(1 for i in window if (decay == 0.0 and interval != 0 and i % interval == 0)
                     or (bool(dataset.white_background) and i == start))
        decays = sum(1 for i in window if decay != 0.0 and i % 50 == 0 and i > start)
        what = (f"{densify} scheduled densifications, {decays} opacity decay steps and {resets} opacity resets"
                if decay != 0.0 else f"{densify} scheduled densifications and {resets} opacity resets")
        return (f"[densify] point ceiling {int(opt.densify_until_num_points)} {event} "
                f"({gaussians.get_xyz.shape[0]} points): skips {what} of this run")
    if int(dataset.sh_degree) > 5:
        if (
            fastgs_on
            and FASTGS_NATIVE_SH_MAX_DEGREE >= int(dataset.sh_degree)
        ):
            level_policy = (
                " with one dense per-Gaussian degree"
                if FASTGS_PER_GAUSSIAN_SH_AVAILABLE and csa_on
                else ""
            )
            print(
                f"[SH] FastGS evaluates SH0--{dataset.sh_degree} natively in "
                f"CUDA{level_policy}")
        else:
            print(
                f"[SH] model supports SH{dataset.sh_degree}; CUDA color "
                "evaluation is retained through SH5 and switches "
                "automatically to differentiable Torch for active SH6+")
    if fastgs_on:
        from utils.fast_utils import sampling_cameras, compute_gaussian_score_fastgs
        from gaussian_renderer import FASTGS_RASTERIZER_AVAILABLE
        if not FASTGS_RASTERIZER_AVAILABLE:
            sys.exit("--backbone flash4dgs needs flash4dgs_rasterizer on "
                     "PYTHONPATH (build submodules/flash4dgs-rasterizer)")
    if appearance_only:
        scene = Scene(dataset, gaussians, load_iteration=int(opt.appearance_only_iter))
        # The load_iteration path creates no exposure state (only
        # create_from_pcd does); training_setup needs it.
        gaussians.pretrained_exposures = None
        train_cams = scene.getTrainCameras()
        gaussians.exposure_mapping = {cam.image_name: idx for idx, cam in enumerate(train_cams)}
        gaussians._exposure = torch.nn.Parameter(
            torch.eye(3, 4, device="cuda")[None].repeat(len(train_cams), 1, 1).requires_grad_(True))
    else:
        scene = Scene(dataset, gaussians)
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
                seen.add(key); uniq.append(cam)
        gaussians.mip_cameras = uniq
        print(f"[mip] 3D smoothing filter on ({len(uniq)} unique training poses)")
    if gaussians.mip_kernel_size >= 0:
        print(f"[mip] 2D filter kernel_size={gaussians.mip_kernel_size}")

    if fastgs_on and (
            float(opt.depth_l1_weight_init) > 0.0
            or float(opt.depth_l1_weight_final) > 0.0) \
            and any(camera.depth_reliable for camera in scene.getTrainCameras()):
        sys.exit("--backbone fastgs does not return a depth buffer; disable "
                 "depth regularization or use a FastGS rasterizer with depth output")

    if csa_on:
        from scene.appearance_allocator import (
            CoefficientBudget, AppearanceGrowthDriver, active_scalars,
            initial_allocation_from_checkpoint, rendered_band_saliency)
        gaussians.csa_storage = str(opt.csa_storage)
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
        if float(opt.depth_l1_weight_init) != 0.0 \
                or float(opt.depth_l1_weight_final) != 0.0:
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
            if str(opt.csa_allocator) != "probation" \
                    and str(opt.csa_probe_batch) != "frozen":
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
            if str(opt.csa_allocator) not in ("v4", "probation") \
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
                or bool(getattr(opt, "fastgs_active_sh_adam", False))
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
        if topology_overlap and gaussians.csa_storage != "dense":
            sys.exit("online CSA during densification needs --csa_storage dense; "
                     "export packed storage after training")
        initial_topology_level = (
            uniform_level if uniform_level >= 0 else init_level)
        if not appearance_only and gaussians.csa_storage == "packed" \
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
            if gaussians.csa_storage != "dense":
                sys.exit("--csa_warm_start needs --csa_storage dense "
                         "(export the packed artifact afterwards)")
            if appearance_only:
                sys.exit("--csa_warm_start is for end-to-end runs; the frozen "
                         "protocol already starts from a trained checkpoint")
        if appearance_only:
            # Keep the dense checkpoint coefficients reachable for the
            # allocator (initial allocation + reference-update diagnostic).
            gaussians.csa_reference_rest_cpu = gaussians._features_rest.detach().cpu()
        if uniform_level >= 0:
            gaussians.csa_init_uniform(uniform_level, seed_from_dense=uniform_level > 0)
            if str(getattr(opt, "csa_fixed_levels", "")):
                # Fixed-allocation refit (Fig. allocation-controls): adopt a saved level
                # map on the frozen checkpoint, zero every optional row, keep DC.
                import numpy as _np
                if not appearance_only or uniform_level != 0:
                    sys.exit("--csa_fixed_levels needs --appearance_only_iter and "
                             "--csa_uniform_level 0")
                fixed = torch.from_numpy(
                    _np.load(str(opt.csa_fixed_levels)).astype("uint8"))
                if int(fixed.numel()) != int(gaussians.get_xyz.shape[0]):
                    sys.exit("--csa_fixed_levels: level count does not match the model")
                if int(fixed.max()) > int(opt.csa_max_band):
                    sys.exit("--csa_fixed_levels: a level exceeds --csa_max_band")
                gaussians._features_rest.data.zero_()
                gaussians.csa_init_levels(fixed.to(gaussians.get_xyz.device))
                print(f"[Flash4DGS] fixed levels from {opt.csa_fixed_levels}: histogram "
                      f"{torch.bincount(fixed.long(), minlength=6).tolist()}")
        elif opt.csa_init_mode == "checkpoint_energy":
            if not appearance_only:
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
                from utils.fourdsh import unit_prefix
                gaussians.csa_units = unit_prefix(
                    gaussians._features_rest.shape[0], init_level,
                    gaussians._features_rest.device)
            gaussians.csa_init_uniform(init_level, seed_from_dense=False)
        # Warm-start and no-budget online growth both preserve the parent's
        # current appearance across clone/split topology. The old
        # capacity-neutral child policy belongs only to the budgeted exchange
        # protocol after hand-off.
        gaussians.csa_topology_inherit = warm_start or online_growth

    # --t_step_frames (arguments/__init__.py, utils/training_resume.py apply_t_step): the learning
    # rate of the temporal centres is resolved from the clip before the optimizer is built.
    try:
        t_step_record, t_step_line = apply_t_step(
            opt, gaussians, scene.getTrainCameras(), dynamic_on,
            not_a_rig=lambda: rig_not_fixed(scene, dynamic_on),
            camera_of_view=lambda: rig_cameras(scene)[3])
    except ValueError as error:
        sys.exit(str(error))
    if t_step_line:
        print(t_step_line)
    gaussians.training_setup(opt)
    if csa_on:
        # Common-initialization check across ablation arms (logging only).
        import hashlib
        init_hash = hashlib.sha256()
        for name in ("_xyz", "_features_dc", "_features_rest", "_opacity",
                     "_scaling", "_rotation", "_t", "_scaling_t", "_rotation_r"):
            value = getattr(gaussians, name, None)
            if torch.is_tensor(value):
                init_hash.update(value.detach().cpu().numpy().tobytes())
        print(f"[INIT] state sha256 {init_hash.hexdigest()} "
              f"points {gaussians.get_xyz.shape[0]}")
    if appearance_only:
        frozen_groups = {"xyz", "opacity", "scaling", "rotation",
                         "t", "scaling_t", "rotation_r"}   # 4D motion frozen too
        for group in gaussians.optimizer.param_groups:
            if group.get("name") in frozen_groups:
                group["lr"] = 0.0
        print(f"[appearance-only] loaded iteration {opt.appearance_only_iter}; "
              f"geometry/opacity/topology frozen, uniform_level={opt.csa_uniform_level}")
    if checkpoint:
        # Training checkpoints contain optimizer/RNG metadata in addition to
        # tensors. They are trusted local artifacts explicitly supplied through
        # --start_checkpoint, so opt out of PyTorch 2.6's tensor-only loader.
        checkpoint_payload = torch.load(checkpoint, weights_only=False)
        if not isinstance(checkpoint_payload, (tuple, list)) \
                or len(checkpoint_payload) < 2:
            raise ValueError(f"invalid checkpoint payload in {checkpoint}")
        model_params, first_iter = checkpoint_payload[:2]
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
            _validate_csa_checkpoint_loss_contract(
                checkpoint_training_state)
        gaussians.restore(model_params, opt)
        # restore() loads the checkpoint's optimizer state, its "t" learning rate included.
        t_lr_now = next((float(group["lr"]) for group in gaussians.optimizer.param_groups
                         if group.get("name") == "t"), None)
        if t_step_record is not None and t_lr_now is not None \
                and not math.isclose(t_lr_now, t_step_record["lr"], rel_tol=1e-6):
            print(f"[t step] WARNING: the checkpoint's t_mean lr {t_lr_now:g} is kept (this run resolved "
                  f"{t_step_record['lr']:g}): the checkpoint was trained with another --t_step_frames")
            t_step_record["lr_in_effect"] = t_lr_now
    if not csa_on and gaussians.csa_levels is not None:
        # A dense CSA checkpoint may be resumed deliberately as a uniform-SH
        # control.  Keeping its stale per-point levels is unsafe even though the
        # ordinary training loop no longer masks by them: FastGS pruning keeps
        # row metadata in lockstep and recomputes active_sh_degree from
        # csa_levels, which silently drops the resumed control back to the old
        # mixed-order maximum.  Once CSA is disabled, the dense coefficient
        # tensor and active_sh_degree are the complete rendering contract.
        if gaussians.csa_storage == "packed":
            sys.exit("cannot disable CSA while resuming packed SH storage; "
                     "resume/export a dense checkpoint first")
        gaussians.csa_levels = None
        gaussians._csa_row_bands_cache = None
        gaussians._csa_invalidate_active_row_cache()
        print("[Flash4DGS] disabled on resume: cleared stale dense csa_levels so "
              "uniform SH scheduling remains authoritative")
    if csa_on:
        # Check the actual restored storage as well as the requested CLI
        # storage. Checkpoint metadata is authoritative and may switch the
        # model to packed CSR after the pre-restore validation above.
        if active_sh_adam and gaussians.csa_storage != "dense":
            sys.exit("--fastgs_active_sh_adam cannot resume a packed CSA "
                     "checkpoint; use its dense training checkpoint")
        remaining_topology = (
            not appearance_only
            and first_iter < int(opt.densify_until_iter)
        )
        restored_nonzero = (
            gaussians.csa_levels is not None
            and gaussians.csa_levels.numel() > 0
            and int(gaussians.csa_levels.max().item()) > 0
        )
        if remaining_topology and gaussians.csa_storage == "packed" \
                and (topology_overlap or restored_nonzero):
            sys.exit("restored packed CSA state cannot overlap remaining "
                     "densification; resume the dense checkpoint instead")
        gaussians.csa_topology_inherit = (
            (warm_start and first_iter < int(opt.csa_start_iter))
            or online_growth)

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    iter_start = torch.cuda.Event(enable_timing = True)
    iter_end = torch.cuda.Event(enable_timing = True)

    # ponytail: NVML index 0 — single-GPU boxes only; map through
    # CUDA_VISIBLE_DEVICES if this ever runs multi-GPU.
    # A flag left by a previous run's sentinel would abort this one at the
    # first check; the sentinel watching THIS run needs two consecutive
    # high samples, so it cannot have written one yet.
    stale_flag = os.path.join(scene.model_path, "ABORT")
    if os.path.exists(stale_flag):
        os.remove(stale_flag)
        print(f"[VRAM watchdog] cleared stale abort flag {stale_flag}")
    try:
        global pynvml
        import pynvml
        pynvml.nvmlInit()
        nvml_handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        # Measured under WSL: this reading tracks roughly half the board
        # (11.8 GB in-process against 23.4 GB from nvidia-smi outside), so it
        # is logged for diagnosis but scripts/vram_sentinel.sh is what
        # actually stops a run.
        print(f"[VRAM watchdog] NVML active, abort line "
              f"{opt.vram_abort_gb} GB, board currently "
              f"{pynvml.nvmlDeviceGetMemoryInfo(nvml_handle).used / (1 << 30):.2f} GB")
    except Exception as exc:
        print(f"[VRAM watchdog] NVML unavailable ({exc}); "
              f"falling back to cudaMemGetInfo (unreliable under WSL)")
        nvml_handle = None

    def vram_used_bytes():
        """Physical board usage. Under WSL cudaMemGetInfo reports a
        virtualized local view (2.5GB measured while the board sat at
        23.7GB), so prefer NVML."""
        if nvml_handle is not None:
            return pynvml.nvmlDeviceGetMemoryInfo(nvml_handle).used
        free_b, total_b = torch.cuda.mem_get_info()
        return total_b - free_b

    def vram_abort_if_over(iteration, used_b=None, where=""):
        """Save and exit 78 rather than let the driver spill to system RAM.

        A sentinel outside this process (scripts/vram_sentinel.sh, or a user
        touching <model_path>/ABORT) can request the same graceful stop;
        in-process readings have not been trustworthy under WSL at
        saturation.
        """
        used_b = vram_used_bytes() if used_b is None else used_b
        flagged = os.path.exists(os.path.join(scene.model_path, "ABORT"))
        if not flagged and used_b <= opt.vram_abort_gb * (1 << 30):
            return
        progress_bar.close()
        print(f"\n[VRAM-ABORT] "
              f"{'sentinel flag' if flagged else 'device memory'} "
              f"{used_b / (1 << 30):.2f} GB (line {opt.vram_abort_gb} GB) "
              f"at iteration {iteration}{where}; saving model and exiting")
        scene.save(iteration)
        sys.exit(78)

    densify_min_cameras = int(getattr(opt, "densify_min_cameras", 0))
    support_views, support_candidates = None, 0
    if densify_min_cameras > 0:
        _, support_labels, _, _, support_views = rig_cameras(scene)
        support_views = (support_views[0].cuda(), support_views[1].cuda())
        print(f"[densify] clone/split only where at least {densify_min_cameras} of the "
              f"{len(support_labels)} training cameras see the Gaussian's centre")
    opacity_max = float(getattr(opt, "opacity_max", 0.0))
    if not 0.0 <= opacity_max < 1.0:
        sys.exit("--opacity_max must lie in [0, 1) (0 = off)")
    opacity_logit_max = math.log(opacity_max / (1.0 - opacity_max)) if opacity_max > 0.0 else None
    if opacity_logit_max is not None:
        print(f"[opacity] every opacity is held at or below {opacity_max:g} after each optimizer step")
    use_sparse_adam = opt.optimizer_type == "sparse_adam" and SPARSE_ADAM_AVAILABLE
    depth_l1_weight = get_expon_lr_func(opt.depth_l1_weight_init, opt.depth_l1_weight_final, max_steps=opt.iterations)

    # Rig guard: see arguments/__init__.py and GaussianModel.rig_guard_prune.
    # With --rig_census a dynamic run without the guard logs the census of both
    # populations too, so it shows when they form.
    rig_interval = int(opt.rig_guard_interval)
    if min(float(opt.rig_guard_radius), float(opt.rig_guard_drift),
           float(opt.rig_guard_reach)) < 0.0:
        sys.exit("--rig_guard_radius, --rig_guard_drift and --rig_guard_reach "
                 "must be non-negative")
    # --rig_guard auto (the default) / on / off; "on" stands for opts that
    # predate the switch, where the two lengths alone decided.
    rig_mode = str(getattr(opt, "rig_guard", "on"))
    rig_guard_on = rig_mode != "off" and (float(opt.rig_guard_radius) > 0.0
                                          or float(opt.rig_guard_drift) > 0.0)
    if rig_guard_on and rig_mode == "auto":
        init_cloud = os.path.join(dataset.model_path, "input.ply")
        why_not = (
            "--appearance_only_iter freezes the topology" if appearance_only else
            f"--csa_allocator {opt.csa_allocator} does not survive a prune at an arbitrary "
            f"iteration (v4 does)"
            if csa_on and int(opt.csa_uniform_level) < 0 and str(opt.csa_allocator) != "v4" else
            f"it is defined on the initial cloud, and {init_cloud} does not exist"
            if not os.path.exists(init_cloud) else None)
        if why_not is None:
            rig = rig_not_fixed(scene, dynamic_on)
            why_not = f"not a fixed rig ({rig})" if rig else None
        if why_not:
            print(f"[rig guard] off (--rig_guard auto): {why_not}")
            rig_guard_on = False
    if rig_guard_on:
        if rig_interval <= 0:
            sys.exit("--rig_guard_interval must be positive")
        if float(opt.rig_guard_drift) > 0.0 and float(opt.rig_guard_reach) <= 0.0:
            sys.exit("--rig_guard_drift needs a positive --rig_guard_reach")
        if appearance_only:
            sys.exit("the rig guard prunes Gaussians; it cannot run with "
                     "--appearance_only_iter (frozen topology)")
        if csa_on and int(opt.csa_uniform_level) < 0 \
                and str(opt.csa_allocator) != "v4":
            # v4 probes and decides inside one iteration and has no budget
            # invariant. The others do not survive a prune at an arbitrary
            # iteration: probation forbids topology changes after growth, a
            # streaming probe window is discarded by every prune, and the
            # exchange budget is asserted on a warm-up that exceeds it.
            sys.exit("the rig guard prunes until the last iteration; among the "
                     "allocators only --csa_allocator v4 tolerates that")
    # --rig_guard_undrawn auto (the default) / on / off; a bool stands for opts that predate the switch.
    # Lossless only where every test view's timestamp is a training frame time.
    undrawn_mode = getattr(opt, "rig_guard_undrawn", "off")
    if isinstance(undrawn_mode, bool):
        undrawn_mode = "on" if undrawn_mode else "off"
    undrawn_mode = str(undrawn_mode)
    undrawn_on = False
    if undrawn_mode != "off":
        frame_times = {round(float(getattr(cam, "time", 0.0) or 0.0), 6)
                       for cam in scene.getTrainCameras()}
        unseen_times = {round(float(getattr(cam, "time", 0.0) or 0.0), 6)
                        for cam in scene.getTestCameras()} - frame_times
        why_not = ("the rig guard is off" if not rig_guard_on else
                   f"{len(unseen_times)} test timestamps are not training frame times" if unseen_times
                   else None)
        if why_not is None:
            undrawn_on = True
        elif undrawn_mode == "on":
            sys.exit(f"--rig_guard_undrawn on: {why_not}")
        elif rig_guard_on:
            print(f"[rig guard] never-drawn Gaussians kept (--rig_guard_undrawn auto): {why_not}")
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
            "not a dynamic run" if not dynamic_on else
            "measured with --backbone fastgs --fastgs_stock_densify only"
            if not (fastgs_on and bool(getattr(opt, "fastgs_stock_densify", False))) else
            "--appearance_only_iter freezes the topology" if appearance_only else
            "--opacity_decay replaces the reset" if float(getattr(opt, "opacity_decay", 0.0)) != 0.0 else
            "the rig guard is off" if not rig_guard_on else
            "no FastGS final prune falls in the run" if not fastgs_final_prune_iterations else
            "measured on runs of at most 15000 iterations" if int(opt.iterations) > 15000 else None)
        if why_not is None:
            rig = rig_not_fixed(scene, dynamic_on)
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
    decay_visible = float(getattr(opt, "opacity_decay_visible", 0.0))
    if decay_visible != 0.0 and not 0.0 < decay_visible < 1.0:
        sys.exit("--opacity_decay_visible is a factor in (0, 1) (0 = off)")
    if decay_visible > 0.0:
        print(f"[opacity] the Gaussians a batch draws lose a factor {decay_visible:g} of opacity per "
              f"iteration from {int(opt.densify_from_iter)} to {int(opt.densify_until_iter)}")
        if 0 < int(opt.opacity_reset_interval) < int(opt.densify_until_iter):
            print("[opacity] WARNING: the periodic opacity reset and --opacity_decay_visible both run in "
                  "the densification window (a combination never measured)")
    if not appearance_only and int(opt.iterations) < int(opt.densify_until_iter):
        # The model is saved at the END of an iteration and evaluated before
        # that iteration's densification. A run that stops inside the
        # densification window therefore saves a model its last evaluation
        # never saw. Stated, not changed: runs that continue from a checkpoint
        # of such a run rely on the last iteration having densified. (Here,
        # after the opacity auto resolution, so the interval is the one used.)
        last_iteration = int(opt.iterations)
        opacity_decay = float(getattr(opt, "opacity_decay", 0.0))
        last_densifies = (last_iteration > int(opt.densify_from_iter)
                          and last_iteration % int(opt.densification_interval) == 0)
        last_resets = ((opacity_decay == 0.0
                        and int(opt.opacity_reset_interval) > 0
                        and last_iteration % int(opt.opacity_reset_interval) == 0)
                       or (bool(dataset.white_background)
                           and last_iteration == int(opt.densify_from_iter)))
        last_decays = (opacity_decay != 0.0 and last_iteration % 50 == 0
                       and last_iteration > int(opt.densify_from_iter))
        last_decays_visible = decay_visible > 0.0 and last_iteration > int(opt.densify_from_iter)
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
    rig_config = ({"radius": float(opt.rig_guard_radius),
                   "drift": float(opt.rig_guard_drift),
                   "reach": float(opt.rig_guard_reach),
                   "interval": rig_interval,
                   **({"undrawn": True} if undrawn_on else {})} if rig_guard_on else None)
    if checkpoint is not None \
            and checkpoint_training_state.get("rig_guard") != rig_config:
        # Allowed (forking one checkpoint into a guarded and an unguarded
        # continuation is a useful experiment) but never silent: a run that
        # changes or drops the guard half-way follows two rules, and what the
        # guard removed can grow back.
        print(f"[rig guard] WARNING: the checkpoint was trained with rig guard "
              f"{checkpoint_training_state.get('rig_guard')}, this run continues "
              f"with {rig_config}")
    if checkpoint is not None:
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
    rig_census = None
    rig_pruned = new_rig_pruned()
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
    cap_latched = (
        rig_guard_on and stored_latch
        and int(opt.densify_until_num_points) >= 0
        and int(checkpoint_training_state.get(
            "cap_ceiling", opt.densify_until_num_points))
        == int(opt.densify_until_num_points))
    if stored_latch and first_iter < int(opt.densify_until_iter) and not appearance_only \
            and not bool(getattr(opt, "densify_cap_growth_only", False)):
        if cap_latched:
            if "cap_ceiling" not in checkpoint_training_state:
                print(f"[densify] WARNING: the checkpoint records that the point ceiling was reached "
                      f"but not which ceiling; it is taken as --densify_until_num_points "
                      f"({int(opt.densify_until_num_points)})")
            print(ceiling_skips(f"reached before the checkpoint at iteration {first_iter}",
                                first_iter + 1))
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
    if rig_guard_on or (dynamic_on and bool(getattr(opt, "rig_census", False))):
        rig_census = configure_rig_guard(
            scene, gaussians, opt, dataset.model_path, rig_guard_on, undrawn_on)
    if bool(getattr(opt, "rig_census", False)) and rig_census is None:
        print("[rig guard] NOTE: --rig_census counts nothing in this run: "
              + ("it applies to dynamic runs (--dynamic) only" if not dynamic_on else
                 f"the census is defined on the initial point cloud, and "
                 f"{os.path.join(dataset.model_path, 'input.ply')} does not exist"))

    # --camera_tone: one colour gain per rig camera on the training renders (scene/camera_tone.py).
    # auto (the default) / on / off; a bool stands for opts that predate the switch.
    tone_mode = getattr(opt, "camera_tone", "off")
    if isinstance(tone_mode, bool):
        tone_mode = "on" if tone_mode else "off"
    tone_mode = str(tone_mode)
    tone_on = tone_mode == "on"
    if tone_mode == "auto":
        why_not = (
            "the gains are applied in the FastGS render path (--backbone fastgs)" if not fastgs_on else
            "not defined for --appearance_only_iter" if appearance_only else
            None)
        if why_not is None:
            rig = rig_not_fixed(scene, dynamic_on)
            why_not = f"not a fixed rig ({rig})" if rig else None
        if why_not:
            print(f"[camera tone] off (--camera_tone auto): {why_not}")
        else:
            tone_on = True
    camera_tone = None
    if tone_on:
        if not fastgs_on:
            sys.exit("--camera_tone is applied in the FastGS render path; use --backbone fastgs")
        if appearance_only:
            sys.exit("--camera_tone is not defined for --appearance_only_iter")
        from scene.camera_tone import CameraTone
        _, tone_names, _, tone_assignment, _ = rig_cameras(scene)
        if len(tone_names) > 64:
            sys.exit(f"--camera_tone is meant for a fixed rig; this scene has "
                     f"{len(tone_names)} distinct training poses")
        for cam, tone_index in zip(scene.getTrainCameras(), tone_assignment):
            cam.tone_index = tone_index
        camera_tone = CameraTone(
            tone_names, lr=float(opt.camera_tone_lr),
            lr_final=0.1 * float(opt.camera_tone_lr), max_steps=int(opt.iterations))
        if "camera_tone" in checkpoint_training_state:
            try:
                camera_tone.load_state_dict(checkpoint_training_state["camera_tone"])
            except ValueError as error:
                sys.exit(str(error))
        elif checkpoint is not None:
            print("[camera tone] WARNING: the checkpoint carries no camera gains; they start at zero")
        gaussians.camera_tone = camera_tone
        print(f"[camera tone] {len(tone_names)} rig cameras, one colour gain per camera on the "
              f"training renders (zero mean over the cameras; the held-out camera "
              f"is rendered as it is), lr {float(opt.camera_tone_lr):g}")
    elif "camera_tone" in checkpoint_training_state:
        print("[camera tone] WARNING: the checkpoint was trained with --camera_tone and this run "
              "continues without it: the model was fitted to gain-corrected renders")

    # run_config.json and run_invocations.jsonl are written before the scene
    # exists, so they hold "auto" / -1 for what is resolved from the scene; this
    # appends what this invocation actually trains with (one line per run or resume).
    with open(os.path.join(dataset.model_path, "run_resolved.jsonl"), "a", encoding="utf-8") as resolved_file:
        resolved_file.write(json.dumps({
            "argv": list(sys.argv), "first_iter": int(first_iter),
            "densify_until_iter": int(opt.densify_until_iter),
            "final_prunes": list(fastgs_final_prune_iterations),
            "position_lr_max_steps": int(opt.position_lr_max_steps),
            "opacity_reset_interval": int(opt.opacity_reset_interval),
            "opacity_decay_visible": float(getattr(opt, "opacity_decay_visible", 0.0)),
            "rig_guard": rig_config, "rig_guard_undrawn": bool(undrawn_on),
            "camera_tone": camera_tone is not None,
            "t_step": t_step_record}) + "\n")

    sh_driver = None
    if csa_on and int(opt.csa_uniform_level) < 0:
        sh_driver = AppearanceGrowthDriver(opt, gaussians, pipe, background, dataset.model_path,
                                      train_test_exp=dataset.train_test_exp)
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
            with open(os.path.join(dataset.model_path, "allocation_event_plan.json"), "w") as f:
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

    def optimization_cameras(iteration=None):
        return list(scene.getTrainCameras())

    def camera_pool_phase(iteration):
        return "ordinary-all"

    current_camera_pool = optimization_cameras(first_iter)
    current_camera_pool_phase = camera_pool_phase(first_iter)
    if "viewpoint_stack" in checkpoint_training_state:
        viewpoint_stack = restore_camera_stack(
            current_camera_pool,
            checkpoint_training_state["viewpoint_stack"])
    else:
        viewpoint_stack = current_camera_pool.copy()
    viewpoint_indices = list(range(len(viewpoint_stack)))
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
            # any startup randomness. The next minibatch and random background
            # now continue exactly from the checkpoint boundary.
            restore_rng_state(checkpoint_training_state["rng_state"])
        else:
            print("[checkpoint] warning: legacy checkpoint has no global RNG "
                  "or remaining camera-stack state; resume is not "
                  "trajectory-exact")
    warm_level = (
        int(gaussians.csa_levels.max().item())
        if warm_start and gaussians.csa_levels is not None
        and gaussians.csa_levels.numel() > 0
        else 0
    )
    ema_loss_for_log = 0.0
    ema_Ll1depth_for_log = 0.0
    
    progress_bar = tqdm(range(first_iter, opt.iterations), desc="Training progress")
    import hashlib
    observation_hash = hashlib.sha256()   # training-view sequence, compared across arms
    train_wall_t0 = time.perf_counter()
    if live_viewer is not None:
        src_label = os.path.basename(os.path.normpath(dataset.source_path or dataset.model_path))
        live_viewer.configure_scene(scene, gaussians, opt.iterations, scene_name=src_label, sh_driver=sh_driver)
    first_iter += 1
    for iteration in range(first_iter, opt.iterations + 1):
        if network_gui.conn == None:
            network_gui.try_connect()
        while network_gui.conn != None:
            try:
                net_image_bytes = None
                custom_cam, do_training, pipe.convert_SHs_python, pipe.compute_cov3D_python, keep_alive, scaling_modifer = network_gui.receive()
                if custom_cam != None:
                    net_image = render(custom_cam, gaussians, pipe, background, scaling_modifier=scaling_modifer, use_trained_exp=dataset.train_test_exp, separate_sh=SPARSE_ADAM_AVAILABLE)["render"]
                    net_image_bytes = memoryview((torch.clamp(net_image, min=0, max=1.0) * 255).byte().permute(1, 2, 0).contiguous().cpu().numpy())
                network_gui.send(net_image_bytes, dataset.source_path)
                if do_training and ((iteration < int(opt.iterations)) or not keep_alive):
                    break
            except Exception as e:
                network_gui.conn = None

        iter_start.record()

        if not appearance_only:
            gaussians.update_learning_rate(iteration)

        # Every 1000 its we increase the levels of SH up to a maximum degree
        # (CSA renders at full degree from the start; levels mask capacity).
        if iteration % 1000 == 0 and not csa_on:
            gaussians.oneupSHdegree()

        # Warm start: mirror that ramp with a uniform level so the pre-growth
        # phase is bit-for-bit vanilla 3DGS, then rank-cut at csa_start_iter.
        if warm_start and iteration <= int(opt.csa_start_iter):
            # Warm up all the way to csa_max_band so the rank-cut can seed the
            # high bands from a trained degree-L checkpoint by saliency. Growing
            # 4/5 from a degree-3 warm-up instead (probe-only) loses the win
            # (toaster 20.93 -> 20.47). The mixed-order CUDA kernel makes this
            # degree-L warm-up fast, so there is no reason to cap it.
            if iteration % 1000 == 0 and warm_level < int(opt.csa_max_band):
                warm_level += 1
                gaussians.csa_init_uniform(warm_level, seed_from_dense=True)
            if iteration == int(opt.csa_start_iter):
                gaussians.csa_reference_rest_cpu = gaussians._features_rest.detach().cpu()
                # A fractional B_init is defined on the completed spatial
                # scaffold, not the sparse point cloud that existed when the
                # driver was constructed. Fix it once at handoff; the driver
                # then checkpoints this absolute target for exact resumes.
                if sh_driver is None:
                    raise RuntimeError("CSA warm-start requires an active allocator driver")
                warm_budget = sh_driver.allocator.set_handoff_budget(
                    int(gaussians.get_xyz.shape[0]))
                warm_scores = None
                if opt.csa_warm_criterion == "saliency":
                    cams = optimization_cameras(iteration)
                    picked = cams[:: max(1, len(cams) // int(opt.csa_warm_views))]
                    picked = picked[: int(opt.csa_warm_views)]
                    warm_scores = rendered_band_saliency(
                        gaussians, picked, [c.original_image.cuda() for c in picked],
                        pipe, background, int(opt.csa_max_band),
                        use_trained_exp=dataset.train_test_exp,
                        lambda_dssim=float(opt.lambda_dssim))
                cut = initial_allocation_from_checkpoint(
                    gaussians, warm_budget, int(opt.csa_max_band), scores=warm_scores)
                # Retained coefficients keep both their value (csa_set_levels_from
                # _reference writes the checkpoint back) and their Adam moments --
                # they are the same parameter still training. Only the DROPPED rows
                # get their moments cleared, matching their zeroed value; clearing
                # all of them instead jolts every survivor and is a large part of
                # why the high-budget warm arm capped below baseline.
                gaussians.csa_zero_inactive_moments()
                gaussians.csa_reference_rest_cpu = None
                gaussians.csa_topology_inherit = False
                print(f"[Flash4DGS] warm start: rank-cut at iter {iteration} to "
                      f"{active_scalars(cut)}/{warm_budget} scalars, "
                      f"mean degree {cut.float().mean():.4f}")

        requested_camera_pool_phase = camera_pool_phase(iteration)
        if requested_camera_pool_phase != current_camera_pool_phase:
            # The G/V seal is a protocol boundary, not a lazy change that may
            # wait for the previous shuffled stack to drain.
            viewpoint_stack = []
            viewpoint_indices = []
            current_camera_pool_phase = requested_camera_pool_phase

        # Pick a random Camera
        if not viewpoint_stack:
            viewpoint_stack = optimization_cameras(iteration).copy()
            viewpoint_indices = list(range(len(viewpoint_stack)))
        rand_idx = randint(0, len(viewpoint_indices) - 1)
        viewpoint_cam = viewpoint_stack.pop(rand_idx)
        vind = viewpoint_indices.pop(rand_idx)
        observation_hash.update(str(viewpoint_cam.image_name).encode())

        # Render
        if (iteration - 1) == debug_from:
            pipe.debug = True

        bg = torch.rand((3), device="cuda") if opt.random_background else background

        if getattr(gaussians, "mip_filter_3d", False) and iteration % 100 == 0:
            gaussians.filter_3D = None   # refresh the 3D filter as positions move
        render_pkg = render(viewpoint_cam, gaussians, pipe, bg, use_trained_exp=dataset.train_test_exp, separate_sh=SPARSE_ADAM_AVAILABLE)
        image, viewspace_point_tensor, visibility_filter, radii = render_pkg["render"], render_pkg["viewspace_points"], render_pkg["visibility_filter"], render_pkg["radii"]

        if viewpoint_cam.alpha_mask is not None:
            alpha_mask = viewpoint_cam.alpha_mask.cuda()
            image *= alpha_mask

        # Loss
        gt_image = viewpoint_cam.original_image.cuda()
        Ll1 = l1_loss(image, gt_image)
        if FUSED_SSIM_AVAILABLE:
            ssim_value = fused_ssim(image.unsqueeze(0), gt_image.unsqueeze(0))
        else:
            ssim_value = ssim(image, gt_image)

        loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (1.0 - ssim_value)
        if dynamic_batch > 1:
            # RT-4DGS batch protocol: every camera in the batch contributes
            # loss / batch_size, gradients accumulate across backwards.
            loss = loss / dynamic_batch

        # Depth regularization
        Ll1depth_pure = 0.0
        if depth_l1_weight(iteration) > 0 and viewpoint_cam.depth_reliable:
            invDepth = render_pkg["depth"]
            mono_invdepth = viewpoint_cam.invdepthmap.cuda()
            depth_mask = viewpoint_cam.depth_mask.cuda()

            Ll1depth_pure = torch.abs((invDepth  - mono_invdepth) * depth_mask).mean()
            Ll1depth = depth_l1_weight(iteration) * Ll1depth_pure 
            loss += Ll1depth
            Ll1depth = Ll1depth.item()
        else:
            Ll1depth = 0

        loss.backward()

        batch_vpg = None
        batch_t_grad = None
        if dynamic_on:
            # RT-4DGS batch training: render the remaining batch cameras with
            # accumulated gradients, then merge the per-view screen-space
            # gradient norms weighted by per-Gaussian visibility counts.
            # FastGS returns visibility as nonzero() indices, the stock and
            # rt4d paths as bool masks; normalize to bool for the merge.
            batch_point_grads = [
                torch.norm(viewspace_point_tensor.grad[:, :2], dim=-1)]
            batch_vis = [radii > 0]
            batch_radii_list = [radii]
            for _ in range(dynamic_batch - 1):
                if not viewpoint_stack:
                    viewpoint_stack = optimization_cameras(iteration).copy()
                    viewpoint_indices = list(range(len(viewpoint_stack)))
                extra_idx = randint(0, len(viewpoint_indices) - 1)
                extra_cam = viewpoint_stack.pop(extra_idx)
                viewpoint_indices.pop(extra_idx)
                observation_hash.update(str(extra_cam.image_name).encode())
                extra_pkg = render(extra_cam, gaussians, pipe, bg,
                                   use_trained_exp=dataset.train_test_exp,
                                   separate_sh=SPARSE_ADAM_AVAILABLE)
                extra_image = extra_pkg["render"]
                if extra_cam.alpha_mask is not None:
                    extra_image = extra_image * extra_cam.alpha_mask.cuda()
                extra_gt = extra_cam.original_image.cuda()
                extra_l1 = l1_loss(extra_image, extra_gt)
                if FUSED_SSIM_AVAILABLE:
                    extra_ssim = fused_ssim(extra_image.unsqueeze(0),
                                            extra_gt.unsqueeze(0))
                else:
                    extra_ssim = ssim(extra_image, extra_gt)
                extra_loss = ((1.0 - opt.lambda_dssim) * extra_l1
                              + opt.lambda_dssim * (1.0 - extra_ssim)) / dynamic_batch
                extra_loss.backward()
                batch_point_grads.append(torch.norm(
                    extra_pkg["viewspace_points"].grad[:, :2], dim=-1))
                batch_vis.append(extra_pkg["radii"] > 0)
                batch_radii_list.append(extra_pkg["radii"])
            with torch.no_grad():
                t_grad_src = gaussians._t.grad
                if dynamic_batch > 1:
                    visibility_count = torch.stack(batch_vis, 1).sum(1)
                    visibility_filter = visibility_count > 0
                    radii = torch.stack(batch_radii_list, 1).max(1)[0]
                    batch_vpg = torch.stack(batch_point_grads, 1).sum(1)
                    batch_vpg[visibility_filter] = (
                        batch_vpg[visibility_filter] * dynamic_batch
                        / visibility_count[visibility_filter])
                    batch_vpg = batch_vpg.unsqueeze(1)
                    batch_t_grad = (t_grad_src.clone()[:, 0].detach()
                                    if t_grad_src is not None
                                    else torch.zeros(gaussians.get_xyz.shape[0],
                                                     device="cuda"))
                    batch_t_grad[visibility_filter] = (
                        batch_t_grad[visibility_filter] * dynamic_batch
                        / visibility_count[visibility_filter])
                    batch_t_grad = batch_t_grad.unsqueeze(1)
                else:
                    batch_vpg = batch_point_grads[0].unsqueeze(1)
                    batch_t_grad = (t_grad_src.clone().detach()
                                    if t_grad_src is not None
                                    else torch.zeros_like(gaussians._t))

        if sh_driver is not None and sh_driver.probation_active:
            sh_driver.inplace_probation_step(
                gaussians,
                camera=viewpoint_cam,
                standard_loss=loss)
        if csa_on:
            # FastGS may carry pending gradients across 16/32/64 iterations.
            # Mask every backward, including a final checkpoint iteration on
            # which no optimizer step runs, so inactive rows can never enter a
            # checkpoint with counterfactual gradients attached.
            gaussians.csa_zero_inactive_grads()
        if sh_driver is not None:
            sh_driver.accumulate_appearance_gradients(gaussians)

        iter_end.record()

        with torch.no_grad():
            # Progress bar
            ema_loss_for_log = 0.4 * loss.item() + 0.6 * ema_loss_for_log
            ema_Ll1depth_for_log = 0.4 * Ll1depth + 0.6 * ema_Ll1depth_for_log

            if iteration % 10 == 0:
                progress_bar.set_postfix({"Loss": f"{ema_loss_for_log:.{7}f}", "Depth Loss": f"{ema_Ll1depth_for_log:.{7}f}"})
                progress_bar.update(10)
                used_b = vram_used_bytes()
                if iteration % 1000 == 0:
                    # allocated vs reserved separates real growth from
                    # caching-allocator fragmentation, which the board sees
                    # but this process's own query does not.
                    print(f"[VRAM watchdog] in-process reading "
                          f"{used_b / (1 << 30):.2f} GB at {iteration} "
                          f"(torch allocated "
                          f"{torch.cuda.memory_allocated() / (1 << 30):.2f} GB, "
                          f"reserved "
                          f"{torch.cuda.memory_reserved() / (1 << 30):.2f} GB, "
                          f"points {gaussians.get_xyz.shape[0]})")
                    if support_views is not None and iteration <= int(opt.densify_until_iter):
                        print(f"[densify] at {iteration}: {support_candidates} clone/split candidates "
                              f"held back since the last line (centre in fewer than {densify_min_cameras} "
                              f"training cameras)")
                        support_candidates = 0
                    if rig_census is not None:
                        # Guard on: what it removed since the last line, and
                        # anything the rules still see (nothing when both rules
                        # are on, the guard has started and the interval
                        # divides 1000: the pass of the previous iteration has
                        # just run). Guard off: what the rules see. Either way
                        # the shell just outside the radius, and for the near
                        # and the shell Gaussians the cameras they are nearest
                        # to and how many lie inside that camera's image (see
                        # the note above GaussianModel.set_rig_guard: a high
                        # share marks a private layer, a low one decides
                        # nothing; a shell in the thousands on flame_steak is
                        # the ceiling lamp, in the runs that render it there).
                        census = gaussians.rig_guard_census(*rig_census)

                        def rig_detail(in_view, owners, of=""):
                            parts = []
                            if in_view is not None:
                                parts.append(f"{in_view}{of} in their camera's view")
                            if owners:
                                parts.append(" ".join(
                                    f"{label}:{n}" for label, n in owners[:8])
                                    + (f" +{len(owners) - 8} cameras" if len(owners) > 8 else ""))
                            return "".join("; " + part for part in parts)

                        if rig_guard_on:
                            removed_owners = sorted(
                                rig_pruned["owners"].items(), key=lambda item: -item[1])
                            counts = (f"removed since the last line: near {rig_pruned['near']}, "
                                      f"sweep {rig_pruned['sweep']} (opacity {rig_pruned['opacity']:.1f}"
                                      + rig_detail(rig_pruned["near_in_view"], removed_owners,
                                                   " of the near") + ")")
                            present = [
                                f"{name} {census[name]}" + (" (rule off)" if off else "")
                                for name, off in (("near", float(opt.rig_guard_radius) <= 0.0),
                                                  ("sweep", float(opt.rig_guard_drift) <= 0.0))
                                if census[name] > 0]
                            if present:
                                counts += "; present now: " + ", ".join(present)
                        else:
                            counts = (f"near {census['near']} (opacity {census['near_opacity']:.1f}"
                                      + rig_detail(census["near_in_view"], census["near_owners"])
                                      + f"), sweep {census['sweep']} (guard off)")
                        print(f"[rig guard] at {iteration}: {counts}; "
                              f"shell {census['shell']} (opacity {census['shell_opacity']:.1f}"
                              + rig_detail(census["shell_in_view"], census["shell_owners"])
                              + f"), outside the sequence {census['outside']}"
                              + (f", between frames {census['between']} (never drawn, removed since the "
                                 f"last line: outside {rig_pruned['outside']}, between frames "
                                 f"{rig_pruned['between']})"
                                 if undrawn_on else ""))
                        if tb_writer:
                            for tag, value in (
                                    ("near", census["near"]), ("near_opacity", census["near_opacity"]),
                                    ("near_in_view", census["near_in_view"]),
                                    ("sweep", census["sweep"]), ("shell", census["shell"]),
                                    ("shell_opacity", census["shell_opacity"]),
                                    ("shell_in_view", census["shell_in_view"]),
                                    ("outside_sequence", census["outside"]),
                                    ("removed_near", rig_pruned["near"]),
                                    ("removed_near_in_view", rig_pruned["near_in_view"]),
                                    ("removed_sweep", rig_pruned["sweep"])):
                                if value is not None:
                                    tb_writer.add_scalar(f"rig_guard/{tag}", value, iteration)
                        rig_pruned = new_rig_pruned()
                    if camera_tone is not None:
                        peak, per_camera = camera_tone.summary()
                        ranked = sorted(zip(per_camera, tone_names),
                                        key=lambda item: -max(abs(v) for v in item[0]))[:6]
                        print(f"[camera tone] at {iteration}: largest |log gain| {peak:.3f}; R/G/B "
                              + " ".join(f"{name}:{r:+.3f}/{g:+.3f}/{b:+.3f}"
                                         for (r, g, b), name in ranked))
                vram_abort_if_over(iteration, used_b)
            if iteration == opt.iterations:
                progress_bar.close()
                torch.cuda.synchronize()
                print(f"\n[TIMING] train_seconds "
                      f"{time.perf_counter() - train_wall_t0:.1f} (loop, before final eval)")
                print(f"[OBS] training-view sequence sha256 "
                      f"{observation_hash.hexdigest()}")

            # A final retention transaction can change the saved artifact.
            # Defer only its final test render so reported and persisted states
            # cannot silently disagree.
            defer_retention_test = False
            report_test_iterations = (
                () if defer_retention_test else testing_iterations)
            training_report(tb_writer, iteration, Ll1, loss, l1_loss, iter_start.elapsed_time(iter_end), report_test_iterations, scene, render, (pipe, background, dataset.train_test_exp, SPARSE_ADAM_AVAILABLE), dataset.train_test_exp, live_viewer=live_viewer)
            # Densification
            # Upstream 4DGS exposes the same point ceiling (its N3DV configs
            # leave it off); dense CSA storage needs it, since appearance
            # parameters and their Adam state scale with the point count and
            # the card has no headroom past a few million.
            # The ceiling bounds MEMORY, which only growth consumes, but gating
            # the whole block on it also silences the opacity<0.005 prune, the
            # world-size prune and every opacity reset from the moment the cap
            # binds. On the scenes that cap early that is most of the schedule.
            # --densify_cap_growth_only keeps the
            # stats, the prune and the reset running past the cap and suppresses
            # clone/split alone, via an infinite densification threshold.
            over_cap = (opt.densify_until_num_points >= 0
                        and gaussians.get_xyz.shape[0]
                        >= opt.densify_until_num_points)
            cap_growth_only = bool(getattr(opt, "densify_cap_growth_only", False))
            # Without --densify_cap_growth_only the ceiling ends this block for
            # good: nothing outside it lowered the point count before the final
            # prunes, so "over the ceiling once" always meant "off until
            # densification ends", and the per-scene recipes were tuned under
            # that. The rig guard prunes outside this block; without the latch
            # each of its prunes would switch growth, the size prunes and the
            # opacity reset back on for a few steps at unpredictable
            # iterations. While the guard is off the latch changes nothing
            # (and is not taken over from a checkpoint).
            if over_cap and not cap_growth_only and not cap_latched:
                cap_latched = True
                if iteration < opt.densify_until_iter and not appearance_only:
                    # Which resets and prunes a run still had is decided here:
                    # two runs of one recipe can differ by a whole opacity
                    # reset when one reaches the ceiling just before a reset
                    # multiple and the other just after. Over it at the first
                    # step after a checkpoint, the count was so at the checkpoint.
                    print("\n" + ceiling_skips(
                        f"reached before the checkpoint at iteration {iteration - 1}"
                        if checkpoint and iteration == first_iter
                        else f"reached at iteration {iteration}", iteration))
            if iteration < opt.densify_until_iter and not appearance_only \
                    and ((not over_cap and not cap_latched) or cap_growth_only):
                # Keep track of max radii in image-space for pruning
                gaussians.max_radii2D[visibility_filter] = torch.max(gaussians.max_radii2D[visibility_filter], radii[visibility_filter])
                if dynamic_on:
                    # Batch-merged screen-space gradient plus the temporal
                    # mean gradient (collected for the 4D stats; upstream
                    # selection itself only thresholds the spatial norm).
                    gaussians.add_densification_stats_grad(
                        batch_vpg, visibility_filter, batch_t_grad)
                else:
                    gaussians.add_densification_stats(viewspace_point_tensor, visibility_filter)
                if decay_visible > 0.0 and iteration > opt.densify_from_iter:
                    # --opacity_decay_visible: only what this batch draws, in
                    # place (the Adam moments survive), so a Gaussian pays in
                    # exactly the iterations in which the loss can defend it.
                    with torch.no_grad():
                        drawn_opacity = gaussians.get_opacity[visibility_filter]
                        gaussians._opacity.data[visibility_filter] = gaussians.inverse_opacity_activation(
                            (drawn_opacity * decay_visible).clamp_min(1e-6))

                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0 \
                        and support_views is not None:
                    # --densify_min_cameras: a Gaussian whose centre fewer than
                    # m training cameras see is not cloned or split this round
                    # (its gradient statistics are cleared; the prune still
                    # judges it). The accumulators restart after every event.
                    with torch.no_grad():
                        few = gaussians.camera_support(*support_views) < densify_min_cameras
                        mean_grad = (gaussians.xyz_gradient_accum / gaussians.denom).nan_to_num(0.0)
                        support_candidates += int((few & (mean_grad.norm(dim=-1)
                                                          >= opt.densify_grad_threshold)).sum().item())
                        gaussians.xyz_gradient_accum[few] = 0.0
                        if getattr(gaussians, "xyz_gradient_accum_abs", None) is not None \
                                and gaussians.xyz_gradient_accum_abs.shape[0] == few.shape[0]:
                            gaussians.xyz_gradient_accum_abs[few] = 0.0

                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                    if sh_driver is not None:
                        sh_driver.assert_topology_safe(
                            iteration, "densification/prune")
                    # Densification is the memory storm of the whole loop: each
                    # of clone/split/prune reallocates parameter, gradient and
                    # both Adam moments while the old tensors are still live,
                    # which for dense CSA is ~4x0.9GB of transient at 1.6M
                    # points. Every hard OOM so far landed on one of these
                    # iterations, so hand the allocator its free blocks back
                    # first and check the board on the way out.
                    torch.cuda.empty_cache()
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                    # Over the ceiling with --densify_cap_growth_only: no
                    # gradient passes an infinite threshold, so clone and
                    # split select nothing and only the prune runs.
                    grow_thresh = (float("inf") if (over_cap and cap_growth_only)
                                   else opt.densify_grad_threshold)
                    if fastgs_on and bool(getattr(opt, "fastgs_stock_densify", False)):
                        # 4D: VCD/VCP starves growth (multi-view consistency
                        # dilutes across timestamps; VCP removes on net), while
                        # the FastGS kernel is still wanted for its CSA hooks.
                        # Use the stock gradient-threshold densifier instead.
                        topology_owners = gaussians.densify_and_prune(
                            grow_thresh, 0.005,
                            scene.cameras_extent, size_threshold, radii)
                    elif fastgs_on:
                        # VCD/VCP: score Gaussians by how consistently they cover
                        # badly reconstructed pixels across a sample of views,
                        # then use that one score for both densify and prune.
                        cams = sampling_cameras(
                            optimization_cameras(iteration))
                        importance_score, pruning_score = compute_gaussian_score_fastgs(
                            cams, gaussians, pipe, background, opt, DENSIFY=True)
                        topology_owners = gaussians.densify_and_prune_fastgs(
                            size_threshold, 0.005, scene.cameras_extent, radii, opt,
                            importance_score=importance_score, pruning_score=pruning_score)
                    else:
                        topology_owners = gaussians.densify_and_prune(
                            grow_thresh, 0.005,
                            scene.cameras_extent, size_threshold, radii)
                    if sh_driver is not None:
                        sh_driver.after_densification(
                            iteration, gaussians, topology_owners)
                    vram_abort_if_over(iteration, where=" (after densify)")

                opacity_decay = float(getattr(opt, "opacity_decay", 0.0))
                if (opacity_decay == 0.0 and iteration % opt.opacity_reset_interval == 0) \
                        or (dataset.white_background and iteration == opt.densify_from_iter):
                    gaussians.reset_opacity()
                # StopThePop opacity decay replaces the periodic reset: every 50
                # iterations after densification starts, opacities are multiplied by
                # ``opacity_decay`` (0.9995 in the paper) so unused Gaussians are pruned.
                if opacity_decay != 0.0 and iteration % 50 == 0 and iteration > opt.densify_from_iter:
                    gaussians.decay_opacity(opacity_decay)

            # Official FastGS runs a final multi-view-consistency prune every
            # 3k iterations after densification ends.  Keep the CSA allocator's
            # per-point cooldown state aligned with the returned keep mask.
            if iteration in fastgs_final_prune_iterations:
                if sh_driver is not None:
                    sh_driver.assert_topology_safe(
                        iteration, "FastGS final prune")
                cams = sampling_cameras(
                    optimization_cameras(iteration))
                _, pruning_score = compute_gaussian_score_fastgs(
                    cams, gaussians, pipe, background, opt)
                keep_mask = gaussians.final_prune_fastgs(
                    min_opacity=float(getattr(
                        opt, "fastgs_final_prune_opacity", 0.1)),
                    pruning_score=pruning_score)
                if sh_driver is not None:
                    sh_driver.after_pruning(keep_mask, gaussians)

            # Optimizer step
            if iteration < opt.iterations:
                gaussians.exposure_optimizer.step()
                gaussians.exposure_optimizer.zero_grad(set_to_none = True)
                if use_sparse_adam:
                    visible = radii > 0
                    gaussians.optimizer.step(visible, radii.shape[0])
                    gaussians.optimizer.zero_grad(set_to_none = True)
                else:
                    # Backbone-aware: plain step under 3dgs, FastGS's
                    # strided schedule (and its separate SH optimizer)
                    # under fastgs.
                    gaussians.optimizer_step(iteration)
                if camera_tone is not None:
                    camera_tone.step(iteration)
                if opacity_logit_max is not None:
                    # --opacity_max: in place, so the Adam moments survive.
                    gaussians._opacity.data.clamp_(max=opacity_logit_max)

        # CSA probe pass + allocation events need autograd, so they run
        # outside the surrounding no_grad block (excluded from iter timing).
        if sh_driver is not None:
            sh_driver.on_iteration(iteration, scene, gaussians)

        # Rig guard. It runs one iteration BEFORE each interval multiple, after
        # the optimizer step: the densification of the next iteration then
        # never clones or splits a forbidden Gaussian, and every evaluation on
        # an interval multiple sees the model the guard has just cleaned (the
        # evaluation precedes that iteration's densification and step). The
        # pass after the last optimizer step does the same for the final
        # evaluation. The final save is that evaluated model when the last
        # iteration changes nothing any more, i.e. when --iterations is not
        # below --densify_until_iter or the point ceiling has ended
        # densification; otherwise the last iteration densifies, and on a
        # reset multiple resets every opacity, between its evaluation and the
        # save (a note is printed at start). A save at an earlier iteration N
        # is always written after N's densification and step: save at N - 1
        # to keep the model that N evaluates. The guard is not gated by the
        # point ceiling or by densify_until_iter: after densification only
        # drift can bring a Gaussian into the zone, and that is when nothing
        # else prunes any more.
        if rig_guard_on and iteration >= opt.densify_from_iter \
                and iteration < opt.iterations \
                and ((iteration + 1) % rig_interval == 0
                     or iteration == opt.iterations - 1):
            if sh_driver is not None:
                sh_driver.assert_topology_safe(iteration, "rig guard prune")
            keep_mask, removed = gaussians.rig_guard_prune()
            if keep_mask is not None:
                for key in ("near", "sweep", "outside", "between", "opacity"):
                    rig_pruned[key] += removed[key]
                if removed["near_in_view"] is not None:
                    rig_pruned["near_in_view"] = \
                        (rig_pruned["near_in_view"] or 0) + removed["near_in_view"]
                for label, n in removed["owners"]:
                    rig_pruned["owners"][label] = rig_pruned["owners"].get(label, 0) + n
                if sh_driver is not None:
                    sh_driver.after_pruning(keep_mask, gaussians)

        # A committed high-order band owns a revocable quality lease, not a
        # permanent degree entitlement. The final sweep runs after every
        # optimizer/topology update and before persistence. The bandwise
        # protocol screens on S, confirms the frozen proposal on G, and lets V
        # make only a one-shot accept/reject decision. Safe bands commit
        # high-to-low so every adjacent demotion is re-evaluated in the context
        # produced by earlier commits. The legacy all-band union remains an
        # explicit compatibility mode. Neither path uses a coefficient budget,
        # owner quota, or target histogram.
        if defer_retention_test:
            with torch.no_grad():
                training_report(
                    tb_writer, iteration, Ll1, loss, l1_loss,
                    iter_start.elapsed_time(iter_end), [iteration], scene,
                    render,
                    (pipe, background, dataset.train_test_exp,
                     SPARSE_ADAM_AVAILABLE),
                    dataset.train_test_exp, live_viewer=live_viewer)

        # Persist the end-of-iteration state. In particular, save after the CSA
        # probe/allocation pass so model parameters and allocator state describe
        # the same logical point in the training stream.
        if iteration in saving_iterations:
            print("\n[ITER {}] Saving Gaussians".format(iteration))
            with torch.no_grad():
                scene.save(iteration)
                if csa_on:
                    pc_out = os.path.join(scene.model_path, "point_cloud", "iteration_{}".format(iteration))
                    gaussians.csa_save_levels(os.path.join(pc_out, "prefix_levels.npy"))
                    gaussians.csa_save_levels(os.path.join(pc_out, "csa_levels.npy"))
                if camera_tone is not None:
                    torch.save({"cameras": tone_names,
                                "log_gain": camera_tone.gain.detach().cpu()},
                               os.path.join(scene.model_path, "camera_tone.pt"))

        if live_viewer is not None and not (sh_driver is not None and sh_driver.probation_active):
            live_viewer.on_iteration(
                iteration, opt.iterations, float(loss.item()),
                float(ema_loss_for_log), time.perf_counter() - train_wall_t0,
                gaussians, sh_driver=sh_driver)

        if iteration in checkpoint_iterations:
            print("\n[ITER {}] Saving Checkpoint".format(iteration))
            training_state = {
                "version": 4,
                "loss_contract": _loss_contract(opt),
                "rng_state": capture_rng_state(),
                "viewpoint_stack": capture_camera_stack(viewpoint_stack),
                "camera_pool_phase": current_camera_pool_phase,
                "cap_latched": bool(cap_latched),
                "cap_ceiling": int(opt.densify_until_num_points),
                "rig_guard": rig_config,
                "schedule": {"densify_until_iter": int(opt.densify_until_iter),
                             "final_prunes": list(fastgs_final_prune_iterations)},
                "opacity_lr": opacity_lr_state(opt),
            }
            if camera_tone is not None:
                training_state["camera_tone"] = camera_tone.state_dict()
            if sh_driver is not None:
                training_state["csa_driver"] = sh_driver.state_dict()
            torch.save(
                (gaussians.capture(), iteration, training_state),
                scene.model_path + "/chkpnt" + str(iteration) + ".pth")

    if live_viewer is not None:
        live_viewer.mark_complete(
            gaussians=gaussians, iteration=opt.iterations,
            elapsed_sec=time.perf_counter() - train_wall_t0)

def prepare_output_and_logger(
        args,
        opt,
        pipe,
        testing_iterations,
        saving_iterations,
        checkpoint_iterations,
        checkpoint,
        debug_from,
        seed):
    if not args.model_path:
        if os.getenv('OAR_JOB_ID'):
            unique_str=os.getenv('OAR_JOB_ID')
        else:
            unique_str = str(uuid.uuid4())
        args.model_path = os.path.join("./output/", unique_str[0:10])
        
    # Set up output folder
    print("Output folder: {}".format(args.model_path))
    os.makedirs(args.model_path, exist_ok = True)
    with open(os.path.join(args.model_path, "cfg_args"), 'w') as cfg_log_f:
        cfg_log_f.write(str(Namespace(**vars(args))))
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
            "debug_from": int(debug_from),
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
        try:
            os.unlink(run_config_tmp)
        except FileNotFoundError:
            pass
    with open(os.path.join(args.model_path, "run_invocations.jsonl"), "a",
              encoding="utf-8") as history_file:
        history_file.write(json.dumps(run_config, sort_keys=True) + "\n")
    # render.py cannot reconstruct OptimizationParams from cfg_args (which
    # intentionally contains only ModelParams). Persist the renderer contract
    # explicitly so evaluation uses the same backend as training.
    native_fastgs_sh = (
        str(getattr(opt, "backbone", "flash4dgs")) in ("flash4dgs", "fastgs")
        and FASTGS_NATIVE_SH_MAX_DEGREE >= int(args.sh_degree)
    )
    backend_config = {
        "schema_version": 1,
        "backbone": str(getattr(opt, "backbone", "3dgs")),
        "fastgs_mult": float(getattr(opt, "mult", 0.5)),
        "fastgs_aggressive_pruning": bool(
            getattr(opt, "fastgs_aggressive_pruning", False)),
        "verified_growth": bool(getattr(opt, "csa", False)),
        "max_band": int(getattr(opt, "csa_max_band", args.sh_degree)),
        "tile_mult": float(getattr(opt, "mult", 0.5)),
        "csa": bool(getattr(opt, "csa", False)),
        "csa_storage": str(getattr(opt, "csa_storage", "dense")),
        "csa_max_band": int(getattr(opt, "csa_max_band", args.sh_degree)),
        "python_sh_highdeg": bool(
            getattr(pipe, "python_sh_highdeg", False)),
        "sh_evaluation_policy": (
            "fastgs_native_dense_per_gaussian_sh"
            if native_fastgs_sh and FASTGS_PER_GAUSSIAN_SH_AVAILABLE
            else "torch_above_cuda_sh5"
        ),
        "output_policy": "backend_native_train_clamped_export",
    }
    with open(os.path.join(args.model_path, "backend_config.json"), "w",
              encoding="utf-8") as config_file:
        json.dump(backend_config, config_file, indent=2, sort_keys=True)
        config_file.write("\n")

    # Create Tensorboard writer
    tb_writer = None
    if TENSORBOARD_FOUND:
        tb_writer = SummaryWriter(args.model_path)
    else:
        print("Tensorboard not available: not logging progress")
    return tb_writer

def training_report(tb_writer, iteration, Ll1, loss, l1_loss, elapsed, testing_iterations, scene : Scene, renderFunc, renderArgs, train_test_exp, live_viewer=None):
    if tb_writer:
        tb_writer.add_scalar('train_loss_patches/l1_loss', Ll1.item(), iteration)
        tb_writer.add_scalar('train_loss_patches/total_loss', loss.item(), iteration)
        tb_writer.add_scalar('iter_time', elapsed, iteration)

    # Report test and samples of training set
    if iteration in testing_iterations:
        torch.cuda.empty_cache()
        validation_configs = ({'name': 'test', 'cameras' : scene.getTestCameras()}, 
                              {'name': 'train', 'cameras' : [scene.getTrainCameras()[idx % len(scene.getTrainCameras())] for idx in range(5, 30, 5)]})

        for config in validation_configs:
            if config['cameras'] and len(config['cameras']) > 0:
                l1_test = 0.0
                psnr_test = 0.0
                for idx, viewpoint in enumerate(config['cameras']):
                    # renderArgs is (pipe, background, train_test_exp, separate_sh);
                    # passing it positionally fed train_test_exp into
                    # scaling_modifier (scale x0 -> garbage eval PSNR).
                    r_pipe, r_bg, r_exp, r_sep = renderArgs
                    image = torch.clamp(renderFunc(viewpoint, scene.gaussians, r_pipe, r_bg,
                                                   separate_sh=r_sep, use_trained_exp=r_exp)["render"], 0.0, 1.0)
                    gt_image = torch.clamp(viewpoint.original_image.to("cuda"), 0.0, 1.0)
                    if train_test_exp:
                        image = image[..., image.shape[-1] // 2:]
                        gt_image = gt_image[..., gt_image.shape[-1] // 2:]
                    if tb_writer and (idx < 5):
                        tb_writer.add_images(config['name'] + "_view_{}/render".format(viewpoint.image_name), image[None], global_step=iteration)
                        if iteration == testing_iterations[0]:
                            tb_writer.add_images(config['name'] + "_view_{}/ground_truth".format(viewpoint.image_name), gt_image[None], global_step=iteration)
                    l1_test += l1_loss(image, gt_image).mean().double()
                    psnr_test += psnr(image, gt_image).mean().double()
                psnr_test /= len(config['cameras'])
                l1_test /= len(config['cameras'])          
                print("\n[ITER {}] Evaluating {}: L1 {} PSNR {}".format(iteration, config['name'], l1_test, psnr_test))
                if live_viewer is not None:
                    live_viewer.on_eval(iteration, config['name'], psnr_test, l1_test)
                if tb_writer:
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - l1_loss', l1_test, iteration)
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - psnr', psnr_test, iteration)

        if tb_writer:
            tb_writer.add_histogram("scene/opacity_histogram", scene.gaussians.get_opacity, iteration)
            tb_writer.add_scalar('total_points', scene.gaussians.get_xyz.shape[0], iteration)
        torch.cuda.empty_cache()

if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Training script parameters")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument('--ip', type=str, default="127.0.0.1")
    parser.add_argument('--port', type=int, default=6009)
    parser.add_argument('--live_ip', type=str, default="127.0.0.1",
                        help="bind address for the browser FlashSplat live viewer HTTP server")
    parser.add_argument('--live_port', type=int, default=0,
                        help="port for the browser FlashSplat live viewer (0 disables)")
    parser.add_argument('--live_interval', type=float, default=2.0,
                        help="minimum seconds between live CPS snapshots while a browser is connected")
    parser.add_argument('--live_keep_alive', action='store_true', default=False,
                        help="keep the live viewer server running after training finishes until Ctrl+C")
    parser.add_argument('--debug_from', type=int, default=-1)
    parser.add_argument('--detect_anomaly', action='store_true', default=False)
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[7_000, 30_000])
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[7_000, 30_000])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument(
        "--seed", type=int, default=0,
        help="training RNG seed (default 0 preserves the historical protocol)")
    parser.add_argument('--disable_viewer', action='store_true', default=False)
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--start_checkpoint", type=str, default = None)
    args = parser.parse_args(sys.argv[1:])
    args.save_iterations.append(args.iterations)
    
    print("Optimizing " + args.model_path)

    # Initialize system state (RNG)
    safe_state(args.quiet, args.seed)

    # Start GUI server, configure and run training
    live_server = None
    if not args.disable_viewer:
        network_gui.init(args.ip, args.port)
        if int(args.live_port) > 0:
            from utils.live_viewer import LiveViewerServer
            live_server = LiveViewerServer(
                host=args.live_ip, port=args.live_port,
                interval_sec=args.live_interval)
            live_server.start()
    torch.autograd.set_detect_anomaly(args.detect_anomaly)
    model_params = lp.extract(args)
    if getattr(model_params, "gt_inject", ""):
        from scene.cameras import configure_gt_injection
        spec = configure_gt_injection(model_params.gt_inject)
        print(f"[gt-inject] sphere centre {spec['center']} radius {spec['radius']} "
              f"gain 1 + {spec['amp']} sin(2 pi t) applied to every ground-truth frame")
    try:
        training(
            model_params, op.extract(args), pp.extract(args),
            args.test_iterations, args.save_iterations,
            args.checkpoint_iterations, args.start_checkpoint,
            args.debug_from, args.seed, live_viewer=live_server)
        print("\nTraining complete.")
        if live_server is not None and args.live_keep_alive:
            print(f"[FlashSplat live] Training finished; keeping http://{args.live_ip}:{live_server.port} alive (Ctrl+C to exit).")
            while True:
                time.sleep(1.0)
    except KeyboardInterrupt:
        print("\nInterrupted.")
    finally:
        if live_server is not None:
            live_server.close()
