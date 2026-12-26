"""Rig camera discovery, cloud-start metric, rig guard configuration, pruning and census."""

import math
import os
import re
import sys

import numpy as np
import torch

from flash4dgs.utils.ply_io import read_ply

# What the rig-guard census counts when the guard itself is off: the N3DV
# setting, so that an unguarded run's log is comparable with a guarded one.
RIG_CENSUS = {"radius": 0.5, "drift": 1.5, "reach": 1.25}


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


def rig_not_fixed(scene, dynamic_on=True):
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
    ply = read_ply(init_path)
    points = torch.from_numpy(
        np.stack((ply["x"], ply["y"], ply["z"]), axis=1).astype(np.float32, copy=False)
    ).cuda()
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


def new_rig_pruned():
    """What the rig guard removed since the last census line (near_in_view: None until a pass reports it)."""
    return {"near": 0, "sweep": 0, "outside": 0, "between": 0, "opacity": 0.0, "near_in_view": None,
            "owners": {}}


class RigGuard:
    """Loop state for the rig guard, the undrawn-Gaussian rule and the 1000-iteration census."""

    def __init__(self, opt, dataset, scene, appearance_only, csa_on):
        """Resolve --rig_guard and --rig_guard_undrawn against the scene and options."""
        # Rig guard: see flash4dgs/config/arguments.py and GaussianModel.rig_guard_prune.
        # With --rig_census a dynamic run without the guard logs the census of both
        # populations too, so it shows when they form.
        self.interval = int(opt.rig_guard_interval)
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
                rig = rig_not_fixed(scene, True)
                why_not = f"not a fixed rig ({rig})" if rig else None
            if why_not:
                print(f"[rig guard] off (--rig_guard auto): {why_not}")
                rig_guard_on = False
        if rig_guard_on:
            if self.interval <= 0:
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
                # iteration: a streaming probe window is discarded by every
                # prune, and the exchange budget is asserted on a warm-up that
                # exceeds it.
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
        self.enabled = rig_guard_on
        self.undrawn_on = undrawn_on
        self.config = ({"radius": float(opt.rig_guard_radius),
                        "drift": float(opt.rig_guard_drift),
                        "reach": float(opt.rig_guard_reach),
                        "interval": self.interval,
                        **({"undrawn": True} if undrawn_on else {})} if rig_guard_on else None)
        self.census = None
        self.pruned = new_rig_pruned()

    def warn_checkpoint_mismatch(self, checkpoint, checkpoint_training_state):
        """Warn if a resumed checkpoint used a different rig guard configuration."""
        if checkpoint is not None \
                and checkpoint_training_state.get("rig_guard") != self.config:
            # Allowed (forking one checkpoint into a guarded and an unguarded
            # continuation is a useful experiment) but never silent: a run that
            # changes or drops the guard half-way follows two rules, and what the
            # guard removed can grow back.
            print(f"[rig guard] WARNING: the checkpoint was trained with rig guard "
                  f"{checkpoint_training_state.get('rig_guard')}, this run continues "
                  f"with {self.config}")

    def bind(self, scene, gaussians, opt, model_path):
        """Bind the rig to the model when the guard or --rig_census is active."""
        if self.enabled or bool(getattr(opt, "rig_census", False)):
            self.census = configure_rig_guard(
                scene, gaussians, opt, model_path, self.enabled, self.undrawn_on)
        if bool(getattr(opt, "rig_census", False)) and self.census is None:
            print("[rig guard] NOTE: --rig_census counts nothing in this run: "
                  f"the census is defined on the initial point cloud, and "
                  f"{os.path.join(model_path, 'input.ply')} does not exist")

    def log_census(self, iteration, gaussians, opt, tb_writer):
        """Print the 1000-iteration rig guard census and record its TensorBoard scalars."""
        if self.census is None:
            return
        # Guard on: what it removed since the last line, and anything the rules
        # still see (nothing when both rules are on, the guard has started and
        # the interval divides 1000: the pass of the previous iteration has just
        # run). Guard off: what the rules see. Either way the shell just outside
        # the radius, and for the near and the shell Gaussians the cameras they
        # are nearest to and how many lie inside that camera's image.
        census = gaussians.rig_guard_census(*self.census)

        def rig_detail(in_view, owners, of=""):
            """Format the in-view count and top owner cameras for one log clause."""
            parts = []
            if in_view is not None:
                parts.append(f"{in_view}{of} in their camera's view")
            if owners:
                parts.append(" ".join(
                    f"{label}:{n}" for label, n in owners[:8])
                    + (f" +{len(owners) - 8} cameras" if len(owners) > 8 else ""))
            return "".join("; " + part for part in parts)

        if self.enabled:
            removed_owners = sorted(
                self.pruned["owners"].items(), key=lambda item: -item[1])
            counts = (f"removed since the last line: near {self.pruned['near']}, "
                      f"sweep {self.pruned['sweep']} (opacity {self.pruned['opacity']:.1f}"
                      + rig_detail(self.pruned["near_in_view"], removed_owners,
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
                 f"last line: outside {self.pruned['outside']}, between frames "
                 f"{self.pruned['between']})"
                 if self.undrawn_on else ""))
        if tb_writer is not None:
            for tag, value in (
                    ("near", census["near"]), ("near_opacity", census["near_opacity"]),
                    ("near_in_view", census["near_in_view"]),
                    ("sweep", census["sweep"]), ("shell", census["shell"]),
                    ("shell_opacity", census["shell_opacity"]),
                    ("shell_in_view", census["shell_in_view"]),
                    ("outside_sequence", census["outside"]),
                    ("removed_near", self.pruned["near"]),
                    ("removed_near_in_view", self.pruned["near_in_view"]),
                    ("removed_sweep", self.pruned["sweep"])):
                if value is not None:
                    tb_writer.add_scalar(f"rig_guard/{tag}", value, iteration)
        self.pruned = new_rig_pruned()

    def step(self, iteration, opt, gaussians, sh_driver=None):
        """Run the scheduled rig-guard prune after the optimizer and SH growth steps."""
        # Rig guard. It runs one iteration BEFORE each interval multiple, after
        # the optimizer step: the densification of the next iteration then
        # never clones or splits a forbidden Gaussian, and every evaluation on
        # an interval multiple sees the model the guard has just cleaned (the
        # evaluation precedes that iteration's densification and step). The
        # pass after the last optimizer step does the same for the final
        # evaluation. The guard is not gated by the point ceiling or by
        # densify_until_iter: after densification only drift can bring a
        # Gaussian into the zone, and that is when nothing else prunes any more.
        if self.enabled and iteration >= opt.densify_from_iter \
                and iteration < opt.iterations \
                and ((iteration + 1) % self.interval == 0
                     or iteration == opt.iterations - 1):
            if sh_driver is not None:
                sh_driver.assert_topology_safe(iteration, "rig guard prune")
            keep_mask, removed = gaussians.rig_guard_prune()
            if keep_mask is not None:
                for key in ("near", "sweep", "outside", "between", "opacity"):
                    self.pruned[key] += removed[key]
                if removed["near_in_view"] is not None:
                    self.pruned["near_in_view"] = \
                        (self.pruned["near_in_view"] or 0) + removed["near_in_view"]
                for label, n in removed["owners"]:
                    self.pruned["owners"][label] = self.pruned["owners"].get(label, 0) + n
                if sh_driver is not None:
                    sh_driver.after_pruning(keep_mask, gaussians)
