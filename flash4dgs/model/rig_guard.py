"""Rig guard, census, and camera-support mixin for GaussianModel."""

import math

import torch

from flash4dgs.utils.general_utils import build_scaling_rotation_4d


class RigGuard:
    """Multi-camera rig guard, census, and camera-frustum support queries."""

    # ---- Rig guard ----------------------------------------------------------
    # Two populations carry the late test-PSNR decay and the collapses on
    # fixed multi-camera rigs, and no densification or prune rule sees either
    # (the screen-size test reads a tensor that clone/split have just zeroed,
    # the world-size test reads the raw spatial scales, both stop with
    # densification, and the kernel draws everything beyond a depth of 0.2):
    #   near   Gaussians in the empty space between the cameras and the scene.
    #          One to three neighbouring training cameras see them, so they
    #          act as a private correction layer for those views and streak
    #          across every other viewpoint. They grow by densification from a
    #          handful of seeds: on flame_steak (seed 2) the guard removed 7 to
    #          21 in 13k iterations (four runs) where four unguarded runs
    #          ended with 7,600 to 77,600 of them, so removing the seeds as
    #          they appear is all it takes.
    #   sweep  a Gaussian whose rotor tilts the time axis far into space: its
    #          slice grows by 1/cos(tilt) and travels tan(tilt) scene units
    #          per sequence. Far in the background that is harmless; one that
    #          also passes close to the rig is a sheet across the views.
    # Both are judged on the visible path of the centre, not on the canonical
    # mean: the kernel draws a 4D Gaussian while its temporal marginal exceeds
    # FOURD_MARGINAL_CUTOFF = 0.05 (fourd.cuh), i.e. |t - t_mean| < 2.448
    # sigma_t, and meanwhile the centre moves along
    # x + (cov_xt / cov_tt)(t - t_mean).
    #
    # The caller gives the lengths as multiples of the distance at which the
    # SfM cloud starts (train.py configure_rig_guard). That is not where the
    # scene starts: content the cloud lacks can lie closer. On flame_steak
    # some runs render the ceiling lamp (top left of cam01-03, above cam10's
    # image) with Gaussians that begin 0.52-0.57 of that distance from cam10,
    # others from beyond 1.5 of it; where they lie close, a radius of 0.5
    # trims their fringe (seed 0: 1 to 12 Gaussians per 1000 iterations).
    # The census and the removal statistics count how many Gaussians lie
    # inside the image of the camera they are nearest to: for the near
    # Gaussians of unguarded runs about half to two thirds overall (2% to 99%
    # per camera: a layer before one camera is often nearest to its
    # neighbour), for the lamp none. A high share marks a layer, a low one
    # decides nothing; it has not been measured on what the guard removes.

    RIG_GUARD_ALIVE_SIGMAS = math.sqrt(2.0 * math.log(1.0 / 0.05))
    RIG_GUARD_SHELL = 1.25       # the census also counts [radius, 1.25 radius): the zone just outside the near rule
    RIG_GUARD_CHUNK = 1 << 18    # rows per pass of the scan (bounds its 4x4 temporaries)
    RIG_GUARD_NEAR_PLANE = 0.2   # the kernel's near plane, for the in-view count

    def set_rig_guard(self, camera_centers, radius, drift, reach,
                      time_range=(0.0, 1.0), labels=None, views=None, undrawn=False, frames=None):
        """Bind the training rig; all three lengths in scene units.

        near  = the visible path comes within ``radius`` of a camera centre
        sweep = the visible path is longer than ``drift`` AND comes within
                ``reach`` of a camera centre
        radius <= 0 disables the first rule, drift <= 0 the second.
        ``undrawn`` also removes a Gaussian that no view of the sequence
        draws: its drawn time window lies outside ``time_range``, or holds
        none of the frame times ``frames`` (the timestamps of the training
        views, which the test views share).
        ``views`` is used by the statistics only: (world-to-view matrices
        (C, 4, 4) in the row-vector convention of Camera.world_view_transform,
        tangents of the half fields of view (C, 2) as (x, y); the principal
        point is taken to be the image centre, as on N3DV).
        """
        self.rig_guard_centers = torch.as_tensor(
            camera_centers, dtype=torch.float32, device="cuda").reshape(-1, 3)
        self.rig_guard_radius = float(radius)
        self.rig_guard_drift = float(drift)
        self.rig_guard_reach = float(reach)
        self.rig_guard_undrawn = bool(undrawn)
        self.rig_guard_frames = (
            None if frames is None or len(frames) == 0
            else torch.as_tensor(sorted(set(float(f) for f in frames)), dtype=torch.float32, device="cuda"))
        self.rig_guard_time = (float(time_range[0]), float(time_range[1]))
        self.rig_guard_labels = (
            list(labels) if labels is not None
            else [str(i) for i in range(self.rig_guard_centers.shape[0])])
        self.rig_guard_views = None
        if views is not None:
            world_view = torch.as_tensor(
                views[0], dtype=torch.float32, device="cuda").reshape(-1, 4, 4)
            tan_half = torch.as_tensor(
                views[1], dtype=torch.float32, device="cuda").reshape(-1, 2)
            if world_view.shape[0] != self.rig_guard_centers.shape[0] \
                    or tan_half.shape[0] != world_view.shape[0]:
                raise ValueError("rig guard: one view per camera centre expected")
            self.rig_guard_views = (world_view, tan_half)

    @torch.no_grad()
    def rig_guard_scan(self):
        """Visible path of every Gaussian centre against the training rig.

        Returns (closest, nearest, path, alive): the smallest distance from the
        visible path to a training camera centre, the index of that camera,
        the length of the visible path, and whether the temporal window
        overlaps the sequence at all. A Gaussian whose window lies outside the
        sequence has closest = inf and path = 0.
        """
        count = self._xyz.shape[0]
        device = self._xyz.device
        closest = torch.full((count,), float("inf"), device=device)
        nearest = torch.zeros(count, dtype=torch.long, device=device)
        path = torch.zeros(count, device=device)
        alive = torch.ones(count, dtype=torch.bool, device=device)
        first, last = self.rig_guard_time
        for begin in range(0, count, self.RIG_GUARD_CHUNK):
            rows = slice(begin, min(begin + self.RIG_GUARD_CHUNK, count))
            start = self._xyz.detach()[rows]
            segment = torch.zeros_like(start)
            if self.gaussian_dim == 4:
                t_mean = self._t.detach()[rows, 0]
                if self.rot_4d:
                    L = build_scaling_rotation_4d(
                        self.get_scaling_xyzt.detach()[rows],
                        self._rotation.detach()[rows], self._rotation_r.detach()[rows])
                    cov_t = (L[:, 3, :] ** 2).sum(-1)
                    velocity = (L[:, :3, :] * L[:, 3:4, :]).sum(-1) \
                        / cov_t.clamp_min(1e-30)[:, None]
                else:
                    cov_t = self.get_cov_t().detach()[rows, 0]      # as get_marginal_t reads it
                    velocity = torch.zeros_like(start)
                half = self.RIG_GUARD_ALIVE_SIGMAS * cov_t.clamp_min(0.0).sqrt()
                # Offsets from t_mean, not absolute times: a window narrower
                # than the float spacing around t_mean would otherwise round away.
                lo = torch.maximum(-half, first - t_mean)
                hi = torch.minimum(half, last - t_mean)
                alive[rows] = hi >= lo
                start = start + velocity * lo[:, None]
                segment = velocity * (hi - lo)[:, None]
            length_sq = (segment * segment).sum(-1)
            best = torch.full((start.shape[0],), float("inf"), device=device)
            owner = torch.zeros(start.shape[0], dtype=torch.long, device=device)
            for index in range(self.rig_guard_centers.shape[0]):
                offset = self.rig_guard_centers[index] - start
                along = ((offset * segment).sum(-1)
                         / length_sq.clamp_min(1e-20)).clamp_(0.0, 1.0)
                distance = (offset - along[:, None] * segment).norm(dim=-1)
                closer = distance < best
                best = torch.where(closer, distance, best)
                owner[closer] = index
            closest[rows], nearest[rows], path[rows] = best, owner, length_sq.sqrt()
        closest[~alive] = float("inf")
        path[~alive] = 0.0
        return closest, nearest, path, alive

    @torch.no_grad()
    def camera_support(self, world_view, tan_half):
        """How many of the given cameras' frusta contain each Gaussian's centre (its mean, at t_mean).

        world_view (C, 4, 4) in the row-vector convention of
        Camera.world_view_transform, tan_half (C, 2) the tangents of the half
        fields of view; the principal point is taken to be the image centre
        and the near plane is the kernel's (as in _rig_guard_in_view).
        """
        xyz = self._xyz.detach()
        support = torch.zeros(xyz.shape[0], dtype=torch.int32, device=xyz.device)
        for c in range(world_view.shape[0]):
            local = xyz @ world_view[c, :3, :3] + world_view[c, 3, :3]
            depth = local[:, 2]
            support += ((depth > self.RIG_GUARD_NEAR_PLANE)
                        & (local[:, 0].abs() < tan_half[c, 0] * depth)
                        & (local[:, 1].abs() < tan_half[c, 1] * depth)).int()
        return support

    @torch.no_grad()
    def rig_guard_between_frames(self, alive):
        """Gaussians alive in the sequence whose drawn window holds no frame time.

        The kernel draws a 4D Gaussian at time t while |t - t_mean| < half
        (the temporal marginal above 0.05); a window between two frame times
        is drawn by no training view and no test view of the sequence. All
        False without bound frame times or for a 3D model.
        """
        frames = getattr(self, "rig_guard_frames", None)
        between = torch.zeros_like(alive)
        if frames is None or self.gaussian_dim != 4:
            return between
        count = self._xyz.shape[0]
        for begin in range(0, count, self.RIG_GUARD_CHUNK):
            rows = slice(begin, min(begin + self.RIG_GUARD_CHUNK, count))
            t_mean = self._t.detach()[rows, 0]
            if self.rot_4d:
                L = build_scaling_rotation_4d(
                    self.get_scaling_xyzt.detach()[rows],
                    self._rotation.detach()[rows], self._rotation_r.detach()[rows])
                cov_t = (L[:, 3, :] ** 2).sum(-1)
            else:
                cov_t = self.get_cov_t().detach()[rows, 0]
            half = self.RIG_GUARD_ALIVE_SIGMAS * cov_t.clamp_min(0.0).sqrt()
            first = torch.searchsorted(frames, (t_mean - half).contiguous(), right=True)
            drawn = (first < frames.numel()) \
                & (frames[first.clamp(max=frames.numel() - 1)] < t_mean + half)
            between[rows] = alive[rows] & ~drawn
        return between

    @staticmethod
    def rig_guard_rules(closest, path, radius, drift, reach):
        """The two rules as masks over the scan (a Gaussian caught by both is 'near')."""
        near = closest < radius if radius > 0.0 else torch.zeros_like(closest, dtype=torch.bool)
        sweep = ((path > drift) & (closest < reach) & ~near if drift > 0.0
                 else torch.zeros_like(near))
        return near, sweep

    def _rig_guard_owners(self, nearest, mask, top=None):
        """(label, count) of every camera that is the nearest one of a masked Gaussian, largest first."""
        counts = torch.bincount(
            nearest[mask], minlength=self.rig_guard_centers.shape[0]).tolist()
        ranked = sorted(((n, i) for i, n in enumerate(counts) if n > 0), reverse=True)
        return [(self.rig_guard_labels[i], n) for n, i in ranked[:top]]

    @torch.no_grad()
    def _rig_guard_in_view(self, nearest, mask):
        """How many masked Gaussians lie inside the image of the camera they are nearest to.

        Judged on the canonical mean (depth beyond the near plane, inside the
        frustum of a camera whose principal point is the image centre). None
        when no views were bound.
        """
        views = getattr(self, "rig_guard_views", None)
        if views is None:
            return None
        rows = mask.nonzero(as_tuple=True)[0]
        if rows.numel() == 0:
            return 0
        world_view, tan_half = views
        owner = nearest[rows]
        matrix = world_view[owner]
        local = torch.einsum("ni,nij->nj", self._xyz.detach()[rows], matrix[:, :3, :3]) + matrix[:, 3, :3]
        depth = local[:, 2]
        inside = ((depth > self.RIG_GUARD_NEAR_PLANE)
                  & (local[:, 0].abs() < tan_half[owner, 0] * depth)
                  & (local[:, 1].abs() < tan_half[owner, 1] * depth))
        return int(inside.sum().item())

    @torch.no_grad()
    def rig_guard_census(self, radius, drift, reach):
        """Counts for the log at these thresholds (nothing is changed).

        'shell' is [radius, RIG_GUARD_SHELL x radius). The *_in_view entries
        are None when no views were bound.
        """
        closest, nearest, path, alive = self.rig_guard_scan()
        near, sweep = self.rig_guard_rules(closest, path, radius, drift, reach)
        shell = (closest >= radius) & (closest < self.RIG_GUARD_SHELL * radius)
        opacity = self.get_opacity.detach()[:, 0]
        return {
            "near": int(near.sum().item()),
            "near_opacity": float(opacity[near].sum().item()),
            "near_owners": self._rig_guard_owners(nearest, near),
            "near_in_view": self._rig_guard_in_view(nearest, near),
            "sweep": int(sweep.sum().item()),
            "shell": int(shell.sum().item()),
            "shell_opacity": float(opacity[shell].sum().item()),
            "shell_owners": self._rig_guard_owners(nearest, shell),
            "shell_in_view": self._rig_guard_in_view(nearest, shell),
            "outside": int((~alive).sum().item()),
            # None unless frame times were bound (--rig_guard_undrawn)
            "between": (int(self.rig_guard_between_frames(alive).sum().item())
                        if getattr(self, "rig_guard_frames", None) is not None else None),
            "points": int(alive.shape[0]),
        }

    @torch.no_grad()
    def rig_guard_prune(self):
        """Remove what the rig guard forbids.

        Returns (keep_mask, removed): the pre-prune keep mask and what was
        removed ({"near", "sweep", "outside", "between", "opacity",
        "near_in_view", "owners"}; opacity and owners of the near and sweep
        Gaussians, near_in_view None without views), or (None, None) when
        nothing was removed; the model and both optimizers are then untouched.
        """
        radius = float(getattr(self, "rig_guard_radius", 0.0))
        drift = float(getattr(self, "rig_guard_drift", 0.0))
        undrawn_on = bool(getattr(self, "rig_guard_undrawn", False))
        if radius <= 0.0 and drift <= 0.0 and not undrawn_on:
            return None, None
        closest, nearest, path, alive = self.rig_guard_scan()
        near, sweep = self.rig_guard_rules(
            closest, path, radius, drift, float(self.rig_guard_reach))
        # Disjoint from near and sweep: the scan gives a Gaussian outside the
        # sequence an infinite distance and an empty path; one between two
        # frame times is never drawn, whatever the rules say about its path.
        outside = ~alive if undrawn_on else torch.zeros_like(near)
        between = self.rig_guard_between_frames(alive) if undrawn_on else torch.zeros_like(near)
        rig_mask = (near | sweep) & ~between
        prune_mask = rig_mask | outside | between
        count = int(prune_mask.sum().item())
        if count == 0 or count == prune_mask.shape[0]:
            return None, None
        removed = {
            "near": int(near.sum().item()),
            "sweep": int(sweep.sum().item()),
            "outside": int(outside.sum().item()),
            "between": int(between.sum().item()),
            "opacity": float(self.get_opacity.detach()[:, 0][rig_mask].sum().item()),
            "near_in_view": self._rig_guard_in_view(nearest, near),
            "owners": self._rig_guard_owners(nearest, rig_mask),
        }
        self.prune_points(prune_mask)
        if getattr(self, "filter_3D", None) is not None:
            self.filter_3D = None      # per-Gaussian Mip filter, rebuilt on the next render
        torch.cuda.empty_cache()       # as the other prunes do: the old parameter blocks are free now
        return ~prune_mask, removed
