"""Contract tests for the rig guard (needs CUDA): GaussianModel.rig_guard_scan / rig_guard_rules / rig_guard_prune.

1. The closed-form visible path of a Gaussian centre (closest approach to a training camera, the camera it belongs
   to, path length, outside-the-sequence flag) agrees with a brute-force walk over the sequence that uses the
   model's own time-slicing functions (get_marginal_t, get_current_covariance_and_mean_offset), on random 4D
   Gaussians, for the whole sequence and for a sub-range, in one chunk and in several.
2. The two rules remove exactly the hand-placed offenders: a static Gaussian next to a camera, one that reaches a
   camera while it is visible (near), one that crosses fast within reach of a camera (sweep); and keep a far static
   one, a fast one that is visible only far from the cameras, a fast one that crosses out of reach, and one at a
   camera whose temporal window lies outside the sequence.
3. A prune keeps values, pending gradients and both Adam moments row-aligned in every optimizer group (both
   optimizers of the FastGS backbone).
4. With both rules off, or nothing to remove, the model and the optimizers are untouched.
5. The statistics: every owner camera is listed with its total, and the in-view count takes exactly the near (or
   shell) Gaussians inside the image of the camera they are nearest to (beyond the near plane, inside the frustum),
   for axis-aligned and rotated cameras; a prune does not count its sweepers.
6. train.rig_cloud_start is the 0.1% quantile of the distance to the NEAREST camera (below 1500 points the nearest
   point decides, at 1500 the second), and train.rig_cameras gives the same cameras, labels and indices whatever
   order the views come in, also for names that do not end in the frame number.
Run: python tests/test_rig_guard.py
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from flash4dgs.model.gaussian_model import GaussianModel
from flash4dgs.utils.graphics_utils import BasicPointCloud


class _Opt:
    percent_dense = 0.01
    position_lr_init = 0.00016
    position_lr_final = 0.0000016
    position_lr_delay_mult = 0.01
    position_lr_max_steps = 30_000
    feature_lr = 0.0025
    lowfeature_lr = 0.0025
    highfeature_lr = 0.005
    opacity_lr = 0.025
    scaling_lr = 0.005
    rotation_lr = 0.001
    exposure_lr_init = 0.01
    exposure_lr_final = 0.001
    exposure_lr_delay_steps = 0
    exposure_lr_delay_mult = 0.0
    iterations = 30_000
    position_t_lr_init = -1.0
    optimizer_type = "default"
    backbone = "fastgs"
    fastgs_unstride_sh = True
    fastgs_unstride_geometry = True
    mult = 0.5


class _Cam:
    image_name = "cam00_0000"


def make_model(n, seed=0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = GaussianModel(3, gaussian_dim=4, time_duration=(0.0, 1.0), rot_4d=True, sh_degree_t=2)
    pts = np.random.rand(n, 3).astype(np.float64) * 2 - 1
    pcd = BasicPointCloud(points=pts, colors=np.random.rand(n, 3), normals=np.zeros((n, 3)))
    model.create_from_pcd(pcd, [_Cam()], 1.0)
    model.training_setup(_Opt())
    return model


@torch.no_grad()
def brute_force(model, centers, first=0.0, last=1.0, steps=4001):
    """Walk the sequence with the model's own slicing: where is each centre while the kernel would draw it?"""
    n = model.get_xyz.shape[0]
    closest = torch.full((n,), float("inf"), device="cuda")
    owner = torch.zeros(n, dtype=torch.long, device="cuda")
    start = torch.full((n, 3), float("nan"), device="cuda")
    end = torch.full((n, 3), float("nan"), device="cuda")
    drawn = torch.zeros(n, dtype=torch.bool, device="cuda")
    for t in torch.linspace(first, last, steps).tolist():
        alive = model.get_marginal_t(t)[:, 0] > 0.05
        _, offset = model.get_current_covariance_and_mean_offset(1.0, t)
        pos = model.get_xyz + offset
        dist, idx = torch.cdist(pos, centers).min(dim=1)
        better = alive & (dist < closest)
        closest = torch.where(better, dist, closest)
        owner[better] = idx[better]
        new = alive & ~drawn
        start[new] = pos[new]
        end[alive] = pos[alive]
        drawn |= alive
    path = (end - start).norm(dim=-1)
    path[~drawn] = 0.0
    return closest, owner, path, drawn


def test_scan_matches_brute_force():
    n = 4096
    model = make_model(n, seed=1)
    with torch.no_grad():
        model._t.copy_(torch.rand(n, 1, device="cuda") * 1.6 - 0.3)
        model._scaling.copy_(torch.log(10 ** (torch.rand(n, 3, device="cuda") * 3 - 3)))       # 1e-3 .. 1
        model._scaling_t.copy_(torch.log(10 ** (torch.rand(n, 1, device="cuda") * 4.5 - 3)))   # 1e-3 .. 30
        model._rotation.copy_(torch.randn(n, 4, device="cuda"))
        model._rotation_r.copy_(torch.randn(n, 4, device="cuda"))
        ident = torch.tensor([1.0, 0.0, 0.0, 0.0], device="cuda")
        model._rotation[:512] = ident          # 512 Gaussians that do not move: the owner is then unambiguous
        model._rotation_r[:512] = ident
    centers = torch.randn(6, 3, device="cuda") * 1.5
    steps = 4001
    for first, last in ((0.0, 1.0), (0.25, 0.8)):
        model.set_rig_guard(centers, 0.5, 2.0, 3.0, (first, last))
        closest, nearest, path, alive = model.rig_guard_scan()
        saved = model.RIG_GUARD_CHUNK
        try:                                    # the same scan in five chunks
            GaussianModel.RIG_GUARD_CHUNK = 1000
            chunked = model.rig_guard_scan()
        finally:
            GaussianModel.RIG_GUARD_CHUNK = saved
        # batched matmul is not bit-identical across batch sizes, so compare to float precision
        c_closest, c_nearest, c_path, c_alive = chunked
        assert torch.equal(alive, c_alive), "the scan depends on its chunk size (alive)"
        finite = torch.isfinite(closest)
        assert torch.allclose(closest[finite], c_closest[finite], rtol=1e-4, atol=1e-5), "chunk size (closest)"
        assert torch.allclose(path, c_path, rtol=1e-4, atol=1e-5), "chunk size (path)"
        assert (nearest == c_nearest).float().mean().item() > 0.999, "chunk size (owner)"
        b_closest, b_owner, b_path, b_drawn = brute_force(model, centers, first, last, steps)

        _, per_time = model.get_current_covariance_and_mean_offset(1.0, 1.0)   # offset at t = 1: v (1 - t_mean)
        lever = (1.0 - model.get_t[:, 0]).abs()
        speed = per_time.norm(dim=-1) / lever.clamp_min(1e-6)
        speed = torch.where(lever < 1e-3, torch.full_like(speed, float("nan")), speed).detach()
        dt = (last - first) / (steps - 1)
        # the walk samples a subset of the visible interval: it can only see the path shorter and farther
        slack = 2.5 * dt * speed + 1e-4 * (1.0 + closest.clamp_max(1e3))
        both = alive & b_drawn & torch.isfinite(speed)
        assert both.sum() > 0.4 * n, int(both.sum())
        assert (b_closest[both] + 1e-4 * (1 + b_closest[both]) >= closest[both]).all(), "not the minimum"
        assert (b_closest[both] - closest[both] <= slack[both]).all(), \
            float((b_closest[both] - closest[both] - slack[both]).max())
        assert (b_path[both] <= path[both] + 1e-4 * (1 + path[both])).all(), "walk longer than the closed form"
        assert (path[both] - b_path[both] <= slack[both]).all(), float((path[both] - b_path[both] - slack[both]).max())
        # a Gaussian the walk never draws is either outside the sequence, or visible for less than one step
        half = model.RIG_GUARD_ALIVE_SIGMAS * model.get_cov_t()[:, 0].sqrt()
        only_closed = alive & ~b_drawn
        assert (half[only_closed] <= dt).all(), "visible to the closed form, never to the walk"
        assert not (b_drawn & ~alive).any(), "drawn by the walk, outside the sequence for the closed form"
        assert torch.isinf(closest[~alive]).all() and (path[~alive] == 0).all()
        # owner camera: exact for the Gaussians that do not move, and equal to the walk's wherever the two
        # nearest cameras are clearly apart (the walk's minimum sits within the slack of the true one)
        still = both.clone()
        still[512:] = False
        assert still.sum() > 100, int(still.sum())
        assert (path[still] < 1e-6).all()
        assert torch.equal(torch.cdist(model.get_xyz[still], centers).argmin(dim=1), nearest[still])
        assert len(set(nearest[still].tolist())) > 1, "all static owners are one camera: the check is vacuous"
        agree = (nearest[both] == b_owner[both]).float().mean().item()
        assert agree > 0.97, agree
        print(f"scan == brute force OK on [{first}, {last}] ({int(both.sum())} drawn, {int((~alive).sum())} outside, "
              f"owners agree {agree:.3f}, max speed {float(speed[both].max()):.1f})")
    assert abs(GaussianModel.RIG_GUARD_ALIVE_SIGMAS - 2.4477) < 1e-4


def hand_model():
    """Seven Gaussians around the camera at the origin; the other camera (index 0) is far away."""
    model = make_model(7, seed=3)
    tilted_l = torch.tensor([0.9, 0.1, 0.3, -0.2], device="cuda")
    tilted_r = torch.tensor([0.5, -0.4, 0.2, 0.6], device="cuda")
    ident = torch.tensor([1.0, 0.0, 0.0, 0.0], device="cuda")
    with torch.no_grad():
        model._rotation.copy_(torch.stack([ident, ident, tilted_l, tilted_l, tilted_l, ident, tilted_l]))
        model._rotation_r.copy_(torch.stack([ident, ident, tilted_r, tilted_r, tilted_r, ident, tilted_r]))
        long_lived = torch.tensor([0.01, 0.01, 0.01, 1.0], device="cuda").log()
        short_lived = long_lived + math.log(0.01)
        scales = torch.stack([long_lived, long_lived, long_lived, short_lived, long_lived, short_lived, long_lived])
        model._scaling.copy_(scales[:, :3])
        model._scaling_t.copy_(scales[:, 3:])
        model._t.fill_(0.5)
        model._t[5] = 5.0                       # far outside the sequence and short lived
        model._xyz.zero_()
    _, at_one = model.get_current_covariance_and_mean_offset(1.0, 1.0)
    velocity = (at_one[2] / 0.5).detach()       # centre displacement per unit time of the tilted rotor
    speed = float(velocity.norm())
    assert 0.5 < speed < 4.5, f"pick other test rotors: speed {speed}"
    across = torch.linalg.cross(velocity, torch.tensor([1.0, 0.0, 0.0], device="cuda"))
    across = across / across.norm()
    with torch.no_grad():
        model._xyz[0] = torch.tensor([0.02 * speed, 0.0, 0.0])       # static, next to the camera
        model._xyz[1] = torch.tensor([0.0, 0.0, 30.0])               # static, far
        model._xyz[2] = -0.5 * velocity                               # reaches the camera at t = 1
        model._xyz[3] = -0.5 * velocity                               # same line, visible only around t = 0.5
        model._xyz[4] = torch.tensor([0.0, 50.0, 0.0])               # crosses far from every camera
        model._xyz[5] = torch.zeros(3)                                # at the camera, outside the sequence
        model._xyz[6] = -0.5 * velocity + 0.4 * speed * across        # crosses, passing the camera at 0.4 speed
    centers = torch.tensor([[500.0, 0.0, 0.0], [0.0, 0.0, 0.0]], device="cuda")
    return model, centers, speed


def test_rules_on_hand_placed_gaussians():
    model, centers, speed = hand_model()
    radius, drift, reach = 0.25 * speed, 0.75 * speed, 0.6 * speed
    model.set_rig_guard(centers, radius, drift, reach, (0.0, 1.0), labels=["cam00", "cam01"])
    closest, nearest, path, alive = model.rig_guard_scan()
    near, sweep = model.rig_guard_rules(closest, path, radius, drift, reach)
    assert alive.tolist() == [True, True, True, True, True, False, True], alive.tolist()
    assert near.tolist() == [True, False, True, False, False, False, False], closest.tolist()
    assert sweep.tolist() == [False, False, False, False, False, False, True], (path.tolist(), closest.tolist())
    assert (path > drift).tolist() == [False, False, True, False, True, False, True], path.tolist()
    assert abs(float(path[2]) - speed) < 1e-3 * speed and float(closest[2]) < 1e-3 * speed
    assert abs(float(closest[6]) - 0.4 * speed) < 1e-3 * speed and abs(float(path[6]) - speed) < 1e-3 * speed
    assert nearest[[0, 2, 6]].tolist() == [1, 1, 1], nearest.tolist()
    census = model.rig_guard_census(radius, drift, reach)
    assert (census["near"], census["sweep"], census["outside"], census["points"]) == (2, 1, 1, 7), census
    assert census["near_owners"] == [("cam01", 2)], census["near_owners"]
    assert census["shell"] == 0, census                 # nothing between radius and 1.25 radius

    tags = torch.arange(7, dtype=torch.float32, device="cuda")
    with torch.no_grad():
        model._features_dc[:, 0, 0] = tags
    keep, removed = model.rig_guard_prune()
    assert keep.tolist() == [False, True, False, True, True, True, False], keep.tolist()
    assert (removed["near"], removed["sweep"]) == (2, 1), removed
    assert removed["owners"] == [("cam01", 3)], removed
    assert abs(removed["opacity"] - 0.3) < 1e-4, removed          # three Gaussians at the initial opacity 0.1
    assert model._features_dc[:, 0, 0].tolist() == [1.0, 3.0, 4.0, 5.0]
    assert model.rig_guard_prune() == (None, None)                 # nothing left to remove

    # each rule alone; a sweeper inside the radius counts as a sweep when the near rule is off
    for use_radius, use_drift, expect in ((radius, 0.0, [1.0, 3.0, 4.0, 5.0, 6.0]),
                                          (0.0, drift, [0.0, 1.0, 3.0, 4.0, 5.0])):
        model, centers, _ = hand_model()
        with torch.no_grad():
            model._features_dc[:, 0, 0] = tags
        model.set_rig_guard(centers, use_radius, use_drift, reach, (0.0, 1.0))
        model.rig_guard_prune()
        assert model._features_dc[:, 0, 0].tolist() == expect, (use_radius, use_drift)
    # a wider reach takes the far crosser too
    model, centers, speed = hand_model()
    model.set_rig_guard(centers, radius, drift, 60.0, (0.0, 1.0))
    closest, _, path, _ = model.rig_guard_scan()
    assert model.rig_guard_rules(closest, path, radius, drift, 60.0)[1].tolist() == \
        [False, False, False, False, True, False, True]
    # a sequence that ends before the fast Gaussian arrives, and one that starts late: the path is clipped
    model.set_rig_guard(centers, radius, 0.0, reach, (0.0, 0.6))
    closest, _, path, _ = model.rig_guard_scan()
    assert abs(float(closest[2]) - 0.4 * speed) < 1e-3 * speed and abs(float(path[2]) - 0.6 * speed) < 1e-3 * speed
    model.set_rig_guard(centers, radius, 0.0, reach, (0.4, 1.0))
    closest, _, path, _ = model.rig_guard_scan()
    assert float(closest[2]) < 1e-3 * speed and abs(float(path[2]) - 0.6 * speed) < 1e-3 * speed
    print("hand-placed rules OK")


def test_prune_keeps_optimizer_rows_aligned():
    n = 64
    model = make_model(n, seed=5)
    assert model.shoptimizer is not None, "FastGS backbone expected: two optimizers"
    rows = torch.arange(n, dtype=torch.float32, device="cuda")

    def stamp(tensor, offset):
        return (rows + offset).reshape(n, *([1] * (tensor.dim() - 1))).expand_as(tensor).clone()

    groups = [(opt, group) for opt in model._all_optimizers() for group in opt.param_groups]
    assert {g["name"] for _, g in groups} >= {"xyz", "f_dc", "f_rest", "opacity", "scaling", "rotation",
                                             "t", "scaling_t", "rotation_r"}
    for opt, group in groups:                       # one real step, so every group has Adam state
        group["params"][0].grad = torch.zeros_like(group["params"][0])
    for opt in model._all_optimizers():
        opt.step()
    for opt, group in groups:
        param = group["params"][0]
        state = opt.state[param]
        with torch.no_grad():
            param.copy_(stamp(param, 0.0) if group["name"] != "xyz" else param)
        param.grad = stamp(param, 1000.0)
        state["exp_avg"] = stamp(param, 2000.0)
        state["exp_avg_sq"] = stamp(param, 3000.0)
    model.xyz_gradient_accum = stamp(model.xyz_gradient_accum, 4000.0)
    model.denom = stamp(model.denom, 5000.0)
    model.max_radii2D = rows + 6000.0
    with torch.no_grad():                           # static Gaussians; rows 3, 10, 11, 40 sit at the camera
        model._xyz.copy_(torch.rand(n, 3, device="cuda") + 5.0)
        model._rotation.copy_(torch.tensor([1.0, 0, 0, 0], device="cuda").expand(n, 4))
        model._rotation_r.copy_(torch.tensor([1.0, 0, 0, 0], device="cuda").expand(n, 4))
        model._scaling.fill_(math.log(0.01))
        model._scaling_t.fill_(0.0)
        model._t.fill_(0.5)
        offenders = torch.tensor([3, 10, 11, 40], device="cuda")
        model._xyz[offenders] = torch.rand(4, 3, device="cuda") * 0.01
    xyz_before = model._xyz.detach().clone()
    model.set_rig_guard(torch.zeros(1, 3), 0.5, 0.0, 1.0, (0.0, 1.0))
    keep, removed = model.rig_guard_prune()
    assert (removed["near"], removed["sweep"]) == (4, 0) and int(keep.sum()) == n - 4
    kept = rows[keep]
    assert torch.equal(model._xyz.detach(), xyz_before[keep])
    for opt in model._all_optimizers():
        for group in opt.param_groups:
            param = group["params"][0]
            state = opt.state[param]
            first = lambda t: t.reshape(t.shape[0], -1)[:, 0]
            assert param.shape[0] == n - 4, group["name"]
            if group["name"] in ("f_dc", "f_rest", "opacity"):      # the geometry groups were overwritten above
                assert torch.equal(first(param.detach()), kept), group["name"]
            assert torch.equal(first(param.grad), kept + 1000.0), group["name"]
            assert torch.equal(first(state["exp_avg"]), kept + 2000.0), group["name"]
            assert torch.equal(first(state["exp_avg_sq"]), kept + 3000.0), group["name"]
            assert float(state["step"]) == 1.0, group["name"]
    assert torch.equal(model.xyz_gradient_accum[:, 0], kept + 4000.0)
    assert torch.equal(model.denom[:, 0], kept + 5000.0)
    assert torch.equal(model.max_radii2D, kept + 6000.0)
    for name in ("_features_dc", "_features_rest", "_opacity", "_scaling", "_rotation", "_t", "_scaling_t",
                 "_rotation_r", "t_gradient_accum", "xyz_gradient_accum_abs"):
        assert getattr(model, name).shape[0] == n - 4, name
    print("prune keeps optimizer rows aligned OK")


def test_noop_leaves_model_untouched():
    model = make_model(32, seed=7)
    params = [g["params"][0] for opt in model._all_optimizers() for g in opt.param_groups]
    assert model.rig_guard_prune() == (None, None)                 # guard never bound
    model.set_rig_guard(torch.full((2, 3), 100.0), 0.0, 0.0, 1.0)
    assert model.rig_guard_prune() == (None, None)                 # both rules off
    model.set_rig_guard(torch.full((2, 3), 100.0), 1.0, 1e6, 1e6)
    assert model.rig_guard_prune() == (None, None)                 # nothing inside either rule
    model.set_rig_guard(model.get_xyz.detach().mean(0, keepdim=True), 1e6, 0.0, 1.0)
    assert model.rig_guard_prune() == (None, None)                 # a rule that would remove everything is refused
    with torch.no_grad():                                          # non-finite rows are never selected
        model._xyz[0] = float("nan")
        model._scaling_t[1] = float("inf")
    model.set_rig_guard(torch.full((2, 3), 100.0), 1.0, 1e6, 1e6)
    assert model.rig_guard_prune() == (None, None)
    after = [g["params"][0] for opt in model._all_optimizers() for g in opt.param_groups]
    assert all(a is b for a, b in zip(params, after)), "a no-op prune replaced a Parameter"
    print("no-op cases OK")


def static_model(positions):
    """Gaussians that do not move and are visible over the whole sequence, at the given positions."""
    n = len(positions)
    model = make_model(n, seed=11)
    with torch.no_grad():
        model._xyz.copy_(torch.tensor(positions, dtype=torch.float32, device="cuda"))
        model._rotation.copy_(torch.tensor([1.0, 0, 0, 0], device="cuda").expand(n, 4))
        model._rotation_r.copy_(torch.tensor([1.0, 0, 0, 0], device="cuda").expand(n, 4))
        model._scaling.fill_(math.log(0.01))
        model._scaling_t.fill_(0.0)
        model._t.fill_(0.5)
    return model


def view_at(center):
    """World-to-view matrix (row-vector convention) of a camera at ``center`` looking along +z."""
    matrix = torch.eye(4)
    matrix[3, :3] = -torch.tensor(center, dtype=torch.float32)
    return matrix


def test_statistics():
    centers = [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]]
    views = (torch.stack([view_at(c) for c in centers]), torch.tensor([[0.5, 0.5], [0.5, 0.25]]))
    positions = [
        [0.0, 0.0, 1.0],        # 0 near camA, inside its image
        [0.9, 0.0, 0.5],        # 1 near camA, beside its image (|x| > 0.5 z)
        [0.0, 0.0, -1.0],       # 2 near camA, behind it
        [10.0, 0.1, 1.0],       # 3 near camB, inside its image (|y| < 0.25 z)
        [10.0, 0.0, 0.1],       # 4 near camB, in front of the near plane
        [10.0, 0.4, 1.0],       # 5 near camB, above its image (|y| > 0.25 z)
        [0.0, 0.0, 30.0],       # 6 far from both
        [0.0, 0.0, 1.7],        # 7 in the shell of camA, inside its image
        [10.0, 1.6, 0.0],       # 8 in the shell of camB, outside its image
    ]
    radius = 1.5
    model = static_model(positions)
    model.set_rig_guard(torch.tensor(centers), radius, 0.0, 1.0, (0.0, 1.0), labels=["camA", "camB"], views=views)
    census = model.rig_guard_census(radius, 1e9, 1.0)
    assert (census["near"], census["near_in_view"]) == (6, 2), census
    assert census["near_owners"] == [("camB", 3), ("camA", 3)] or census["near_owners"] == [("camA", 3), ("camB", 3)]
    assert (census["shell"], census["shell_in_view"]) == (2, 1), census
    assert sorted(census["shell_owners"]) == [("camA", 1), ("camB", 1)], census
    keep, removed = model.rig_guard_prune()
    assert keep.tolist() == [False] * 6 + [True] * 3, keep.tolist()
    assert (removed["near"], removed["sweep"], removed["near_in_view"]) == (6, 0, 2), removed
    assert sorted(removed["owners"]) == [("camA", 3), ("camB", 3)], removed

    model = static_model(positions)                               # without views the counts are None, not zero
    model.set_rig_guard(torch.tensor(centers), radius, 0.0, 1.0, (0.0, 1.0))
    census = model.rig_guard_census(radius, 1e9, 1.0)
    assert census["near_in_view"] is None and census["shell_in_view"] is None and census["near"] == 6
    assert model.rig_guard_prune()[1]["near_in_view"] is None
    try:
        model.set_rig_guard(torch.tensor(centers), radius, 0.0, 1.0, views=(views[0][:1], views[1][:1]))
        raise AssertionError("views for another number of cameras were accepted")
    except ValueError:
        pass

    many = [[100.0 * i, 0.0, 0.0] for i in range(6)]              # more owners than a short list would show
    model = static_model([[c[0], 0.0, 0.5] for c in many] + [[c[0], 0.0, 0.6] for c in many[:2]]
                         + [[0.0, 0.0, 50.0]])                    # one survivor: a prune of everything is refused
    model.set_rig_guard(torch.tensor(many), radius, 0.0, 1.0, (0.0, 1.0))
    owners = model.rig_guard_prune()[1]["owners"]
    assert len(owners) == 6 and sum(n for _, n in owners) == 8 and owners[0][1] == 2 and owners[-1][1] == 1, owners

    # a rotated camera, its matrix built the way flash4dgs/data/cameras.py builds Camera.world_view_transform; points placed
    # in camera coordinates, so what lies inside the image is known by construction
    from flash4dgs.utils.graphics_utils import getWorld2View2
    axis = np.array([0.3, -0.5, 0.8]) / np.linalg.norm([0.3, -0.5, 0.8])
    cross = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    rotation = np.eye(3) + math.sin(1.1) * cross + (1 - math.cos(1.1)) * (cross @ cross)    # camera to world
    origin = np.array([2.0, -1.0, 0.5])
    rotated = torch.tensor(getWorld2View2(rotation, -rotation.T @ origin), dtype=torch.float32).transpose(0, 1)
    in_camera = [([0.0, 0.0, 1.0], True), ([0.4, 0.0, 1.0], True), ([0.6, 0.0, 1.0], False),
                 ([0.0, 0.2, 1.0], True), ([0.0, 0.3, 1.0], False), ([0.0, 0.0, -1.0], False),
                 ([0.0, 0.0, 0.1], False), ([0.0, 0.0, 0.25], True), ([-0.45, -0.2, 1.0], True),
                 ([0.3, 0.1, 0.5], False), ([0.2, 0.1, 0.5], True), ([-0.6, 0.0, 1.0], False),
                 ([0.0, -0.3, 1.0], False)]
    far = [50.0, 0.0, 0.0]
    model = static_model([(origin + rotation @ np.asarray(p)).tolist() for p, _ in in_camera] + [[0.0, 0.0, 40.0]])
    model.set_rig_guard(torch.tensor([origin.tolist(), far]), radius, 0.0, 1.0, (0.0, 1.0), labels=["rot", "far"],
                        views=(torch.stack([rotated, view_at(far)]), torch.tensor([[0.5, 0.25], [0.5, 0.5]])))
    expected = sum(inside for _, inside in in_camera)
    census = model.rig_guard_census(radius, 1e9, 1.0)
    assert (census["near"], census["near_in_view"]) == (len(in_camera), expected), census
    assert model.rig_guard_prune()[1]["near_in_view"] == expected

    # a prune counts the near Gaussians in view, not the sweepers: camera 1 of the hand-placed model looks straight
    # at the sweeper's canonical mean
    model, centers, speed = hand_model()
    near_r, drift, reach = 0.25 * speed, 0.75 * speed, 0.6 * speed
    target = model.get_xyz.detach()[6].cpu().double().numpy()
    forward = target / np.linalg.norm(target)
    helper = np.array([1.0, 0.0, 0.0]) if abs(forward[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    side = np.cross(helper, forward)
    side /= np.linalg.norm(side)
    looking_rotation = np.stack([side, np.cross(forward, side), forward], axis=1)            # camera to world
    looking = torch.tensor(getWorld2View2(looking_rotation, np.zeros(3)), dtype=torch.float32).transpose(0, 1)
    model.set_rig_guard(centers, near_r, drift, reach, (0.0, 1.0), labels=["cam00", "cam01"],
                        views=(torch.stack([view_at([500.0, 0.0, 0.0]), looking]), torch.tensor([[0.5, 0.5]] * 2)))
    local = model.get_xyz.detach().cpu().double().numpy() @ looking_rotation                  # camera-1 coordinates
    inside = ((local[:, 2] > 0.2) & (np.abs(local[:, 0]) < 0.5 * local[:, 2])
              & (np.abs(local[:, 1]) < 0.5 * local[:, 2]))
    assert inside[6], "the sweeper must lie inside camera 1's image for this check"
    near_in = int(inside[[0, 2]].sum())
    assert model.rig_guard_census(near_r, drift, reach)["near_in_view"] == near_in
    removed = model.rig_guard_prune()[1]
    assert (removed["near"], removed["sweep"], removed["near_in_view"]) == (2, 1, near_in), (removed, inside.tolist())
    print("owner totals and in-view counts OK")


class _RigCam:
    def __init__(self, name, center, time):
        self.image_name = name
        self.time = time
        self.R = np.eye(3)
        self.T = -np.asarray(center, dtype=np.float64)            # identity rotation: T = -centre
        self.camera_center = torch.tensor(center, dtype=torch.float32)
        self.world_view_transform = view_at(center)
        self.FoVx, self.FoVy = 2.0 * math.atan(0.5), 2.0 * math.atan(0.25)


class _RigScene:
    def __init__(self, cams):
        self.cams = cams

    def getTrainCameras(self):
        return self.cams


def test_cloud_start_and_cameras():
    from flash4dgs.training.rig import rig_cameras, rig_cloud_start
    torch.manual_seed(13)
    centers = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], device="cuda")

    def cloud(n):           # n points 3 units from camera 0, a stray 0.05 from camera 0 and one 0.06 from camera 1
        direction = torch.nn.functional.normalize(torch.randn(n, 3, device="cuda"), dim=-1)
        direction[:, 0] = -direction[:, 0].abs()                   # away from camera 1
        return torch.cat([3.0 * direction, torch.tensor([[0.0, 0.05, 0.0], [1.0, 0.06, 0.0]], device="cuda")])

    assert abs(rig_cloud_start(cloud(2998), centers) - 3.0) < 1e-4          # 3000 points, k = 3: no stray decides
    assert abs(rig_cloud_start(cloud(1498), centers) - 0.06) < 1e-5         # 1500 points, k = 2: the second stray
    assert abs(rig_cloud_start(cloud(1497), centers) - 0.05) < 1e-6         # 1499 points, k = 1: the nearest point
    assert abs(rig_cloud_start(cloud(2498), centers) - 0.06) < 1e-5         # 2500 points, k = round(2.5) = 2
    assert abs(rig_cloud_start(cloud(2499), centers) - 3.0) < 1e-4          # 2501 points, k = 3: two strays no longer
    assert abs(rig_cloud_start(cloud(1000), centers) - 0.05) < 1e-6
    assert abs(rig_cloud_start(cloud(1), centers) - 0.05) < 1e-6

    spots = {"cam03": [3.0, 0.0, 0.0], "cam01": [1.0, 0.0, 0.0], "cam02": [2.0, 1.0, 0.0]}
    views = [_RigCam(f"{name}_{frame:04d}", center, frame / 3.0)
             for frame in range(4) for name, center in spots.items()]
    results = []
    for seed in (0, 1, 2):
        order = torch.randperm(len(views), generator=torch.Generator().manual_seed(seed)).tolist()
        shuffled = [views[i] for i in order]
        centres, labels, times, assignment, (world_view, tan_half) = rig_cameras(_RigScene(shuffled))
        assert labels == ["cam01", "cam02", "cam03"], labels
        assert [labels[a] for a in assignment] == [v.image_name[:5] for v in shuffled]
        assert sorted(times) == sorted(v.time for v in views)
        assert world_view.shape == (3, 4, 4) and torch.allclose(world_view[1, 3, :3], -centres[1].cpu())
        assert torch.allclose(tan_half, torch.tensor([[0.5, 0.25]] * 3))
        results.append(centres.cpu())
    assert all(torch.equal(results[0], r) for r in results[1:]), "camera order depends on the view order"
    assert torch.equal(results[0], torch.tensor([spots["cam01"], spots["cam02"], spots["cam03"]]))

    single = [_RigCam(name, center, 0.0) for name, center in spots.items()]       # one image per camera
    assert rig_cameras(_RigScene(single))[1] == ["cam01", "cam02", "cam03"]
    # names that do not identify the cameras by a trailing frame number: c00, c01, c02 in pose order, whatever the
    # view order (with the first view of each camera alone, the labels would carry a frame number and follow it).
    # The first order shows every camera first at a different frame, which a first-view rule cannot survive when
    # the first view keeps its frame number in the label (the frame-first name with a suffix; the "_left" name
    # catches it in every order); the last pattern numbers the views across cameras, so all cameras strip to the
    # same name.
    for pattern in ("{frame:04d}", "{frame:04d}_{name}", "{name}_{frame:04d}_left", "IMG_{index:04d}"):
        views_named = [_RigCam(pattern.format(frame=frame, name=name, index=len(spots) * frame + i), center,
                               frame / 3.0)
                       for frame in range(4) for i, (name, center) in enumerate(spots.items())]
        lead = [len(spots) * (i + 1) + i for i in range(len(spots))]          # camera i first seen at frame i + 1
        orders = [lead + [k for k in range(len(views_named)) if k not in lead]]
        orders += [torch.randperm(len(views_named), generator=torch.Generator().manual_seed(seed)).tolist()
                   for seed in (0, 1, 2, 3)]
        outcomes = []
        for order in orders:
            shuffled = [views_named[i] for i in order]
            centres, labels, _, assignment, _ = rig_cameras(_RigScene(shuffled))
            assert labels == ["c00", "c01", "c02"], (pattern, labels)
            assert all(torch.equal(centres[a].cpu(), v.camera_center) for a, v in zip(assignment, shuffled)), pattern
            outcomes.append(centres.cpu())
        assert all(torch.equal(outcomes[0], o) for o in outcomes[1:]), f"camera order follows the view order ({pattern})"
    print("cloud start and rig cameras OK")


def test_undrawn_matches_the_kernel_criterion():
    """--rig_guard_undrawn: a Gaussian is removed exactly when no frame time draws it (marginal > 0.05 nowhere)."""
    n = 6000
    model = make_model(n, seed=5)
    with torch.no_grad():
        model._t.copy_(torch.rand(n, 1, device="cuda") * 1.4 - 0.2)
        model._scaling.copy_(torch.log(10 ** (torch.rand(n, 3, device="cuda") * 2 - 4)))         # 1e-4 .. 1e-2
        model._scaling_t.copy_(torch.log(10 ** (torch.rand(n, 1, device="cuda") * 3.5 - 4.5)))   # 3e-5 .. 0.1
        model._rotation.copy_(torch.randn(n, 4, device="cuda"))
        model._rotation_r.copy_(torch.randn(n, 4, device="cuda"))
        # half of them with the time axis unrotated, so sigma_t is the time scale itself and many windows are
        # narrower than a frame spacing; the other half rotated, which mixes the spatial scales into sigma_t
        ident = torch.tensor([1.0, 0.0, 0.0, 0.0], device="cuda")
        model._rotation[: n // 2] = ident
        model._rotation_r[: n // 2] = ident
    frames = [k / 299 for k in range(300)]
    drawn = torch.zeros(n, dtype=torch.bool, device="cuda")
    with torch.no_grad():
        for f in frames:
            drawn |= model.get_marginal_t(f)[:, 0] > 0.05
    far = torch.full((2, 3), 100.0)
    model.set_rig_guard(far, 1e-3, 0.0, 1.0, (0.0, 1.0), undrawn=True, frames=frames)
    _, _, _, alive = model.rig_guard_scan()
    between = model.rig_guard_between_frames(alive)
    undrawn = ~alive | between
    # the kernel compares exp(-0.5 d^2 / cov_t) with 0.05, the guard |d| with 2.448 sqrt(cov_t): float boundary only
    disagree = int((undrawn == drawn).sum().item())
    assert disagree <= max(2, n // 2000), f"undrawn disagrees with the kernel criterion on {disagree} Gaussians"
    assert int(between.sum().item()) > 0 and int((~alive).sum().item()) > 0, "fixture lacks both kinds"
    census = model.rig_guard_census(1e-3, 0.0, 1.0)
    assert census["between"] == int(between.sum().item())
    expected = int(undrawn.sum().item())
    keep, removed = model.rig_guard_prune()
    assert keep is not None and removed["outside"] + removed["between"] == expected, removed
    assert model.get_xyz.shape[0] == n - expected
    assert model.rig_guard_prune() == (None, None)                 # nothing undrawn is left
    model.set_rig_guard(far, 1e-3, 0.0, 1.0, (0.0, 1.0))         # flag off: the census has no 'between'
    assert model.rig_guard_census(1e-3, 0.0, 1.0)["between"] is None
    print(f"undrawn: {expected} of {n} removed ({removed['outside']} outside, {removed['between']} between frames), "
          f"{disagree} boundary disagreements with the kernel criterion")


if __name__ == "__main__":
    test_scan_matches_brute_force()
    test_rules_on_hand_placed_gaussians()
    test_prune_keeps_optimizer_rows_aligned()
    test_noop_leaves_model_untouched()
    test_statistics()
    test_cloud_start_and_cameras()
    test_undrawn_matches_the_kernel_criterion()
    print("ALL RIG GUARD TESTS PASSED")
