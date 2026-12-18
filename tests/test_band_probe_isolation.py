"""Regression checks for CSA probe gradient isolation and prune remapping.

The test uses a differentiable fake renderer, so it runs on CPU without a
rasterizer launch while still exercising CsaTrainingDriver.on_iteration's
dense, legacy-packed, and packed-rasterizer control flow.

Usage:
    PYTHONPATH=. python scripts/test_csa_probe_grad_isolation.py
    PYTHONPATH=. python scripts/test_csa_probe_grad_isolation.py --device cuda
"""

import argparse
import io
import os
import random
import sys
from types import SimpleNamespace

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import gaussian_renderer
from scene.appearance_allocator import CsaTrainingDriver
from scene.band_probe import PackShProbe
from utils.fourdsh import rest_coeff_count


def _options():
    return SimpleNamespace(
        csa_allocator="exchange",
        csa_score="render",
        csa_probe_stat="mean",
        csa_probe_batch="streaming",
        csa_probe_coherence_min=0.0,
        csa_objective="train",
        csa_pareto_gate="relative",
        csa_pareto_gain=5.0e-4,
        csa_pareto_epsilon=1.0e-4,
        lambda_dssim=0.2,
        depth_l1_weight_init=0.0,
        depth_l1_weight_final=0.0,
        csa_lambda_sh=0.0,
        csa_reference_updates=False,
        csa_max_band=2,
        csa_budget_scalars=0,
        csa_budget_frac=1.0,
        csa_sketches=0,
        csa_window_views=99,
        csa_min_views=1,
        csa_shortlist=4,
        csa_demo_pool=4,
        csa_refine_views=1,
        csa_verify_views=1,
        csa_eta_p=1.0,
        csa_probe_ema=0.0,
        csa_tau_rel=0.0,
        csa_clip_radius=0.05,
        csa_tau=0.0,
        csa_margin=0.0,
        csa_cooldown=0,
        csa_round_limit=4,
        csa_probe_every=1,
        csa_start_iter=0,
        csa_patience=0,
    )


class _Camera:
    alpha_mask = None

    def __init__(self, device):
        self.original_image = torch.zeros(3, 2, 2, device=device)


class _Driver(CsaTrainingDriver):
    def __init__(self, opt, gaussians, device):
        self._test_camera = _Camera(device)
        super().__init__(
            opt, gaussians, pipe=SimpleNamespace(), background=torch.zeros(3, device=device),
            model_path=".", device=device.type)

    def _sample_views(self, scene, count, exclude_names=None):
        return [self._test_camera] * count, [self._test_camera.original_image] * count


class _Gaussians:
    def __init__(self, storage, device):
        self.csa_storage = storage
        self.csa_levels = torch.tensor([0, 1, 2], dtype=torch.uint8, device=device)
        self.max_sh_degree = 2
        self.active_sh_degree = 1

        self._xyz = torch.nn.Parameter(torch.randn(3, 3, device=device))
        self._features_dc = torch.nn.Parameter(torch.randn(3, 1, 3, device=device))
        self._features_rest = torch.nn.Parameter(torch.randn(3, 8, 3, device=device))
        self._opacity = torch.nn.Parameter(torch.randn(3, 1, device=device))
        self._exposure = torch.nn.Parameter(torch.randn(1, 3, 4, device=device))
        self._none_grad = torch.nn.Parameter(torch.randn(1, device=device))

        # Persistent packed rows for levels [0, 1, 2]: 0 + 3 + 8.
        self._sh_packed = torch.nn.Parameter(torch.randn(11, 3, device=device))
        self._csa_probe_rest = None
        self._csa_probe_packed = None
        self._csa_probe_levels = None
        self._csa_probe_row_ptr = None
        self._csa_probe_len_old = None

        self.optimizer = torch.optim.SGD(
            [self._xyz, self._features_dc, self._opacity, self._none_grad], lr=0.1)
        sh_param = self._features_rest if storage == "dense" else self._sh_packed
        self.shoptimizer = torch.optim.SGD([sh_param], lr=0.1)
        self.exposure_optimizer = torch.optim.SGD([self._exposure], lr=0.1)

        # Mix populated and None gradients. The probe must preserve both states,
        # including object identity for already-accumulating gradient tensors.
        for i, param in enumerate(self.optimizer_parameters()):
            param.grad = torch.full_like(param, float(i + 1))
        self._none_grad.grad = None

    @property
    def get_xyz(self):
        return self._xyz

    def optimizer_parameters(self):
        params = []
        seen = set()
        for optimizer in (self.optimizer, self.shoptimizer, self.exposure_optimizer):
            for group in optimizer.param_groups:
                for param in group["params"]:
                    if id(param) not in seen:
                        seen.add(id(param))
                        params.append(param)
        return params

    def csa_begin_probe(self):
        self._csa_probe_saved_deg = self.active_sh_degree
        self.active_sh_degree = self.max_sh_degree
        self._csa_probe_rest = torch.zeros(
            3, 8, 3, device=self._xyz.device, requires_grad=True)
        return self._csa_probe_rest

    def csa_end_probe(self):
        self._csa_probe_rest = None
        self.active_sh_degree = self._csa_probe_saved_deg

    def csa_begin_probe_packed(self):
        levels = self.csa_levels.long()
        probe_levels = torch.clamp(levels + 1, max=self.max_sh_degree)
        len_old = (levels + 1) ** 2 - 1
        len_new = (probe_levels + 1) ** 2 - 1
        row_ptr = torch.zeros(4, dtype=torch.long, device=self._xyz.device)
        torch.cumsum(len_new, dim=0, out=row_ptr[1:])
        self._csa_probe_packed = torch.zeros(
            int(row_ptr[-1].item()), 3, device=self._xyz.device, requires_grad=True)
        self._csa_probe_levels = probe_levels.to(torch.int32)
        self._csa_probe_row_ptr = row_ptr
        self._csa_probe_len_old = len_old
        self._csa_probe_saved_deg = self.active_sh_degree
        self.active_sh_degree = self.max_sh_degree
        return self._csa_probe_packed

    def csa_end_probe_packed(self):
        self._csa_probe_packed = None
        self._csa_probe_levels = None
        self._csa_probe_row_ptr = None
        self._csa_probe_len_old = None
        self.active_sh_degree = self._csa_probe_saved_deg


def _snapshot_grads(gaussians):
    out = {}
    for param in gaussians.optimizer_parameters():
        out[id(param)] = (
            param,
            param.grad,
            None if param.grad is None else param.grad.detach().clone(),
        )
    return out


def _assert_grads_unchanged(snapshot):
    for param, grad_object, value in snapshot.values():
        if grad_object is None:
            assert param.grad is None, "probe populated a previously empty optimizer .grad"
        else:
            assert param.grad is grad_object, "probe replaced an existing optimizer .grad"
            assert torch.equal(param.grad, value), "probe changed an existing optimizer .grad"


def _fake_render(camera, gaussians, pipe, background, **kwargs):
    if gaussians.csa_storage == "dense":
        target = gaussians._features_rest
    elif gaussians._csa_probe_packed is not None:
        target = gaussians._csa_probe_packed
    else:
        target = gaussians._csa_probe_rest

    # Make the loss depend on every optimizer parameter. backward() would
    # therefore populate/accumulate all of their .grad fields; autograd.grad
    # restricted to target must leave every one untouched.
    value = target.sum()
    for i, param in enumerate(gaussians.optimizer_parameters()):
        value = value + (0.01 * (i + 1)) * param.sum()
    image = value.reshape(1, 1, 1).expand(3, 2, 2)
    return {"render": image, "radii": torch.ones(3, device=value.device)}


def _run_path(label, storage, packed_rasterizer, device):
    gaussians = _Gaussians(storage, device)
    driver = _Driver(_options(), gaussians, device)
    before = _snapshot_grads(gaussians)
    saved_degree = gaussians.active_sh_degree

    old_render = gaussian_renderer.render
    old_packed_available = gaussian_renderer.PACKED_RASTERIZER_AVAILABLE
    gaussian_renderer.render = _fake_render
    gaussian_renderer.PACKED_RASTERIZER_AVAILABLE = packed_rasterizer
    try:
        driver.on_iteration(1, scene=None, gaussians=gaussians)
    finally:
        gaussian_renderer.render = old_render
        gaussian_renderer.PACKED_RASTERIZER_AVAILABLE = old_packed_available

    _assert_grads_unchanged(before)
    assert gaussians.active_sh_degree == saved_degree, "probe degree was not restored"
    assert gaussians._csa_probe_rest is None
    assert gaussians._csa_probe_packed is None
    assert driver.allocator.probe.views == 1

    grad_sum = driver.allocator.probe.grad_sum
    assert grad_sum[0, :3].abs().sum() > 0, "degree-0 next band was not gathered"
    assert grad_sum[0, 3:].abs().sum() == 0
    assert grad_sum[1, :5].abs().sum() > 0, "degree-1 next band was not gathered"
    assert grad_sum[1, 5:].abs().sum() == 0
    assert grad_sum[2].abs().sum() == 0, "max-degree point must have no next band"
    print(f"{label}: gradient isolation and probe gather PASS")
    return driver, gaussians


def _test_prune_remap(driver, gaussians, device):
    driver.allocator.last_promo_iter = torch.tensor([11, 22, 33], device=device)
    old_version = driver.allocator.version
    assert driver.allocator.probe.views > 0
    driver.window_camera_names = {"stale-probe-view"}
    keep = torch.tensor([False, True, True], device=device)
    pruned = SimpleNamespace(
        get_xyz=torch.empty(2, 3, device=device),
        csa_levels=gaussians.csa_levels[keep],
    )
    driver.after_pruning(keep, pruned)
    assert torch.equal(
        driver.allocator.last_promo_iter, torch.tensor([22, 33], device=device))
    assert driver.allocator.version == old_version + 1
    assert driver.allocator.probe.num_points == 2
    assert driver.allocator.probe.views == 0
    assert driver.allocator.probe.new_views == 0
    assert not driver.window_camera_names
    print("after_pruning: exact keep-mask remap and probe reset PASS")


def _test_densification_owner_remap(driver, gaussians, device):
    """A same-size topology replacement must not be mistaken for identity."""
    driver.allocator.last_promo_iter = torch.tensor([11, 22, 33], device=device)
    driver.allocator.probe.reset(3, window_seed=driver.allocator.version)
    driver.allocator.probe.views = 2.0
    driver.allocator.probe.new_views = 2
    driver.window_camera_names = {"stale-a", "stale-b"}
    old_version = driver.allocator.version

    # Owner 0 was removed, owner 1 produced two surviving rows, and owner 2
    # moved to the front. N remains three, so a point-count-only sync would
    # silently retain [11, 22, 33] on the wrong rows.
    owners = torch.tensor([2, 1, 1], dtype=torch.long, device=device)
    driver.after_densification(5, gaussians, owners)
    assert torch.equal(
        driver.allocator.last_promo_iter,
        torch.tensor([33, 22, 22], device=device))
    assert driver.allocator.version == old_version + 1
    assert driver.allocator.probe.num_points == 3
    assert driver.allocator.probe.views == 0
    assert driver.allocator.probe.new_views == 0
    assert not driver.window_camera_names

    # Even an identity owner tensor is a synchronization boundary: a tail split
    # followed by pruning one child can replace a row yet yield arange(N).
    driver.allocator.probe.views = 1.5
    driver.allocator.probe.new_views = 1
    same_version = driver.allocator.version
    driver.after_densification(
        6, gaussians, torch.arange(3, dtype=torch.long, device=device))
    assert driver.allocator.version == same_version + 1
    assert driver.allocator.probe.views == 0
    assert driver.allocator.probe.new_views == 0

    # Count mismatches must fail rather than falling back to prefix copying.
    mismatched = SimpleNamespace(
        get_xyz=torch.empty(4, 3, device=device),
        csa_levels=torch.ones(4, dtype=torch.uint8, device=device),
    )
    _expect_value_error(
        lambda: driver.after_densification(
            7, mismatched, torch.tensor([0, 1, 2], device=device)),
        "wrong-length topology owner map was accepted")
    try:
        driver.allocator.sync_points(mismatched)
    except RuntimeError:
        pass
    else:
        raise AssertionError("sync_points repaired a topology mismatch by prefix")
    print("after_densification: exact same-N owner remap and fail-fast sync PASS")


def _test_warm_exchange_budget(device):
    opt = _options()
    opt.csa_allocator = "exchange"
    opt.csa_budget_scalars = 1
    opt.csa_start_iter = 10
    gaussians = _Gaussians("dense", device)
    driver = _Driver(opt, gaussians, device)
    owners = torch.arange(
        gaussians.get_xyz.shape[0], dtype=torch.long, device=device)
    # Uniform warm SH is intentionally above the post-cut budget.
    driver.after_densification(5, gaussians, owners)
    try:
        driver.after_densification(10, gaussians, owners)
    except AssertionError:
        pass
    else:
        raise AssertionError("exchange budget was not enforced after hand-off")
    print("warm exchange: budget assertion deferred until hand-off PASS")


def _test_handoff_budget(device):
    opt = _options()
    opt.csa_budget_frac = 0.25
    gaussians = _Gaussians("dense", device)
    driver = _Driver(opt, gaussians, device)
    # Initial N=3 is provisional: 3 * N * ((L+1)^2-1) * 0.25 = 18.
    assert driver.allocator.budget.budget == 18
    # The warm handoff occurs on the densified N=10 topology and fixes B_init.
    assert driver.allocator.set_handoff_budget(10) == 60
    assert driver.allocator.budget.budget == 60

    absolute_opt = _options()
    absolute_opt.csa_budget_scalars = 17
    absolute = _Driver(absolute_opt, gaussians, device)
    assert absolute.allocator.set_handoff_budget(10_000) == 17
    print("warm handoff: fractional budget fixed on final topology PASS")


def _expect_value_error(fn, message):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError(message)


def _test_state_round_trip(driver, device):
    allocator = driver.allocator
    probe = allocator.probe
    allocator.budget.budget = 123456
    allocator.budget.max_violation = 789
    allocator.budget_scalars = 456
    allocator.budget_fraction = 0.125
    allocator.last_promo_iter.copy_(
        torch.tensor([101, 202, 303], dtype=torch.long, device=device))
    allocator.version = 17
    allocator.epoch = 23
    allocator.stats = {
        "accepted": 5,
        "rejected": 7,
        "promoted": 11,
        "demoted": 13,
    }
    probe.window_seed = 4242
    probe.views = 3.5
    probe.new_views = 2
    driver.window_camera_names = {"probe-a", "probe-b"}
    probe.grad_sum.copy_(
        torch.arange(probe.grad_sum.numel(), device=device, dtype=probe.grad_sum.dtype)
        .reshape_as(probe.grad_sum))
    probe.self_energy_sum.copy_(
        torch.arange(
            probe.self_energy_sum.numel(),
            device=device,
            dtype=probe.self_energy_sum.dtype).add_(0.75))
    probe.sketch_sum.copy_(
        torch.arange(
            probe.sketch_sum.numel(), device=device, dtype=probe.sketch_sum.dtype)
        .reshape_as(probe.sketch_sum).add_(0.25))
    probe.visible_views.copy_(
        torch.tensor([1.5, 2.5, 3.5], device=device, dtype=probe.visible_views.dtype))
    for _ in range(4):
        driver.rng.random()
    driver.stale_events = 6
    driver.stopped = True

    # Exercise the exact torch.save/torch.load representation used by a
    # checkpoint payload, including Python Random's tuple state.
    payload = io.BytesIO()
    torch.save(driver.state_dict(), payload)
    payload.seek(0)
    saved = torch.load(payload, weights_only=False)

    restored_gaussians = _Gaussians("dense", device)
    restored = _Driver(_options(), restored_gaussians, device)
    restored.load_state_dict(saved)
    got_allocator = restored.allocator
    got_probe = got_allocator.probe

    assert got_allocator.budget.budget == 123456
    assert got_allocator.budget.max_violation == 789
    assert got_allocator.budget_scalars == 456
    assert got_allocator.budget_fraction == 0.125
    assert torch.equal(got_allocator.last_promo_iter, allocator.last_promo_iter)
    assert got_allocator.version == 17
    assert got_allocator.epoch == 23
    assert got_allocator.stats == allocator.stats
    assert got_probe.window_seed == 4242
    assert got_probe.views == 3.5
    assert got_probe.new_views == 2
    assert torch.equal(got_probe.grad_sum, probe.grad_sum)
    assert torch.equal(got_probe.self_energy_sum, probe.self_energy_sum)
    assert torch.equal(got_probe.sketch_sum, probe.sketch_sum)
    assert torch.equal(got_probe.visible_views, probe.visible_views)
    assert restored.stale_events == 6
    assert restored.stopped is True
    assert restored.window_camera_names == {"probe-a", "probe-b"}

    expected_rng = random.Random()
    expected_rng.setstate(saved["driver"]["rng_state"])
    assert restored.rng.random() == expected_rng.random(), "driver RNG state mismatch"

    # Missing fields are intentionally backward-compatible and retain defaults.
    partial_gaussians = _Gaussians("dense", device)
    partial = _Driver(_options(), partial_gaussians, device)
    default_budget = partial.allocator.budget.budget
    partial.load_state_dict({
        "format_version": 1,
        "allocator": {"version": 91},
        "driver": {"stopped": True},
    })
    assert partial.allocator.version == 91
    assert partial.allocator.budget.budget == default_budget
    assert partial.stopped is True
    partial.load_state_dict(None)

    wrong_points = dict(saved)
    wrong_points["num_points"] = int(saved["num_points"]) + 1
    _expect_value_error(
        lambda: _Driver(_options(), _Gaussians("dense", device), device)
        .load_state_dict(wrong_points),
        "point-count mismatch was accepted")

    wrong_device = dict(saved)
    wrong_device["device"] = "cpu" if device.type == "cuda" else "cuda:99"
    _expect_value_error(
        lambda: _Driver(_options(), _Gaussians("dense", device), device)
        .load_state_dict(wrong_device),
        "device mismatch was accepted")

    wrong_shape = dict(saved)
    wrong_shape["allocator"] = dict(saved["allocator"])
    wrong_shape["allocator"]["last_promo_iter"] = \
        saved["allocator"]["last_promo_iter"][:-1]
    _expect_value_error(
        lambda: _Driver(_options(), _Gaussians("dense", device), device)
        .load_state_dict(wrong_shape),
        "row-state shape mismatch was accepted")

    changed_objective = _options()
    changed_objective.csa_objective = "pareto"
    _expect_value_error(
        lambda: _Driver(
            changed_objective, _Gaussians("dense", device), device)
        .load_state_dict(saved),
        "objective mismatch with existing probe history was accepted")
    print("state_dict/load_state_dict: exact round-trip and strict validation PASS")


def _test_sh8_probe_gather(device):
    """Exercise the two bands that overflowed the historical 13-row buffer."""
    driver = object.__new__(CsaTrainingDriver)
    driver.allocator = SimpleNamespace(
        max_band=8,
        probe=PackShProbe(2, num_sketches=1, device=device, max_band=8),
    )
    gaussians = SimpleNamespace(
        csa_levels=torch.tensor([6, 7], dtype=torch.uint8, device=device))
    grad = torch.arange(
        2 * rest_coeff_count(8) * 3, dtype=torch.float32, device=device
    ).reshape(2, rest_coeff_count(8), 3)
    buf = driver._gather_probe_grad(gaussians, grad)
    assert buf.shape == (2, 17, 3)
    assert torch.equal(
        buf[0, :15], grad[0, rest_coeff_count(6):rest_coeff_count(7)])
    assert torch.equal(
        buf[1, :17], grad[1, rest_coeff_count(7):rest_coeff_count(8)])
    print("SH8 probe gather: d6->7 and d7->8 PASS")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable")
    device = torch.device(args.device)

    dense_driver, dense_gaussians = _run_path(
        "dense", "dense", packed_rasterizer=False, device=device)
    _run_path("legacy packed", "packed", packed_rasterizer=False, device=device)
    _run_path("packed rasterizer", "packed", packed_rasterizer=True, device=device)
    _test_state_round_trip(dense_driver, device)
    _test_sh8_probe_gather(device)
    _test_prune_remap(dense_driver, dense_gaussians, device)
    _test_densification_owner_remap(dense_driver, dense_gaussians, device)
    _test_warm_exchange_budget(device)
    _test_handoff_budget(device)
    print("test_csa_probe_grad_isolation PASS")


if __name__ == "__main__":
    main()
