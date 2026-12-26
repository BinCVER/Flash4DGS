"""Densification's optimizer surgery must preserve values exactly.

_append_gaussians and _prune_optimizer_params rebuild every Parameter, its
pending gradient and its Adam moments around a topology change. They are
also the memory peak of the whole training loop, so they get rewritten for
allocation lifetime -- and a mistake there corrupts training silently,
since the rasterizer's nondeterminism hides it from end-to-end comparison.

These checks are deterministic: no rendering, only known tensors in and
expected tensors out.
"""
import os
import sys

import torch

sys.path.insert(0, os.getcwd())

import scene  # noqa: F401,E402  (package must load before its submodules)
from scene.gaussian_model import GaussianModel  # noqa: E402

N, EXT = 7, 3


def build():
    """A model with populated gradients and Adam state, no renderer."""
    model = GaussianModel(3)
    dev = "cuda"
    model._xyz = torch.nn.Parameter(torch.arange(
        N * 3, dtype=torch.float, device=dev).reshape(N, 3))
    model._features_dc = torch.nn.Parameter(
        torch.arange(N * 3, dtype=torch.float, device=dev).reshape(N, 1, 3))
    model.optimizer = torch.optim.Adam(
        [{"params": [model._xyz], "name": "xyz", "lr": 0.1},
         {"params": [model._features_dc], "name": "f_dc", "lr": 0.1}])
    for group in model.optimizer.param_groups:
        p = group["params"][0]
        p.grad = torch.full_like(p, 0.25)
        model.optimizer.state[p] = {
            "step": torch.tensor(3.0),
            "exp_avg": torch.full_like(p, 0.5),
            "exp_avg_sq": torch.full_like(p, 0.75),
        }
    return model


def test_cat():
    model = build()
    ext = {"xyz": torch.full((EXT, 3), 9.0, device="cuda"),
           "f_dc": torch.full((EXT, 1, 3), 9.0, device="cuda")}
    old_xyz = model._xyz.detach().clone()
    model._append_gaussians(ext)

    new = model._xyz
    assert model.optimizer.param_groups[0]["params"][0] is new
    assert model._features_dc.shape[0] == N + EXT
    assert new.shape[0] == N + EXT
    assert torch.equal(new.detach()[:N], old_xyz)
    assert torch.equal(new.detach()[N:], ext["xyz"])
    # Existing rows keep their pending gradient; new rows contribute zero.
    assert torch.allclose(new.grad[:N], torch.full((N, 3), 0.25, device="cuda"))
    assert torch.count_nonzero(new.grad[N:]) == 0
    state = model.optimizer.state[new]
    assert float(state["step"]) == 3.0, "scalar step must survive untouched"
    for name, old_value in (("exp_avg", 0.5), ("exp_avg_sq", 0.75)):
        assert state[name].shape[0] == N + EXT
        assert torch.allclose(
            state[name][:N], torch.full((N, 3), old_value, device="cuda"))
        assert torch.count_nonzero(state[name][N:]) == 0
    print("_append_gaussians preserves values, grads and moments")


def test_prune():
    model = build()
    keep = torch.tensor([True, False, True, True, False, True, False],
                        device="cuda")
    old_xyz = model._xyz.detach().clone()
    model._prune_optimizer_params(keep)

    new = model._xyz
    assert model.optimizer.param_groups[0]["params"][0] is new
    assert model._features_dc.shape[0] == int(keep.sum())
    assert new.shape[0] == int(keep.sum())
    assert torch.equal(new.detach(), old_xyz[keep])
    assert torch.allclose(
        new.grad, torch.full((int(keep.sum()), 3), 0.25, device="cuda"))
    state = model.optimizer.state[new]
    assert float(state["step"]) == 3.0
    assert state["exp_avg"].shape[0] == int(keep.sum())
    assert torch.allclose(
        state["exp_avg"], torch.full((int(keep.sum()), 3), 0.5, device="cuda"))
    # The replaced Parameter must not linger in the optimizer's state map.
    assert len(model.optimizer.state) == 2, list(model.optimizer.state)
    print("_prune_optimizer_params preserves survivors, grads and moments")


def test_no_grad_case():
    """A parameter with no pending gradient must stay gradient-free."""
    model = build()
    for group in model.optimizer.param_groups:
        group["params"][0].grad = None
    model._prune_optimizer_params(
        torch.tensor([True, True, False, True, True, False, True],
                     device="cuda"))
    assert model._xyz.grad is None
    assert model._features_dc.grad is None
    print("absent gradients stay absent")


if __name__ == "__main__":
    test_cat()
    test_prune()
    test_no_grad_case()
    print("ALL OPTIMIZER SURGERY TESTS PASSED")
