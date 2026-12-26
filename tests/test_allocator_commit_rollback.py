"""CPU regression for dense CSA promotion/rollback state isolation."""

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flash4dgs.model.gaussian_model import GaussianModel
from flash4dgs.model.fourdsh import rest_coeff_count


def _state_for(optimizer, parameter):
    state = optimizer.state[parameter]
    state["step"] = torch.tensor(7.0)
    state["exp_avg"] = torch.full_like(parameter, 2.0)
    state["exp_avg_sq"] = torch.full_like(parameter, 3.0)
    return state


def main():
    model = GaussianModel(3)
    parameter = torch.nn.Parameter(torch.zeros(2, rest_coeff_count(3), 3))
    model._features_rest = parameter
    model.csa_levels = torch.tensor([1, 1], dtype=torch.uint8)
    model.active_sh_degree = 1
    model.optimizer = None
    model.shoptimizer = torch.optim.Adam(
        [{"params": [parameter], "lr": 1.0e-3, "name": "f_rest"}])
    state = _state_for(model.shoptimizer, parameter)

    # A pending FastGS gradient and Adam history may exist on every old row.
    parameter.grad = torch.full_like(parameter, 4.0)
    lo, hi = rest_coeff_count(1), rest_coeff_count(2)
    promoted = torch.tensor([2, 1], dtype=torch.uint8)
    write = torch.full((hi - lo, 3), 0.25)
    model.csa_commit_levels(promoted, {0: (2, write)})

    assert torch.equal(model.csa_levels, promoted)
    assert torch.equal(parameter[0, lo:hi], write)
    assert torch.count_nonzero(parameter.grad[0, lo:hi]) == 0
    assert torch.count_nonzero(state["exp_avg"][0, lo:hi]) == 0
    assert torch.count_nonzero(state["exp_avg_sq"][0, lo:hi]) == 0
    # Unchanged rows are not collateral damage.
    assert torch.all(parameter.grad[1, :lo] == 4.0)
    assert torch.all(state["exp_avg"][1, :lo] == 2.0)

    # Simulate a learned but rejected probationary band, including pending
    # gradients and optimizer moments. Rollback must erase all four pieces of
    # state so the band cannot reappear at the next strided FastGS step.
    parameter.data[0, lo:hi] = 0.75
    parameter.grad[0, lo:hi] = 5.0
    state["exp_avg"][0, lo:hi] = 6.0
    state["exp_avg_sq"][0, lo:hi] = 7.0
    rolled_back = torch.tensor([1, 1], dtype=torch.uint8)
    model.csa_commit_levels(rolled_back)

    assert torch.equal(model.csa_levels, rolled_back)
    assert torch.count_nonzero(parameter[0, lo:hi]) == 0
    assert torch.count_nonzero(parameter.grad[0, lo:hi]) == 0
    assert torch.count_nonzero(state["exp_avg"][0, lo:hi]) == 0
    assert torch.count_nonzero(state["exp_avg_sq"][0, lo:hi]) == 0
    print("dense CSA promotion/rollback state isolation: PASS")


if __name__ == "__main__":
    main()
