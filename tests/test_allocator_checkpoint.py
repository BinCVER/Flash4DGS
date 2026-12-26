#
# Regression test for the CSA capture()/restore() checkpoint round-trip
# (the --csa --start_checkpoint resume path).  A tiny synthetic model is
# captured and restored; the test asserts csa_levels survives and the
# inactive-rows-are-zero invariant is re-asserted on the restored tensor
# even when the saved dense tensor is deliberately corrupted with nonzero
# inactive rows.
#
# Usage (repo root, GPU free):
#   python tests/test_allocator_checkpoint.py
#

import os
import sys
from argparse import ArgumentParser

import torch
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flash4dgs.config.arguments import OptimizationParams
from flash4dgs.model.gaussian_model import GaussianModel


def _tiny_model(n=4, sh_degree=3):
    g = GaussianModel(sh_degree)
    rest_rows = (sh_degree + 1) ** 2 - 1  # 15
    g._xyz = nn.Parameter(torch.randn(n, 3, device="cuda"))
    g._features_dc = nn.Parameter(torch.randn(n, 1, 3, device="cuda"))
    g._features_rest = nn.Parameter(torch.randn(n, rest_rows, 3, device="cuda"))
    g._scaling = nn.Parameter(torch.randn(n, 3, device="cuda"))
    g._rotation = nn.Parameter(torch.randn(n, 4, device="cuda"))
    g._opacity = nn.Parameter(torch.randn(n, 1, device="cuda"))
    g._t = nn.Parameter(torch.randn(n, 1, device="cuda"))
    g._scaling_t = nn.Parameter(torch.randn(n, 1, device="cuda"))
    g._rotation_r = nn.Parameter(torch.randn(n, 4, device="cuda"))
    g.max_radii2D = torch.zeros(n, device="cuda")
    g._exposure = nn.Parameter(torch.eye(3, 4, device="cuda")[None].repeat(1, 1, 1))
    g.pretrained_exposures = None
    g.spatial_lr_scale = 1.0
    return g


def main():
    assert torch.cuda.is_available(), "test needs CUDA"
    # An OptimizationParams instance carries every default as a plain
    # attribute, which is all training_setup reads.
    opt = OptimizationParams(ArgumentParser())

    n = 4
    src = _tiny_model(n)
    src.training_setup(opt)

    # Assign per-point bands and pin inactive rows.
    torch.manual_seed(0)
    levels = torch.randint(0, 4, (n,), dtype=torch.uint8, device="cuda")
    src.csa_init_levels(levels)  # applies value mask
    mask = src.csa_row_mask()
    assert src._features_rest.data[~mask.unsqueeze(-1).expand_as(src._features_rest)].abs().max() == 0.0

    captured = src.capture()
    # Round-trip through disk exactly like torch.save/load in train.py.
    tmp = os.path.join(os.path.dirname(__file__), "_csa_ckpt_tmp.pth")
    torch.save((captured, 5000), tmp)
    (model_args, it) = torch.load(tmp, weights_only=False)
    os.remove(tmp)
    assert it == 5000

    # Corrupt the saved dense tensor's inactive rows to prove restore re-masks.
    fr = model_args[3]
    fr.data.add_(0.7)  # every row now nonzero, including inactive ones

    dst = _tiny_model(n)  # fresh model; _exposure present for training_setup
    dst.restore(model_args, opt)

    # 1. csa_levels survived the round trip.
    assert dst.csa_levels is not None, "csa_levels not restored"
    assert torch.equal(dst.csa_levels.cpu(), levels.cpu()), "csa_levels mismatch"

    # 2. Invariant re-asserted: inactive rows are exactly zero despite the
    #    corruption injected above.
    dmask = dst.csa_row_mask()
    inactive = ~dmask.unsqueeze(-1).expand_as(dst._features_rest)
    assert dst._features_rest.data[inactive].abs().max().item() == 0.0, \
        "inactive rows not re-zeroed after restore"

    # 3. Active rows kept the corruption (they are legitimately trainable),
    #    i.e. restore did not zero everything.
    active = dmask.unsqueeze(-1).expand_as(dst._features_rest)
    if active.any():
        assert dst._features_rest.data[active].abs().max().item() > 0.0

    # 4. A legacy 3D 12-tuple is refused on a 4D GaussianModel.
    legacy = tuple(model_args[:12])
    dst2 = _tiny_model(n)
    try:
        dst2.restore(legacy, opt)
    except ValueError:
        pass
    else:
        raise AssertionError("legacy 3D 12-tuple checkpoint must be rejected with ValueError")

    print("test_csa_checkpoint PASS")


if __name__ == "__main__":
    main()
