"""SH level management, dense/packed storage, compact rows, and active-row Adam mixin."""

import os
from typing import NamedTuple

import numpy as np
import torch
from torch import nn

from flash4dgs.model.sh_packed import _PackedShStorage
from flash4dgs.model.fourdsh import band_chain, key_range, rest_prefix_tensor, row_units


class CompactSh(NamedTuple):
    """The active rows of a dense SH tensor as one leaf (GaussianModel.csa_compact_sh)."""
    rows: torch.Tensor       # (T, 3) leaf; its .grad collects the views of one step
    levels: torch.Tensor     # (N,) uint8 band level per Gaussian
    row_ptr: torch.Tensor    # (N + 1,) int32, Gaussian i owns rows[row_ptr[i]:row_ptr[i + 1]]
    parameter: nn.Parameter  # the dense tensor the rows were read from


class ShStorage(_PackedShStorage):
    """Per-Gaussian SH levels, dense/packed storage, probing, and active-row Adam."""

    @property
    def csa_chain_cap(self):
        """Highest allocatable CSA band level under this model's basis."""
        if self.gaussian_dim == 4:
            return 3 + self.max_sh_degree_t
        return self.max_sh_degree

    @property
    def csa_active_level(self):
        """Currently active band level (linearized on the 4D chain)."""
        if self.gaussian_dim == 4 and self.active_sh_degree >= 3:
            return self.active_sh_degree + self.active_sh_degree_t
        return self.active_sh_degree

    def _csa_apply_active_level(self, level):
        """Write a linearized band level into the active degree fields.

        On the 4D chain levels 4..5 are temporal blocks, carried by
        active_sh_degree_t; the angular degree saturates at 3."""
        if self.gaussian_dim == 4:
            self.active_sh_degree = min(int(level), 3)
            self.active_sh_degree_t = max(0, int(level) - 3)
        else:
            self.active_sh_degree = int(level)

    def frest_optimizer(self):
        """The optimizer that owns the "f_rest" param group.

        Vanilla 3DGS keeps every group in one Adam. The FastGS backbone splits
        _features_rest into its own `shoptimizer` so it can be stepped on a
        different schedule. All CSA machinery edits the f_rest group's parameter
        and its Adam moments in place, so it must look in the right optimizer --
        searching self.optimizer under FastGS silently finds nothing and turns
        every moment fix-up into a no-op.
        """
        sh = getattr(self, "shoptimizer", None)
        return sh if sh is not None else self.optimizer

    # ---- Counterfactual SH Allocation (method_v4), dense storage ---------

    def _csa_row_bands(self):
        """Band index of each _features_rest row (contiguous prefix layout)."""
        if self.csa_storage == "packed":
            R = self._sh_active_R
            device = self._features_dc.device
        else:
            R = self._features_rest.shape[1]
            device = self._features_rest.device
        cache = self._csa_row_bands_cache
        if cache is None or cache.shape[0] != R or cache.device != device:
            chain = band_chain()
            if chain is None:
                rows = torch.arange(R, device=device, dtype=torch.float64)
                self._csa_row_bands_cache = torch.floor(
                    torch.sqrt(rows + 1.0)).long()
            else:
                self._csa_row_bands_cache = torch.cat([
                    torch.full((c,), l + 1, device=device, dtype=torch.long)
                    for l, c in enumerate(chain)])[:R]
        return self._csa_row_bands_cache

    def csa_row_mask(self):
        """(P, R) bool: True where the coefficient row is active under csa_levels."""
        if self.csa_units is not None:
            return self.csa_units[:, row_units(self.csa_units.device)]
        return self._csa_row_bands()[None, :] <= self.csa_levels.long()[:, None]

    def _csa_invalidate_active_row_cache(self):
        """Invalidate the derived dense-CSA Adam addressing cache."""
        self._csa_active_row_idx_cache = None
        self._csa_active_row_ptr_cache = None
        self._csa_active_row_cache_key = None

    def _csa_active_sh_adam_supported(self):
        """Whether the exact active-row Adam path can replace shoptimizer.step.

        This deliberately has a narrow contract.  Unsupported optimizer modes
        fall back to ordinary Adam plus the legacy inactive-gradient mask.
        """
        if not bool(getattr(self, "fastgs_active_sh_adam", False)) \
                or not bool(getattr(self, "fastgs", False)) \
                or self.csa_storage != "dense" \
                or self.csa_levels is None \
                or getattr(self, "csa_units", None) is not None:
            # csa_units: split band units do not open rows as a level prefix.
            return False
        optimizer = getattr(self, "shoptimizer", None)
        if type(optimizer) is not torch.optim.Adam \
                or len(optimizer.param_groups) != 1:
            return False
        group = optimizer.param_groups[0]
        params = group.get("params", ())
        if len(params) != 1 or params[0] is not self._features_rest \
                or group.get("name") != "f_rest":
            return False
        parameter = params[0]
        if parameter.ndim != 3 or parameter.shape[-1] != 3 \
                or not parameter.is_contiguous() \
                or torch.is_complex(parameter):
            return False
        gradient = parameter.grad
        if gradient is not None and (
                gradient.is_sparse or not gradient.is_contiguous()):
            return False
        # The selected-row implementation uses the ordinary non-capturable,
        # non-differentiable Adam functional.  These modes have materially
        # different state/device or autograd semantics and retain the stock
        # optimizer path.
        if bool(group.get("capturable", False)) \
                or bool(group.get("differentiable", False)) \
                or bool(group.get("fused", False)):
            return False
        if torch.is_tensor(group.get("lr")) \
                or torch.is_tensor(group.get("betas", (0.9, 0.999))[0]) \
                or torch.is_tensor(group.get("betas", (0.9, 0.999))[1]):
            return False
        # Keep the production contract equal to the FastGS-created Adam. More
        # exotic Adam modes remain fully supported through the stock fallback
        # rather than being reimplemented speculatively.
        if group.get("foreach") not in (None, False) \
                or bool(group.get("amsgrad", False)) \
                or bool(group.get("maximize", False)) \
                or float(group.get("weight_decay", 0.0)) != 0.0 \
                or bool(group.get("decoupled_weight_decay", False)):
            return False
        state = optimizer.state.get(parameter)
        if state:
            step = state.get("step")
            exp_avg = state.get("exp_avg")
            exp_avg_sq = state.get("exp_avg_sq")
            if not torch.is_tensor(step) or step.ndim != 0 \
                    or not torch.is_tensor(exp_avg) \
                    or not torch.is_tensor(exp_avg_sq) \
                    or tuple(exp_avg.shape) != tuple(parameter.shape) \
                    or tuple(exp_avg_sq.shape) != tuple(parameter.shape) \
                    or exp_avg.device != parameter.device \
                    or exp_avg_sq.device != parameter.device \
                    or exp_avg.dtype != parameter.dtype \
                    or exp_avg_sq.dtype != parameter.dtype \
                    or not exp_avg.is_contiguous() \
                    or not exp_avg_sq.is_contiguous():
                return False
        return True

    @torch.no_grad()
    def _csa_active_row_indices(self):
        """Return cached flat coefficient-row indices active in dense storage."""
        if self.csa_storage != "dense" or self.csa_levels is None:
            raise RuntimeError("active SH rows require dense CSA levels")
        parameter = self._features_rest
        if parameter.ndim != 3 or parameter.shape[-1] != 3:
            raise RuntimeError("dense SH parameter must have shape (N, R, 3)")
        n, row_count, _ = parameter.shape
        if self.csa_levels.ndim != 1 or self.csa_levels.numel() != n:
            raise RuntimeError("csa_levels does not match dense SH topology")
        key = (
            int(parameter.data_ptr()), tuple(parameter.shape), str(parameter.device),
            int(self.csa_levels.data_ptr()), tuple(self.csa_levels.shape),
            int(self.csa_levels._version),
        )
        cache = self._csa_active_row_idx_cache
        if cache is not None and self._csa_active_row_cache_key == key:
            return cache

        levels = self.csa_levels.to(device=parameter.device, dtype=torch.long)
        lengths = rest_prefix_tensor(levels).clamp(min=0, max=row_count)
        total = int(lengths.sum().item())
        if total == 0:
            indices = torch.empty(
                0, dtype=torch.long, device=parameter.device)
        else:
            owners = torch.repeat_interleave(
                torch.arange(n, dtype=torch.long, device=parameter.device),
                lengths,
                output_size=total)
            owner_starts = torch.cumsum(lengths, dim=0) - lengths
            repeated_starts = torch.repeat_interleave(
                owner_starts, lengths, output_size=total)
            local_rows = (
                torch.arange(total, dtype=torch.long, device=parameter.device)
                - repeated_starts)
            indices = owners.mul_(row_count).add_(local_rows)
        self._csa_active_row_ptr_cache = torch.cat(
            (lengths.new_zeros(1), torch.cumsum(lengths, dim=0))).to(torch.int32)
        self._csa_active_row_idx_cache = indices
        self._csa_active_row_cache_key = key
        return indices

    def csa_compact_sh(self):
        """This step's active SH rows as one leaf, or None where the dense gradient is needed.

        Views drawn from it (render(..., compact_sh=...), the packed-row input of
        the FastGS kernel) leave no dense (N, R, 3) gradient to create, to sum over
        the views and to scan. optimizer_step(iteration, compact) then updates the
        dense values and Adam moments of exactly these rows. Between the two calls
        nothing may edit the topology or read _features_rest.grad: clone, split and
        prune carry the dense gradient over to the new tensors, not this leaf.
        """
        if not self._csa_active_sh_adam_supported() \
                or not self.fastgs_unstride_sh \
                or self._features_rest.grad is not None:
            # A strided SH step or a restored checkpoint leaves a gradient pending.
            return None
        with torch.no_grad():
            indices = self._csa_active_row_indices()
            rows = self._features_rest.view(-1, 3).index_select(0, indices)
        return CompactSh(
            rows.requires_grad_(True),
            self.csa_levels.to(torch.uint8).contiguous(),
            self._csa_active_row_ptr_cache, self._features_rest)

    @torch.no_grad()
    def _csa_active_sh_adam_step(self, compact=None):
        """Apply stock Adam math only to active dense SH coefficient rows.

        Values, gradients, and Adam moments remain full-width dense tensors.
        Gather/functional-Adam/scatter changes only the active RGB rows, while
        the single scalar ``step`` advances exactly as in torch.optim.Adam.
        With ``compact`` (csa_compact_sh) the rows and their gradient are
        already gathered and no dense gradient exists.
        """
        if compact is not None:
            # Falling through to another path would drop this step's SH gradient.
            if compact.parameter is not self._features_rest \
                    or compact.rows.grad is None \
                    or not self._csa_active_sh_adam_supported():
                raise RuntimeError(
                    "compact SH rows: the model changed between the backward and "
                    "the optimizer step, or no view was drawn from them")
        elif not self._csa_active_sh_adam_supported():
            return False
        parameter = self._features_rest
        gradient = parameter.grad
        if gradient is None and compact is None:
            # torch.optim.Adam skips both lazy initialization and step increment
            # when its sole parameter has no gradient.
            return True

        optimizer = self.shoptimizer
        group = optimizer.param_groups[0]
        state = optimizer.state[parameter]
        if len(state) == 0:
            # Mirror Adam._init_group for the supported (non-fused,
            # non-capturable) contract so optimizer.state_dict stays native.
            scalar_dtype = (
                torch.float64
                if torch.get_default_dtype() == torch.float64
                else torch.float32)
            state["step"] = torch.tensor(0.0, dtype=scalar_dtype)
            state["exp_avg"] = torch.zeros_like(
                parameter, memory_format=torch.preserve_format)
            state["exp_avg_sq"] = torch.zeros_like(
                parameter, memory_format=torch.preserve_format)
            if bool(group.get("amsgrad", False)):
                state["max_exp_avg_sq"] = torch.zeros_like(
                    parameter, memory_format=torch.preserve_format)

        exp_avg = state.get("exp_avg")
        exp_avg_sq = state.get("exp_avg_sq")
        step = state.get("step")
        if exp_avg is None or exp_avg_sq is None or step is None \
                or tuple(exp_avg.shape) != tuple(parameter.shape) \
                or tuple(exp_avg_sq.shape) != tuple(parameter.shape):
            gradient.masked_fill_(
                ~self.csa_row_mask().unsqueeze(-1), 0.0)
            return False
        amsgrad = bool(group.get("amsgrad", False))
        maximum = state.get("max_exp_avg_sq") if amsgrad else None
        if amsgrad and (
                maximum is None
                or tuple(maximum.shape) != tuple(parameter.shape)):
            gradient.masked_fill_(
                ~self.csa_row_mask().unsqueeze(-1), 0.0)
            return False

        indices = self._csa_active_row_indices()
        flat_parameter = parameter.view(-1, 3)
        flat_exp_avg = exp_avg.view(-1, 3)
        flat_exp_avg_sq = exp_avg_sq.view(-1, 3)
        if compact is None:
            selected_parameter = flat_parameter.index_select(0, indices)
            selected_gradient = gradient.view(-1, 3).index_select(0, indices)
        else:
            selected_parameter, selected_gradient = compact.rows.detach(), compact.rows.grad
        selected_exp_avg = flat_exp_avg.index_select(0, indices)
        selected_exp_avg_sq = flat_exp_avg_sq.index_select(0, indices)
        selected_maximum = (
            maximum.view(-1, 3).index_select(0, indices)
            if amsgrad else None)

        # Reuse PyTorch's own functional to preserve operation order, bias
        # correction, configured betas/lr/eps, and scalar state.
        from torch.optim import _functional as optim_functional
        beta1, beta2 = group.get("betas", optimizer.defaults["betas"])
        optim_functional.adam(
            [selected_parameter],
            [selected_gradient],
            [selected_exp_avg],
            [selected_exp_avg_sq],
            [selected_maximum] if amsgrad else [],
            [step],
            foreach=group.get("foreach"),
            capturable=False,
            differentiable=False,
            fused=None,
            grad_scale=None,
            found_inf=None,
            has_complex=False,
            amsgrad=amsgrad,
            beta1=beta1,
            beta2=beta2,
            lr=group["lr"],
            weight_decay=group.get("weight_decay", 0.0),
            eps=group["eps"],
            maximize=bool(group.get("maximize", False)),
        )
        flat_parameter.index_copy_(0, indices, selected_parameter)
        flat_exp_avg.index_copy_(0, indices, selected_exp_avg)
        flat_exp_avg_sq.index_copy_(0, indices, selected_exp_avg_sq)
        if amsgrad:
            maximum.view(-1, 3).index_copy_(
                0, indices, selected_maximum)
        if compact is not None:
            # The loop's image and loss still hold the leaf through their graph.
            compact.rows.grad = None
            compact.rows.data = compact.rows.data.new_empty((0, 3))
        return True

    @torch.no_grad()
    def csa_apply_value_mask(self):
        """Zero every inactive dense _features_rest coefficient in place."""
        self._features_rest.data.masked_fill_(~self.csa_row_mask().unsqueeze(-1), 0.0)

    def csa_zero_inactive_grads(self, force=False):
        """Call after backward, before optimizer.step: pins masked rows at zero."""
        if self.csa_storage == "packed":
            return  # packed stores only active rows; nothing to pin
        if not force and self._csa_active_sh_adam_supported():
            # Inactive entries may exist in the pending dense .grad buffer, but
            # they are never selected by Adam. A promotion clears its newly
            # meaningful rows before the cache is rebuilt; optimizer zero_grad
            # and checkpoint restore preserve the ordinary pending-window
            # semantics without an N*R mask scan after every backward.
            return
        g = self._features_rest.grad
        if g is not None:
            g.masked_fill_(~self.csa_row_mask().unsqueeze(-1), 0.0)

    @torch.no_grad()
    def csa_zero_inactive_moments(self):
        """Clear Adam history for every inactive dense SH row.

        A zero gradient alone does not pin a parameter when Adam still carries
        momentum from the warm-up.  This is used at the warm rank-cut and is
        routed through ``frest_optimizer()`` so FastGS clears its separate SH
        optimizer rather than silently scanning the main optimizer.
        """
        if self.csa_storage == "packed" or self.csa_levels is None:
            return
        inactive = (~self.csa_row_mask()).unsqueeze(-1)
        opt = self.frest_optimizer()
        if opt is None:
            return
        for group in opt.param_groups:
            if group.get("name") != "f_rest":
                continue
            state = opt.state.get(group["params"][0])
            if state is None:
                return
            for name in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                moment = state.get(name)
                if moment is not None:
                    moment.masked_fill_(inactive, 0.0)
            return

    @torch.no_grad()
    def csa_init_levels(self, levels):
        """Adopt dense per-Gaussian SH levels, apply the mask, and sync active degree."""
        self.csa_levels = levels.to(device=self._features_rest.device, dtype=torch.uint8)
        self._csa_invalidate_active_row_cache()
        self.csa_apply_value_mask()
        # Render degree is the max ACTIVE level, not the storage maximum: while
        # every level is <= 3 (warm-up, saturated scenes) the fast CUDA SH path
        # is used, and the torch path is reserved for the bands the CUDA kernel
        # cannot evaluate.
        self._csa_apply_active_level(
            int(self.csa_levels.max().item()) if self.csa_levels.numel() else 0)

    @torch.no_grad()
    def csa_init_uniform(self, level, seed_from_dense):
        """Uniform packed reference: all points at `level`.

        seed_from_dense keeps the (truncated) loaded checkpoint coefficients;
        otherwise the rest tensor restarts from zero.
        """
        if self.csa_storage == "packed":
            p = self._features_dc.shape[0]
            src = self._features_rest if (seed_from_dense and self._features_rest.numel() > 0) else None
            self.csa_init_levels_packed(
                torch.full((p,), int(level), dtype=torch.uint8, device=self._features_dc.device),
                dense_source=src)
            return
        p = self._features_rest.shape[0]
        if not seed_from_dense:
            self._features_rest.data.zero_()
        self.csa_init_levels(torch.full((p,), int(level), dtype=torch.uint8,
                                        device=self._features_rest.device))

    @torch.no_grad()
    def csa_set_levels_from_reference(self, levels, ref):
        """Adopt `levels` and re-seed coefficients from a dense reference tensor."""
        r = min(self._features_rest.shape[1], ref.shape[1])
        self._features_rest.data.zero_()
        self._features_rest.data[:, :r, :] = ref[:, :r, :]
        self.csa_init_levels(levels)

    @torch.no_grad()
    def csa_commit_levels(self, new_levels, promo_writes=None, new_units=None):
        """Commit an allocation event on the dense tensor.

        Rows whose activity changes are zeroed (value + Adam moments), then
        promotions receive their verified virtual updates.  Promoted rows had
        zero grads their whole life, so their moments arrive zeroed either way.
        """
        if self.csa_storage == "packed":
            return self.csa_commit_levels_packed(new_levels, promo_writes)
        old_mask = self.csa_row_mask()
        if new_units is not None:
            self.csa_units = new_units.to(device=self.csa_levels.device, dtype=torch.bool)
        self.csa_levels = new_levels.to(device=self.csa_levels.device, dtype=torch.uint8)
        self._csa_invalidate_active_row_cache()
        changed = (old_mask ^ self.csa_row_mask()).unsqueeze(-1)
        self._features_rest.data.masked_fill_(changed, 0.0)
        # FastGS may deliberately carry SH gradients across strided optimizer
        # steps.  A promotion or rollback changes the meaning of these rows, so
        # stale pending gradients must be cleared together with values and Adam
        # moments.  Otherwise a rejected probationary band can reappear on the
        # next SH step even though its level was rolled back.
        if self._features_rest.grad is not None:
            self._features_rest.grad.masked_fill_(changed, 0.0)
        by_band = {}
        for i, (band, delta) in (promo_writes or {}).items():
            by_band.setdefault(int(band), []).append((i, delta))
        for band, actions in by_band.items():
            owners = torch.as_tensor(
                [i for i, _ in actions], dtype=torch.long,
                device=self._features_rest.device)
            values = torch.stack([delta for _, delta in actions]).to(
                device=self._features_rest.device,
                dtype=self._features_rest.dtype)
            lo, hi = key_range(band)
            self._features_rest.data[owners, lo:hi, :] = values
        _opt = self.frest_optimizer()
        if _opt is not None:
            for group in _opt.param_groups:
                if group["name"] == "f_rest":
                    parameter = group["params"][0]
                    stored = _opt.state.get(parameter, None)
                    if stored is not None:
                        for state_value in stored.values():
                            if torch.is_tensor(state_value) \
                                    and tuple(state_value.shape) == tuple(parameter.shape):
                                state_value.masked_fill_(changed, 0.0)
        self._csa_apply_active_level(
            int(self.csa_levels.max().item()) if self.csa_levels.numel() else 0)

    def csa_save_levels(self, path):
        """Save csa_levels (and csa_units when active) to .npy files."""
        np.save(path, self.csa_levels.detach().cpu().numpy())
        if self.csa_units is not None:
            np.save(os.path.join(os.path.dirname(path), "csa_units.npy"),
                    self.csa_units.detach().cpu().numpy())
