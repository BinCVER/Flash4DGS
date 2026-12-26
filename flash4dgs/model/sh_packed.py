"""Packed CSR mixed-order SH storage and probing mixin for GaussianModel."""

import torch
from torch import nn

from flash4dgs.model.fourdsh import band_rows, rest_coeff_count, rest_prefix_tensor


class _PackedShStorage:
    """CSR mixed-order SH storage and probe helpers inherited by ShStorage."""

    # ---- CSA packed (mixed-order) storage (method_v4.tex 7.6) ------------
    # CSR layout: Gaussian i's active prefix (bands 1..d_i, rest_coeff_count(d_i)
    # rows) lives contiguously in _sh_packed[row_ptr[i]:row_ptr[i+1]].  Only the
    # active scalars are stored, so the parameter and its Adam moments shrink
    # from N*rest_coeff_count(L) to sum_i rest_coeff_count(d_i).  Rendering
    # scatters back to a transient dense (N, R_active, 3) so the unmodified
    # rasterizer is reused; inactive higher rows are zero, matching dense mode
    # exactly.  Densification only ever runs while every level is 0 (packed
    # empty), so topology changes never reindex real coefficients.

    @torch.no_grad()
    def _csa_build_index(self):
        """Build CSR row pointers and dense scatter indices from csa_levels."""
        levels = self.csa_levels.long()
        N = levels.shape[0]
        dev = levels.device
        lengths = rest_prefix_tensor(levels)                # rest_coeff_count(d_i)
        row_ptr = torch.zeros(N + 1, dtype=torch.long, device=dev)
        if N > 0:
            torch.cumsum(lengths, dim=0, out=row_ptr[1:])
        self._sh_row_ptr = row_ptr
        active_deg = int(levels.max().item()) if N > 0 else 0
        self._sh_active_R = rest_coeff_count(active_deg)
        self._csa_apply_active_level(active_deg)
        T = int(row_ptr[-1].item())
        if T == 0:
            self._sh_scatter_idx = torch.zeros(0, dtype=torch.long, device=dev)
            return
        gaussian_of_row = torch.repeat_interleave(torch.arange(N, device=dev), lengths)
        local_of_row = torch.arange(T, device=dev) - row_ptr[gaussian_of_row]
        self._sh_scatter_idx = gaussian_of_row * self._sh_active_R + local_of_row

    def _csa_unpack_to_dense(self):
        """Differentiable scatter of _sh_packed -> dense (N, R_active, 3)."""
        N = self.csa_levels.shape[0]
        R = self._sh_active_R
        packed = self._sh_packed
        if R == 0 or packed is None or packed.shape[0] == 0:
            return torch.zeros(N, 0, 3, device=self._features_dc.device)
        base = torch.zeros(N * R, 3, device=packed.device, dtype=packed.dtype)
        dense = base.index_add(0, self._sh_scatter_idx, packed)
        return dense.view(N, R, 3)

    @torch.no_grad()
    def _csa_pack_from_dense(self, dense_rest):
        """Gather active prefix rows from a dense (N, R, 3) into packed (T, 3)."""
        if self._sh_scatter_idx.shape[0] == 0:
            return torch.zeros(0, 3, device=self._features_dc.device)
        R = self._sh_active_R
        flat = dense_rest[:, :R, :].reshape(-1, 3)
        return flat[self._sh_scatter_idx].clone()

    @torch.no_grad()
    def _csa_set_packed_param(self, new_packed, optimizer_state=None,
                              pending_gradient=None):
        """Install a new packed parameter without dropping dynamic optimizer state."""
        param = nn.Parameter(new_packed.detach().requires_grad_(True))
        if pending_gradient is not None:
            if tuple(pending_gradient.shape) != tuple(param.shape):
                raise ValueError(
                    "packed pending gradient shape does not match replacement parameter")
            param.grad = pending_gradient.detach().clone()
        self._sh_packed = param
        opt = self.frest_optimizer()
        if opt is None:
            return
        for group in opt.param_groups:
            if group["name"] != "f_rest":
                continue
            old = group["params"][0]
            opt.state.pop(old, None)
            group["params"][0] = param
            if optimizer_state is not None:
                opt.state[param] = optimizer_state
            return
        # first time: register the group (lr = feature_lr/20, set by caller)
        opt.add_param_group(
            {"params": [param], "lr": self._csa_frest_lr, "name": "f_rest"})

    @torch.no_grad()
    def csa_init_levels_packed(self, levels, dense_source=None):
        """Initialize packed CSR SH storage from levels and an optional dense source."""
        self.csa_levels = levels.to(device=self._features_dc.device, dtype=torch.uint8)
        self._csa_build_index()
        if dense_source is not None and self._sh_scatter_idx.shape[0] > 0:
            packed = self._csa_pack_from_dense(dense_source)
        else:
            packed = torch.zeros(int(self._sh_row_ptr[-1].item()), 3,
                                 device=self._features_dc.device)
        self._features_rest = torch.empty(0)   # packed replaces the dense tensor
        self._csa_set_packed_param(
            packed,
            {
                "step": torch.tensor(0.0),
                "exp_avg": torch.zeros_like(packed),
                "exp_avg_sq": torch.zeros_like(packed),
            })

    @torch.no_grad()
    def csa_pack_dense_storage(self):
        """Switch a dense CSA model to packed storage, keeping its active rows.

        Meant for rendering a model loaded from its PLY and level map: the
        dense (N, R, 3) rest tensor is released and only the active prefixes
        stay resident, which the CSR rasterizer reads directly.
        """
        if self.csa_storage == "packed":
            return
        if self.csa_levels is None or self.csa_units is not None:
            raise ValueError(
                "packed storage needs one prefix level per Gaussian")
        dense = self._features_rest.detach()
        self.csa_storage = "packed"
        self.csa_init_levels_packed(self.csa_levels, dense_source=dense)

    @torch.no_grad()
    def csa_commit_levels_packed(self, new_levels, promo_writes=None):
        """Monotone-growth commit on the CSR buffer, preserving Adam moments."""
        old_levels = self.csa_levels.long()
        old_row_ptr = self._sh_row_ptr
        old_parameter = self._sh_packed
        old_packed = old_parameter.detach()
        old_gradient = old_parameter.grad
        st = None
        _opt = self.frest_optimizer()
        if _opt is not None:
            for group in _opt.param_groups:
                if group["name"] == "f_rest":
                    st = _opt.state.get(group["params"][0], None)

        self.csa_levels = new_levels.to(device=old_levels.device, dtype=torch.uint8)
        self._csa_build_index()                 # new row_ptr / scatter / active_R
        dev = old_packed.device
        T_new = int(self._sh_row_ptr[-1].item())
        new_packed = torch.zeros(T_new, 3, device=dev)
        new_gradient = (torch.zeros_like(new_packed)
                        if old_gradient is not None else None)

        # Retained rows map to the same owner/local position. v4 only grows,
        # while the packed exchange ablation may also demote; in that case keep
        # exactly the common prefix and discard the removed top band.
        T_old = old_packed.shape[0]
        new_pos = torch.zeros(0, dtype=torch.long, device=dev)
        old_pos = torch.zeros(0, dtype=torch.long, device=dev)
        if T_old > 0:
            N = old_levels.shape[0]
            old_len = rest_prefix_tensor(old_levels)
            new_len = rest_prefix_tensor(self.csa_levels)
            g_old = torch.repeat_interleave(torch.arange(N, device=dev), old_len)
            local_old = torch.arange(T_old, device=dev) - old_row_ptr[g_old]
            retained = local_old < new_len[g_old]
            old_pos = torch.arange(T_old, device=dev)[retained]
            retained_owner = g_old[retained]
            retained_local = local_old[retained]
            new_pos = self._sh_row_ptr[retained_owner] + retained_local
            new_packed[new_pos] = old_packed[old_pos]
            if new_gradient is not None:
                new_gradient[new_pos] = old_gradient[old_pos]

        if st is None:
            new_state = {
                "step": torch.tensor(0.0),
                "exp_avg": torch.zeros_like(new_packed),
                "exp_avg_sq": torch.zeros_like(new_packed),
            }
        else:
            # Preserve scalar Adam metadata (especially step), and remap every
            # row-shaped state tensor. This also covers AMSGrad.
            new_state = {}
            for state_name, state_value in st.items():
                if torch.is_tensor(state_value) \
                        and tuple(state_value.shape) == tuple(old_parameter.shape):
                    remapped = torch.zeros_like(new_packed)
                    if old_pos.numel() > 0:
                        remapped[new_pos] = state_value[old_pos]
                    new_state[state_name] = remapped
                else:
                    new_state[state_name] = state_value

        # New band rows get their verified virtual update; moments stay zero.
        # Owners of one band contribute a fixed-width block, so scatter the
        # whole group instead of launching one tiny assignment per Gaussian.
        by_band = {}
        for i, (band, delta) in (promo_writes or {}).items():
            by_band.setdefault(int(band), []).append((i, delta))
        for band, actions in by_band.items():
            owners = torch.as_tensor(
                [i for i, _ in actions], dtype=torch.long, device=dev)
            values = torch.stack([delta for _, delta in actions]).to(
                device=dev, dtype=new_packed.dtype)
            width = band_rows(band)
            starts = (
                self._sh_row_ptr[owners]
                + rest_coeff_count(band - 1))
            rows = starts[:, None] + torch.arange(width, device=dev)[None, :]
            new_packed[rows.reshape(-1)] = values.reshape(-1, 3)

        self._features_rest = torch.empty(0)
        self._csa_set_packed_param(new_packed, new_state, new_gradient)

    @torch.no_grad()
    def _csa_prune_packed(self, keep_mask):
        """Stable CSR compaction for a Gaussian prune.

        Values, all row-shaped Adam state, and strided pending gradients follow
        the exact surviving Gaussian segments. Scalar optimizer metadata is
        retained unchanged.
        """
        keep = torch.as_tensor(
            keep_mask, dtype=torch.bool, device=self.csa_levels.device)
        if keep.ndim != 1 or keep.numel() != self.csa_levels.numel():
            raise ValueError("packed prune mask does not match Gaussian count")

        old_parameter = self._sh_packed
        old_packed = old_parameter.detach()
        old_gradient = old_parameter.grad
        old_lengths = self._sh_row_ptr[1:] - self._sh_row_ptr[:-1]
        row_keep = torch.repeat_interleave(keep, old_lengths)
        if row_keep.numel() != old_packed.shape[0]:
            raise ValueError("packed CSR row count is inconsistent before prune")
        new_packed = old_packed[row_keep].clone()
        new_gradient = (old_gradient.detach()[row_keep].clone()
                        if old_gradient is not None else None)

        opt = self.frest_optimizer()
        old_state = None
        if opt is not None:
            for group in opt.param_groups:
                if group["name"] == "f_rest":
                    old_state = opt.state.get(group["params"][0], None)
                    break
        new_state = None
        if old_state is not None:
            new_state = {}
            for state_name, state_value in old_state.items():
                if torch.is_tensor(state_value) \
                        and tuple(state_value.shape) == tuple(old_parameter.shape):
                    new_state[state_name] = state_value[row_keep].clone()
                else:
                    new_state[state_name] = state_value

        self.csa_levels = self.csa_levels[keep]
        self._csa_build_index()
        if int(self._sh_row_ptr[-1].item()) != int(new_packed.shape[0]):
            raise ValueError("packed CSR row count is inconsistent after prune")
        self._features_rest = torch.empty(0)
        self._csa_set_packed_param(new_packed, new_state, new_gradient)

    @torch.no_grad()
    def csa_begin_probe_packed(self):
        """Probe without materializing a dense tensor.

        Grows the CSR buffer by exactly one band per eligible Gaussian, with the
        new rows zero-valued and differentiable. Rendering that through the
        mixed-order rasterizer makes the gradient of those rows the next-band
        zero-point response, so the probe costs one extra band per Gaussian
        (3 rows where most points sit at degree 0) instead of the full
        rest_coeff_count(L) width.
        """
        levels = self.csa_levels.long()
        dev = levels.device
        N = levels.shape[0]
        probe_levels = torch.clamp(levels + 1, max=self.csa_chain_cap)
        len_old = rest_prefix_tensor(levels)
        len_new = rest_prefix_tensor(probe_levels)

        row_ptr = torch.zeros(N + 1, dtype=torch.long, device=dev)
        torch.cumsum(len_new, dim=0, out=row_ptr[1:])
        packed = torch.zeros(int(row_ptr[-1].item()), 3, device=dev)

        T_old = self._sh_packed.shape[0] if self._sh_packed is not None else 0
        if T_old > 0:
            g_old = torch.repeat_interleave(torch.arange(N, device=dev), len_old)
            local_old = torch.arange(T_old, device=dev) - self._sh_row_ptr[g_old]
            packed[row_ptr[g_old] + local_old] = self._sh_packed.data
        packed.requires_grad_(True)

        self._csa_probe_packed = packed
        self._csa_probe_levels = probe_levels.to(torch.int32)
        self._csa_probe_row_ptr = row_ptr
        self._csa_probe_len_old = len_old
        self._csa_probe_saved_deg = self.active_sh_degree
        self._csa_probe_saved_deg_t = self.active_sh_degree_t
        self.active_sh_degree = self.max_sh_degree
        self.active_sh_degree_t = self.max_sh_degree_t
        return packed

    @torch.no_grad()
    def csa_end_probe_packed(self):
        """Tear down the transient packed CSR probe buffer and restore active degrees."""
        self._csa_probe_packed = None
        self._csa_probe_levels = None
        self._csa_probe_row_ptr = None
        self._csa_probe_len_old = None
        self.active_sh_degree = self._csa_probe_saved_deg
        self.active_sh_degree_t = getattr(
            self, "_csa_probe_saved_deg_t", self.active_sh_degree_t)

    @torch.no_grad()
    def csa_probe_next_band_grad(self, buf):
        """Scatter newly added band gradients into the caller-sized buffer."""
        grad = None if self._csa_probe_packed is None else self._csa_probe_packed.grad
        if grad is None:
            return buf
        dev = grad.device
        N = self.csa_levels.shape[0]
        len_old = self._csa_probe_len_old
        len_new = rest_prefix_tensor(self._csa_probe_levels)
        n_new = len_new - len_old                       # rows of the next band, or 0 at the cap
        total = int(n_new.sum().item())
        if total == 0:
            return buf
        g = torch.repeat_interleave(torch.arange(N, device=dev), n_new)
        # offset of each new row within its Gaussian's new block
        block_start = torch.cumsum(n_new, dim=0) - n_new
        off = torch.arange(total, device=dev) - block_start[g]
        src = self._csa_probe_row_ptr[:-1][g] + len_old[g] + off
        buf[g, off, :] = grad[src]
        return buf

    @torch.no_grad()
    def csa_begin_probe(self):
        """Attach a full-width dense rest (active from packed, next bands zero,
        requires_grad) so one backward yields every candidate band's zero-point
        gradient.  Returns the leaf whose .grad the caller reads."""
        N = self.csa_levels.shape[0]
        Rfull = rest_coeff_count(self.csa_chain_cap)
        dense = torch.zeros(N, Rfull, 3, device=self._features_dc.device)
        if self._sh_active_R > 0 and self._sh_packed is not None and self._sh_packed.shape[0] > 0:
            dense[:, :self._sh_active_R, :] = self._csa_unpack_to_dense().detach()
        dense.requires_grad_(True)
        self._csa_probe_rest = dense
        self._csa_probe_saved_deg = self.active_sh_degree
        self._csa_probe_saved_deg_t = self.active_sh_degree_t
        self.active_sh_degree = self.max_sh_degree
        self.active_sh_degree_t = self.max_sh_degree_t
        return dense

    @torch.no_grad()
    def csa_end_probe(self):
        """Tear down the transient dense probe buffer and restore active degrees."""
        self._csa_probe_rest = None
        self.active_sh_degree = self._csa_probe_saved_deg
        self.active_sh_degree_t = getattr(
            self, "_csa_probe_saved_deg_t", self.active_sh_degree_t)

    @torch.no_grad()
    def csa_dense_rest_for_save(self):
        """Full (N, rest_coeff_count(L), 3) dense rest for PLY export."""
        N = self.csa_levels.shape[0]
        Rfull = rest_coeff_count(self.csa_chain_cap)
        dense = torch.zeros(N, Rfull, 3, device=self._features_dc.device)
        if self._sh_active_R > 0 and self._sh_packed is not None and self._sh_packed.shape[0] > 0:
            dense[:, :self._sh_active_R, :] = self._csa_unpack_to_dense().detach()
        return dense
