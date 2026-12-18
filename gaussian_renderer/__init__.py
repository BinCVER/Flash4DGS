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

import torch
import math
from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
from scene.gaussian_model import GaussianModel
from utils.sh_utils import C0 as SH_C0, eval_sh

# The stock rasterizer still stops after band 5. FastGS advertises its own
# native cap at import time; older FastGS builds retain the differentiable
# Torch fallback below instead of silently dropping higher bands.
CUDA_SH_MAX_DEGREE = 5
FASTGS_NATIVE_SH_MAX_DEGREE = CUDA_SH_MAX_DEGREE
FASTGS_PER_GAUSSIAN_SH_AVAILABLE = False
FASTGS_PACKED_CSR_AVAILABLE = False
FASTGS_INFERENCE_AVAILABLE = False

PACKED_RASTERIZER_AVAILABLE = False

try:
    # Flash4DGS CUDA rasterizer (in-kernel 4D slicing, zero-point band probes,
    # Compact Prefix Storage (CPS), and pre-baked forward-only 4D inference).
    try:
        import flash4dgs_rasterizer as _fastgs_rasterization
    except ImportError:
        import diff_gaussian_rasterization_fastgs as _fastgs_rasterization
    FastGSRasterizationSettings = (
        _fastgs_rasterization.GaussianRasterizationSettings
    )
    FastGSRasterizer = _fastgs_rasterization.GaussianRasterizer
    FASTGS_NATIVE_SH_MAX_DEGREE = int(
        getattr(
            _fastgs_rasterization,
            "NATIVE_SH_MAX_DEGREE",
            CUDA_SH_MAX_DEGREE,
        )
    )
    FASTGS_PER_GAUSSIAN_SH_AVAILABLE = bool(
        getattr(
            _fastgs_rasterization,
            "PER_GAUSSIAN_SH_AVAILABLE",
            False,
        )
    )
    FASTGS_PACKED_CSR_AVAILABLE = bool(
        getattr(
            _fastgs_rasterization,
            "PACKED_CSR_SH_AVAILABLE",
            False,
        )
    )
    FASTGS_INFERENCE_AVAILABLE = bool(
        getattr(
            _fastgs_rasterization,
            "INFERENCE_RENDER_AVAILABLE",
            False,
        )
    )
    FASTGS_RASTERIZER_AVAILABLE = True
except Exception:
    FASTGS_RASTERIZER_AVAILABLE = False

FLASH4DGS_RASTERIZER_AVAILABLE = FASTGS_RASTERIZER_AVAILABLE
FLASH4DGS_NATIVE_SH_MAX_DEGREE = FASTGS_NATIVE_SH_MAX_DEGREE
FLASH4DGS_PER_GAUSSIAN_SH_AVAILABLE = FASTGS_PER_GAUSSIAN_SH_AVAILABLE
FLASH4DGS_CPS_AVAILABLE = FASTGS_PACKED_CSR_AVAILABLE
FLASH4DGS_INFERENCE_AVAILABLE = FASTGS_INFERENCE_AVAILABLE


def _finalize_render_image(rendered_image, clamp_output):
    """Apply the caller's resolved display-range policy."""
    return rendered_image.clamp(0, 1) if clamp_output else rendered_image


def _resolve_clamp_output(fastgs, clamp_output):
    """Keep each backbone's native training range unless explicitly overridden."""
    if clamp_output is not None:
        return bool(clamp_output)
    return not fastgs


def _fastgs_dense_sh(pc):
    """Return FastGS-compatible dense SH, including packed/probe CSR storage.

    Fallback for FastGS builds without the CSR kernel and for the paths that
    address dense rows (see ``_fastgs_packed_csr_inputs``).  Expanding here is
    less memory-efficient than reading the CSR buffer in the kernel, but it
    preserves the requested backbone instead of silently rendering a FastGS
    model with the stock backend.  ``index_add`` is differentiable, so packed
    probe gradients still flow to the CSR leaf.
    """
    if getattr(pc, "csa_storage", "dense") != "packed":
        return pc.get_features_rest

    dense_probe = getattr(pc, "_csa_probe_rest", None)
    if dense_probe is not None:
        return dense_probe

    packed, _, row_ptr = pc.csa_render_tensors()
    n = pc.get_xyz.shape[0]
    width = (pc.active_sh_degree + 1) ** 2 - 1
    if width == 0 or packed is None or packed.shape[0] == 0:
        return torch.zeros(n, width, 3, dtype=pc.get_xyz.dtype,
                           device=pc.get_xyz.device)

    row_ptr = row_ptr.long()
    lengths = row_ptr[1:] - row_ptr[:-1]
    gaussian = torch.repeat_interleave(
        torch.arange(n, device=row_ptr.device), lengths)
    local_row = torch.arange(packed.shape[0], device=row_ptr.device) - row_ptr[gaussian]
    if bool((local_row >= width).any()):
        raise RuntimeError("packed SH rows exceed FastGS active SH width")
    dense = torch.zeros(n * width, 3, dtype=packed.dtype, device=packed.device)
    dense = dense.index_add(0, gaussian * width + local_row, packed)
    return dense.view(n, width, 3)


def _fastgs_packed_csr_inputs(pc, native_sh, probe_next_band, has_trial,
                              sh_degrees_override):
    """(rows, uint8 levels, int32 row_ptr) for the native CSR kernel, else None.

    A packed model is drawn straight from its CSR buffer: only the active rows
    reach the kernel and the dense (N, R, 3) tensor is never rebuilt.  Builds
    without the CSR kernel and the paths that address dense rows (compact
    trials, degree overrides, the dense probe leaf) keep ``_fastgs_dense_sh``.
    The levels always come with the offsets they were built from: a level above
    the stored prefix would read the next Gaussian's rows.
    """
    if not (FASTGS_PACKED_CSR_AVAILABLE and native_sh
            and getattr(pc, "csa_storage", "dense") == "packed"):
        return None
    if has_trial or sh_degrees_override is not None \
            or getattr(pc, "_csa_probe_rest", None) is not None:
        return None
    if pc._csa_probe_packed is not None:
        rows, levels, row_ptr = (
            pc._csa_probe_packed, pc._csa_probe_levels, pc._csa_probe_row_ptr)
    elif probe_next_band or pc._sh_packed is None:
        return None
    else:
        rows, levels, row_ptr = pc._sh_packed, pc.csa_levels, pc._sh_row_ptr
    # The model keeps long offsets; convert once per index, not per frame.
    cached = getattr(pc, "_fastgs_csr_index", None)
    if cached is None or cached[0] is not row_ptr or cached[1] is not levels:
        cached = (row_ptr, levels,
                  levels.to(torch.uint8).contiguous(),
                  row_ptr.to(torch.int32).contiguous())
        pc._fastgs_csr_index = cached
    return rows, cached[2], cached[3]


def _fastgs_uses_hybrid_sh(pc, pipe, override_color):
    """Whether an older FastGS build needs the Torch high-band fallback."""
    return (
        override_color is None
        and int(pc.active_sh_degree) > FASTGS_NATIVE_SH_MAX_DEGREE
        and not getattr(pipe, "python_sh_highdeg", False)
        and not getattr(pipe, "convert_SHs_python", False)
    )


def _validate_fastgs_sh_degrees_override(pc, sh_degrees_override):
    """Validate an ephemeral dense FastGS per-Gaussian degree map.

    The override is an evaluation-only rasterizer input.  It never replaces or
    mutates ``pc.csa_levels``.  Requiring the exact CUDA ABI here avoids a
    silent device/dtype copy whose lifetime could otherwise differ from the
    caller's immutable audit snapshot.
    """
    if not torch.is_tensor(sh_degrees_override):
        raise TypeError(
            "FastGS SH degree override must be a torch.Tensor")
    if getattr(pc, "csa_storage", "dense") != "dense":
        raise ValueError(
            "FastGS SH degree override requires dense CSA storage")
    n = int(pc.get_xyz.shape[0])
    if sh_degrees_override.ndim != 1 \
            or int(sh_degrees_override.numel()) != n:
        raise ValueError(
            "FastGS SH degree override must have shape (N,)")
    if sh_degrees_override.dtype != torch.uint8:
        raise TypeError(
            "FastGS SH degree override must use torch.uint8")
    if sh_degrees_override.device != pc.get_xyz.device:
        raise ValueError(
            "FastGS SH degree override and Gaussian parameters must "
            "share a device")
    if not sh_degrees_override.is_contiguous():
        raise ValueError(
            "FastGS SH degree override must be contiguous")

    active_degree = int(pc.active_sh_degree)
    max_degree = int(pc.max_sh_degree)
    native_degree = int(FASTGS_NATIVE_SH_MAX_DEGREE)
    supported_degree = min(active_degree, max_degree, native_degree)
    if sh_degrees_override.numel() \
            and int(sh_degrees_override.max().item()) > supported_degree:
        raise ValueError(
            "FastGS SH degree override exceeds the active/native degree "
            f"limit {supported_degree}")
    return sh_degrees_override


def _fastgs_native_sh_degrees(
        pc, csa_probe_next_band=False, native_sh=True,
        sh_degrees_override=None):
    """Return dense per-Gaussian degree metadata for the native FastGS kernel.

    Coefficients remain in the ordinary dense ``(N, R, 3)`` tensor. The uint8
    side tensor merely tells each CUDA preprocessing thread how many of those
    rows are active. A probe exposes exactly one additional band without
    mutating the committed levels.
    """
    if sh_degrees_override is not None:
        if csa_probe_next_band:
            raise ValueError(
                "FastGS SH degree override and next-band probe are "
                "mutually exclusive")
        if not native_sh:
            raise ValueError(
                "FastGS SH degree override requires native CUDA SH "
                "evaluation")
        if not FASTGS_PER_GAUSSIAN_SH_AVAILABLE:
            raise RuntimeError(
                "FastGS SH degree override requires a native "
                "per-Gaussian SH extension")
        return _validate_fastgs_sh_degrees_override(
            pc, sh_degrees_override)

    if not native_sh or not FASTGS_PER_GAUSSIAN_SH_AVAILABLE:
        return None
    levels = getattr(pc, "csa_levels", None)
    if levels is None:
        return None
    n = pc.get_xyz.shape[0]
    if levels.ndim != 1 or levels.numel() != n:
        raise ValueError(
            "csa_levels must contain one degree for every Gaussian")
    if levels.device != pc.get_xyz.device:
        raise ValueError("csa_levels and Gaussian parameters must share a device")
    if csa_probe_next_band and getattr(pc, "csa_units", None) is not None:
        # Split band-order probe: open every row (inactive rows are zero, so
        # the image is unchanged) to expose each inactive unit's response.
        return torch.full_like(
            levels, int(getattr(pc, "csa_chain_cap", pc.max_sh_degree)),
            dtype=torch.uint8).contiguous()
    if csa_probe_next_band:
        # The probe cap is the BAND CHAIN maximum: on the 4D chain that is
        # 3 angular bands + the temporal blocks (levels 4..5), which the
        # kernel splits back into (angular degree, temporal blocks).
        return (
            levels.to(torch.int16)
            .add(1)
            .clamp_max(int(getattr(pc, "csa_chain_cap", pc.max_sh_degree)))
            .to(torch.uint8)
            .contiguous()
        )
    if levels.dtype != torch.uint8:
        levels = levels.to(torch.uint8)
    return levels.contiguous()


def _fastgs_dense_probe_degree(pc):
    """Validate and return the global degree for a dense next-band probe.

    This is deliberately stricter than the legacy counterfactual probe.  It is
    a native-FastGS, dense-storage path intended to piggyback on the ordinary
    training render/backward.  The per-Gaussian degree map opens only ``d+1``;
    the global degree merely keeps the full SH0--max dense stride visible to
    the CUDA backward while ``pc.active_sh_degree`` remains untouched.
    """
    if getattr(pc, "csa_storage", "dense") != "dense":
        raise ValueError(
            "FastGS dense next-band probe requires dense CSA storage")
    if not FASTGS_PER_GAUSSIAN_SH_AVAILABLE:
        raise RuntimeError(
            "FastGS dense next-band probe requires the native "
            "per-Gaussian SH extension")

    # On the 4D chain the "degree" is the linearized band level; the cap is
    # 3 angular bands + the temporal blocks, and the kernel-facing global
    # degree stays the ANGULAR max (settings carry sh_degree_t separately).
    chain_cap = int(getattr(pc, "csa_chain_cap", pc.max_sh_degree))
    active_level = int(getattr(pc, "csa_active_level", pc.active_sh_degree))
    max_degree = int(pc.max_sh_degree)
    if active_level < 0 or active_level > chain_cap:
        raise ValueError(
            "FastGS dense next-band probe has an invalid active SH degree")
    if max_degree > int(FASTGS_NATIVE_SH_MAX_DEGREE):
        raise RuntimeError(
            "FastGS dense next-band probe exceeds the native SH degree "
            f"limit {FASTGS_NATIVE_SH_MAX_DEGREE}")

    levels = getattr(pc, "csa_levels", None)
    n = int(pc.get_xyz.shape[0])
    if levels is None or levels.ndim != 1 or int(levels.numel()) != n:
        raise ValueError(
            "FastGS dense next-band probe requires one committed degree "
            "per Gaussian")
    if levels.device != pc.get_xyz.device:
        raise ValueError(
            "csa_levels and Gaussian parameters must share a device")
    if levels.numel() and (
            int(levels.min().item()) < 0
            or int(levels.max().item()) > active_level):
        raise ValueError(
            "committed csa_levels exceed the active SH degree")

    from utils.fourdsh import rest_coeff_count
    rest = pc.get_features_rest
    width = rest_coeff_count(chain_cap)
    if rest.ndim != 3 or int(rest.shape[0]) != n \
            or int(rest.shape[1]) < width or int(rest.shape[2]) != 3:
        raise ValueError(
            f"FastGS dense next-band probe needs dense (N,{width},3) "
            "SH storage")

    # Opening a nonzero candidate would change the training image and make the
    # gradient a finite-coefficient update rather than the intended zero-point
    # probe.  Check the exact invariant before entering the CUDA rasterizer.
    from utils.fourdsh import band_chain
    chain = band_chain()
    if chain is None:
        row_bands = torch.floor(torch.sqrt(
            torch.arange(
                width, device=rest.device, dtype=torch.float32) + 1
        )).to(torch.int16)
    else:
        row_bands = torch.cat([
            torch.full((c,), l + 1, device=rest.device, dtype=torch.int16)
            for l, c in enumerate(chain)])[:width]
    candidate = (
        row_bands.unsqueeze(0)
        == levels.to(torch.int16).unsqueeze(1) + 1)
    candidate &= levels.to(torch.int16).unsqueeze(1) < chain_cap
    if bool(torch.count_nonzero(
            rest.detach()[candidate.unsqueeze(-1).expand(
                -1, -1, 3)]).item()):
        raise ValueError(
            "FastGS dense next-band probe requires every candidate "
            "coefficient to be exactly zero")
    return max_degree


def _fastgs_high_owners(pc, device, csa_probe_next_band=False):
    """Cached high-order owners and their committed/probed effective levels."""
    n = pc.get_xyz.shape[0]
    levels = getattr(pc, "csa_levels", None)
    if levels is None:
        key = (
            "uniform", n, str(device), int(pc.active_sh_degree),
            bool(csa_probe_next_band), int(pc.max_sh_degree))
        effective = min(
            int(pc.active_sh_degree) + int(bool(csa_probe_next_band)),
            int(pc.max_sh_degree))
        source = None
    else:
        if levels.ndim != 1 or levels.numel() != n:
            raise ValueError(
                "csa_levels must contain one degree for every Gaussian")
        if levels.device != device:
            levels = levels.to(device=device)
        key = (
            "mixed", id(levels), int(levels.data_ptr()),
            int(getattr(levels, "_version", 0)), n, str(device),
            bool(csa_probe_next_band), int(pc.max_sh_degree))
        effective = None
        source = levels

    # Level maps change only at a promotion/topology event, not per view.
    # Caching the dynamic nonzero result avoids a GPU synchronization and a
    # full-N uint8->int64 conversion on every training render.
    cache = getattr(pc, "_fastgs_hybrid_owner_cache", None)
    slot = "probe" if csa_probe_next_band else "committed"
    if isinstance(cache, dict):
        entry = cache.get(slot)
        if entry is not None and entry[0] == key:
            return entry[1], entry[2]
    else:
        cache = {}

    if source is None:
        if effective > CUDA_SH_MAX_DEGREE:
            owners = torch.arange(n, dtype=torch.long, device=device)
            high_levels = torch.full(
                (n,), effective, dtype=torch.long, device=device)
        else:
            owners = torch.empty(0, dtype=torch.long, device=device)
            high_levels = torch.empty(0, dtype=torch.long, device=device)
    else:
        threshold = (
            CUDA_SH_MAX_DEGREE
            if csa_probe_next_band else CUDA_SH_MAX_DEGREE + 1)
        owners = (source >= threshold).nonzero(as_tuple=True)[0]
        high_levels = source[owners].long()
        if csa_probe_next_band:
            high_levels = torch.clamp(
                high_levels + 1, max=int(pc.max_sh_degree))

    cache[slot] = (key, owners, high_levels)
    pc._fastgs_hybrid_owner_cache = cache
    return owners, high_levels


def _fastgs_hybrid_sh_inputs(
        viewpoint_camera, pc, rest, csa_probe_next_band=False):
    """Evaluate only SH6+ in Torch and fold it into FastGS's native DC.

    The FastGS CUDA kernel evaluates

        Y00 * dc + sum_{l=1}^5 Y_l c_l

    before its native ``+0.5`` and lower clamp.  Replacing ``dc`` by
    ``dc + high_rgb / Y00`` therefore makes that pre-clamp expression exactly
    equal to the full SH expansion while retaining CUDA evaluation of the
    overwhelmingly common SH0--5 prefix.  Only owners whose committed (or
    probed) level reaches a high band participate in its Torch graph.
    """
    from utils.fourdsh import real_sh_basis, rest_coeff_count

    low_width = rest_coeff_count(CUDA_SH_MAX_DEGREE)
    if rest.ndim != 3 or rest.shape[0] != pc.get_xyz.shape[0] \
            or rest.shape[2] != 3 or rest.shape[1] < low_width:
        raise ValueError(
            "FastGS hybrid SH expects dense (N,R,3) storage through degree 5")

    dc_eff = pc.get_features_dc.squeeze(1)
    high_local, high_levels = _fastgs_high_owners(
        pc, rest.device, csa_probe_next_band=csa_probe_next_band)

    if high_local.numel() > 0:
        xyz = pc.get_xyz
        center = viewpoint_camera.camera_center.to(
            device=xyz.device, dtype=xyz.dtype)
        high_dirs = xyz[high_local] - center
        high_dirs = high_dirs / high_dirs.norm(
            dim=1, keepdim=True).clamp_min(1e-12)
        max_level = min(
            int(high_levels.max().item()), int(pc.max_sh_degree))

        high_lo = rest_coeff_count(CUDA_SH_MAX_DEGREE)
        high_hi = rest_coeff_count(max_level)
        if high_hi > rest.shape[1]:
            raise ValueError(
                f"SH{max_level} needs {high_hi} rest rows, "
                f"got {rest.shape[1]}")

        # Build the recurrence once for the sparse high-owner set. Calling
        # band_basis independently for SH6, SH7, and SH8 would recompute every
        # lower Legendre/trigonometric term three times. A compact support mask
        # retains exact mixed-degree semantics without evaluating any inactive
        # coefficient in the resulting einsum/autograd graph.
        basis = real_sh_basis(high_dirs, max_level)
        high_basis = basis[:, 1 + high_lo:1 + high_hi]
        row = torch.arange(
            high_hi - high_lo, device=rest.device, dtype=torch.long)
        active_rows = row[None, :] < (
            (high_levels.long() + 1).square() - 1 - high_lo
        )[:, None]
        high_basis = high_basis * active_rows.to(high_basis.dtype)
        contribution = torch.einsum(
            "nr,nrc->nc", high_basis,
            rest[high_local, high_lo:high_hi, :])
        # The out-of-place index_add keeps gradients to coefficients and to the
        # view direction (hence xyz) while leaving low-level owners untouched.
        dc_eff = dc_eff.index_add(
            0, high_local, contribution / SH_C0)

    # Keep the original contiguous row stride. FastGS receives ``M`` from the
    # tensor's second dimension and degree=5 makes it read/write only rows
    # 0..34. Slicing an SH8 tensor to 35 rows would be non-contiguous, causing
    # the extension's internal ``contiguous()`` calls to copy every Gaussian's
    # low prefix on every render -- far more expensive than leaving the unused
    # high rows in the native tensor.
    return dc_eff.unsqueeze(1), rest


def _fastgs_trial_layout(pc, trial_owners, trial_bands, device):
    """Validate/cache the immutable owner-band layout of one private trial."""
    owners = torch.as_tensor(
        trial_owners, dtype=torch.long, device=device).flatten()
    bands = torch.as_tensor(
        trial_bands, dtype=torch.long, device=device).flatten()
    if owners.numel() != bands.numel():
        raise ValueError("FastGS trial owners and bands differ in length")

    key = (
        id(owners), int(owners.data_ptr()),
        int(getattr(owners, "_version", 0)),
        id(bands), int(bands.data_ptr()),
        int(getattr(bands, "_version", 0)),
        int(pc.get_xyz.shape[0]), int(pc.max_sh_degree), str(device))
    cached = getattr(pc, "_fastgs_trial_layout_cache", None)
    if isinstance(cached, tuple) and cached[0] == key:
        return cached[1]

    if owners.numel() and (
            int(owners.min().item()) < 0
            or int(owners.max().item()) >= pc.get_xyz.shape[0]):
        raise ValueError("FastGS trial owner is outside the Gaussian array")
    if owners.unique().numel() != owners.numel():
        raise ValueError("FastGS trial owners must be unique")
    max_width = 0
    groups = []
    if bands.numel():
        if int(bands.min().item()) <= 0 \
                or int(bands.max().item()) > int(pc.max_sh_degree):
            raise ValueError("FastGS trial band is outside the model range")
        for band in bands.unique().tolist():
            positions = (bands == int(band)).nonzero(as_tuple=True)[0]
            width = 2 * int(band) + 1
            groups.append(
                (int(band), positions, owners[positions], width))
            max_width = max(max_width, width)
    layout = {
        "owners": owners,
        "bands": bands,
        "owner_list": tuple(int(owner) for owner in owners.tolist()),
        "groups": tuple(groups),
        "max_width": int(max_width),
    }
    pc._fastgs_trial_layout_cache = (key, layout)
    return layout


def _fastgs_trial_dc_overlay(
        viewpoint_camera, pc, dc, trial_owners, trial_bands, trial_values,
        trial_enabled=None, trial_owner_mask=None, detach_base=False):
    """Fold a compact private SH band into DC without expanding base colors.

    ``trial_values`` is indexed by cohort position, not Gaussian id. The
    persistent model remains the band-off base; only enabled cohort responses
    are added. This is the FastGS equivalent of ``compact_trial_point_colors``:
    its SH basis work is O(K), with only the unavoidable N-by-3 DC overlay
    materialized for the native rasterizer.
    """
    from utils.fourdsh import band_basis

    device = dc.device
    layout = _fastgs_trial_layout(
        pc, trial_owners, trial_bands, device)
    owners = layout["owners"]
    values = torch.as_tensor(trial_values, device=device)
    if values.ndim != 3 or values.shape[0] != owners.numel() \
            or values.shape[2] != 3:
        raise ValueError(
            "FastGS trial values must have shape (owners,width,3)")
    if layout["max_width"] > values.shape[1]:
        raise ValueError("FastGS trial values are narrower than a band")

    owner_list = layout["owner_list"]
    cohort_set = set(owner_list)
    if trial_enabled is None:
        enabled_set = cohort_set
    else:
        enabled_set = {int(owner) for owner in trial_enabled}
        if not enabled_set.issubset(cohort_set):
            raise ValueError(
                "enabled FastGS trial owners must be a cohort subset")
    if trial_owner_mask is not None:
        owner_mask = torch.as_tensor(
            trial_owner_mask, dtype=values.dtype,
            device=device).flatten()
        if owner_mask.shape != owners.shape:
            raise ValueError(
                "FastGS trial owner mask has the wrong shape")
    else:
        owner_mask = None

    dc_eff = dc.squeeze(1)
    if not enabled_set:
        return dc_eff.unsqueeze(1)
    enabled_position = None
    if trial_enabled is not None:
        enabled_position = torch.as_tensor(
            [owner in enabled_set for owner in owner_list],
            dtype=torch.bool, device=device)

    xyz = pc.get_xyz.detach() if detach_base else pc.get_xyz
    center = viewpoint_camera.camera_center.to(
        device=xyz.device, dtype=xyz.dtype)
    directions = xyz[owners] - center
    directions = directions / directions.norm(
        dim=1, keepdim=True).clamp_min(1e-12)

    for band, all_positions, all_band_owners, width in layout["groups"]:
        if enabled_position is None:
            positions = all_positions
            band_owners = all_band_owners
        else:
            keep = enabled_position[all_positions]
            positions = all_positions[keep]
            band_owners = all_band_owners[keep]
            if positions.numel() == 0:
                continue
        basis = band_basis(directions[positions], int(band))
        response = torch.einsum(
            "nk,nkc->nc", basis, values[positions, :width, :])
        if owner_mask is not None:
            response = response * owner_mask[positions, None]
        dc_eff = dc_eff.index_add(
            0, band_owners, response / SH_C0)
    return dc_eff.unsqueeze(1)


def _fastgs_sh_inputs(
        viewpoint_camera, pc, pipe, override_color,
        csa_probe_next_band=False, preserve_dense_storage=False,
        packed_sh=None):
    """Prepare FastGS color inputs with native, hybrid, and reference modes."""
    if override_color is not None:
        return None, None, override_color
    if packed_sh is not None:
        # Native CSR kernel: the stored active rows go to CUDA as they are.
        return pc.get_features_dc, packed_sh, None

    dc = pc.get_features_dc
    rest = _fastgs_dense_sh(pc)
    active_degree = int(pc.active_sh_degree)
    # Dense checkpoints retain max-degree storage while rendering may still be
    # at a lower degree. Packed storage is already expanded to this width. Once
    # the hybrid path is active, retain the original contiguous max-degree
    # stride: CUDA accepts M > rows(degree=5), and slicing would copy a large
    # dense prefix every frame.
    width = (pc.active_sh_degree + 1) ** 2 - 1
    if getattr(pc, "gaussian_dim", 3) == 4:
        # 4DSH: the active prefix additionally covers the active temporal
        # blocks (16 rows each, laid out after the 15 angular rest rows).
        width += 16 * int(pc.active_sh_degree_t)
    if rest is not None and rest.shape[1] != width \
            and not preserve_dense_storage \
            and active_degree <= CUDA_SH_MAX_DEGREE:
        rest = rest[:, :width, :].contiguous()

    full_torch_reference = getattr(pipe, "python_sh_highdeg", False)
    if full_torch_reference or getattr(pipe, "convert_SHs_python", False):
        features = torch.cat((dc, rest), dim=1)
        dirs = pc.get_xyz - viewpoint_camera.camera_center
        dirs = dirs / dirs.norm(dim=1, keepdim=True).clamp_min(1e-12)
        if full_torch_reference or active_degree > 4:
            from utils.fourdsh import real_sh_basis
            basis = real_sh_basis(dirs, active_degree)
            sh2rgb = torch.einsum(
                "nc,nck->nk", basis, features[:, :basis.shape[1], :])
        else:
            shs_view = features.transpose(1, 2)
            sh2rgb = eval_sh(active_degree, shs_view, dirs)
        return None, None, torch.clamp_min(sh2rgb + 0.5, 0.0)

    if active_degree > FASTGS_NATIVE_SH_MAX_DEGREE:
        dc_eff, low_rest = _fastgs_hybrid_sh_inputs(
            viewpoint_camera, pc, rest,
            csa_probe_next_band=csa_probe_next_band)
        return dc_eff, low_rest, None

    return dc, rest, None


def _python_sh_colors(viewpoint_camera, pc):
    """Legacy torch SH evaluation at the model's active, not storage, width."""
    width = (pc.active_sh_degree + 1) ** 2
    features = pc.get_features[:, :width, :]
    if features.shape[1] != width:
        raise ValueError(
            f"active SH degree {pc.active_sh_degree} needs {width} rows, "
            f"model exposes {features.shape[1]}")
    shs_view = features.transpose(1, 2).contiguous()
    directions = pc.get_xyz - viewpoint_camera.camera_center
    directions = directions / directions.norm(
        dim=1, keepdim=True).clamp_min(1e-12)
    return torch.clamp_min(
        eval_sh(pc.active_sh_degree, shs_view, directions) + 0.5, 0.0)


def render_fastgs(viewpoint_camera, pc: GaussianModel, pipe, bg_color: torch.Tensor,
                  scaling_modifier=1.0, override_color=None, use_trained_exp=False,
                  metric_map=None, get_flag=None, clamp_output=False,
                  csa_probe_next_band=False, trial_owners=None,
                  trial_bands=None, trial_values=None, trial_enabled=None,
                  trial_owner_mask=None, detach_base=False,
                  sh_degrees_override=None,
                  csa_dense_probe_next_band=False,
                  screenspace_points=None, want_visibility=True):
    """FastGS rasterizer path, wrapped to this repo's render() contract.

    Differences the callers must not have to know about: the screen-space tensor
    is (N, 4) because FastGS accumulates an absolute gradient alongside the usual
    one (AbsGS); `mult` is a required setting; and the kernel returns
    per-Gaussian metric counts instead of a depth buffer, so "depth" is reported
    as None rather than a zero image that would silently feed the depth-L1 term.
    """
    # Throughput measurement passes a buffer in so the allocation sits outside
    # the timed region, which is where the baseline we compare against puts it
    # (SpacetimeGaussians renderer/__init__.py:291, before its first
    # synchronize). The kernel never reads this buffer -- means2D is not among
    # the arguments handed to the rasterizer -- so one buffer serves every frame.
    if screenspace_points is None:
        screenspace_points = torch.zeros((pc.get_xyz.shape[0], 4), dtype=pc.get_xyz.dtype,
                                         requires_grad=True, device="cuda") + 0
        try:
            screenspace_points.retain_grad()
        except Exception:
            pass

    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)
    if metric_map is None:
        metric_map = torch.zeros(
            int(viewpoint_camera.image_height) * int(viewpoint_camera.image_width),
            dtype=torch.int, device="cuda")

    trial_fields = (trial_owners, trial_bands, trial_values)
    has_trial = any(value is not None for value in trial_fields)
    if has_trial and not all(value is not None for value in trial_fields):
        raise ValueError(
            "FastGS compact trial needs owners, bands, and values together")
    if has_trial and override_color is not None:
        raise ValueError(
            "FastGS compact trial cannot be combined with override_color")
    if not has_trial and (
            trial_enabled is not None or trial_owner_mask is not None):
        raise ValueError(
            "FastGS trial enabled/mask requires a complete compact trial")
    if has_trial and csa_probe_next_band:
        raise ValueError(
            "FastGS compact trial and next-band probe are mutually exclusive")
    if csa_dense_probe_next_band and csa_probe_next_band:
        raise ValueError(
            "FastGS dense and legacy next-band probe modes are mutually "
            "exclusive")
    if csa_dense_probe_next_band and has_trial:
        raise ValueError(
            "FastGS dense next-band probe and compact trial are mutually "
            "exclusive")
    if csa_dense_probe_next_band and override_color is not None:
        raise ValueError(
            "FastGS dense next-band probe cannot use override_color")
    if csa_dense_probe_next_band and detach_base:
        raise ValueError(
            "FastGS dense next-band probe cannot detach the base graph")
    if csa_dense_probe_next_band and (
            getattr(pipe, "python_sh_highdeg", False)
            or getattr(pipe, "convert_SHs_python", False)):
        raise ValueError(
            "FastGS dense next-band probe requires native CUDA SH "
            "evaluation")
    dense_probe_degree = (
        _fastgs_dense_probe_degree(pc)
        if csa_dense_probe_next_band else None)
    probe_next_band = bool(
        csa_probe_next_band or csa_dense_probe_next_band)
    if sh_degrees_override is not None:
        if override_color is not None:
            raise ValueError(
                "FastGS SH degree override cannot be combined with "
                "override_color")
        if has_trial or trial_enabled is not None \
                or trial_owner_mask is not None:
            raise ValueError(
                "FastGS SH degree override cannot be combined with a "
                "compact trial")
        if probe_next_band:
            raise ValueError(
                "FastGS SH degree override and next-band probe are "
                "mutually exclusive")

    hybrid_sh = _fastgs_uses_hybrid_sh(pc, pipe, override_color)
    native_sh = (
        override_color is None
        and not getattr(pipe, "python_sh_highdeg", False)
        and not getattr(pipe, "convert_SHs_python", False)
        and not hybrid_sh
    )
    sh_degrees = _fastgs_native_sh_degrees(
        pc,
        csa_probe_next_band=probe_next_band,
        native_sh=native_sh,
        sh_degrees_override=sh_degrees_override,
    )
    packed_sh = sh_row_ptr = None
    packed_csr = _fastgs_packed_csr_inputs(
        pc, native_sh, probe_next_band, has_trial, sh_degrees_override)
    if packed_csr is not None:
        packed_sh, sh_degrees, sh_row_ptr = packed_csr
    is4d = getattr(pc, "gaussian_dim", 3) == 4
    if is4d and override_color is None and (hybrid_sh or not native_sh):
        # override_color renders (CSA joint gate, probes with precomputed
        # colors) never touch SH and stay legal on 4D.
        raise ValueError(
            "the FastGS 4D path evaluates 4DSH natively in CUDA; disable "
            "Python/hybrid SH conversion")
    settings_kwargs = dict(
        image_height=int(viewpoint_camera.image_height),
        image_width=int(viewpoint_camera.image_width),
        tanfovx=tanfovx, tanfovy=tanfovy, bg=bg_color,
        scale_modifier=scaling_modifier,
        viewmatrix=viewpoint_camera.world_view_transform,
        projmatrix=viewpoint_camera.full_proj_transform,
        sh_degree=(dense_probe_degree
                   if dense_probe_degree is not None
                   else (CUDA_SH_MAX_DEGREE
                         if hybrid_sh else pc.active_sh_degree)),
        campos=viewpoint_camera.camera_center,
        mult=float(getattr(pc, "fastgs_mult", 0.5)),
        prefiltered=False, debug=pipe.debug,
        get_flag=get_flag, metric_map=metric_map)
    if "sh_degrees" in getattr(FastGSRasterizationSettings, "_fields", ()):
        settings_kwargs["sh_degrees"] = sh_degrees
    elif sh_degrees is not None:
        raise RuntimeError(
            "per-Gaussian FastGS SH requested, but the installed Python "
            "wrapper is stale; rebuild external/fastgs-rast")
    if sh_row_ptr is not None:
        settings_kwargs["sh_row_ptr"] = sh_row_ptr
    if is4d:
        if "timestamp" not in getattr(FastGSRasterizationSettings, "_fields", ()):
            raise RuntimeError(
                "FastGS 4D requested, but the installed Python wrapper is "
                "stale; rebuild external/fastgs-rast")
        settings_kwargs.update(
            timestamp=float(getattr(viewpoint_camera, "time", 0.0)),
            time_duration=float(pc.time_duration[1] - pc.time_duration[0]),
            # The dense next-band probe opens per-Gaussian level d+1, which
            # may reach into the temporal blocks; the global caps must not
            # clamp it away.
            sh_degree_t=int(pc.max_sh_degree_t
                            if csa_dense_probe_next_band
                            else pc.active_sh_degree_t))
    mip_kernel = float(getattr(pc, "mip_kernel_size", -1.0))
    if mip_kernel >= 0.0:
        if "kernel_size" not in getattr(FastGSRasterizationSettings, "_fields", ()):
            raise RuntimeError(
                "Mip 2D filter requested, but the installed FastGS wrapper is "
                "stale; rebuild external/fastgs-rast")
        settings_kwargs["kernel_size"] = mip_kernel
    mip_filter_3D = pc.get_filter_3D() if getattr(pc, "mip_filter_3d", False) else None
    raster_settings = FastGSRasterizationSettings(**settings_kwargs)
    rasterizer = FastGSRasterizer(raster_settings=raster_settings)

    scales = rotations = cov3D_precomp = None
    if detach_base:
        with torch.no_grad():
            if pipe.compute_cov3D_python:
                cov3D_precomp = pc.get_covariance(
                    scaling_modifier).detach()
            else:
                scales = pc.get_scaling.detach()
                rotations = pc.get_rotation.detach()
            dc, shs, colors_precomp = _fastgs_sh_inputs(
                viewpoint_camera, pc, pipe, override_color,
                csa_probe_next_band=probe_next_band,
                preserve_dense_storage=csa_dense_probe_next_band,
                packed_sh=packed_sh)
            dc = None if dc is None else dc.detach()
            shs = None if shs is None else shs.detach()
            colors_precomp = (
                None if colors_precomp is None
                else colors_precomp.detach())
    else:
        if pipe.compute_cov3D_python:
            cov3D_precomp = pc.get_covariance(scaling_modifier)
        else:
            scales, rotations = pc.get_scaling, pc.get_rotation
        dc, shs, colors_precomp = _fastgs_sh_inputs(
            viewpoint_camera, pc, pipe, override_color,
            csa_probe_next_band=probe_next_band,
            preserve_dense_storage=csa_dense_probe_next_band,
            packed_sh=packed_sh)

    if has_trial:
        if colors_precomp is not None or dc is None or shs is None:
            raise ValueError(
                "FastGS compact trial requires native/hybrid SH inputs; "
                "disable Python SH conversion")
        dc = _fastgs_trial_dc_overlay(
            viewpoint_camera, pc, dc, trial_owners, trial_bands,
            trial_values, trial_enabled=trial_enabled,
            trial_owner_mask=trial_owner_mask,
            detach_base=detach_base)

    means3D = pc.get_xyz.detach() if detach_base else pc.get_xyz
    opacity = pc.get_opacity.detach() if detach_base else pc.get_opacity

    ts = scales_t = rotations_r = None
    if is4d:
        ts = pc.get_t
        scales_t = pc.get_scaling_t
        rotations_r = pc.get_rotation_r
        if detach_base:
            ts, scales_t, rotations_r = (
                ts.detach(), scales_t.detach(), rotations_r.detach())

    rendered_image, radii, accum_metric_counts = rasterizer(
        means3D=means3D, means2D=screenspace_points, dc=dc, shs=shs,
        colors_precomp=colors_precomp, opacities=opacity,
        scales=scales, rotations=rotations, cov3D_precomp=cov3D_precomp,
        ts=ts, scales_t=scales_t, rotations_r=rotations_r,
        filter_3D=mip_filter_3D)

    if use_trained_exp:
        exposure = pc.get_exposure_from_name(viewpoint_camera.image_name)
        if detach_base:
            exposure = exposure.detach()
        rendered_image = torch.matmul(rendered_image.permute(1, 2, 0),
                                      exposure[:3, :3]).permute(2, 0, 1) + exposure[:3, 3, None, None]
    # --camera_tone: the colour gain of a rig camera (scene/camera_tone.py).
    # Only the training cameras carry a tone_index; the held-out camera and any
    # novel view are returned as rendered.
    camera_tone = getattr(pc, "camera_tone", None)
    if camera_tone is not None:
        tone_index = getattr(viewpoint_camera, "tone_index", -1)
        if tone_index >= 0:
            rendered_image = camera_tone(rendered_image, tone_index, detach=detach_base)
    rendered_image = _finalize_render_image(rendered_image, clamp_output)
    return {"render": rendered_image,
            "viewspace_points": screenspace_points,
            # nonzero() forces a device-to-host copy, so throughput measurement
            # asks for it to be skipped: the baseline computes only radii > 0
            # and does so after stopping its clock (renderer/__init__.py:192).
            "visibility_filter": (radii > 0).nonzero() if want_visibility else None,
            "radii": radii,
            "depth": None,
            "accum_metric_counts": accum_metric_counts}


def freeze_fastgs_render(pc: GaussianModel, pipe, bg_color: torch.Tensor,
                         scaling_modifier=1.0, bake=True):
    """Forward-only FastGS draw of a model whose parameters no longer change.

    render_fastgs rebuilds its inputs from the raw parameters on every call
    (the scale, rotation and opacity activations, the SH layout), and its
    kernel stores the blending state a backward pass reads. None of that
    depends on the frame and evaluation never runs a backward pass, so here
    the inputs are prepared once and the inference kernel is called directly;
    a 4D model's time-independent covariance terms are baked as well
    (``bake``). The returned ``render_one(viewpoint_camera)`` gives the
    (3, H, W) image that ``render_fastgs(..., clamp_output=False)["render"]``
    draws.

    Only the plain native-SH draw is frozen: probes, compact trials, colour
    and degree overrides, the Python SH and covariance paths, the trained
    exposure and the 3D mip filter stay with render_fastgs. Freeze again
    after the model changes.
    """
    if not FASTGS_INFERENCE_AVAILABLE:
        raise RuntimeError(
            "the installed FastGS extension has no inference path; rebuild "
            "external/fastgs-rast")
    if (_fastgs_uses_hybrid_sh(pc, pipe, None)
            or getattr(pipe, "python_sh_highdeg", False)
            or getattr(pipe, "convert_SHs_python", False)
            or pipe.compute_cov3D_python
            or getattr(pc, "mip_filter_3d", False)
            or getattr(pc, "_csa_probe_rest", None) is not None
            or getattr(pc, "_csa_probe_packed", None) is not None):
        raise ValueError(
            "freeze_fastgs_render draws native SH from the model's own "
            "parameters; use render_fastgs for this configuration")

    is4d = getattr(pc, "gaussian_dim", 3) == 4
    mip_kernel = float(getattr(pc, "mip_kernel_size", -1.0))
    with torch.no_grad():
        sh_degrees = _fastgs_native_sh_degrees(pc)
        sh_row_ptr = None
        packed_csr = _fastgs_packed_csr_inputs(pc, True, False, False, None)
        if packed_csr is not None:
            dc = pc.get_features_dc
            shs, sh_degrees, sh_row_ptr = packed_csr
        else:
            # Dense rows, cut to the active width once instead of per frame.
            dc, shs, _ = _fastgs_sh_inputs(None, pc, pipe, None)
        rasterizer = _fastgs_rasterization.GaussianInferenceRasterizer(
            means3D=pc.get_xyz, opacities=pc.get_opacity, dc=dc, shs=shs,
            scales=pc.get_scaling, rotations=pc.get_rotation,
            sh_degree=pc.active_sh_degree,
            mult=float(getattr(pc, "fastgs_mult", 0.5)),
            sh_degrees=sh_degrees, sh_row_ptr=sh_row_ptr,
            ts=pc.get_t if is4d else None,
            scales_t=pc.get_scaling_t if is4d else None,
            rotations_r=pc.get_rotation_r if is4d else None,
            time_duration=(float(pc.time_duration[1] - pc.time_duration[0])
                           if is4d else 1.0),
            sh_degree_t=int(pc.active_sh_degree_t) if is4d else 0,
            scale_modifier=scaling_modifier,
            kernel_size=mip_kernel if mip_kernel >= 0.0 else -1.0,
            bake=bake)

    def render_one(viewpoint_camera):
        return rasterizer(
            bg_color, viewpoint_camera.world_view_transform,
            viewpoint_camera.full_proj_transform,
            viewpoint_camera.camera_center,
            math.tan(viewpoint_camera.FoVx * 0.5),
            math.tan(viewpoint_camera.FoVy * 0.5),
            int(viewpoint_camera.image_height),
            int(viewpoint_camera.image_width),
            float(getattr(viewpoint_camera, "time", 0.0)))
    return render_one


def _use_packed_rasterizer(pc, override_color, separate_sh):
    # A packed probe is served too: it is just the CSR buffer grown by one band,
    # so the same kernel produces the next-band gradient. Only the legacy dense
    # probe leaf forces the stock rasterizer.
    return (PACKED_RASTERIZER_AVAILABLE
            and getattr(pc, "csa_storage", "dense") == "packed"
            and getattr(pc, "_csa_probe_rest", None) is None
            and override_color is None
            and separate_sh
            and (pc._sh_packed is not None or pc._csa_probe_packed is not None))

def render(viewpoint_camera, pc : GaussianModel, pipe, bg_color : torch.Tensor, scaling_modifier = 1.0, separate_sh = False, override_color = None, use_trained_exp=False, metric_map=None, get_flag=None, clamp_output=None, csa_probe_next_band=False, trial_owners=None, trial_bands=None, trial_values=None, trial_enabled=None, trial_owner_mask=None, detach_base=False, sh_degrees_override=None, csa_dense_probe_next_band=False):
    """
    Render the scene.

    Background tensor (bg_color) must be on GPU!
    """
    trial_requested = any(value is not None for value in (
        trial_owners, trial_bands, trial_values,
        trial_enabled, trial_owner_mask))
    if getattr(pc, "gaussian_dim", 3) == 4 and not getattr(pc, "fastgs", False):
        raise RuntimeError(
            "4D dynamic rendering uses the Flash4DGS CUDA rasterizer (--backbone flash4dgs; "
            "build submodules/flash4dgs-rasterizer)")

    if trial_requested and not getattr(pc, "fastgs", False):
        raise ValueError(
            "compact trial renderer inputs are available only on FastGS")
    if detach_base and not getattr(pc, "fastgs", False):
        raise ValueError("detach_base renderer mode is available only on FastGS")
    if sh_degrees_override is not None \
            and not getattr(pc, "fastgs", False):
        raise ValueError(
            "SH degree override is available only on FastGS")
    if csa_dense_probe_next_band \
            and not getattr(pc, "fastgs", False):
        raise ValueError(
            "dense next-band probe is available only on FastGS")

    # Backbone dispatch happens here rather than at the call sites, so the CSA
    # probe, the counterfactual scorer and the joint gate all follow the active
    # backbone without knowing it changed. Never silently substitute the stock
    # renderer for a model explicitly marked as FastGS.
    if getattr(pc, "fastgs", False):
        if not FASTGS_RASTERIZER_AVAILABLE:
            raise RuntimeError(
                "model requests the Flash4DGS rasterizer backend, but "
                "flash4dgs_rasterizer is unavailable (build submodules/flash4dgs-rasterizer)")
        return render_fastgs(viewpoint_camera, pc, pipe, bg_color,
                             scaling_modifier=scaling_modifier,
                             override_color=override_color,
                             use_trained_exp=use_trained_exp,
                             metric_map=metric_map, get_flag=get_flag,
                             csa_probe_next_band=csa_probe_next_band,
                             trial_owners=trial_owners,
                             trial_bands=trial_bands,
                             trial_values=trial_values,
                             trial_enabled=trial_enabled,
                             trial_owner_mask=trial_owner_mask,
                             detach_base=detach_base,
                             sh_degrees_override=sh_degrees_override,
                             csa_dense_probe_next_band=(
                                 csa_dense_probe_next_band),
                             # Native FastGS trains on the raw rasterizer output.
                             # Evaluation/export callers request clipping
                             # explicitly; stock 3DGS keeps its legacy default.
                             clamp_output=_resolve_clamp_output(
                                 True, clamp_output))

    # Create zero tensor. We will use it to make pytorch return gradients of the 2D (screen-space) means
    screenspace_points = torch.zeros_like(pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda") + 0
    try:
        screenspace_points.retain_grad()
    except Exception:
        pass

    # Set up rasterization configuration
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

    packed_mode = _use_packed_rasterizer(pc, override_color, separate_sh)
    settings_cls = PackedRasterizationSettings if packed_mode else GaussianRasterizationSettings
    extra = {}
    packed_sh = None
    if packed_mode:
        # int32 views of the degree map and CSR offsets; the kernel clamps its
        # per-Gaussian degree with these and addresses coefficients by offset.
        # During a probe these describe the one-band-larger buffer.
        packed_sh, packed_levels, packed_row_ptr = pc.csa_render_tensors()
        extra = dict(sh_levels=packed_levels, sh_row_ptr=packed_row_ptr)

    raster_settings = settings_cls(
        image_height=int(viewpoint_camera.image_height),
        image_width=int(viewpoint_camera.image_width),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=bg_color,
        scale_modifier=scaling_modifier,
        viewmatrix=viewpoint_camera.world_view_transform,
        projmatrix=viewpoint_camera.full_proj_transform,
        # Bands beyond a Gaussian's own degree are skipped inside the kernel,
        # so the global cap can stay at the maximum.
        sh_degree=pc.max_sh_degree if packed_mode else pc.active_sh_degree,
        campos=viewpoint_camera.camera_center,
        prefiltered=False,
        debug=pipe.debug,
        antialiasing=pipe.antialiasing,
        **extra
    )

    rasterizer = (PackedRasterizer if packed_mode else GaussianRasterizer)(raster_settings=raster_settings)

    means3D = pc.get_xyz
    means2D = screenspace_points
    opacity = pc.get_opacity

    # If precomputed 3d covariance is provided, use it. If not, then it will be computed from
    # scaling / rotation by the rasterizer.
    scales = None
    rotations = None
    cov3D_precomp = None

    if pipe.compute_cov3D_python:
        cov3D_precomp = pc.get_covariance(scaling_modifier)
    else:
        scales = pc.get_scaling
        rotations = pc.get_rotation

    # If precomputed colors are provided, use them. Otherwise, if it is desired to precompute colors
    # from SHs in Python, do it. If not, then SH -> RGB conversion will be done by rasterizer.
    dc = None
    shs = None
    colors_precomp = None
    # CUDA evaluates SH only through degree 5.  The explicit flag remains a
    # parity/debug override for lower degrees; above 5 the safe Torch color path
    # is automatic so a high-degree model can never be silently truncated.
    if override_color is None:
        highdeg_torch = (
            getattr(pipe, "python_sh_highdeg", False)
            or int(pc.active_sh_degree) > CUDA_SH_MAX_DEGREE)
        if highdeg_torch:
            # real_sh_basis is validated to degree 12; autograd covers the
            # backward, including dL/dmeans through the SH direction. Inactive
            # CSA coefficient rows are held at zero, so evaluating the full basis
            # on the dense masked tensor naturally respects each Gaussian's own
            # degree -- no per-Gaussian branching needed.
            from utils.fourdsh import real_sh_basis
            dirs = pc.get_xyz - viewpoint_camera.camera_center
            dirs = dirs / dirs.norm(dim=1, keepdim=True).clamp_min(1e-12)
            basis = real_sh_basis(dirs, pc.active_sh_degree)         # (N, (a+1)^2)
            # Use the render-time dense view, not ``pc.get_features``:
            # during a packed next-band probe the differentiable rows live in
            # _csa_probe_packed and are exposed only through
            # csa_render_tensors(). Otherwise the probe leaf is disconnected
            # exactly when SH6+ forces this Torch path.
            rest = _fastgs_dense_sh(pc)
            feats = torch.cat((pc.get_features_dc, rest), dim=1)
            feats = feats[:, :basis.shape[1], :]                      # (N, C, 3)
            sh2rgb = torch.einsum("nc,nck->nk", basis, feats)
            colors_precomp = torch.clamp_min(sh2rgb + 0.5, 0.0)
        elif pipe.convert_SHs_python:
            # Packed storage exposes only the active prefix. Reshaping it at
            # max_sh_degree either mixes owners or fails outright whenever
            # max(levels) < the model storage degree.
            colors_precomp = _python_sh_colors(viewpoint_camera, pc)
        elif packed_mode:
            # Hand the CSR buffer straight to the rasterizer. Going through
            # get_features_rest here would scatter it into a full dense tensor
            # and give back exactly the memory the packed layout saves.
            dc, shs = pc.get_features_dc, packed_sh
        else:
            if separate_sh:
                dc, rest = pc.get_features_dc, pc.get_features_rest
                # Degree-5 CSA storage stays 35-wide even while the active degree
                # is <=3; slice to the active prefix so the CUDA path reads (and
                # strides over) exactly the active bands. Inactive lower-level
                # rows are already zeroed by the value mask, so a uniform-degree
                # render of this prefix reproduces the mixed-order colors.
                w = (pc.active_sh_degree + 1) ** 2 - 1
                if rest.shape[1] != w:
                    rest = rest[:, :w, :].contiguous()
                shs = rest
            else:
                shs = pc.get_features
    else:
        colors_precomp = override_color

    # Rasterize visible Gaussians to image, obtain their radii (on screen). 
    if separate_sh:
        rendered_image, radii, depth_image = rasterizer(
            means3D = means3D,
            means2D = means2D,
            dc = dc,
            shs = shs,
            colors_precomp = colors_precomp,
            opacities = opacity,
            scales = scales,
            rotations = rotations,
            cov3D_precomp = cov3D_precomp)
    else:
        rendered_image, radii, depth_image = rasterizer(
            means3D = means3D,
            means2D = means2D,
            shs = shs,
            colors_precomp = colors_precomp,
            opacities = opacity,
            scales = scales,
            rotations = rotations,
            cov3D_precomp = cov3D_precomp)
        
    # Apply exposure to rendered image (training only)
    if use_trained_exp:
        exposure = pc.get_exposure_from_name(viewpoint_camera.image_name)
        rendered_image = torch.matmul(rendered_image.permute(1, 2, 0), exposure[:3, :3]).permute(2, 0, 1) + exposure[:3, 3,   None, None]

    # Those Gaussians that were frustum culled or had a radius of 0 were not visible.
    # They will be excluded from value updates used in the splitting criteria.
    rendered_image = _finalize_render_image(
        rendered_image, _resolve_clamp_output(False, clamp_output))
    out = {
        "render": rendered_image,
        "viewspace_points": screenspace_points,
        "visibility_filter" : (radii > 0).nonzero(),
        "radii": radii,
        "depth" : depth_image
        }
    
    return out

render_flash4dgs = render_fastgs
freeze_flash4dgs_render = freeze_fastgs_render
