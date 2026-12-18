#
# CSA refinement and removal perturbations (method_v4.tex), dense-storage
# port for the vanilla 3DGS backbone.
#
# All scoring happens at an immutable snapshot: geometry, opacity, and
# compositing order are frozen. Stock-backend perturbations use override_color
# with per-point colors computed in torch from the dense (level-masked)
# coefficient tensor. FastGS committed-band retention may instead supply a
# private native degree map so the accepted representation is evaluated by the
# same CUDA SH path used after saving. Candidate/probation compact trials keep
# their existing private overlay path. Inactive rows are exactly zero.
#

import math

import torch

try:
    from gaussian_renderer import flash4dgs_backbone_render as render
except ImportError:
    from gaussian_renderer import render
from utils.loss_utils import ssim
from utils.fourdsh import (band_basis, band_rows, band_rows_tensor,
    real_sh_basis, rest_coeff_count, key_range, max_chain_band, UNIT_KEY0)

try:
    from fused_ssim import fused_ssim as _fused_ssim
    _FUSED_SSIM_AVAILABLE = True
except Exception:
    _fused_ssim = None
    _FUSED_SSIM_AVAILABLE = False

SH_C0 = 0.28209479177387814


def clip_r(x, radius, eps=1e-12):
    """clip_r(x) = min(1, r / (||x|| + eps)) * x, zero maps to zero."""
    norm = x.norm()
    scale = min(1.0, radius / (float(norm) + eps))
    return x * scale


def chain_row_basis(pc, camera, dirs, num_rows, owner_idx=None):
    """(N, num_rows) rest-row basis under the model's band layout.

    Static SH: the angular basis. 4D chain: [k=0 angular rows 1..15]
    then cos(2*pi*k*(t_i - t_cam)/T) times the FULL deg-3 angular basis
    (16 rows, DC included) per temporal block, matching the 4DSH kernel.
    dirs must already be the subset selected by owner_idx (if any).
    """
    if getattr(pc, "gaussian_dim", 3) != 4:
        deg = int(round((num_rows + 1) ** 0.5)) - 1
        return real_sh_basis(dirs, deg)[:, 1:]
    ang = real_sh_basis(dirs, 3)
    t = pc.get_t.reshape(-1)
    if owner_idx is not None:
        t = t[owner_idx]
    dt = t - float(getattr(camera, "time", 0.0))
    duration = float(pc.time_duration[1] - pc.time_duration[0])
    cols = [ang[:, 1:]]
    for k in range(1, max(0, (num_rows - 15)) // 16 + 1):
        tk = torch.cos(2.0 * math.pi * k * dt / duration).unsqueeze(1)
        cols.append(tk * ang)
    return torch.cat(cols, dim=1)[:, :num_rows]


def chain_band_basis(pc, camera, dirs_sub, owner_idx, band):
    """Basis rows of one band for an owner subset (chain-aware band_basis)."""
    if int(band) >= UNIT_KEY0:
        # Split unit key: the unit's rows of the full 47-row 4DSH basis.
        lo, hi = key_range(int(band))
        return chain_row_basis(
            pc, camera, dirs_sub, rest_coeff_count(max_chain_band()),
            owner_idx=owner_idx)[:, lo:hi]
    if getattr(pc, "gaussian_dim", 3) != 4 or int(band) <= 3:
        return band_basis(dirs_sub, int(band))
    k = int(band) - 3
    ang = real_sh_basis(dirs_sub, 3)
    if not torch.is_tensor(owner_idx):
        owner_idx = torch.as_tensor(
            owner_idx, dtype=torch.long, device=dirs_sub.device)
    dt = pc.get_t.reshape(-1)[owner_idx] - float(getattr(camera, "time", 0.0))
    duration = float(pc.time_duration[1] - pc.time_duration[0])
    tk = torch.cos(2.0 * math.pi * k * dt / duration).unsqueeze(1)
    return tk * ang


@torch.no_grad()
def snapshot_point_colors(pc, camera, overrides=None, drop_top_band=None,
                          return_raw=False):
    """Activated per-point colors at this camera from the masked dense tensor.

    overrides: optional {point_index: (band, delta (2b+1,3))} promotions to
        evaluate virtually (coefficients of an inactive band).
    drop_top_band: optional set of point indices whose highest active band is
        removed.
    Returns (P, 3) colors matching the rasterizer SH path (raw + 0.5,
    clamp >= 0); with return_raw=True returns (colors, raw, dirs) for
    single-row edits.
    """
    xyz = pc.get_xyz
    dirs = xyz - camera.camera_center.to(xyz.device)
    dirs = dirs / dirs.norm(dim=1, keepdim=True).clamp_min(1e-12)
    raw = SH_C0 * pc.get_features_dc.squeeze(1)

    packed_fast = (getattr(pc, "csa_storage", "dense") == "packed"
                   and not drop_top_band
                   and pc._sh_packed is not None and pc._sh_packed.shape[0] > 0)
    if packed_fast:
        # Accumulate straight from the CSR buffer. Materializing the dense
        # (P, R, 3) tensor -- and the matching (P, R) basis -- would cost memory
        # proportional to every Gaussian, when only those holding active rows
        # contribute at all (a few thousand of several million here).
        R = pc._sh_active_R
        idx = pc._sh_scatter_idx                       # g * R + local row
        g_of_row = idx // R
        k_of_row = idx % R
        uniq, inv = torch.unique(g_of_row, return_inverse=True)
        basis_u = chain_row_basis(pc, camera, dirs[uniq], R, owner_idx=uniq)
        w = basis_u[inv, k_of_row].unsqueeze(-1)       # (T, 1)
        raw = raw.index_add(0, g_of_row, w * pc._sh_packed)
    else:
        rest = pc.get_features_rest  # (P, R, 3), inactive rows exactly zero
        if rest.numel() > 0:
            basis = chain_row_basis(pc, camera, dirs, rest.shape[1])
            raw = raw + torch.einsum("nr,nrc->nc", basis, rest)

    if drop_top_band:
        levels = pc.csa_levels.long()
        drop_idx = sorted(drop_top_band)
        idx = torch.as_tensor(drop_idx, dtype=torch.long, device=raw.device)
        drop_levels = levels[idx].tolist()
        by_band = {}
        for i, d in zip(drop_idx, drop_levels):
            if d > 0:
                by_band.setdefault(int(d), []).append(i)
        for d, owners in by_band.items():
            owner_idx = torch.as_tensor(
                owners, dtype=torch.long, device=raw.device)
            bb = chain_band_basis(pc, camera, dirs[owner_idx], owner_idx, d)
            top = rest[
                owner_idx,
                rest_coeff_count(d - 1):rest_coeff_count(d),
                :]
            raw[owner_idx] = raw[owner_idx] - torch.einsum(
                "nk,nkc->nc", bb, top)

    if overrides:
        by_band = {}
        for i, (band, delta) in overrides.items():
            by_band.setdefault(int(band), []).append((i, delta))
        for band, actions in by_band.items():
            owners = [i for i, _ in actions]
            owner_idx = torch.as_tensor(
                owners, dtype=torch.long, device=raw.device)
            delta = torch.stack([value for _, value in actions]).to(
                device=raw.device, dtype=raw.dtype)
            bb = chain_band_basis(pc, camera, dirs[owner_idx], owner_idx, band)
            raw[owner_idx] = raw[owner_idx] + torch.einsum(
                "nk,nkc->nc", bb, delta)

    colors = (raw + 0.5).clamp_min(0.0)
    if return_raw:
        return colors, raw, dirs
    return colors


@torch.no_grad()
def render_with_colors(pc, camera, pipe, background, colors, use_trained_exp=False):
    # Match the training render exactly so the surrogate residual e = I - I* is
    # computed in the same image space the SH coefficients were optimized in:
    # per-image exposure (when enabled) and the camera alpha mask (a no-op
    # all-ones mask on COLMAP scenes; real on masked/object-centric datasets).
    image = render(camera, pc, pipe, background, override_color=colors,
                   use_trained_exp=use_trained_exp)["render"]
    if getattr(camera, "alpha_mask", None) is not None:
        image = image * camera.alpha_mask.cuda()
    return image


@torch.no_grad()
def render_with_sh_degrees(pc, camera, pipe, background, sh_degrees,
                           use_trained_exp=False):
    """Render a dense FastGS snapshot with an ephemeral native degree map."""
    image = render(
        camera, pc, pipe, background,
        use_trained_exp=use_trained_exp,
        sh_degrees_override=sh_degrees)["render"]
    if getattr(camera, "alpha_mask", None) is not None:
        image = image * camera.alpha_mask.cuda()
    return image


@torch.no_grad()
def score_native_degree_candidates_standard_loss(
        pc, cameras, gts, pipe, background, owners, bands, base_degrees,
        use_trained_exp=False, lambda_dssim=0.2,
        return_diagnostics=False):
    """Exact single-owner S gains through FastGS's native dense SH path.

    The persistent model is never edited.  For each S view, one immutable
    ``base_degrees`` render turns the complete lease off; a private degree map
    then enables exactly one already-trained adjacent band at a time.  Scores
    are positive iff that owner's mean standard 3DGS loss is lower than the
    common off base.  No reported metric is evaluated.
    """
    if not getattr(pc, "fastgs", False):
        raise ValueError(
            "native standard-loss candidate screen requires FastGS")
    if getattr(pc, "csa_storage", "dense") != "dense":
        raise ValueError(
            "native standard-loss candidate screen requires dense storage")
    if len(cameras) != len(gts) or not cameras:
        raise ValueError(
            "native standard-loss candidate screen needs paired S views")
    owners = torch.as_tensor(
        owners, dtype=torch.long, device=pc.get_xyz.device).flatten()
    bands = torch.as_tensor(
        bands, dtype=torch.long, device=owners.device).flatten()
    degrees = torch.as_tensor(
        base_degrees, device=owners.device)
    if owners.shape != bands.shape or owners.numel() == 0:
        raise ValueError(
            "native standard-loss candidate owners/bands are invalid")
    if owners.unique().numel() != owners.numel():
        raise ValueError(
            "native standard-loss candidate owners must be unique")
    if int(owners.min().item()) < 0 \
            or int(owners.max().item()) >= pc.get_xyz.shape[0]:
        raise ValueError(
            "native standard-loss candidate owner is out of range")
    if degrees.dtype != torch.uint8 or degrees.ndim != 1 \
            or degrees.numel() != pc.get_xyz.shape[0] \
            or not degrees.is_contiguous():
        raise ValueError(
            "native standard-loss base degrees must be contiguous uint8 (N,)")
    if bool((bands != degrees[owners].long() + 1).any()):
        raise ValueError(
            "native standard-loss candidates must be adjacent bands")
    if not math.isclose(
            float(lambda_dssim), 0.2,
            rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(
            "native standard-loss screen is locked to lambda_dssim=0.2")
    gain_terms = [[] for _ in range(int(owners.numel()))]
    floor_terms = [[] for _ in range(int(owners.numel()))]
    base_losses = []
    base_ulp_down = []
    loss_dtype = None
    single_degrees = degrees.detach().clone()
    for camera, gt in zip(cameras, gts):
        base_image = render_with_sh_degrees(
            pc, camera, pipe, background, degrees,
            use_trained_exp=use_trained_exp)
        target = gt.to(
            device=base_image.device, dtype=base_image.dtype)
        before = image_objective(
            base_image, target, objective="train",
            lambda_dssim=float(lambda_dssim))
        if not before.is_floating_point() or before.numel() != 1:
            raise ValueError(
                "native standard-loss screen objective must be a floating "
                "scalar")
        if before.dtype != torch.float32:
            raise ValueError(
                "native standard-loss FP32 interval screen requires a "
                "float32 objective scalar")
        if loss_dtype is None:
            loss_dtype = before.dtype
        elif before.dtype != loss_dtype:
            raise ValueError(
                "native standard-loss screen objectives changed scalar dtype")
        before_value = float(before.double().item())
        before_previous = torch.nextafter(
            before, torch.full_like(before, -math.inf))
        before_ulp_down = float(
            (before.double() - before_previous.double()).item())
        base_losses.append(before_value)
        base_ulp_down.append(before_ulp_down)
        previous_owner = None
        for position, (owner, band) in enumerate(zip(
                owners.tolist(), bands.tolist())):
            if previous_owner is not None:
                single_degrees[previous_owner] = degrees[previous_owner]
            single_degrees[int(owner)] = int(band)
            edited = render_with_sh_degrees(
                pc, camera, pipe, background, single_degrees,
                use_trained_exp=use_trained_exp)
            after = image_objective(
                edited, target, objective="train",
                lambda_dssim=float(lambda_dssim))
            if after.dtype != before.dtype or after.numel() != 1:
                raise ValueError(
                    "native standard-loss screen objectives must share one "
                    "floating scalar dtype")
            after_value = float(after.double().item())
            after_next = torch.nextafter(
                after, torch.full_like(after, math.inf))
            after_ulp_up = float(
                (after_next.double() - after.double()).item())
            # These are differences between the encoded scalar objectives,
            # accumulated in float64/Python rather than another FP32
            # subtraction.  This does not alter either standard-loss value.
            gain_terms[position].append(before_value - after_value)
            # For round-to-nearest encoding, the true before scalar can lie
            # half a downward ULP below its encoding and the true after scalar
            # can lie half an upward ULP above its encoding.  Their sum is the
            # smallest candidate-specific positive-gain certificate supported
            # by the two final scalar encodings.  The multiplier is fixed at
            # one; the unit-scale PSNR/SSIM gate floor is intentionally not
            # reused here.
            floor_terms[position].append(
                0.5 * (before_ulp_down + after_ulp_up))
            previous_owner = int(owner)
        if previous_owner is not None:
            single_degrees[previous_owner] = degrees[previous_owner]
    inv_views = 1.0 / float(len(cameras))
    def finite_mean(values):
        if not all(math.isfinite(value) for value in values):
            return float("nan")
        return float(math.fsum(values) * inv_views)

    gains = {
        int(owner): finite_mean(gain_terms[position])
        for position, owner in enumerate(owners.tolist())
    }
    floors = {
        int(owner): finite_mean(floor_terms[position])
        for position, owner in enumerate(owners.tolist())
    }
    lower_bounds = {
        int(owner): float(gains[int(owner)] - floors[int(owner)])
        for owner in owners.tolist()
    }
    if return_diagnostics:
        return {
            "gains": gains,
            "numeric_floors": floors,
            "lower_bounds": lower_bounds,
            "numeric_floor_semantics":
                "mean_half_ulp_down_before_plus_ulp_up_after_v1",
            "loss_dtype": str(loss_dtype).removeprefix("torch."),
            "accumulation_dtype": "float64",
            "floor_scope": "final_scalar_encoding_only",
            "floor_formula":
                "mean(0.5*(ulp_down_before+ulp_up_after))",
            "floor_multiplier": 1.0,
            "base_loss_per_view": base_losses,
            "base_ulp_down_per_view": base_ulp_down,
        }
    return gains


@torch.no_grad()
def _committed_gate_degree_maps(pc, cohort, enabled):
    """Build immutable current/edited maps for a committed-band gate.

    ``off`` removes the current top band from the complete cohort. ``on``
    removes it only from owners excluded by ``enabled``.  Both maps are private
    clones; the persistent level tensor remains untouched even if rendering
    fails midway through the gate.
    """
    if not getattr(pc, "fastgs", False):
        raise ValueError(
            "native committed-band gate requires the FastGS backend")
    if getattr(pc, "csa_storage", "dense") != "dense":
        raise ValueError(
            "native committed-band gate requires dense CSA storage")
    levels = getattr(pc, "csa_levels", None)
    if not torch.is_tensor(levels):
        raise ValueError(
            "native committed-band gate requires per-Gaussian levels")
    if levels.ndim != 1 or levels.numel() != pc.get_xyz.shape[0]:
        raise ValueError(
            "native committed-band levels must have shape (N,)")
    if levels.dtype != torch.uint8:
        raise TypeError(
            "native committed-band levels must use torch.uint8")
    if levels.device != pc.get_xyz.device:
        raise ValueError(
            "native committed-band levels and Gaussian parameters must "
            "share a device")

    cohort = [int(owner) for owner in cohort]
    enabled = {int(owner) for owner in enabled}
    cohort_set = set(cohort)
    if len(cohort_set) != len(cohort):
        raise ValueError(
            "native committed-band cohort contains duplicate owners")
    if not enabled.issubset(cohort_set):
        raise ValueError(
            "native committed-band enabled owners must be a cohort subset")
    owners = torch.as_tensor(
        cohort, dtype=torch.long, device=levels.device)
    if owners.numel() and (
            int(owners.min().item()) < 0
            or int(owners.max().item()) >= levels.numel()):
        raise ValueError(
            "native committed-band owner is outside the Gaussian array")
    if owners.numel() and bool((levels[owners] == 0).any()):
        raise ValueError(
            "native committed-band gate cannot demote an SH0 owner")

    off_degrees = levels.detach().clone().contiguous()
    if owners.numel():
        off_degrees[owners] -= 1
    on_degrees = levels.detach().clone().contiguous()
    edited = [
        owner for owner in cohort
        if owner not in enabled
    ]
    if edited:
        edited_owners = torch.as_tensor(
            edited, dtype=torch.long, device=levels.device)
        on_degrees[edited_owners] -= 1
    return on_degrees, off_degrees


def compact_trial_point_colors(pc, camera, cohort, bands, trial_values,
                               enabled=None, owner_mask=None,
                               return_raw=False):
    """Compose a private adjacent-band trial over the unchanged base model.

    The persistent Gaussian model remains band-off throughout probation.
    ``trial_values`` is a compact ``(K, max(2d+1), 3)`` tensor owned by the
    transaction.  Only this tensor (or an optional continuous ``owner_mask``)
    participates in autograd; base colors are deliberately detached.
    """
    device = pc.get_xyz.device
    owners = torch.as_tensor(
        cohort, dtype=torch.long, device=device).flatten()
    bands = torch.as_tensor(
        bands, dtype=torch.long, device=device).flatten()
    values = torch.as_tensor(trial_values, device=device)
    if owners.numel() != bands.numel():
        raise ValueError("compact trial owners and bands differ in length")
    if owners.unique().numel() != owners.numel():
        raise ValueError("compact trial owners must be unique")
    if values.ndim != 3 or values.shape[0] != owners.numel() \
            or values.shape[2] != 3:
        raise ValueError(
            "compact trial values must have shape (owners, width, 3)")
    if bands.numel() and int(band_rows_tensor(bands).max().item()) > values.shape[1]:
        raise ValueError("compact trial values are narrower than a target band")
    if owner_mask is not None:
        owner_mask = torch.as_tensor(
            owner_mask, dtype=values.dtype, device=device).flatten()
        if owner_mask.shape != owners.shape:
            raise ValueError("compact trial owner mask has the wrong shape")

    enabled_set = (
        set(int(owner) for owner in owners.tolist())
        if enabled is None else {int(owner) for owner in enabled}
    )
    cohort_set = set(int(owner) for owner in owners.tolist())
    if not enabled_set.issubset(cohort_set):
        raise ValueError("enabled compact owners must be a subset of the cohort")

    # The base model never contains provisional rows, so its raw colors are
    # exactly the band-off branch.  Detaching them keeps trial autograd from
    # writing any persistent Gaussian or exposure gradient.
    with torch.no_grad():
        _, base_raw, directions = snapshot_point_colors(
            pc, camera, return_raw=True)
        base_raw = base_raw.detach()
        directions = directions.detach()
    raw = base_raw
    for band in bands.unique().tolist():
        positions = (bands == int(band)).nonzero(as_tuple=True)[0]
        if enabled is not None:
            keep = torch.as_tensor(
                [int(owners[position]) in enabled_set
                 for position in positions.tolist()],
                dtype=torch.bool, device=device)
            positions = positions[keep]
        if positions.numel() == 0:
            continue
        band_owners = owners[positions]
        width = band_rows(int(band))
        basis = chain_band_basis(
            pc, camera, directions[band_owners], band_owners, int(band))
        response = torch.einsum(
            "nk,nkc->nc", basis, values[positions, :width, :])
        if owner_mask is not None:
            response = response * owner_mask[positions, None]
        raw = raw.index_add(0, band_owners, response)

    colors = (raw + 0.5).clamp_min(0.0).contiguous()
    if return_raw:
        return colors, raw
    return colors


def render_compact_trial(pc, camera, pipe, background, cohort, bands,
                         trial_values, enabled=None, owner_mask=None,
                         use_trained_exp=False):
    """Render a private adjacent-band trial with a FastGS O(K) fast path.

    FastGS keeps the persistent band-off base in its native CUDA SH evaluator
    and folds only the K-owner trial response into DC. Every persistent input
    is detached, so autograd owns only ``trial_values``/``owner_mask``. Other
    backbones retain the original full-color override implementation exactly.
    """
    if getattr(pc, "fastgs", False):
        image = render(
            camera, pc, pipe, background,
            use_trained_exp=use_trained_exp,
            trial_owners=cohort,
            trial_bands=bands,
            trial_values=trial_values,
            trial_enabled=enabled,
            trial_owner_mask=owner_mask,
            detach_base=True)["render"]
    else:
        colors = compact_trial_point_colors(
            pc, camera, cohort, bands, trial_values,
            enabled=enabled, owner_mask=owner_mask)
        image = render(
            camera, pc, pipe, background, override_color=colors,
            use_trained_exp=use_trained_exp)["render"]
    if getattr(camera, "alpha_mask", None) is not None:
        image = image * camera.alpha_mask.cuda()
    return image


def _render_fastgs_committed_base(
        pc, camera, pipe, background, use_trained_exp=False):
    """Native band-off FastGS base paired with ``render_compact_trial``."""
    image = render(
        camera, pc, pipe, background,
        use_trained_exp=use_trained_exp,
        detach_base=True)["render"]
    if getattr(camera, "alpha_mask", None) is not None:
        image = image * camera.alpha_mask.cuda()
    return image


@torch.no_grad()
def surrogate_error(image, gt):
    """e = I - I* and the scalar sample count |Omega| (Eq. allocation-loss)."""
    e = image - gt
    return e, e.numel()


def perturbation_score(e, delta_img, omega):
    """<e, dI> + 0.5 ||dI||^2, normalized by |Omega| (Eqs. G+/G-/joint)."""
    return ((e * delta_img).sum() + 0.5 * delta_img.pow(2).sum()).item() / omega


def image_objective(image, gt, objective="train", lambda_dssim=0.2):
    """The sole differentiable CSA objective: ordinary 3DGS L1+DSSIM.

    Reported PSNR/SSIM are deliberately absent from this function.  They are
    evaluated only by ``@torch.no_grad`` acceptance helpers after a proposal
    has been formed and, for probation, trained.
    """
    if objective != "train":
        raise ValueError(
            "CSA may differentiate only objective='train'; PSNR/SSIM and "
            "surrogate objectives are acceptance/legacy diagnostics only")
    if not math.isclose(
            float(lambda_dssim), 0.2,
            rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(
            "CSA is locked to the standard 3DGS loss with "
            "lambda_dssim=0.2")
    ssim_value = (
        _fused_ssim(image.unsqueeze(0), gt.unsqueeze(0))
        if _FUSED_SSIM_AVAILABLE and image.is_cuda
        else ssim(image, gt))
    return (
        0.8 * (image - gt).abs().mean()
        + 0.2 * (1.0 - ssim_value))


def pareto_metric_components(base_psnr, edited_psnr, base_ssim, edited_ssim):
    """Auditable relative losses for the reported mean-PSNR/mean-SSIM pair.

    PSNR and SSIM are both higher-is-better, whereas the allocator accepts a
    negative loss change.  SSIM is expressed through DSSIM so the relative
    margin remains meaningful near SSIM=1.  The PSNR component is the relative
    geometric-mean MSE change implied by the reported mean-PSNR change; unlike
    a direct percentage of a dB value, it has a meaningful loss interpretation.
    """
    base_psnr = float(base_psnr)
    edited_psnr = float(edited_psnr)
    base_ssim = float(base_ssim)
    edited_ssim = float(edited_ssim)
    # Mean PSNR is -10 log10 of the geometric mean per-view MSE. Converting
    # its change back to a ratio keeps the gate dimensionless while preserving
    # exactly the sign of the reported mean-PSNR change.
    relative_psnr_loss = (
        10.0 ** ((base_psnr - edited_psnr) / 10.0) - 1.0)
    base_dssim = 1.0 - base_ssim
    edited_dssim = 1.0 - edited_ssim
    relative_dssim_loss = (
        edited_dssim - base_dssim
    ) / max(abs(base_dssim), 1e-12)
    return {
        "semantics": "reported_mean_metrics_relative_loss_v1",
        "base_psnr": base_psnr,
        "edited_psnr": edited_psnr,
        "psnr_delta_db": edited_psnr - base_psnr,
        "relative_psnr_loss": relative_psnr_loss,
        "base_ssim": base_ssim,
        "edited_ssim": edited_ssim,
        "ssim_delta": edited_ssim - base_ssim,
        "base_dssim": base_dssim,
        "edited_dssim": edited_dssim,
        "relative_dssim_loss": relative_dssim_loss,
        "worst_relative_loss": max(
            relative_psnr_loss, relative_dssim_loss),
    }


def pareto_metric_change(base_psnr, edited_psnr, base_ssim, edited_ssim):
    """Worst relative loss change for the reported mean-PSNR/mean-SSIM pair.

    A negative return means both reported metrics improved; the worse component
    is the acceptance authority.  Use :func:`pareto_metric_components` when the
    individual components are needed for an audit trace.
    """
    return pareto_metric_components(
        base_psnr, edited_psnr, base_ssim, edited_ssim)[
            "worst_relative_loss"]


def gate_numeric_floors(dtype, null_ulps):
    """Return PSNR/SSIM gain floors induced by ``null_ulps`` roundoff.

    ``torch.finfo(dtype).eps`` is the ULP spacing at the unit scale.  SSIM is
    already unit-scaled.  A relative MSE perturbation ``r`` changes PSNR by
    ``10 / ln(10) * r`` to first order, so its floor is expressed in dB with
    the same conversion.  These are numerical null floors, not statistical
    significance thresholds.
    """
    if isinstance(null_ulps, bool) or not isinstance(null_ulps, int):
        raise ValueError("gate null_ulps must be a non-negative integer")
    if null_ulps < 0:
        raise ValueError("gate null_ulps must be a non-negative integer")
    try:
        info = torch.finfo(dtype)
    except (TypeError, ValueError):
        raise ValueError("gate numeric floors require a floating dtype") from None
    unit_floor = float(null_ulps) * float(info.eps)
    return {
        "psnr": (10.0 / math.log(10.0)) * unit_floor,
        "ssim": unit_floor,
    }


def _crossfit_metric_array(values, name):
    try:
        tensor = torch.as_tensor(values)
    except (TypeError, ValueError, RuntimeError):
        raise ValueError(f"{name} must be a numeric metric array") from None
    if tensor.dtype == torch.bool or tensor.is_complex():
        raise ValueError(f"{name} must be a real metric array")
    if tensor.ndim not in (1, 2):
        raise ValueError(f"{name} must have shape [V] or [V,K]")
    if tensor.shape[0] == 0 or (tensor.ndim == 2 and tensor.shape[1] == 0):
        raise ValueError(f"{name} must contain at least one view and owner")
    if torch.is_tensor(values):
        tensor = tensor.detach().to(device="cpu", dtype=torch.float64)
    else:
        # Construct Python sequences directly at the certificate precision.
        # Inferring first would round Python floats through the global default
        # dtype (normally float32) before the later float64 conversion.
        try:
            tensor = torch.as_tensor(
                values, device="cpu", dtype=torch.float64)
        except (TypeError, ValueError, RuntimeError):
            raise ValueError(
                f"{name} must be a numeric metric array") from None
    if not bool(torch.isfinite(tensor).all()):
        raise ValueError(f"{name} contains non-finite values")
    return tensor


def _crossfit_result_value(values, cohort):
    values = values.detach().cpu()
    if cohort:
        return float(values.reshape(-1)[0].item())
    return [float(value) for value in values.reshape(-1).tolist()]


def _crossfit_result_mask(values, cohort):
    values = values.detach().cpu()
    if cohort:
        return bool(values.reshape(-1)[0].item())
    return [bool(value) for value in values.reshape(-1).tolist()]


def _probation_view_key(camera):
    """Stable-in-run identity for ordered paired gate certificates."""
    image_name = getattr(camera, "image_name", None)
    uid = getattr(camera, "uid", None)
    if image_name is not None and uid is not None:
        return f"image_name={image_name!s}|uid={uid!s}"
    if image_name is not None:
        return f"image_name={image_name!s}"
    if uid is not None:
        return f"uid={uid!s}"
    return f"object_id={id(camera)}"


def directional_crossfit_pareto(delta_psnr, delta_ssim, folds, *,
                                null_floors=None, lcb_z=1.0):
    """Fail-closed directional Pareto audit over paired per-view gains.

    Metric arrays may describe one cohort (shape ``[V]``) or K independent
    owners (shape ``[V,K]``). ``folds`` is a length-V integer array containing
    both labels 0 (A) and 1 (B).  An item passes only when, for both PSNR and
    SSIM, its A-fold mean, B-fold mean, and pooled empirical lower bound

        mean - lcb_z * sample_std / sqrt(V)

    strictly exceed their numerical null floors.  The bound is an empirical
    stability rider; it is not presented as an iid confidence interval.
    Returned values are JSON-friendly scalars/lists, and ``trace`` records
    every component of the decision.
    """
    psnr = _crossfit_metric_array(delta_psnr, "delta_psnr")
    ssim_values = _crossfit_metric_array(delta_ssim, "delta_ssim")
    if psnr.shape != ssim_values.shape:
        raise ValueError("cross-fit PSNR and SSIM arrays have different shapes")

    try:
        fold_values = torch.as_tensor(folds)
    except (TypeError, ValueError, RuntimeError):
        raise ValueError("cross-fit folds must be an integer [V] array") from None
    if fold_values.ndim != 1 or fold_values.shape[0] != psnr.shape[0]:
        raise ValueError("cross-fit folds must have shape [V]")
    if fold_values.dtype == torch.bool or fold_values.is_floating_point() \
            or fold_values.is_complex():
        raise ValueError("cross-fit folds must contain integer labels 0 and 1")
    fold_values = fold_values.detach().to(device="cpu", dtype=torch.int64)
    unique_folds = set(int(value) for value in fold_values.tolist())
    if unique_folds != {0, 1}:
        raise ValueError("cross-fit folds must contain both labels 0 and 1")

    try:
        lcb_z = float(lcb_z)
    except (TypeError, ValueError):
        raise ValueError("cross-fit lcb_z must be finite and non-negative") from None
    if not math.isfinite(lcb_z) or lcb_z < 0.0:
        raise ValueError("cross-fit lcb_z must be finite and non-negative")

    if null_floors is None:
        floors = gate_numeric_floors(torch.float32, 8)
        floor_source = {
            "dtype": "float32",
            "null_ulps": 8,
            "formula": "ssim=u*eps; psnr=(10/ln(10))*u*eps",
        }
    else:
        if not isinstance(null_floors, dict) \
                or set(null_floors) != {"psnr", "ssim"}:
            raise ValueError(
                "cross-fit null_floors must contain exactly psnr and ssim")
        try:
            floors = {
                "psnr": float(null_floors["psnr"]),
                "ssim": float(null_floors["ssim"]),
            }
        except (TypeError, ValueError):
            raise ValueError(
                "cross-fit null floors must be finite and non-negative") from None
        floor_source = {"explicit": True}
    if any(not math.isfinite(value) or value < 0.0
           for value in floors.values()):
        raise ValueError("cross-fit null floors must be finite and non-negative")

    cohort = psnr.ndim == 1
    if cohort:
        psnr = psnr[:, None]
        ssim_values = ssim_values[:, None]
    fold_a = fold_values == 0
    fold_b = fold_values == 1
    views = int(psnr.shape[0])

    def summarize(values, floor):
        fold_a_mean = values[fold_a].mean(dim=0)
        fold_b_mean = values[fold_b].mean(dim=0)
        pooled_mean = values.mean(dim=0)
        pooled_se = values.std(dim=0, unbiased=True) / math.sqrt(views)
        pooled_lcb = pooled_mean - lcb_z * pooled_se
        fold_a_pass = fold_a_mean > floor
        fold_b_pass = fold_b_mean > floor
        pooled_pass = pooled_lcb > floor
        return {
            "fold_a_mean": fold_a_mean,
            "fold_b_mean": fold_b_mean,
            "pooled_mean": pooled_mean,
            "pooled_se": pooled_se,
            "pooled_lcb": pooled_lcb,
            "fold_a_pass": fold_a_pass,
            "fold_b_pass": fold_b_pass,
            "pooled_pass": pooled_pass,
            "pass": fold_a_pass & fold_b_pass & pooled_pass,
        }

    psnr_summary = summarize(psnr, floors["psnr"])
    ssim_summary = summarize(ssim_values, floors["ssim"])
    for metric, summary in (
            ("PSNR", psnr_summary), ("SSIM", ssim_summary)):
        for name in (
                "fold_a_mean", "fold_b_mean", "pooled_mean",
                "pooled_se", "pooled_lcb"):
            if not bool(torch.isfinite(summary[name]).all()):
                raise ValueError(
                    f"cross-fit {metric} {name} is non-finite")
    pass_mask = psnr_summary["pass"] & ssim_summary["pass"]

    def trace_metric(summary):
        return {
            key: (
                _crossfit_result_mask(value, cohort)
                if key.endswith("_pass") or key == "pass"
                else _crossfit_result_value(value, cohort)
            )
            for key, value in summary.items()
        }

    trace = {
        "semantics": "directional_crossfit_pareto_empirical_lcb_v1",
        "input_shape": list(delta_psnr.shape)
        if isinstance(delta_psnr, torch.Tensor)
        else list(torch.as_tensor(delta_psnr).shape),
        "views": views,
        "owners": 1 if cohort else int(psnr.shape[1]),
        "kind": "cohort" if cohort else "owners",
        "fold_counts": {
            "A": int(fold_a.sum().item()),
            "B": int(fold_b.sum().item()),
        },
        "lcb_z": lcb_z,
        "null_floors": dict(floors),
        "floor_source": floor_source,
        "psnr": trace_metric(psnr_summary),
        "ssim": trace_metric(ssim_summary),
        "pass_mask": _crossfit_result_mask(pass_mask, cohort),
    }
    return {
        "pooled_lcb": {
            "psnr": _crossfit_result_value(
                psnr_summary["pooled_lcb"], cohort),
            "ssim": _crossfit_result_value(
                ssim_summary["pooled_lcb"], cohort),
        },
        "fold_means": {
            "A": {
                "psnr": _crossfit_result_value(
                    psnr_summary["fold_a_mean"], cohort),
                "ssim": _crossfit_result_value(
                    ssim_summary["fold_a_mean"], cohort),
            },
            "B": {
                "psnr": _crossfit_result_value(
                    psnr_summary["fold_b_mean"], cohort),
                "ssim": _crossfit_result_value(
                    ssim_summary["fold_b_mean"], cohort),
            },
        },
        "pass_mask": _crossfit_result_mask(pass_mask, cohort),
        "trace": trace,
    }


@torch.no_grad()
def probation_gate_metrics(pc, cameras, gts, pipe, background, cohort,
                           enabled=None, use_trained_exp=False,
                           off_reference=None, bands=None,
                           trial_values=None, return_per_view=False,
                           native_degree_gate=False):
    """Evaluate a probationary cohort band-off versus band-on at one snapshot.

    ``cohort`` contains every Gaussian whose current highest band is
    provisional.  The band-off baseline removes that highest band from the
    whole cohort.  The edited rendering enables ``enabled`` (the complete
    cohort by default), while removing the band from its complement.  Both
    images therefore share geometry, opacity, all lower-order coefficients,
    exposure, and compositing order; only the tested next-band rows differ.

    Metrics match ``metrics.py`` semantics: renderings are clamped to the
    saved-image range and PSNR/SSIM are computed per view before averaging.
    This helper is intentionally policy-free: callers may search a cohort on
    one fixed split and audit it once on another. ``native_degree_gate`` is
    reserved for already-committed dense FastGS bands: it renders both sides
    with immutable native per-Gaussian degree maps and never changes
    ``pc.csa_levels``.
    """
    cohort = [int(i) for i in cohort]
    if len(cameras) != len(gts):
        raise ValueError("probation gate cameras and ground truths differ in length")
    if not cameras:
        raise ValueError("probation gate needs at least one camera")
    if len(set(cohort)) != len(cohort):
        raise ValueError("probation cohort contains duplicate owners")
    if not isinstance(native_degree_gate, bool):
        raise TypeError("native_degree_gate must be a bool")

    cohort_set = set(cohort)
    enabled_set = cohort_set if enabled is None else {int(i) for i in enabled}
    if not enabled_set.issubset(cohort_set):
        raise ValueError("enabled probation owners must be a subset of the cohort")
    compact = trial_values is not None
    if compact and bands is None:
        raise ValueError("compact probation gate requires target bands")
    if native_degree_gate and compact:
        raise ValueError(
            "native committed-band gate cannot be combined with a "
            "compact trial")
    edited_drop = cohort_set - enabled_set
    native_on_degrees = native_off_degrees = None
    if native_degree_gate:
        native_on_degrees, native_off_degrees = \
            _committed_gate_degree_maps(
                pc, cohort, enabled_set)
    view_keys = (
        [_probation_view_key(camera) for camera in cameras]
        if return_per_view else None
    )

    off_psnr_per_view = None
    off_ssim_per_view = None
    if return_per_view and off_reference is not None:
        per_view_reference = off_reference.get("per_view")
        if not isinstance(per_view_reference, dict):
            raise ValueError(
                "paired probation off-reference lacks per-view metrics")
        try:
            off_psnr_per_view = [
                float(value) for value in per_view_reference["off_psnr"]]
            off_ssim_per_view = [
                float(value) for value in per_view_reference["off_ssim"]]
            reference_view_keys = [
                str(value) for value in per_view_reference["view_keys"]]
        except (KeyError, TypeError, ValueError):
            raise ValueError(
                "paired probation off-reference has invalid per-view metrics"
            ) from None
        if len(off_psnr_per_view) != len(cameras) \
                or len(off_ssim_per_view) != len(cameras) \
                or not all(math.isfinite(value)
                           for value in off_psnr_per_view + off_ssim_per_view):
            raise ValueError(
                "paired probation off-reference has invalid per-view metrics")
        if reference_view_keys != view_keys:
            raise ValueError(
                "paired probation off-reference camera order/identity mismatch")
        try:
            reference_off_psnr = float(off_reference["off_psnr"])
            reference_off_ssim = float(off_reference["off_ssim"])
        except (KeyError, TypeError, ValueError):
            raise ValueError(
                "paired probation off-reference has invalid aggregate metrics"
            ) from None
        paired_off_psnr = sum(off_psnr_per_view) / len(cameras)
        paired_off_ssim = sum(off_ssim_per_view) / len(cameras)
        if not math.isclose(
                paired_off_psnr, reference_off_psnr,
                rel_tol=1e-12, abs_tol=1e-12) \
                or not math.isclose(
                    paired_off_ssim, reference_off_ssim,
                    rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError(
                "paired probation off-reference mean/aggregate mismatch")

    if off_reference is not None:
        if int(off_reference.get("views", -1)) != len(cameras):
            raise ValueError("probation off-reference view count mismatch")
        off_psnr = float(off_reference["off_psnr"]) * len(cameras)
        off_ssim = float(off_reference["off_ssim"]) * len(cameras)
        off_train_loss = (
            float(off_reference["off_train_loss"]) * len(cameras))
    else:
        off_psnr = 0.0
        off_ssim = 0.0
        off_train_loss = 0.0
    on_psnr = 0.0
    on_ssim = 0.0
    on_train_loss = 0.0
    paired = {
        "view_keys": view_keys,
        "off_psnr": [],
        "on_psnr": [],
        "delta_psnr": [],
        "off_ssim": [],
        "on_ssim": [],
        "delta_ssim": [],
    } if return_per_view else None
    for view_index, (camera, gt) in enumerate(zip(cameras, gts)):
        if native_degree_gate:
            on_image = render_with_sh_degrees(
                pc, camera, pipe, background, native_on_degrees,
                use_trained_exp)
        elif compact:
            on_image = render_compact_trial(
                pc, camera, pipe, background, cohort, bands, trial_values,
                enabled=enabled_set, use_trained_exp=use_trained_exp)
        else:
            on_colors = snapshot_point_colors(
                pc, camera, drop_top_band=edited_drop)
            on_image = render_with_colors(
                pc, camera, pipe, background, on_colors, use_trained_exp)
        on_image = on_image.clamp(0.0, 1.0)
        gt = gt.to(device=on_image.device, dtype=on_image.dtype).clamp(0.0, 1.0)
        if off_reference is None:
            if native_degree_gate:
                off_image = render_with_sh_degrees(
                    pc, camera, pipe, background, native_off_degrees,
                    use_trained_exp)
            elif compact:
                # Use the identical compact renderer contract for both sides
                # of the pair.  An empty enabled set is the committed band-off
                # base; this avoids treating a backend-dispatch discrepancy as
                # an SH gain near the numerical null.
                off_image = render_compact_trial(
                    pc, camera, pipe, background, cohort, bands,
                    trial_values, enabled=set(),
                    use_trained_exp=use_trained_exp)
            else:
                off_colors = snapshot_point_colors(
                    pc, camera, drop_top_band=cohort_set)
                off_image = render_with_colors(
                    pc, camera, pipe, background, off_colors, use_trained_exp)
            off_image = off_image.clamp(0.0, 1.0)
            off_mse = float((off_image - gt).pow(2).mean().item())
            off_psnr_view = -10.0 * math.log10(max(off_mse, 1e-12))
            off_ssim_view = float(ssim(
                off_image.unsqueeze(0), gt.unsqueeze(0)).item())
            off_psnr += off_psnr_view
            off_ssim += off_ssim_view
            off_train_loss += float(image_objective(
                off_image, gt, objective="train",
                lambda_dssim=0.2).item())
        elif return_per_view:
            off_psnr_view = off_psnr_per_view[view_index]
            off_ssim_view = off_ssim_per_view[view_index]
        on_mse = float((on_image - gt).pow(2).mean().item())
        on_psnr_view = -10.0 * math.log10(max(on_mse, 1e-12))
        on_ssim_view = float(ssim(
            on_image.unsqueeze(0), gt.unsqueeze(0)).item())
        on_psnr += on_psnr_view
        on_ssim += on_ssim_view
        on_train_loss += float(image_objective(
            on_image, gt, objective="train",
            lambda_dssim=0.2).item())
        if return_per_view:
            paired["off_psnr"].append(off_psnr_view)
            paired["on_psnr"].append(on_psnr_view)
            paired["delta_psnr"].append(on_psnr_view - off_psnr_view)
            paired["off_ssim"].append(off_ssim_view)
            paired["on_ssim"].append(on_ssim_view)
            paired["delta_ssim"].append(on_ssim_view - off_ssim_view)

    n = float(len(cameras))
    off_psnr /= n
    on_psnr /= n
    off_ssim /= n
    on_ssim /= n
    off_train_loss /= n
    on_train_loss /= n
    values = (
        off_psnr, on_psnr, off_ssim, on_ssim,
        off_train_loss, on_train_loss)
    result = {
        "views": len(cameras),
        "enabled": len(enabled_set),
        "off_psnr": off_psnr,
        "on_psnr": on_psnr,
        "delta_psnr": on_psnr - off_psnr,
        "off_ssim": off_ssim,
        "on_ssim": on_ssim,
        "delta_ssim": on_ssim - off_ssim,
        "off_train_loss": off_train_loss,
        "on_train_loss": on_train_loss,
        "delta_train_loss": on_train_loss - off_train_loss,
        "train_loss_semantics": "no_grad_standard_3dgs_l1_dssim_v1",
        "finite": all(math.isfinite(value) for value in values),
    }
    if return_per_view:
        result["per_view"] = paired
    return result


def probation_gate_accept(metrics, psnr_tolerance=0.0, ssim_tolerance=0.0):
    """Strong Pareto acceptance: both metrics clear their gain floors."""
    delta_psnr = float(metrics["delta_psnr"])
    delta_ssim = float(metrics["delta_ssim"])
    psnr_tolerance = float(psnr_tolerance)
    ssim_tolerance = float(ssim_tolerance)
    return (
        bool(metrics.get("finite", False))
        and delta_psnr > psnr_tolerance
        and delta_ssim > ssim_tolerance
    )


def probation_owner_influence(pc, cameras, gts, pipe, background, cohort,
                              bands, use_trained_exp=False,
                              trial_values=None, owner_mask_context=None):
    """First-order R-set utility at a supplied continuous owner-mask context.

    Let ``a_i`` multiply probationary owner ``i``'s trained top-band response,
    with ``a=0`` denoting the common band-off snapshot.  By default derivatives
    are evaluated there. ``owner_mask_context`` may instead supply any finite
    mask in ``[0,1]^K``; the diffuse-rider sieve uses an all-one mask after its
    band-off pass, so each surviving owner's local marginal is also measured in
    the complete full-on context.  This routine returns

        u_i^P = - d mean(log(MSE)) / d a_i,
        u_i^S = - d mean(DSSIM) / d a_i,

    so positive values point into the local mean-PSNR/mean-SSIM improvement
    cone.  Mean per-view PSNR is an affine decreasing function of
    ``mean(log(MSE))``; using mean MSE here would not match the reported gate.
    Geometry, opacity, lower SH bands, exposure, and every persistent
    parameter are only read.  ``autograd.grad`` targets the ephemeral mask,
    hence no optimizer ``.grad`` field is populated.
    """
    cohort = [int(owner) for owner in cohort]
    bands = torch.as_tensor(
        bands, dtype=torch.long, device=pc.get_xyz.device).flatten()
    if len(cameras) != len(gts):
        raise ValueError("probation influence cameras and ground truths differ")
    if not cameras:
        raise ValueError("probation influence needs at least one camera")
    if len(cohort) != int(bands.numel()):
        raise ValueError("probation influence owners and bands differ in length")
    if len(set(cohort)) != len(cohort):
        raise ValueError("probation influence cohort contains duplicate owners")
    owners = torch.as_tensor(
        cohort, dtype=torch.long, device=pc.get_xyz.device)
    compact = trial_values is not None
    expected = (
        pc.csa_levels.long()[owners] + 1
        if compact else pc.csa_levels.long()[owners]
    )
    if not torch.equal(expected, bands):
        raise ValueError("probation influence bands do not match model levels")
    if compact:
        trial_values = torch.as_tensor(
            trial_values, device=owners.device)
        if trial_values.ndim != 3 \
                or trial_values.shape[0] != owners.numel() \
                or trial_values.shape[2] != 3:
            raise ValueError("probation influence trial values have wrong shape")
    if owner_mask_context is None:
        mask_context = torch.zeros(
            len(cohort), dtype=(
                trial_values.dtype if compact else pc.get_xyz.dtype),
            device=owners.device)
    else:
        mask_context = torch.as_tensor(
            owner_mask_context, dtype=(
                trial_values.dtype if compact else pc.get_xyz.dtype),
            device=owners.device).flatten()
        if mask_context.shape != owners.shape:
            raise ValueError(
                "probation influence owner-mask context has the wrong shape")
        if not bool(torch.isfinite(mask_context).all()) \
                or bool((mask_context < 0.0).any()) \
                or bool((mask_context > 1.0).any()):
            raise ValueError(
                "probation influence owner-mask context must be finite in [0,1]")

    utility_psnr = torch.zeros(
        len(cohort), dtype=torch.float64, device=owners.device)
    utility_ssim = torch.zeros_like(utility_psnr)
    for camera, gt in zip(cameras, gts):
        if compact and getattr(pc, "fastgs", False):
            target = gt.to(
                device=owners.device,
                dtype=pc.get_xyz.dtype).clamp(0.0, 1.0)
            # Evaluate the directional derivative at the supplied owner-mask
            # context. Native FastGS owns all persistent colors/geometry; only
            # this ephemeral continuous mask participates in autograd.
            with torch.enable_grad():
                mask = mask_context.detach().clone().requires_grad_(True)
                image = render_compact_trial(
                    pc, camera, pipe, background, owners, bands,
                    trial_values.detach(), owner_mask=mask,
                    use_trained_exp=use_trained_exp).clamp(0.0, 1.0)
                target = target.to(
                    device=image.device, dtype=image.dtype)
                log_mse = torch.log(
                    (image - target).pow(2).mean().clamp_min(1e-12))
                dssim = 1.0 - ssim(
                    image.unsqueeze(0), target.unsqueeze(0))
                grad_psnr = torch.autograd.grad(
                    log_mse, mask, retain_graph=True,
                    create_graph=False)[0]
                grad_ssim = torch.autograd.grad(
                    dssim, mask, retain_graph=False,
                    create_graph=False)[0]
            utility_psnr.add_(-grad_psnr.detach().to(torch.float64))
            utility_ssim.add_(-grad_ssim.detach().to(torch.float64))
            continue

        # Compute the exact point-color response of each trained trial band.
        # These tensors deliberately stay detached: the only differentiable
        # variable in the influence graph is the ephemeral owner mask.
        with torch.no_grad():
            _, full_raw, dirs = snapshot_point_colors(
                pc, camera, return_raw=True)
            top_response = torch.zeros(
                (len(cohort), 3), dtype=full_raw.dtype,
                device=full_raw.device)
            for band in bands.unique().tolist():
                positions = (bands == int(band)).nonzero(as_tuple=True)[0]
                band_owners = owners[positions]
                basis = chain_band_basis(
                    pc, camera, dirs[band_owners], band_owners, int(band))
                if compact:
                    coefficients = trial_values[
                        positions, :band_rows(int(band)), :]
                else:
                    rest = pc.get_features_rest
                    lo = rest_coeff_count(int(band) - 1)
                    hi = rest_coeff_count(int(band))
                    coefficients = rest[band_owners, lo:hi, :]
                top_response[positions] = torch.einsum(
                    "nk,nkc->nc", basis, coefficients)
            off_raw = (
                full_raw if compact
                else full_raw.index_add(0, owners, -top_response)
            ).detach()
            top_response = top_response.detach()
            target = gt.to(
                device=off_raw.device, dtype=off_raw.dtype).clamp(0.0, 1.0)

        # _finish_probation runs under no_grad; reopen a graph locally.  The
        # FastGS colors_precomp backward supports this override-color leaf.
        with torch.enable_grad():
            mask = mask_context.to(
                device=off_raw.device,
                dtype=off_raw.dtype).detach().clone().requires_grad_(True)
            raw = off_raw.index_add(
                0, owners, mask.unsqueeze(1) * top_response)
            colors = (raw + 0.5).clamp_min(0.0).contiguous()
            image = render(
                camera, pc, pipe, background, override_color=colors,
                use_trained_exp=use_trained_exp)["render"]
            if getattr(camera, "alpha_mask", None) is not None:
                image = image * camera.alpha_mask.cuda()
            image = image.clamp(0.0, 1.0)
            log_mse = torch.log(
                (image - target).pow(2).mean().clamp_min(1e-12))
            dssim = 1.0 - ssim(
                image.unsqueeze(0), target.unsqueeze(0))
            grad_psnr = torch.autograd.grad(
                log_mse, mask, retain_graph=True, create_graph=False)[0]
            grad_ssim = torch.autograd.grad(
                dssim, mask, retain_graph=False, create_graph=False)[0]
        utility_psnr.add_(-grad_psnr.detach().to(torch.float64))
        utility_ssim.add_(-grad_ssim.detach().to(torch.float64))

    scale = 1.0 / float(len(cameras))
    utility_psnr.mul_(scale)
    utility_ssim.mul_(scale)
    finite = bool(
        torch.isfinite(utility_psnr).all()
        and torch.isfinite(utility_ssim).all())
    return {
        "views": len(cameras),
        "owners": owners,
        "bands": bands,
        "utility_psnr": utility_psnr,
        "utility_ssim": utility_ssim,
        "finite": finite,
        "context_all_off": bool((mask_context == 0.0).all()),
        "context_all_on": bool((mask_context == 1.0).all()),
    }


@torch.no_grad()
def probation_simpson_path_utility(off, midpoint, on):
    """Simpson Aumann--Shapley utility along the common owner-mask path.

    All owners in the supplied cohort move together as ``a(t)=t*1``.  The
    returned per-owner utility is the three-node Simpson approximation

        integral_0^1 u_i(t) dt ~= (u_i(0) + 4 u_i(1/2) + u_i(1)) / 6.

    The helper validates owner/band/view alignment so a caller cannot silently
    combine derivatives from differently ordered survivor contexts.
    """
    nodes = (off, midpoint, on)
    if not all(isinstance(node, dict) for node in nodes):
        raise TypeError("probation path nodes must be influence dictionaries")

    owners = torch.as_tensor(off["owners"], dtype=torch.long).flatten()
    device = owners.device
    bands = torch.as_tensor(
        off["bands"], dtype=torch.long, device=device).flatten()
    if owners.numel() != bands.numel():
        raise ValueError("probation path off owners and bands differ in length")
    views = int(off["views"])
    if views <= 0:
        raise ValueError("probation path utility needs positive view count")

    psnr_nodes = []
    ssim_nodes = []
    for name, node in zip(("off", "midpoint", "on"), nodes):
        node_owners = torch.as_tensor(
            node["owners"], dtype=torch.long, device=device).flatten()
        node_bands = torch.as_tensor(
            node["bands"], dtype=torch.long, device=device).flatten()
        if not torch.equal(node_owners, owners) \
                or not torch.equal(node_bands, bands):
            raise ValueError(
                f"probation path {name} owner/band order is misaligned")
        if int(node["views"]) != views:
            raise ValueError(
                f"probation path {name} view count is misaligned")
        utility_psnr = torch.as_tensor(
            node["utility_psnr"], dtype=torch.float64,
            device=device).flatten()
        utility_ssim = torch.as_tensor(
            node["utility_ssim"], dtype=torch.float64,
            device=device).flatten()
        if utility_psnr.shape != owners.shape \
                or utility_ssim.shape != owners.shape:
            raise ValueError(
                f"probation path {name} utility shape is misaligned")
        psnr_nodes.append(utility_psnr)
        ssim_nodes.append(utility_ssim)

    utility_psnr = (
        psnr_nodes[0] + 4.0 * psnr_nodes[1] + psnr_nodes[2]) / 6.0
    utility_ssim = (
        ssim_nodes[0] + 4.0 * ssim_nodes[1] + ssim_nodes[2]) / 6.0
    finite = bool(
        all(bool(torch.isfinite(values).all())
            for values in (*psnr_nodes, *ssim_nodes))
        and torch.isfinite(utility_psnr).all()
        and torch.isfinite(utility_ssim).all())
    return {
        "views": views,
        "owners": owners,
        "bands": bands,
        "utility_psnr": utility_psnr,
        "utility_ssim": utility_ssim,
        "finite": finite,
    }


@torch.no_grad()
def normalized_pareto_gradient(grad_psnr, grad_ssim, eps=1e-12):
    """Minimum-norm convex combination of two unit-normalized gradients."""
    grad_psnr = torch.as_tensor(grad_psnr)
    grad_ssim = torch.as_tensor(
        grad_ssim, device=grad_psnr.device, dtype=grad_psnr.dtype)
    if tuple(grad_psnr.shape) != tuple(grad_ssim.shape):
        raise ValueError("Pareto gradients have different shapes")
    finite = bool(
        torch.isfinite(grad_psnr).all()
        and torch.isfinite(grad_ssim).all())
    if not finite:
        return {
            "gradient": torch.zeros_like(grad_psnr),
            "alpha": 0.5,
            "psnr_norm": float("nan"),
            "ssim_norm": float("nan"),
            "combined_norm": float("nan"),
            "stationary": False,
            "finite": False,
        }

    psnr_norm = grad_psnr.norm()
    ssim_norm = grad_ssim.norm()
    threshold = float(eps)
    if float(psnr_norm) <= threshold and float(ssim_norm) <= threshold:
        combined = torch.zeros_like(grad_psnr)
        alpha = 0.5
    elif float(psnr_norm) <= threshold:
        combined = grad_ssim / ssim_norm
        alpha = 0.0
    elif float(ssim_norm) <= threshold:
        combined = grad_psnr / psnr_norm
        alpha = 1.0
    else:
        unit_psnr = grad_psnr / psnr_norm
        unit_ssim = grad_ssim / ssim_norm
        difference = unit_psnr - unit_ssim
        denominator = difference.square().sum()
        if float(denominator) <= threshold:
            alpha = 0.5
        else:
            numerator = (
                unit_ssim.square().sum()
                - (unit_psnr * unit_ssim).sum())
            alpha = float((numerator / denominator).clamp(0.0, 1.0))
        combined = alpha * unit_psnr + (1.0 - alpha) * unit_ssim
    combined_norm = combined.norm()
    return {
        "gradient": combined,
        "alpha": float(alpha),
        "psnr_norm": float(psnr_norm),
        "ssim_norm": float(ssim_norm),
        "combined_norm": float(combined_norm),
        "stationary": float(combined_norm) <= threshold,
        "finite": bool(torch.isfinite(combined).all()),
    }


@torch.no_grad()
def normalized_pareto_gradient_rows(grad_psnr, grad_ssim, eps=1e-12):
    """Per-owner two-objective MGDA after unit normalizing each objective.

    The first dimension is the owner dimension; all remaining dimensions are
    one owner's adjacent-band coefficient vector.  For each finite owner with
    two nonzero gradients, this returns the minimum-norm point on the segment
    joining their unit vectors.  Hence ``-gradient`` has a non-positive
    directional derivative for both objectives, and a strict negative one for
    both whenever the returned point is nonstationary.
    """
    grad_psnr = torch.as_tensor(grad_psnr)
    grad_ssim = torch.as_tensor(
        grad_ssim, device=grad_psnr.device, dtype=grad_psnr.dtype)
    if tuple(grad_psnr.shape) != tuple(grad_ssim.shape):
        raise ValueError("row Pareto gradients have different shapes")
    if grad_psnr.ndim < 2:
        raise ValueError("row Pareto gradients need an owner dimension")

    flat_psnr = grad_psnr.flatten(1)
    flat_ssim = grad_ssim.flatten(1)
    psnr_norm = flat_psnr.norm(dim=1)
    ssim_norm = flat_ssim.norm(dim=1)
    finite = (
        torch.isfinite(flat_psnr).all(dim=1)
        & torch.isfinite(flat_ssim).all(dim=1)
        & torch.isfinite(psnr_norm)
        & torch.isfinite(ssim_norm))
    nonzero = (
        finite
        & (psnr_norm > float(eps))
        & (ssim_norm > float(eps)))

    unit_psnr = torch.zeros_like(flat_psnr)
    unit_ssim = torch.zeros_like(flat_ssim)
    unit_psnr[nonzero] = (
        flat_psnr[nonzero] / psnr_norm[nonzero, None])
    unit_ssim[nonzero] = (
        flat_ssim[nonzero] / ssim_norm[nonzero, None])
    difference = unit_psnr - unit_ssim
    denominator = difference.square().sum(dim=1)
    numerator = (
        unit_ssim.square().sum(dim=1)
        - (unit_psnr * unit_ssim).sum(dim=1))
    alpha = torch.full_like(psnr_norm, 0.5)
    separated = nonzero & (denominator > float(eps))
    alpha[separated] = (
        numerator[separated] / denominator[separated]).clamp(0.0, 1.0)

    combined = (
        alpha[:, None] * unit_psnr
        + (1.0 - alpha[:, None]) * unit_ssim)
    combined[~nonzero] = 0.0
    combined_norm = combined.norm(dim=1)
    psnr_descent = (unit_psnr * combined).sum(dim=1)
    ssim_descent = (unit_ssim * combined).sum(dim=1)
    # Numerical roundoff can make an analytically zero endpoint dot product a
    # few ulps negative.  The tolerance is diagnostic only; eligibility below
    # still fails closed on non-finite or stationary rows.
    descent_tol = 32.0 * torch.finfo(combined.dtype).eps
    common_descent = (
        nonzero
        & (psnr_descent >= -descent_tol)
        & (ssim_descent >= -descent_tol))
    stationary = (~nonzero) | (combined_norm <= float(eps))
    strict_common_descent = (
        common_descent
        & ~stationary
        & (psnr_descent > descent_tol)
        & (ssim_descent > descent_tol))
    return {
        "gradient": combined.reshape_as(grad_psnr),
        "alpha": alpha,
        "psnr_norm": psnr_norm,
        "ssim_norm": ssim_norm,
        "combined_norm": combined_norm,
        "psnr_descent": psnr_descent,
        "ssim_descent": ssim_descent,
        "stationary": stationary,
        "finite": finite,
        "common_descent": common_descent,
        "strict_common_descent": strict_common_descent,
    }


def compact_pareto_gradient(pc, cameras, gts, pipe, background, cohort,
                            bands, trial_values, use_trained_exp=False):
    """Full-R MGDA gradient for a selected private compact SH tensor.

    The two objectives exactly match the signs of mean per-view PSNR and
    mean SSIM.  Base colors are detached inside ``compact_trial_point_colors``;
    ``autograd.grad`` therefore cannot populate any persistent model,
    exposure, or FastGS accumulator gradient.
    """
    if len(cameras) != len(gts):
        raise ValueError("compact Pareto cameras and ground truths differ")
    if not cameras:
        raise ValueError("compact Pareto gradient needs at least one camera")
    owners = torch.as_tensor(
        cohort, dtype=torch.long, device=pc.get_xyz.device).flatten()
    bands = torch.as_tensor(
        bands, dtype=torch.long, device=owners.device).flatten()
    values = torch.as_tensor(
        trial_values, device=owners.device).detach().requires_grad_(True)
    if owners.numel() != bands.numel() \
            or values.ndim != 3 \
            or values.shape[0] != owners.numel() \
            or values.shape[2] != 3:
        raise ValueError("compact Pareto trial tensors have invalid shapes")

    grad_psnr = torch.zeros_like(values)
    grad_ssim = torch.zeros_like(values)
    mean_log_mse = 0.0
    mean_dssim = 0.0
    for camera, gt in zip(cameras, gts):
        with torch.enable_grad():
            image = render_compact_trial(
                pc, camera, pipe, background, owners, bands, values,
                use_trained_exp=use_trained_exp)
            image = image.clamp(0.0, 1.0)
            target = gt.to(
                device=image.device, dtype=image.dtype).clamp(0.0, 1.0)
            log_mse = torch.log(
                (image - target).pow(2).mean().clamp_min(1e-12))
            dssim = 1.0 - ssim(
                image.unsqueeze(0), target.unsqueeze(0))
            view_psnr_grad = torch.autograd.grad(
                log_mse, values, retain_graph=True, create_graph=False)[0]
            view_ssim_grad = torch.autograd.grad(
                dssim, values, retain_graph=False, create_graph=False)[0]
        grad_psnr.add_(view_psnr_grad.detach())
        grad_ssim.add_(view_ssim_grad.detach())
        mean_log_mse += float(log_mse.detach())
        mean_dssim += float(dssim.detach())

    inv_views = 1.0 / float(len(cameras))
    grad_psnr.mul_(inv_views)
    grad_ssim.mul_(inv_views)
    result = normalized_pareto_gradient(grad_psnr, grad_ssim)
    result.update({
        "views": len(cameras),
        "mean_log_mse": mean_log_mse * inv_views,
        "mean_dssim": mean_dssim * inv_views,
    })
    return result


@torch.no_grad()
def score_candidates(pc, cameras, gts, pipe, background,
                     promo_candidates=None, demo_candidates=None,
                     use_trained_exp=False, objective="mse",
                     lambda_dssim=0.2, base_drop_top_band=None):
    """Exact per-candidate gains over refinement views.

    promo_candidates: {point_index: (band, delta)} virtual promotions.
    demo_candidates:  iterable of point indices (highest band removal).
    Returns (promo_gain, demo_cost): dicts point_index -> value.
      promo_gain follows Eq. exact-promotion (positive = loss decreases);
      demo_cost follows Eq. single-demotion (small/negative = safe removal).

    ``objective`` has the same semantics as :func:`joint_change`.  The default
    MSE path intentionally retains the historical perturbation-score arithmetic.
    """
    if objective not in ("mse", "train", "pareto"):
        raise ValueError(f"unknown CSA objective {objective!r}")
    promo_candidates = promo_candidates or {}
    demo_candidates = list(demo_candidates or [])
    promo_acc = {i: 0.0 for i in promo_candidates}
    demo_acc = {i: 0.0 for i in demo_candidates}
    promo_psnr = {i: 0.0 for i in promo_candidates}
    promo_ssim = {i: 0.0 for i in promo_candidates}
    demo_psnr = {i: 0.0 for i in demo_candidates}
    demo_ssim = {i: 0.0 for i in demo_candidates}
    base_psnr = 0.0
    base_ssim = 0.0
    n_views = len(cameras)
    levels = pc.csa_levels.long()
    rest = pc.get_features_rest
    for camera, gt in zip(cameras, gts):
        # Base pass once per view; every candidate then edits a single row of
        # the color buffer instead of recomputing the whole snapshot.
        base_colors, raw, dirs = snapshot_point_colors(
            pc, camera,
            drop_top_band=base_drop_top_band,
            return_raw=True)
        base_img = render_with_colors(pc, camera, pipe, background, base_colors, use_trained_exp)
        if objective == "mse":
            e, omega = surrogate_error(base_img, gt)
        elif objective == "train":
            before = image_objective(
                base_img, gt, objective="train",
                lambda_dssim=lambda_dssim)
        else:
            before_mse = float((base_img - gt).pow(2).mean().item())
            base_psnr += -10.0 * math.log10(max(before_mse, 1e-12))
            base_ssim += float(ssim(
                base_img.unsqueeze(0), gt.unsqueeze(0)).item())
        for i, (band, delta) in promo_candidates.items():
            bb = chain_band_basis(pc, camera, dirs[i:i + 1], [i], band)[0]
            edited = ((raw[i] + bb @ delta.to(raw.device)) + 0.5).clamp_min(0.0)
            colors = base_colors.clone()
            colors[i] = edited
            img = render_with_colors(pc, camera, pipe, background, colors, use_trained_exp)
            if objective == "mse":
                promo_acc[i] += perturbation_score(
                    e, img - base_img, omega)
            elif objective == "train":
                after = image_objective(
                    img, gt, objective="train",
                    lambda_dssim=lambda_dssim)
                promo_acc[i] += float((after - before).item())
            else:
                after_mse = float((img - gt).pow(2).mean().item())
                promo_psnr[i] += -10.0 * math.log10(
                    max(after_mse, 1e-12))
                promo_ssim[i] += float(ssim(
                    img.unsqueeze(0), gt.unsqueeze(0)).item())
        for i in demo_candidates:
            d = int(levels[i].item())
            if d <= 0:
                continue
            top = rest[i, rest_coeff_count(d - 1):rest_coeff_count(d), :]
            bb = chain_band_basis(pc, camera, dirs[i:i + 1], [i], d)[0]
            edited = ((raw[i] - bb @ top) + 0.5).clamp_min(0.0)
            colors = base_colors.clone()
            colors[i] = edited
            img = render_with_colors(pc, camera, pipe, background, colors, use_trained_exp)
            if objective == "mse":
                demo_acc[i] += perturbation_score(
                    e, img - base_img, omega)
            elif objective == "train":
                after = image_objective(
                    img, gt, objective="train",
                    lambda_dssim=lambda_dssim)
                demo_acc[i] += float((after - before).item())
            else:
                after_mse = float((img - gt).pow(2).mean().item())
                demo_psnr[i] += -10.0 * math.log10(
                    max(after_mse, 1e-12))
                demo_ssim[i] += float(ssim(
                    img.unsqueeze(0), gt.unsqueeze(0)).item())
    if objective == "pareto":
        inv_views = 1.0 / n_views
        mean_base_psnr = base_psnr * inv_views
        mean_base_ssim = base_ssim * inv_views
        promo_gain = {
            i: -pareto_metric_change(
                mean_base_psnr, promo_psnr[i] * inv_views,
                mean_base_ssim, promo_ssim[i] * inv_views)
            for i in promo_acc
        }
        demo_cost = {
            i: (
                0.0 if int(levels[i].item()) <= 0
                else pareto_metric_change(
                    mean_base_psnr, demo_psnr[i] * inv_views,
                    mean_base_ssim, demo_ssim[i] * inv_views))
            for i in demo_acc
        }
        return promo_gain, demo_cost
    promo_gain = {i: -v / n_views for i, v in promo_acc.items()}
    demo_cost = {i: v / n_views for i, v in demo_acc.items()}
    return promo_gain, demo_cost


@torch.no_grad()
def joint_change(pc, cameras, gts, pipe, background, promo_actions, demo_actions,
                 use_trained_exp=False, objective="mse", lambda_dssim=0.2,
                 pareto_trace=None):
    """Delta ell_joint(U, E) on held-out views (Eq. joint-verification).

    promo_actions: {point_index: (band, delta)}; demo_actions: set of indices.
    The complete virtual action is re-rendered in one pass per view, so all
    cross terms are included.

    Returns (mean loss change, mean base loss). The base loss is what sets the
    scale of a meaningful improvement on this scene, so the caller can size the
    acceptance margin against it instead of against an absolute constant.
    For the Pareto objective, an optional mutable ``pareto_trace`` is populated
    with both relative metric-loss components while the two-value return
    contract remains unchanged.
    """
    total = 0.0
    if pareto_trace is not None:
        pareto_trace.clear()
    base_loss = 0.0
    base_psnr = 0.0
    edited_psnr = 0.0
    base_ssim = 0.0
    edited_ssim = 0.0
    base_train_loss = 0.0
    edited_train_loss = 0.0
    for camera, gt in zip(cameras, gts):
        base_colors = snapshot_point_colors(pc, camera)
        base_img = render_with_colors(pc, camera, pipe, background, base_colors, use_trained_exp)
        colors = snapshot_point_colors(
            pc, camera, overrides=promo_actions, drop_top_band=set(demo_actions)
        )
        img = render_with_colors(pc, camera, pipe, background, colors, use_trained_exp)
        if objective == "mse":
            e, omega = surrogate_error(base_img, gt)
            base_loss += 0.5 * e.pow(2).sum().item() / omega
            total += perturbation_score(e, img - base_img, omega)
        elif objective == "train":
            before = image_objective(
                base_img, gt, objective="train",
                lambda_dssim=lambda_dssim)
            after = image_objective(
                img, gt, objective="train",
                lambda_dssim=lambda_dssim)
            base_loss += float(before.item())
            total += float((after - before).item())
        elif objective == "pareto":
            before_mse = float((base_img - gt).pow(2).mean().item())
            after_mse = float((img - gt).pow(2).mean().item())
            base_psnr += -10.0 * math.log10(max(before_mse, 1e-12))
            edited_psnr += -10.0 * math.log10(max(after_mse, 1e-12))
            base_ssim += float(ssim(
                base_img.unsqueeze(0), gt.unsqueeze(0)).item())
            edited_ssim += float(ssim(
                img.unsqueeze(0), gt.unsqueeze(0)).item())
            # Diagnostic only: use the exact ordinary 3DGS objective on the
            # already-rendered pair.  This never enters the metric gate, but
            # reveals whether W->G failed at training-loss generalization or
            # only at the reported-metric acceptance layer.
            base_train_loss += float(image_objective(
                base_img, gt, objective="train",
                lambda_dssim=lambda_dssim).item())
            edited_train_loss += float(image_objective(
                img, gt, objective="train",
                lambda_dssim=lambda_dssim).item())
        else:
            raise ValueError(f"unknown CSA objective {objective!r}")
    n = max(len(cameras), 1)
    if objective == "pareto":
        base_psnr /= n
        edited_psnr /= n
        base_ssim /= n
        edited_ssim /= n
        # Match metrics.py: average the per-view PSNR and SSIM values rather
        # than deriving PSNR from one cross-view mean MSE. Negative only when
        # both reported metrics improve.
        components = pareto_metric_components(
            base_psnr, edited_psnr, base_ssim, edited_ssim)
        components.update({
            "base_train_loss": base_train_loss / n,
            "edited_train_loss": edited_train_loss / n,
            "train_loss_change":
                (edited_train_loss - base_train_loss) / n,
        })
        if pareto_trace is not None:
            pareto_trace.update(components)
        return components["worst_relative_loss"], 1.0
    return total / n, base_loss / n


def virtual_promotion_updates(gbar, candidates, bands, eta_p, r_p):
    """Clipped virtual updates (Eq. virtual-promotion) from window gradients.

    gbar: (P, W, 3) exact window average, W >= max_i(2*bands[i]+1);
    candidates: list of point indices;
    bands: {point_index: next band l}.  Returns {i: (band, delta (2l+1, 3))}.
    """
    out = {}
    by_band = {}
    for i in candidates:
        by_band.setdefault(int(bands[i]), []).append(i)
    for band, owners in by_band.items():
        width = band_rows(band)
        if width > gbar.shape[1]:
            raise ValueError(
                f"probe width {gbar.shape[1]} cannot represent SH{band} "
                f"(needs {width})")
        owner_idx = torch.as_tensor(
            owners, dtype=torch.long, device=gbar.device)
        delta = -eta_p * gbar[owner_idx, :width, :]
        norm = delta.flatten(1).norm(dim=1)
        scale = torch.clamp(
            float(r_p) / (norm + 1e-12), max=1.0)
        delta = delta * scale[:, None, None]
        for i, value in zip(owners, delta.unbind(0)):
            out[i] = (band, value)
    return out
