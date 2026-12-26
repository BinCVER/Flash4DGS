#
# CSA refinement and removal perturbations (method_v4.tex), dense-storage
# port for the vanilla 3DGS backbone.
#
# All scoring happens at an immutable snapshot: geometry, opacity, and
# compositing order are frozen. Stock-backend perturbations use override_color
# with per-point colors computed in torch from the dense (level-masked)
# coefficient tensor. Inactive rows are exactly zero.
#

import math

import torch

from flash4dgs.rendering.renderer import render
from flash4dgs.utils.loss_utils import ssim
from flash4dgs.model.fourdsh import (band_basis, band_rows,
    real_sh_basis, rest_coeff_count, key_range, max_chain_band, UNIT_KEY0)

try:
    from fused_ssim import fused_ssim as _fused_ssim
    _FUSED_SSIM_AVAILABLE = True
except Exception:
    _fused_ssim = None
    _FUSED_SSIM_AVAILABLE = False

SH_C0 = 0.28209479177387814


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
    has been formed.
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


@torch.no_grad()
def score_candidates(pc, cameras, gts, pipe, background,
                     promo_candidates=None, demo_candidates=None,
                     use_trained_exp=False, objective="mse",
                     lambda_dssim=0.2):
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

    delta = clip_r(-eta_p * gbar) with clip_r(x) = min(1, r_p / ||x||) * x.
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
