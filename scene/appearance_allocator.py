#
# Counterfactual SH Allocation (method_v4.tex), dense-storage port for the
# vanilla 3DGS backbone.
#
# Screening uses the exact signed renderer-aware directional response
# (Eq. drs-v4) and promotion utilities come from counterfactual re-renders
# (Eq. activation-gain-v4).  Three allocators (opt.csa_allocator):
#   "probation": validated stagewise SH growth (VSSG) — DRS schedules a
#     zero-initialized adjacent-band cohort, isolated compact Adam trains only
#     that band, and fixed directional S/G/V gates commit or roll it back.
#   "v4" (default): monotone growth per method_v4.tex — proposals filtered by
#     the lambda_sh net utility (Eq. net-utility-v4), committed only after the
#     joint held-out check (Eq. joint-check-v4); no demotion, no hard budget.
#   "exchange": legacy v3 budgeted bidirectional exchange (demotion pool +
#     greedy coefficient-budget selector), kept for the ablation arms.
#
# Storage differs from the fork: per-point degrees d_i live in
# gaussians.csa_levels and inactive coefficient rows of the DENSE
# _features_rest tensor are held at exactly zero (grads zeroed pre-step, so
# Adam moments stay zero and masked values never move).  The counterfactual
# next-band gradient is then the plain autograd gradient of the zeroed rows —
# the fork's CUDA zero-point probe was validated bit-exact against exactly
# this quantity.
#

import hashlib
import json
import math
import time
import os
import random

import torch

from scene.band_probe import ZeroPointBandProbe
from scene.band_agreement import (
    _probation_view_key,
    compact_pareto_gradient,
    directional_crossfit_pareto,
    gate_numeric_floors,
    joint_change,
    normalized_pareto_gradient_rows,
    pareto_metric_components,
    probation_gate_accept,
    probation_gate_metrics,
    probation_owner_influence,
    probation_simpson_path_utility,
    render_compact_trial,
    score_native_degree_candidates_standard_loss,
    score_candidates,
    virtual_promotion_updates,
)
from utils.fourdsh import (UNIT_KEY0, UNIT_K, UNIT_L, UNIT_NAMES, UNIT_RANGES,
    UNIT_ROWS, NUM_UNITS, unit_admissible, unit_cover_levels)
from utils.fourdsh import (band_chain, band_rows, band_rows_tensor,
    rest_coeff_count, rest_prefix_tensor)
from utils.training_resume import (
    scheduled_densification_iterations,
    scheduled_fastgs_final_prunes,
)

try:
    # The 3dgs_accel rasterizer requires dc/shs passed separately on the SH
    # path (separate_sh=False feeds it an empty dc buffer -> CUDA crash).
    from diff_gaussian_rasterization import SparseGaussianAdam  # noqa: F401
    SEPARATE_SH = True
except Exception:
    SEPARATE_SH = False


PROBATION_PROBE_SEMANTICS = "batch_frozen_distinct_v1"
PROBATION_ADAM_TIME_SEMANTICS = "per_camera_dense_zero_grad_v2"
PROBATION_PROPOSAL_SEMANTICS = \
    "ordered_cross_adam1_with_euclidean_reliability_v1"
PROBATION_ACCEPTANCE_SEMANTICS = \
    "standard_loss_s_fp32_interval_rank_strict_both_no_grad_geometric_prefix_v4"
PROBATION_SCHEDULER_SEMANTICS = \
    "single_frontier_least_tested_high_band_tie_v3"
PROBATION_MODAL_TAIL_SEMANTICS = "rotation_invariant_modal_tail_v1"
PROBATION_GATE_CERTIFICATE_SEMANTICS = \
    "alternating_fps_directional_crossfit_lcb_v1"
DUAL_PROBE_SEMANTICS = \
    "frozen_disjoint_logmse_dssim_cross_owner_mgda_bandfair_v2"


def band_scalars(l):
    """RGB scalars added/removed by an adjacent band move.

    Static SH: 3(2l+1). Under an active band chain (4D linearized bands),
    3 * chain rows of band l."""
    return 3 * band_rows(l)


def active_scalars(levels):
    """C(d) = sum_i 3 * rest_rows(d_i) from a levels tensor."""
    lv = levels.long()
    return int((3 * rest_prefix_tensor(lv)).sum().item())


def level_histogram(levels, through=8):
    """JSON-ready full SH histogram, including empty high-level bins."""
    lv = levels.long()
    return {
        f"d{degree}": int((lv == degree).sum().item())
        for degree in range(int(through) + 1)
    }


def owner_order_sha256(owners):
    values = torch.as_tensor(
        owners, dtype=torch.int64).detach().cpu().contiguous()
    return hashlib.sha256(values.numpy().tobytes()).hexdigest()


def standard_loss_screen_certificate_sha256(owners, gains, floors,
                                            lower_bounds):
    """Hash the frozen owner order and its float64 S certificates."""
    owner_values = torch.as_tensor(
        owners, dtype=torch.int64).detach().cpu().contiguous()
    certificate = torch.stack((
        torch.as_tensor(gains, dtype=torch.float64),
        torch.as_tensor(floors, dtype=torch.float64),
        torch.as_tensor(lower_bounds, dtype=torch.float64),
    ), dim=1).detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(owner_values.numpy().tobytes())
    digest.update(certificate.numpy().tobytes())
    return digest.hexdigest()


def dual_probe_partition(num_views):
    """Deterministically split one frozen W batch without extra renders.

    Alternating positions reduce any ordering bias in the sampled camera list.
    Each objective needs at least two views for its own cross U-statistic.
    """
    num_views = int(num_views)
    if num_views < 4 or num_views % 2 != 0:
        raise ValueError(
            "dual-cross W must contain an even number of at least four views")
    return (
        tuple(range(0, num_views, 2)),
        tuple(range(1, num_views, 2)),
    )


def opportunity_fair_target_band(
        eligible, next_band, band_events, max_band):
    """Choose one nonempty adjacent band by opportunity count, not capacity.

    The least-tested target band wins; a tie goes to the higher band so a
    newly reachable SH frontier is not hidden behind a larger low-order
    population.  The counter changes only how often a band is audited.  It
    never prescribes how many owners must pass or remain at that band.
    """
    eligible = torch.as_tensor(eligible, dtype=torch.bool)
    next_band = torch.as_tensor(
        next_band, device=eligible.device, dtype=torch.long)
    band_events = torch.as_tensor(
        band_events, device=eligible.device, dtype=torch.long)
    if eligible.ndim != 1 or next_band.shape != eligible.shape:
        raise ValueError(
            "opportunity-fair scheduler needs aligned one-dimensional rows")
    if band_events.ndim != 1 \
            or band_events.shape[0] < int(max_band) + 1:
        raise ValueError(
            "opportunity-fair scheduler has an invalid event counter")
    bands = next_band[
        eligible
        & (next_band >= 1)
        & (next_band <= int(max_band))].unique().tolist()
    if not bands:
        return None
    return min(
        (int(band) for band in bands),
        key=lambda band: (int(band_events[band].item()), -band))


def epsilon_pareto_accept(
        components, mode="relative", relative_gate=0.0,
        material_gain=0.0, loss_epsilon=0.0):
    """Return an auditable Pareto/epsilon-Pareto gate decision.

    ``relative`` exactly preserves the historical worst-relative-loss gate.
    ``epsilon`` accepts either a strict two-metric improvement beyond
    ``relative_gate``, or a material reduction of one error while bounding
    the increase of the other.  Both thresholds use the same dimensionless
    coordinates: relative geometric-mean MSE and relative DSSIM.  This avoids
    an arbitrary exchange rate between PSNR dB and absolute SSIM.
    """
    if mode not in ("relative", "strict", "epsilon"):
        raise ValueError(
            "Pareto gate mode must be 'relative', 'strict', or 'epsilon'")
    required = {
        "worst_relative_loss",
        "relative_psnr_loss", "relative_dssim_loss"}
    missing = sorted(required - set(components))
    if missing:
        raise ValueError(
            f"Pareto gate components miss {missing}")
    values = {
        key: float(components[key])
        for key in required}
    finite = all(math.isfinite(value) for value in values.values())
    if mode in ("relative", "strict"):
        branch = (
            mode
            if finite
            and values["worst_relative_loss"] < -float(relative_gate)
            else None)
    else:
        gain = float(material_gain)
        epsilon = float(loss_epsilon)
        if not math.isfinite(gain) or not math.isfinite(epsilon) \
                or gain <= epsilon or epsilon < 0.0:
            raise ValueError(
                "epsilon-Pareto requires finite material_gain > "
                "loss_epsilon >= 0")
        psnr_loss = values["relative_psnr_loss"]
        dssim_loss = values["relative_dssim_loss"]
        strict_both = (
            values["worst_relative_loss"] < -float(relative_gate))
        psnr_trade = (
            psnr_loss <= -gain
            and dssim_loss <= epsilon)
        ssim_trade = (
            dssim_loss <= -gain
            and psnr_loss <= epsilon)
        branch = (
            "strict_both" if finite and strict_both
            else "psnr_gain" if finite and psnr_trade
            else "ssim_gain" if finite and ssim_trade
            else None)
    return {
        "mode": mode,
        "accepted": branch is not None,
        "branch": branch,
        "finite": finite,
        "relative_gate": float(relative_gate),
        "material_gain": float(material_gain),
        "loss_epsilon": float(loss_epsilon),
    }












def finite_json(value):
    """Recursively replace non-finite floats before strict JSON serialization."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: finite_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite_json(item) for item in value]
    return value










@torch.no_grad()
def linear_promo_gain(gbar, updates):
    """Closed-form first-order promotion gain (linearized Eq. counterfactual-v4).

    The update actually committed is Delta = clip_r(-eta_p * gbar), so the exact
    first-order decrease of the normalized loss from applying it is

        U+ = -<gbar_{i,l}, Delta_{i,l}>
           = eta_p * ||gbar||^2   (unclipped)   |   r * ||gbar||   (clipped)

    Because it contracts the same Delta that would be written, the estimate is
    consistent with the real edit, and it is in the same normalized-loss units as
    the render-based score, so the acceptance filter and gate thresholds carry
    over unchanged.  Costs no renders; the joint held-out gate still verifies the
    committed batch nonlinearly.
    """
    values = {}
    by_band = {}
    for i, (band, delta) in updates.items():
        by_band.setdefault(int(band), []).append((i, delta))
    for band, actions in by_band.items():
        owners = [i for i, _ in actions]
        owner_idx = torch.as_tensor(
            owners, dtype=torch.long, device=gbar.device)
        delta = torch.stack([value for _, value in actions]).to(gbar.device)
        g = gbar[owner_idx, : band_rows(band), :]
        gain = -(g * delta).sum(dim=(1, 2))
        values.update(zip(owners, gain.tolist()))
    # Preserve the input proposal order for historical runs and deterministic
    # tie handling in the optional prefix gate.
    return {i: float(values[i]) for i in updates}


def checkpoint_band_energies(dense_rest, max_band):
    """Per-band squared L2 energies E[i, l-1] of a dense rest tensor."""
    n = dense_rest.shape[0]
    energies = torch.zeros((n, max_band), device=dense_rest.device)
    for l in range(1, max_band + 1):
        lo, hi = rest_coeff_count(l - 1), rest_coeff_count(l)
        if dense_rest.shape[1] < hi:
            break
        energies[:, l - 1] = dense_rest[:, lo:hi, :].pow(2).sum(dim=(1, 2))
    return energies


def prefix_greedy_allocation(energies, budget_scalars, max_band):
    """Vectorized prefix-constrained greedy rank-cut (Eq. allocation-v4 init).

    energies: (N, max_band) band energies.  Returns uint8 levels (N,).
    A point may hold band l only if it holds bands 1..l-1; bands are admitted
    globally by energy per scalar until the budget is exhausted.
    """
    n = energies.shape[0]
    device = energies.device
    levels = torch.zeros(n, dtype=torch.long, device=device)
    remaining = int(budget_scalars)
    for _ in range(max_band * 4):
        open_mask = levels < max_band
        if not bool(open_mask.any()) or remaining <= 0:
            break
        next_band = levels + 1
        cost = 3 * band_rows_tensor(next_band)
        score = torch.full((n,), -1.0, device=device)
        idx = open_mask.nonzero(as_tuple=True)[0]
        score[idx] = energies[idx, levels[idx]] / cost[idx].float()
        order = score.argsort(descending=True)
        order = order[score[order] > 0]
        if order.numel() == 0:
            break
        csum = torch.cumsum(cost[order], dim=0)
        admit = order[csum <= remaining]
        if admit.numel() == 0:
            break
        remaining -= int(cost[admit].sum().item())
        levels[admit] += 1
    return levels.to(torch.uint8)


def rendered_band_saliency(gaussians, cameras, gts, pipe, background, max_band,
                           use_trained_exp=False, lambda_dssim=0.2):
    """Per-band saliency S[i, l] = sum_v <dL/dc_il, c_il>^2 over `cameras`.

    Band energy ||c||^2 ranks coefficients by magnitude, which says nothing
    about whether they change the rendered image: a large coefficient on a
    Gaussian that is tiny, occluded, or facing away is free to drop, and a
    small one on a large foreground Gaussian is not.  This scores what actually
    matters -- the loss increase from zeroing the band.

    The squared inner product is the diagonal Gauss-Newton (empirical Fisher)
    estimate of that increase.  The first-order term <dL/dc, c> is the obvious
    alternative but it vanishes at convergence, which is exactly where this is
    called, so it would rank on gradient noise.
    """
    import gaussian_renderer as _gr
    render = getattr(_gr, "flash4dgs_backbone_render", _gr.render)
    from utils.loss_utils import l1_loss, ssim

    rest = gaussians._features_rest
    sal = torch.zeros((rest.shape[0], max_band), device=rest.device)
    for camera, gt in zip(cameras, gts):
        pkg = render(camera, gaussians, pipe, background,
                     use_trained_exp=use_trained_exp, separate_sh=SEPARATE_SH)
        img = pkg["render"]
        if camera.alpha_mask is not None:
            img = img * camera.alpha_mask.to(img.device)
        loss = ((1.0 - lambda_dssim) * l1_loss(img, gt)
                + lambda_dssim * (1.0 - ssim(img, gt)))
        g = torch.autograd.grad(loss, rest, retain_graph=False)[0]
        with torch.no_grad():
            for l in range(1, max_band + 1):
                lo, hi = rest_coeff_count(l - 1), rest_coeff_count(l)
                if rest.shape[1] < hi:
                    break
                sal[:, l - 1] += (g[:, lo:hi, :] * rest[:, lo:hi, :]).sum(dim=(1, 2)).pow(2)
    return sal


@torch.no_grad()
def initial_allocation_from_checkpoint(gaussians, budget_scalars, max_band, scores=None):
    """One-shot rank-cut allocation seeded from a loaded dense checkpoint.

    Fills the coefficient budget by per-band checkpoint energy (this doubles
    as the Reduced-3DGS-style capacity-calibrated baseline) and re-applies the
    checkpoint coefficients under the granted level mask.  `scores` overrides
    the energy ranking with any (N, max_band) criterion, e.g. the rendered
    saliency above.
    Requires gaussians.csa_reference_rest_cpu to be stashed by the caller.
    """
    ref = getattr(gaussians, "csa_reference_rest_cpu", None)
    if ref is None or ref.numel() == 0:
        raise ValueError("checkpoint_energy init needs csa_reference_rest_cpu")
    device = gaussians.get_xyz.device
    ref_gpu = ref.to(device)
    if scores is not None:
        energies = scores.to(device)
    else:
        ckpt_band = min(max_band, int(round((ref.shape[1] + 1) ** 0.5)) - 1)
        energies = checkpoint_band_energies(ref_gpu, ckpt_band)
        if ckpt_band < max_band:
            energies = torch.cat(
                [energies, torch.zeros((energies.shape[0], max_band - ckpt_band), device=device)],
                dim=1)
    levels = prefix_greedy_allocation(energies, budget_scalars, max_band)
    gaussians.csa_set_levels_from_reference(levels, ref_gpu)
    del ref_gpu
    return levels


class CoefficientBudget:
    """Active non-DC scalar budget B_app (Eq. capacity-v4)."""

    def __init__(self, max_band, budget_scalars):
        self.max_band = int(max_band)
        self.budget = int(budget_scalars)
        self.max_violation = 0

    @staticmethod
    def from_fraction(num_points, max_band, fraction):
        full = 3 * int(num_points) * rest_coeff_count(int(max_band))
        return CoefficientBudget(max_band, int(round(fraction * full)))

    def utilization(self, levels):
        return active_scalars(levels) / max(self.budget, 1)

    def observe(self, levels):
        v = max(0, active_scalars(levels) - self.budget)
        self.max_violation = max(self.max_violation, v)
        return v

    def assert_within(self, levels):
        v = self.observe(levels)
        if v > 0:
            raise AssertionError(f"appearance capacity exceeds budget by {v} scalars")


def greedy_exchange(promos, demos, free_scalars, margin, round_limit):
    """Greedy approximation of Eq. allocation-v4.

    promos: list of (owner, band, gain) with gain > 0 filtered by caller.
    demos:  list of (owner, band, damage) — cooldown-filtered by caller.
    free_scalars: B_app - C(current).
    Returns (accepted_promos, accepted_demos) as lists of the same tuples.

    Rules: non-positive-damage demotions are accepted independently first
    (they free capacity and improve the surrogate); promotions are ranked by
    gain per added scalar; once free capacity is exhausted, a promotion is
    funded by the least-damaging positive demotions and kept only when its
    gain exceeds their aggregate damage by `margin`.  Owners stay disjoint.
    """
    promos = sorted(promos, key=lambda t: t[2] / band_scalars(t[1]), reverse=True)
    demos = sorted(demos, key=lambda t: t[2] / band_scalars(t[1]))
    used = set()
    acc_p, acc_d = [], []
    free = int(free_scalars)

    for j, q, dmg in demos:
        if len(acc_p) + len(acc_d) >= round_limit:
            break
        if dmg <= 0.0 and j not in used:
            acc_d.append((j, q, dmg))
            used.add(j)
            free += band_scalars(q)

    fund_pool = [t for t in demos if t[2] > 0.0]
    for i, l, gain in promos:
        if len(acc_p) + len(acc_d) >= round_limit:
            break
        if i in used:
            continue
        cost = band_scalars(l)
        if cost <= free:
            acc_p.append((i, l, gain))
            used.add(i)
            free -= cost
            continue
        released, damage, bundle = 0, 0.0, []
        for j, q, dmg in fund_pool:
            if j in used or any(j == b[0] for b in bundle):
                continue
            bundle.append((j, q, dmg))
            released += band_scalars(q)
            damage += dmg
            if released + free >= cost:
                break
        if released + free < cost:
            continue
        if gain <= damage + margin:
            continue
        if len(acc_p) + len(acc_d) + 1 + len(bundle) > round_limit:
            continue
        acc_p.append((i, l, gain))
        used.add(i)
        for b in bundle:
            acc_d.append(b)
            used.add(b[0])
        free += released - cost
    return acc_p, acc_d


class VerifiedAppearanceAllocator:
    """Screening -> render refinement -> proposal (v4) or exchange -> joint gate."""

    def __init__(self, opt, num_points, device="cuda"):
        self.mode = str(opt.csa_allocator)
        self.score_mode = str(getattr(opt, "csa_score", "render"))
        self.probe_stat = str(getattr(opt, "csa_probe_stat", "mean"))
        self.objective = str(getattr(opt, "csa_objective", "train"))
        self.lambda_dssim = float(getattr(opt, "lambda_dssim", 0.2))
        self.depth_l1_weight_init = float(
            getattr(opt, "depth_l1_weight_init", 0.0))
        self.depth_l1_weight_final = float(
            getattr(opt, "depth_l1_weight_final", 0.0))
        self.gate_backoff = bool(getattr(opt, "csa_gate_backoff", False))
        # Controls: random matched trajectory / no held-out verification.
        self.random_identities = bool(getattr(opt, "csa_random_identities", False))
        self.skip_verification = bool(getattr(opt, "csa_skip_verification", False))
        # Component ablations (defaults reproduce the method).
        self.agreement_filter = str(getattr(opt, "csa_agreement_filter", "positive"))
        self.step_scaling = str(getattr(opt, "csa_step_scaling", "agreement"))
        self.selection = str(getattr(opt, "csa_selection", "agreement"))
        self.direct_commit = bool(getattr(opt, "csa_direct_commit", False))
        if self.agreement_filter not in ("positive", "none") \
                or self.step_scaling not in ("agreement", "fixed") \
                or self.selection not in ("agreement", "residual"):
            raise ValueError("unknown component-ablation setting")
        self.residual_score = None   # (N,) visibility-weighted residual of the current W window
        # Rebuttal controls (defaults reproduce the method).
        self.random_accept = float(getattr(opt, "csa_random_accept", -1.0))
        self.row_budget = int(getattr(opt, "csa_row_budget", 0))
        self.member_filter = str(getattr(opt, "csa_member_filter", "none"))
        if self.member_filter not in ("none", "first_order"):
            raise ValueError("unknown csa_member_filter")
        self._control_rng = random.Random(20261106)
        self.first_order_contribution = None   # driver hook, see _first_order_contribution
        self.proposal_diagnostics = None       # driver hook, see _proposal_diagnostics
        self._identity_rng = torch.Generator(device=device)
        self._identity_rng.manual_seed(20260905)
        self.lambda_sh = float(opt.csa_lambda_sh)
        self.use_reference_updates = bool(getattr(opt, "csa_reference_updates", False))
        self.max_band = int(opt.csa_max_band)
        self.budget_scalars = int(opt.csa_budget_scalars)
        self.budget_fraction = float(opt.csa_budget_frac)
        if self.budget_scalars > 0:
            self.budget = CoefficientBudget(self.max_band, self.budget_scalars)
        else:
            self.budget = CoefficientBudget.from_fraction(
                num_points, self.max_band, self.budget_fraction)
        sketches = max(0, int(opt.csa_sketches))
        self.use_sketch_screen = int(opt.csa_sketches) > 0
        self.probe = ZeroPointBandProbe(
            num_points, num_sketches=sketches, device=device,
            max_band=self.max_band)
        # PSNR/SSIM are gate-only metrics.  The live controller owns exactly
        # one probe accumulator driven by the configured 3DGS training loss.
        self.probe_aux = None
        self.window_views = int(opt.csa_window_views)
        self.min_views = int(opt.csa_min_views)
        self.probe_coherence_min = float(
            getattr(opt, "csa_probe_coherence_min", 0.0))
        self.modal_tail = bool(getattr(opt, "csa_modal_tail", False))
        self.shortlist = int(opt.csa_shortlist)
        self.demo_pool_size = int(opt.csa_demo_pool)
        self.screen_views = int(getattr(opt, "csa_screen_views", 0))
        self.refine_views = int(opt.csa_refine_views)
        self.verify_views = int(opt.csa_verify_views)
        self.eta_p = float(opt.csa_eta_p)
        self.probe_ema = float(getattr(opt, "csa_probe_ema", 0.0))
        self.tau_rel = float(getattr(opt, "csa_tau_rel", 0.0))
        self.r_p = float(opt.csa_clip_radius)
        self.tau = float(opt.csa_tau)
        self.margin = float(opt.csa_margin)
        self.cooldown = int(opt.csa_cooldown)
        self.round_limit = int(opt.csa_round_limit)
        self.device = torch.device(device)
        self.version = 0
        self.epoch = 0
        self.stats = {"accepted": 0, "rejected": 0, "promoted": 0, "demoted": 0}
        self._screen_trace = {}
        self.last_promo_iter = torch.full((num_points,), -10 ** 9, dtype=torch.long,
                                          device=self.device)
        # VSSG keeps all row-owned state here so topology callbacks and
        # checkpoint validation cannot silently detach it from its Gaussian.
        # Old allocator modes allocate none of these tensors and retain their
        # historical behavior and memory footprint.
        self.probation_steps = int(getattr(opt, "csa_probation_steps", 64))
        self.probation_cohort = int(getattr(opt, "csa_probation_cohort", 8192))
        self.probation_beta = float(getattr(opt, "csa_probation_beta", 0.25))
        self.probation_dwell = int(getattr(opt, "csa_probation_dwell", 64))
        self.probation_retry = int(getattr(opt, "csa_probation_retry", 512))
        self.probation_lr = float(getattr(opt, "csa_probation_lr", 0.0))
        self.probation_selector = str(
            getattr(opt, "csa_probation_selector", "probe"))
        self.tangent_endpoints = str(
            getattr(opt, "csa_tangent_endpoints", "path"))
        self.path_max_passes = int(
            getattr(opt, "csa_path_max_passes", 3))
        self.purify_steps = int(getattr(opt, "csa_purify_steps", 0))
        self.purify_lr_scale = float(
            getattr(opt, "csa_purify_lr_scale", 0.25))
        self.gate_psnr_tol = float(getattr(opt, "csa_gate_psnr_tol", 0.0))
        self.gate_ssim_tol = float(getattr(opt, "csa_gate_ssim_tol", 0.0))
        self.gate_certificate = str(
            getattr(opt, "csa_gate_certificate", "mean"))
        self.gate_lcb_z = float(
            getattr(opt, "csa_gate_lcb_z", 1.0))
        self.gate_null_ulps = int(
            getattr(opt, "csa_gate_null_ulps", 8))
        self.pareto_gate = str(
            getattr(opt, "csa_pareto_gate", "relative"))
        self.pareto_gain = float(
            getattr(opt, "csa_pareto_gain", 0.0))
        self.pareto_epsilon = float(
            getattr(opt, "csa_pareto_epsilon", 0.0))
        # "loss" keeps the v4 fixed-batch proposal and band scheduling but
        # accepts on the relative training-loss change (tau_rel * L_D).
        self.fixed_batch = self.pareto_gate in ("epsilon", "loss")
        self.band_units = str(getattr(opt, "csa_band_units", "prefix"))
        self.unit_cycle = None
        self.unit_slot = 0
        self.target_unit = None
        self.admissible_now = None
        if self.band_units not in ("prefix", "split_gated", "split_free"):
            raise ValueError(
                "csa_band_units must be 'prefix', 'split_gated' or 'split_free'")
        if self.band_units != "prefix":
            cycle = [int(x) for x in str(
                getattr(opt, "csa_unit_cycle", "")).split(",") if x.strip()]
            if sorted(cycle) != list(range(NUM_UNITS)):
                raise ValueError(
                    "split band units need --csa_unit_cycle, a permutation of "
                    "0..10")
            self.unit_cycle = cycle
        self.metric_band_events = (
            torch.zeros(
                self.max_band + 1, dtype=torch.long, device=self.device)
            if self.fixed_batch else None)
        if self.objective != "train":
            raise ValueError(
                "CSA optimization is locked to the unchanged 3DGS "
                "L1+DSSIM loss; PSNR/SSIM may only be evaluated by "
                "no-grad acceptance gates")
        if not math.isclose(
                self.lambda_dssim, 0.2,
                rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(
                "CSA is locked to the standard 3DGS loss with "
                "lambda_dssim=0.2")
        if self.depth_l1_weight_init != 0.0 \
                or self.depth_l1_weight_final != 0.0:
            raise ValueError(
                "CSA is locked to the standard 3DGS image loss; "
                "depth regularization must be disabled")
        if self.probe_stat not in ("mean", "cross"):
            raise ValueError(
                "CSA probe statistic must be 'mean' or 'cross'")
        if self.probe_stat == "cross":
            if self.window_views < 2:
                raise ValueError(
                    "cross-view CSA screening requires at least two W views")
            if not 0.0 <= self.probe_coherence_min <= 1.0:
                raise ValueError(
                    "CSA probe coherence threshold must be in [0, 1]")
        if self.pareto_gate not in ("relative", "strict", "epsilon", "loss"):
            raise ValueError(
                "csa_pareto_gate must be 'relative', 'strict', 'epsilon', "
                "or 'loss'")
        for name, value in (
                ("csa_pareto_gain", self.pareto_gain),
                ("csa_pareto_epsilon", self.pareto_epsilon)):
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")
        if self.pareto_gate == "epsilon" \
                and self.pareto_gain <= self.pareto_epsilon:
            raise ValueError(
                "epsilon-Pareto requires csa_pareto_gain > "
                "csa_pareto_epsilon")
        if self.fixed_batch:
            if self.mode not in ("v4", "probation") \
                    or self.objective != "train":
                raise ValueError(
                    "epsilon metric gating requires v4/probation with the "
                    "unchanged 3DGS training objective")
            if self.probe_stat != "cross":
                raise ValueError(
                    "epsilon metric gating requires a cross-view "
                    "training-loss probe")
            if self.mode == "v4" and self.score_mode != "linear":
                raise ValueError(
                    "v4 epsilon gating requires linear training-loss "
                    "proposals")
            if self.gate_backoff and self.mode != "probation":
                raise ValueError(
                    "v4 epsilon metric gating forbids prefix backoff")
            if self.mode == "v4" and self.shortlist > 0:
                raise ValueError(
                    "v4 epsilon gating is uncapped; set csa_shortlist <= 0")
            if self.refine_views <= 0 or self.verify_views <= 0:
                raise ValueError(
                    "epsilon metric gating requires positive G and V views")
            if self.probe_ema != 0.0:
                raise ValueError(
                    "epsilon metric gating requires a fresh unweighted W")
            if self.mode == "probation" \
                    and self.gate_certificate != "mean":
                raise ValueError(
                    "probation epsilon trade-off acceptance currently "
                    "requires the aggregate mean G/V certificate")
        if self.mode == "v4" and not self.fixed_batch:
            raise ValueError(
                "v4 requires the no-grad PSNR/SSIM epsilon acceptance gate "
                "or the relative training-loss gate")
        if self.band_units != "prefix" and (
                self.mode != "v4" or not self.fixed_batch
                or self.selection != "agreement" or self.random_identities
                or self.probe_stat != "cross"):
            raise ValueError(
                "split band units require v4 with a fixed-batch gate, "
                "agreement selection, cross probes and no random identities")
        if self.mode == "probation" and self.pareto_gate != "strict":
            raise ValueError(
                "probation requires the strict no-grad PSNR/SSIM "
                "acceptance gate; both metrics must improve")
        if self.mode == "probation":
            if self.screen_views < 0:
                raise ValueError("VSSG screen view count must be non-negative")
            if self.window_views < 2:
                raise ValueError(
                    "VSSG frozen cross-view probation requires at least two W views")
            if not 0.0 <= self.probe_coherence_min <= 1.0:
                raise ValueError(
                    "VSSG probe coherence threshold must be in [0, 1]")
            if self.probation_steps <= 0:
                raise ValueError("csa_probation_steps must be positive")
            if self.probation_cohort <= 0:
                raise ValueError("csa_probation_cohort must be positive")
            if self.probation_beta < 0.0:
                raise ValueError("csa_probation_beta must be non-negative")
            if self.probation_dwell < 0 or self.probation_retry < 0:
                raise ValueError("VSSG dwell/retry cooldowns must be non-negative")
            if self.probation_selector != "probe":
                raise ValueError(
                    "VSSG probation is locked to the ordinary-loss probe "
                    "selector; metric-gradient tangent selectors are disabled")
            if self.purify_steps != 0:
                raise ValueError(
                    "ordinary-loss probe probation forbids post-selection "
                    "purification")
            if self.tangent_endpoints not in ("off", "both", "path"):
                raise ValueError(
                    "VSSG tangent endpoints must be 'off', 'both', or 'path'")
            if self.path_max_passes <= 0:
                raise ValueError("csa_path_max_passes must be positive")
            if self.purify_steps < 0:
                raise ValueError("VSSG purification steps must be non-negative")
            if self.tangent_endpoints == "path" and self.purify_steps > 0:
                raise ValueError(
                    "VSSG path attribution requires csa_purify_steps=0; "
                    "post-sieve R optimization would change the proposal and "
                    "add another exact R query")
            if self.probation_selector == "tangent" \
                    and self.tangent_endpoints == "path" \
                    and self.gate_backoff \
                    and self.screen_views == 0:
                raise ValueError(
                    "VSSG path attribution with csa_gate_backoff requires an "
                    "independent csa_screen_views > 0; when S=G, prefix "
                    "backoff would re-select owners on the attribution split")
            if self.purify_steps > 0 and self.purify_lr_scale <= 0.0:
                raise ValueError(
                    "VSSG purification LR scale must be positive")
            if self.gate_psnr_tol < 0.0 or self.gate_ssim_tol < 0.0:
                raise ValueError("VSSG gate tolerances must be non-negative")
            if self.gate_certificate not in (
                    "mean", "directional_crossfit"):
                raise ValueError(
                    "VSSG gate certificate must be 'mean' or "
                    "'directional_crossfit'")
            if not math.isfinite(self.gate_lcb_z) \
                    or self.gate_lcb_z < 0.0:
                raise ValueError(
                    "VSSG gate LCB z must be finite and non-negative")
            if self.gate_null_ulps < 0:
                raise ValueError(
                    "VSSG gate null ULP count must be non-negative")
            if self.gate_certificate == "directional_crossfit" \
                    and (
                        self.refine_views < 4
                        or self.verify_views < 4):
                raise ValueError(
                    "VSSG directional cross-fit needs at least four G and "
                    "four V views")
            self.next_eligible_iter = torch.full(
                (num_points,), -10 ** 9, dtype=torch.long, device=self.device)
            self.last_trial_iter = torch.full(
                (num_points,), -10 ** 9, dtype=torch.long, device=self.device)
            self.coverage_events = torch.zeros(
                self.max_band + 1, dtype=torch.long, device=self.device)
            self.coverage_owners = torch.zeros(
                self.max_band + 1, dtype=torch.long, device=self.device)
            self.trial = None
            self.pending_probe_trace = {}
        else:
            self.next_eligible_iter = None
            self.last_trial_iter = None
            self.coverage_events = None
            self.coverage_owners = None
            self.trial = None
            self.pending_probe_trace = {}

    # ---- lifecycle -------------------------------------------------------

    def set_handoff_budget(self, num_points):
        """Fix the one-time rank-cut target against the densified topology.

        The driver is constructed before warm-start densification, so its
        initial fractional budget is necessarily provisional. B_init is
        defined at the handoff: recompute it once from the final point count
        (or keep the user-supplied absolute target), then checkpoint that
        absolute value for every subsequent resume.
        """
        if self.budget_scalars > 0:
            self.budget = CoefficientBudget(self.max_band, self.budget_scalars)
        else:
            self.budget = CoefficientBudget.from_fraction(
                int(num_points), self.max_band, self.budget_fraction)
        return self.budget.budget

    def sync_points(self, gaussians, enforce_budget=True):
        p = int(gaussians.get_xyz.shape[0])
        if p != self.probe.num_points or p != int(self.last_promo_iter.shape[0]):
            raise RuntimeError(
                "CSA row state does not match the Gaussian topology; "
                "apply the exact owner provenance before syncing")
        if self.mode == "probation" and (
                p != int(self.next_eligible_iter.shape[0])
                or p != int(self.last_trial_iter.shape[0])):
            raise RuntimeError(
                "VSSG probation row state does not match the Gaussian topology")
        if self.probe_aux is not None and p != self.probe_aux.num_points:
            raise RuntimeError(
                "CSA auxiliary probe state does not match the Gaussian topology")
        if self.mode == "exchange" and enforce_budget:
            self.budget.assert_within(gaussians.csa_levels)

    def accumulate_probe(self, probe_grad, visibility, objective=None):
        if self.probe_stat != "dual_cross":
            if objective not in (None, "single"):
                raise ValueError(
                    "single-objective CSA probe received a split objective")
            self.probe.accumulate(probe_grad, visibility)
            return
        if objective == "psnr":
            self.probe.accumulate(probe_grad, visibility)
        elif objective == "ssim":
            self.probe_aux.accumulate(probe_grad, visibility)
        else:
            raise ValueError(
                "dual-cross accumulation requires objective psnr or ssim")

    def window_ready(self):
        # cadence counts fresh probe renders, not the decayed effective weight
        if self.probe_stat == "dual_cross":
            return (
                self.probe.new_views + self.probe_aux.new_views
                >= self.window_views
                and self.probe.new_views >= 2
                and self.probe_aux.new_views >= 2)
        return self.probe.new_views >= self.window_views

    # ---- validated stagewise SH growth (VSSG) ---------------------------

    @property
    def probation_active(self):
        return self.trial is not None










    # ---- one allocation event (Eqs. drs/promotion/demotion/joint) --------

    @torch.no_grad()
    def allocation_event(self, iteration, gaussians, cameras, gts, pipe, background,
                         use_trained_exp=False):
        if self.mode == "probation":
            raise RuntimeError(
                "VSSG uses start_probation/finish_probation, not allocation_event")
        self.epoch += 1
        levels = gaussians.csa_levels
        levels_int = levels.long()
        next_band = levels_int + 1
        c_next = (3 * band_rows_tensor(next_band)).float()

        # The bi-objective protocol uses one immutable W snapshot but sends
        # each camera to exactly one objective accumulator.  Both accumulators
        # therefore hold independent, equal-size cross U-statistics while the
        # total number of W renders/backwards remains ``window_views``.
        if self.probe_stat == "dual_cross":
            stats_psnr = self.probe.window_stats(
                min_views=max(self.min_views, 2))
            stats_ssim = self.probe_aux.window_stats(
                min_views=max(self.min_views, 2))
            if not bool(stats_psnr.get("cross_valid", False)) \
                    or not bool(stats_ssim.get("cross_valid", False)):
                raise RuntimeError(
                    "dual-cross CSA screen requires two fresh unweighted "
                    "objective windows")
            raw_psnr = stats_psnr["cross_sq"]
            raw_ssim = stats_ssim["cross_sq"]
            coherence_psnr = stats_psnr["normalized_coherence"]
            coherence_ssim = stats_ssim["normalized_coherence"]
            mgda = normalized_pareto_gradient_rows(
                stats_psnr["gbar"], stats_ssim["gbar"])
            base_eligible = (
                stats_psnr["eligible"]
                & stats_ssim["eligible"]
                & (levels_int < self.max_band)
                & torch.isfinite(raw_psnr)
                & torch.isfinite(raw_ssim)
                & torch.isfinite(coherence_psnr)
                & torch.isfinite(coherence_ssim)
                & mgda["finite"])
            positive = (
                base_eligible
                & (raw_psnr > 0.0)
                & (raw_ssim > 0.0))
            coherent = (
                positive
                & (coherence_psnr >= self.probe_coherence_min)
                & (coherence_ssim >= self.probe_coherence_min))
            eligible_all = (
                coherent
                & mgda["common_descent"]
                & ~mgda["stationary"])
            target_band = opportunity_fair_target_band(
                eligible_all, next_band, self.dual_band_events,
                self.max_band)
            eligible = (
                eligible_all
                if target_band is None
                else eligible_all & (next_band == int(target_band)))
            score = mgda["combined_norm"] / c_next
            score[~eligible | ~torch.isfinite(score)] = -1.0
            cand_idx = eligible.nonzero(as_tuple=True)[0]
            k = int(cand_idx.numel())
            all_band_rankable = int(eligible_all.sum().item())
            band_events_before = (
                None if target_band is None
                else int(self.dual_band_events[target_band].item()))
            if target_band is not None:
                self.dual_band_events[target_band] += 1
            reliability = torch.sqrt(torch.clamp(
                torch.minimum(coherence_psnr, coherence_ssim),
                min=0.0, max=1.0))
            reliable_gradient = (
                mgda["gradient"] * reliability[:, None, None])

            def selected_mean(values):
                if k == 0:
                    return None
                return float(values[cand_idx].mean().item())

            def selected_min(values):
                if k == 0:
                    return None
                return float(values[cand_idx].min().item())

            def selected_max(values):
                if k == 0:
                    return None
                return float(values[cand_idx].max().item())

            self._screen_trace = {
                "probe_stat": self.probe_stat,
                "probe_semantics": DUAL_PROBE_SEMANTICS,
                "probe_views": float(
                    stats_psnr["views"] + stats_ssim["views"]),
                "probe_psnr_views": float(stats_psnr["views"]),
                "probe_ssim_views": float(stats_ssim["views"]),
                "probe_coherence_min": float(self.probe_coherence_min),
                "screen_visible_now": int(base_eligible.sum().item()),
                "screen_positive_now": int(positive.sum().item()),
                "screen_coherent_now": int(coherent.sum().item()),
                "screen_rankable_now": k,
                "screen_rankable_all_bands": all_band_rankable,
                "shortlisted_now": k,
                "target_band": target_band,
                "target_band_events_before": band_events_before,
                "target_band_events_after": (
                    None if target_band is None
                    else int(self.dual_band_events[target_band].item())),
                "target_band_eligible": {
                    f"d{band}": int(
                        (eligible_all & (next_band == band)).sum().item())
                    for band in range(1, self.max_band + 1)
                },
                "probe_psnr_u_positive_now": int(
                    (base_eligible & (raw_psnr > 0.0)).sum().item()),
                "probe_ssim_u_positive_now": int(
                    (base_eligible & (raw_ssim > 0.0)).sum().item()),
                "probe_psnr_u_mean_rankable": selected_mean(raw_psnr),
                "probe_ssim_u_mean_rankable": selected_mean(raw_ssim),
                "probe_psnr_rho_mean_rankable":
                    selected_mean(coherence_psnr),
                "probe_ssim_rho_mean_rankable":
                    selected_mean(coherence_ssim),
                "mgda_alpha_mean": selected_mean(mgda["alpha"]),
                "mgda_alpha_min": selected_min(mgda["alpha"]),
                "mgda_alpha_max": selected_max(mgda["alpha"]),
                "mgda_common_descent_now": int(
                    (coherent & mgda["common_descent"]).sum().item()),
                "mgda_stationary_now": int(
                    (coherent & mgda["stationary"]).sum().item()),
                "probe_reliability_mean_rankable":
                    selected_mean(reliability),
                "probe_update_semantics":
                    "mgda_times_sqrt_min_coherence_v1",
            }
            stats = {"gbar": reliable_gradient}
        else:
            stats = self.probe.window_stats(min_views=self.min_views)

            # Screening score A_{i,l} = ||gbar||^2 / c_l (exact by default).
            if self.probe_stat == "cross":
                if not bool(stats.get("cross_valid", False)):
                    raise RuntimeError(
                        "cross-view CSA screen requires an unweighted fresh "
                        "W window")
                raw = stats["cross_sq"]
                coherence = stats["normalized_coherence"]
            else:
                raw = (
                    stats["sketch_sq"]
                    if self.use_sketch_screen else stats["exact_sq"])
                coherence = stats.get("normalized_coherence")
            score = raw / c_next
            score[~torch.isfinite(score)] = -1.0
            eligible = stats["eligible"].clone()
            if self.probe_stat == "cross":
                if self.agreement_filter == "none":
                    # Ablation: no rho>0 filter; every visible candidate with finite
                    # statistics keeps its averaged direction.
                    eligible &= torch.isfinite(raw) & torch.isfinite(coherence)
                else:
                    eligible &= raw > 0.0
                    eligible &= torch.isfinite(coherence)
                    eligible &= coherence >= self.probe_coherence_min
            if self.band_units == "prefix":
                eligible &= levels_int < self.max_band
            else:
                eligible &= self.admissible_now

            target_band = None
            band_events_before = None
            eligible_all = eligible.clone()
            if self.fixed_batch:
                if self.band_units == "prefix":
                    target_band = opportunity_fair_target_band(
                        eligible_all, next_band, self.metric_band_events,
                        self.max_band)
                else:
                    # Split arms: the slot's unit was fixed before the probe
                    # (begin_unit_slot); no band scheduling or counters.
                    target_band = (
                        UNIT_KEY0 + int(self.target_unit)
                        if bool(eligible.any()) else None)
                if target_band is not None and self.band_units == "prefix":
                    eligible &= next_band == int(target_band)
                    band_events_before = int(
                        self.metric_band_events[target_band].item())
                    self.metric_band_events[target_band] += 1
                    if self.selection == "residual":
                        # Ablation: same band and proposal count K = |P+|, identities
                        # ranked by the visibility-weighted residual instead of agreement.
                        k_res = int(eligible.sum().item())
                        pool = (
                            stats["eligible"]
                            & torch.isfinite(raw)
                            & (levels_int < self.max_band)
                            & (next_band == int(target_band)))
                        q = self.residual_score
                        if q is None or int(q.numel()) != int(pool.numel()):
                            raise RuntimeError(
                                "residual selection needs a residual score for the W window")
                        q = torch.where(pool, q, torch.full_like(q, float("-inf")))
                        eligible = torch.zeros_like(pool)
                        k_res = min(k_res, int(pool.sum().item()))
                        if k_res > 0:
                            order = torch.argsort(q, descending=True, stable=True)
                            eligible[order[:k_res]] = True
                        score = torch.where(
                            eligible, 1.0 + q.clamp(min=0.0), torch.full_like(score, -1.0))

                # The update remains a descent direction of the unchanged
                # 3DGS L1+DSSIM loss.  Normalize only its per-owner magnitude,
                # then attenuate uncertain rows by dimensionless cross-view
                # coherence.  With eta=r below, every owner receives a trust
                # step of norm at most r; PSNR/SSIM never enter this backward.
                gbar = stats["gbar"]
                gnorm = gbar.flatten(1).norm(dim=1)
                reliability = torch.sqrt(torch.clamp(
                    coherence, min=0.0, max=1.0))
                if self.step_scaling == "fixed":
                    # Ablation: every owner receives the full radius r.
                    reliability = torch.ones_like(reliability)
                bounded_direction = torch.zeros_like(gbar)
                direction_valid = (
                    torch.isfinite(gnorm)
                    & (gnorm > 0.0)
                    & torch.isfinite(reliability))
                bounded_direction[direction_valid] = (
                    gbar[direction_valid]
                    / gnorm[direction_valid, None, None]
                    * reliability[direction_valid, None, None])
                stats = dict(stats)
                stats["gbar"] = bounded_direction

            score[~eligible] = -1.0
            eligible_count = int((score > 0).sum().item())
            k = (eligible_count if self.shortlist <= 0
                 else min(self.shortlist, eligible_count))
            self._screen_trace = {
                "probe_stat": self.probe_stat,
                "probe_views": float(stats.get("views", 0.0)),
                "probe_coherence_min": float(self.probe_coherence_min),
                "screen_visible_now": int(stats["eligible"].sum().item()),
                "screen_positive_now": int(
                    (stats["eligible"] & torch.isfinite(raw) & (raw > 0.0))
                    .sum().item()),
                "screen_rankable_now": eligible_count,
                "screen_rankable_all_bands": int(
                    eligible_all.sum().item()),
                "shortlisted_now": k,
                "target_band": target_band,
                "target_band_events_before": band_events_before,
                "target_band_events_after": (
                    None if target_band is None or self.band_units != "prefix"
                    else int(self.metric_band_events[target_band].item())),
                "target_band_eligible": (
                    {
                        f"d{band}": int(
                            (eligible_all & (next_band == band)).sum().item())
                        for band in range(1, self.max_band + 1)
                    }
                    if self.fixed_batch and self.band_units == "prefix"
                    else None),
                "probe_update_semantics": (
                    "train_loss_unit_direction_times_sqrt_coherence_v1"
                    if self.fixed_batch
                    else "historical_clipped_gradient"),
                "probe_reliability_mean_rankable": (
                    float(reliability[eligible].mean().item())
                    if self.fixed_batch
                    and bool(eligible.any()) else None),
            }
            if self.band_units != "prefix":
                self._screen_trace["target_unit"] = UNIT_NAMES[
                    int(self.target_unit)]
            if self.fixed_batch:
                cand_idx = eligible.nonzero(as_tuple=True)[0]
            else:
                cand_idx = score.topk(k).indices if k > 0 else torch.empty(
                    0, dtype=torch.long, device=levels.device)
        if k == 0:
            summary = self._summary(iteration, "empty-shortlist", None, levels)
            self._reset_window()
            return summary
        cand = cand_idx.tolist()
        cand_bands = (
            (levels_int[cand_idx] + 1).tolist() if self.band_units == "prefix"
            else [int(target_band)] * len(cand))
        bands = dict(zip(cand, cand_bands))
        proposal_eta = (
            self.r_p if self.fixed_batch else self.eta_p)
        updates = virtual_promotion_updates(
            stats["gbar"], cand, bands, proposal_eta, self.r_p)
        # Frozen DIAGNOSTIC only (excluded from the main method per
        # method_v4.tex: reference coefficients are unavailable in ordinary
        # training): re-insert checkpoint bands as the virtual update.
        # Gated by opt csa_reference_updates; the main method uses the
        # clipped next-band update from the window gradient.
        ref = getattr(gaussians, "csa_reference_rest_cpu", None) \
            if self.use_reference_updates else None
        if ref is not None and ref.numel() > 0:
            for i in list(updates.keys()):
                band, _ = updates[i]
                if rest_coeff_count(band) <= ref.shape[1]:
                    lo, hi = rest_coeff_count(band - 1), rest_coeff_count(band)
                    updates[i] = (band, ref[i, lo:hi, :].to(self.device))

        r_cams, r_gts = cameras[: self.refine_views], gts[: self.refine_views]
        v_cams = cameras[self.refine_views: self.refine_views + self.verify_views]
        v_gts = gts[self.refine_views: self.refine_views + self.verify_views]

        active_rows = int(rest_prefix_tensor(levels_int).sum().item())
        if self.row_budget > 0 and active_rows >= self.row_budget:
            summary = self._summary(iteration, "row-budget", None, levels)
            self._reset_window()
            return summary
        if self.proposal_diagnostics is not None and self.band_units == "prefix":
            self._screen_trace.update(self.proposal_diagnostics(
                gaussians, updates, coherence, r_cams + v_cams, r_gts + v_gts))

        if self.mode == "v4":
            # Monotone growth (method_v4.tex): no demotion, no hard budget.
            if self.score_mode == "linear":
                # Closed-form first-order gain from the window gradient: no
                # per-candidate re-render, so events cost only the probe plus
                # the joint gate.  The joint held-out check below is still a
                # real render and remains the accept/reject authority.
                promo_gain = linear_promo_gain(stats["gbar"], updates)
            else:
                promo_gain, _ = score_candidates(
                    gaussians, r_cams, r_gts, pipe, background,
                    promo_candidates=updates, use_trained_exp=use_trained_exp,
                    objective=self.objective,
                    lambda_dssim=self.lambda_dssim,
                )
            # Eqs. net-utility-v4 / growth-proposal-v4:
            # P = {(i,l) in K : U+ - lambda_sh * c_l > 0}.
            acc_p = [(i, bands[i], g) for i, g in promo_gain.items()
                     if math.isfinite(g)
                     and g - self.lambda_sh * band_scalars(bands[i]) > 0.0]
            if self.gate_backoff:
                # A prefix gate needs a deterministic quality ordering.  Keep
                # the historical proposal order untouched unless backoff is
                # explicitly enabled, so old experiments remain reproducible.
                acc_p.sort(
                    key=lambda item: (
                        -(item[2]
                          - self.lambda_sh * band_scalars(item[1])),
                        item[0]))
            acc_d = []
            if not acc_p:
                summary = self._summary(iteration, "no-proposal", None, levels)
                self._reset_window()
                return summary
            # Eq. joint-check-v4 coefficient charge; the tau term is added below,
            # once the held-out loss scale is known.
            gate_coef = self.lambda_sh * sum(band_scalars(l) for _, l, _ in acc_p)
        else:
            # Demotion pool: cooled-down owners, cheapest top-band magnitude
            # first, batched per degree on the dense tensor.
            cooled = (iteration - self.last_promo_iter) >= self.cooldown
            pool = ((levels_int > 0) & cooled).nonzero(as_tuple=True)[0]
            demo_pool = []
            if pool.numel() > 0:
                rest = gaussians.get_features_rest
                mags = torch.empty(pool.shape[0], device=self.device)
                pool_levels = levels_int[pool]
                for d in range(1, self.max_band + 1):
                    sel = (pool_levels == d).nonzero(as_tuple=True)[0]
                    if sel.numel() == 0:
                        continue
                    idx = pool[sel]
                    lo, hi = rest_coeff_count(d - 1), rest_coeff_count(d)
                    mags[sel] = rest[idx, lo:hi, :].flatten(1).norm(dim=1)
                take = min(self.demo_pool_size, pool.numel())
                demo_pool = pool[mags.argsort()[:take]].tolist()

            # Counterfactual utilities by re-render on R.
            promo_gain, demo_cost = score_candidates(
                gaussians, r_cams, r_gts, pipe, background,
                promo_candidates=updates, demo_candidates=demo_pool,
                use_trained_exp=use_trained_exp,
                objective=self.objective,
                lambda_dssim=self.lambda_dssim,
            )

            promos = [(i, bands[i], g) for i, g in promo_gain.items() if g > 0.0]
            demos = [(j, int(levels_int[j].item()), d) for j, d in demo_cost.items()]
            free = self.budget.budget - active_scalars(levels)
            acc_p, acc_d = greedy_exchange(promos, demos, free, self.margin, self.round_limit)
            if not acc_p and not acc_d:
                summary = self._summary(iteration, "no-exchange", None, levels)
                self._reset_window()
                return summary
            gate_coef = 0.0

        # Quality-first v4 can screen the whole eligible population cheaply
        # with the linear score. A large jointly edited batch may fail because
        # of nonlinear cross terms even when its best members are useful, so
        # the opt-in backoff tunes the prefix length on R. V remains a clean,
        # one-shot held-out audit: a V rejection never triggers another try.
        # This is a search strategy, not a coefficient budget; every point
        # remains eligible at every later event.
        proposed_now = len(acc_p)
        refine_trials = 0
        initial_delta_r = None
        delta_r = None
        base_loss_r = None
        joint_pareto_g = None
        joint_pareto_g_gate = None
        joint_pareto_g_trials = []
        metric_gate_active = (
            self.objective == "pareto"
            or self.pareto_gate == "epsilon")
        fixed_membership_gate = self.fixed_batch
        gate_objective = "pareto" if metric_gate_active else self.objective
        if self.mode == "v4" \
                and (self.gate_backoff or fixed_membership_gate):
            trial_acc_p = acc_p
            while True:
                refine_trials += 1
                trial_actions = {i: updates[i] for i, _, _ in trial_acc_p}
                trial_pareto_g = {}
                gate_t0 = time.perf_counter()
                delta_r, base_loss_r = joint_change(
                    gaussians, r_cams, r_gts, pipe, background,
                    trial_actions, set(), use_trained_exp=use_trained_exp,
                    objective=gate_objective,
                    lambda_dssim=self.lambda_dssim,
                    pareto_trace=trial_pareto_g)
                self._screen_trace["gate_r_seconds"] = (
                    self._screen_trace.get("gate_r_seconds", 0.0)
                    + time.perf_counter() - gate_t0)
                if metric_gate_active:
                    joint_pareto_g = dict(trial_pareto_g)
                    joint_pareto_g_trials.append({
                        "attempted_now": len(trial_acc_p),
                        **joint_pareto_g,
                    })
                if initial_delta_r is None:
                    initial_delta_r = delta_r
                tau_r = (
                    self.tau_rel * base_loss_r
                    if self.tau_rel > 0.0 else self.tau)
                gate_r = (
                    self.lambda_sh
                    * sum(band_scalars(l) for _, l, _ in trial_acc_p)
                    + tau_r)
                refine_finite = all(math.isfinite(float(value)) for value in (
                    delta_r, base_loss_r, tau_r, gate_r))
                if metric_gate_active:
                    joint_pareto_g_gate = epsilon_pareto_accept(
                        trial_pareto_g,
                        mode=self.pareto_gate,
                        relative_gate=gate_r,
                        material_gain=self.pareto_gain,
                        loss_epsilon=self.pareto_epsilon)
                    joint_pareto_g_trials[-1]["gate"] = dict(
                        joint_pareto_g_gate)
                    refine_accept = (
                        refine_finite
                        and joint_pareto_g_gate["accepted"])
                else:
                    refine_accept = refine_finite and delta_r < -gate_r
                if self.direct_commit:
                    # Ablation: the R gate is rendered and recorded but not enforced.
                    refine_accept = refine_finite
                if self.random_accept >= 0.0:
                    # Control: a coin of the reference run's acceptance rate decides.
                    refine_accept = (
                        refine_finite
                        and self._control_rng.random() < self.random_accept)
                if refine_accept:
                    acc_p = trial_acc_p
                    break
                if fixed_membership_gate or len(trial_acc_p) <= 1:
                    self.stats["rejected"] += 1
                    summary = self._summary(
                        iteration, "refine-reject", None, levels,
                        extra={
                            "proposed_now": proposed_now,
                            "attempted_now": len(trial_acc_p),
                            "refine_trials": refine_trials,
                            "gate_g_view_pairs":
                                refine_trials * len(r_cams),
                            "gate_g_renders":
                                2 * refine_trials * len(r_cams),
                            "gate_v_view_pairs": 0,
                            "gate_v_renders": 0,
                            "initial_delta_r": initial_delta_r,
                            "delta_r": delta_r,
                            "tau_eff_r": tau_r,
                            "base_loss_r": base_loss_r,
                            "joint_pareto_g": joint_pareto_g,
                            "joint_pareto_g_gate": joint_pareto_g_gate,
                            "joint_pareto_g_trials": joint_pareto_g_trials,
                            "refine_finite": refine_finite,
                        })
                    self._reset_window()
                    return summary
                trial_acc_p = trial_acc_p[
                    : max(1, (len(trial_acc_p) + 1) // 2)]

        if self.row_budget > 0 and acc_p:
            # Keep a random subset that lands on the budget instead of overshooting it.
            room = (self.row_budget - active_rows) // max(
                int(band_rows(int(acc_p[0][1]))), 1)
            if room < len(acc_p):
                acc_p = self._control_rng.sample(acc_p, max(int(room), 1))

        # One and only one joint audit on V (Eq. joint-check-v4).
        promo_actions = {i: updates[i] for i, _, _ in acc_p}
        demo_set = {j for j, _, _ in acc_d}
        predicted = -(sum(g for _, _, g in acc_p) - sum(d for _, _, d in acc_d))
        joint_pareto_v = {}
        gate_t0 = time.perf_counter()
        delta_v, base_loss_v = joint_change(
            gaussians, v_cams, v_gts, pipe, background,
            promo_actions, demo_set, use_trained_exp=use_trained_exp,
            objective=gate_objective,
            lambda_dssim=self.lambda_dssim,
            pareto_trace=joint_pareto_v)
        self._screen_trace["gate_v_seconds"] = time.perf_counter() - gate_t0
        if not metric_gate_active:
            joint_pareto_v = None
        # tau as a fraction of the held-out loss rather than an absolute
        # constant. Per-event gains scale with the scene's loss, so a fixed tau
        # is negligible on one scene and larger than the typical improvement on
        # another, which alone tracked the observed rejection rates.
        tau_eff = self.tau_rel * base_loss_v if self.tau_rel > 0.0 else self.tau
        final_gate_coef = (
            self.lambda_sh * sum(band_scalars(l) for _, l, _ in acc_p)
            if self.mode == "v4" else gate_coef)
        gate = final_gate_coef + tau_eff
        new_levels = levels.clone()
        if acc_p:
            promo_owners = torch.as_tensor(
                [i for i, _, _ in acc_p],
                dtype=torch.long, device=new_levels.device)
            promo_levels = torch.as_tensor(
                [l for _, l, _ in acc_p],
                dtype=new_levels.dtype, device=new_levels.device)
            new_levels[promo_owners] = promo_levels
        else:
            promo_owners = torch.empty(
                0, dtype=torch.long, device=new_levels.device)
        if acc_d:
            demo_owners = torch.as_tensor(
                [j for j, _, _ in acc_d],
                dtype=torch.long, device=new_levels.device)
            demo_levels = torch.as_tensor(
                [q - 1 for _, q, _ in acc_d],
                dtype=new_levels.dtype, device=new_levels.device)
            new_levels[demo_owners] = demo_levels
        new_units = None
        if self.band_units != "prefix":
            new_units = gaussians.csa_units.clone()
            if acc_p:
                new_units[promo_owners, int(self.target_unit)] = True
            new_levels = unit_cover_levels(new_units)
        fits = self.mode != "exchange" or active_scalars(new_levels) <= self.budget.budget
        verification_finite = (
            math.isfinite(float(predicted))
            and all(math.isfinite(float(value)) for value in (
                delta_v, base_loss_v, tau_eff, gate)))
        joint_pareto_v_gate = (
            epsilon_pareto_accept(
                joint_pareto_v,
                mode=self.pareto_gate,
                relative_gate=gate,
                material_gain=self.pareto_gain,
                loss_epsilon=self.pareto_epsilon)
            if metric_gate_active else None)
        verification_accept = (
            joint_pareto_v_gate["accepted"]
            if joint_pareto_v_gate is not None
            else delta_v < -gate)
        if self.skip_verification or self.direct_commit or self.random_accept >= 0.0:
            # Ablation: the audit on V is rendered and recorded but not enforced.
            verification_accept = True
            verification_finite = True
        if not (verification_finite and verification_accept and fits):
            self.stats["rejected"] += 1
            summary = self._summary(
                iteration, "verify-reject", delta_v, levels,
                extra={
                    "predicted": predicted,
                    "fits": fits,
                    "tau_eff": tau_eff,
                    "base_loss_v": base_loss_v,
                    "proposed_now": proposed_now,
                    "attempted_now": len(acc_p),
                    "refine_trials": refine_trials,
                    "gate_g_view_pairs": refine_trials * len(r_cams),
                    "gate_g_renders": 2 * refine_trials * len(r_cams),
                    "gate_v_view_pairs": len(v_cams),
                    "gate_v_renders": 2 * len(v_cams),
                    "initial_delta_r": initial_delta_r,
                    "delta_r": delta_r,
                    "base_loss_r": base_loss_r,
                    "joint_pareto_g": joint_pareto_g,
                    "joint_pareto_g_gate": joint_pareto_g_gate,
                    "joint_pareto_g_trials": joint_pareto_g_trials,
                    "joint_pareto_v": joint_pareto_v,
                    "joint_pareto_v_gate": joint_pareto_v_gate,
                    "verification_finite": verification_finite,
                })
            self._reset_window()
            return summary

        member_trace = {}
        if self.member_filter == "first_order" and acc_p:
            # Group-level acceptance, member-level admission: an accepted group keeps only
            # the Gaussians whose own update lowers the R and V loss to first order.
            contribution = self.first_order_contribution(
                gaussians, updates, [i for i, _, _ in acc_p],
                r_cams + v_cams, r_gts + v_gts)
            kept = [item for item, value in zip(acc_p, contribution.tolist())
                    if value < 0.0]
            member_trace = {"member_tested": len(acc_p), "member_kept": len(kept)}
            acc_p = kept
            promo_actions = {i: updates[i] for i, _, _ in acc_p}
            new_levels = levels.clone()
            if acc_p:
                promo_owners = torch.as_tensor(
                    [i for i, _, _ in acc_p],
                    dtype=torch.long, device=new_levels.device)
                new_levels[promo_owners] = torch.as_tensor(
                    [l for _, l, _ in acc_p],
                    dtype=new_levels.dtype, device=new_levels.device)
            else:
                promo_owners = torch.empty(
                    0, dtype=torch.long, device=new_levels.device)

        if self.random_identities and acc_p:
            # Random matched trajectory: same event time, same bands, same
            # counts, but the promoted identities are drawn uniformly from the
            # primitives eligible for each band (those sitting one level
            # below), and they receive fresh zero rows instead of the
            # verified virtual updates.
            counts = {}
            for _, l, _ in acc_p:
                counts[int(l)] = counts.get(int(l), 0) + 1
            rnd_levels = levels.clone()
            for band, cnt in counts.items():
                pool = torch.nonzero(levels == band - 1).flatten()
                if pool.numel() == 0:
                    continue
                perm = torch.randperm(pool.numel(), generator=self._identity_rng,
                                      device=pool.device)
                rnd_levels[pool[perm[:cnt]]] = band
            new_levels = rnd_levels
            promo_actions = {}
            promo_owners = torch.nonzero(new_levels != levels).flatten()
        # Commit on the dense tensor: changed rows get their verified virtual
        # updates (promotions) or zeros (demotions), with Adam moments zeroed.
        if new_units is None:
            gaussians.csa_commit_levels(new_levels, promo_actions)
        else:
            gaussians.csa_commit_levels(
                new_levels, promo_actions, new_units=new_units)
        if promo_owners.numel() > 0:
            self.last_promo_iter[promo_owners] = iteration
        self.version += 1
        self.stats["accepted"] += 1
        self.stats["promoted"] += len(acc_p)
        self.stats["demoted"] += len(acc_d)
        if self.mode == "exchange":
            self.budget.assert_within(new_levels)
        elif self.band_units == "prefix":
            self.budget.observe(new_levels)
        summary = self._summary(iteration, "commit", delta_v, new_levels,
                                extra={"predicted": predicted,
                                       "proposed_now": proposed_now,
                                       "promoted_now": len(acc_p),
                                       "demoted_now": len(acc_d),
                                       "refine_trials": refine_trials,
                                       "gate_g_view_pairs":
                                           refine_trials * len(r_cams),
                                       "gate_g_renders":
                                           2 * refine_trials * len(r_cams),
                                       "gate_v_view_pairs": len(v_cams),
                                       "gate_v_renders":
                                           2 * len(v_cams),
                                       "initial_delta_r": initial_delta_r,
                                       "delta_r": delta_r,
                                       "base_loss_r": base_loss_r,
                                       "joint_pareto_g": joint_pareto_g,
                                       "joint_pareto_g_gate":
                                           joint_pareto_g_gate,
                                       "joint_pareto_g_trials":
                                           joint_pareto_g_trials,
                                       "joint_pareto_v": joint_pareto_v,
                                       "joint_pareto_v_gate":
                                           joint_pareto_v_gate,
                                       "verification_finite": verification_finite,
                                       "tau_eff": tau_eff, "base_loss_v": base_loss_v,
                                       **member_trace})
        # promoted Gaussians' stored response now refers to an active band
        self._reset_window(promoted=[i for i, _, _ in acc_p])
        return summary

    def _reset_window(self, promoted=None):
        """End the probe window: clear it, or carry it forward with decay.

        With csa_probe_ema > 0 the accumulated response survives the event, so
        screening sees roughly window_views/(1-beta) views' worth of signal
        without any extra rendering. Gaussians promoted by this event are
        dropped from the carry-over, since their stored response describes a
        band that is now active.
        """
        if self.probe_ema > 0.0:
            # keep the sketch signs stable so a carried-over sketch stays coherent
            self.probe.decay_window(self.probe_ema, reset_rows=promoted)
            if self.probe_aux is not None:
                self.probe_aux.decay_window(
                    self.probe_ema, reset_rows=promoted)
        else:
            self.probe.reset(self.probe.num_points,
                             window_seed=self.version * 100000 + self.epoch)
            if self.probe_aux is not None:
                self.probe_aux.reset(
                    self.probe_aux.num_points,
                    window_seed=self.version * 100000 + self.epoch)

    def begin_unit_slot(self, gaussians):
        """Split arms: fix this slot's unit (cycle[s % 11]) and its admissible
        Gaussians at the frozen state; returns how many may test it."""
        self.target_unit = int(
            self.unit_cycle[self.unit_slot % len(self.unit_cycle)])
        self.unit_slot += 1
        self.admissible_now = unit_admissible(
            gaussians.csa_units, self.band_units)[:, self.target_unit]
        return int(self.admissible_now.sum().item())

    def _summary(self, iteration, outcome, delta_v, levels, extra=None):
        lv = levels.long()
        hist = {f"d{d}": int((lv == d).sum().item()) for d in range(self.max_band + 1)}
        row = {
            "iter": int(iteration),
            "epoch": self.epoch,
            "version": self.version,
            "score_mode": self.score_mode,
            "probe_stat": self.probe_stat,
            "objective": self.objective,
            "pareto_gate": self.pareto_gate,
            "pareto_gain": self.pareto_gain,
            "pareto_epsilon": self.pareto_epsilon,
            "metric_band_events": (
                None if self.metric_band_events is None
                else {
                    f"d{band}": int(
                        self.metric_band_events[band].item())
                    for band in range(self.max_band + 1)
                }),
            "outcome": outcome,
            "delta_v": None if delta_v is None else float(delta_v),
            "gate_g_view_pairs": 0,
            "gate_g_renders": 0,
            "gate_v_view_pairs": 0,
            "gate_v_renders": 0,
            "capacity": active_scalars(levels),
            "budget_enforced": self.mode == "exchange",
            "budget": self.budget.budget,
            "utilization": round(self.budget.utilization(levels), 4),
            "max_violation": self.budget.max_violation,
            "hist": hist,
        }
        row.update(self._screen_trace)
        row.update(self.stats)
        if extra:
            row.update(extra)
        return row


VIEW_STREAM_SEED = 20260722          # the driver's W, R, V stream
VIEW_REDRAW_SEED = 20261112


def build_observation_queue(centers, frames, events, window_views, check_views,
                            camera_gap=0.0, frame_gap=5,
                            draw_seed=VIEW_STREAM_SEED, redraw_seed=VIEW_REDRAW_SEED):
    """Draw every allocation event's observations in advance, without near-duplicates.

    An event takes ``window_views`` observations for W and then ``check_views`` for R and V
    from the rest, uniformly and without replacement; the draws are those of the driver's
    random stream, event after event. Two observations of an event are near-duplicates when
    their cameras lie within ``camera_gap`` rig diameters (0: the same camera) and their
    frames are at most ``frame_gap`` apart (negative: never). Going through an event in
    drawing order, an observation that is a near-duplicate of an earlier one is redrawn from
    the observations outside the event until it is next to none of the event's others. A W
    observation therefore stays and the check observation that repeats it is replaced.
    Redraws come from their own generator, so an event without near-duplicates is the event
    the unfiltered stream draws.

    centers: (N, 3) camera centres and frames: N frame indices, both in the order of
    scene.getTrainCameras(). Returns (queue, stats); queue[k] = {"W": indices, "RV": indices,
    "redrawn": positions in W + RV that were replaced}.
    """
    centers = torch.as_tensor(centers, dtype=torch.float32).cpu()
    frames = [int(f) for f in frames]
    count = int(centers.shape[0])
    window_views, check_views = int(window_views), int(check_views)
    if len(frames) != count:
        raise ValueError("one frame index per observation is required")
    if count < window_views + check_views:
        raise RuntimeError(
            f"CSA needs {window_views + check_views} observations per event but only "
            f"{count} exist")
    rig, camera = torch.unique(centers, dim=0, return_inverse=True)
    spacing = torch.cdist(rig, rig)
    adjacent = (spacing <= float(camera_gap) * spacing.max() + 1e-9).tolist()
    camera = camera.tolist()

    def near(a, b):
        return abs(frames[a] - frames[b]) <= frame_gap and adjacent[camera[a]][camera[b]]

    draw, redraw = random.Random(draw_seed), random.Random(redraw_seed)
    everyone = list(range(count))
    queue = []
    stats = {"events": int(events), "events_with_pair": 0, "events_with_cross_pair": 0,
             "events_redrawn": 0, "observations_redrawn": 0}
    for _ in range(int(events)):
        # The two draws of CsaTrainingDriver._sample_views, in its order.
        order = everyone[:]
        draw.shuffle(order)
        event = order[:window_views]
        taken = set(event)
        rest = [i for i in everyone if i not in taken]
        draw.shuffle(rest)
        event += rest[:check_views]

        pairs = [(a, b) for b in range(len(event)) for a in range(b)
                 if near(event[a], event[b])]
        stats["events_with_pair"] += bool(pairs)
        stats["events_with_cross_pair"] += any(
            a < window_views <= b for a, b in pairs)
        redrawn = []
        for k in range(len(event)):
            if not any(near(event[k], event[j]) for j in range(k)):
                continue
            inside = set(event)
            for _ in range(100000):
                pick = redraw.randrange(count)
                if pick not in inside and not any(
                        near(pick, event[j]) for j in range(len(event)) if j != k):
                    break
            else:
                raise RuntimeError(
                    "no observation away from the rest of its event; lower "
                    "csa_view_queue_camera_gap or csa_view_queue_frame_gap")
            event[k] = pick
            redrawn.append(k)
        stats["events_redrawn"] += bool(redrawn)
        stats["observations_redrawn"] += len(redrawn)
        queue.append({"W": event[:window_views], "RV": event[window_views:],
                      "redrawn": redrawn})
    return queue, stats


class AppearanceGrowthDriver:
    """Training-loop glue: probe cadence, W/S/G/V sampling, JSONL tracing."""

    def __init__(self, opt, gaussians, pipe, background, model_path, device="cuda",
                 train_test_exp=False):
        self.opt = opt
        self.pipe = pipe
        self.background = background
        # Per-image exposure is a training-render affine (Eq. n/a; official
        # 3DGS backbone). Scoring/probe renders must match it so the surrogate
        # residual is in the same image space the SH were optimized in.
        self.train_test_exp = bool(train_test_exp)
        self.probe_every = int(opt.csa_probe_every)
        if self.probe_every <= 0:
            raise ValueError("csa_probe_every must be positive")
        self.start_iter = int(opt.csa_start_iter)
        self.probe_batch_mode = str(
            getattr(opt, "csa_probe_batch", "streaming"))
        if self.probe_batch_mode not in ("streaming", "frozen"):
            raise ValueError(
                "CSA probe batch mode must be 'streaming' or 'frozen'")
        self.allocator = VerifiedAppearanceAllocator(opt, int(gaussians.get_xyz.shape[0]), device=device)
        # Rebuttal controls (defaults reproduce the method).
        self.view_sampling = str(getattr(opt, "csa_view_sampling", "random"))
        if self.view_sampling not in ("random", "near", "diverse"):
            raise ValueError("unknown csa_view_sampling")
        self._observation_features_by_name = None
        self._near_anchor = None
        self._covered = None
        self.diag_views = int(getattr(opt, "csa_diag_views", 0))
        self._diag_rng = random.Random(20261107)
        self._event_scene = None
        self._event_names = set()
        self.allocator.first_order_contribution = self._first_order_contribution
        if self.diag_views > 0:
            self.allocator.proposal_diagnostics = self._proposal_diagnostics
        self.growth_rule = str(getattr(opt, "csa_growth_rule", "verified"))
        if self.growth_rule not in ("verified", "gaurep", "efficientgs", "random", "learned_mask"):
            raise ValueError("unknown csa_growth_rule")
        # Observation queue: the W, R, V of every allocation event, drawn before training with
        # near-duplicate observations redrawn (build_observation_queue).
        self.view_queue_enabled = bool(getattr(opt, "csa_view_queue", False))
        self.view_queue_camera_gap = float(getattr(opt, "csa_view_queue_camera_gap", 0.0))
        self.view_queue_frame_gap = int(getattr(opt, "csa_view_queue_frame_gap", 5))
        self._view_queue = None
        self._view_queue_cameras = None
        self._view_queue_inputs = None
        self._view_queue_position = 0     # events handed out so far
        self._view_queue_event = None     # the event whose W is out and whose R, V are due
        if self.view_queue_enabled and (
                self.view_sampling != "random" or self.growth_rule != "verified"
                or self.probe_batch_mode != "frozen" or self.allocator.mode == "probation"):
            raise ValueError(
                "csa_view_queue covers the W and R, V draws of the verified allocator with a "
                "frozen probe batch and random view sampling")
        self.row_curve = None
        if self.growth_rule != "verified":
            with open(str(opt.csa_row_curve), encoding="utf-8") as handle:
                self.row_curve = sorted(
                    (int(it), int(rows)) for it, rows in json.load(handle).items())
        self._grad_dc = None
        self._grad_rest = None
        self._score_rng = torch.Generator(device=device)
        self._score_rng.manual_seed(20261108)
        # Learned band masks: independent per-Gaussian, per-band logits, binary in the forward
        # pass with a straight-through gradient, and a row-weighted sparsity penalty whose
        # weight is steered to the reference run's final active-row count.
        self.mask_logits = None
        self.mask_optimizer = None
        self.mask_training = False
        self.mask_penalty = 1.0e-6
        self.mask_band_rows = torch.tensor(
            band_chain() or (), dtype=torch.float32, device=device)
        self.mask_row_band = torch.repeat_interleave(
            torch.arange(self.mask_band_rows.numel(), device=device),
            self.mask_band_rows.long())
        self.final_iteration = int(getattr(opt, "iterations", 30_000))
        self.model_path = model_path
        if self.allocator.mode == "probation":
            optimizer, group, parameter = \
                self.allocator._frest_group(gaussians)
            if group is None or parameter is not gaussians._features_rest:
                raise RuntimeError(
                    "VSSG could not bind its W probe to the dense f_rest "
                    "Adam group")
            probe_eps = float(group.get(
                "eps", optimizer.defaults.get("eps", 1e-15)))
            if not math.isfinite(probe_eps) or probe_eps <= 0.0:
                raise ValueError(
                    "VSSG needs a finite positive f_rest Adam epsilon")
            # W must use the exact preconditioner that newly leased rows
            # receive in H. Every gradient remains the derivative of the
            # unchanged standard 3DGS loss.
            self.allocator.probe.adam_eps = probe_eps
        if self.allocator.probe_stat in ("cross", "dual_cross") \
                and not self.is_probation \
                and self.probe_batch_mode != "frozen":
            raise ValueError(
                "cross-view CSA screening requires a frozen W snapshot")
        self.probation_protocol = str(getattr(
            opt, "csa_probation_protocol", "inplace_main_loss_lease"))
        self.matched_batch_views = int(getattr(
            opt, "csa_matched_batch_views", 1))
        self.matched_risk = str(getattr(
            opt, "csa_matched_risk", "mean"))
        self.matched_objective = str(getattr(
            opt, "csa_matched_objective", "train"))
        self.matched_hybrid_gate = getattr(
            opt, "csa_matched_hybrid_gate", False)
        self.matched_cvar_fraction = float(getattr(
            opt, "csa_matched_cvar_fraction", 0.5))
        if self.probation_protocol not in (
                "inplace_main_loss_lease",
                "private_next_band",
                "matched_diagnostic"):
            raise ValueError(
                "csa_probation_protocol must be "
                "'inplace_main_loss_lease', 'private_next_band', or "
                "'matched_diagnostic'")
        if self.probation_protocol == "matched_diagnostic":
            if self.allocator.mode != "probation":
                raise ValueError(
                    "matched probation diagnostic requires allocator "
                    "mode 'probation'")
            if self.allocator.screen_views <= 0:
                raise ValueError(
                    "matched probation diagnostic requires an independent "
                    "csa_screen_views > 0 for per-owner T-C attribution")
            if self.allocator.gate_certificate != "directional_crossfit":
                raise ValueError(
                    "matched probation diagnostic requires the directional "
                    "cross-fit gate certificate")
            if self.matched_batch_views <= 0:
                raise ValueError(
                    "csa_matched_batch_views must be positive")
            if self.matched_risk not in (
                    "mean", "cvar", "paired_relative_band_lse",
                    "directional_fold_pareto_regret"):
                raise ValueError(
                    "csa_matched_risk must be 'mean', 'cvar', "
                    "'paired_relative_band_lse', or "
                    "'directional_fold_pareto_regret'")
            if self.matched_objective != "train":
                raise ValueError(
                    "matched private training is locked to the unchanged "
                    "3DGS L1+DSSIM loss")
            if self.matched_risk == "directional_fold_pareto_regret":
                raise ValueError(
                    "directional-fold Pareto regret differentiates reported "
                    "metrics and is disabled")
            if not isinstance(self.matched_hybrid_gate, bool):
                raise TypeError(
                    "csa_matched_hybrid_gate must be boolean")
            if not math.isfinite(self.matched_cvar_fraction) \
                    or not 0.0 < self.matched_cvar_fraction <= 1.0:
                raise ValueError(
                    "csa_matched_cvar_fraction must be in (0, 1]")
            if int(self.allocator.probation_steps) \
                    % self.matched_batch_views != 0:
                raise ValueError(
                    "matched probation camera exposures must be divisible "
                    "by csa_matched_batch_views")
        self.trace_path = os.path.join(model_path, "csa_trace.jsonl")
        self.rng = random.Random(20260722)
        self.window_camera_names = set()
        self.window_snapshot_iter = None
        # A frozen W batch replaces W streaming renders, but not their cadence:
        # after an event/trial completes, wait until the iteration on which the
        # old one-view-per-probe_every stream would have collected W fresh views.
        # This keeps the amortized probe-backward rate at <= 1/probe_every.
        self.probe_time_semantics = (
            PROBATION_PROBE_SEMANTICS
            if self.is_probation
            else (
                (
                    DUAL_PROBE_SEMANTICS
                    if self.allocator.probe_stat == "dual_cross"
                    else "frozen_snapshot_amortized_v1")
                if self.probe_batch_mode == "frozen"
                else "streaming_v1"))
        self.probe_batch_interval = (
            self.probe_every * int(self.allocator.window_views))
        self.next_frozen_probe_iter = self._next_frozen_probe_completion(
            max(0, self.start_iter - 1))
        self.frozen_probe_render_count = 0
        self.frozen_probe_batch_count = 0
        self.gate_seed = int(getattr(opt, "csa_gate_seed", 20260727))
        configured_end = int(getattr(opt, "csa_growth_end_iter", 0))
        final_iteration = int(getattr(opt, "iterations", 30_000))
        self.growth_end_iter = (
            configured_end if configured_end > 0
            else final_iteration)
        topology_enabled = (
            int(getattr(opt, "appearance_only_iter", 0)) <= 0)
        densification_boundaries = (
            scheduled_densification_iterations(
                getattr(opt, "densify_from_iter", 500),
                getattr(opt, "densify_until_iter", 15_000),
                getattr(opt, "densification_interval", 100),
                final_iteration)
            if topology_enabled else ())
        final_prune_boundaries = (
            scheduled_fastgs_final_prunes(
                getattr(opt, "densify_until_iter", 15_000),
                final_iteration,
                str(getattr(opt, "fastgs_final_prune_schedule", "scaled")))
            if topology_enabled
            and str(getattr(opt, "backbone", "3dgs")) in ("flash4dgs", "fastgs")
            and not bool(getattr(opt, "fastgs_skip_final_prunes", False))
            else ())
        self.topology_boundaries = tuple(sorted(set(
            densification_boundaries + final_prune_boundaries)))
        self.gate_screen_names = []
        self.gate_refine_names = []
        self.gate_verify_names = []
        self._gate_screen_cameras = []
        self._gate_refine_cameras = []
        self._gate_verify_cameras = []
        self._gate_screen_gts = []
        self._gate_refine_gts = []
        self._gate_verify_gts = []
        self._configured_scene_id = None
        # Patience stop (method_v4.tex): halt growth after N consecutive
        # non-commit events; 0 disables.
        self.patience = int(opt.csa_patience)
        self.stale_events = 0
        self.stopped = False

    def _unit_trace(self, gaussians):
        """Split arms: unit ownership, active rows and low-order temporal count."""
        units = gaussians.csa_units
        counts = units.sum(0).tolist()
        rows = int(sum(int(c) * r for c, r in zip(counts, UNIT_ROWS)))
        n = int(units.shape[0])
        lmax = (units.long() * torch.tensor(
            UNIT_L, device=units.device)).amax(1) if n else units.new_zeros(0)
        temporal = units[:, [u for u in range(NUM_UNITS) if UNIT_K[u] > 0]].any(1)
        return {
            "band_units": self.allocator.band_units,
            "unit_slot": int(self.allocator.unit_slot),
            "target_unit": UNIT_NAMES[int(self.allocator.target_unit)],
            "unit_admissible": int(self.allocator.admissible_now.sum().item()),
            "unit_owners": {
                name: int(c) for name, c in zip(UNIT_NAMES, counts)},
            "rows_active": rows,
            "row_share": rows / max(47 * n, 1),
            "low_order_temporal": int((temporal & (lmax <= 1)).sum().item()),
            "capacity": 3 * rows,
            "utilization": round(
                3 * rows / max(self.allocator.budget.budget, 1), 4),
            "max_violation": None,
        }

    def _next_frozen_probe_completion(self, after_iteration):
        """Completion time of W legacy-cadence probes strictly after a boundary."""
        first_allowed = max(
            int(after_iteration) + 1, int(self.start_iter), 1)
        first_probe = (
            first_allowed + (-first_allowed) % int(self.probe_every))
        return (
            first_probe
            + (int(self.allocator.window_views) - 1) * int(self.probe_every))

    def _frozen_probe_retry_due(self, iteration):
        """A batch may run only after W legacy-cadence probe slots elapsed."""
        return int(iteration) >= int(self.next_frozen_probe_iter)

    @staticmethod
    def _optimizer_clear_boundary(gaussians, iteration):
        """Cheap FastGS schedule test before scanning any gradient tensors."""
        if not bool(getattr(gaussians, "fastgs", False)):
            return True
        iteration = int(iteration)
        if iteration <= 15_000:
            return True
        stride = 32 if iteration <= 20_000 else 64
        return iteration % stride == 0

    def _frozen_probe_trace(self):
        return {
            "probe_time_semantics": self.probe_time_semantics,
            "probe_batch_interval": int(self.probe_batch_interval),
            "probe_snapshot_iter": (
                None if self.window_snapshot_iter is None
                else int(self.window_snapshot_iter)),
            "probe_batch_views": int(self.allocator.window_views),
            "probe_psnr_batch_views": (
                int(self.allocator.window_views // 2)
                if self.allocator.probe_stat == "dual_cross" else None),
            "probe_ssim_batch_views": (
                int(self.allocator.window_views // 2)
                if self.allocator.probe_stat == "dual_cross" else None),
            "frozen_probe_render_count": int(self.frozen_probe_render_count),
            "frozen_probe_batch_count": int(self.frozen_probe_batch_count),
            "next_frozen_probe_iter": int(self.next_frozen_probe_iter),
        }

    @property
    def is_probation(self):
        return self.allocator.mode == "probation"

    @property
    def probation_active(self):
        return self.is_probation and self.allocator.probation_active

    @property
    def _attribution_cameras(self):
        if self.allocator.screen_views == 0:
            return self._gate_refine_cameras
        return self._gate_screen_cameras

    @property
    def _attribution_gts(self):
        if self.allocator.screen_views == 0:
            return self._gate_refine_gts
        return self._gate_screen_gts

    def configure_scene(self, scene):
        """Resolve the fixed, direction-covering S/G/V camera split.

        ``csa_screen_views=0`` is the legacy protocol: the per-owner screen S
        aliases the exact aggregate gate G (historically named R).  A positive
        value allocates an independent S disjoint from G and V.
        """
        if not self.is_probation:
            return
        scene_id = id(scene)
        if self._configured_scene_id == scene_id \
                and self._gate_screen_cameras \
                and self._gate_refine_cameras and self._gate_verify_cameras:
            return
        cameras = list(scene.getTrainCameras())
        by_name = {}
        for camera in cameras:
            name = self._camera_name(camera)
            if name in by_name:
                raise ValueError(f"duplicate training camera identity {name!r}")
            by_name[name] = camera
        screen_count = int(self.allocator.screen_views)
        refine_count = int(self.allocator.refine_views)
        verify_count = int(self.allocator.verify_views)
        total = refine_count + verify_count + screen_count
        if screen_count < 0 or refine_count <= 0 or verify_count <= 0:
            raise ValueError(
                "VSSG requires non-negative S and positive fixed G/V sizes")
        if len(cameras) <= total:
            raise ValueError(
                "VSSG fixed gate would leave no ordinary training camera")

        if self.gate_screen_names \
                or self.gate_refine_names or self.gate_verify_names:
            if screen_count > 0:
                names = (
                    self.gate_screen_names
                    + self.gate_refine_names
                    + self.gate_verify_names)
                invalid_screen = (
                    len(self.gate_screen_names) != screen_count
                    or len(set(names)) != len(names))
            else:
                names = self.gate_refine_names + self.gate_verify_names
                invalid_screen = (
                    bool(self.gate_screen_names)
                    and self.gate_screen_names != self.gate_refine_names)
            if invalid_screen \
                    or len(set(names)) != len(names) \
                    or len(self.gate_refine_names) != refine_count \
                    or len(self.gate_verify_names) != verify_count:
                raise ValueError(
                    "saved VSSG S/G/V split has invalid size or duplicates")
            missing = [name for name in names if name not in by_name]
            if missing:
                raise ValueError(
                    f"saved VSSG gate cameras are missing from the scene: {missing}")
            refine = [by_name[name] for name in self.gate_refine_names]
            verify = [by_name[name] for name in self.gate_verify_names]
            screen = (
                refine if screen_count == 0
                else [by_name[name] for name in self.gate_screen_names])
        else:
            # Give each independent split its own directional coverage. Keep
            # the historical G/V selection unchanged, then draw S from the
            # cameras that remain, so enabling S does not silently redefine
            # either authoritative exact gate.
            refine = farthest_point_gate_cameras(
                cameras, refine_count, seed=self.gate_seed,
                name_fn=self._camera_name)
            refine = _repair_directional_gate_quotas(
                refine, cameras, cameras, self._camera_name)
            refine_names = {
                self._camera_name(camera) for camera in refine}
            remaining = [
                camera for camera in cameras
                if self._camera_name(camera) not in refine_names
            ]
            verify = farthest_point_gate_cameras(
                remaining, verify_count, seed=self.gate_seed + 1,
                name_fn=self._camera_name)
            verify = _repair_directional_gate_quotas(
                verify, remaining, cameras, self._camera_name)
            self.gate_refine_names = [
                self._camera_name(camera) for camera in refine]
            self.gate_verify_names = [
                self._camera_name(camera) for camera in verify]
            if screen_count > 0:
                heldout_names = (
                    set(self.gate_refine_names)
                    | set(self.gate_verify_names))
                screen_pool = [
                    camera for camera in cameras
                    if self._camera_name(camera) not in heldout_names
                ]
                screen = farthest_point_gate_cameras(
                    screen_pool, screen_count, seed=self.gate_seed + 2,
                    name_fn=self._camera_name)
                screen = _repair_directional_gate_quotas(
                    screen, screen_pool, cameras, self._camera_name)
                self.gate_screen_names = [
                    self._camera_name(camera) for camera in screen]
            else:
                screen = refine
                self.gate_screen_names = list(self.gate_refine_names)
        if screen_count == 0:
            self.gate_screen_names = list(self.gate_refine_names)
        self._gate_screen_cameras = screen
        self._gate_refine_cameras = refine
        self._gate_verify_cameras = verify
        # Establish a real object alias after G is assigned in legacy mode.
        if screen_count == 0:
            self._gate_screen_cameras = self._gate_refine_cameras
        self._gate_screen_gts = [
            camera.original_image.to(self.allocator.device).clamp(0.0, 1.0)
            for camera in screen
        ]
        self._gate_refine_gts = [
            camera.original_image.to(self.allocator.device).clamp(0.0, 1.0)
            for camera in refine
        ]
        self._gate_verify_gts = [
            camera.original_image.to(self.allocator.device).clamp(0.0, 1.0)
            for camera in verify
        ]
        if screen_count == 0:
            self._gate_screen_gts = self._gate_refine_gts
        self._configured_scene_id = scene_id



    def training_cameras(self, scene, iteration=None):
        """Ordinary training pool under the selected probation protocol."""
        cameras = list(scene.getTrainCameras())
        if not self.is_probation:
            return cameras
        self.configure_scene(scene)
        if self.probation_protocol == "inplace_main_loss_lease" \
                and iteration is not None \
                and self.start_iter <= int(iteration) < self.growth_end_iter:
            heldout = (
                set(self.gate_screen_names)
                | set(self.gate_refine_names)
                | set(self.gate_verify_names))
            cameras = [
                camera for camera in cameras
                if self._camera_name(camera) not in heldout]
            if not cameras:
                raise RuntimeError(
                    "in-place lease gate split leaves no training camera")
        return cameras

    @staticmethod
    def _persistent_grads_clear(gaussians):
        seen = set()
        for name in ("optimizer", "shoptimizer", "exposure_optimizer"):
            optimizer = getattr(gaussians, name, None)
            if optimizer is None:
                continue
            for group in optimizer.param_groups:
                for parameter in group["params"]:
                    if id(parameter) in seen:
                        continue
                    seen.add(id(parameter))
                    grad = parameter.grad
                    if grad is not None and bool(torch.count_nonzero(grad)):
                        return False
        return True

    @staticmethod
    def _clear_persistent_grads(gaussians):
        seen = set()
        for name in ("optimizer", "shoptimizer", "exposure_optimizer"):
            optimizer = getattr(gaussians, name, None)
            if optimizer is None or id(optimizer) in seen:
                continue
            seen.add(id(optimizer))
            optimizer.zero_grad(set_to_none=True)




    def assert_topology_safe(self, iteration=None, event="topology change"):
        """Fail before a topology mutation can invalidate an active trial."""
        if not self.probation_active:
            return
        where = (
            "" if iteration is None else f" at iteration {int(iteration)}")
        raise RuntimeError(
            f"cannot run {event}{where} during an active VSSG probation; "
            "abort or finish the transaction before mutating Gaussian topology")

    def state_dict(self):
        """Serializable dynamic state for an exact training resume."""
        allocator = self.allocator
        probe = allocator.probe
        probation_state = None
        if allocator.probe_aux is not None and (
                float(probe.views) != 0.0
                or int(probe.new_views) != 0
                or float(allocator.probe_aux.views) != 0.0
                or int(allocator.probe_aux.new_views) != 0
                or self.window_camera_names
                or self.window_snapshot_iter is not None):
            raise RuntimeError(
                "dual-cross CSA cannot checkpoint a partial frozen W batch")
        if self.is_probation:
            if float(probe.views) != 0.0 or int(probe.new_views) != 0 \
                    or self.window_camera_names \
                    or self.window_snapshot_iter is not None:
                raise RuntimeError(
                    "batch-frozen VSSG cannot checkpoint a partial W window")
            trial = allocator.trial
            probation_state = {
                "config": {
                    "probation_protocol": str(self.probation_protocol),
                    "probe_time_semantics": self.probe_time_semantics,
                    "adam_time_semantics":
                        PROBATION_ADAM_TIME_SEMANTICS,
                    "adam_eps": float(probe.adam_eps),
                    "acceptance_semantics":
                        PROBATION_ACCEPTANCE_SEMANTICS,
                    "scheduler_semantics":
                        PROBATION_SCHEDULER_SEMANTICS,
                    "window_views": int(allocator.window_views),
                    "probe_every": int(self.probe_every),
                    "probe_batch_interval": int(self.probe_batch_interval),
                    "steps": int(allocator.probation_steps),
                    "cohort": int(allocator.probation_cohort),
                    "beta": float(allocator.probation_beta),
                    "coherence_min": float(
                        allocator.probe_coherence_min),
                    "modal_tail": bool(allocator.modal_tail),
                    "proposal_semantics": (
                        PROBATION_MODAL_TAIL_SEMANTICS
                        if allocator.modal_tail
                        else PROBATION_PROPOSAL_SEMANTICS),
                    "dwell": int(allocator.probation_dwell),
                    "retry": int(allocator.probation_retry),
                    "lr": float(allocator.probation_lr),
                    "selector": str(allocator.probation_selector),
                    "gate_backoff": bool(allocator.gate_backoff),
                    "tangent_endpoints": (
                        str(allocator.tangent_endpoints)
                        if allocator.probation_selector == "tangent"
                        else None),
                    "path_max_passes": (
                        int(allocator.path_max_passes)
                        if allocator.probation_selector == "tangent"
                        and allocator.tangent_endpoints == "path"
                        else None),
                    "purify_steps": int(allocator.purify_steps),
                    "purify_lr_scale": float(allocator.purify_lr_scale),
                    "psnr_tol": float(allocator.gate_psnr_tol),
                    "ssim_tol": float(allocator.gate_ssim_tol),
                    "gate_certificate": str(
                        allocator.gate_certificate),
                    "gate_certificate_semantics": (
                        PROBATION_GATE_CERTIFICATE_SEMANTICS
                        if allocator.gate_certificate
                        == "directional_crossfit"
                        else "aggregate_mean_pareto_v1"),
                    "gate_lcb_z": float(allocator.gate_lcb_z),
                    "gate_null_ulps": int(
                        allocator.gate_null_ulps),
                    "screen_views": int(allocator.screen_views),
                    "refine_views": int(allocator.refine_views),
                    "verify_views": int(allocator.verify_views),
                },
                "next_eligible_iter": allocator.next_eligible_iter.detach(),
                "last_trial_iter": allocator.last_trial_iter.detach(),
                "coverage_events": allocator.coverage_events.detach(),
                "coverage_owners": allocator.coverage_owners.detach(),
                "trial": (
                    None if trial is None else {
                        key: value.detach() if torch.is_tensor(value) else value
                        for key, value in trial.items()
                    }),
            }

        def probe_payload(value, role):
            return {
                "role": role,
                "num_points": int(value.num_points),
                "num_sketches": int(value.num_sketches),
                "max_band": int(value.max_band),
                "band_width": int(value.band_width),
                "window_seed": int(value.window_seed),
                "views": float(value.views),
                "new_views": int(value.new_views),
                "adam_eps": float(value.adam_eps),
                "grad_sum": value.grad_sum.detach(),
                "cross_inner_sum": value.cross_inner_sum.detach(),
                "self_energy_sum": value.self_energy_sum.detach(),
                "adam_direction_sum": value.adam_direction_sum.detach(),
                "adam_ordered_cross_sum":
                    value.adam_ordered_cross_sum.detach(),
                "adam_direction_energy_sum":
                    value.adam_direction_energy_sum.detach(),
                "cross_valid": bool(value.cross_valid),
                "score": (
                    PROBATION_MODAL_TAIL_SEMANTICS
                    if self.is_probation and allocator.modal_tail
                    else PROBATION_PROPOSAL_SEMANTICS
                    if self.is_probation
                    else "cross_view_u1"),
                "time_semantics": (
                    self.probe_time_semantics
                    if self.is_probation
                    or self.probe_batch_mode == "frozen"
                    else "streaming_v1"),
                "sketch_sum": value.sketch_sum.detach(),
                "visible_views": value.visible_views.detach(),
            }

        return {
            "format_version": 19,
            # Use the actual row-tensor device, not the possibly unindexed
            # constructor spelling ("cuda"), so cross-device resumes fail
            # explicitly instead of silently attaching row state to a new GPU.
            "device": str(probe.grad_sum.device),
            "num_points": int(probe.num_points),
            "allocator": {
                "mode": allocator.mode,
                "max_band": int(allocator.max_band),
                "probe_stat": allocator.probe_stat,
                "probe_coherence_min": float(
                    allocator.probe_coherence_min),
                "objective": allocator.objective,
                "lambda_dssim": float(allocator.lambda_dssim),
                "probe_semantics": (
                    DUAL_PROBE_SEMANTICS
                    if allocator.probe_stat == "dual_cross" else None),
                "pareto_gate": allocator.pareto_gate,
                "pareto_gain": float(allocator.pareto_gain),
                "pareto_epsilon": float(allocator.pareto_epsilon),
                "budget": {
                    "absolute": int(allocator.budget.budget),
                    "max_violation": int(allocator.budget.max_violation),
                    "specified_scalars": int(allocator.budget_scalars),
                    "fraction": float(allocator.budget_fraction),
                },
                # Match torch optimizer/model state_dict convention: detached
                # references are serialized synchronously by torch.save. Avoid
                # cloning the potentially multi-GB probe window on the GPU.
                "last_promo_iter": allocator.last_promo_iter.detach(),
                "version": int(allocator.version),
                "epoch": int(allocator.epoch),
                "stats": dict(allocator.stats),
                "probation": probation_state,
                "probe": probe_payload(
                    probe,
                    "psnr" if allocator.probe_stat == "dual_cross"
                    else "single"),
                "probe_aux": (
                    probe_payload(allocator.probe_aux, "ssim")
                    if allocator.probe_aux is not None else None),
                "metric_band_events": (
                    allocator.metric_band_events.detach()
                    if allocator.metric_band_events is not None else None),
            },
            "driver": {
                "rng_state": self.rng.getstate(),
                "view_queue_position": int(self._view_queue_position),
                "view_queue_event": self._view_queue_event,
                "stale_events": int(self.stale_events),
                "stopped": bool(self.stopped),
                "window_camera_names": sorted(self.window_camera_names),
                "window_snapshot_iter": self.window_snapshot_iter,
                "probe_time_semantics": (
                    self.probe_time_semantics
                    if self.is_probation
                    or self.probe_batch_mode == "frozen"
                    else "streaming_v1"),
                "probe_batch_mode": self.probe_batch_mode,
                "probe_batch_interval": int(self.probe_batch_interval),
                "next_frozen_probe_iter": int(self.next_frozen_probe_iter),
                "frozen_probe_render_count": int(
                    self.frozen_probe_render_count),
                "frozen_probe_batch_count": int(
                    self.frozen_probe_batch_count),
                "gate_seed": int(self.gate_seed),
                "growth_end_iter": int(self.growth_end_iter),
                "gate_screen_names": list(self.gate_screen_names),
                "gate_refine_names": list(self.gate_refine_names),
                "gate_verify_names": list(self.gate_verify_names),
            },
        }

    @torch.no_grad()
    def load_state_dict(self, state):
        """Restore dynamic state, tolerating fields absent from old checkpoints.

        Fields that are present are validated strictly. In particular, point
        count and device mismatches are never repaired with prefix copies or
        implicit tensor moves because either would reassign row-indexed history
        to the wrong Gaussian.
        """
        if state is None:
            return
        if not isinstance(state, dict):
            raise TypeError("CSA driver state must be a dict")
        format_version = int(state.get("format_version", 0))
        if format_version > 19:
            raise ValueError(f"unsupported CSA driver state version {format_version}")

        allocator = self.allocator
        probe = allocator.probe
        probe_aux = allocator.probe_aux
        current_device = probe.grad_sum.device
        current_points = int(probe.num_points)

        saved_device = state.get("device")
        if saved_device is not None and torch.device(saved_device) != current_device:
            raise ValueError(
                f"CSA state device is {saved_device}, current driver is on {current_device}")
        saved_points = state.get("num_points")
        if saved_points is not None and int(saved_points) != current_points:
            raise ValueError(
                f"CSA state has {saved_points} points, current driver has {current_points}")

        def checked_copy(name, source, target):
            if not torch.is_tensor(source):
                raise TypeError(f"CSA state {name} must be a tensor")
            if source.device != target.device:
                raise ValueError(
                    f"CSA state {name} is on {source.device}, expected {target.device}")
            if source.dtype != target.dtype:
                raise ValueError(
                    f"CSA state {name} has dtype {source.dtype}, expected {target.dtype}")
            if tuple(source.shape) != tuple(target.shape):
                raise ValueError(
                    f"CSA state {name} has shape {tuple(source.shape)}, "
                    f"expected {tuple(target.shape)}")
            target.copy_(source)

        allocator_state = state.get("allocator", {})
        if allocator_state is None:
            allocator_state = {}
        if not isinstance(allocator_state, dict):
            raise TypeError("CSA allocator state must be a dict")
        saved_max_band = allocator_state.get("max_band")
        if saved_max_band is not None and int(saved_max_band) != allocator.max_band:
            raise ValueError(
                f"CSA state max_band is {saved_max_band}, current value is "
                f"{allocator.max_band}")
        saved_probe = allocator_state.get("probe") or {}
        if not isinstance(saved_probe, dict):
            raise TypeError("CSA probe state must be a dict")
        saved_probe_aux = allocator_state.get("probe_aux")
        if saved_probe_aux is not None \
                and not isinstance(saved_probe_aux, dict):
            raise TypeError("CSA auxiliary probe state must be a dict")
        saved_metric_band_events = allocator_state.get(
            "metric_band_events")
        saved_stats_for_objective = allocator_state.get("stats") or {}
        if not isinstance(saved_stats_for_objective, dict):
            raise TypeError("CSA allocator stats must be a dict")
        saved_probation = allocator_state.get("probation")
        if saved_probation is not None and not isinstance(saved_probation, dict):
            raise TypeError("CSA probation state must be a dict")
        saved_driver = state.get("driver") or {}
        if not isinstance(saved_driver, dict):
            raise TypeError("CSA driver state payload must be a dict")

        discard_legacy_probation_window = False
        saved_mode_hint = str(allocator_state.get("mode", allocator.mode))
        if allocator.mode == "probation" \
                and (saved_mode_hint == "probation"
                     or saved_probation is not None):
            saved_probation_config = (
                {} if saved_probation is None
                else saved_probation.get("config") or {})
            if not isinstance(saved_probation_config, dict):
                raise TypeError("CSA probation config must be a dict")
            if format_version >= 6:
                if "screen_views" not in saved_probation_config:
                    raise ValueError(
                        "VSSG v6 checkpoint misses screen_views")
                saved_screen_views = saved_probation_config["screen_views"]
                if type(saved_screen_views) is not int \
                        or saved_screen_views != allocator.screen_views:
                    raise ValueError(
                        "VSSG screen_views changed from "
                        f"{saved_screen_views} to "
                        f"{allocator.screen_views}")
                if "gate_screen_names" not in saved_driver:
                    raise ValueError(
                        "VSSG v6 checkpoint misses gate_screen_names")
            declared_semantics = {
                value for value in (
                    saved_probation_config.get("probe_time_semantics"),
                    saved_probe.get("time_semantics"),
                    saved_driver.get("probe_time_semantics"),
                )
                if value is not None
            }
            if len(declared_semantics) > 1:
                raise ValueError(
                    "checkpoint disagrees on VSSG probe time semantics")
            saved_semantics = (
                next(iter(declared_semantics))
                if declared_semantics else None)
            if saved_semantics is not None \
                    and saved_semantics != PROBATION_PROBE_SEMANTICS:
                raise ValueError(
                    f"VSSG probe time semantics {saved_semantics!r} are "
                    f"incompatible with {PROBATION_PROBE_SEMANTICS!r}")
            saved_partial_window = (
                float(saved_probe.get("views", 0.0)) != 0.0
                or int(saved_probe.get("new_views", 0)) != 0
                or bool(saved_driver.get("window_camera_names", ()))
                or saved_driver.get("window_snapshot_iter") is not None)
            if saved_semantics is None:
                if saved_probation is not None \
                        and saved_probation.get("trial") is not None:
                    raise ValueError(
                        "legacy active VSSG trial has no batch-frozen W "
                        "provenance; resume from a pre-trial checkpoint")
                discard_legacy_probation_window = saved_partial_window
            elif saved_partial_window:
                raise ValueError(
                    "batch-frozen VSSG checkpoint contains a partial W window")

        probation_history = False
        if saved_probation is not None:
            probation_history = saved_probation.get("trial") is not None
            for name in ("coverage_events", "coverage_owners"):
                value = saved_probation.get(name)
                if torch.is_tensor(value) \
                        and bool(torch.count_nonzero(value)):
                    probation_history = True
        allocator_history = (
            int(allocator_state.get("epoch", 0)) > 0
            or float(saved_probe.get("views", 0.0)) > 0.0
            or int(saved_probe.get("new_views", 0)) > 0
            or (
                saved_probe_aux is not None
                and (
                    float(saved_probe_aux.get("views", 0.0)) > 0.0
                    or int(saved_probe_aux.get("new_views", 0)) > 0))
            or any(int(value) != 0
                   for value in saved_stats_for_objective.values())
            or (
                torch.is_tensor(saved_metric_band_events)
                and bool(torch.count_nonzero(saved_metric_band_events)))
            or probation_history
            or int(saved_driver.get("stale_events", 0)) > 0
            or bool(saved_driver.get("stopped", False))
            or bool(saved_driver.get("window_camera_names", ())))
        if allocator.mode == "probation" \
                and format_version < 19 \
                and allocator_history:
            raise ValueError(
                "VSSG checkpoints with history predate the current "
                "optimizer-aware W / native standard-loss S / strict G-V "
                "acceptance protocol; "
                "resume from a clean pre-CSA handoff")
        legacy_independent_screen_branch = (
            allocator.mode == "probation"
            and format_version < 6
            and allocator.screen_views > 0)
        if legacy_independent_screen_branch:
            if allocator_history:
                raise ValueError(
                    "a legacy checkpoint with VSSG history cannot acquire an "
                    "independent S split; branch from a pre-CSA handoff")
            # No proposal, probe, or validation decision has used the old
            # gate identities.  Start the dynamic protocol pristine so
            # configure_scene can deterministically build a complete,
            # pairwise-disjoint S/G/V split instead of inheriting legacy S=G.
            print(
                "[VSSG] branching history-free legacy checkpoint into an "
                "independent S/G/V protocol; dynamic driver state starts fresh")
            return
        if format_version >= 6 \
                and allocator.mode == "probation" \
                and allocator_history:
            probation_config = (
                {} if saved_probation is None
                else saved_probation.get("config") or {})
            required_split_config = {
                "screen_views", "refine_views", "verify_views"}
            missing_split_config = sorted(
                required_split_config - set(probation_config))
            if missing_split_config:
                raise ValueError(
                    "historical VSSG checkpoint misses split config "
                    f"{missing_split_config}")
            split_counts = (
                int(probation_config["screen_views"]),
                int(probation_config["refine_views"]),
                int(probation_config["verify_views"]),
            )
            split_names = []
            for name in (
                    "gate_screen_names",
                    "gate_refine_names",
                    "gate_verify_names"):
                values = saved_driver.get(name)
                if not isinstance(values, (list, tuple)) \
                        or not all(isinstance(value, str) for value in values):
                    raise ValueError(
                        f"historical VSSG checkpoint has invalid {name}")
                split_names.append(list(values))
            screen_names, refine_names, verify_names = split_names
            if split_counts[0] == 0:
                populated = bool(
                    screen_names or refine_names or verify_names)
                valid_split = (
                    not populated
                    or (
                        screen_names == refine_names
                        and len(refine_names) == split_counts[1]
                        and len(verify_names) == split_counts[2]
                        and len(set(refine_names + verify_names))
                        == len(refine_names) + len(verify_names)))
            else:
                all_gate_names = (
                    screen_names + refine_names + verify_names)
                valid_split = (
                    len(screen_names) == split_counts[0]
                    and len(refine_names) == split_counts[1]
                    and len(verify_names) == split_counts[2]
                    and len(set(all_gate_names)) == len(all_gate_names))
            if not valid_split:
                raise ValueError(
                    "historical VSSG checkpoint does not contain a complete "
                    "pairwise-disjoint S/G/V split")
            saved_trial = (
                None if saved_probation is None
                else saved_probation.get("trial"))
            if saved_trial is not None:
                sealed_names = set(
                    screen_names + refine_names + verify_names)
                for name in (
                        "probe_camera_names",
                        "training_camera_names"):
                    values = saved_trial.get(name, ())
                    if not isinstance(values, (list, tuple)) \
                            or not all(
                                isinstance(value, str) for value in values):
                        raise ValueError(
                            f"active VSSG trial has invalid {name}")
                    overlap = sealed_names.intersection(values)
                    if overlap:
                        raise ValueError(
                            "active VSSG trial reuses sealed S/G/V cameras in "
                            f"{name}: {sorted(overlap)}")
        if format_version < 3 and allocator.mode == "probation" \
                and allocator_history:
            raise ValueError(
                "legacy VSSG history used the self-energy-biased probe; "
                "branch v2 from a pre-CSA checkpoint")

        saved_mode = allocator_state.get("mode")
        if saved_mode is not None and str(saved_mode) != allocator.mode:
            if allocator_history:
                raise ValueError(
                    f"CSA state allocator mode is {saved_mode!r}, current mode "
                    f"is {allocator.mode!r}; branch only from a pre-CSA "
                    "checkpoint with no probe or allocation history")
            print(
                f"[CSA] branching pre-CSA checkpoint from allocator "
                f"{saved_mode!r} to {allocator.mode!r}; dynamic driver state "
                "starts fresh")
            return

        # Old states implicitly used MSE. Switching objectives is safe only
        # before the first probe/event; otherwise the saved W aggregate and
        # allocator history were produced under a different loss.
        saved_objective = str(allocator_state.get("objective", "mse"))
        saved_lambda_dssim = float(
            allocator_state.get("lambda_dssim", 0.2))
        objective_history = (
            int(allocator_state.get("epoch", 0)) > 0
            or float(saved_probe.get("views", 0.0)) > 0.0
            or (
                saved_probe_aux is not None
                and float(saved_probe_aux.get("views", 0.0)) > 0.0)
            or any(int(value) != 0
                   for value in saved_stats_for_objective.values()))
        objective_mismatch = saved_objective != allocator.objective
        lambda_mismatch = (
            saved_objective == "train"
            and allocator.objective == "train"
            and saved_lambda_dssim != allocator.lambda_dssim)
        if objective_history and (objective_mismatch or lambda_mismatch):
            raise ValueError(
                "CSA objective differs from a checkpoint with existing "
                "probe/allocation history; branch from a pre-CSA checkpoint")
        saved_probe_stat = str(allocator_state.get("probe_stat", "mean"))
        saved_probe_coherence_min = float(
            allocator_state.get("probe_coherence_min", 0.0))
        screen_mismatch = (
            saved_probe_stat != allocator.probe_stat
            or (
                saved_probe_stat in ("cross", "dual_cross")
                and allocator.probe_stat == saved_probe_stat
                and saved_probe_coherence_min
                != allocator.probe_coherence_min))
        if objective_history and screen_mismatch:
            raise ValueError(
                "CSA probe screen differs from a checkpoint with existing "
                "probe/allocation history; branch from a pre-CSA checkpoint")
        saved_probe_semantics = allocator_state.get("probe_semantics")
        if allocator.probe_stat == "dual_cross" and objective_history:
            if saved_probe_semantics != DUAL_PROBE_SEMANTICS:
                raise ValueError(
                    "dual-cross checkpoint lacks the exact frozen split/MGDA "
                    "protocol declaration; branch from a pre-CSA checkpoint")
            if saved_probe_aux is None:
                raise ValueError(
                    "dual-cross checkpoint with history lacks the DSSIM probe")
        saved_pareto_gate = str(
            allocator_state.get("pareto_gate", "relative"))
        saved_pareto_config = (
            saved_pareto_gate,
            float(allocator_state.get("pareto_gain", 0.0)),
            float(allocator_state.get("pareto_epsilon", 0.0)),
        )
        current_pareto_config = (
            allocator.pareto_gate,
            allocator.pareto_gain,
            allocator.pareto_epsilon,
        )
        if objective_history \
                and (
                    saved_objective == "pareto"
                    or saved_pareto_gate == "epsilon") \
                and saved_pareto_config != current_pareto_config:
            raise ValueError(
                "CSA Pareto gate policy differs from a checkpoint with "
                "allocation history; branch from a pre-CSA checkpoint")
        saved_probe_batch_mode = str(
            saved_driver.get("probe_batch_mode", "streaming"))
        if objective_history \
                and saved_probe_batch_mode != self.probe_batch_mode:
            raise ValueError(
                "CSA probe batch mode differs from a checkpoint with existing "
                "probe/allocation history; branch from a pre-CSA checkpoint")

        budget_state = allocator_state.get("budget", {})
        if budget_state is None:
            budget_state = {}
        if not isinstance(budget_state, dict):
            raise TypeError("CSA budget state must be a dict")
        if "specified_scalars" in budget_state:
            allocator.budget_scalars = int(budget_state["specified_scalars"])
            if allocator.budget_scalars < 0:
                raise ValueError("CSA specified scalar budget must be non-negative")
        if "fraction" in budget_state:
            allocator.budget_fraction = float(budget_state["fraction"])
            if allocator.budget_fraction < 0:
                raise ValueError("CSA budget fraction must be non-negative")
        if "absolute" in budget_state:
            allocator.budget.budget = int(budget_state["absolute"])
        if "max_violation" in budget_state:
            allocator.budget.max_violation = int(budget_state["max_violation"])

        if "last_promo_iter" in allocator_state:
            checked_copy(
                "allocator.last_promo_iter",
                allocator_state["last_promo_iter"],
                allocator.last_promo_iter)
        if "version" in allocator_state:
            allocator.version = int(allocator_state["version"])
        if "epoch" in allocator_state:
            allocator.epoch = int(allocator_state["epoch"])
        if "stats" in allocator_state:
            saved_stats = allocator_state["stats"]
            if not isinstance(saved_stats, dict):
                raise TypeError("CSA allocator stats must be a dict")
            merged_stats = dict(allocator.stats)
            merged_stats.update({key: int(value) for key, value in saved_stats.items()})
            allocator.stats = merged_stats
        if allocator.metric_band_events is not None:
            if saved_metric_band_events is None:
                if objective_history:
                    raise ValueError(
                        "historical metric-gated checkpoint lacks "
                        "band-opportunity "
                        "state; branch from a pre-CSA checkpoint")
            else:
                checked_copy(
                    "allocator.metric_band_events",
                    saved_metric_band_events,
                    allocator.metric_band_events)
        elif saved_metric_band_events is not None \
                and torch.is_tensor(saved_metric_band_events) \
                and bool(torch.count_nonzero(saved_metric_band_events)):
            raise ValueError(
                "checkpoint contains metric-gate band-opportunity history "
                "under a non-metric allocator")

        probation_state = allocator_state.get("probation")
        if probation_state is not None:
            if allocator.mode != "probation":
                raise ValueError(
                    "checkpoint contains VSSG probation state but current "
                    "allocator is not probation")
            if not isinstance(probation_state, dict):
                raise TypeError("CSA probation state must be a dict")
            saved_config = probation_state.get("config")
            if saved_config is None and allocator_history:
                raise ValueError(
                    "historical VSSG checkpoint has no probation config; "
                    "branch from a pre-CSA checkpoint with no allocation history")
            if saved_config is not None:
                if not isinstance(saved_config, dict):
                    raise TypeError("CSA probation config must be a dict")
                current_config = {
                    "probation_protocol": str(self.probation_protocol),
                    "probe_time_semantics": self.probe_time_semantics,
                    "adam_time_semantics":
                        PROBATION_ADAM_TIME_SEMANTICS,
                    "adam_eps": float(probe.adam_eps),
                    "acceptance_semantics":
                        PROBATION_ACCEPTANCE_SEMANTICS,
                    "scheduler_semantics":
                        PROBATION_SCHEDULER_SEMANTICS,
                    "window_views": int(allocator.window_views),
                    "probe_every": int(self.probe_every),
                    "probe_batch_interval": int(self.probe_batch_interval),
                    "steps": int(allocator.probation_steps),
                    "cohort": int(allocator.probation_cohort),
                    "beta": float(allocator.probation_beta),
                    "coherence_min": float(
                        allocator.probe_coherence_min),
                    "modal_tail": bool(allocator.modal_tail),
                    "proposal_semantics": (
                        PROBATION_MODAL_TAIL_SEMANTICS
                        if allocator.modal_tail
                        else PROBATION_PROPOSAL_SEMANTICS),
                    "dwell": int(allocator.probation_dwell),
                    "retry": int(allocator.probation_retry),
                    "lr": float(allocator.probation_lr),
                    "selector": str(allocator.probation_selector),
                    "gate_backoff": bool(allocator.gate_backoff),
                    "tangent_endpoints": (
                        str(allocator.tangent_endpoints)
                        if allocator.probation_selector == "tangent"
                        else None),
                    "path_max_passes": (
                        int(allocator.path_max_passes)
                        if allocator.probation_selector == "tangent"
                        and allocator.tangent_endpoints == "path"
                        else None),
                    "purify_steps": int(allocator.purify_steps),
                    "purify_lr_scale": float(allocator.purify_lr_scale),
                    "psnr_tol": float(allocator.gate_psnr_tol),
                    "ssim_tol": float(allocator.gate_ssim_tol),
                    "gate_certificate": str(
                        allocator.gate_certificate),
                    "gate_certificate_semantics": (
                        PROBATION_GATE_CERTIFICATE_SEMANTICS
                        if allocator.gate_certificate
                        == "directional_crossfit"
                        else "aggregate_mean_pareto_v1"),
                    "gate_lcb_z": float(allocator.gate_lcb_z),
                    "gate_null_ulps": int(
                        allocator.gate_null_ulps),
                    "screen_views": int(allocator.screen_views),
                    "refine_views": int(allocator.refine_views),
                    "verify_views": int(allocator.verify_views),
                }
                if format_version >= 12 \
                        and "probation_protocol" not in saved_config:
                    raise ValueError(
                        "VSSG checkpoint lacks its probation protocol")
                protocol_fields = (
                    "gate_backoff", "tangent_endpoints", "path_max_passes",
                    "adam_time_semantics", "adam_eps",
                    "acceptance_semantics",
                    "scheduler_semantics")
                if allocator_history:
                    new_protocol_fields = (
                        "modal_tail", "proposal_semantics",
                        "gate_certificate", "gate_certificate_semantics",
                        "gate_lcb_z", "gate_null_ulps")
                    if format_version >= 7:
                        protocol_fields += new_protocol_fields
                    elif allocator.modal_tail \
                            or allocator.gate_certificate \
                            != "mean":
                        missing_new = [
                            name for name in new_protocol_fields
                            if name not in saved_config]
                        if missing_new:
                            raise ValueError(
                                "historical VSSG checkpoint predates the "
                                "modal-tail/directional-certificate protocol; "
                                "branch from a pre-CSA checkpoint")
                    missing_protocol = [
                        name for name in protocol_fields
                        if name not in saved_config]
                    if missing_protocol:
                        raise ValueError(
                            "historical VSSG checkpoint predates strict "
                            "owner-attribution/row-local-Adam resume fields "
                            f"{missing_protocol}; branch the new protocol from "
                            "a pre-CSA checkpoint with no allocation history")
                    if allocator.probe_coherence_min > 0.0 \
                            and "coherence_min" not in saved_config:
                            raise ValueError(
                                "historical VSSG checkpoint predates the probe "
                                "coherence protocol; branch from a pre-CSA "
                                "checkpoint with no allocation history")
                    if format_version >= 12:
                        protocol_fields += ("probation_protocol",)
                    elif self.probation_protocol != "private_next_band":
                        raise ValueError(
                            "historical VSSG checkpoint predates probation "
                            "protocol identity; branch the new protocol from "
                            "a pre-CSA checkpoint")
                    for name, value in current_config.items():
                        if name not in saved_config:
                            continue
                        if saved_config[name] != value:
                            raise ValueError(
                                f"VSSG config {name} changed from "
                                f"{saved_config[name]} to {value}")
                else:
                    mismatched = [
                        name for name, value in current_config.items()
                        if name in saved_config
                        and saved_config[name] != value]
                    if mismatched:
                        print(
                            "[VSSG] branching a history-free checkpoint under "
                            "new probation config fields "
                            f"{mismatched}; dynamic state starts pristine")
            for name in (
                    "next_eligible_iter", "last_trial_iter",
                    "coverage_events", "coverage_owners"):
                if name in probation_state:
                    checked_copy(
                        f"probation.{name}", probation_state[name],
                        getattr(allocator, name))
            saved_trial = probation_state.get("trial")
            if saved_trial is None:
                allocator.trial = None
            else:
                if format_version < 3:
                    raise ValueError(
                        "legacy active VSSG trial stored provisional rows in "
                        "the base model; resume from a pre-trial checkpoint")
                if not isinstance(saved_trial, dict):
                    raise TypeError("CSA active probation state must be a dict")
                required = {
                    "start_iter", "deadline", "steps", "base_levels",
                    "owners", "bands", "priorities", "values", "m", "v",
                    "row_steps", "primary_band", "lr", "beta1", "beta2",
                    "eps", "finite",
                }
                if format_version >= 4:
                    required.update({
                        "probe_time_semantics", "probe_snapshot_iter",
                        "probe_camera_names",
                    })
                inplace_state = (
                    self.probation_protocol
                    == "inplace_main_loss_lease")
                if inplace_state:
                    if format_version < 14:
                        raise ValueError(
                            "in-place lease cannot resume a pre-v14 active "
                            "probation checkpoint")
                    required.update({
                        "inplace", "protocol", "provisional_levels"})
                missing = sorted(required - set(saved_trial))
                if missing:
                    raise ValueError(
                        f"CSA active probation state misses fields {missing}")
                tensor_fields = (
                    "base_levels", "owners", "bands", "priorities",
                    "values", "m", "v", "row_steps")
                if inplace_state:
                    tensor_fields += ("provisional_levels",)
                if "acceptance_order" in saved_trial:
                    tensor_fields += ("acceptance_order",)
                restored_trial = dict(saved_trial)
                trial_semantics = restored_trial.get(
                    "probe_time_semantics")
                if trial_semantics is not None \
                        and trial_semantics != PROBATION_PROBE_SEMANTICS:
                    raise ValueError(
                        "CSA probation trial has incompatible frozen-W "
                        "provenance")
                trial_camera_names = restored_trial.get(
                    "probe_camera_names", ())
                if not isinstance(trial_camera_names, (list, tuple)) \
                        or not all(
                            isinstance(name, str)
                            for name in trial_camera_names) \
                        or len(set(trial_camera_names)) \
                        != len(trial_camera_names):
                    raise ValueError(
                        "CSA probation probe_camera_names must be unique strings")
                if "probe_snapshot_iter" in restored_trial:
                    restored_trial["probe_snapshot_iter"] = int(
                        restored_trial["probe_snapshot_iter"])
                restored_trial["probe_camera_names"] = list(
                    trial_camera_names)
                for name in tensor_fields:
                    value = saved_trial[name]
                    if not torch.is_tensor(value):
                        raise TypeError(
                            f"CSA probation trial {name} must be a tensor")
                    if value.device != current_device:
                        raise ValueError(
                            f"CSA probation trial {name} is on {value.device}, "
                            f"expected {current_device}")
                    restored_trial[name] = value.detach().clone()
                if tuple(restored_trial["base_levels"].shape) != (current_points,):
                    raise ValueError(
                        "CSA probation base_levels shape does not match points")
                if inplace_state:
                    if restored_trial["inplace"] is not True \
                            or restored_trial["protocol"] \
                            != "inplace_main_loss_lease":
                        raise ValueError(
                            "active in-place lease has invalid protocol state")
                    if tuple(
                            restored_trial["provisional_levels"].shape) \
                            != (current_points,):
                        raise ValueError(
                            "in-place provisional_levels shape does not "
                            "match points")
                cohort = int(restored_trial["owners"].numel())
                if cohort <= 0:
                    raise ValueError(
                        "CSA active probation cohort must be non-empty")
                if tuple(restored_trial["bands"].shape) != (cohort,) \
                        or tuple(restored_trial["priorities"].shape) != (cohort,):
                    raise ValueError(
                        "CSA probation cohort tensor shapes disagree")
                owners = restored_trial["owners"]
                bands = restored_trial["bands"]
                if owners.dtype != torch.long or bands.dtype != torch.long:
                    raise ValueError(
                        "CSA probation owners/bands must be int64")
                if int(owners.min().item()) < 0 \
                        or int(owners.max().item()) >= current_points \
                        or owners.unique().numel() != owners.numel():
                    raise ValueError(
                        "CSA probation owners are out of range or duplicated")
                acceptance_order = restored_trial.get("acceptance_order")
                if acceptance_order is not None:
                    if acceptance_order.dtype != torch.long \
                            or acceptance_order.ndim != 1 \
                            or acceptance_order.numel() \
                            > owners.numel() \
                            or acceptance_order.unique().numel() \
                            != acceptance_order.numel() \
                            or not set(
                                int(owner)
                                for owner in acceptance_order.tolist()
                            ).issubset(set(
                                int(owner) for owner in owners.tolist())):
                        raise ValueError(
                            "CSA probation acceptance_order is not a unique "
                            "one-dimensional cohort subset")
                expected_bands = (
                    restored_trial["base_levels"].long()[owners] + 1)
                if not torch.equal(expected_bands, bands) \
                        or int(bands.min().item()) < 1 \
                        or int(bands.max().item()) > allocator.max_band:
                    raise ValueError(
                        "CSA probation bands are not valid adjacent targets")
                if inplace_state:
                    expected_provisional = \
                        restored_trial["base_levels"].clone()
                    expected_provisional[owners] = bands.to(
                        dtype=expected_provisional.dtype)
                    if not torch.equal(
                            restored_trial["provisional_levels"],
                            expected_provisional):
                        raise ValueError(
                            "in-place provisional levels do not match the "
                            "fixed adjacent-band cohort")
                primary_band = restored_trial["primary_band"]
                if type(primary_band) is not int \
                        or not bool((bands == primary_band).any()):
                    raise ValueError(
                        "CSA probation primary_band is invalid")
                restored_trial["primary_band"] = int(primary_band)
                if not bool(torch.isfinite(
                        restored_trial["priorities"]).all()):
                    raise ValueError(
                        "CSA probation priorities must be finite")
                if restored_trial["m"].ndim != 3 \
                        or restored_trial["v"].shape != restored_trial["m"].shape \
                        or restored_trial["values"].shape != restored_trial["m"].shape \
                        or restored_trial["m"].shape[0] != cohort \
                        or restored_trial["m"].shape[2] != 3:
                    raise ValueError(
                        "CSA probation compact Adam tensor shapes disagree")
                expected_width = int(band_rows_tensor(bands).max().item())
                if int(restored_trial["m"].shape[1]) != expected_width:
                    raise ValueError(
                        "CSA probation compact Adam width does not match "
                        "the maximum target band")
                if restored_trial["row_steps"].dtype != torch.int64 \
                        or tuple(restored_trial["row_steps"].shape) != (cohort,) \
                        or bool((restored_trial["row_steps"] < 0).any()) \
                        or bool((
                            restored_trial["row_steps"]
                            > int(restored_trial["steps"])).any()):
                    raise ValueError(
                        "CSA probation row_steps are invalid")
                if format_version >= 14 and not bool((
                        restored_trial["row_steps"]
                        == int(restored_trial["steps"])).all()):
                    raise ValueError(
                        "dense-step probation clocks must advance once per "
                        "camera for every owner")
                if "handoff_row_steps" in restored_trial:
                    handoff_row_steps = restored_trial["handoff_row_steps"]
                    if not torch.is_tensor(handoff_row_steps):
                        raise TypeError(
                            "CSA probation trial handoff_row_steps must be a tensor")
                    if handoff_row_steps.device != current_device \
                            or handoff_row_steps.dtype != torch.int64 \
                            or tuple(handoff_row_steps.shape) != (cohort,) \
                            or bool((handoff_row_steps < 0).any()):
                        raise ValueError(
                            "CSA probation handoff_row_steps are invalid")
                    restored_trial["handoff_row_steps"] = \
                        handoff_row_steps.detach().clone()
                allocator.trial = restored_trial

        probe_state = allocator_state.get("probe", {})
        if probe_state is None:
            probe_state = {}
        if not isinstance(probe_state, dict):
            raise TypeError("CSA probe state must be a dict")
        saved_probe_role = probe_state.get("role")
        expected_probe_role = (
            "psnr" if allocator.probe_stat == "dual_cross"
            else "single")
        if saved_probe_role is not None \
                and saved_probe_role != expected_probe_role:
            raise ValueError(
                f"CSA primary probe role is {saved_probe_role!r}, expected "
                f"{expected_probe_role!r}")
        probe_points = probe_state.get("num_points")
        if probe_points is not None and int(probe_points) != current_points:
            raise ValueError(
                f"CSA probe state has {probe_points} points, expected {current_points}")
        probe_sketches = probe_state.get("num_sketches")
        legacy_unused_sketch = (
            probe_sketches is not None
            and int(probe_sketches) == 1
            and probe.num_sketches == 0
            and not allocator.use_sketch_screen
        )
        if probe_sketches is not None \
                and int(probe_sketches) != probe.num_sketches \
                and not legacy_unused_sketch:
            raise ValueError(
                f"CSA probe state has {probe_sketches} sketches, expected "
                f"{probe.num_sketches}")
        probe_max_band = probe_state.get("max_band")
        if probe_max_band is not None and int(probe_max_band) != probe.max_band:
            raise ValueError(
                f"CSA probe state has max_band {probe_max_band}, expected "
                f"{probe.max_band}")
        probe_band_width = probe_state.get("band_width")
        if probe_band_width is not None and int(probe_band_width) != probe.band_width:
            raise ValueError(
                f"CSA probe state has band_width {probe_band_width}, expected "
                f"{probe.band_width}")
        saved_adam_eps = probe_state.get("adam_eps")
        if saved_adam_eps is not None \
                and float(saved_adam_eps) != float(probe.adam_eps):
            raise ValueError(
                f"CSA probe Adam epsilon is {saved_adam_eps}, expected "
                f"{probe.adam_eps}")
        if allocator.mode == "probation" \
                and format_version >= 15 \
                and saved_adam_eps is None:
            raise ValueError("VSSG v15 probe state misses adam_eps")
        saved_probe_score = probe_state.get("score")
        expected_probe_score = (
            PROBATION_MODAL_TAIL_SEMANTICS
            if allocator.mode == "probation" and allocator.modal_tail
            else PROBATION_PROPOSAL_SEMANTICS
            if allocator.mode == "probation"
            else "cross_view_u1")
        if saved_probe_score is not None \
                and saved_probe_score != expected_probe_score:
            if allocator.mode == "probation" \
                    and format_version < 15 \
                    and not allocator_history:
                discard_legacy_probation_window = True
            else:
                raise ValueError(
                    f"CSA probe score {saved_probe_score!r} is incompatible "
                    f"with {expected_probe_score!r}")
        if not discard_legacy_probation_window:
            saved_grad_sum = probe_state.get("grad_sum")
            if torch.is_tensor(saved_grad_sum):
                if saved_grad_sum.shape[:1] == (current_points,):
                    probe._ensure_rows()
                elif saved_grad_sum.shape[:1] == (0,):
                    probe._alloc_rows(0)
            for name in (
                    "grad_sum", "cross_inner_sum",
                    "self_energy_sum",
                    "adam_direction_sum",
                    "adam_ordered_cross_sum",
                    "adam_direction_energy_sum",
                    "sketch_sum", "visible_views"):
                if name in probe_state:
                    if name == "sketch_sum" and legacy_unused_sketch:
                        # Older csa_sketches=0 runs still allocated one unused
                        # sketch.  Its values never entered exact/probation
                        # decisions, so dropping it preserves the run state.
                        continue
                    checked_copy(
                        f"probe.{name}", probe_state[name],
                        getattr(probe, name))
                elif allocator.mode == "probation" and format_version >= 15:
                    raise ValueError(
                        f"VSSG v15 probe state misses {name}")
            if "self_energy_sum" not in probe_state and probe.grad_sum.shape[0] > 0:
                # Algebraically recover the per-view self term from the two
                # statistics stored by older checkpoints:
                # ||sum_v g_v||^2 = sum_v ||g_v||^2
                #                       + 2 sum_{s<t}<g_s,g_t>.
                recovered = (
                    probe.grad_sum.reshape(
                        probe.grad_sum.shape[0], probe.probe_scalars)
                    .square().sum(dim=1)
                    - 2.0 * probe.cross_inner_sum)
                probe.self_energy_sum.copy_(recovered.clamp_min_(0.0))
            if "cross_valid" in probe_state:
                probe.cross_valid = bool(probe_state["cross_valid"])
            elif float(probe_state.get("views", 0.0)) > 0.0:
                # A partial legacy window does not contain enough information to
                # reconstruct pairwise cross-view consistency.
                probe.cross_valid = False
        if "window_seed" in probe_state:
            probe.window_seed = int(probe_state["window_seed"])
        if "views" in probe_state and not discard_legacy_probation_window:
            probe.views = float(probe_state["views"])
        if "new_views" in probe_state and not discard_legacy_probation_window:
            probe.new_views = int(probe_state["new_views"])
        if discard_legacy_probation_window:
            probe.reset(
                current_points, window_seed=probe.window_seed)
            print(
                "[VSSG] discarded legacy streaming partial W window; "
                "future probes use atomic batch-frozen semantics")

        if probe_aux is not None:
            if saved_probe_aux is None:
                if objective_history:
                    raise ValueError(
                        "dual-cross checkpoint with history lacks its "
                        "DSSIM probe state")
            else:
                if saved_probe_aux.get("role") != "ssim":
                    raise ValueError(
                        "dual-cross auxiliary probe role must be 'ssim'")
                for name, expected in (
                        ("num_points", probe_aux.num_points),
                        ("num_sketches", probe_aux.num_sketches),
                        ("max_band", probe_aux.max_band),
                        ("band_width", probe_aux.band_width)):
                    value = saved_probe_aux.get(name)
                    if value is not None and int(value) != int(expected):
                        raise ValueError(
                            f"CSA auxiliary probe {name} is {value}, "
                            f"expected {expected}")
                if saved_probe_aux.get("score") not in (
                        None, "cross_view_u1"):
                    raise ValueError(
                        "CSA auxiliary probe score is incompatible with "
                        "cross_view_u1")
                saved_aux_grad_sum = saved_probe_aux.get("grad_sum")
                if torch.is_tensor(saved_aux_grad_sum):
                    if saved_aux_grad_sum.shape[:1] == (probe_aux.num_points,):
                        probe_aux._ensure_rows()
                    elif saved_aux_grad_sum.shape[:1] == (0,):
                        probe_aux._alloc_rows(0)
                for name in (
                        "grad_sum", "cross_inner_sum",
                        "self_energy_sum", "sketch_sum",
                        "visible_views"):
                    if name in saved_probe_aux:
                        checked_copy(
                            f"probe_aux.{name}",
                            saved_probe_aux[name],
                            getattr(probe_aux, name))
                if "cross_valid" in saved_probe_aux:
                    probe_aux.cross_valid = bool(
                        saved_probe_aux["cross_valid"])
                elif float(saved_probe_aux.get("views", 0.0)) > 0.0:
                    probe_aux.cross_valid = False
                if "window_seed" in saved_probe_aux:
                    probe_aux.window_seed = int(
                        saved_probe_aux["window_seed"])
                if "views" in saved_probe_aux:
                    probe_aux.views = float(saved_probe_aux["views"])
                if "new_views" in saved_probe_aux:
                    probe_aux.new_views = int(
                        saved_probe_aux["new_views"])
                if "self_energy_sum" not in saved_probe_aux:
                    recovered_aux = (
                        probe_aux.grad_sum.reshape(
                            probe_aux.num_points,
                            probe_aux.probe_scalars)
                        .square().sum(dim=1)
                        - 2.0 * probe_aux.cross_inner_sum)
                    probe_aux.self_energy_sum.copy_(
                        recovered_aux.clamp_min_(0.0))
            if (
                    float(probe.views) != 0.0
                    or int(probe.new_views) != 0
                    or float(probe_aux.views) != 0.0
                    or int(probe_aux.new_views) != 0):
                raise ValueError(
                    "dual-cross checkpoint contains a partial frozen W batch")

        driver_state = state.get("driver", {})
        if driver_state is None:
            driver_state = {}
        if not isinstance(driver_state, dict):
            raise TypeError("CSA driver state payload must be a dict")
        if "rng_state" in driver_state:
            self.rng.setstate(driver_state["rng_state"])
        if self.view_queue_enabled:
            # The queue itself is rebuilt from the cameras; only the place in it is state.
            if "view_queue_position" not in driver_state:
                raise ValueError(
                    "csa_view_queue cannot resume a run that drew its observations online")
            self._view_queue_position = int(driver_state["view_queue_position"])
            pending = driver_state.get("view_queue_event")
            self._view_queue_event = None if pending is None else int(pending)
        if "stale_events" in driver_state:
            self.stale_events = int(driver_state["stale_events"])
        if "stopped" in driver_state:
            self.stopped = bool(driver_state["stopped"])
        saved_batch_interval = driver_state.get("probe_batch_interval")
        if saved_batch_interval is not None \
                and allocator.mode == "probation" \
                and int(saved_batch_interval) != self.probe_batch_interval:
            raise ValueError(
                f"VSSG probe batch interval changed from "
                f"{saved_batch_interval} to {self.probe_batch_interval}")
        if "next_frozen_probe_iter" in driver_state:
            self.next_frozen_probe_iter = int(
                driver_state["next_frozen_probe_iter"])
            if self.next_frozen_probe_iter < 0:
                raise ValueError(
                    "VSSG next_frozen_probe_iter must be non-negative")
        if "frozen_probe_render_count" in driver_state:
            self.frozen_probe_render_count = int(
                driver_state["frozen_probe_render_count"])
            if self.frozen_probe_render_count < 0:
                raise ValueError(
                    "VSSG frozen probe render count must be non-negative")
        if "frozen_probe_batch_count" in driver_state:
            self.frozen_probe_batch_count = int(
                driver_state["frozen_probe_batch_count"])
            if self.frozen_probe_batch_count < 0:
                raise ValueError(
                    "VSSG frozen probe batch count must be non-negative")
        if discard_legacy_probation_window:
            self.window_camera_names.clear()
            self.window_snapshot_iter = None
        elif "window_camera_names" in driver_state:
            saved_names = driver_state["window_camera_names"]
            if not isinstance(saved_names, (list, tuple)) \
                    or not all(isinstance(name, str) for name in saved_names):
                raise TypeError(
                    "CSA driver window_camera_names must be a string list")
            if len(set(saved_names)) != len(saved_names):
                raise ValueError(
                    "CSA driver window_camera_names contains duplicates")
            self.window_camera_names = set(saved_names)
            if allocator.probe_ema == 0.0 \
                    and len(self.window_camera_names) != probe.new_views:
                raise ValueError(
                    "CSA saved probe-view identities do not match new_views")
        elif probe.views > 0.0:
            # Old checkpoints did not record which cameras contributed to a
            # partial probe window. Reusing that aggregate could put the same
            # view in W and a held-out gate after resume, so discard only the
            # partial window; model/optimizer/allocator history stays intact.
            print("[CSA] legacy checkpoint has an unidentified partial probe "
                  "window; resetting W to preserve held-out disjointness")
            probe.reset(current_points, window_seed=probe.window_seed)
        if not discard_legacy_probation_window \
                and "window_snapshot_iter" in driver_state:
            saved_snapshot_iter = driver_state["window_snapshot_iter"]
            self.window_snapshot_iter = (
                None if saved_snapshot_iter is None
                else int(saved_snapshot_iter))
        if "gate_seed" in driver_state:
            saved_seed = int(driver_state["gate_seed"])
            if self.is_probation and saved_seed != self.gate_seed:
                raise ValueError(
                    f"VSSG gate seed changed from {saved_seed} to {self.gate_seed}")
        if "growth_end_iter" in driver_state:
            saved_end = int(driver_state["growth_end_iter"])
            if self.is_probation and saved_end != self.growth_end_iter:
                raise ValueError(
                    f"VSSG growth end changed from {saved_end} to "
                    f"{self.growth_end_iter}")
        for name in (
                "gate_screen_names",
                "gate_refine_names",
                "gate_verify_names"):
            if name not in driver_state:
                continue
            names = driver_state[name]
            if not isinstance(names, (list, tuple)) \
                    or not all(isinstance(value, str) for value in names) \
                    or len(set(names)) != len(names):
                raise ValueError(f"VSSG {name} must be a unique string list")
            setattr(self, name, list(names))
        if self.is_probation:
            if format_version < 6:
                self.gate_screen_names = list(self.gate_refine_names)
            elif allocator.screen_views == 0:
                if self.gate_screen_names != self.gate_refine_names:
                    raise ValueError(
                        "legacy-alias S must exactly match G in a VSSG "
                        "checkpoint")
            else:
                names = (
                    self.gate_screen_names
                    + self.gate_refine_names
                    + self.gate_verify_names)
                populated = bool(names)
                if populated and (
                        len(self.gate_screen_names)
                        != allocator.screen_views
                        or len(self.gate_refine_names)
                        != allocator.refine_views
                        or len(self.gate_verify_names)
                        != allocator.verify_views
                        or len(set(names)) != len(names)):
                    raise ValueError(
                        "VSSG checkpoint S/G/V names have invalid sizes "
                        "or overlap")

    @torch.no_grad()
    def validate_active_trial_model(self, gaussians):
        """Bind restored driver state to the exact persisted dense model."""
        if not self.probation_active:
            return
        trial = self.allocator.trial
        if self.probation_protocol != "inplace_main_loss_lease":
            if not torch.equal(
                    gaussians.csa_levels, trial["base_levels"]):
                raise RuntimeError(
                    "restored private probation base levels do not match "
                    "the model")
            return
        if getattr(gaussians, "csa_storage", None) != "dense":
            raise RuntimeError(
                "restored in-place lease requires dense SH storage")
        if not torch.equal(
                gaussians.csa_levels, trial["provisional_levels"]):
            raise RuntimeError(
                "restored in-place lease levels do not match the model")
        for band in trial["bands"].unique().tolist():
            positions = (trial["bands"] == int(band)).nonzero(
                as_tuple=True)[0]
            owners = trial["owners"][positions]
            lo, hi = rest_coeff_count(
                int(band) - 1), rest_coeff_count(int(band))
            live = gaussians._features_rest[owners, lo:hi, :]
            mirror = trial["values"][positions, : hi - lo, :]
            if not torch.equal(live, mirror):
                raise RuntimeError(
                    "restored in-place lease coefficients do not match "
                    "the row-local checkpoint mirror")

    @staticmethod
    def _camera_name(camera):
        if getattr(camera, "image_name", None) is not None:
            return str(camera.image_name)
        if getattr(camera, "uid", None) is not None:
            return f"uid:{camera.uid}"
        return f"object:{id(camera)}"

    def _sample_views(self, scene, count, exclude_names=None):
        excluded = set(exclude_names or ())
        if self.view_queue_enabled:
            cams = self._queued_views(scene, count, excluded)
            gts = [
                c.original_image.to(self.allocator.device).clamp(0.0, 1.0)
                for c in cams
            ]
            return cams, gts
        cams = [
            camera for camera in scene.getTrainCameras()
            if self._camera_name(camera) not in excluded
        ]
        if len(cams) < count:
            raise RuntimeError(
                f"CSA needs {count} fresh cameras but only {len(cams)} remain "
                "after enforcing W/S/G/V disjointness")
        if self.view_sampling == "random":
            self.rng.shuffle(cams)
            cams = cams[:count]
        else:
            cams = self._structured_views(scene, cams, count, bool(excluded))
        gts = [
            c.original_image.to(self.allocator.device).clamp(0.0, 1.0)
            for c in cams
        ]
        return cams, gts

    def planned_events(self):
        """Iterations of the allocation events a fresh run schedules (state independent)."""
        end = int(getattr(self.opt, "csa_growth_end_iter", 0) or self.final_iteration)
        plan, it = [], self._next_frozen_probe_completion(max(0, self.start_iter - 1))
        while it < end:
            plan.append(it)
            it = self._next_frozen_probe_completion(it)
        return plan

    def build_view_queue(self, scene, events=None):
        """Draw the observations of every planned allocation event now (csa_view_queue).

        Runs once, before training: the events then read their W and their R, V from the
        queue and nothing is sampled or compared during training. The queue is a function of
        the training cameras and the options alone, so a resumed run rebuilds the same one.
        Returns the statistics of build_observation_queue, or None when the queue is off.
        """
        if not self.view_queue_enabled:
            return None
        if self._view_queue_inputs is None:
            cameras = list(scene.getTrainCameras())
            names = [self._camera_name(c) for c in cameras]
            if len(set(names)) != len(names):
                raise ValueError("training cameras must have distinct identities")
            times = [float(getattr(c, "time", 0.0)) for c in cameras]
            frame_of = {t: i for i, t in enumerate(sorted(set(times)))}
            self._view_queue_cameras = cameras
            self._view_queue_inputs = (
                torch.stack([c.camera_center.detach().float().cpu() for c in cameras]),
                [frame_of[t] for t in times])
        if events is None:
            events = len(self.planned_events())
        if self._view_queue is not None and len(self._view_queue) >= events:
            return None
        centers, frames = self._view_queue_inputs
        self._view_queue, stats = build_observation_queue(
            centers, frames, events,
            self.allocator.window_views,
            self.allocator.refine_views + self.allocator.verify_views,
            camera_gap=self.view_queue_camera_gap, frame_gap=self.view_queue_frame_gap)
        names = [self._camera_name(c) for c in self._view_queue_cameras]
        with open(os.path.join(self.model_path, "csa_view_queue.json"), "w",
                  encoding="utf-8") as handle:
            json.dump({
                "camera_gap": self.view_queue_camera_gap,
                "frame_gap": self.view_queue_frame_gap,
                **stats,
                "queue": [{"W": [names[i] for i in event["W"]],
                           "RV": [names[i] for i in event["RV"]],
                           "redrawn": event["redrawn"]} for event in self._view_queue],
            }, handle)
        return stats

    def _queued_views(self, scene, count, excluded):
        """The next draw from the observation queue: an event's W, then its R and V."""
        if self._view_queue is None:
            self.build_view_queue(scene)
        cameras = self._view_queue_cameras
        if not excluded and count == int(self.allocator.window_views):
            if self._view_queue_position >= len(self._view_queue):
                # More events than planned: the same generators, drawn further.
                self.build_view_queue(scene, events=2 * self._view_queue_position + 1)
            self._view_queue_event = self._view_queue_position
            self._view_queue_position += 1
            picks = self._view_queue[self._view_queue_event]["W"]
        else:
            event = None if self._view_queue_event is None \
                else self._view_queue[self._view_queue_event]
            if event is None or count != len(event["RV"]) or excluded != {
                    self._camera_name(cameras[i]) for i in event["W"]}:
                raise RuntimeError(
                    "csa_view_queue serves an event's W draw followed by its R, V draw")
            self._view_queue_event = None
            picks = event["RV"]
        return [cameras[i] for i in picks]

    def _observation_features(self, scene, cams):
        """(len(cams), 4) camera centre over the rig diameter, time over the sequence length."""
        if self._observation_features_by_name is None:
            everyone = scene.getTrainCameras()
            centers = torch.stack(
                [c.camera_center.detach().float().cpu() for c in everyone])
            times = torch.tensor([float(c.time) for c in everyone])
            rig = torch.unique(centers, dim=0)
            diameter = torch.cdist(rig, rig).max().clamp_min(1e-8)
            duration = (times.max() - times.min()).clamp_min(1e-8)
            features = torch.cat(
                [centers / diameter, (times / duration)[:, None]], dim=1)
            self._observation_features_by_name = {
                self._camera_name(c): f for c, f in zip(everyone, features)}
        return torch.stack([
            self._observation_features_by_name[self._camera_name(c)] for c in cams])

    def _structured_views(self, scene, cams, count, continuing):
        """Non-random draws of the observation-sampling control.

        near: the observations closest to one anchor in camera position and time, the
        redundancy worst case. diverse: farthest-point draws from a random pool. A later
        draw of the same event keeps the anchor, or treats the earlier picks as covered.
        """
        features = self._observation_features(scene, cams)
        if self.view_sampling == "near":
            if not continuing:
                self._near_anchor = features[self.rng.randrange(len(cams))]
            order = ((features - self._near_anchor) ** 2).sum(dim=1).argsort()
            return [cams[i] for i in order[:count].tolist()]
        pool = self.rng.sample(range(len(cams)), min(len(cams), 256))
        covered = self._covered if continuing and self._covered is not None \
            else features[pool[:1]]
        chosen = [] if continuing else [pool[0]]
        while len(chosen) < count:
            distance = torch.cdist(features[pool], covered).min(dim=1).values
            pick = pool[int(distance.argmax().item())]
            chosen.append(pick)
            covered = torch.cat([covered, features[pick:pick + 1]])
        self._covered = covered
        return [cams[i] for i in chosen]

    def _first_order_contribution(self, gaussians, updates, owners, cameras, gts):
        """Mean of <g_i(s), Delta_i> over the views, per owner; negative lowers the loss."""
        device = self.allocator.device
        index = torch.as_tensor(owners, dtype=torch.long, device=device)
        width = int(band_rows(int(updates[owners[0]][0])))
        delta = torch.stack([updates[i][1] for i in owners]).to(device)
        total = torch.zeros(index.numel(), device=device)
        for camera, gt in zip(cameras, gts):
            with torch.enable_grad():   # the allocation event runs under no_grad
                buffer, _ = self._probe_one_view(gaussians, camera, gt)
            total += (buffer[index, :width, :] * delta).flatten(1).sum(dim=1)
        return total / max(len(cameras), 1)

    def _proposal_diagnostics(self, gaussians, updates, coherence, check_cameras, check_gts):
        """Evaluate one fixed proposal on observations that take no part in the decision.

        D is drawn from training views outside W, R, V by a separate generator, so the
        W/R/V stream is the same with or without this hook; H is drawn from test frames and
        is only ever logged. Nothing here changes the model or the decision.
        """
        scene = self._event_scene
        pool = [c for c in scene.getTrainCameras()
                if self._camera_name(c) not in self._event_names]
        d_cams = self._diag_rng.sample(pool, self.diag_views)
        test = list(scene.getTestCameras())
        h_cams = self._diag_rng.sample(test, min(4, len(test)))

        def ground_truth(camera):
            return camera.original_image.to(self.allocator.device).clamp(0.0, 1.0)

        d_gts = [ground_truth(c) for c in d_cams]
        h_gts = [ground_truth(c) for c in h_cams]

        def change(actions, cams, gts):
            return joint_change(
                gaussians, cams, gts, self.pipe, self.background, actions, set(),
                use_trained_exp=self.train_test_exp, objective="train",
                lambda_dssim=self.allocator.lambda_dssim)

        owners = list(updates.keys())
        out = {"diag_views": len(d_cams), "diag_candidates": len(owners)}
        out["delta_d"], out["base_loss_d"] = change(updates, d_cams, d_gts)
        out["delta_h"], out["base_loss_h"] = change(updates, h_cams, h_gts)

        on_d = self._first_order_contribution(gaussians, updates, owners, d_cams, d_gts)
        on_checks = self._first_order_contribution(
            gaussians, updates, owners, check_cameras, check_gts)
        out["fo_d_sum"] = float(on_d.sum().item())
        out["fo_d_harmful_share"] = float((on_d > 0).float().mean().item())
        out["fo_d_harmful_sum"] = float(on_d.clamp_min(0.0).sum().item())
        out["fo_checks_harmful_share"] = float((on_checks > 0).float().mean().item())
        out["fo_agreement_of_sign"] = float(
            ((on_d > 0) == (on_checks > 0)).float().mean().item())

        # Removing the members the checks would call harmful, judged on D.
        keep = (on_checks <= 0).tolist()
        kept = {i: updates[i] for i, flag in zip(owners, keep) if flag}
        if kept and len(kept) < len(owners):
            out["delta_d_members_kept"], _ = change(kept, d_cams, d_gts)

        # Joint gain of equal-size agreement quartiles and of random quarters, on half of D.
        rho = coherence[torch.as_tensor(owners, device=coherence.device)]
        order = rho.argsort().tolist()
        quarter = max(len(order) // 4, 1)
        half_cams, half_gts = d_cams[: len(d_cams) // 2], d_gts[: len(d_gts) // 2]
        shuffled = list(order)
        self._diag_rng.shuffle(shuffled)
        rho_gain, rho_mean, random_gain = [], [], []
        for q in range(4):
            block = order[q * quarter: (q + 1) * quarter if q < 3 else None]
            subset = {owners[j]: updates[owners[j]] for j in block}
            rho_gain.append(float(change(subset, half_cams, half_gts)[0]))
            rho_mean.append(float(rho[torch.as_tensor(block, device=rho.device)].mean().item()))
            block = shuffled[q * quarter: (q + 1) * quarter if q < 3 else None]
            subset = {owners[j]: updates[owners[j]] for j in block}
            random_gain.append(float(change(subset, half_cams, half_gts)[0]))
        out["rho_quartile_delta"] = rho_gain
        out["rho_quartile_mean"] = rho_mean
        out["random_quarter_delta"] = random_gain
        out["delta_half_d"] = float(change(updates, half_cams, half_gts)[0])
        return out

    def _band_gate(self):
        """(N, rows, 1) binary band masks, straight-through to the logits while they train."""
        soft = torch.sigmoid(self.mask_logits)
        hard = (soft > 0.5).to(soft.dtype)
        gate = hard + soft - soft.detach() if self.mask_training else hard
        return gate[:, self.mask_row_band].unsqueeze(-1)

    def _mask_rows(self):
        hard = (self.mask_logits.detach() > 0.0).to(torch.float32)
        return float((hard * self.mask_band_rows).sum().item())

    @torch.no_grad()
    def _mask_step(self):
        """One Adam step on the logits: image gradient plus the row-weighted penalty."""
        grad = self.mask_logits.grad
        if grad is None:
            return
        soft = torch.sigmoid(self.mask_logits)
        grad.add_(self.mask_penalty * (self.mask_band_rows / self.mask_band_rows.sum())
                  * soft * (1.0 - soft))
        self.mask_optimizer.step()
        self.mask_optimizer.zero_grad(set_to_none=True)

    def _remap_mask(self, owners):
        new = self.mask_logits.detach()[owners].clone().requires_grad_(True)
        old_state = self.mask_optimizer.state.get(self.mask_logits, {})
        optimizer = torch.optim.Adam([new], lr=0.01)
        if old_state:
            optimizer.state[new] = {
                "step": old_state["step"],
                "exp_avg": old_state["exp_avg"][owners].clone(),
                "exp_avg_sq": old_state["exp_avg_sq"][owners].clone()}
        self.mask_logits, self.mask_optimizer = new, optimizer

    def _learned_mask_iteration(self, iteration, gaussians):
        """Open every band at the start of allocation, steer the penalty until growth ends,
        then freeze the binary masks; rows of closed bands stay at zero from there on."""
        if self.mask_logits is None:
            if int(iteration) < self.start_iter:
                return
            n = int(gaussians.get_xyz.shape[0])
            self.mask_logits = torch.full(
                (n, int(self.mask_band_rows.numel())), 2.0, device=gaussians.get_xyz.device,
                requires_grad=True)
            self.mask_optimizer = torch.optim.Adam([self.mask_logits], lr=0.01)
            self.mask_training = True
            gaussians.csa_commit_levels(
                torch.full_like(gaussians.csa_levels, int(self.allocator.max_band)), None)
            gaussians.band_gate = self._band_gate
            return
        target = self.row_curve[-1][1]
        if self.mask_training and int(iteration) % 50 == 0:
            rows = self._mask_rows()
            self.mask_penalty *= 1.2 if rows > target else 1.0 / 1.2
            self._write_trace({
                "iter": int(iteration), "growth_rule": self.growth_rule, "mask_rows": rows,
                "mask_target": target, "mask_penalty": self.mask_penalty})
        if self.mask_training and int(iteration) >= self.growth_end_iter:
            self.mask_training = False
        if not self.mask_training:
            with torch.no_grad():
                keep = (self.mask_logits > 0.0).to(gaussians._features_rest.dtype)
                gaussians._features_rest.data.mul_(keep[:, self.mask_row_band].unsqueeze(-1))
        if int(iteration) == self.final_iteration:
            hard = (self.mask_logits.detach() > 0.0).cpu().numpy()
            import numpy as np
            np.save(os.path.join(self.model_path, "band_mask.npy"), hard)

    @torch.no_grad()
    def accumulate_appearance_gradients(self, gaussians):
        """GauRep-style score: derivatives of the loss w.r.t. active SH coefficients."""
        if self.growth_rule == "learned_mask" and self.mask_training:
            self._mask_step()
            return
        if self.growth_rule != "gaurep":
            return
        dc = gaussians._features_dc.grad
        rest = gaussians._features_rest.grad
        if dc is None or rest is None:
            return
        if self._grad_dc is None or self._grad_dc.shape != dc.shape:
            self._grad_dc = torch.zeros_like(dc)
            self._grad_rest = torch.zeros_like(rest)
        self._grad_dc += dc
        self._grad_rest += rest

    def _row_target(self, iteration):
        target = 0
        for curve_iteration, rows in self.row_curve:
            if curve_iteration > int(iteration):
                break
            target = rows
        return target

    def _run_score_growth_event(self, iteration, scene, gaussians):
        """Score-ranked growth along a reference run's row curve, without verification.

        At each event of the method's schedule the highest-scoring Gaussians below the top
        level each gain one band, until the active rows reach the reference run's count at
        this iteration. New rows start at zero, as in the source rules.
        """
        self.allocator.sync_points(gaussians)
        self.allocator.epoch += 1
        levels = gaussians.csa_levels.long()
        n = int(levels.numel())
        device = levels.device
        if self.growth_rule == "gaurep":
            if self._grad_dc is None or int(self._grad_dc.shape[0]) != n:
                score = torch.zeros(n, device=device)
            else:
                score = (self._grad_dc.flatten(1).pow(2).sum(dim=1)
                         + self._grad_rest.flatten(1).pow(2).sum(dim=1)).sqrt()
            self._grad_dc = None
            self._grad_rest = None
        elif self.growth_rule == "efficientgs":
            self.allocator.residual_score = torch.zeros(n, device=device)
            cams, gts = self._sample_views(scene, int(self.allocator.window_views))
            for camera, gt in zip(cams, gts):
                self._accumulate_residual_score(gaussians, camera, gt)
            score = self.allocator.residual_score
        else:
            score = torch.rand(n, device=device, generator=self._score_rng)

        need = self._row_target(iteration) - int(rest_prefix_tensor(levels).sum().item())
        raised = 0
        new_levels = gaussians.csa_levels.clone()
        if need > 0:
            eligible = (levels < self.allocator.max_band).nonzero(as_tuple=True)[0]
            ranked = eligible[score[eligible].argsort(descending=True)]
            cost = band_rows_tensor(levels[ranked] + 1).cumsum(dim=0)
            chosen = ranked[cost <= need]
            raised = int(chosen.numel())
            if raised:
                new_levels[chosen] = (levels[chosen] + 1).to(new_levels.dtype)
                gaussians.csa_commit_levels(new_levels, None)
                self.allocator.last_promo_iter[chosen] = iteration
                self.allocator.version += 1
                self.allocator.stats["accepted"] += 1
                self.allocator.stats["promoted"] += raised
        self.next_frozen_probe_iter = self._next_frozen_probe_completion(iteration)
        summary = self.allocator._summary(
            iteration, "score-commit" if raised else "score-idle", None, new_levels,
            extra={"growth_rule": self.growth_rule, "rows_needed": int(need),
                   "promoted_now": raised})
        self._write_trace(summary)
        return summary

    def _write_trace(self, row):
        with open(self.trace_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(finite_json(row), allow_nan=False) + "\n")

    def _update_patience(self, summary):
        if self.patience <= 0:
            return
        committed = summary["outcome"] in (
            "commit", "probation-commit", "inplace-lease-commit")
        self.stale_events = 0 if committed else self.stale_events + 1
        if self.stale_events >= self.patience:
            self.stopped = True
            print(f"[CSA] patience reached ({self.patience} events without commit), "
                  f"growth stopped at iter {summary['iter']}")








    @torch.no_grad()
    def _gather_probe_grad(self, gaussians, grad):
        """Next-band autograd gradient, packed to the dynamic probe layout.

        Row block [rest_coeff_count(d), rest_coeff_count(d+1)) of the rest
        gradient is the exact counterfactual response of band d+1 for a point
        at level d (those rows are held at zero). `grad` is returned explicitly
        by torch.autograd.grad, never accumulated into an optimizer parameter's
        .grad field.
        """
        levels = gaussians.csa_levels.long()
        buf = self.allocator.probe.new_buffer()
        if grad is None:
            return buf
        if getattr(self.allocator, "band_units", "prefix") != "prefix":
            # Split arms: only the slot's unit, for Gaussians admissible to it.
            lo, hi = UNIT_RANGES[int(self.allocator.target_unit)]
            idx = self.allocator.admissible_now.nonzero(as_tuple=True)[0]
            buf[idx, : hi - lo, :] = grad[idx, lo:hi, :]
            return buf
        for d in range(0, self.allocator.max_band):
            idx = (levels == d).nonzero(as_tuple=True)[0]
            if idx.numel() == 0:
                continue
            lo, hi = rest_coeff_count(d), rest_coeff_count(d + 1)
            if hi > grad.shape[1]:
                break
            buf[idx, : hi - lo, :] = grad[idx, lo:hi, :]
        return buf

    @torch.no_grad()
    def _gather_packed_probe_grad(self, gaussians, grad):
        """Scatter an explicit CSR-probe gradient into the sized probe buffer.

        This mirrors GaussianModel.csa_probe_next_band_grad without relying on
        the transient probe leaf's .grad field. Keeping the gradient as an
        ordinary return value lets the complete probe pass stay isolated from
        every persistent optimizer parameter's pending gradients.
        """
        buf = self.allocator.probe.new_buffer()
        if grad is None:
            return buf
        dev = grad.device
        n = gaussians.csa_levels.shape[0]
        len_old = gaussians._csa_probe_len_old
        len_new = rest_prefix_tensor(gaussians._csa_probe_levels.long())
        n_new = len_new - len_old
        total = int(n_new.sum().item())
        if total == 0:
            return buf
        gaussian = torch.repeat_interleave(torch.arange(n, device=dev), n_new)
        block_start = torch.cumsum(n_new, dim=0) - n_new
        offset = torch.arange(total, device=dev) - block_start[gaussian]
        source = gaussians._csa_probe_row_ptr[:-1][gaussian] + len_old[gaussian] + offset
        buf[gaussian, offset, :] = grad[source]
        return buf

    def _probe_one_view(self, gaussians, camera, gt, objective=None):
        """Return one next-band response without touching persistent state."""
        import gaussian_renderer as _gr
        render = getattr(_gr, "flash4dgs_backbone_render", _gr.render)
        from gaussian_renderer import _use_packed_rasterizer
        from scene.band_agreement import image_objective

        if objective not in (None, "train"):
            raise RuntimeError(
                "CSA probes may differentiate only the unchanged 3DGS "
                "L1+DSSIM loss")

        # Packed mode has no stored inactive rows, so temporarily attach a
        # full-width dense rest (active from packed, next bands zero, grad-on)
        # whose .grad carries every candidate band's zero-point response.
        packed = getattr(gaussians, "csa_storage", "dense") == "packed"
        # With the mixed-order rasterizer the probe is the CSR buffer grown by
        # one band, which costs a few rows per Gaussian instead of a full dense
        # (N, rest_coeff_count(L), 3) leaf and its gradient.
        # Use the exact same dispatch predicate as render(); checking extension
        # availability alone can choose a CSR probe while separate_sh=False
        # sends the actual render down the dense fallback.
        packed_probe = packed and _use_packed_rasterizer(
            gaussians, override_color=None, separate_sh=SEPARATE_SH)
        probe_leaf = None
        saved_deg = gaussians.active_sh_degree
        saved_deg_t = getattr(gaussians, "active_sh_degree_t", 0)
        if packed_probe:
            probe_leaf = gaussians.csa_begin_probe_packed()
        elif packed:
            probe_leaf = gaussians.csa_begin_probe()
        else:
            # Dense probe: the next-band gradient lives in the inactive rows of
            # _features_rest, which only receive a gradient if the render
            # actually evaluates them. The main loss renders at levels.max() for
            # speed, so bump the degree to the storage maximum here so every
            # candidate next band is exposed; otherwise growth can never propose
            # a band above the current maximum level (degree 4/5 never appear).
            gaussians.active_sh_degree = gaussians.max_sh_degree
            if hasattr(gaussians, "max_sh_degree_t"):
                gaussians.active_sh_degree_t = gaussians.max_sh_degree_t
            probe_leaf = gaussians._features_rest
        try:
            pkg = render(camera, gaussians, self.pipe, self.background,
                         separate_sh=SEPARATE_SH,
                         use_trained_exp=self.train_test_exp,
                         csa_probe_next_band=True)
            image = pkg["render"]
            # Mirror the training loss masking (train.py) so the probe gradient
            # sees the same valid pixels the objective does.
            if getattr(camera, "alpha_mask", None) is not None:
                image = image * camera.alpha_mask.cuda()
            target = gt.to(device=image.device, dtype=image.dtype)
            loss = image_objective(
                image, target,
                objective="train",
                lambda_dssim=self.allocator.lambda_dssim)
            # autograd.grad returns only the counterfactual SH response and does
            # not write, add to, or clear any persistent parameter's .grad. This
            # matters under FastGS, whose strided main optimizer intentionally
            # carries normal-training gradients across iterations.
            grad = torch.autograd.grad(
                loss, probe_leaf, retain_graph=False, create_graph=False,
                allow_unused=True)[0]
            if packed_probe:
                buf = self._gather_packed_probe_grad(gaussians, grad)
            else:
                buf = self._gather_probe_grad(gaussians, grad)
        finally:
            if packed_probe:
                gaussians.csa_end_probe_packed()
            elif packed:
                gaussians.csa_end_probe()
            else:
                gaussians.active_sh_degree = saved_deg
                if hasattr(gaussians, "active_sh_degree_t"):
                    gaussians.active_sh_degree_t = saved_deg_t
        return buf, pkg["radii"] > 0



    @torch.no_grad()
    def _discard_frozen_probe_window(self):
        probe = self.allocator.probe
        probe.reset(
            probe.num_points, window_seed=probe.window_seed)
        if self.allocator.probe_aux is not None:
            probe_aux = self.allocator.probe_aux
            probe_aux.reset(
                probe_aux.num_points, window_seed=probe_aux.window_seed)
        self.window_camera_names.clear()
        self.window_snapshot_iter = None


    def align_fresh_start_after(self, iteration):
        """Align a new frozen driver branch to the last completed train step."""
        if self.allocator.epoch != 0 \
                or self.allocator.stats != {
                    "accepted": 0, "rejected": 0,
                    "promoted": 0, "demoted": 0} \
                or float(self.allocator.probe.views) != 0.0 \
                or int(self.allocator.probe.new_views) != 0 \
                or (
                    self.allocator.probe_aux is not None
                    and (
                        float(self.allocator.probe_aux.views) != 0.0
                        or int(self.allocator.probe_aux.new_views) != 0)):
            raise RuntimeError(
                "fresh-start alignment requires an unused CSA driver")
        self.next_frozen_probe_iter = self._next_frozen_probe_completion(
            int(iteration))

    def _accumulate_residual_score(self, gaussians, camera, gt):
        """Add one W view to q_i = |W|^-1 sum_s |Omega_s|^-1 sum_p w_ip |C_hat_p - C_p|_1
        (Eq. ablation-residual): the per-Gaussian accumulated blending weight of the
        per-pixel L1 residual, obtained as the gradient of the residual-weighted image
        with respect to a constant per-Gaussian colour (as in report_active_capacity.py)."""
        import gaussian_renderer as _gr
        render = getattr(_gr, "flash4dgs_backbone_render", _gr.render)
        with torch.no_grad():
            img = render(camera, gaussians, self.pipe, self.background,
                         use_trained_exp=self.train_test_exp)["render"]
            ref = gt[:3].to(img.device, img.dtype)
            m = (img[:3] - ref).abs().sum(0)
        n = int(gaussians.get_xyz.shape[0])
        colors = torch.ones((n, 3), device=img.device, requires_grad=True)
        tone = getattr(gaussians, "camera_tone", None)
        if tone is not None and getattr(camera, "tone_index", -1) >= 0:
            # --camera_tone (experimental): the render hook multiplies this weight image by the
            # camera's colour gain, and a .backward() through it would hand the gain a gradient
            # that the next CameraTone.step consumes. torch.autograd.grad writes no .grad except
            # into its result, and dividing the gain out again leaves the image the path below
            # differentiates. Without --camera_tone the path below runs exactly as before.
            with torch.enable_grad():
                out = render(camera, gaussians, self.pipe, self.background,
                             override_color=colors, use_trained_exp=self.train_test_exp)["render"]
                out = out / torch.exp(tone.gain[camera.tone_index].detach())[:, None, None]
                grad = torch.autograd.grad((out[:3] * m[None]).sum(), colors)[0]
            q = grad[:, 0].detach() / float(m.numel()) / float(self.allocator.window_views)
            self.allocator.residual_score.add_(q)
            return
        # Only `colors` may receive a gradient: the driver runs after optimizer.zero_grad,
        # so a stray .grad on any model parameter would leak into the next training step.
        params = [p for g in gaussians.optimizer.param_groups for p in g["params"]]
        flags = [p.requires_grad for p in params]
        for p in params:
            p.requires_grad_(False)
        try:
            with torch.enable_grad():
                out = render(camera, gaussians, self.pipe, self.background,
                             override_color=colors, use_trained_exp=self.train_test_exp)["render"]
                (out[:3] * m[None]).sum().backward()
        finally:
            for p, flag in zip(params, flags):
                p.requires_grad_(flag)
                p.grad = None
        q = colors.grad[:, 0].detach() / float(m.numel()) / float(self.allocator.window_views)
        self.allocator.residual_score.add_(q)

    def _run_frozen_allocation_event(self, iteration, scene, gaussians):
        """Collect W at one theta, then run one ordinary v4/exchange event."""
        if self.is_probation or self.probe_batch_mode != "frozen":
            raise RuntimeError(
                "frozen allocation event requires a non-probation "
                "frozen-batch driver")
        probe = self.allocator.probe
        probe_aux = self.allocator.probe_aux
        if float(probe.views) != 0.0 or int(probe.new_views) != 0 \
                or (
                    probe_aux is not None
                    and (
                        float(probe_aux.views) != 0.0
                        or int(probe_aux.new_views) != 0)) \
                or self.window_camera_names \
                or self.window_snapshot_iter is not None:
            raise RuntimeError(
                "frozen CSA allocation found a pre-existing partial W window")

        self.allocator.sync_points(gaussians)
        torch.cuda.synchronize()
        event_t0 = time.perf_counter()
        cams, gts = self._sample_views(
            scene, int(self.allocator.window_views))
        names = [self._camera_name(camera) for camera in cams]
        if len(set(names)) != len(names):
            raise RuntimeError(
                "frozen CSA W cameras must be pairwise distinct")
        if self.allocator.band_units != "prefix" \
                and self.allocator.begin_unit_slot(gaussians) == 0:
            # The slot is used up without a probe or checks; R/V are still
            # drawn so the W/R/V stream stays aligned across the three arms.
            event_cams, _ = self._sample_views(
                scene, self.allocator.refine_views + self.allocator.verify_views,
                exclude_names=set(names))
            self.allocator.epoch += 1
            self.allocator._screen_trace = {
                "target_unit": UNIT_NAMES[int(self.allocator.target_unit)]}
            summary = self.allocator._summary(
                iteration, "empty-slot", None, gaussians.csa_levels)
            self.next_frozen_probe_iter = (
                self._next_frozen_probe_completion(iteration))
            summary.update({
                **self._frozen_probe_trace(),
                **self._unit_trace(gaussians),
                "probe_camera_names": names,
                "gate_camera_names": [
                    self._camera_name(camera) for camera in event_cams],
                "event_seconds": time.perf_counter() - event_t0,
            })
            self._write_trace(summary)
            self._update_patience(summary)
            return summary

        probe.reset(
            probe.num_points, window_seed=probe.window_seed)
        if probe_aux is not None:
            probe_aux.reset(
                probe_aux.num_points, window_seed=probe_aux.window_seed)
        if self.allocator.selection == "residual":
            self.allocator.residual_score = torch.zeros(
                int(gaussians.get_xyz.shape[0]), device=gaussians.get_xyz.device)
        self.window_camera_names = set(names)
        self.window_snapshot_iter = int(iteration)
        try:
            psnr_positions, ssim_positions = (
                dual_probe_partition(len(cams))
                if self.allocator.probe_stat == "dual_cross"
                else ((), ()))
            psnr_position_set = set(psnr_positions)
            ssim_position_set = set(ssim_positions)
            psnr_names = []
            ssim_names = []
            for position, (camera, gt) in enumerate(zip(cams, gts)):
                split_objective = None
                probe_objective = None
                if self.allocator.probe_stat == "dual_cross":
                    if position in psnr_position_set:
                        split_objective = "log_mse"
                        probe_objective = "psnr"
                        psnr_names.append(names[position])
                    elif position in ssim_position_set:
                        split_objective = "dssim"
                        probe_objective = "ssim"
                        ssim_names.append(names[position])
                    else:
                        raise RuntimeError(
                            "dual-cross W partition does not cover a view")
                if split_objective is None:
                    buf, visibility = self._probe_one_view(
                        gaussians, camera, gt)
                else:
                    buf, visibility = self._probe_one_view(
                        gaussians, camera, gt,
                        objective=split_objective)
                self.allocator.accumulate_probe(
                    buf, visibility, objective=probe_objective)
                self.frozen_probe_render_count += 1
                if self.allocator.selection == "residual":
                    self._accumulate_residual_score(gaussians, camera, gt)
            accumulated_views = (
                int(probe.new_views)
                + (
                    int(probe_aux.new_views)
                    if probe_aux is not None else 0))
            if accumulated_views != int(self.allocator.window_views) \
                    or not self.allocator.window_ready():
                raise RuntimeError(
                    "frozen CSA batch did not produce exactly W views")
            self.frozen_probe_batch_count += 1
            torch.cuda.synchronize()
            probe_seconds = time.perf_counter() - event_t0

            need = (
                self.allocator.refine_views
                + self.allocator.verify_views)
            if need <= 0:
                raise RuntimeError(
                    "frozen CSA event requires at least one gate view")
            event_cams, event_gts = self._sample_views(
                scene, need, exclude_names=self.window_camera_names)
            event_names = [
                self._camera_name(camera) for camera in event_cams]
            if len(set(event_names)) != len(event_names) \
                    or set(event_names) & self.window_camera_names:
                raise RuntimeError(
                    "frozen CSA W/G/V camera sets are not disjoint")
            self._event_scene = scene
            self._event_names = set(names) | set(event_names)
            summary = self.allocator.allocation_event(
                iteration, gaussians, event_cams, event_gts,
                self.pipe, self.background,
                use_trained_exp=self.train_test_exp)
            self.next_frozen_probe_iter = (
                self._next_frozen_probe_completion(iteration))
            summary.update({
                **self._frozen_probe_trace(),
                "probe_camera_names": names,
                "probe_psnr_camera_names": psnr_names,
                "probe_ssim_camera_names": ssim_names,
                "gate_camera_names": event_names,
                "probe_seconds": probe_seconds,
                "event_seconds": time.perf_counter() - event_t0,
            })
            if getattr(self.allocator, "band_units", "prefix") != "prefix":
                summary.update(self._unit_trace(gaussians))
            self._write_trace(summary)
            self._update_patience(summary)
            return summary
        except Exception:
            if float(probe.views) != 0.0 \
                    or int(probe.new_views) != 0 \
                    or (
                        probe_aux is not None
                        and (
                            float(probe_aux.views) != 0.0
                            or int(probe_aux.new_views) != 0)):
                self._discard_frozen_probe_window()
            raise
        finally:
            self.window_camera_names.clear()
            self.window_snapshot_iter = None

    def on_iteration(self, iteration, scene, gaussians):
        if self.growth_rule == "learned_mask":
            self._learned_mask_iteration(iteration, gaussians)
            return
        if self.is_probation:
            if self.probation_active:
                if int(iteration) >= int(self.allocator.trial["deadline"]):
                    self._finish_probation(iteration, gaussians)
                return
            if self.stopped or int(iteration) >= self.growth_end_iter \
                    or int(iteration) < self.start_iter:
                return
            # O(1) on ordinary iterations. Once the amortized legacy cadence is
            # due, use FastGS's known schedule as a cheap filter and inspect the
            # actual gradients only on a boundary that should have cleared them.
            if not self._frozen_probe_retry_due(iteration):
                return
            if not self._optimizer_clear_boundary(gaussians, iteration):
                return
            if not self._probation_start_safe(iteration):
                return
            self._run_frozen_probe_batch(iteration, scene, gaussians)
            return

        if self.stopped or int(iteration) >= self.growth_end_iter \
                or iteration < self.start_iter \
                or (
                    self.probe_batch_mode == "streaming"
                    and iteration % self.probe_every != 0):
            return
        if self.probe_batch_mode == "frozen":
            if not self._frozen_probe_retry_due(iteration):
                return
            if self.growth_rule != "verified":
                self._run_score_growth_event(iteration, scene, gaussians)
                return
            self._run_frozen_allocation_event(
                iteration, scene, gaussians)
            return
        self.allocator.sync_points(gaussians)
        cams, gts = self._sample_views(
            scene, 1, exclude_names=self.window_camera_names)
        self.window_camera_names.add(self._camera_name(cams[0]))
        buf, visibility = self._probe_one_view(
            gaussians, cams[0], gts[0])
        self.allocator.accumulate_probe(buf, visibility)

        if self.allocator.window_ready():
            need = self.allocator.refine_views + self.allocator.verify_views
            cams, gts = self._sample_views(
                scene, need, exclude_names=self.window_camera_names)
            event_names = [self._camera_name(camera) for camera in cams]
            if len(set(event_names)) != len(event_names) \
                    or set(event_names) & self.window_camera_names:
                raise RuntimeError("CSA W/R/V camera sets are not disjoint")
            summary = self.allocator.allocation_event(
                iteration, gaussians, cams, gts, self.pipe, self.background,
                use_trained_exp=self.train_test_exp)
            self._write_trace(summary)
            self.window_camera_names.clear()
            self._update_patience(summary)

    @torch.no_grad()
    def _apply_topology_provenance(self, owner_index, gaussians,
                                   enforce_budget=True):
        """Remap row-owned allocator state from explicit owner provenance.

        ``owner_index[j]`` is the pre-event Gaussian row that owns post-event
        row ``j``.  Repeated indices are clone/split children.  Probe statistics
        are deliberately reset after a real topology change: even when a child
        inherits its parent's SH degree, its new position/scale/occlusion makes
        the parent's counterfactual render gradient stale.
        """
        allocator = self.allocator
        if allocator.probation_active:
            raise RuntimeError(
                "Gaussian topology changed during an active VSSG probation; "
                "trial scheduling must not cross densification/prune boundaries")
        old_count = int(allocator.last_promo_iter.shape[0])
        if int(allocator.probe.num_points) != old_count:
            raise RuntimeError(
                "CSA cooldown and probe state disagree before topology remap")
        if allocator.probe_aux is not None \
                and int(allocator.probe_aux.num_points) != old_count:
            raise RuntimeError(
                "CSA auxiliary probe disagrees before topology remap")
        new_count = int(gaussians.get_xyz.shape[0])
        owners = torch.as_tensor(
            owner_index, dtype=torch.long,
            device=allocator.last_promo_iter.device)
        if owners.ndim != 1 or int(owners.numel()) != new_count:
            raise ValueError(
                f"topology owner map has {owners.numel()} rows, "
                f"model has {new_count}")
        if self.mask_logits is not None:
            self._remap_mask(owners)
        if owners.numel() > 0:
            if old_count == 0 or int(owners.min().item()) < 0 \
                    or int(owners.max().item()) >= old_count:
                raise ValueError(
                    f"topology owner map indexes outside [0, {old_count})")

        # Always remap/reset, including a numerically identity owner tensor.
        # A tail split followed by pruning one child can replace a Gaussian
        # while producing owner_index == arange(N); owner identity alone cannot
        # prove that the row object and its counterfactual response survived.
        # owners is int64 (forced by as_tensor above) and advanced indexing
        # with it never returns a view, so these gathers already own their
        # storage.
        allocator.last_promo_iter = allocator.last_promo_iter[owners]
        if allocator.mode == "probation":
            allocator.next_eligible_iter = allocator.next_eligible_iter[owners]
            allocator.last_trial_iter = allocator.last_trial_iter[owners]
        allocator.version += 1
        # V4 is explicitly unconstrained.  Its budget object is retained only
        # as a diagnostic denominator, so keep a fractional diagnostic aligned
        # with the current topology instead of the tiny pre-densification
        # scaffold on which the driver happened to be constructed.
        if allocator.mode in ("v4", "probation") \
                and allocator.budget_scalars <= 0:
            allocator.budget = CoefficientBudget.from_fraction(
                new_count, allocator.max_band, allocator.budget_fraction)
        allocator.probe.reset(
            new_count, window_seed=allocator.version)
        if allocator.probe_aux is not None:
            allocator.probe_aux.reset(
                new_count, window_seed=allocator.version)
        # Camera identities describe the just-discarded probe aggregate.  They
        # are row-independent but belong to the same logical W window, so a
        # topology reset must clear both or a checkpoint can contain
        # new_views=0 with stale names and fail strict resume validation.
        self.window_camera_names.clear()
        self.window_snapshot_iter = None
        allocator.sync_points(gaussians, enforce_budget=enforce_budget)

    def after_densification(self, iteration, gaussians, owner_index):
        # Capacity-neutral topology keeps C(d) <= B_app by construction; this
        # is an invariant check, not a repair. Warm-start deliberately carries
        # full uniform SH before the rank-cut, so exchange-mode budget
        # enforcement begins only at allocator hand-off.
        self._apply_topology_provenance(
            owner_index, gaussians,
            enforce_budget=iteration >= self.start_iter)

    @torch.no_grad()
    def after_pruning(self, keep_mask, gaussians):
        """Remap allocator state after an order-preserving point prune.

        A prune keeps an arbitrary subset of the old Gaussian rows. Merely
        noticing the new point count in sync_points() would copy a prefix of
        last_promo_iter and attach promotion ages to the wrong survivors.
        Apply the exact keep mask while the old row correspondence is known.
        Discard the probe window because the topology callback is also the
        synchronization boundary for row-indexed statistics.
        """
        keep = torch.as_tensor(
            keep_mask, dtype=torch.bool, device=self.allocator.last_promo_iter.device)
        old_count = int(self.allocator.last_promo_iter.shape[0])
        if keep.ndim != 1 or int(keep.numel()) != old_count:
            raise ValueError(
                f"prune keep_mask has {keep.numel()} rows, expected {old_count}")
        new_count = int(keep.sum().item())
        gaussian_count = int(gaussians.get_xyz.shape[0])
        if new_count != gaussian_count:
            raise ValueError(
                f"prune keep_mask retains {new_count} rows, model has {gaussian_count}")
        owner_index = keep.nonzero(as_tuple=True)[0]
        self._apply_topology_provenance(
            owner_index, gaussians,
            enforce_budget=self.allocator.mode == "exchange")


def _self_check():
    # Selector: budget, margin, owner disjointness, round limit.
    promos = [(1, 1, 0.9), (2, 1, 0.5), (3, 2, 0.4)]
    demos = [(4, 1, -0.1), (5, 1, 0.05), (6, 2, 0.3)]
    # c_1 = 9, c_2 = 15.
    acc_p, acc_d = greedy_exchange(promos, demos, free_scalars=9, margin=0.0,
                                   round_limit=100)
    owners_p = [t[0] for t in acc_p]
    owners_d = [t[0] for t in acc_d]
    assert 4 in owners_d, "non-positive demotion must be admitted"
    assert 1 in owners_p, "free+released capacity admits the best promotion"
    # owner-disjoint and no double-use
    assert len(set(owners_p + owners_d)) == len(owners_p + owners_d)
    # Funding must respect the margin: gain 0.5 vs damage 0.05 passes,
    # but a gain of 0.04 would not fund via the 0.05-damage demotion.
    acc_p2, _ = greedy_exchange([(7, 1, 0.04)], [(8, 1, 0.05)], 0, 0.0, 100)
    assert not acc_p2, "margin rule must reject unprofitable funded promotion"
    # Round limit.
    acc_p3, acc_d3 = greedy_exchange(promos, demos, 100, 0.0, round_limit=1)
    assert len(acc_p3) + len(acc_d3) <= 1
    # Capacity accounting.
    lv = torch.tensor([0, 1, 2, 3], dtype=torch.uint8)
    assert active_scalars(lv) == 0 + 9 + 24 + 45
    b = CoefficientBudget(3, 50)
    assert b.observe(lv) == 28 and b.max_violation == 28
    # Prefix-constrained greedy init: budget 33 admits p0 band1 (100/9),
    # p2 band1 (30/9), then p0 band2 (50/15); p2 band2 no longer fits.
    e = torch.tensor([[100.0, 50.0, 10.0],
                      [0.0, 0.0, 0.0],
                      [30.0, 0.1, 0.05]])
    lv2 = prefix_greedy_allocation(e, budget_scalars=33, max_band=3)
    assert lv2.tolist() == [2, 0, 1], lv2.tolist()
    assert active_scalars(lv2) == 33

    # Linearized promotion gain: U+ = -<gbar, clip_r(-eta*gbar)>, i.e.
    # eta*||g||^2 unclipped and r*||g|| clipped.
    from scene.band_agreement import virtual_promotion_updates
    gbar = torch.zeros(2, 13, 3)
    gbar[0, :3, :] = 0.01         # band 1 (width 3), small -> unclipped
    gbar[1, :3, :] = 10.0         # band 1, large -> clipped
    eta, r = 2.0, 0.5
    upd = virtual_promotion_updates(gbar, [0, 1], {0: 1, 1: 1}, eta, r)
    gains = linear_promo_gain(gbar, upd)
    n0 = gbar[0, :3, :].norm().item()
    n1 = gbar[1, :3, :].norm().item()
    assert eta * n0 <= r, "case 0 should be unclipped"
    assert abs(gains[0] - eta * n0 ** 2) < 1e-5, (gains[0], eta * n0 ** 2)
    assert eta * n1 > r, "case 1 should be clipped"
    assert abs(gains[1] - r * n1) < 1e-3, (gains[1], r * n1)
    assert gains[0] > 0 and gains[1] > 0, "gain must be a loss decrease"
    print("appearance_allocator self-check OK")


CsaAllocator = VerifiedAppearanceAllocator
CsaTrainingDriver = AppearanceGrowthDriver


if __name__ == "__main__":
    _self_check()
