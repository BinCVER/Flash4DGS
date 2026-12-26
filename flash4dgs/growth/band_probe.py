#
# PackSH Phase A: streaming promotion screen (method_v3.tex, Sec. "Streaming
# Promotion Screen").
#
# Per probe view the CUDA backward writes the counterfactual next-band
# gradient g^(v) into a (P, W, 3) buffer, where W is wide enough for the
# largest candidate band (zero for invisible gaussians and
# for levels at/above the probe cap).  This module accumulates
#   - the exact window sum  sum_t g^(v_t)          (for gbar and refinement),
#   - the cross-view pair sum sum_{s<t} <g^(v_s),g^(v_t)>,
#   - the per-point self energy sum_t ||g^(v_t)||^2,
#   - the exact fresh-row Adam direction sum sum_t d^(v_t),
#   - the ordered cross-view Adam transfer
#         sum_{s<t} (<g_s,d_t> + <g_t,d_s>),
#   - the Adam direction energy sum_t ||d^(v_t)||^2,
#   - K Rademacher sketch accumulators z_{i,k},     (screening),
#   - visibility counts                             (eligibility only).
# Here d(g) = g / (|g| + eps) is the exact first-step Adam direction for a
# newly activated row whose first and second moments both start at zero.
# The window average divides by T, the number of sampled views, never by the
# visibility count (Eq. global-window).  Sketch signs are regenerated from a
# stateless seed each call, so they are fixed within a window and cost no
# persistent memory.
#

import torch

# Historical degree-5/6 checkpoints used a 13-row probe buffer.  Keep that
# minimum so those checkpoints remain shape-compatible, while allowing higher
# bands to request their actual 2L+1 width (15 for SH7, 17 for SH8).
LEGACY_PROBE_BAND_WIDTH = 13


def probe_band_width(max_band):
    max_band = int(max_band)
    if max_band < 0:
        raise ValueError("probe max_band must be non-negative")
    # Under an active band chain (4DSH), the widest single band is a whole
    # temporal block (16 rows), not 2L+1.
    from flash4dgs.model.fourdsh import band_chain, band_rows
    if band_chain() is not None:
        widest = max(band_rows(l) for l in range(1, max_band + 1))
        return max(LEGACY_PROBE_BAND_WIDTH, widest)
    return max(LEGACY_PROBE_BAND_WIDTH, 2 * max_band + 1)


class ZeroPointBandProbe:
    def __init__(self, num_points, num_sketches=4, device="cuda", window_seed=0,
                 max_band=6, adam_eps=1e-15):
        self.device = torch.device(device)
        self.num_sketches = int(num_sketches)
        if self.num_sketches < 0:
            raise ValueError("num_sketches must be non-negative")
        self.window_seed = int(window_seed)
        self.max_band = int(max_band)
        self.band_width = probe_band_width(self.max_band)
        self.probe_scalars = self.band_width * 3
        self.adam_eps = float(adam_eps)
        if not torch.isfinite(torch.tensor(self.adam_eps)) \
                or self.adam_eps <= 0.0:
            raise ValueError("Adam epsilon must be finite and positive")
        self.reset(num_points)

    def reset(self, num_points, window_seed=None):
        """Start a new probe window (e.g. after any commit)."""
        p = int(num_points)
        if window_seed is not None:
            self.window_seed = int(window_seed)
        self.num_points = p
        # `views` is the effective sample weight used to average the window; it
        # becomes fractional once the window is carried forward with decay.
        # `new_views` counts probe renders since the last event and drives the
        # event cadence, so decaying the window does not change how often events
        # fire.
        self.views = 0.0
        self.new_views = 0
        # Row storage materializes on the first accumulate() of the window.
        # Between windows -- which includes every densification and ordinary
        # training iteration under the frozen-batch driver -- the probe holds
        # zero-row placeholders instead of ~0.4KB/Gaussian of dead weight.
        self._alloc_rows(0)
        # The simple T(T-1) denominator below assumes an unweighted window.
        # Positive EMA decay creates a weighted window, so expose that the
        # cross-view statistic is no longer interpretable by that formula.
        self.cross_valid = True

    def _alloc_rows(self, p):
        self.grad_sum = torch.zeros((p, self.band_width, 3), device=self.device)
        self.cross_inner_sum = torch.zeros((p,), device=self.device)
        self.self_energy_sum = torch.zeros((p,), device=self.device)
        self.adam_direction_sum = torch.zeros(
            (p, self.band_width, 3), device=self.device)
        self.adam_ordered_cross_sum = torch.zeros((p,), device=self.device)
        self.adam_direction_energy_sum = torch.zeros(
            (p,), device=self.device)
        self.sketch_sum = torch.zeros((p, self.num_sketches), device=self.device)
        self.visible_views = torch.zeros((p,), device=self.device)

    def _ensure_rows(self):
        if self.grad_sum.shape[0] != self.num_points:
            self._alloc_rows(self.num_points)

    def new_buffer(self):
        """Zeroed probe target to pass as probe_out for one backward pass."""
        return torch.zeros((self.num_points, self.band_width, 3), device=self.device)

    def _signs(self):
        # Stateless within-window Rademacher signs xi_{i,l,k}: regenerated
        # deterministically from the window seed instead of being stored.
        gen = torch.Generator(device=self.device)
        gen.manual_seed(self.window_seed)
        bits = torch.randint(
            0, 2, (self.num_points, self.num_sketches, self.probe_scalars),
            generator=gen, device=self.device, dtype=torch.int8,
        )
        return bits.float().mul_(2.0).sub_(1.0)

    @torch.no_grad()
    def accumulate(self, probe_grad, visibility):
        """Fold one view's probe gradient into the window.

        probe_grad: (P, band_width, 3) from the render backward.
        visibility: (P,) bool — eligibility statistic only.
        """
        self._ensure_rows()
        expected = (self.num_points, self.band_width, 3)
        if tuple(probe_grad.shape) != expected:
            raise ValueError(
                f"probe gradient has shape {tuple(probe_grad.shape)}, "
                f"expected {expected}")
        if tuple(visibility.shape) != (self.num_points,):
            raise ValueError(
                f"probe visibility has shape {tuple(visibility.shape)}, "
                f"expected {(self.num_points,)}")
        # A point absent from a view contributes a literal zero to that view,
        # while the denominator still counts the whole probe window. Mask
        # explicitly instead of relying on every renderer to clear its buffer.
        visible = visibility.to(
            device=self.device, dtype=torch.bool).reshape(
                self.num_points, 1, 1)
        visibility_weight = visible.to(dtype=self.grad_sum.dtype)
        # Multiplication is not a valid zero-fill for non-finite garbage:
        # NaN * 0 remains NaN. `where` makes an invisible Gaussian a literal
        # zero sample, as required by the global-window U-statistic.
        view_grad = torch.where(
            visible,
            probe_grad.to(
                device=self.device, dtype=self.grad_sum.dtype),
            torch.zeros((), device=self.device, dtype=self.grad_sum.dtype))
        self.views += 1
        self.new_views += 1
        flat = view_grad.reshape(self.num_points, self.probe_scalars)
        # For a fresh Adam row, bias correction cancels both beta factors on
        # the first step:
        #   m_hat = g, v_hat = g^2, d = m_hat / (sqrt(v_hat) + eps).
        # Spell out the zero case so d(0)=0 is explicit.
        direction = torch.where(
            view_grad != 0.0,
            view_grad / (view_grad.abs() + self.adam_eps),
            torch.zeros((), device=self.device, dtype=self.grad_sum.dtype))
        direction_flat = direction.reshape(
            self.num_points, self.probe_scalars)
        # Add both ordered pairs ending at this view before folding the current
        # endpoints into their running sums:
        #   <sum_{s<t} g_s, d_t> + <sum_{s<t} d_s, g_t>
        # = sum_{s<t} (<g_s,d_t> + <g_t,d_s>).
        self.adam_ordered_cross_sum += (
            self.grad_sum * direction
            + self.adam_direction_sum * view_grad).reshape(
                self.num_points, self.probe_scalars).sum(dim=1)
        # Add all pairs ending at this view before folding the current view
        # into grad_sum:
        #   <sum_{s<t} g_s, g_t> = sum_{s<t} <g_s, g_t>.
        self.cross_inner_sum += (
            self.grad_sum * view_grad).reshape(
                self.num_points, self.probe_scalars).sum(dim=1)
        self.self_energy_sum += flat.square().sum(dim=1)
        self.adam_direction_energy_sum += direction_flat.square().sum(dim=1)
        self.grad_sum += view_grad
        self.adam_direction_sum += direction
        if self.num_sketches > 0:
            signs = self._signs()
            # z_{i,k} accumulates xi^T g for this view.  Exact-screening and
            # probation runs set K=0 and must not materialize the otherwise
            # unused O(P * band_width) Rademacher tensor.
            self.sketch_sum += torch.einsum("ps,pks->pk", flat, signs)
        self.visible_views += visibility_weight.reshape(self.num_points)

    @torch.no_grad()
    def decay_window(self, beta, reset_rows=None):
        """Carry the window across an event with exponential decay.

        The default protocol clears the window after every event, so each
        screening decision rests on only `window_views` probe renders. Decaying
        instead keeps the accumulated response, raising the effective sample
        size to about window_views/(1-beta) at no extra rendering cost, at the
        price of some staleness as the scene keeps training. beta=0 reproduces
        the clear-every-event behaviour exactly.

        reset_rows: Gaussians whose degree just changed. Their stored response
        refers to a band that is now active, so it no longer describes the next
        band and must be dropped even though everyone else's is still valid.
        """
        beta = float(beta)
        self._ensure_rows()
        self.grad_sum *= beta
        self.adam_direction_sum *= beta
        # Quadratic statistics receive one decay factor for each gradient
        # endpoint.
        self.cross_inner_sum *= beta * beta
        self.self_energy_sum *= beta * beta
        self.adam_ordered_cross_sum *= beta * beta
        self.adam_direction_energy_sum *= beta * beta
        self.sketch_sum *= beta
        self.visible_views *= beta
        self.views *= beta
        self.new_views = 0
        if beta == 0.0:
            # A complete clear starts a fresh, unweighted window.
            self.cross_valid = True
        else:
            # Weighted views need a different pair-normalizer; callers must
            # not silently interpret cross_sq as the equal-weight estimate.
            self.cross_valid = False
        if reset_rows is not None and len(reset_rows) > 0:
            idx = torch.as_tensor(list(reset_rows), dtype=torch.long, device=self.device)
            self.grad_sum[idx] = 0.0
            self.cross_inner_sum[idx] = 0.0
            self.self_energy_sum[idx] = 0.0
            self.adam_direction_sum[idx] = 0.0
            self.adam_ordered_cross_sum[idx] = 0.0
            self.adam_direction_energy_sum[idx] = 0.0
            self.sketch_sum[idx] = 0.0
            self.visible_views[idx] = 0.0

    @torch.no_grad()
    def window_stats(self, min_views=1):
        """Return per-point window statistics.

        exact_sq:  ||gbar_i||^2 from the exact window average (P,)
        cross_sq:  mean_{s<t} <g_i^(s), g_i^(t)> over all window pairs (P,)
        self_energy_sum: sum_t ||g_i^(t)||^2 (P,)
        normalized_coherence:
                   2 sum_{s<t}<g_i^(s),g_i^(t)> /
                   ((m_i-1) sum_t||g_i^(t)||^2), where m_i is the per-point
                   visible-view count; zero when m_i < 2 or the denominator is
                   zero
        adam_cross:
                   mean_{s != t} <g_i^(s), d_i^(t)>, where
                   d(g) = g / (|g| + adam_eps) is the exact first-step
                   fresh-row Adam direction
        adam_normalized_coherence:
                   ordered Adam cross sum /
                   ((T-1) sqrt(sum_t||g_t||^2 sum_t||d_t||^2)); zero when
                   the denominator is zero or non-finite
        adam_direction_energy_sum:
                   sum_t ||d_i^(t)||^2
        adam_cross_valid:
                   false after positive EMA decay, whose weighted samples
                   require a different ordered-pair normalizer
        cross_valid: false after positive EMA decay, whose weighted samples
                     require a different denominator
        sketch_sq: tilde q_i = mean_k (z_{i,k}/T)^2, E[sketch_sq] = exact_sq (P,)
        eligible:  visible in >= min_views probe views (P,) bool
        gbar:      (P, band_width, 3) exact window-averaged gradient
        """
        self._ensure_rows()
        t = max(self.views, 1)
        gbar = self.grad_sum / float(t)
        exact_sq = gbar.reshape(self.num_points, self.probe_scalars).pow(2).sum(dim=1)
        if self.views < 2:
            cross_sq = torch.zeros_like(self.cross_inner_sum)
            adam_ordered_cross = torch.zeros_like(
                self.adam_ordered_cross_sum)
        else:
            cross_sq = (
                2.0 * self.cross_inner_sum
                / (float(self.views) * (float(self.views) - 1.0))
            )
            adam_ordered_cross = (
                self.adam_ordered_cross_sum
                / (float(self.views) * (float(self.views) - 1.0))
            )
        coherence_denominator = (
            (self.visible_views - 1.0) * self.self_energy_sum)
        coherence_numerator = 2.0 * self.cross_inner_sum
        normalized_coherence = torch.zeros_like(self.cross_inner_sum)
        coherence_valid = (
            (self.visible_views >= 2.0)
            & torch.isfinite(coherence_numerator)
            & torch.isfinite(coherence_denominator)
            & (coherence_denominator != 0.0)
        )
        normalized_coherence[coherence_valid] = (
            coherence_numerator[coherence_valid]
            / coherence_denominator[coherence_valid])
        adam_coherence_denominator = (
            max(float(self.views) - 1.0, 0.0)
            * torch.sqrt(
                self.self_energy_sum
                * self.adam_direction_energy_sum))
        adam_normalized_coherence = torch.zeros_like(
            self.adam_ordered_cross_sum)
        adam_coherence_valid = (
            torch.isfinite(self.adam_ordered_cross_sum)
            & torch.isfinite(adam_coherence_denominator)
            & (adam_coherence_denominator > 0.0)
        )
        adam_normalized_coherence[adam_coherence_valid] = (
            self.adam_ordered_cross_sum[adam_coherence_valid]
            / adam_coherence_denominator[adam_coherence_valid])
        if self.num_sketches > 0:
            sketch_sq = (self.sketch_sum / float(t)).pow(2).mean(dim=1)
        else:
            # Callers with sketches disabled select exact_sq.  Returning the
            # exact statistic as the fallback keeps diagnostics finite without
            # doing any sketch work.
            sketch_sq = exact_sq
        eligible = self.visible_views >= float(min_views)
        return {
            "views": self.views,
            "gbar": gbar,
            "exact_sq": exact_sq,
            "cross_sq": cross_sq,
            "self_energy_sum": self.self_energy_sum,
            "normalized_coherence": normalized_coherence,
            "adam_direction_sum": self.adam_direction_sum,
            "adam_cross": adam_ordered_cross,
            "adam_ordered_cross_sum": self.adam_ordered_cross_sum,
            "adam_direction_energy_sum": self.adam_direction_energy_sum,
            "adam_normalized_coherence": adam_normalized_coherence,
            "adam_cross_valid": bool(self.cross_valid),
            "cross_valid": bool(self.cross_valid),
            "sketch_sq": sketch_sq,
            "eligible": eligible,
        }


def _self_check():
    # Sketch estimator is exactly unbiased over the sign distribution; with a
    # fixed seed we only check consistency + the identity on a crafted case.
    torch.manual_seed(0)
    if not torch.cuda.is_available():
        print("band_probe self-check skipped (no CUDA)")
        return
    p = 512
    probe = ZeroPointBandProbe(p, num_sketches=64, window_seed=123)
    g = torch.randn((p, probe.band_width, 3), device="cuda")
    vis = torch.ones((p,), dtype=torch.bool, device="cuda")
    # Two identical views: gbar == g exactly.
    probe.accumulate(g, vis)
    probe.accumulate(g, vis)
    stats = probe.window_stats(min_views=2)
    assert stats["views"] == 2
    assert torch.allclose(stats["gbar"], g, atol=1e-6)
    exact = stats["exact_sq"]
    sketch = stats["sketch_sq"]
    # Unbiasedness: with K=64 the relative error of the mean over points
    # should be small.
    ratio = (sketch.mean() / exact.mean()).item()
    assert 0.85 < ratio < 1.15, f"sketch estimator biased: ratio={ratio}"
    assert bool(stats["eligible"].all())

    # Carrying the window with decay must leave gbar a correct exponentially
    # weighted average, and must not disturb the event cadence.
    probe2 = ZeroPointBandProbe(p, num_sketches=4, window_seed=1)
    g1 = torch.randn((p, probe2.band_width, 3), device="cuda")
    g2 = torch.randn((p, probe2.band_width, 3), device="cuda")
    probe2.accumulate(g1, vis)
    probe2.decay_window(0.5)
    assert probe2.new_views == 0, "decay must restart the cadence counter"
    assert abs(probe2.views - 0.5) < 1e-6, probe2.views
    probe2.accumulate(g2, vis)
    assert probe2.new_views == 1 and abs(probe2.views - 1.5) < 1e-6
    want = (0.5 * g1 + g2) / 1.5
    got = probe2.window_stats(min_views=0)["gbar"]
    err = (want - got).abs().max().item()
    assert err < 1e-5, f"decayed window is not the weighted average: {err}"

    # A promoted Gaussian's stored response must be dropped, others kept.
    probe2.decay_window(0.5, reset_rows=[0])
    assert probe2.grad_sum[0].abs().max().item() == 0.0, "reset_rows must clear"
    assert probe2.grad_sum[1].abs().max().item() > 0.0, "others must survive"
    # beta = 0 must reproduce clearing exactly
    probe2.decay_window(0.0)
    assert probe2.views == 0.0 and probe2.grad_sum.abs().max().item() == 0.0
    # SH8's next-band block has 17 rows and must not be clipped to the legacy
    # 13-row layout.
    probe8 = ZeroPointBandProbe(2, num_sketches=1, max_band=8)
    assert probe8.band_width == 17
    assert probe8.new_buffer().shape == (2, 17, 3)
    print(f"band_probe self-check OK (sketch/exact mean ratio {ratio:.3f}, "
          f"decay weighted-average err {err:.1e})")


if __name__ == "__main__":
    _self_check()

PackShProbe = ZeroPointBandProbe
