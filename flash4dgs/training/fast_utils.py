"""Multi-view consistency scoring for FastGS densification and final pruning."""

import random

import torch

from flash4dgs.rendering.renderer import render_fastgs
from flash4dgs.data.cameras import load_gt
from flash4dgs.utils.loss_utils import l1_loss, ssim

try:
    from fused_ssim import fused_ssim as _fused_ssim
except Exception:
    _fused_ssim = None


def sampling_cameras(viewpoint_stack, num_cams=10):
    """Return up to num_cams cameras drawn without replacement from a copy of viewpoint_stack."""
    pool = list(viewpoint_stack)
    count = min(int(num_cams), len(pool))
    if count <= 0:
        return []
    return random.sample(pool, count)


def _photometric_loss(rendered, target, camera):
    alpha_mask = getattr(camera, "alpha_mask", None)
    masked = (
        rendered * alpha_mask.to(device=rendered.device, dtype=rendered.dtype)
        if alpha_mask is not None
        else rendered
    )
    if _fused_ssim is not None and masked.is_cuda:
        ssim_val = _fused_ssim(masked.unsqueeze(0), target.unsqueeze(0))
    else:
        ssim_val = ssim(masked, target)
    return 0.8 * l1_loss(masked, target) + 0.2 * (1.0 - ssim_val)


def _high_error_mask(rendered, target, threshold):
    pixel_err = (rendered - target).abs().mean(dim=0)
    err_min = pixel_err.min()
    err_span = (pixel_err.max() - err_min).clamp_min(1e-12)
    err_norm = (pixel_err - err_min) / err_span
    return (err_norm > threshold).to(torch.int32)


@torch.no_grad()
def compute_gaussian_score_fastgs(camlist, gaussians, pipe, bg, args, DENSIFY=False):
    """Score per-Gaussian multi-view consistency across camlist.

    Returns (importance_score, pruning_score), where importance_score is None
    unless DENSIFY is True.
    """
    cameras = list(camlist)
    if not cameras:
        raise ValueError("camlist must contain at least one camera")
    threshold = float(args.loss_thresh)
    count_sum = None
    weighted_sum = None

    for camera in cameras:
        image = render_fastgs(camera, gaussians, pipe, bg)["render"]
        target = load_gt(camera, device=image.device)
        photo_loss = _photometric_loss(image, target, camera)
        metric_map = _high_error_mask(image, target, threshold)
        counts = render_fastgs(
            camera, gaussians, pipe, bg, get_flag=True, metric_map=metric_map
        )["accum_metric_counts"]
        if DENSIFY:
            count_sum = counts.clone() if count_sum is None else count_sum + counts
        term = photo_loss * counts
        weighted_sum = term.clone() if weighted_sum is None else weighted_sum + term

    scores = weighted_sum.to(torch.float32)
    if scores.numel() > 0:
        score_min = scores.min()
        score_span = (scores.max() - score_min).clamp_min(1e-12)
        pruning_score = (scores - score_min) / score_span
    else:
        pruning_score = scores
    importance_score = (
        torch.div(count_sum, len(cameras), rounding_mode="floor") if DENSIFY else None
    )
    return importance_score, pruning_score
