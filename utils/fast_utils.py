#
# FastGS multi-view consistency scoring (arXiv 2511.04283), adapted to this
# repo's render() contract.
#
# Two deviations from the upstream file, both deliberate:
#   * upstream calls render_fastgs(cam, gaussians, pipe, bg, args.mult) with the
#     Compact-Box multiplier as a positional argument; here `mult` is carried on
#     the model (set in training_setup) so the render signature stays identical
#     across backbones and every CSA call site keeps working unchanged.
#   * upstream's sampling_cameras POPS from the viewpoint stack. This training
#     loop keeps `viewpoint_stack` and `viewpoint_indices` in lockstep, so
#     popping behind its back desynchronizes them; we sample without removal.
#
import random

import torch

from gaussian_renderer import render_fastgs
from .loss_utils import l1_loss, ssim

try:
    from fused_ssim import fused_ssim as _fast_ssim
    _HAVE_FUSED = True
except Exception:
    _HAVE_FUSED = False


def sampling_cameras(viewpoint_stack, num_cams=10):
    """Sample cameras for the consistency estimate, without mutating the stack."""
    if not viewpoint_stack:
        return []
    k = min(num_cams, len(viewpoint_stack))
    return random.sample(list(viewpoint_stack), k)


def get_loss(reconstructed_image, original_image):
    """Per-pixel L1, min-max normalized -> the 'badly reconstructed' field."""
    err = torch.mean(torch.abs(reconstructed_image - original_image), 0).detach()
    lo, hi = torch.min(err), torch.max(err)
    return (err - lo) / (hi - lo).clamp_min(1e-12)


def compute_photometric_loss(viewpoint_cam, image):
    gt_image = viewpoint_cam.original_image.cuda()
    if getattr(viewpoint_cam, "alpha_mask", None) is not None:
        image = image * viewpoint_cam.alpha_mask.cuda()
    ssim_val = (_fast_ssim(image.unsqueeze(0), gt_image.unsqueeze(0))
                if _HAVE_FUSED else ssim(image, gt_image))
    return 0.8 * l1_loss(image, gt_image) + 0.2 * (1.0 - ssim_val)


@torch.no_grad()
def compute_gaussian_score_fastgs(camlist, gaussians, pipe, bg, args, DENSIFY=False):
    """Per-Gaussian multi-view consistency scores.

    For each sampled view: render, threshold the normalized L1 error into a
    binary mask of badly reconstructed pixels, then re-render with that mask so
    the rasterizer counts, per Gaussian, how many flagged pixels land inside its
    footprint.

    Returns
        importance_score: floor(counts / #views) -- densify where this exceeds 5
                          (i.e. a Gaussian consistently covers bad pixels).
                          None unless DENSIFY.
        pruning_score:    photometric-loss-weighted counts, min-max normalized.
    """
    full_counts = None
    full_score = None

    for cam in camlist:
        img = render_fastgs(cam, gaussians, pipe, bg)["render"]
        photometric = compute_photometric_loss(cam, img)

        gt = cam.original_image.cuda()
        metric_map = (get_loss(img, gt) > args.loss_thresh).int()

        counts = render_fastgs(cam, gaussians, pipe, bg,
                               get_flag=True, metric_map=metric_map)["accum_metric_counts"]

        if DENSIFY:
            full_counts = counts.clone() if full_counts is None else full_counts + counts
        weighted = photometric * counts
        full_score = weighted.clone() if full_score is None else full_score + weighted

    lo, hi = torch.min(full_score), torch.max(full_score)
    pruning_score = (full_score - lo) / (hi - lo).clamp_min(1e-12)
    importance_score = (torch.div(full_counts, len(camlist), rounding_mode="floor")
                        if DENSIFY else None)
    return importance_score, pruning_score
