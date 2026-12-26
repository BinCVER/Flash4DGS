"""Photometric L1 error and Gaussian-window structural similarity (SSIM)."""

import torch
import torch.nn.functional as F


def l1_loss(network_output, gt):
    """Return the scalar mean absolute difference between two tensors."""
    return torch.abs(network_output - gt).mean()


def ssim(img1, img2, window_size=11, size_average=True):
    """Compute depthwise Gaussian-window SSIM for (B, C, H, W) or (C, H, W) [0, 1] images."""
    channels = int(img1.shape[-3])
    half = window_size // 2
    grid = torch.arange(window_size, dtype=torch.float32) - half
    g1d = torch.exp(-(grid * grid) / (2.0 * 1.5 * 1.5))
    g1d = g1d / g1d.sum()
    kernel = (
        torch.outer(g1d, g1d)
        .to(device=img1.device, dtype=img1.dtype)
        .expand(channels, 1, window_size, window_size)
        .contiguous()
    )

    mu1 = F.conv2d(img1, kernel, padding=half, groups=channels)
    mu2 = F.conv2d(img2, kernel, padding=half, groups=channels)
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2

    var1 = F.conv2d(img1 * img1, kernel, padding=half, groups=channels) - mu1_sq
    var2 = F.conv2d(img2 * img2, kernel, padding=half, groups=channels) - mu2_sq
    cov12 = F.conv2d(img1 * img2, kernel, padding=half, groups=channels) - mu1_mu2

    c1 = 0.0001
    c2 = 0.0009
    field = ((2.0 * mu1_mu2 + c1) * (2.0 * cov12 + c2)) / (
        (mu1_sq + mu2_sq + c1) * (var1 + var2 + c2)
    )
    if size_average:
        return field.mean()
    return field.mean(dim=(-3, -2, -1))
