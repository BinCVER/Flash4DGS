"""Peak signal-to-noise ratio (PSNR) image metric."""

import torch


def psnr(img1, img2):
    """Compute PSNR per axis-0 slice as a (D0, 1) tensor for [0, 1] images."""
    diff = (img1 - img2).reshape(img1.shape[0], -1)
    mse = (diff * diff).mean(dim=1, keepdim=True)
    return 20.0 * torch.log10(1.0 / torch.sqrt(mse))
