"""Offline SSIM, PSNR, and VGG16 LPIPS evaluation CLI for rendered test splits."""

from argparse import ArgumentParser
import json
import os

import lpips
import numpy as np
from PIL import Image
import torch
from tqdm import tqdm

from flash4dgs.utils.image_utils import psnr
from flash4dgs.utils.loss_utils import ssim


def _load_rgb_tensor(img_path, device):
    """Decode one image to a (1, 3, H, W) float32 tensor in [0, 1] and close its handle."""
    try:
        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
            arr = np.asarray(rgb, dtype=np.float32) / 255.0
    except Exception as exc:
        raise RuntimeError(f"failed to load image {img_path}: {exc}") from exc
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)


def _evaluate_model(model_dir, lpips_fn, device):
    """Score every method directory under <model_dir>/test and write results.json and per_view.json."""
    test_dir = os.path.join(model_dir, "test")
    if not os.path.isdir(test_dir):
        raise FileNotFoundError(f"test directory not found: {test_dir}")

    methods = sorted(
        entry for entry in os.listdir(test_dir) if os.path.isdir(os.path.join(test_dir, entry))
    )
    summary = {}
    per_view = {}

    for method in methods:
        renders_dir = os.path.join(test_dir, method, "renders")
        gt_dir = os.path.join(test_dir, method, "gt")
        if not os.path.isdir(renders_dir):
            raise FileNotFoundError(f"renders directory not found: {renders_dir}")
        if not os.path.isdir(gt_dir):
            raise FileNotFoundError(f"gt directory not found: {gt_dir}")

        names = sorted(
            name
            for name in os.listdir(renders_dir)
            if os.path.isfile(os.path.join(renders_dir, name))
        )
        if not names:
            raise ValueError(f"no rendered images found in {renders_dir}")

        ssim_by_name = {}
        psnr_by_name = {}
        lpips_by_name = {}

        for fname in tqdm(names, desc=f"Evaluating {method}"):
            render_path = os.path.join(renders_dir, fname)
            gt_path = os.path.join(gt_dir, fname)
            if not os.path.isfile(gt_path):
                raise FileNotFoundError(f"matching ground-truth image not found: {gt_path}")

            pred = _load_rgb_tensor(render_path, device)
            gt = _load_rgb_tensor(gt_path, device)
            if pred.shape != gt.shape:
                raise ValueError(
                    f"shape mismatch for {fname}: render {tuple(pred.shape)} vs gt {tuple(gt.shape)}"
                )

            ssim_by_name[fname] = float(ssim(pred, gt).item())
            psnr_by_name[fname] = float(psnr(pred, gt).item())
            # Keep normalize=False on [0, 1] inputs for parity with prior LPIPS v0.1 numbers.
            lpips_by_name[fname] = float(lpips_fn(pred, gt).item())

        count = float(len(names))
        mean_ssim = sum(ssim_by_name.values()) / count
        mean_psnr = sum(psnr_by_name.values()) / count
        mean_lpips = sum(lpips_by_name.values()) / count

        print(f"Scene: {model_dir}")
        print(f"Method: {method}")
        print(f"  SSIM : {mean_ssim:>12.7f}")
        print(f"  PSNR : {mean_psnr:>12.7f}")
        print(f"  LPIPS: {mean_lpips:>12.7f}")

        summary[method] = {"SSIM": mean_ssim, "PSNR": mean_psnr, "LPIPS": mean_lpips}
        per_view[method] = {
            "SSIM": ssim_by_name,
            "PSNR": psnr_by_name,
            "LPIPS": lpips_by_name,
        }

    with open(os.path.join(model_dir, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    with open(os.path.join(model_dir, "per_view.json"), "w", encoding="utf-8") as fh:
        json.dump(per_view, fh, indent=2)


def _main():
    parser = ArgumentParser(description="Compute offline SSIM, PSNR, and VGG16 LPIPS metrics")
    parser.add_argument("-m", "--model_paths", required=True, nargs="+", type=str)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lpips_fn = lpips.LPIPS(net="vgg", version="0.1").to(device).eval()

    with torch.no_grad():
        for model_dir in args.model_paths:
            _evaluate_model(model_dir, lpips_fn, device)


if __name__ == "__main__":
    _main()
