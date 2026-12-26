"""PSNR and 3DGS-style AlexNet LPIPS from a model's rendered test set.

Same numerics as the paper's other LPIPS numbers (lpips alex v0.1, inputs in
[0, 1] with normalize=False).  Reads test/ours_<iteration>/{renders,gt}; writes
metrics_stream.json into the model directory and, with --json, a combined file
keyed by model dir.

Usage: python scripts/score_renders.py <model_dir> [<model_dir> ...]
       [--iteration 30000] [--json out.json]
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool

import lpips
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.getcwd())
from flash4dgs.utils.loss_utils import ssim  # noqa: E402


def load_pair(args):
    """Load one rendered and ground-truth RGB pair as float32 arrays in [0, 1]."""
    rp, gp = args
    r = np.asarray(Image.open(rp).convert("RGB"), dtype=np.float32) / 255.0
    g = np.asarray(Image.open(gp).convert("RGB"), dtype=np.float32) / 255.0
    return r, g


def main():
    """Score rendered test sets for PSNR, SSIM, and AlexNet LPIPS."""
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dirs", nargs="+")
    ap.add_argument("--iteration", type=int, default=30000)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    out = {}
    if a.json and os.path.exists(a.json):
        out = json.load(open(a.json))
    crit = lpips.LPIPS(net="alex", version="0.1").cuda().eval()
    with Pool(8) as pool, torch.no_grad():
        for d in a.model_dirs:
            key = d.rstrip("/")
            base = os.path.join(d, "test", f"ours_{a.iteration}")
            rd, gd = os.path.join(base, "renders"), os.path.join(base, "gt")
            if not os.path.isdir(rd):
                print(f"SKIP {key}: no renders", flush=True)
                continue
            names = sorted(os.listdir(rd))
            pairs = [(os.path.join(rd, f), os.path.join(gd, f)) for f in names]
            lp, ps, ss = 0.0, 0.0, 0.0
            for r, g in pool.imap(load_pair, pairs, chunksize=4):
                tr = torch.from_numpy(r).permute(2, 0, 1)[None].cuda()
                tg = torch.from_numpy(g).permute(2, 0, 1)[None].cuda()
                lp += float(crit(tr, tg))
                ps += float(-10.0 * torch.log10(((tr - tg) ** 2).mean()))
                ss += float(ssim(tr, tg))
            rec = {"psnr": ps / len(pairs), "ssim": ss / len(pairs),
                   "lpips_alex": lp / len(pairs), "frames": len(pairs)}
            out[key] = rec
            json.dump(rec, open(os.path.join(d, "metrics_stream.json"), "w"), indent=1)
            if a.json:
                json.dump(out, open(a.json, "w"), indent=1)
            print(f"DONE {key} psnr {rec['psnr']:.3f} ssim {rec['ssim']:.4f} "
                  f"lpips_alex {rec['lpips_alex']:.4f} frames {rec['frames']}", flush=True)
    print("SCORE_DONE")


if __name__ == "__main__":
    main()
