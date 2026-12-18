"""DSSIM_1 / DSSIM_2 (and PSNR) of rendered test sets, same definitions as
other4DGS/score_fast.py: skimage structural_similarity, channel_axis=2,
data_range 1.0 and 2.0, DSSIM=(1-SSIM)/2, float32 images in [0, 1], mean over
frames.  Writes/updates a JSON keyed by model dir.
Usage: python scripts/score_dssim_sets.py <model_dir> [...] [--iteration 30000] [--json out.json]
"""
import argparse
import json
import os
from multiprocessing import Pool

import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity


def frame_stats(args):
    rp, gp = args
    r = np.asarray(Image.open(rp).convert("RGB"), dtype=np.float32) / 255.0
    g = np.asarray(Image.open(gp).convert("RGB"), dtype=np.float32) / 255.0
    s1 = structural_similarity(r, g, channel_axis=2, data_range=1.0)
    s2 = structural_similarity(r, g, channel_axis=2, data_range=2.0)
    return s1, s2, -10.0 * np.log10(((r - g) ** 2).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dirs", nargs="+")
    ap.add_argument("--iteration", type=int, default=30000)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    out = json.load(open(a.json)) if a.json and os.path.exists(a.json) else {}
    with Pool(8) as pool:
        for d in a.model_dirs:
            base = os.path.join(d, "test", "ours_%d" % a.iteration)
            rd, gd = os.path.join(base, "renders"), os.path.join(base, "gt")
            names = sorted(os.listdir(rd))
            st = np.array(pool.map(frame_stats, [(os.path.join(rd, f), os.path.join(gd, f)) for f in names], chunksize=4))
            rec = {"psnr": float(st[:, 2].mean()), "dssim1": float((1 - st[:, 0].mean()) / 2),
                   "dssim2": float((1 - st[:, 1].mean()) / 2), "frames": len(names)}
            out[d.rstrip("/")] = rec
            if a.json:
                json.dump(out, open(a.json, "w"), indent=1)
            print("DONE %s psnr %.3f dssim1 %.4f dssim2 %.4f frames %d" % (d, rec["psnr"], rec["dssim1"], rec["dssim2"], rec["frames"]), flush=True)
    print("SCORE_DONE")


if __name__ == "__main__":
    main()
