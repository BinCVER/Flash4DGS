#
# Export a CSA model in its packed mixed-order form.
#
# save_ply writes the dense rest-coefficient block because PLY has a fixed
# schema: every Gaussian carries all rows of the chain, with the rows above
# its level stored as zeros, so the artifact on disk does not realize the
# saving the level map buys.  This writes the packed representation instead:
# the per-Gaussian geometry/DC block, the uint8 level map, and only the ACTIVE
# rest rows in CSR order.  Row pointers are not stored; they are the prefix sum
# of the per-level row counts, fully determined by the level map and the band
# chain.  The export is exact: the dense block is rebuilt from the packed one
# and compared bit for bit before the size is reported.
#
# Works for the 3D static ladder (band l adds 2l+1 rows) and for the 4DSH
# chain [A1, A2, A3, T1, T2] = [3, 5, 7, 16, 16], detected from the PLY.
#
# --unit_mask 1 writes the 11-unit format of the band-order ablation instead: a
# 2-byte packed unit mask per Gaussian (from csa_units.npy, or derived from the
# level map for band-chain runs) and only the rows of active units, so every
# ablation arm is sized in one format (packed_export_units.npz).
#
# Usage:
#   python scripts/export_cps_model.py -m <model_dir> [--iteration 30000] [--fp16] [--unit_mask 1]
#

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from flash4dgs.model.fourdsh import BAND_CHAIN_4D, UNIT_BAND, UNIT_RANGES  # noqa: E402
from flash4dgs.utils.ply_io import read_ply  # noqa: E402

MB = lambda b: b / 1024 ** 2


def chain_for(rest_rows, is_4d):
    """Rows per band whose prefix sum reaches the PLY's rest-row count."""
    ladder = BAND_CHAIN_4D if is_4d else tuple(2 * l + 1 for l in range(1, 13))
    chain = []
    for rows in ladder:
        chain.append(rows)
        if sum(chain) == rest_rows:
            return tuple(chain)
        if sum(chain) > rest_rows:
            break
    raise ValueError(f"{rest_rows} rest rows is not a whole number of bands "
                     f"of the {'4DSH' if is_4d else 'static SH'} chain")


def load_ply(path):
    """Load geometry and dense SH rest coefficients from a model PLY file."""
    el = read_ply(path)
    names = list(el.keys())
    n = int(el["x"].shape[0])

    def cols(prefix, k):
        """Stack numbered float32 PLY properties with the given prefix."""
        return np.stack([np.asarray(el[f"{prefix}{i}"], dtype=np.float32) for i in range(k)], axis=1)

    geom = {
        "xyz": np.stack([el["x"], el["y"], el["z"]], axis=1).astype(np.float32),
        "dc": cols("f_dc_", 3),
        "opacity": np.asarray(el["opacity"], dtype=np.float32)[:, None],
        "scale": cols("scale_", 3),
        "rot": cols("rot_", 4),
    }
    is_4d = "t_mean" in names
    if is_4d:
        geom["t_mean"] = np.asarray(el["t_mean"], dtype=np.float32)[:, None]
        geom["t_scale"] = np.asarray(el["t_scale"], dtype=np.float32)[:, None]
        if "rquat_0" in names:
            geom["rquat"] = cols("rquat_", 4)
    rest_names = sorted([p for p in names if p.startswith("f_rest_")],
                        key=lambda s: int(s.split("_")[-1]))
    rows = len(rest_names) // 3
    # PLY stores f_rest as (3, R) flattened channel-major; back to (n, R, 3).
    rest = np.stack([np.asarray(el[nm], dtype=np.float32) for nm in rest_names], axis=1)
    rest = rest.reshape(n, 3, rows).transpose(0, 2, 1)
    return n, geom, rest, chain_for(rows, is_4d), is_4d


def validate_levels(levels, n, max_band, path):
    """Validate before uint8 conversion so invalid values cannot wrap."""
    levels = np.asarray(levels)
    if levels.ndim != 1 or levels.shape[0] != n:
        raise ValueError(f"levels in {path} have shape {levels.shape}; expected ({n},)")
    if not np.issubdtype(levels.dtype, np.integer):
        raise ValueError(f"levels in {path} must have an integer dtype")
    if levels.size and (int(levels.min()) < 0 or int(levels.max()) > max_band):
        raise ValueError(f"levels in {path} span [{levels.min()}, {levels.max()}], "
                         f"expected [0, {max_band}]")
    return levels.astype(np.uint8, copy=False)


def export_units(args, pc, ply, n, geom, rest, chain, levels):
    """Unit-mask export: active rows of the 11 units + np.packbits(units) (2 B/Gaussian)."""
    if tuple(chain) != tuple(BAND_CHAIN_4D):
        raise ValueError("--unit_mask needs the 47-row 4DSH chain")
    units_path = os.path.join(pc, "csa_units.npy")
    units = (np.load(units_path).astype(bool) if os.path.exists(units_path)
             else np.asarray(UNIT_BAND)[None, :] <= levels.astype(np.int64)[:, None])
    if units.shape != (n, len(UNIT_BAND)):
        raise ValueError(f"unit mask shape {units.shape}, expected ({n}, {len(UNIT_BAND)})")
    cover = np.asarray((0,) + UNIT_BAND)[(units * np.arange(1, len(UNIT_BAND) + 1)).max(1)]
    if not np.array_equal(cover, levels):
        raise RuntimeError("saved kernel levels are not the covering levels of the unit mask")
    row_unit = np.repeat(np.arange(len(UNIT_RANGES)), [hi - lo for lo, hi in UNIT_RANGES])
    mask = units[:, row_unit]                                  # (n, 47)
    worst = float(np.abs(rest[~mask]).max()) if (~mask).any() else 0.0
    if worst > 0:
        raise RuntimeError(f"inactive unit rows hold nonzero values (max |v| = {worst:.3e})")
    packed = rest[mask]                                        # (total, 3), row-major per Gaussian
    dense = np.zeros_like(rest)
    dense[mask] = packed.astype(np.float16).astype(np.float32) if args.fp16 else packed
    err = float(np.abs(dense - rest).max())
    if not args.fp16 and err != 0.0:
        raise RuntimeError(f"round trip mismatch: max |error| = {err:.3e}")
    out = os.path.join(pc, "packed_export_units.npz")
    np.savez(out, units=np.packbits(units, axis=1),
             sh_packed=packed.astype(np.float16) if args.fp16 else packed, **geom)
    out_bytes = os.path.getsize(out)
    print(f"points                : {n:,}   unit owners " + ", ".join(
        f"{c:,}" for c in units.sum(0).tolist()))
    print(f"active rest rows      : {int(mask.sum()):,} of {mask.size:,}  ({mask.mean():.1%})")
    print(f"round trip            : {'exact' if err == 0.0 else f'max |error| {err:.3e} (fp16)'}")
    print(f"UNIT_SIZE_BYTES {out_bytes} rows {int(mask.sum())} n {n}")
    print(f"wrote {out}")


def main():
    """Export a saved dense checkpoint to Compact Prefix Storage (.npz)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--model", required=True)
    ap.add_argument("--iteration", type=int, default=30000)
    ap.add_argument("--unit_mask", type=int, default=0)
    ap.add_argument("--fp16", action="store_true", help="store SH coefficients as fp16")
    ap.add_argument(
        "--uniform_if_missing", action="store_true",
        help="explicitly export a uniform full-chain baseline when csa_levels.npy is absent")
    args = ap.parse_args()

    pc = os.path.join(args.model, "point_cloud", f"iteration_{args.iteration}")
    ply = os.path.join(pc, "point_cloud.ply")
    pref_path = os.path.join(pc, "prefix_levels.npy")
    lvl_path = pref_path if os.path.exists(pref_path) else os.path.join(pc, "csa_levels.npy")
    n, geom, rest, chain, is_4d = load_ply(ply)
    max_band = len(chain)
    prefix = np.concatenate([[0], np.cumsum(chain)]).astype(np.int64)

    if os.path.exists(lvl_path):
        levels = validate_levels(np.load(lvl_path), n, max_band, lvl_path)
    elif args.uniform_if_missing:
        # Uniform baselines are supported, but must be requested explicitly:
        # silently replacing a missing CSA level map changes the model.
        levels = np.full(n, max_band, dtype=np.uint8)
    else:
        raise FileNotFoundError(
            f"{lvl_path} is missing; refusing to silently export a uniform "
            "model (pass --uniform_if_missing only for a known baseline)")

    if args.unit_mask:
        return export_units(args, pc, ply, n, geom, rest, chain, levels)
    lengths = prefix[levels.astype(np.int64)]                 # active rest rows per Gaussian
    row_ptr = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(lengths, out=row_ptr[1:])
    total = int(row_ptr[-1])
    owner = np.repeat(np.arange(n), lengths)                  # Gaussian of each packed row
    within = np.arange(total) - np.repeat(row_ptr[:-1], lengths)
    packed = rest[owner, within]                              # (total, 3), CSR order

    # Rows above a Gaussian's level must be zero (the training invariant);
    # otherwise dropping them would not be lossless.
    inactive = np.arange(rest.shape[1])[None, :] >= lengths[:, None]
    worst = float(np.abs(rest[inactive]).max()) if inactive.any() else 0.0
    if worst > 0:
        raise RuntimeError(f"inactive rows hold nonzero values (max |v| = {worst:.3e}); export would be lossy")

    # Round trip: rebuild the dense block and compare with the PLY.
    dense = np.zeros_like(rest)
    dense[owner, within] = packed.astype(np.float16).astype(np.float32) if args.fp16 else packed
    err = float(np.abs(dense - rest).max())
    if not args.fp16 and err != 0.0:
        raise RuntimeError(f"round trip mismatch: max |error| = {err:.3e}")

    out = os.path.join(pc, "cps_export.npz")
    np.savez(out, chain=np.asarray(chain, dtype=np.int16), levels=levels,
             sh_packed=packed.astype(np.float16) if args.fp16 else packed, **geom)
    ply_bytes = os.path.getsize(ply)
    lvl_bytes = os.path.getsize(lvl_path) if os.path.exists(lvl_path) else 0
    out_bytes = os.path.getsize(out)
    hist = np.bincount(levels, minlength=max_band + 1)
    print(f"points                : {n:,}   ({'4DSH' if is_4d else 'static SH'} chain {list(chain)})")
    print(f"level histogram       : " + ", ".join(f"L{d}={int(c):,}" for d, c in enumerate(hist)))
    print(f"active rest rows      : {total:,} of {n * rest.shape[1]:,}  ({total / (n * rest.shape[1]):.1%})")
    print(f"round trip            : {'exact' if err == 0.0 else f'max |error| {err:.3e} (fp16)'}")
    print(f"dense PLY + levels    : {MB(ply_bytes + lvl_bytes):9.1f} MB")
    print(f"packed npz on disk    : {MB(out_bytes):9.1f} MB   ({(ply_bytes + lvl_bytes) / max(out_bytes, 1):.2f}x smaller)")
    print(f"SIZE_MB {os.path.basename(os.path.normpath(args.model))} dense={MB(ply_bytes + lvl_bytes):.2f} packed={MB(out_bytes):.2f}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
