"""Memory-mapped uint8 frame cache for multi-view video datasets.

Loading an N3DV scene costs ~30 minutes per run, and the cost is filesystem
I/O rather than PNG decode: the dataset lives on a Windows drive reachable
from WSL only over 9p, measured at 13 MB/s against 1.3 GB/s for the native
ext4 volume.  Decoding 6000 frames once into a single memory-mapped file on
the fast filesystem turns every later run's load into a few seconds.

Memory mapping also moves ~26 GB of frame storage out of the process's
anonymous RAM into evictable page cache, which is what the OOM killer reaped
a training run over when a COLMAP job ran alongside it.

The cache is a side effect of an ordinary load: the first run pays the decode
it was going to pay anyway plus a sequential write, and later runs map it.
"""

import hashlib
from concurrent.futures import ThreadPoolExecutor
import json
import os
import shutil

import numpy as np

CACHE_VERSION = 1
DEFAULT_CACHE_DIR = "~/.cache/flash4dgs-frames"


def cache_root():
    """Directory holding cache files; override with GS_FRAME_CACHE.

    The default deliberately points at the user's home rather than the source
    tree: a cache written next to the dataset would sit on the slow filesystem
    whose latency the cache exists to avoid.
    """
    return os.path.expanduser(
        os.environ.get("FLASH4DGS_FRAME_CACHE", os.environ.get("GS_FRAME_CACHE", DEFAULT_CACHE_DIR)))


class _Rows:
    """Camera-list position -> row of the cache file.

    Rows are stored in sorted-path order, never in camera-list order: Scene
    shuffles its camera lists before building them (seeded by --seed), and
    render.py does not shuffle at all. Addressing rows by identity is what
    lets one cache serve every ordering; addressing them by position would
    pair a camera with another camera's ground truth the moment two runs
    disagree about the order.
    """

    def __init__(self, array, rows):
        self._array = array
        self._rows = rows

    def __getitem__(self, index):
        return self._array[self._rows[index]]

    def __len__(self):
        return len(self._rows)


def _rel_paths(cam_infos, args):
    base = os.path.abspath(args.source_path)
    rels = []
    for info in cam_infos:
        full = os.path.abspath(info.image_path)
        try:
            rels.append(os.path.relpath(full, base))
        except ValueError:          # different drive on Windows
            rels.append(full)
    return rels


def _fingerprint(cam_infos, args, resolution_scale, split, is_nerf_synthetic):
    """Identity of the decoded pixel data, and the row order on disk."""
    base = os.path.abspath(args.source_path)
    rels = _rel_paths(cam_infos, args)
    # Duplicates (a frame listed in two splits) legitimately share one row:
    # the decode depends only on the file and the resolution arithmetic.
    unique = sorted(set(rels))
    # ponytail: identity covers the sorted frame set plus a spot check of
    # three source files. Stat'ing all 6000 over 9p would cost more than the
    # mapped load itself; --rebuild_frame_cache forces a rebuild after
    # re-extracting frames without renaming them.
    probes = []
    for idx in sorted({0, len(unique) // 2, len(unique) - 1}) if unique else []:
        try:
            st = os.stat(os.path.join(base, unique[idx]))
            probes.append([unique[idx], st.st_size, int(st.st_mtime)])
        except OSError:
            probes.append([unique[idx], -1, -1])
    payload = {
        "version": CACHE_VERSION,
        "source": base,
        "split": split,
        "count": len(unique),
        "resolution_arg": args.resolution,
        "resolution_scale": float(resolution_scale),
        "white_background": bool(args.white_background),
        "is_nerf_synthetic": bool(is_nerf_synthetic),
        "train_test_exp": bool(getattr(args, "train_test_exp", False)),
        "paths_sha1": hashlib.sha1(
            "\n".join(unique).encode("utf-8")).hexdigest(),
        "probes": probes,
    }
    key = hashlib.sha1(
        json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    scene = os.path.basename(base) or "scene"
    order = {rel: row for row, rel in enumerate(unique)}
    rows = [order[rel] for rel in rels]
    return f"{scene}_{split}_{key}", payload, unique, rows


def open_or_build(cam_infos, resolution_scale, args, split,
                  is_nerf_synthetic, decode_fn):
    """Return uint8 frames indexed by camera-list position, or None.

    ``decode_fn(image_path) -> (3, H, W) uint8 ndarray`` is the caller's exact
    live decode path; the cache stores its output verbatim so cached and
    uncached runs see identical pixels.  Returns None whenever caching cannot
    be done safely, in which case the caller decodes as usual.
    """
    if not cam_infos:
        return None

    name, meta, unique, rows = _fingerprint(
        cam_infos, args, resolution_scale, split, is_nerf_synthetic)
    base = meta["source"]
    paths = [os.path.join(base, rel) for rel in unique]
    root = cache_root()
    npy = os.path.join(root, name + ".npy")
    meta_path = os.path.join(root, name + ".json")
    rebuild = bool(getattr(args, "rebuild_frame_cache", False))

    if not rebuild and os.path.exists(npy) and os.path.exists(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                stored = json.load(f)
            if stored == meta:
                arr = np.load(npy, mmap_mode="r")
                if arr.ndim == 4 and arr.shape[0] == len(unique) \
                        and arr.dtype == np.uint8:
                    print(f"[frame-cache] mapped {npy} "
                          f"({arr.nbytes / 2**30:.1f} GiB, "
                          f"{arr.shape[0]} frames)")
                    return _Rows(arr, rows)
            print("[frame-cache] stale entry, rebuilding")
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            print(f"[frame-cache] unreadable entry ({exc}), rebuilding")

    first = decode_fn(paths[0])
    if first is None:
        return None
    if first.ndim != 3 or first.shape[0] != 3 or first.dtype != np.uint8:
        print(f"[frame-cache] disabled: decoder returned {first.shape} "
              f"{first.dtype}, expected (3, H, W) uint8")
        return None

    shape = (len(unique),) + first.shape
    need = int(np.prod(shape))
    try:
        os.makedirs(root, exist_ok=True)
        free = shutil.disk_usage(root).free
    except OSError as exc:
        print(f"[frame-cache] disabled: {root} unusable ({exc})")
        return None
    if free < need + (1 << 30):
        print(f"[frame-cache] disabled: {need / 2**30:.1f} GiB needed, "
              f"{free / 2**30:.1f} GiB free in {root}")
        return None

    # Build into a temporary file and rename, so a killed run never leaves a
    # short cache that a later run would map as complete. A killed run does
    # leave the partial file itself, so sweep up the ones whose writer is
    # gone -- these reach tens of GiB when a build dies late.
    for stale in os.listdir(root):
        if not stale.startswith(os.path.basename(npy) + ".building."):
            continue
        try:
            if os.path.isdir(f"/proc/{int(stale.rsplit('.', 1)[1])}"):
                continue        # another live builder owns it
        except (ValueError, IndexError):
            continue
        try:
            os.remove(os.path.join(root, stale))
            print(f"[frame-cache] removed abandoned {stale}")
        except OSError:
            pass

    tmp = npy + f".building.{os.getpid()}"
    print(f"[frame-cache] building {npy} "
          f"({need / 2**30:.1f} GiB, {len(unique)} frames)")
    try:
        arr = np.lib.format.open_memmap(
            tmp, mode="w+", dtype=np.uint8, shape=shape)
        arr[0] = first
        # 9p reads are latency-bound (~11 MB/s for one stream); a few
        # parallel decoders reach the disk's rate.  Chunked so only a
        # handful of frames wait in memory ahead of the memmap copy.
        workers = max(1, int(os.environ.get("GS_FRAME_CACHE_WORKERS", "6")))
        step = workers * 4
        with ThreadPoolExecutor(max_workers=workers) as pool:
            i = 1
            while i < len(unique):
                for frame in pool.map(decode_fn, paths[i:i + step]):
                    if frame is None or frame.shape != first.shape:
                        raise ValueError(
                            f"frame {i} decoded to "
                            f"{None if frame is None else frame.shape}, "
                            f"expected {first.shape}")
                    arr[i] = frame
                    i += 1
        arr.flush()
        del arr
        os.replace(tmp, npy)
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f)
    except (OSError, ValueError) as exc:
        print(f"[frame-cache] build failed ({exc}); decoding live")
        for path in (tmp, meta_path):
            try:
                os.remove(path)
            except OSError:
                pass
        return None

    mapped = np.load(npy, mmap_mode="r")
    print(f"[frame-cache] built {npy}")
    return _Rows(mapped, rows)


def _self_check():
    """Round-trip a tiny fake split through build and map."""
    import tempfile
    import types

    with tempfile.TemporaryDirectory() as tmp:
        os.environ["GS_FRAME_CACHE"] = os.path.join(tmp, "cache")
        src = os.path.join(tmp, "scene")
        os.makedirs(src)
        infos = []
        for i in range(4):
            path = os.path.join(src, f"f{i}.bin")
            with open(path, "wb") as f:
                f.write(b"x")
            infos.append(types.SimpleNamespace(
                image_name=f"f{i}", image_path=path))
        args = types.SimpleNamespace(
            source_path=src, resolution=2, white_background=False,
            train_test_exp=False, rebuild_frame_cache=False)
        calls = []

        def decode(path):
            calls.append(path)
            marker = int(os.path.basename(path)[1])
            return np.full((3, 2, 5), marker, dtype=np.uint8)

        built = open_or_build(infos, 1.0, args, "train", False, decode)
        assert built is not None and len(built) == 4
        assert len(calls) == 4, calls
        for i in range(4):
            assert (built[i] == i).all()

        calls.clear()
        mapped = open_or_build(infos, 1.0, args, "train", False, decode)
        assert mapped is not None and not calls, "second open must not decode"
        assert (mapped[2] == 2).all()

        # Shuffled camera order must hit the same entry AND still pair every
        # position with its own frame -- the failure mode that silently trains
        # against another camera's ground truth.
        shuffled = [infos[2], infos[0], infos[3], infos[1]]
        calls.clear()
        rows = open_or_build(shuffled, 1.0, args, "train", False, decode)
        assert rows is not None and not calls, "reorder must not rebuild"
        for position, info in enumerate(shuffled):
            expected = int(info.image_name[1])
            assert (rows[position] == expected).all(), \
                f"position {position} served frame {rows[position][0, 0, 0]}"

        # A changed frame set must not reuse the entry.
        infos[3].image_path = os.path.join(src, "f9.bin")
        with open(infos[3].image_path, "wb") as f:
            f.write(b"x")
        calls.clear()
        open_or_build(infos, 1.0, args, "train", False, decode)
        assert calls, "changed frame set must invalidate the cache"
        print("frame_cache self-check OK")


if __name__ == "__main__":
    _self_check()
