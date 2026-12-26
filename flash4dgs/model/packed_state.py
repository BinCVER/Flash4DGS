import json
import os
from contextlib import contextmanager


def invalidate_stale_packed(point_cloud_path):
    """Remove a packed export superseded by a newly saved dense checkpoint."""
    for fname in ("cps_model.npz", "packed_model.npz"):
        packed_path = os.path.join(point_cloud_path, fname)
        if os.path.exists(packed_path):
            os.remove(packed_path)
            print(f"Removed stale CPS model at {packed_path}")


def invalidate_stale_csa_artifacts(point_cloud_path, keep_levels):
    """Drop exports/metadata that do not belong to the PLY just written."""
    invalidate_stale_packed(point_cloud_path)
    for lfname in ("prefix_levels.npy", "csa_levels.npy"):
        levels_path = os.path.join(point_cloud_path, lfname)
        if not keep_levels and os.path.exists(levels_path):
            os.remove(levels_path)
            print(f"Removed stale prefix levels at {levels_path}")
    # Split-unit masks are rewritten by csa_save_levels right after the PLY.
    units_path = os.path.join(point_cloud_path, "csa_units.npy")
    if os.path.exists(units_path):
        os.remove(units_path)


@contextmanager
def packed_load_override(force_dense=False, force_packed=False):
    """Temporarily override packed selection without leaking process state."""
    keys = ("CSA_FORCE_DENSE", "CSA_FORCE_PACKED")
    previous = {key: os.environ.get(key) for key in keys}
    os.environ["CSA_FORCE_DENSE"] = "1" if force_dense else "0"
    os.environ["CSA_FORCE_PACKED"] = "1" if force_packed else "0"
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def should_load_packed(point_cloud_path):
    """Keep native baselines dense unless packed loading is method-owned.

    A uniform FastGS/3DGS baseline may have a post-hoc packed export beside its
    native PLY for container diagnostics. Loading that file by default would
    quietly give the baseline our representation. The training-owned backend
    manifest is authoritative; a diagnostic uniform re-encode must opt in.
    """
    if os.environ.get("CSA_FORCE_DENSE") == "1":
        return False
    if os.environ.get("CSA_FORCE_PACKED") == "1":
        return True
    model_path = os.path.dirname(os.path.dirname(point_cloud_path))
    config_path = os.path.join(model_path, "backend_config.json")
    try:
        with open(config_path, "r", encoding="utf-8") as config_file:
            config = json.load(config_file)
    except (OSError, json.JSONDecodeError):
        return False
    return isinstance(config, dict) and bool(config.get("verified_growth") or config.get("csa"))
