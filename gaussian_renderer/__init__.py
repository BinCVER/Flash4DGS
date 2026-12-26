"""Thin renderer facade over external/batch-rast for 4D Gaussian drawing and inference."""

import os
import sys
import sysconfig

import torch

_BATCH_RAST_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "external",
    "batch-rast",
)
if _BATCH_RAST_DIR not in sys.path:
    sys.path.insert(0, _BATCH_RAST_DIR)

BUILD_RASTERIZER_CMD = "cd external/batch-rast && python setup.py build_ext --inplace"

_IMPORT_ERROR = None
try:
    import batch_render as _batch_render
except Exception as exc:
    _batch_render = None
    _IMPORT_ERROR = exc

from scene.gaussian_model import GaussianModel  # noqa: E402

FLASH4DGS_RASTERIZER_AVAILABLE = _batch_render is not None
FASTGS_RASTERIZER_AVAILABLE = FLASH4DGS_RASTERIZER_AVAILABLE
FLASH4DGS_NATIVE_SH_MAX_DEGREE = 3
FASTGS_NATIVE_SH_MAX_DEGREE = 3
FLASH4DGS_PER_GAUSSIAN_SH_AVAILABLE = FLASH4DGS_RASTERIZER_AVAILABLE
FASTGS_PER_GAUSSIAN_SH_AVAILABLE = FLASH4DGS_RASTERIZER_AVAILABLE
FLASH4DGS_CPS_AVAILABLE = FLASH4DGS_RASTERIZER_AVAILABLE
FASTGS_PACKED_CSR_AVAILABLE = FLASH4DGS_RASTERIZER_AVAILABLE
FLASH4DGS_INFERENCE_AVAILABLE = FLASH4DGS_RASTERIZER_AVAILABLE
FASTGS_INFERENCE_AVAILABLE = FLASH4DGS_RASTERIZER_AVAILABLE
# Kept mutable because tests monkeypatch it to exercise fallback dispatch paths.
PACKED_RASTERIZER_AVAILABLE = FLASH4DGS_CPS_AVAILABLE
_RASTERIZER_READY = False


def _built_kernel_binaries():
    pkg_dir = os.path.join(_BATCH_RAST_DIR, "diff_gaussian_rasterization_batch")
    if not os.path.isdir(pkg_dir):
        return []
    return sorted(
        name
        for name in os.listdir(pkg_dir)
        if name.startswith("_C.") and name.endswith((".so", ".pyd"))
    )


def rasterizer_unavailable_reason():
    """Return one clear sentence explaining why the CUDA batch rasterizer cannot run, or None."""
    if _batch_render is None or not FLASH4DGS_RASTERIZER_AVAILABLE:
        if _batch_render is not None:
            return (
                f"Flash4DGS batch rasterizer is unavailable; "
                f"build it in place with: {BUILD_RASTERIZER_CMD}"
            )
        err_text = (
            f"{type(_IMPORT_ERROR).__name__}: {_IMPORT_ERROR}"
            if _IMPORT_ERROR is not None
            else "ImportError: batch_render unavailable"
        )
        built = _built_kernel_binaries()
        ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ""
        expected = f"_C{ext_suffix}" if ext_suffix else ""
        if not built:
            return (
                f"Flash4DGS batch rasterizer kernel has not been built ({err_text}); "
                f"build it in place with: {BUILD_RASTERIZER_CMD}"
            )
        if expected and expected not in built:
            py_ver = f"{sys.version_info.major}.{sys.version_info.minor}"
            found = ", ".join(built)
            return (
                f"Flash4DGS batch rasterizer kernel was built for another Python "
                f"({found}; current Python is {py_ver}; {err_text}); "
                f"rebuild it in place with: {BUILD_RASTERIZER_CMD}"
            )
        if not torch.cuda.is_available():
            return (
                f"Flash4DGS batch rasterizer kernel cannot load without a CUDA GPU ({err_text}); "
                f"on a GPU machine build it in place with: {BUILD_RASTERIZER_CMD}"
            )
        return (
            f"Flash4DGS batch rasterizer kernel failed to load ({err_text}); "
            f"rebuild it in place with: {BUILD_RASTERIZER_CMD}"
        )
    if not torch.cuda.is_available():
        return (
            f"Flash4DGS requires a CUDA GPU, but none is available (torch.cuda.is_available() is False); "
            f"on a GPU machine build the kernel in place with: {BUILD_RASTERIZER_CMD}"
        )
    return None


def require_rasterizer():
    """Raise RuntimeError with one clear sentence if the CUDA batch rasterizer cannot run."""
    global _RASTERIZER_READY
    if _RASTERIZER_READY and FLASH4DGS_RASTERIZER_AVAILABLE:
        return
    reason = rasterizer_unavailable_reason()
    if reason is not None:
        raise RuntimeError(reason)
    _RASTERIZER_READY = True


def compact_sh_supported(pc, pipe):
    """Return True when the model and renderer can draw directly from a CompactSh leaf."""
    return bool(
        FLASH4DGS_CPS_AVAILABLE
        and getattr(pc, "fastgs", False)
        and getattr(pc, "band_gate", None) is None
    )


def _use_packed_rasterizer(pc, override_color=None):
    """Return True when packed CSR SH tensors should go straight to the batch rasterizer."""
    return bool(
        PACKED_RASTERIZER_AVAILABLE
        and getattr(pc, "csa_storage", "dense") == "packed"
        and getattr(pc, "_csa_probe_rest", None) is None
        and override_color is None
        and (
            getattr(pc, "_sh_packed", None) is not None
            or getattr(pc, "_csa_probe_packed", None) is not None
        )
    )


def render(
    viewpoint_camera,
    pc,
    pipe,
    bg_color,
    scaling_modifier=1.0,
    override_color=None,
    use_trained_exp=False,
    metric_map=None,
    get_flag=None,
    clamp_output=None,
    csa_probe_next_band=False,
    csa_dense_probe_next_band=False,
    screenspace_points=None,
    want_visibility=True,
    compact_sh=None,
    **unsupported,
):
    """Draw one view of a 4D Gaussian model via batch_render.render."""
    require_rasterizer()
    if compact_sh is not None and not compact_sh_supported(pc, pipe):
        raise ValueError("compact_sh is not supported for this model or renderer state")
    if csa_probe_next_band and csa_dense_probe_next_band:
        raise ValueError("csa_probe_next_band and csa_dense_probe_next_band cannot both be True")
    del screenspace_points  # accepted for benchmark_fps --aligned compatibility
    probe = bool(csa_probe_next_band) or bool(csa_dense_probe_next_band)
    return _batch_render.render(
        viewpoint_camera,
        pc,
        pipe,
        bg_color,
        scaling_modifier=scaling_modifier,
        override_color=override_color,
        use_trained_exp=use_trained_exp,
        metric_map=metric_map,
        get_flag=get_flag,
        clamp_output=clamp_output,
        csa_probe_next_band=probe,
        compact_sh=compact_sh,
        want_visibility=want_visibility,
        **unsupported,
    )


def freeze(pc, pipe, bg_color, scaling_modifier=1.0, bake=True):
    """Prepare static model tensors once and return an autograd-free render(camera) callable."""
    require_rasterizer()
    del bake  # accepted for legacy caller compatibility
    return _batch_render.freeze(pc, pipe, bg_color, scaling_modifier=scaling_modifier)


render_fastgs = render
render_flash4dgs = render
freeze_fastgs_render = freeze
freeze_flash4dgs_render = freeze
