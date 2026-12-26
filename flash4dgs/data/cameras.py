"""Camera representation with cached pose transforms, uint8/mmap GT storage, and load_gt."""

import warnings

import numpy as np
import torch

from flash4dgs.data.gt_upload import load_gt
from flash4dgs.utils.graphics_utils import getProjectionMatrix, getWorld2View2

__all__ = ["Camera", "load_gt"]

_MAX_CACHE_ENTRIES = 4096
_VIEW_CACHE = {}
_PROJ_CACHE = {}
_FULL_CACHE = {}
_WARNED_DEVICES = set()


def _resolve_data_device(data_device):
    """Validate data_device, falling back to cuda (or cpu without CUDA) with a one-time warning."""
    has_cuda = torch.cuda.is_available()
    try:
        dev = torch.device(data_device)
        if dev.type == "cuda" and not has_cuda:
            raise RuntimeError("CUDA is unavailable")
        return dev
    except (RuntimeError, TypeError, ValueError) as exc:
        fallback = "cuda" if has_cuda else "cpu"
        key = repr(data_device)
        if key not in _WARNED_DEVICES:
            _WARNED_DEVICES.add(key)
            print(f"[camera] invalid data_device {data_device!r} ({exc}); falling back to {fallback}")
        return torch.device(fallback)


def _cached_transforms(R_arr, T_arr, trans_arr, scale, znear, zfar, fov_x, fov_y, cx_ndc, cy_ndc, mat_device):
    """Return cached row-vector camera matrices so repeated rig poses compute transforms once."""
    dev_key = str(mat_device)
    view_key = (
        np.ascontiguousarray(R_arr, dtype=np.float64).tobytes(),
        np.ascontiguousarray(T_arr, dtype=np.float64).tobytes(),
        np.ascontiguousarray(trans_arr, dtype=np.float64).tobytes(),
        float(scale),
        dev_key,
    )
    proj_key = (
        float(znear),
        float(zfar),
        float(fov_x),
        float(fov_y),
        float(cx_ndc),
        float(cy_ndc),
        dev_key,
    )

    view_pair = _VIEW_CACHE.get(view_key)
    if view_pair is None:
        if len(_VIEW_CACHE) >= _MAX_CACHE_ENTRIES:
            _VIEW_CACHE.clear()
            _FULL_CACHE.clear()
        w2v = torch.from_numpy(getWorld2View2(R_arr, T_arr, trans_arr, scale)).transpose(0, 1).contiguous()
        w2v = w2v.to(mat_device)
        center = torch.linalg.inv(w2v)[3, :3].contiguous()
        view_pair = (w2v, center)
        _VIEW_CACHE[view_key] = view_pair
    world_view_transform, camera_center = view_pair

    projection_matrix = _PROJ_CACHE.get(proj_key)
    if projection_matrix is None:
        if len(_PROJ_CACHE) >= _MAX_CACHE_ENTRIES:
            _PROJ_CACHE.clear()
            _FULL_CACHE.clear()
        projection_matrix = (
            getProjectionMatrix(znear, zfar, fov_x, fov_y, cx_ndc, cy_ndc)
            .transpose(0, 1)
            .contiguous()
            .to(mat_device)
        )
        _PROJ_CACHE[proj_key] = projection_matrix

    full_key = (view_key, proj_key)
    full_proj_transform = _FULL_CACHE.get(full_key)
    if full_proj_transform is None:
        if len(_FULL_CACHE) >= _MAX_CACHE_ENTRIES:
            _FULL_CACHE.clear()
        full_proj_transform = (world_view_transform @ projection_matrix).contiguous()
        _FULL_CACHE[full_key] = full_proj_transform

    return world_view_transform, projection_matrix, full_proj_transform, camera_center


class Camera:
    """Single camera view holding pose transforms, intrinsics, timestamp, and photo storage."""

    def __init__(
        self,
        uid,
        colmap_id,
        R,
        T,
        FoVx,
        FoVy,
        image,
        image_name,
        resolution=None,
        trans=None,
        scale=1.0,
        data_device="cuda",
        time=0.0,
        cache_uint8=False,
        cached_u8=None,
        cx=None,
        cy=None,
    ):
        self.uid = int(uid)
        self.colmap_id = int(colmap_id)
        self.R = np.asarray(R)
        self.T = np.asarray(T)
        self.FoVx = float(FoVx)
        self.FoVy = float(FoVy)
        self.image_name = str(image_name)
        self.time = float(time)
        self.znear = 0.01
        self.zfar = 100.0
        self.trans = np.zeros(3, dtype=np.float64) if trans is None else np.asarray(trans, dtype=np.float64)
        self.scale = float(scale)
        self.cx = None if cx is None else float(cx)
        self.cy = None if cy is None else float(cy)
        self.data_device = _resolve_data_device(data_device)

        self._gt_u8 = None
        self._alpha_u8 = None
        self._original_image = None
        self._alpha_mask = None

        if cached_u8 is not None:
            # Wrap read-only memory-mapped frames with zero copy so frame cache stays off RAM.
            if isinstance(cached_u8, np.ndarray):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    u8 = torch.from_numpy(cached_u8)
            elif torch.is_tensor(cached_u8):
                u8 = cached_u8
            else:
                raise TypeError(f"cached_u8 must be a NumPy array or Tensor, got {type(cached_u8).__name__}")
            if u8.dtype != torch.uint8 or u8.ndim != 3 or u8.shape[0] != 3 or u8.is_cuda:
                raise ValueError(
                    f"cached_u8 must be CPU uint8 with shape (3, H, W), got {tuple(u8.shape)} {u8.dtype} on {u8.device}"
                )
            self._gt_u8 = u8
            self.image_height = int(u8.shape[1])
            self.image_width = int(u8.shape[2])
        else:
            if image is None:
                raise ValueError(f"camera {self.image_name!r}: image is required when cached_u8 is None")
            target_size = image.size if resolution is None else (int(resolution[0]), int(resolution[1]))
            work = image.resize(target_size) if image.size != target_size else image
            try:
                if cache_uint8:
                    arr = np.asarray(work, dtype=np.uint8)
                    if arr.ndim == 2:
                        arr = np.repeat(arr[:, :, None], 3, axis=2)
                    rgb_u8 = np.ascontiguousarray(arr[:, :, :3].transpose(2, 0, 1))
                    self._gt_u8 = torch.from_numpy(rgb_u8)
                    if arr.shape[2] >= 4:
                        alpha_u8 = np.ascontiguousarray(arr[:, :, 3:4].transpose(2, 0, 1))
                        self._alpha_u8 = torch.from_numpy(alpha_u8)
                    self.image_height = int(self._gt_u8.shape[1])
                    self.image_width = int(self._gt_u8.shape[2])
                else:
                    arr = np.asarray(work)
                    if arr.ndim == 2:
                        arr = arr[:, :, None]
                    chw = (
                        torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1)))
                        .to(dtype=torch.float32)
                        .div_(255.0)
                    )
                    self._original_image = chw[:3].clamp(0.0, 1.0).to(self.data_device)
                    self._alpha_mask = chw[3:4].to(self.data_device) if chw.shape[0] >= 4 else None
                    self.image_height = int(self._original_image.shape[1])
                    self.image_width = int(self._original_image.shape[2])
            finally:
                if work is not image:
                    work.close()

        cx_ndc = 0.0 if self.cx is None else (2.0 * self.cx / self.image_width - 1.0)
        cy_ndc = 0.0 if self.cy is None else (2.0 * self.cy / self.image_height - 1.0)
        mat_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        (
            self.world_view_transform,
            self.projection_matrix,
            self.full_proj_transform,
            self.camera_center,
        ) = _cached_transforms(
            self.R,
            self.T,
            self.trans,
            self.scale,
            self.znear,
            self.zfar,
            self.FoVx,
            self.FoVy,
            cx_ndc,
            cy_ndc,
            mat_device,
        )

    @property
    def original_image(self):
        """Return (3, H, W) float32 ground truth; never aliases read-only uint8 storage."""
        if self._gt_u8 is not None:
            return self._gt_u8.to(dtype=torch.float32).div_(255.0)
        return self._original_image

    @property
    def alpha_mask(self):
        """Return (1, H, W) float32 alpha mask when source had transparency, else None."""
        if self._alpha_u8 is not None:
            return self._alpha_u8.to(dtype=torch.float32).div_(255.0)
        return self._alpha_mask
