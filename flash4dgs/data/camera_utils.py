"""Photo loading, alpha compositing, resolution scaling, frame-cache integration, and camera lists."""

import numpy as np
from PIL import Image

from flash4dgs.data.cameras import Camera
from flash4dgs.data import frame_cache

_AUTO_CAP_NOTICED = False


def _open_photo(image_path, white_background, is_nerf_synthetic):
    """Open an image and composite RGBA/LA/PA over the configured background for synthetic scenes."""
    try:
        img = Image.open(image_path)
    except Exception as exc:
        raise RuntimeError(f"failed to open image {image_path}: {exc}") from exc

    if is_nerf_synthetic and img.mode in ("RGBA", "LA", "PA"):
        try:
            rgba = img.convert("RGBA")
            try:
                raw = np.asarray(rgba, dtype=np.float64) / 255.0
            finally:
                if rgba is not img:
                    rgba.close()
        finally:
            img.close()
        alpha = raw[:, :, 3:4]
        bg = 1.0 if white_background else 0.0
        composited = raw[:, :, :3] * alpha + (1.0 - alpha) * bg
        return Image.fromarray((composited * 255.0).astype(np.uint8), mode="RGB")

    return img


def _compute_resolution(orig_w, orig_h, resolution_scale, res_arg):
    """Compute target (width, height) honoring --resolution and resolution_scale."""
    global _AUTO_CAP_NOTICED
    if res_arg in (1, 2, 4, 8):
        factor = resolution_scale * res_arg
        return round(orig_w / factor), round(orig_h / factor)

    if res_arg == -1:
        if orig_w > 1600:
            if not _AUTO_CAP_NOTICED:
                print(
                    "[camera] Input images are wider than 1600 pixels; downscaling to 1600 pixels wide. "
                    "Pass --resolution / -r 1 to override."
                )
                _AUTO_CAP_NOTICED = True
            downscale = orig_w / 1600
        else:
            downscale = 1
    elif res_arg > 0:
        downscale = orig_w / res_arg
    else:
        raise ValueError(f"invalid resolution setting: {res_arg!r}")

    # Preserve two-step float64 division before truncation so rounding matches existing caches.
    combined = float(downscale) * float(resolution_scale)
    return int(orig_w / combined), int(orig_h / combined)


def _decode_u8(args, image_path, resolution_scale, is_nerf_synthetic):
    """Decode one image to contiguous (3, H, W) uint8, or return None if channels != 3."""
    img = _open_photo(image_path, bool(args.white_background), bool(is_nerf_synthetic))
    try:
        target_size = _compute_resolution(img.size[0], img.size[1], resolution_scale, args.resolution)
        resized = img.resize(target_size) if img.size != target_size else img
        try:
            arr = np.asarray(resized, dtype=np.uint8)
        finally:
            if resized is not img:
                resized.close()
    finally:
        img.close()

    if arr.ndim != 3 or arr.shape[2] != 3:
        return None
    return np.ascontiguousarray(arr.transpose(2, 0, 1))


def loadCam(args, id, cam_info, resolution_scale, is_nerf_synthetic, is_test_dataset, cached_u8=None):
    """Build one Camera object, using a memory-mapped uint8 frame when cached_u8 is supplied."""
    if cached_u8 is None:
        img = _open_photo(cam_info.image_path, bool(args.white_background), bool(is_nerf_synthetic))
        try:
            target_w, target_h = _compute_resolution(
                img.size[0], img.size[1], resolution_scale, args.resolution
            )
            raw_cx = getattr(cam_info, "cx", None)
            raw_cy = getattr(cam_info, "cy", None)
            cx = None if raw_cx is None else float(raw_cx) * (target_w / float(cam_info.width))
            cy = None if raw_cy is None else float(raw_cy) * (target_h / float(cam_info.height))
            return Camera(
                uid=id,
                colmap_id=cam_info.uid,
                R=cam_info.R,
                T=cam_info.T,
                FoVx=cam_info.fov_x,
                FoVy=cam_info.fov_y,
                image=img,
                image_name=cam_info.image_name,
                resolution=(target_w, target_h),
                data_device=getattr(args, "data_device", "cuda"),
                time=float(getattr(cam_info, "time", 0.0)),
                cache_uint8=bool(getattr(args, "cache_images_uint8", False)),
                cached_u8=None,
                cx=cx,
                cy=cy,
            )
        finally:
            img.close()

    target_w = int(cached_u8.shape[2])
    target_h = int(cached_u8.shape[1])
    raw_cx = getattr(cam_info, "cx", None)
    raw_cy = getattr(cam_info, "cy", None)
    cx = None if raw_cx is None else float(raw_cx) * (target_w / float(cam_info.width))
    cy = None if raw_cy is None else float(raw_cy) * (target_h / float(cam_info.height))
    return Camera(
        uid=id,
        colmap_id=cam_info.uid,
        R=cam_info.R,
        T=cam_info.T,
        FoVx=cam_info.fov_x,
        FoVy=cam_info.fov_y,
        image=None,
        image_name=cam_info.image_name,
        resolution=(target_w, target_h),
        data_device=getattr(args, "data_device", "cuda"),
        time=float(getattr(cam_info, "time", 0.0)),
        cache_uint8=bool(getattr(args, "cache_images_uint8", False)),
        cached_u8=cached_u8,
        cx=cx,
        cy=cy,
    )


def cameraList_from_camInfos(cam_infos, resolution_scale, args, is_nerf_synthetic, is_test_dataset):
    """Create Camera objects for all views in cam_infos, mapping the frame cache when enabled."""
    if bool(getattr(args, "train_test_exp", False)):
        raise ValueError("train_test_exp is not supported")

    cached = None
    if bool(getattr(args, "cache_images_uint8", False)):
        split = "test" if is_test_dataset else "train"
        cached = frame_cache.open_or_build(
            cam_infos,
            resolution_scale,
            args,
            split,
            is_nerf_synthetic,
            lambda path: _decode_u8(args, path, resolution_scale, is_nerf_synthetic),
        )

    if cached is None:
        return [
            loadCam(args, idx, info, resolution_scale, is_nerf_synthetic, is_test_dataset, None)
            for idx, info in enumerate(cam_infos)
        ]
    return [
        loadCam(args, idx, info, resolution_scale, is_nerf_synthetic, is_test_dataset, cached[idx])
        for idx, info in enumerate(cam_infos)
    ]
