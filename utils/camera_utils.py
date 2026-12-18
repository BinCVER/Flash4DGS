#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

from scene.cameras import Camera
import numpy as np
from utils import frame_cache
from utils.graphics_utils import fov2focal
from PIL import Image
import cv2

WARNED = False

def _open_image(args, image_path, is_nerf_synthetic):
    """Source image after the nerf-synthetic composite, before resizing."""
    image = Image.open(image_path)

    if is_nerf_synthetic and image.mode in ("RGBA", "LA", "PA"):
        # Composite the RGBA object over the configured background so the GT
        # background matches the rasterizer background. Upstream 9e1c2c6
        # composites in dataset_readers but discards it (CameraInfo carries only
        # image_path, so loadCam reloads the raw RGBA); with --white_background
        # that leaves the GT background black while the render is on white, so
        # the unsupervised background fills with floaters and eval PSNR collapses.
        # Compositing here restores the canonical nerf-synthetic behaviour:
        # 3-channel GT on the bg colour and an all-ones alpha mask.
        # RGB sources (N3DV video frames) skip it: compositing over full alpha
        # is the identity, and the float64 temporaries it allocates are what
        # blew the malloc arenas past the WSL memory limit on 6000 frames.
        im_data = np.array(image.convert("RGBA"))
        bg = np.array([1, 1, 1]) if args.white_background else np.array([0, 0, 0])
        norm = im_data / 255.0
        arr = norm[:, :, :3] * norm[:, :, 3:4] + bg * (1 - norm[:, :, 3:4])
        image = Image.fromarray((arr * 255.0).astype(np.uint8), "RGB")

    return image


def _resolution_for(args, resolution_scale, orig_w, orig_h):
    """Target (width, height), unchanged from the original inline logic."""
    if args.resolution in [1, 2, 4, 8]:
        return (round(orig_w/(resolution_scale * args.resolution)),
                round(orig_h/(resolution_scale * args.resolution)))
    # should be a type that converts to float
    if args.resolution == -1:
        if orig_w > 1600:
            global WARNED
            if not WARNED:
                print("[ INFO ] Encountered quite large input images (>1.6K pixels width), rescaling to 1.6K.\n "
                    "If this is not desired, please explicitly specify '--resolution/-r' as 1")
                WARNED = True
            global_down = orig_w / 1600
        else:
            global_down = 1
    else:
        global_down = orig_w / args.resolution

    scale = float(global_down) * float(resolution_scale)
    return (int(orig_w / scale), int(orig_h / scale))


def _decode_u8(args, image_path, resolution_scale, is_nerf_synthetic):
    """(3, H, W) uint8 exactly as Camera's cache_uint8 branch would store it.

    Returns None when the frame carries an alpha channel Camera would keep
    separately, so the cache never silently drops it.
    """
    image = _open_image(args, image_path, is_nerf_synthetic)
    try:
        resolution = _resolution_for(args, resolution_scale, *image.size)
        if tuple(image.size) != tuple(resolution):
            image = image.resize(resolution)
        arr = np.asarray(image, dtype=np.uint8)
    finally:
        # The builder walks thousands of frames in one loop; unlike loadCam it
        # cannot rely on the handle dying with a short-lived local.
        image.close()
    if arr.ndim != 3 or arr.shape[2] != 3:
        return None
    return np.ascontiguousarray(arr.transpose(2, 0, 1))


def loadCam(args, id, cam_info, resolution_scale, is_nerf_synthetic,
            is_test_dataset, cached_u8=None):
    if cached_u8 is None:
        image = _open_image(args, cam_info.image_path, is_nerf_synthetic)
        resolution = _resolution_for(args, resolution_scale, *image.size)
    else:
        image = None
        resolution = (int(cached_u8.shape[2]), int(cached_u8.shape[1]))

    if cam_info.depth_path != "":
        try:
            if is_nerf_synthetic:
                invdepthmap = cv2.imread(cam_info.depth_path, -1).astype(np.float32) / 512
            else:
                invdepthmap = cv2.imread(cam_info.depth_path, -1).astype(np.float32) / float(2**16)

        except FileNotFoundError:
            print(f"Error: The depth file at path '{cam_info.depth_path}' was not found.")
            raise
        except IOError:
            print(f"Error: Unable to open the image file '{cam_info.depth_path}'. It may be corrupted or an unsupported format.")
            raise
        except Exception as e:
            print(f"An unexpected error occurred when trying to read depth at {cam_info.depth_path}: {e}")
            raise
    else:
        invdepthmap = None
        
    # principal point (COLMAP pixels, original resolution) scaled to the loaded resolution
    cx, cy = getattr(cam_info, "cx", None), getattr(cam_info, "cy", None)
    if cx is not None:
        cx = cx * resolution[0] / float(cam_info.width)
        cy = cy * resolution[1] / float(cam_info.height)
    return Camera(resolution, colmap_id=cam_info.uid, R=cam_info.R, T=cam_info.T,
                  FoVx=cam_info.FovX, FoVy=cam_info.FovY, depth_params=cam_info.depth_params,
                  image=image, invdepthmap=invdepthmap,
                  image_name=cam_info.image_name, uid=id, data_device=args.data_device,
                  train_test_exp=args.train_test_exp, is_test_dataset=is_test_dataset, is_test_view=cam_info.is_test,
                  time=getattr(cam_info, "time", 0.0),
                  cache_uint8=bool(getattr(args, "cache_images_uint8", False)),
                  cached_u8=cached_u8, cx=cx, cy=cy)

def cameraList_from_camInfos(cam_infos, resolution_scale, args, is_nerf_synthetic, is_test_dataset):
    cached = None
    if bool(getattr(args, "cache_images_uint8", False)) \
            and not args.train_test_exp:
        # Decoding these frames is filesystem-bound on the dataset volume, so
        # the split is memory-mapped from a prebuilt uint8 cache when one
        # matches; the builder replays this very decode path.
        cached = frame_cache.open_or_build(
            cam_infos, resolution_scale, args,
            "test" if is_test_dataset else "train", is_nerf_synthetic,
            lambda path: _decode_u8(
                args, path, resolution_scale, is_nerf_synthetic))

    camera_list = []

    for id, c in enumerate(cam_infos):
        camera_list.append(loadCam(
            args, id, c, resolution_scale, is_nerf_synthetic, is_test_dataset,
            cached_u8=None if cached is None else cached[id]))

    return camera_list

def camera_to_JSON(id, camera : Camera):
    Rt = np.zeros((4, 4))
    Rt[:3, :3] = camera.R.transpose()
    Rt[:3, 3] = camera.T
    Rt[3, 3] = 1.0

    W2C = np.linalg.inv(Rt)
    pos = W2C[:3, 3]
    rot = W2C[:3, :3]
    serializable_array_2d = [x.tolist() for x in rot]
    camera_entry = {
        'id' : id,
        'img_name' : camera.image_name,
        'width' : camera.width,
        'height' : camera.height,
        'position': pos.tolist(),
        'rotation': serializable_array_2d,
        'fy' : fov2focal(camera.FovY, camera.height),
        'fx' : fov2focal(camera.FovX, camera.width)
    }
    return camera_entry