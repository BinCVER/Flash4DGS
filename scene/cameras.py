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

import torch
from torch import nn
import numpy as np
from utils.graphics_utils import getWorld2View2, getProjectionMatrix
from utils.general_utils import PILtoTorch
import cv2
import math

# Optional ground-truth modification for the temporal-appearance positive
# control: a world-space sphere whose projected disc has its colour scaled by
# 1 + amp * sin(2 pi * time) in every training and test frame.  Set through
# configure_gt_injection(); None leaves the ground truth untouched.
GT_INJECT = None


def configure_gt_injection(spec):
    """spec: 'cx,cy,cz,radius,amp[,phase]' (world units, linear-RGB gain amplitude,
    phase in turns) or ''.  The gain is 1 + amp * sin(2 pi (t + phase)); phase 0.25
    gives a cosine, which the 4DSH temporal basis cos(2 pi k (t_i - t) / T) can
    represent for Gaussians centred near t_i = 0.5."""
    global GT_INJECT
    if not spec:
        GT_INJECT = None
        return None
    vals = [float(v) for v in spec.split(",")]
    cx, cy, cz, radius, amp = vals[:5]
    phase = vals[5] if len(vals) > 5 else 0.0
    GT_INJECT = {"center": (cx, cy, cz), "radius": radius, "amp": amp, "phase": phase}
    return GT_INJECT

class Camera(nn.Module):
    def __init__(self, resolution, colmap_id, R, T, FoVx, FoVy, depth_params, image, invdepthmap,
                 image_name, uid,
                 trans=np.array([0.0, 0.0, 0.0]), scale=1.0, data_device = "cuda",
                 train_test_exp = False, is_test_dataset = False, is_test_view = False,
                 time = 0.0, cache_uint8 = False, cached_u8 = None, cx = None, cy = None
                 ):
        super(Camera, self).__init__()

        self.uid = uid
        self.colmap_id = colmap_id
        self.R = R
        self.T = T
        self.FoVx = FoVx
        self.FoVy = FoVy
        # principal point in COLMAP pixel coordinates at the loaded resolution
        # (None = centred); enters the projection matrix as an NDC offset
        self.cx = cx
        self.cy = cy
        self.image_name = image_name
        # 4D (v5): normalized timestamp in [0, 1]; 0.0 on static datasets.
        self.time = time

        try:
            self.data_device = torch.device(data_device)
        except Exception as e:
            print(e)
            print(f"[Warning] Custom device {data_device} failed, fallback to default cuda device" )
            self.data_device = torch.device("cuda")

        self._gt_u8 = None
        self._alpha_u8 = None
        self._original_image = None
        self._alpha_mask = None
        if cached_u8 is not None:
            # A (3, H, W) view into the split's memory-mapped uint8 cache: the
            # pixels the branch below would have decoded, already on disk in
            # decoded form. Keep it a view -- copying here would reintroduce
            # the whole point of the cache as resident memory.
            if train_test_exp:
                raise ValueError(
                    "cache_uint8 image storage does not support train_test_exp")
            self._gt_u8 = torch.from_numpy(np.asarray(cached_u8))
            self.image_width = self._gt_u8.shape[2]
            self.image_height = self._gt_u8.shape[1]
        elif cache_uint8:
            # Multi-view video datasets (N3DV: ~6000 frames) cannot hold
            # float32 images in memory. Decode straight to uint8 (4x smaller
            # and, critically, without the ~16MB float32 temporaries whose
            # glibc arenas never shrink back across thousands of loads --
            # that is what OOM-killed the first N3DV run).
            if train_test_exp:
                raise ValueError(
                    "cache_uint8 image storage does not support train_test_exp")
            if tuple(image.size) != tuple(resolution):
                image = image.resize(resolution)
            arr = np.asarray(image, dtype=np.uint8)
            t = torch.from_numpy(np.ascontiguousarray(arr)).permute(2, 0, 1)
            self._gt_u8 = t[:3].contiguous()
            if t.shape[0] == 4:
                self._alpha_u8 = t[3:4].contiguous()
            self.image_width = self._gt_u8.shape[2]
            self.image_height = self._gt_u8.shape[1]
        else:
            resized_image_rgb = PILtoTorch(image, resolution)
            gt_image = resized_image_rgb[:3, ...]
            has_alpha = resized_image_rgb.shape[0] == 4
            if has_alpha:
                self._alpha_mask = resized_image_rgb[3:4, ...].to(self.data_device)
            else:
                self._alpha_mask = torch.ones_like(resized_image_rgb[0:1, ...].to(self.data_device))

            if train_test_exp and is_test_view:
                if is_test_dataset:
                    self._alpha_mask[..., :self._alpha_mask.shape[-1] // 2] = 0
                else:
                    self._alpha_mask[..., self._alpha_mask.shape[-1] // 2:] = 0

            self._original_image = gt_image.clamp(0.0, 1.0).to(self.data_device)
            self.image_width = self._original_image.shape[2]
            self.image_height = self._original_image.shape[1]

        self.invdepthmap = None
        self.depth_reliable = False
        if invdepthmap is not None:
            self.depth_mask = torch.ones_like(self.alpha_mask)
            self.invdepthmap = cv2.resize(invdepthmap, resolution)
            self.invdepthmap[self.invdepthmap < 0] = 0
            self.depth_reliable = True

            if depth_params is not None:
                if depth_params["scale"] < 0.2 * depth_params["med_scale"] or depth_params["scale"] > 5 * depth_params["med_scale"]:
                    self.depth_reliable = False
                    self.depth_mask *= 0

                if depth_params["scale"] > 0:
                    self.invdepthmap = self.invdepthmap * depth_params["scale"] + depth_params["offset"]

            if self.invdepthmap.ndim != 2:
                self.invdepthmap = self.invdepthmap[..., 0]
            self.invdepthmap = torch.from_numpy(self.invdepthmap[None]).to(self.data_device)

        self.zfar = 100.0
        self.znear = 0.01

        self.trans = trans
        self.scale = scale

        self.world_view_transform = torch.tensor(getWorld2View2(R, T, trans, scale)).transpose(0, 1).cuda()
        cx_ndc = 0.0 if self.cx is None else 2.0 * self.cx / self.image_width - 1.0
        cy_ndc = 0.0 if self.cy is None else 2.0 * self.cy / self.image_height - 1.0
        self.projection_matrix = getProjectionMatrix(znear=self.znear, zfar=self.zfar, fovX=self.FoVx, fovY=self.FoVy,
                                                     cx_ndc=cx_ndc, cy_ndc=cy_ndc).transpose(0,1).cuda()
        self.full_proj_transform = (self.world_view_transform.unsqueeze(0).bmm(self.projection_matrix.unsqueeze(0))).squeeze(0)
        self.camera_center = self.world_view_transform.inverse()[3, :3]

    def injection_mask(self):
        """Boolean (H, W) disc of the injected sphere in this view, or None when
        the sphere is behind the camera; cached per camera."""
        if GT_INJECT is None:
            return None
        if getattr(self, "_inject_key", None) == id(GT_INJECT):
            return self._inject_mask
        cx, cy, cz = GT_INJECT["center"]
        c = torch.tensor([cx, cy, cz, 1.0], dtype=torch.float32)
        view = self.world_view_transform.detach().cpu().float()
        proj = self.full_proj_transform.detach().cpu().float()
        depth = float((c @ view)[2])
        mask = None
        if depth > 1e-3:
            clip = c @ proj
            ndc = clip[:2] / clip[3]
            u = float((ndc[0] + 1.0) * 0.5 * self.image_width)
            v = float((ndc[1] + 1.0) * 0.5 * self.image_height)
            focal = self.image_width / (2.0 * math.tan(self.FoVx * 0.5))
            r_px = GT_INJECT["radius"] * focal / depth
            ys = torch.arange(self.image_height, dtype=torch.float32)[:, None]
            xs = torch.arange(self.image_width, dtype=torch.float32)[None, :]
            mask = ((xs - u) ** 2 + (ys - v) ** 2) <= r_px ** 2
            if not bool(mask.any()):
                mask = None
        self._inject_key = id(GT_INJECT)
        self._inject_mask = mask
        return mask

    def _inject(self, img):
        mask = self.injection_mask()
        if mask is None:
            return img
        gain = 1.0 + GT_INJECT["amp"] * math.sin(2.0 * math.pi * (float(self.time) + GT_INJECT.get("phase", 0.0)))
        m = mask.to(img.device)
        img[:, m] = (img[:, m] * gain).clamp_(0.0, 1.0)
        return img

    @property
    def original_image(self):
        if self._gt_u8 is not None:
            img = self._gt_u8.float().div_(255.0)
        else:
            img = self._original_image
            if GT_INJECT is not None and img is not None:
                img = img.clone()
        if GT_INJECT is not None and img is not None:
            img = self._inject(img)
        return img

    @property
    def alpha_mask(self):
        if self._gt_u8 is not None:
            if self._alpha_u8 is None:
                return None
            return self._alpha_u8.float().div_(255.0)
        return self._alpha_mask
        
class MiniCam:
    def __init__(self, width, height, fovy, fovx, znear, zfar, world_view_transform, full_proj_transform):
        self.image_width = width
        self.image_height = height    
        self.FoVy = fovy
        self.FoVx = fovx
        self.znear = znear
        self.zfar = zfar
        self.world_view_transform = world_view_transform
        self.full_proj_transform = full_proj_transform
        view_inv = torch.inverse(self.world_view_transform)
        self.camera_center = view_inv[3][:3]

