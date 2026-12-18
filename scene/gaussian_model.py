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

import math
import torch
import numpy as np
from utils.general_utils import inverse_sigmoid, get_expon_lr_func, build_rotation
from torch import nn
import os
import json
from utils.system_utils import mkdir_p
from plyfile import PlyData, PlyElement
from utils.sh_utils import RGB2SH
from simple_knn._C import distCUDA2
from utils.graphics_utils import BasicPointCloud
from utils.general_utils import strip_symmetric, build_scaling_rotation, \
    build_rotation_4d, build_scaling_rotation_4d
from utils.fourdsh import (band_chain, band_rows, rest_coeff_count,
    rest_prefix_tensor, set_band_chain, BAND_CHAIN_4D, key_range, row_units)

try:
    from diff_gaussian_rasterization import SparseGaussianAdam
except:
    pass

class GaussianModel:

    def setup_functions(self):
        def build_covariance_from_scaling_rotation(scaling, scaling_modifier, rotation):
            L = build_scaling_rotation(scaling_modifier * scaling, rotation)
            actual_covariance = L @ L.transpose(1, 2)
            symm = strip_symmetric(actual_covariance)
            return symm

        def build_covariance_from_scaling_rotation_4d(scaling, scaling_modifier,
                                                      rotation_l, rotation_r, dt=0.0):
            # RT-4DGS: build the 4D covariance, then condition on time. The
            # sliced 3D covariance is cov11 - cov12 cov12^T / cov_t and the
            # mean drifts by (cov12 / cov_t) * dt.
            L = build_scaling_rotation_4d(scaling_modifier * scaling, rotation_l, rotation_r)
            actual_covariance = L @ L.transpose(1, 2)
            cov_11 = actual_covariance[:, :3, :3]
            cov_12 = actual_covariance[:, 0:3, 3:4]
            cov_t = actual_covariance[:, 3:4, 3:4]
            current_covariance = cov_11 - cov_12 @ cov_12.transpose(1, 2) / cov_t
            symm = strip_symmetric(current_covariance)
            if torch.is_tensor(dt) and dt.shape[1] > 1:
                mean_offset = (cov_12.squeeze(-1) / cov_t.squeeze(-1))[:, None, :] * dt[..., None]
                mean_offset = mean_offset[..., None]  # [num_pts, num_time, 3, 1]
            else:
                mean_offset = cov_12.squeeze(-1) / cov_t.squeeze(-1) * dt
            return symm, mean_offset.squeeze(-1)

        self.scaling_activation = torch.exp
        self.scaling_inverse_activation = torch.log

        if getattr(self, "rot_4d", False):
            self.covariance_activation = build_covariance_from_scaling_rotation_4d
        else:
            self.covariance_activation = build_covariance_from_scaling_rotation

        self.opacity_activation = torch.sigmoid
        self.inverse_opacity_activation = inverse_sigmoid

        self.rotation_activation = torch.nn.functional.normalize


    def __init__(self, sh_degree, optimizer_type="default",
                 gaussian_dim=3, time_duration=(0.0, 1.0), rot_4d=False,
                 sh_degree_t=0, t_init_fraction=-1.0):
        self.active_sh_degree = 0
        # Initial temporal extent as a fraction of the sequence; <=0 keeps
        # upstream's duration-dependent sqrt(duration/5).
        self.t_init_fraction = float(t_init_fraction)
        self.optimizer_type = optimizer_type
        self.max_sh_degree = sh_degree
        # 4D reconstruction (v5, RT-4DGS backbone): a Gaussian is a 4D
        # spatio-temporal ellipsoid; rendering slices it at the camera
        # timestamp inside the rt4d rasterizer. gaussian_dim == 3 keeps the
        # legacy static behavior everywhere.
        self.gaussian_dim = int(gaussian_dim)
        self.time_duration = tuple(time_duration)
        self.rot_4d = bool(rot_4d)
        if self.rot_4d:
            assert self.gaussian_dim == 4
        self.max_sh_degree_t = int(sh_degree_t)
        self.active_sh_degree_t = 0
        self._t = torch.empty(0)
        self._scaling_t = torch.empty(0)
        self._rotation_r = torch.empty(0)
        self.t_gradient_accum = torch.empty(0)
        # CSA band chain follows the model's appearance basis: the 4DSH
        # linearized chain [A1,A2,A3,T1,T2] (truncated to the active temporal
        # degree) on 4D models, the static 2l+1 ladder otherwise. Process-
        # global by design (one CSA-active model per process).
        if self.gaussian_dim == 4:
            set_band_chain(BAND_CHAIN_4D[:3 + self.max_sh_degree_t])
        else:
            set_band_chain(None)
        self._xyz = torch.empty(0)
        self._features_dc = torch.empty(0)
        self._features_rest = torch.empty(0)
        self._scaling = torch.empty(0)
        self._rotation = torch.empty(0)
        self._opacity = torch.empty(0)
        self.max_radii2D = torch.empty(0)
        self.xyz_gradient_accum = torch.empty(0)
        self.denom = torch.empty(0)
        self.optimizer = None
        self.shoptimizer = None      # FastGS backbone: separate Adam for _features_rest
        self.fastgs = False
        # Mip-Splatting filters (Yu et al., CVPR 2024) inside the FastGS kernel:
        # kernel_size < 0 keeps the fixed 0.3-pixel dilation; filter_3D is the
        # per-Gaussian 3D smoothing std computed from the training cameras.
        self.mip_kernel_size = -1.0
        self.mip_filter_3d = False
        self.filter_3D = None
        self.mip_cameras = None
        # CSA topology policy. When enabled, clones and every split child inherit
        # the parent's active SH level (and the coefficients already copied by
        # the densification path). This is used both by progressive-SH warm-up
        # and unbudgeted online growth. Capacity-neutral budgeted topology leaves
        # it disabled: clones start at SH0 and one split child preserves the
        # parent level.
        self.csa_topology_inherit = False
        self.percent_dense = 0
        self.spatial_lr_scale = 0
        # CSA (method_v4): per-point SH band d_i in {0..L}; None = CSA off.
        # Inactive rows of the dense _features_rest are held at exactly zero
        # (grads zeroed pre-step => Adam moments stay zero => values pinned).
        self.csa_levels = None
        # Split band-order ablation only: (N, 11) bool active-unit mask; the
        # kernel level csa_levels is then the covering chain level.
        self.csa_units = None
        self._csa_row_bands_cache = None
        # Dense CSA keeps the full SH tensor for rendering/checkpoints, but the
        # FastGS SH Adam can update only the coefficient rows that are active
        # under csa_levels.  The cache stores flattened (Gaussian, SH-row)
        # indices; it is rebuilt only after a level/topology/parameter change.
        self.fastgs_active_sh_adam = False
        self._csa_active_row_idx_cache = None
        self._csa_active_row_cache_key = None
        # Mixed-order storage (method_v4.tex 7.6): "dense" keeps the full
        # (N, R, 3) _features_rest; "packed" stores only the active prefix rows
        # in a CSR buffer _sh_packed (T, 3) with per-Gaussian offsets, so the
        # persistent parameter + Adam moments shrink to the active scalar count.
        self.csa_storage = "dense"
        self._sh_packed = None        # nn.Parameter (T, 3) active coeffs, CSR-packed
        self._sh_row_ptr = None       # (N+1,) long CSR offsets into _sh_packed
        self._sh_scatter_idx = None   # (T,) long flat dense targets for unpack
        self._sh_active_R = 0         # rest_coeff_count(active_sh_degree)
        self._csa_probe_rest = None   # transient full-width dense rest for the probe
        self._csa_probe_packed = None # CSR probe buffer (packed rasterizer path)
        self._csa_probe_levels = None
        self._csa_probe_row_ptr = None
        self._csa_probe_len_old = None
        self._csa_frest_lr = 0.0
        self.setup_functions()

    def _checkpoint_named_parameters(self):
        """Return every optimizer-owned parameter under a stable logical name."""
        named = {}
        seen_parameters = set()
        for optimizer_label, optimizer in (
                ("main", self.optimizer),
                ("sh", getattr(self, "shoptimizer", None))):
            if optimizer is None:
                continue
            for group in optimizer.param_groups:
                name = group.get("name")
                if not isinstance(name, str) or not name:
                    raise ValueError(
                        f"{optimizer_label} optimizer has an unnamed parameter group")
                params = group.get("params", ())
                if len(params) != 1:
                    raise ValueError(
                        f"checkpoint group '{name}' must own exactly one parameter")
                parameter = params[0]
                if name in named:
                    raise ValueError(f"duplicate checkpoint parameter name '{name}'")
                if id(parameter) in seen_parameters:
                    raise ValueError(
                        f"optimizer parameter is registered more than once ('{name}')")
                named[name] = parameter
                seen_parameters.add(id(parameter))

        exposure_optimizer = getattr(self, "exposure_optimizer", None)
        exposure_parameter = getattr(self, "_exposure", None)
        if exposure_optimizer is not None:
            exposure_parameters = [
                parameter
                for group in exposure_optimizer.param_groups
                for parameter in group.get("params", ())
            ]
            if len(exposure_parameters) != 1:
                raise ValueError(
                    "exposure optimizer must own exactly one parameter")
            if exposure_parameters[0] is not exposure_parameter:
                raise ValueError(
                    "exposure optimizer does not own GaussianModel._exposure")
            if id(exposure_parameter) in seen_parameters:
                raise ValueError("exposure parameter is registered more than once")
            named["exposure"] = exposure_parameter
        return named

    def _capture_pending_gradients(self):
        pending = {}
        for name, parameter in self._checkpoint_named_parameters().items():
            gradient = parameter.grad
            saved_gradient = None if gradient is None else gradient.detach()
            if name == "f_rest" and gradient is not None \
                    and self._csa_active_sh_adam_supported():
                # The fast path intentionally ignores inactive entries without
                # scanning the full gradient after every backward. Checkpoints
                # retain the stronger historical invariant, however: a resume
                # under either the fast path or stock dense Adam must never
                # carry counterfactual inactive gradients. Pay the mask cost
                # only at this persistence boundary and leave the live pending
                # accumulation buffer untouched.
                saved_gradient = gradient.detach().clone()
                saved_gradient.masked_fill_(
                    ~self.csa_row_mask().unsqueeze(-1), 0.0)
            pending[name] = {
                "shape": tuple(parameter.shape),
                "dtype": str(parameter.dtype),
                "device": str(parameter.device),
                # Parameter pickling and optimizer.state_dict() both omit .grad.
                # Ordinary params use a detached view because torch.save consumes
                # capture synchronously; active-row f_rest uses the sanitized
                # clone prepared above.
                "grad": saved_gradient,
            }
        return pending

    def _restore_pending_gradients(self, pending):
        if not isinstance(pending, dict):
            raise ValueError("checkpoint pending_gradients must be a dictionary")
        current = self._checkpoint_named_parameters()
        if set(pending) != set(current):
            missing = sorted(set(current) - set(pending))
            unexpected = sorted(set(pending) - set(current))
            raise ValueError(
                "checkpoint pending-gradient parameter names differ from the "
                f"current model (missing={missing}, unexpected={unexpected})")

        for name, parameter in current.items():
            entry = pending[name]
            if not isinstance(entry, dict):
                raise ValueError(
                    f"checkpoint pending-gradient entry '{name}' is not a dictionary")
            try:
                saved_shape = tuple(entry["shape"])
                saved_dtype = entry["dtype"]
                saved_device = entry["device"]
                gradient = entry["grad"]
            except KeyError as error:
                raise ValueError(
                    f"checkpoint pending-gradient entry '{name}' is missing "
                    f"{error.args[0]!r}") from error

            current_shape = tuple(parameter.shape)
            current_dtype = str(parameter.dtype)
            current_device = str(parameter.device)
            if saved_shape != current_shape:
                raise ValueError(
                    f"checkpoint gradient shape for '{name}' is {saved_shape}, "
                    f"current parameter shape is {current_shape}")
            if saved_dtype != current_dtype:
                raise ValueError(
                    f"checkpoint gradient dtype for '{name}' is {saved_dtype}, "
                    f"current parameter dtype is {current_dtype}")
            if saved_device != current_device:
                raise ValueError(
                    f"checkpoint gradient device for '{name}' is {saved_device}, "
                    f"current parameter device is {current_device}")

            if gradient is None:
                parameter.grad = None
                continue
            if not torch.is_tensor(gradient):
                raise ValueError(
                    f"checkpoint pending gradient for '{name}' is not a tensor")
            if tuple(gradient.shape) != current_shape:
                raise ValueError(
                    f"checkpoint pending gradient tensor for '{name}' has shape "
                    f"{tuple(gradient.shape)}, expected {current_shape}")
            if gradient.dtype != parameter.dtype:
                raise ValueError(
                    f"checkpoint pending gradient tensor for '{name}' has dtype "
                    f"{gradient.dtype}, expected {parameter.dtype}")
            if gradient.device != parameter.device:
                raise ValueError(
                    f"checkpoint pending gradient tensor for '{name}' is on "
                    f"{gradient.device}, expected {parameter.device}")
            parameter.grad = gradient.detach()

    @staticmethod
    def _validate_exposure_mapping(mapping, exposure_count):
        if mapping is None:
            return
        if not isinstance(mapping, dict):
            raise ValueError("checkpoint exposure_mapping must be a dictionary")
        if any(not isinstance(name, str) for name in mapping):
            raise ValueError("checkpoint exposure_mapping keys must be strings")
        indices = list(mapping.values())
        if any(isinstance(index, bool) or not isinstance(index, int)
               for index in indices):
            raise ValueError("checkpoint exposure_mapping values must be integers")
        if sorted(indices) != list(range(len(indices))):
            raise ValueError(
                "checkpoint exposure_mapping indices must be unique and contiguous")
        if len(indices) != exposure_count:
            raise ValueError(
                f"checkpoint has {exposure_count} exposure rows but "
                f"{len(indices)} mapped image names")

    def _bind_checkpoint_exposure(self, checkpoint_extras):
        """Install the saved exposure leaf before training_setup builds Adam."""
        saved_exposure = checkpoint_extras.get("exposure")
        if not torch.is_tensor(saved_exposure):
            raise ValueError("v4 checkpoint is missing its exposure tensor")
        current_exposure = getattr(self, "_exposure", None)
        if not torch.is_tensor(current_exposure):
            raise ValueError(
                "current scene has no exposure tensor to validate against")
        if tuple(saved_exposure.shape) != tuple(current_exposure.shape):
            raise ValueError(
                f"checkpoint exposure shape is {tuple(saved_exposure.shape)}, "
                f"current scene expects {tuple(current_exposure.shape)}")
        if saved_exposure.dtype != current_exposure.dtype:
            raise ValueError(
                f"checkpoint exposure dtype is {saved_exposure.dtype}, "
                f"current scene expects {current_exposure.dtype}")
        if saved_exposure.device != current_exposure.device:
            raise ValueError(
                f"checkpoint exposure device is {saved_exposure.device}, "
                f"current scene expects {current_exposure.device}")

        if "exposure_mapping" not in checkpoint_extras:
            raise ValueError("v4 checkpoint is missing exposure_mapping")
        saved_mapping = checkpoint_extras["exposure_mapping"]
        self._validate_exposure_mapping(saved_mapping, saved_exposure.shape[0])
        current_mapping = getattr(self, "exposure_mapping", None)
        if saved_mapping is not None and current_mapping is not None:
            if set(saved_mapping) != set(current_mapping):
                raise ValueError(
                    "checkpoint exposure image names differ from the current scene")
        if saved_mapping is not None:
            self.exposure_mapping = dict(saved_mapping)
        self._exposure = nn.Parameter(
            saved_exposure.detach().requires_grad_(True))

    # ---------------------------------------------------------------- Mip-Splatting
    @torch.no_grad()
    def compute_3D_filter(self, cameras):
        """Per-Gaussian 3D smoothing std (Mip-Splatting): the smallest sampling
        interval over the training cameras that see the point, 0.2**0.5 of the
        pixel footprint at the closest depth.  Canonical positions are used for
        the 4D model."""
        xyz = self.get_xyz
        n = xyz.shape[0]
        distance = torch.full((n,), 100000.0, device=xyz.device)
        valid_points = torch.zeros((n,), device=xyz.device, dtype=torch.bool)
        focal_length = 0.0
        for camera in cameras:
            R = torch.tensor(camera.R, device=xyz.device, dtype=torch.float32)
            T = torch.tensor(camera.T, device=xyz.device, dtype=torch.float32)
            xyz_cam = xyz @ R + T[None, :]
            focal_x = camera.image_width / (2.0 * math.tan(camera.FoVx * 0.5))
            focal_y = camera.image_height / (2.0 * math.tan(camera.FoVy * 0.5))
            valid_depth = xyz_cam[:, 2] > 0.2
            z = torch.clamp(xyz_cam[:, 2], min=0.001)
            x = xyz_cam[:, 0] / z * focal_x + camera.image_width / 2.0
            y = xyz_cam[:, 1] / z * focal_y + camera.image_height / 2.0
            in_screen = ((x >= -0.15 * camera.image_width) & (x <= 1.15 * camera.image_width)
                         & (y >= -0.15 * camera.image_height) & (y <= 1.15 * camera.image_height))
            valid = valid_depth & in_screen
            distance[valid] = torch.min(distance[valid], z[valid])
            valid_points |= valid
            focal_length = max(focal_length, focal_x)
        if valid_points.any():
            distance[~valid_points] = distance[valid_points].max()
        self.filter_3D = (distance / focal_length * (0.2 ** 0.5)).contiguous()
        return self.filter_3D

    def get_filter_3D(self):
        """Lazy per-Gaussian 3D filter, recomputed whenever the population
        changed (densification, pruning) or after it was invalidated."""
        n = self.get_xyz.shape[0]
        if self.filter_3D is None or self.filter_3D.shape[0] != n:
            if self.mip_cameras is None:
                raise RuntimeError("Mip 3D filter requested but no training cameras were bound (set model.mip_cameras)")
            self.compute_3D_filter(self.mip_cameras)
        return self.filter_3D

    def capture(self):
        # Keep the original 13 fields in place so checkpoints written before the
        # FastGS port remain readable.  FastGS-only state is appended as a
        # versioned dictionary rather than inserted into the legacy tuple.
        packed = self.csa_storage == "packed"
        checkpoint_extras = {
            "version": 4,
            # 4D (v5): absent/None in 3D checkpoints, so they stay readable
            # by pre-4D code and vice versa.
            "gaussian_dim": self.gaussian_dim,
            "t": self._t if self.gaussian_dim == 4 else None,
            "scaling_t": self._scaling_t if self.gaussian_dim == 4 else None,
            "rotation_r": self._rotation_r if self.rot_4d else None,
            "t_gradient_accum": (
                self.t_gradient_accum if self.gaussian_dim == 4 else None),
            "active_sh_degree_t": self.active_sh_degree_t,
            "mip_kernel_size": float(getattr(self, "mip_kernel_size", -1.0)),
            "mip_filter_3d": bool(getattr(self, "mip_filter_3d", False)),
            "xyz_gradient_accum_abs": (
                getattr(self, "xyz_gradient_accum_abs", None)
                if getattr(self, "fastgs", False) else None
            ),
            "shoptimizer": (
                self.shoptimizer.state_dict()
                if getattr(self, "shoptimizer", None) is not None else None
            ),
            "exposure": self._exposure.detach(),
            "exposure_optimizer": self.exposure_optimizer.state_dict(),
            "exposure_mapping": (
                dict(self.exposure_mapping)
                if getattr(self, "exposure_mapping", None) is not None else None
            ),
            "pending_gradients": self._capture_pending_gradients(),
            "csa_topology_inherit": bool(self.csa_topology_inherit),
            "csa_storage": self.csa_storage,
            # Optimizer state_dicts contain moments, not parameter values.  A
            # packed checkpoint therefore has to carry the CSR parameter itself;
            # levels deterministically rebuild every addressing index.
            "sh_packed": (
                self._sh_packed.detach()
                if packed and self._sh_packed is not None else None
            ),
            "packed_levels": (
                self.csa_levels.detach()
                if packed and self.csa_levels is not None else None
            ),
            "sh_row_ptr": (
                self._sh_row_ptr.detach()
                if packed and self._sh_row_ptr is not None else None
            ),
            "sh_active_R": int(self._sh_active_R) if packed else None,
        }
        return (
            self.active_sh_degree,
            self._xyz,
            self._features_dc,
            self._features_rest,
            self._scaling,
            self._rotation,
            self._opacity,
            self.max_radii2D,
            self.xyz_gradient_accum,
            self.denom,
            self.optimizer.state_dict(),
            self.spatial_lr_scale,
            # CSA (method_v4): the per-point band mask must travel with the
            # dense _features_rest, or a --start_checkpoint resume restores
            # nonzero higher-band rows without the mask that pins them,
            # silently breaking the inactive-rows-are-zero invariant.
            self.csa_levels,
            checkpoint_extras,
        )

    def restore(self, model_args, training_args):
        # Trailing csa_levels is absent in pre-CSA / vanilla checkpoints.
        (self.active_sh_degree,
        self._xyz,
        self._features_dc,
        self._features_rest,
        self._scaling,
        self._rotation,
        self._opacity,
        self.max_radii2D,
        xyz_gradient_accum,
        denom,
        opt_dict,
        self.spatial_lr_scale,
        *csa_state) = model_args
        # Only overwrite csa_levels if the checkpoint carried it; otherwise
        # keep whatever the pre-restore CSA init established (None when CSA
        # is off) so a vanilla resume stays vanilla and a CSA resume from a
        # legacy checkpoint doesn't crash.
        checkpoint_extras = {}
        if csa_state:
            self.csa_levels = csa_state[0]
            if len(csa_state) > 1 and isinstance(csa_state[1], dict):
                checkpoint_extras = csa_state[1]
        stored_storage = checkpoint_extras.get("csa_storage")
        if stored_storage in ("dense", "packed"):
            self.csa_storage = stored_storage
        if self.csa_storage == "packed" and stored_storage == "packed":
            packed_values = checkpoint_extras.get("sh_packed")
            packed_levels = checkpoint_extras.get("packed_levels")
            if self.csa_levels is None:
                self.csa_levels = packed_levels
            elif packed_levels is not None and not torch.equal(
                    self.csa_levels.to("cpu"), packed_levels.to("cpu")):
                raise ValueError("packed checkpoint level metadata is inconsistent")
            if self.csa_levels is None or packed_values is None:
                raise ValueError("packed checkpoint is missing levels or SH values")
            device = self._features_dc.device
            self.csa_levels = self.csa_levels.to(device=device, dtype=torch.uint8)
            self._features_rest = torch.empty(0, device=device)
            self._sh_packed = nn.Parameter(
                packed_values.detach().to(device=device).requires_grad_(True))
            self._csa_build_index()
            expected = int(self._sh_row_ptr[-1].item())
            if int(self._sh_packed.shape[0]) != expected:
                raise ValueError(
                    f"packed checkpoint has {self._sh_packed.shape[0]} SH rows, "
                    f"levels require {expected}")
            saved_row_ptr = checkpoint_extras.get("sh_row_ptr")
            if saved_row_ptr is not None and not torch.equal(
                    self._sh_row_ptr.to("cpu"), saved_row_ptr.to("cpu")):
                raise ValueError("packed checkpoint row_ptr metadata is inconsistent")
            saved_active_R = checkpoint_extras.get("sh_active_R")
            if saved_active_R is not None and int(saved_active_R) != self._sh_active_R:
                raise ValueError("packed checkpoint active SH width is inconsistent")
        checkpoint_version = int(checkpoint_extras.get("version", 0))
        if checkpoint_version > 4:
            raise ValueError(
                f"unsupported Gaussian checkpoint version {checkpoint_version}")
        # 4D (v5): dimensionality is a model property fixed at construction;
        # a checkpoint from the other dimensionality is a configuration error,
        # not something to coerce silently. Check before any other binding so
        # the mismatch is reported as what it is.
        stored_dim = int(checkpoint_extras.get("gaussian_dim", 3) or 3)
        if stored_dim != self.gaussian_dim:
            raise ValueError(
                f"checkpoint has gaussian_dim={stored_dim}, model was built "
                f"with gaussian_dim={self.gaussian_dim}")
        if checkpoint_version >= 4:
            self._bind_checkpoint_exposure(checkpoint_extras)
        if self.gaussian_dim == 4:
            self._t = checkpoint_extras["t"]
            self._scaling_t = checkpoint_extras["scaling_t"]
            if self.rot_4d:
                self._rotation_r = checkpoint_extras["rotation_r"]
            self.active_sh_degree_t = int(
                checkpoint_extras.get("active_sh_degree_t", 0))
        self.mip_kernel_size = float(checkpoint_extras.get("mip_kernel_size", -1.0))
        self.mip_filter_3d = bool(checkpoint_extras.get("mip_filter_3d", False))
        self.training_setup(training_args)
        self.xyz_gradient_accum = xyz_gradient_accum
        self.denom = denom
        if self.gaussian_dim == 4:
            stored_t_accum = checkpoint_extras.get("t_gradient_accum")
            if stored_t_accum is not None:
                self.t_gradient_accum = stored_t_accum
        self.optimizer.load_state_dict(opt_dict)
        abs_accum = checkpoint_extras.get("xyz_gradient_accum_abs")
        if getattr(self, "fastgs", False) and abs_accum is not None:
            self.xyz_gradient_accum_abs = abs_accum.to(self._xyz.device)
        shopt_dict = checkpoint_extras.get("shoptimizer")
        if self.shoptimizer is not None and shopt_dict is not None:
            self.shoptimizer.load_state_dict(shopt_dict)
        exposure_opt_dict = checkpoint_extras.get("exposure_optimizer")
        if checkpoint_version >= 4:
            if exposure_opt_dict is None:
                raise ValueError(
                    "v4 checkpoint is missing exposure optimizer state")
            self.exposure_optimizer.load_state_dict(exposure_opt_dict)
        self.csa_topology_inherit = bool(
            checkpoint_extras.get("csa_topology_inherit", False))
        if self.csa_levels is not None:
            # Re-assert the mask the checkpoint was trained under: the
            # restored dense tensor may hold nonzero inactive rows, and
            # csa_zero_inactive_grads only pins grads, never existing values.
            level_device = (self._features_dc.device if self.csa_storage == "packed"
                            else self._features_rest.device)
            self.csa_levels = self.csa_levels.to(level_device)
            self._csa_row_bands_cache = None
            self._csa_invalidate_active_row_cache()
            if self.csa_storage == "packed":
                # Refresh derived CSR tensors on the final levels device.  The
                # parameter object installed above is already owned by
                # shoptimizer because training_setup saw it before construction.
                self._csa_build_index()
            else:
                self.csa_apply_value_mask()
                # Sanitize checkpoints produced before FastGS routed the warm
                # rank-cut to shoptimizer: stale Adam history would otherwise
                # regenerate masked values on the first resumed step.
                self.csa_zero_inactive_moments()
        if checkpoint_version >= 4:
            if "pending_gradients" not in checkpoint_extras:
                raise ValueError("v4 checkpoint is missing pending gradients")
            self._restore_pending_gradients(
                checkpoint_extras["pending_gradients"])
            if self.csa_levels is not None:
                # A checkpoint is a compatibility boundary: sanitize even when
                # active-row Adam is enabled so active->stock resumes preserve
                # the original inactive-gradient invariant.
                self.csa_zero_inactive_grads(force=True)

    @property
    def get_scaling(self):
        return self.scaling_activation(self._scaling)

    @property
    def get_scaling_t(self):
        return self.scaling_activation(self._scaling_t)

    @property
    def get_scaling_xyzt(self):
        return self.scaling_activation(torch.cat([self._scaling, self._scaling_t], dim=1))

    @property
    def get_rotation(self):
        return self.rotation_activation(self._rotation)

    @property
    def get_rotation_r(self):
        return self.rotation_activation(self._rotation_r)

    @property
    def get_t(self):
        return self._t

    @property
    def get_xyzt(self):
        return torch.cat([self._xyz, self._t], dim=1)

    @property
    def get_max_sh_channels(self):
        # RT-4DGS 4DSH layout: (L+1)^2 angular channels replicated once per
        # temporal Fourier band (constant band k=0 first).
        if self.gaussian_dim == 3:
            return (self.max_sh_degree + 1) ** 2
        return (self.max_sh_degree + 1) ** 2 * (self.max_sh_degree_t + 1)

    @property
    def csa_chain_cap(self):
        """Highest allocatable CSA band level under this model's basis."""
        if self.gaussian_dim == 4:
            return 3 + self.max_sh_degree_t
        return self.max_sh_degree

    @property
    def csa_active_level(self):
        """Currently active band level (linearized on the 4D chain)."""
        if self.gaussian_dim == 4 and self.active_sh_degree >= 3:
            return self.active_sh_degree + self.active_sh_degree_t
        return self.active_sh_degree

    def get_cov_t(self, scaling_modifier=1):
        if self.rot_4d:
            L = build_scaling_rotation_4d(scaling_modifier * self.get_scaling_xyzt,
                                          self._rotation, self._rotation_r)
            actual_covariance = L @ L.transpose(1, 2)
            return actual_covariance[:, 3, 3].unsqueeze(1)
        return self.get_scaling_t * scaling_modifier

    def get_marginal_t(self, timestamp, scaling_modifier=1):
        sigma = self.get_cov_t(scaling_modifier)
        return torch.exp(-0.5 * (self.get_t - timestamp) ** 2 / sigma)

    def get_current_covariance_and_mean_offset(self, scaling_modifier=1, timestamp=0.0):
        return self.covariance_activation(self.get_scaling_xyzt, scaling_modifier,
                                          self._rotation,
                                          self._rotation_r,
                                          dt=timestamp - self.get_t)

    @property
    def get_xyz(self):
        return self._xyz
    
    @property
    def get_features(self):
        features_dc = self._features_dc
        features_rest = self.get_features_rest
        return torch.cat((features_dc, features_rest), dim=1)

    @property
    def get_features_dc(self):
        return self._features_dc

    @property
    def get_features_rest(self):
        if self.csa_storage == "packed":
            if self._csa_probe_rest is not None:
                return self._csa_probe_rest      # probe attaches next bands
            return self._csa_unpack_to_dense()
        gate = getattr(self, "band_gate", None)  # learned-mask baseline only
        if gate is not None:
            return self._features_rest * gate()
        return self._features_rest
    
    @property
    def get_opacity(self):
        return self.opacity_activation(self._opacity)
    
    @property
    def get_exposure(self):
        return self._exposure

    def get_exposure_from_name(self, image_name):
        if self.pretrained_exposures is None:
            return self._exposure[self.exposure_mapping[image_name]]
        else:
            return self.pretrained_exposures[image_name]
    
    def get_covariance(self, scaling_modifier = 1):
        return self.covariance_activation(self.get_scaling, scaling_modifier, self._rotation)

    def _csa_apply_active_level(self, level):
        """Write a linearized band level into the active degree fields.

        On the 4D chain levels 4..5 are temporal blocks, carried by
        active_sh_degree_t; the angular degree saturates at 3."""
        if self.gaussian_dim == 4:
            self.active_sh_degree = min(int(level), 3)
            self.active_sh_degree_t = max(0, int(level) - 3)
        else:
            self.active_sh_degree = int(level)

    def oneupSHdegree(self):
        if self.active_sh_degree < self.max_sh_degree:
            self.active_sh_degree += 1
        elif self.max_sh_degree_t and self.active_sh_degree_t < self.max_sh_degree_t:
            # RT-4DGS: after the angular bands are all active, activate the
            # temporal Fourier bands one at a time.
            self.active_sh_degree_t += 1

    def create_from_pcd(self, pcd : BasicPointCloud, cam_infos : int, spatial_lr_scale : float):
        self.spatial_lr_scale = spatial_lr_scale
        fused_point_cloud = torch.tensor(np.asarray(pcd.points)).float().cuda()
        fused_color = RGB2SH(torch.tensor(np.asarray(pcd.colors)).float().cuda())
        features = torch.zeros((fused_color.shape[0], 3, self.get_max_sh_channels)).float().cuda()
        features[:, :3, 0 ] = fused_color
        features[:, 3:, 1:] = 0.0

        print("Number of points at initialisation : ", fused_point_cloud.shape[0])

        dist2 = torch.clamp_min(distCUDA2(torch.from_numpy(np.asarray(pcd.points)).float().cuda()), 0.0000001)
        scales = torch.log(torch.sqrt(dist2))[...,None].repeat(1, 3)
        rots = torch.zeros((fused_point_cloud.shape[0], 4), device="cuda")
        rots[:, 0] = 1

        opacities = self.inverse_opacity_activation(0.1 * torch.ones((fused_point_cloud.shape[0], 1), dtype=torch.float, device="cuda"))

        self._xyz = nn.Parameter(fused_point_cloud.requires_grad_(True))
        self._features_dc = nn.Parameter(features[:,:,0:1].transpose(1, 2).contiguous().requires_grad_(True))
        self._features_rest = nn.Parameter(features[:,:,1:].transpose(1, 2).contiguous().requires_grad_(True))
        self._scaling = nn.Parameter(scales.requires_grad_(True))
        self._rotation = nn.Parameter(rots.requires_grad_(True))
        self._opacity = nn.Parameter(opacities.requires_grad_(True))
        self.max_radii2D = torch.zeros((self.get_xyz.shape[0]), device="cuda")

        if self.gaussian_dim == 4:
            # RT-4DGS init: random pcd carries no timestamps, so seed the
            # temporal means uniformly over a slightly padded duration and
            # give every Gaussian a fifth of the sequence as temporal extent.
            duration = self.time_duration[1] - self.time_duration[0]
            fused_times = (torch.rand(fused_point_cloud.shape[0], 1, device="cuda")
                           * 1.2 - 0.1) * duration + self.time_duration[0]
            # Upstream sets sigma_t = sqrt(duration/5), which is NOT linear in
            # the duration: on their 10-second N3DV configs that is 14% of the
            # sequence, but on a duration normalized to 1 the same expression
            # gives 45% -- every Gaussian starts spanning half the video.
            # t_init_fraction pins the relative extent instead.
            if self.t_init_fraction > 0.0:
                dist_t = torch.zeros_like(fused_times) \
                    + (self.t_init_fraction * duration) ** 2
            else:
                dist_t = torch.zeros_like(fused_times) + duration / 5
            scales_t = torch.log(torch.sqrt(dist_t))
            self._t = nn.Parameter(fused_times.requires_grad_(True))
            self._scaling_t = nn.Parameter(scales_t.requires_grad_(True))
            if self.rot_4d:
                rots_r = torch.zeros((fused_point_cloud.shape[0], 4), device="cuda")
                rots_r[:, 0] = 1
                self._rotation_r = nn.Parameter(rots_r.requires_grad_(True))
        self.exposure_mapping = {cam_info.image_name: idx for idx, cam_info in enumerate(cam_infos)}
        self.pretrained_exposures = None
        exposure = torch.eye(3, 4, device="cuda")[None].repeat(len(cam_infos), 1, 1)
        self._exposure = nn.Parameter(exposure.requires_grad_(True))
        self._csa_invalidate_active_row_cache()

    def training_setup(self, training_args):
        self.percent_dense = training_args.percent_dense
        self.xyz_gradient_accum = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.denom = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")

        # FastGS backbone: AbsGS-style second gradient accumulator, and
        # _features_rest gets its own optimizer so it can be stepped on a
        # different schedule (see optimizer_step).
        self.backbone = str(getattr(training_args, "backbone", "3dgs"))
        if self.backbone == "fastgs":
            self.backbone = "flash4dgs"
        self.fastgs = self.backbone in ("flash4dgs", "fastgs")
        self.fastgs_unstride_sh = bool(getattr(training_args, "fastgs_unstride_sh", False))
        self.fastgs_stride_geometry = not bool(
            getattr(training_args, "fastgs_unstride_geometry", False))
        self.fastgs_active_sh_adam = bool(
            getattr(training_args, "fastgs_active_sh_adam", False))
        self.fastgs_mult = float(getattr(training_args, "mult", 0.5))
        if self.fastgs:
            self.xyz_gradient_accum_abs = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")

        self._csa_frest_lr = (training_args.highfeature_lr / 20.0 if self.fastgs
                              else training_args.feature_lr / 20.0)
        if self.csa_storage == "packed":
            # f_rest is the CSR buffer _sh_packed (built by csa_init); densify
            # never touches it (empty while levels are 0), growth manages it.
            if self._sh_packed is None:
                self._sh_packed = nn.Parameter(torch.zeros(0, 3, device="cuda"))
            frest_param = self._sh_packed
        else:
            frest_param = self._features_rest

        dc_lr = training_args.lowfeature_lr if self.fastgs else training_args.feature_lr
        l = [
            {'params': [self._xyz], 'lr': training_args.position_lr_init * self.spatial_lr_scale, "name": "xyz"},
            {'params': [self._features_dc], 'lr': dc_lr, "name": "f_dc"},
            {'params': [frest_param], 'lr': self._csa_frest_lr, "name": "f_rest"},
            {'params': [self._opacity], 'lr': training_args.opacity_lr, "name": "opacity"},
            {'params': [self._scaling], 'lr': training_args.scaling_lr, "name": "scaling"},
            {'params': [self._rotation], 'lr': training_args.rotation_lr, "name": "rotation"}
        ]
        if self.gaussian_dim == 4:
            # RT-4DGS groups; position_t_lr_init < 0 falls back to position lr.
            t_lr = float(getattr(training_args, "position_t_lr_init", -1.0))
            if t_lr < 0:
                t_lr = training_args.position_lr_init
            self.t_gradient_accum = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
            l.append({'params': [self._t], 'lr': t_lr * self.spatial_lr_scale, "name": "t"})
            l.append({'params': [self._scaling_t], 'lr': training_args.scaling_lr, "name": "scaling_t"})
            if self.rot_4d:
                l.append({'params': [self._rotation_r], 'lr': training_args.rotation_lr, "name": "rotation_r"})
        sh_group = None
        if self.fastgs and self.optimizer_type == "default":
            # FastGS splits SH rest into its own Adam. Keep the group NAME
            # "f_rest" so every CSA lookup still matches; frest_optimizer()
            # routes those lookups to this optimizer.
            sh_group = [g for g in l if g["name"] == "f_rest"]
            l = [g for g in l if g["name"] != "f_rest"]

        if self.optimizer_type == "default":
            self.optimizer = torch.optim.Adam(l, lr=0.0, eps=1e-15)
            self.shoptimizer = (torch.optim.Adam(sh_group, lr=0.0, eps=1e-15)
                                if sh_group is not None else None)
        elif self.optimizer_type == "sparse_adam":
            try:
                self.optimizer = SparseGaussianAdam(l, lr=0.0, eps=1e-15)
            except:
                # A special version of the rasterizer is required to enable sparse adam
                self.optimizer = torch.optim.Adam(l, lr=0.0, eps=1e-15)
            self.shoptimizer = None

        self.exposure_optimizer = torch.optim.Adam([self._exposure])
        self._csa_invalidate_active_row_cache()

        # train.py resolves the -1 default (follow --iterations); a caller that
        # builds the options itself gets the 30000 of before.
        lr_max_steps = int(training_args.position_lr_max_steps)
        self.xyz_scheduler_args = get_expon_lr_func(lr_init=training_args.position_lr_init*self.spatial_lr_scale,
                                                    lr_final=training_args.position_lr_final*self.spatial_lr_scale,
                                                    lr_delay_mult=training_args.position_lr_delay_mult,
                                                    max_steps=lr_max_steps if lr_max_steps > 0 else 30_000)
        
        self.exposure_scheduler_args = get_expon_lr_func(training_args.exposure_lr_init, training_args.exposure_lr_final,
                                                        lr_delay_steps=training_args.exposure_lr_delay_steps,
                                                        lr_delay_mult=training_args.exposure_lr_delay_mult,
                                                        max_steps=training_args.iterations)

    def optimizer_step(self, iteration):
        """One optimization step under the active backbone.

        3dgs: plain step every iteration.

        fastgs: FastGS's stand-in for Taming-3DGS sparse Adam -- the main
        optimizer steps every iteration up to 15k and then only every 32 (to
        20k) / 64 iterations, and the SH optimizer every 16 iterations early on.

        That schedule is hostile to CSA on long runs: a band promoted at 20k
        receives roughly 150 Adam steps instead of ~10k and
        "promote, then let it train" stops being true. Passing
        --fastgs_unstride_sh steps the SH optimizer every iteration while the
        geometry side keeps FastGS's schedule, which is what makes the speedup
        and CSA compatible. Any CSA-on-FastGS comparison that leaves it off is
        measuring the optimizer schedule, not the allocation.
        """
        if not getattr(self, "fastgs", False):
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)
            return

        sh = getattr(self, "shoptimizer", None)
        stride_sh = not getattr(self, "fastgs_unstride_sh", False)

        if iteration <= 15000:
            main_now, sh_now = True, (iteration % 16 == 0)
        elif iteration <= 20000:
            main_now = sh_now = (iteration % 32 == 0)
        else:
            main_now = sh_now = (iteration % 64 == 0)
        if sh is not None and not stride_sh:
            sh_now = True
        # 4D: the strided schedule assumes geometry has converged by 15k,
        # which holds for static scenes but starves the temporal parameters
        # (t, rotors, scales_t) and any late-densified points on dynamic
        # data -- they would receive ~470 steps instead of 15k.
        if not getattr(self, "fastgs_stride_geometry", True):
            main_now = True

        if main_now:
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)
        if sh is not None and sh_now:
            if not self._csa_active_sh_adam_step():
                sh.step()
            sh.zero_grad(set_to_none=True)

    def update_learning_rate(self, iteration):
        ''' Learning rate scheduling per step '''
        if self.pretrained_exposures is None:
            for param_group in self.exposure_optimizer.param_groups:
                param_group['lr'] = self.exposure_scheduler_args(iteration)

        for param_group in self.optimizer.param_groups:
            if param_group["name"] == "xyz":
                lr = self.xyz_scheduler_args(iteration)
                param_group['lr'] = lr
                return lr

    def construct_list_of_attributes(self):
        l = ['x', 'y', 'z', 'nx', 'ny', 'nz']
        # All channels except the 3 DC
        for i in range(self._features_dc.shape[1]*self._features_dc.shape[2]):
            l.append('f_dc_{}'.format(i))
        rest_cols = (rest_coeff_count(self.max_sh_degree) * 3
                     if self.csa_storage == "packed"
                     else self._features_rest.shape[1]*self._features_rest.shape[2])
        for i in range(rest_cols):
            l.append('f_rest_{}'.format(i))
        l.append('opacity')
        for i in range(self._scaling.shape[1]):
            l.append('scale_{}'.format(i))
        for i in range(self._rotation.shape[1]):
            l.append('rot_{}'.format(i))
        if self.gaussian_dim == 4:
            # 4D fields under prefixes that no legacy startswith() pattern
            # ('scale_', 'rot') can accidentally match.
            l.append('t_mean')
            l.append('t_scale')
            if self.rot_4d:
                for i in range(self._rotation_r.shape[1]):
                    l.append('rquat_{}'.format(i))
        return l

    def save_ply(self, path):
        mkdir_p(os.path.dirname(path))

        xyz = self._xyz.detach().cpu().numpy()
        normals = np.zeros_like(xyz)
        f_dc = self._features_dc.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
        rest_tensor = self.csa_dense_rest_for_save() if self.csa_storage == "packed" else self._features_rest
        f_rest = rest_tensor.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
        opacities = self._opacity.detach().cpu().numpy()
        scale = self._scaling.detach().cpu().numpy()
        rotation = self._rotation.detach().cpu().numpy()

        dtype_full = [(attribute, 'f4') for attribute in self.construct_list_of_attributes()]

        columns = [xyz, normals, f_dc, f_rest, opacities, scale, rotation]
        if self.gaussian_dim == 4:
            columns.append(self._t.detach().cpu().numpy())
            columns.append(self._scaling_t.detach().cpu().numpy())
            if self.rot_4d:
                columns.append(self._rotation_r.detach().cpu().numpy())

        elements = np.empty(xyz.shape[0], dtype=dtype_full)
        attributes = np.concatenate(columns, axis=1)
        elements[:] = list(map(tuple, attributes))
        el = PlyElement.describe(elements, 'vertex')
        PlyData([el]).write(path)

    def reset_opacity(self):
        opacities_new = self.inverse_opacity_activation(torch.min(self.get_opacity, torch.ones_like(self.get_opacity)*0.01))
        optimizable_tensors = self.replace_tensor_to_optimizer(opacities_new, "opacity")
        self._opacity = optimizable_tensors["opacity"]

    def decay_opacity(self, val=0.9995):
        """StopThePop (Radl et al. 2024) opacity decay: multiply every opacity by ``val``
        (applied every 50 iterations during densification in place of the periodic
        reset), so low-contribution Gaussians drift below the prune threshold."""
        opacities_new = self.inverse_opacity_activation(self.get_opacity * val)
        optimizable_tensors = self.replace_tensor_to_optimizer(opacities_new, "opacity")
        self._opacity = optimizable_tensors["opacity"]

    def load_ply(self, path, use_train_test_exp = False):
        plydata = PlyData.read(path)
        if use_train_test_exp:
            exposure_file = os.path.join(os.path.dirname(path), os.pardir, os.pardir, "exposure.json")
            if os.path.exists(exposure_file):
                with open(exposure_file, "r") as f:
                    exposures = json.load(f)
                self.pretrained_exposures = {image_name: torch.FloatTensor(exposures[image_name]).requires_grad_(False).cuda() for image_name in exposures}
                print(f"Pretrained exposures loaded.")
            else:
                print(f"No exposure to be loaded at {exposure_file}")
                self.pretrained_exposures = None

        xyz = np.stack((np.asarray(plydata.elements[0]["x"]),
                        np.asarray(plydata.elements[0]["y"]),
                        np.asarray(plydata.elements[0]["z"])),  axis=1)
        opacities = np.asarray(plydata.elements[0]["opacity"])[..., np.newaxis]

        features_dc = np.zeros((xyz.shape[0], 3, 1))
        features_dc[:, 0, 0] = np.asarray(plydata.elements[0]["f_dc_0"])
        features_dc[:, 1, 0] = np.asarray(plydata.elements[0]["f_dc_1"])
        features_dc[:, 2, 0] = np.asarray(plydata.elements[0]["f_dc_2"])

        extra_f_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("f_rest_")]
        extra_f_names = sorted(extra_f_names, key = lambda x: int(x.split('_')[-1]))
        assert len(extra_f_names) == 3 * (self.get_max_sh_channels - 1)
        features_extra = np.zeros((xyz.shape[0], len(extra_f_names)))
        for idx, attr_name in enumerate(extra_f_names):
            features_extra[:, idx] = np.asarray(plydata.elements[0][attr_name])
        # Reshape (P,F*SH_coeffs) to (P, F, SH_coeffs except DC)
        features_extra = features_extra.reshape((features_extra.shape[0], 3, self.get_max_sh_channels - 1))

        scale_names = [p.name for p in plydata.elements[0].properties
                       if p.name.startswith("scale_") and not p.name.startswith("scale_t")]
        scale_names = sorted(scale_names, key = lambda x: int(x.split('_')[-1]))
        scales = np.zeros((xyz.shape[0], len(scale_names)))
        for idx, attr_name in enumerate(scale_names):
            scales[:, idx] = np.asarray(plydata.elements[0][attr_name])

        rot_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("rot_")]
        rot_names = sorted(rot_names, key = lambda x: int(x.split('_')[-1]))
        rots = np.zeros((xyz.shape[0], len(rot_names)))
        for idx, attr_name in enumerate(rot_names):
            rots[:, idx] = np.asarray(plydata.elements[0][attr_name])

        self._xyz = nn.Parameter(torch.tensor(xyz, dtype=torch.float, device="cuda").requires_grad_(True))
        self._features_dc = nn.Parameter(torch.tensor(features_dc, dtype=torch.float, device="cuda").transpose(1, 2).contiguous().requires_grad_(True))
        self._features_rest = nn.Parameter(torch.tensor(features_extra, dtype=torch.float, device="cuda").transpose(1, 2).contiguous().requires_grad_(True))
        self._opacity = nn.Parameter(torch.tensor(opacities, dtype=torch.float, device="cuda").requires_grad_(True))
        self._scaling = nn.Parameter(torch.tensor(scales, dtype=torch.float, device="cuda").requires_grad_(True))
        self._rotation = nn.Parameter(torch.tensor(rots, dtype=torch.float, device="cuda").requires_grad_(True))

        if self.gaussian_dim == 4:
            if "t_mean" not in plydata.elements[0].data.dtype.names:
                raise ValueError(
                    "gaussian_dim=4 model cannot load a 3D PLY: missing t_mean")
            t = np.asarray(plydata.elements[0]["t_mean"])[..., np.newaxis]
            t_scale = np.asarray(plydata.elements[0]["t_scale"])[..., np.newaxis]
            self._t = nn.Parameter(torch.tensor(t, dtype=torch.float, device="cuda").requires_grad_(True))
            self._scaling_t = nn.Parameter(torch.tensor(t_scale, dtype=torch.float, device="cuda").requires_grad_(True))
            if self.rot_4d:
                rquat_names = sorted(
                    [p.name for p in plydata.elements[0].properties if p.name.startswith("rquat_")],
                    key=lambda x: int(x.split('_')[-1]))
                rquats = np.zeros((xyz.shape[0], len(rquat_names)))
                for idx, attr_name in enumerate(rquat_names):
                    rquats[:, idx] = np.asarray(plydata.elements[0][attr_name])
                self._rotation_r = nn.Parameter(torch.tensor(rquats, dtype=torch.float, device="cuda").requires_grad_(True))
            self.active_sh_degree_t = self.max_sh_degree_t

        self.active_sh_degree = self.max_sh_degree
        self._csa_invalidate_active_row_cache()

    def load_packed(self, path, use_train_test_exp=False):
        """Load a packed mixed-order CPS model written by scripts/export_cps_model.py.

        Mirrors load_ply, but the non-DC coefficients arrive as the CSR buffer
        holding only the active prefixes, so the resident SH tensor is the
        active-scalar count rather than N*rest_coeff_count(L).  row_ptr is
        recomputed from the degree map, which fully determines it.
        """
        if use_train_test_exp:
            exposure_file = os.path.join(os.path.dirname(path), os.pardir, os.pardir, "exposure.json")
            if os.path.exists(exposure_file):
                with open(exposure_file, "r") as f:
                    exposures = json.load(f)
                self.pretrained_exposures = {image_name: torch.FloatTensor(exposures[image_name]).requires_grad_(False).cuda() for image_name in exposures}
                print(f"Pretrained exposures loaded.")
            else:
                print(f"No exposure to be loaded at {exposure_file}")
                self.pretrained_exposures = None

        d = np.load(path)
        f = lambda a: torch.tensor(np.asarray(a), dtype=torch.float, device="cuda")
        self._xyz = nn.Parameter(f(d["xyz"]).requires_grad_(True))
        self._features_dc = nn.Parameter(f(d["dc"]).unsqueeze(1).contiguous().requires_grad_(True))
        self._opacity = nn.Parameter(f(d["opacity"]).requires_grad_(True))
        self._scaling = nn.Parameter(f(d["scale"]).requires_grad_(True))
        self._rotation = nn.Parameter(f(d["rot"]).requires_grad_(True))
        if self.gaussian_dim == 4 and "t_mean" in d:
            self._t = nn.Parameter(f(d["t_mean"]).requires_grad_(True))
            self._scaling_t = nn.Parameter(f(d["t_scale"]).requires_grad_(True))
            if self.rot_4d and "rquat" in d:
                self._rotation_r = nn.Parameter(f(d["rquat"]).requires_grad_(True))
        self._features_rest = torch.empty(0)

        self.csa_storage = "packed"
        self.csa_levels = torch.tensor(np.asarray(d["levels"]), dtype=torch.uint8, device="cuda")
        self._csa_build_index()          # row_ptr / scatter targets / active_sh_degree
        packed = f(d["sh_packed"])       # fp16 exports widen to fp32 here
        expected = int(self._sh_row_ptr[-1].item())
        assert packed.shape[0] == expected, \
            f"packed rows {packed.shape[0]} != rows implied by degree map {expected}"
        self._sh_packed = nn.Parameter(packed.requires_grad_(True))
        self._csa_invalidate_active_row_cache()

    # ---- Counterfactual SH Allocation (method_v4), dense storage ---------

    def _csa_row_bands(self):
        """Band index of each _features_rest row (contiguous prefix layout)."""
        if self.csa_storage == "packed":
            R = self._sh_active_R
            device = self._features_dc.device
        else:
            R = self._features_rest.shape[1]
            device = self._features_rest.device
        cache = self._csa_row_bands_cache
        if cache is None or cache.shape[0] != R or cache.device != device:
            chain = band_chain()
            if chain is None:
                rows = torch.arange(R, device=device, dtype=torch.float64)
                self._csa_row_bands_cache = torch.floor(
                    torch.sqrt(rows + 1.0)).long()
            else:
                self._csa_row_bands_cache = torch.cat([
                    torch.full((c,), l + 1, device=device, dtype=torch.long)
                    for l, c in enumerate(chain)])[:R]
        return self._csa_row_bands_cache

    def csa_row_mask(self):
        """(P, R) bool: True where the coefficient row is active under csa_levels."""
        if self.csa_units is not None:
            return self.csa_units[:, row_units(self.csa_units.device)]
        return self._csa_row_bands()[None, :] <= self.csa_levels.long()[:, None]

    def _csa_invalidate_active_row_cache(self):
        """Invalidate the derived dense-CSA Adam addressing cache."""
        self._csa_active_row_idx_cache = None
        self._csa_active_row_cache_key = None

    def _csa_active_sh_adam_supported(self):
        """Whether the exact active-row Adam path can replace shoptimizer.step.

        This deliberately has a narrow contract.  Unsupported optimizer modes
        fall back to ordinary Adam plus the legacy inactive-gradient mask.
        """
        if not bool(getattr(self, "fastgs_active_sh_adam", False)) \
                or not bool(getattr(self, "fastgs", False)) \
                or self.csa_storage != "dense" \
                or self.csa_levels is None:
            return False
        optimizer = getattr(self, "shoptimizer", None)
        if type(optimizer) is not torch.optim.Adam \
                or len(optimizer.param_groups) != 1:
            return False
        group = optimizer.param_groups[0]
        params = group.get("params", ())
        if len(params) != 1 or params[0] is not self._features_rest \
                or group.get("name") != "f_rest":
            return False
        parameter = params[0]
        if parameter.ndim != 3 or parameter.shape[-1] != 3 \
                or not parameter.is_contiguous() \
                or torch.is_complex(parameter):
            return False
        gradient = parameter.grad
        if gradient is not None and (
                gradient.is_sparse or not gradient.is_contiguous()):
            return False
        # The selected-row implementation uses the ordinary non-capturable,
        # non-differentiable Adam functional.  These modes have materially
        # different state/device or autograd semantics and retain the stock
        # optimizer path.
        if bool(group.get("capturable", False)) \
                or bool(group.get("differentiable", False)) \
                or bool(group.get("fused", False)):
            return False
        if torch.is_tensor(group.get("lr")) \
                or torch.is_tensor(group.get("betas", (0.9, 0.999))[0]) \
                or torch.is_tensor(group.get("betas", (0.9, 0.999))[1]):
            return False
        # Keep the production contract equal to the FastGS-created Adam. More
        # exotic Adam modes remain fully supported through the stock fallback
        # rather than being reimplemented speculatively.
        if group.get("foreach") not in (None, False) \
                or bool(group.get("amsgrad", False)) \
                or bool(group.get("maximize", False)) \
                or float(group.get("weight_decay", 0.0)) != 0.0 \
                or bool(group.get("decoupled_weight_decay", False)):
            return False
        state = optimizer.state.get(parameter)
        if state:
            step = state.get("step")
            exp_avg = state.get("exp_avg")
            exp_avg_sq = state.get("exp_avg_sq")
            if not torch.is_tensor(step) or step.ndim != 0 \
                    or not torch.is_tensor(exp_avg) \
                    or not torch.is_tensor(exp_avg_sq) \
                    or tuple(exp_avg.shape) != tuple(parameter.shape) \
                    or tuple(exp_avg_sq.shape) != tuple(parameter.shape) \
                    or exp_avg.device != parameter.device \
                    or exp_avg_sq.device != parameter.device \
                    or exp_avg.dtype != parameter.dtype \
                    or exp_avg_sq.dtype != parameter.dtype \
                    or not exp_avg.is_contiguous() \
                    or not exp_avg_sq.is_contiguous():
                return False
        return True

    @torch.no_grad()
    def _csa_active_row_indices(self):
        """Return cached flat coefficient-row indices active in dense storage."""
        if self.csa_storage != "dense" or self.csa_levels is None:
            raise RuntimeError("active SH rows require dense CSA levels")
        parameter = self._features_rest
        if parameter.ndim != 3 or parameter.shape[-1] != 3:
            raise RuntimeError("dense SH parameter must have shape (N, R, 3)")
        n, row_count, _ = parameter.shape
        if self.csa_levels.ndim != 1 or self.csa_levels.numel() != n:
            raise RuntimeError("csa_levels does not match dense SH topology")
        key = (
            int(parameter.data_ptr()), tuple(parameter.shape), str(parameter.device),
            int(self.csa_levels.data_ptr()), tuple(self.csa_levels.shape),
            int(self.csa_levels._version),
        )
        cache = self._csa_active_row_idx_cache
        if cache is not None and self._csa_active_row_cache_key == key:
            return cache

        levels = self.csa_levels.to(device=parameter.device, dtype=torch.long)
        lengths = ((levels + 1).square() - 1).clamp_(min=0, max=row_count)
        total = int(lengths.sum().item())
        if total == 0:
            indices = torch.empty(
                0, dtype=torch.long, device=parameter.device)
        else:
            owners = torch.repeat_interleave(
                torch.arange(n, dtype=torch.long, device=parameter.device),
                lengths,
                output_size=total)
            owner_starts = torch.cumsum(lengths, dim=0) - lengths
            repeated_starts = torch.repeat_interleave(
                owner_starts, lengths, output_size=total)
            local_rows = (
                torch.arange(total, dtype=torch.long, device=parameter.device)
                - repeated_starts)
            indices = owners.mul_(row_count).add_(local_rows)
        self._csa_active_row_idx_cache = indices
        self._csa_active_row_cache_key = key
        return indices

    @torch.no_grad()
    def _csa_active_sh_adam_step(self):
        """Apply stock Adam math only to active dense SH coefficient rows.

        Values, gradients, and Adam moments remain full-width dense tensors.
        Gather/functional-Adam/scatter changes only the active RGB rows, while
        the single scalar ``step`` advances exactly as in torch.optim.Adam.
        """
        if not self._csa_active_sh_adam_supported():
            return False
        parameter = self._features_rest
        gradient = parameter.grad
        if gradient is None:
            # torch.optim.Adam skips both lazy initialization and step increment
            # when its sole parameter has no gradient.
            return True

        optimizer = self.shoptimizer
        group = optimizer.param_groups[0]
        state = optimizer.state[parameter]
        if len(state) == 0:
            # Mirror Adam._init_group for the supported (non-fused,
            # non-capturable) contract so optimizer.state_dict stays native.
            scalar_dtype = (
                torch.float64
                if torch.get_default_dtype() == torch.float64
                else torch.float32)
            state["step"] = torch.tensor(0.0, dtype=scalar_dtype)
            state["exp_avg"] = torch.zeros_like(
                parameter, memory_format=torch.preserve_format)
            state["exp_avg_sq"] = torch.zeros_like(
                parameter, memory_format=torch.preserve_format)
            if bool(group.get("amsgrad", False)):
                state["max_exp_avg_sq"] = torch.zeros_like(
                    parameter, memory_format=torch.preserve_format)

        exp_avg = state.get("exp_avg")
        exp_avg_sq = state.get("exp_avg_sq")
        step = state.get("step")
        if exp_avg is None or exp_avg_sq is None or step is None \
                or tuple(exp_avg.shape) != tuple(parameter.shape) \
                or tuple(exp_avg_sq.shape) != tuple(parameter.shape):
            gradient.masked_fill_(
                ~self.csa_row_mask().unsqueeze(-1), 0.0)
            return False
        amsgrad = bool(group.get("amsgrad", False))
        maximum = state.get("max_exp_avg_sq") if amsgrad else None
        if amsgrad and (
                maximum is None
                or tuple(maximum.shape) != tuple(parameter.shape)):
            gradient.masked_fill_(
                ~self.csa_row_mask().unsqueeze(-1), 0.0)
            return False

        indices = self._csa_active_row_indices()
        flat_parameter = parameter.view(-1, 3)
        flat_gradient = gradient.view(-1, 3)
        flat_exp_avg = exp_avg.view(-1, 3)
        flat_exp_avg_sq = exp_avg_sq.view(-1, 3)
        selected_parameter = flat_parameter.index_select(0, indices)
        selected_gradient = flat_gradient.index_select(0, indices)
        selected_exp_avg = flat_exp_avg.index_select(0, indices)
        selected_exp_avg_sq = flat_exp_avg_sq.index_select(0, indices)
        selected_maximum = (
            maximum.view(-1, 3).index_select(0, indices)
            if amsgrad else None)

        # Reuse PyTorch's own functional to preserve operation order, bias
        # correction, configured betas/lr/eps, and scalar state.
        from torch.optim import _functional as optim_functional
        beta1, beta2 = group.get("betas", optimizer.defaults["betas"])
        optim_functional.adam(
            [selected_parameter],
            [selected_gradient],
            [selected_exp_avg],
            [selected_exp_avg_sq],
            [selected_maximum] if amsgrad else [],
            [step],
            foreach=group.get("foreach"),
            capturable=False,
            differentiable=False,
            fused=None,
            grad_scale=None,
            found_inf=None,
            has_complex=False,
            decoupled_weight_decay=bool(
                group.get("decoupled_weight_decay", False)),
            amsgrad=amsgrad,
            beta1=beta1,
            beta2=beta2,
            lr=group["lr"],
            weight_decay=group.get("weight_decay", 0.0),
            eps=group["eps"],
            maximize=bool(group.get("maximize", False)),
        )
        flat_parameter.index_copy_(0, indices, selected_parameter)
        flat_exp_avg.index_copy_(0, indices, selected_exp_avg)
        flat_exp_avg_sq.index_copy_(0, indices, selected_exp_avg_sq)
        if amsgrad:
            maximum.view(-1, 3).index_copy_(
                0, indices, selected_maximum)
        return True

    @torch.no_grad()
    def csa_apply_value_mask(self):
        self._features_rest.data.masked_fill_(~self.csa_row_mask().unsqueeze(-1), 0.0)

    def csa_zero_inactive_grads(self, force=False):
        """Call after backward, before optimizer.step: pins masked rows at zero."""
        if self.csa_storage == "packed":
            return  # packed stores only active rows; nothing to pin
        if not force and self._csa_active_sh_adam_supported():
            # Inactive entries may exist in the pending dense .grad buffer, but
            # they are never selected by Adam. A promotion clears its newly
            # meaningful rows before the cache is rebuilt; optimizer zero_grad
            # and checkpoint restore preserve the ordinary pending-window
            # semantics without an N*R mask scan after every backward.
            return
        g = self._features_rest.grad
        if g is not None:
            g.masked_fill_(~self.csa_row_mask().unsqueeze(-1), 0.0)

    @torch.no_grad()
    def csa_zero_inactive_moments(self):
        """Clear Adam history for every inactive dense SH row.

        A zero gradient alone does not pin a parameter when Adam still carries
        momentum from the warm-up.  This is used at the warm rank-cut and is
        routed through ``frest_optimizer()`` so FastGS clears its separate SH
        optimizer rather than silently scanning the main optimizer.
        """
        if self.csa_storage == "packed" or self.csa_levels is None:
            return
        inactive = (~self.csa_row_mask()).unsqueeze(-1)
        opt = self.frest_optimizer()
        if opt is None:
            return
        for group in opt.param_groups:
            if group.get("name") != "f_rest":
                continue
            state = opt.state.get(group["params"][0])
            if state is None:
                return
            for name in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                moment = state.get(name)
                if moment is not None:
                    moment.masked_fill_(inactive, 0.0)
            return

    @torch.no_grad()
    def csa_init_levels(self, levels):
        self.csa_levels = levels.to(device=self._features_rest.device, dtype=torch.uint8)
        self._csa_invalidate_active_row_cache()
        self.csa_apply_value_mask()
        # Render degree is the max ACTIVE level, not the storage maximum: while
        # every level is <= 3 (warm-up, saturated scenes) the fast CUDA SH path
        # is used, and the torch path is reserved for the bands the CUDA kernel
        # cannot evaluate.
        self._csa_apply_active_level(
            int(self.csa_levels.max().item()) if self.csa_levels.numel() else 0)

    @torch.no_grad()
    def csa_init_uniform(self, level, seed_from_dense):
        """Uniform packed reference: all points at `level`.

        seed_from_dense keeps the (truncated) loaded checkpoint coefficients;
        otherwise the rest tensor restarts from zero.
        """
        if self.csa_storage == "packed":
            p = self._features_dc.shape[0]
            src = self._features_rest if (seed_from_dense and self._features_rest.numel() > 0) else None
            self.csa_init_levels_packed(
                torch.full((p,), int(level), dtype=torch.uint8, device=self._features_dc.device),
                dense_source=src)
            return
        p = self._features_rest.shape[0]
        if not seed_from_dense:
            self._features_rest.data.zero_()
        self.csa_init_levels(torch.full((p,), int(level), dtype=torch.uint8,
                                        device=self._features_rest.device))

    @torch.no_grad()
    def csa_set_levels_from_reference(self, levels, ref):
        """Adopt `levels` and re-seed coefficients from a dense reference tensor."""
        r = min(self._features_rest.shape[1], ref.shape[1])
        self._features_rest.data.zero_()
        self._features_rest.data[:, :r, :] = ref[:, :r, :]
        self.csa_init_levels(levels)

    @torch.no_grad()
    def csa_commit_levels(self, new_levels, promo_writes=None, new_units=None):
        """Commit an allocation event on the dense tensor.

        Rows whose activity changes are zeroed (value + Adam moments), then
        promotions receive their verified virtual updates.  Promoted rows had
        zero grads their whole life, so their moments arrive zeroed either way.
        """
        if self.csa_storage == "packed":
            return self.csa_commit_levels_packed(new_levels, promo_writes)
        old_mask = self.csa_row_mask()
        if new_units is not None:
            self.csa_units = new_units.to(device=self.csa_levels.device, dtype=torch.bool)
        self.csa_levels = new_levels.to(device=self.csa_levels.device, dtype=torch.uint8)
        self._csa_invalidate_active_row_cache()
        changed = (old_mask ^ self.csa_row_mask()).unsqueeze(-1)
        self._features_rest.data.masked_fill_(changed, 0.0)
        # FastGS may deliberately carry SH gradients across strided optimizer
        # steps.  A promotion or rollback changes the meaning of these rows, so
        # stale pending gradients must be cleared together with values and Adam
        # moments.  Otherwise a rejected probationary band can reappear on the
        # next SH step even though its level was rolled back.
        if self._features_rest.grad is not None:
            self._features_rest.grad.masked_fill_(changed, 0.0)
        by_band = {}
        for i, (band, delta) in (promo_writes or {}).items():
            by_band.setdefault(int(band), []).append((i, delta))
        for band, actions in by_band.items():
            owners = torch.as_tensor(
                [i for i, _ in actions], dtype=torch.long,
                device=self._features_rest.device)
            values = torch.stack([delta for _, delta in actions]).to(
                device=self._features_rest.device,
                dtype=self._features_rest.dtype)
            lo, hi = key_range(band)
            self._features_rest.data[owners, lo:hi, :] = values
        _opt = self.frest_optimizer()
        if _opt is not None:
            for group in _opt.param_groups:
                if group["name"] == "f_rest":
                    parameter = group["params"][0]
                    stored = _opt.state.get(parameter, None)
                    if stored is not None:
                        for state_value in stored.values():
                            if torch.is_tensor(state_value) \
                                    and tuple(state_value.shape) == tuple(parameter.shape):
                                state_value.masked_fill_(changed, 0.0)
        self._csa_apply_active_level(
            int(self.csa_levels.max().item()) if self.csa_levels.numel() else 0)

    def csa_save_levels(self, path):
        np.save(path, self.csa_levels.detach().cpu().numpy())
        if self.csa_units is not None:
            np.save(os.path.join(os.path.dirname(path), "csa_units.npy"),
                    self.csa_units.detach().cpu().numpy())

    # ---- CSA packed (mixed-order) storage (method_v4.tex 7.6) ------------
    # CSR layout: Gaussian i's active prefix (bands 1..d_i, rest_coeff_count(d_i)
    # rows) lives contiguously in _sh_packed[row_ptr[i]:row_ptr[i+1]].  Only the
    # active scalars are stored, so the parameter and its Adam moments shrink
    # from N*rest_coeff_count(L) to sum_i rest_coeff_count(d_i).  Rendering
    # scatters back to a transient dense (N, R_active, 3) so the unmodified
    # rasterizer is reused; inactive higher rows are zero, matching dense mode
    # exactly.  Densification only ever runs while every level is 0 (packed
    # empty), so topology changes never reindex real coefficients.

    @torch.no_grad()
    def _csa_build_index(self):
        levels = self.csa_levels.long()
        N = levels.shape[0]
        dev = levels.device
        lengths = rest_prefix_tensor(levels)                # rest_coeff_count(d_i)
        row_ptr = torch.zeros(N + 1, dtype=torch.long, device=dev)
        if N > 0:
            torch.cumsum(lengths, dim=0, out=row_ptr[1:])
        self._sh_row_ptr = row_ptr
        active_deg = int(levels.max().item()) if N > 0 else 0
        self._sh_active_R = rest_coeff_count(active_deg)
        self._csa_apply_active_level(active_deg)
        T = int(row_ptr[-1].item())
        if T == 0:
            self._sh_scatter_idx = torch.zeros(0, dtype=torch.long, device=dev)
            return
        gaussian_of_row = torch.repeat_interleave(torch.arange(N, device=dev), lengths)
        local_of_row = torch.arange(T, device=dev) - row_ptr[gaussian_of_row]
        self._sh_scatter_idx = gaussian_of_row * self._sh_active_R + local_of_row

    def _csa_unpack_to_dense(self):
        """Differentiable scatter of _sh_packed -> dense (N, R_active, 3)."""
        N = self.csa_levels.shape[0]
        R = self._sh_active_R
        packed = self._sh_packed
        if R == 0 or packed is None or packed.shape[0] == 0:
            return torch.zeros(N, 0, 3, device=self._features_dc.device)
        base = torch.zeros(N * R, 3, device=packed.device, dtype=packed.dtype)
        dense = base.index_add(0, self._sh_scatter_idx, packed)
        return dense.view(N, R, 3)

    @torch.no_grad()
    def _csa_pack_from_dense(self, dense_rest):
        """Gather active prefix rows from a dense (N, R, 3) into packed (T, 3)."""
        if self._sh_scatter_idx.shape[0] == 0:
            return torch.zeros(0, 3, device=self._features_dc.device)
        R = self._sh_active_R
        flat = dense_rest[:, :R, :].reshape(-1, 3)
        return flat[self._sh_scatter_idx].clone()

    def frest_optimizer(self):
        """The optimizer that owns the "f_rest" param group.

        Vanilla 3DGS keeps every group in one Adam. The FastGS backbone splits
        _features_rest into its own `shoptimizer` so it can be stepped on a
        different schedule. All CSA machinery edits the f_rest group's parameter
        and its Adam moments in place, so it must look in the right optimizer --
        searching self.optimizer under FastGS silently finds nothing and turns
        every moment fix-up into a no-op.
        """
        sh = getattr(self, "shoptimizer", None)
        return sh if sh is not None else self.optimizer

    @torch.no_grad()
    def _csa_set_packed_param(self, new_packed, optimizer_state=None,
                              pending_gradient=None):
        """Install a new packed parameter without dropping dynamic optimizer state."""
        param = nn.Parameter(new_packed.detach().requires_grad_(True))
        if pending_gradient is not None:
            if tuple(pending_gradient.shape) != tuple(param.shape):
                raise ValueError(
                    "packed pending gradient shape does not match replacement parameter")
            param.grad = pending_gradient.detach().clone()
        self._sh_packed = param
        opt = self.frest_optimizer()
        if opt is None:
            return
        for group in opt.param_groups:
            if group["name"] != "f_rest":
                continue
            old = group["params"][0]
            opt.state.pop(old, None)
            group["params"][0] = param
            if optimizer_state is not None:
                opt.state[param] = optimizer_state
            return
        # first time: register the group (lr = feature_lr/20, set by caller)
        opt.add_param_group(
            {"params": [param], "lr": self._csa_frest_lr, "name": "f_rest"})

    @torch.no_grad()
    def csa_init_levels_packed(self, levels, dense_source=None):
        self.csa_levels = levels.to(device=self._features_dc.device, dtype=torch.uint8)
        self._csa_build_index()
        if dense_source is not None and self._sh_scatter_idx.shape[0] > 0:
            packed = self._csa_pack_from_dense(dense_source)
        else:
            packed = torch.zeros(int(self._sh_row_ptr[-1].item()), 3,
                                 device=self._features_dc.device)
        self._features_rest = torch.empty(0)   # packed replaces the dense tensor
        self._csa_set_packed_param(
            packed,
            {
                "step": torch.tensor(0.0),
                "exp_avg": torch.zeros_like(packed),
                "exp_avg_sq": torch.zeros_like(packed),
            })

    @torch.no_grad()
    def csa_pack_dense_storage(self):
        """Switch a dense CSA model to packed storage, keeping its active rows.

        Meant for rendering a model loaded from its PLY and level map: the
        dense (N, R, 3) rest tensor is released and only the active prefixes
        stay resident, which the CSR rasterizer reads directly.
        """
        if self.csa_storage == "packed":
            return
        if self.csa_levels is None or self.csa_units is not None:
            raise ValueError(
                "packed storage needs one prefix level per Gaussian")
        dense = self._features_rest.detach()
        self.csa_storage = "packed"
        self.csa_init_levels_packed(self.csa_levels, dense_source=dense)

    @torch.no_grad()
    def csa_commit_levels_packed(self, new_levels, promo_writes=None):
        """Monotone-growth commit on the CSR buffer, preserving Adam moments."""
        old_levels = self.csa_levels.long()
        old_row_ptr = self._sh_row_ptr
        old_parameter = self._sh_packed
        old_packed = old_parameter.detach()
        old_gradient = old_parameter.grad
        st = None
        _opt = self.frest_optimizer()
        if _opt is not None:
            for group in _opt.param_groups:
                if group["name"] == "f_rest":
                    st = _opt.state.get(group["params"][0], None)

        self.csa_levels = new_levels.to(device=old_levels.device, dtype=torch.uint8)
        self._csa_build_index()                 # new row_ptr / scatter / active_R
        dev = old_packed.device
        T_new = int(self._sh_row_ptr[-1].item())
        new_packed = torch.zeros(T_new, 3, device=dev)
        new_gradient = (torch.zeros_like(new_packed)
                        if old_gradient is not None else None)

        # Retained rows map to the same owner/local position. v4 only grows,
        # while the packed exchange ablation may also demote; in that case keep
        # exactly the common prefix and discard the removed top band.
        T_old = old_packed.shape[0]
        new_pos = torch.zeros(0, dtype=torch.long, device=dev)
        old_pos = torch.zeros(0, dtype=torch.long, device=dev)
        if T_old > 0:
            N = old_levels.shape[0]
            old_len = rest_prefix_tensor(old_levels)
            new_len = (self.csa_levels.long() + 1) ** 2 - 1
            g_old = torch.repeat_interleave(torch.arange(N, device=dev), old_len)
            local_old = torch.arange(T_old, device=dev) - old_row_ptr[g_old]
            retained = local_old < new_len[g_old]
            old_pos = torch.arange(T_old, device=dev)[retained]
            retained_owner = g_old[retained]
            retained_local = local_old[retained]
            new_pos = self._sh_row_ptr[retained_owner] + retained_local
            new_packed[new_pos] = old_packed[old_pos]
            if new_gradient is not None:
                new_gradient[new_pos] = old_gradient[old_pos]

        if st is None:
            new_state = {
                "step": torch.tensor(0.0),
                "exp_avg": torch.zeros_like(new_packed),
                "exp_avg_sq": torch.zeros_like(new_packed),
            }
        else:
            # Preserve scalar Adam metadata (especially step), and remap every
            # row-shaped state tensor. This also covers AMSGrad.
            new_state = {}
            for state_name, state_value in st.items():
                if torch.is_tensor(state_value) \
                        and tuple(state_value.shape) == tuple(old_parameter.shape):
                    remapped = torch.zeros_like(new_packed)
                    if old_pos.numel() > 0:
                        remapped[new_pos] = state_value[old_pos]
                    new_state[state_name] = remapped
                else:
                    new_state[state_name] = state_value

        # New band rows get their verified virtual update; moments stay zero.
        # Owners of one band contribute a fixed-width block, so scatter the
        # whole group instead of launching one tiny assignment per Gaussian.
        by_band = {}
        for i, (band, delta) in (promo_writes or {}).items():
            by_band.setdefault(int(band), []).append((i, delta))
        for band, actions in by_band.items():
            owners = torch.as_tensor(
                [i for i, _ in actions], dtype=torch.long, device=dev)
            values = torch.stack([delta for _, delta in actions]).to(
                device=dev, dtype=new_packed.dtype)
            width = band_rows(band)
            starts = (
                self._sh_row_ptr[owners]
                + rest_coeff_count(band - 1))
            rows = starts[:, None] + torch.arange(width, device=dev)[None, :]
            new_packed[rows.reshape(-1)] = values.reshape(-1, 3)

        self._features_rest = torch.empty(0)
        self._csa_set_packed_param(new_packed, new_state, new_gradient)

    @torch.no_grad()
    def _csa_prune_packed(self, keep_mask):
        """Stable CSR compaction for a Gaussian prune.

        Values, all row-shaped Adam state, and strided pending gradients follow
        the exact surviving Gaussian segments. Scalar optimizer metadata is
        retained unchanged.
        """
        keep = torch.as_tensor(
            keep_mask, dtype=torch.bool, device=self.csa_levels.device)
        if keep.ndim != 1 or keep.numel() != self.csa_levels.numel():
            raise ValueError("packed prune mask does not match Gaussian count")

        old_parameter = self._sh_packed
        old_packed = old_parameter.detach()
        old_gradient = old_parameter.grad
        old_lengths = self._sh_row_ptr[1:] - self._sh_row_ptr[:-1]
        row_keep = torch.repeat_interleave(keep, old_lengths)
        if row_keep.numel() != old_packed.shape[0]:
            raise ValueError("packed CSR row count is inconsistent before prune")
        new_packed = old_packed[row_keep].clone()
        new_gradient = (old_gradient.detach()[row_keep].clone()
                        if old_gradient is not None else None)

        opt = self.frest_optimizer()
        old_state = None
        if opt is not None:
            for group in opt.param_groups:
                if group["name"] == "f_rest":
                    old_state = opt.state.get(group["params"][0], None)
                    break
        new_state = None
        if old_state is not None:
            new_state = {}
            for state_name, state_value in old_state.items():
                if torch.is_tensor(state_value) \
                        and tuple(state_value.shape) == tuple(old_parameter.shape):
                    new_state[state_name] = state_value[row_keep].clone()
                else:
                    new_state[state_name] = state_value

        self.csa_levels = self.csa_levels[keep]
        self._csa_build_index()
        if int(self._sh_row_ptr[-1].item()) != int(new_packed.shape[0]):
            raise ValueError("packed CSR row count is inconsistent after prune")
        self._features_rest = torch.empty(0)
        self._csa_set_packed_param(new_packed, new_state, new_gradient)

    @torch.no_grad()
    def csa_begin_probe_packed(self):
        """Probe without materializing a dense tensor.

        Grows the CSR buffer by exactly one band per eligible Gaussian, with the
        new rows zero-valued and differentiable. Rendering that through the
        mixed-order rasterizer makes the gradient of those rows the next-band
        zero-point response, so the probe costs one extra band per Gaussian
        (3 rows where most points sit at degree 0) instead of the full
        rest_coeff_count(L) width.
        """
        levels = self.csa_levels.long()
        dev = levels.device
        N = levels.shape[0]
        probe_levels = torch.clamp(levels + 1, max=self.max_sh_degree)
        len_old = rest_prefix_tensor(levels)
        len_new = rest_prefix_tensor(probe_levels)

        row_ptr = torch.zeros(N + 1, dtype=torch.long, device=dev)
        torch.cumsum(len_new, dim=0, out=row_ptr[1:])
        packed = torch.zeros(int(row_ptr[-1].item()), 3, device=dev)

        T_old = self._sh_packed.shape[0] if self._sh_packed is not None else 0
        if T_old > 0:
            g_old = torch.repeat_interleave(torch.arange(N, device=dev), len_old)
            local_old = torch.arange(T_old, device=dev) - self._sh_row_ptr[g_old]
            packed[row_ptr[g_old] + local_old] = self._sh_packed.data
        packed.requires_grad_(True)

        self._csa_probe_packed = packed
        self._csa_probe_levels = probe_levels.to(torch.int32)
        self._csa_probe_row_ptr = row_ptr
        self._csa_probe_len_old = len_old
        self._csa_probe_saved_deg = self.active_sh_degree
        self._csa_probe_saved_deg_t = self.active_sh_degree_t
        self.active_sh_degree = self.max_sh_degree
        self.active_sh_degree_t = self.max_sh_degree_t
        return packed

    @torch.no_grad()
    def csa_end_probe_packed(self):
        self._csa_probe_packed = None
        self._csa_probe_levels = None
        self._csa_probe_row_ptr = None
        self._csa_probe_len_old = None
        self.active_sh_degree = self._csa_probe_saved_deg
        self.active_sh_degree_t = getattr(
            self, "_csa_probe_saved_deg_t", self.active_sh_degree_t)

    @torch.no_grad()
    def csa_probe_next_band_grad(self, buf):
        """Scatter newly added band gradients into the caller-sized buffer."""
        grad = None if self._csa_probe_packed is None else self._csa_probe_packed.grad
        if grad is None:
            return buf
        dev = grad.device
        N = self.csa_levels.shape[0]
        len_old = self._csa_probe_len_old
        len_new = (self._csa_probe_levels.long() + 1) ** 2 - 1
        n_new = len_new - len_old                       # 2(d+1)+1, or 0 at the cap
        total = int(n_new.sum().item())
        if total == 0:
            return buf
        g = torch.repeat_interleave(torch.arange(N, device=dev), n_new)
        # offset of each new row within its Gaussian's new block
        block_start = torch.cumsum(n_new, dim=0) - n_new
        off = torch.arange(total, device=dev) - block_start[g]
        src = self._csa_probe_row_ptr[:-1][g] + len_old[g] + off
        buf[g, off, :] = grad[src]
        return buf

    def csa_render_tensors(self):
        """(sh, levels_i32, row_ptr_i32) the mixed-order rasterizer should use."""
        if self._csa_probe_packed is not None:
            return (self._csa_probe_packed, self._csa_probe_levels,
                    self._csa_probe_row_ptr.to(torch.int32))
        return (self._sh_packed, self.csa_levels.to(torch.int32),
                self._sh_row_ptr.to(torch.int32))

    @torch.no_grad()
    def csa_begin_probe(self):
        """Attach a full-width dense rest (active from packed, next bands zero,
        requires_grad) so one backward yields every candidate band's zero-point
        gradient.  Returns the leaf whose .grad the caller reads."""
        N = self.csa_levels.shape[0]
        Rfull = rest_coeff_count(self.max_sh_degree)
        dense = torch.zeros(N, Rfull, 3, device=self._features_dc.device)
        if self._sh_active_R > 0 and self._sh_packed is not None and self._sh_packed.shape[0] > 0:
            dense[:, :self._sh_active_R, :] = self._csa_unpack_to_dense().detach()
        dense.requires_grad_(True)
        self._csa_probe_rest = dense
        self._csa_probe_saved_deg = self.active_sh_degree
        self._csa_probe_saved_deg_t = self.active_sh_degree_t
        self.active_sh_degree = self.max_sh_degree
        self.active_sh_degree_t = self.max_sh_degree_t
        return dense

    @torch.no_grad()
    def csa_end_probe(self):
        self._csa_probe_rest = None
        self.active_sh_degree = self._csa_probe_saved_deg
        self.active_sh_degree_t = getattr(
            self, "_csa_probe_saved_deg_t", self.active_sh_degree_t)

    @torch.no_grad()
    def csa_dense_rest_for_save(self):
        """Full (N, rest_coeff_count(L), 3) dense rest for PLY export."""
        N = self.csa_levels.shape[0]
        Rfull = rest_coeff_count(self.max_sh_degree)
        dense = torch.zeros(N, Rfull, 3, device=self._features_dc.device)
        if self._sh_active_R > 0 and self._sh_packed is not None and self._sh_packed.shape[0] > 0:
            dense[:, :self._sh_active_R, :] = self._csa_unpack_to_dense().detach()
        return dense

    # -----------------------------------------------------------------------

    def replace_tensor_to_optimizer(self, tensor, name):
        optimizable_tensors = {}
        for opt in self._all_optimizers():
          for group in opt.param_groups:
            if group["name"] == name:
                stored_state = opt.state.get(group['params'][0], None)
                stored_state["exp_avg"] = torch.zeros_like(tensor)
                stored_state["exp_avg_sq"] = torch.zeros_like(tensor)

                del opt.state[group['params'][0]]
                group["params"][0] = nn.Parameter(tensor.requires_grad_(True))
                opt.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
        if "f_rest" in optimizable_tensors:
            self._csa_invalidate_active_row_cache()
        return optimizable_tensors

    def _all_optimizers(self):
        """Every optimizer holding per-Gaussian parameters.

        Under the FastGS backbone f_rest lives in a second optimizer, so the
        densification surgery has to walk both or f_rest silently keeps the old
        point count and desynchronizes from _xyz.
        """
        opts = [self.optimizer]
        sh = getattr(self, "shoptimizer", None)
        if sh is not None and sh is not self.optimizer:
            opts.append(sh)
        return [o for o in opts if o is not None]

    def _prune_optimizer(self, mask):
        optimizable_tensors = {}
        for opt in self._all_optimizers():
          for group in opt.param_groups:
            # Packed f_rest (_sh_packed) is CSR-indexed by coefficient row, not
            # by Gaussian, and is empty during densification; the CSA growth
            # path owns it, so per-Gaussian prune must skip it.
            if self.csa_storage == "packed" and group["name"] == "f_rest":
                continue
            old_parameter = group["params"][0]
            stored_state = opt.state.get(old_parameter, None)
            # Gather the surviving gradients first and drop the old buffer.
            # Mask-indexing already returns a fresh tensor, so nothing here
            # needs a copy, and f_rest's 47x3 floats per point make every
            # extra live copy ~0.9GB at 1.6M points.
            # FastGS deliberately accumulates gradients across 32/64 iterations
            # after 15k.  Final VCP replaces Parameters before optimizer.step;
            # dropping .grad here silently discards the whole pending window.
            new_gradient = None
            if old_parameter.grad is not None:
                new_gradient = old_parameter.grad.detach()[mask]
                old_parameter.grad = None
            if stored_state is not None:
                # Adam's step is scalar; every tensor shaped like the parameter
                # (including AMSGrad's max_exp_avg_sq) must follow the same
                # survivor mapping as the value. Iterate names, not
                # (name, value): binding the values pins every old moment.
                for state_name in [
                        name for name, value in stored_state.items()
                        if torch.is_tensor(value)
                        and tuple(value.shape) == tuple(old_parameter.shape)]:
                    stored_state[state_name] = stored_state[state_name][mask]
                del opt.state[old_parameter]

            new_parameter = nn.Parameter(old_parameter.detach()[mask].requires_grad_(True))
            if new_gradient is not None:
                new_parameter.grad = new_gradient
            group["params"][0] = new_parameter
            if stored_state is not None:
                opt.state[new_parameter] = stored_state
            optimizable_tensors[group["name"]] = new_parameter
        if "f_rest" in optimizable_tensors:
            self._csa_invalidate_active_row_cache()
        return optimizable_tensors

    def prune_points(self, mask):
        valid_points_mask = ~mask
        optimizable_tensors = self._prune_optimizer(valid_points_mask)

        self._xyz = optimizable_tensors["xyz"]
        self._features_dc = optimizable_tensors["f_dc"]
        if self.csa_storage != "packed":
            self._features_rest = optimizable_tensors["f_rest"]
        self._opacity = optimizable_tensors["opacity"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]
        if self.gaussian_dim == 4:
            self._t = optimizable_tensors["t"]
            self._scaling_t = optimizable_tensors["scaling_t"]
            if self.rot_4d:
                self._rotation_r = optimizable_tensors["rotation_r"]
            if self.t_gradient_accum.shape[0] == valid_points_mask.shape[0]:
                self.t_gradient_accum = self.t_gradient_accum[valid_points_mask]

        self.xyz_gradient_accum = self.xyz_gradient_accum[valid_points_mask]
        if getattr(self, "fastgs", False) and hasattr(self, "xyz_gradient_accum_abs"):
            self.xyz_gradient_accum_abs = self.xyz_gradient_accum_abs[valid_points_mask]

        self.denom = self.denom[valid_points_mask]
        self.max_radii2D = self.max_radii2D[valid_points_mask]
        if getattr(self, "tmp_radii", None) is not None:
            self.tmp_radii = self.tmp_radii[valid_points_mask]
        if self.csa_levels is not None:
            if self.csa_storage == "packed":
                self._csa_prune_packed(valid_points_mask)
            else:
                self.csa_levels = self.csa_levels[valid_points_mask]
                if self.csa_units is not None:
                    self.csa_units = self.csa_units[valid_points_mask]
                self._csa_invalidate_active_row_cache()
                # A prune may remove the only owner at the global maximum
                # degree. Keep the dense renderer's derived degree in sync
                # with the surviving per-Gaussian levels.
                self._csa_apply_active_level(
                    int(self.csa_levels.max().item())
                    if self.csa_levels.numel() else 0)

    def cat_tensors_to_optimizer(self, tensors_dict):
        optimizable_tensors = {}
        for opt in self._all_optimizers():
          for group in opt.param_groups:
            assert len(group["params"]) == 1
            if self.csa_storage == "packed" and group["name"] == "f_rest":
                continue  # CSR buffer, not densified per-Gaussian
            extension_tensor = tensors_dict[group["name"]]
            old_parameter = group["params"][0]
            stored_state = opt.state.get(old_parameter, None)
            # Grow the gradient first and drop the old one: f_rest carries 47x3
            # floats per point, so every extra copy alive across the following
            # allocations costs ~0.9GB at 1.6M points, and this event is where
            # every OOM has landed.
            # Existing rows keep their accumulated gradients. New clone/split
            # rows did not participate in the just-finished render, so their
            # contribution to the pending window is exactly zero.
            new_gradient = None
            if old_parameter.grad is not None:
                new_gradient = torch.cat(
                    (old_parameter.grad.detach(),
                     torch.zeros_like(extension_tensor)), dim=0)
                old_parameter.grad = None
            if stored_state is not None:
                # Iterate names, not (name, value): binding the values keeps
                # every old moment alive for the whole loop.
                for state_name in [
                        name for name, value in stored_state.items()
                        if torch.is_tensor(value)
                        and tuple(value.shape) == tuple(old_parameter.shape)]:
                    stored_state[state_name] = torch.cat(
                        (stored_state[state_name],
                         torch.zeros_like(extension_tensor)), dim=0)
                del opt.state[old_parameter]

            new_parameter = nn.Parameter(torch.cat(
                (old_parameter.detach(), extension_tensor.detach()), dim=0).requires_grad_(True))
            if new_gradient is not None:
                new_parameter.grad = new_gradient
            group["params"][0] = new_parameter
            if stored_state is not None:
                opt.state[new_parameter] = stored_state
            optimizable_tensors[group["name"]] = new_parameter

        if "f_rest" in optimizable_tensors:
            self._csa_invalidate_active_row_cache()
        return optimizable_tensors

    def densification_postfix(self, new_xyz, new_features_dc, new_features_rest, new_opacities, new_scaling, new_rotation, new_tmp_radii,
                              new_t=None, new_scaling_t=None, new_rotation_r=None):
        d = {"xyz": new_xyz,
        "f_dc": new_features_dc,
        "opacity": new_opacities,
        "scaling" : new_scaling,
        "rotation" : new_rotation}
        if self.csa_storage != "packed":
            d["f_rest"] = new_features_rest
        if self.gaussian_dim == 4:
            d["t"] = new_t
            d["scaling_t"] = new_scaling_t
            if self.rot_4d:
                d["rotation_r"] = new_rotation_r

        optimizable_tensors = self.cat_tensors_to_optimizer(d)
        self._xyz = optimizable_tensors["xyz"]
        self._features_dc = optimizable_tensors["f_dc"]
        if self.csa_storage != "packed":
            self._features_rest = optimizable_tensors["f_rest"]
        self._opacity = optimizable_tensors["opacity"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]
        if self.gaussian_dim == 4:
            self._t = optimizable_tensors["t"]
            self._scaling_t = optimizable_tensors["scaling_t"]
            if self.rot_4d:
                self._rotation_r = optimizable_tensors["rotation_r"]
            self.t_gradient_accum = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")

        self.tmp_radii = torch.cat((self.tmp_radii, new_tmp_radii))
        self.xyz_gradient_accum = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        if getattr(self, "fastgs", False):
            self.xyz_gradient_accum_abs = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.denom = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.max_radii2D = torch.zeros((self.get_xyz.shape[0]), device="cuda")

    def densify_and_split(self, grads, grad_threshold, scene_extent, N=2):
        n_init_points = self.get_xyz.shape[0]
        # Extract points that satisfy the gradient condition
        padded_grad = torch.zeros((n_init_points), device="cuda")
        padded_grad[:grads.shape[0]] = grads.squeeze()
        selected_pts_mask = torch.where(padded_grad >= grad_threshold, True, False)
        selected_pts_mask = torch.logical_and(selected_pts_mask,
                                              torch.max(self.get_scaling, dim=1).values > self.percent_dense*scene_extent)

        new_scaling = self.scaling_inverse_activation(self.get_scaling[selected_pts_mask].repeat(N,1) / (0.8*N))
        new_rotation = self._rotation[selected_pts_mask].repeat(N,1)
        new_features_dc = self._features_dc[selected_pts_mask].repeat(N,1,1)
        new_features_rest = None if self.csa_storage == "packed" else self._features_rest[selected_pts_mask].repeat(N,1,1)
        new_opacity = self._opacity[selected_pts_mask].repeat(N,1)
        new_tmp_radii = self.tmp_radii[selected_pts_mask].repeat(N)

        new_t = new_scaling_t = new_rotation_r = new_xyzt = None
        if self.rot_4d:
            # RT-4DGS: sample split children jointly in (xyz, t) from the 4D
            # ellipsoid so fast-moving Gaussians split along their trajectory.
            stds = self.get_scaling_xyzt[selected_pts_mask].repeat(N,1)
            means = torch.zeros((stds.size(0), 4), device="cuda")
            samples = torch.normal(mean=means, std=stds)
            rots = build_rotation_4d(self._rotation[selected_pts_mask],
                                     self._rotation_r[selected_pts_mask]).repeat(N,1,1)
            new_xyzt = torch.bmm(rots, samples.unsqueeze(-1)).squeeze(-1) + self.get_xyzt[selected_pts_mask].repeat(N, 1)
            new_xyz = new_xyzt[..., 0:3]
            new_t = new_xyzt[..., 3:4]
            new_scaling_t = self.scaling_inverse_activation(self.get_scaling_t[selected_pts_mask].repeat(N,1) / (0.8*N))
            new_rotation_r = self._rotation_r[selected_pts_mask].repeat(N,1)
        else:
            stds = self.get_scaling[selected_pts_mask].repeat(N,1)
            means =torch.zeros((stds.size(0), 3),device="cuda")
            samples = torch.normal(mean=means, std=stds)
            rots = build_rotation(self._rotation[selected_pts_mask]).repeat(N,1,1)
            new_xyz = torch.bmm(rots, samples.unsqueeze(-1)).squeeze(-1) + self.get_xyz[selected_pts_mask].repeat(N, 1)
            if self.gaussian_dim == 4:
                stds_t = self.get_scaling_t[selected_pts_mask].repeat(N,1)
                samples_t = torch.normal(mean=torch.zeros_like(stds_t), std=stds_t)
                new_t = samples_t + self.get_t[selected_pts_mask].repeat(N, 1)
                new_scaling_t = self.scaling_inverse_activation(self.get_scaling_t[selected_pts_mask].repeat(N,1) / (0.8*N))

        self.densification_postfix(new_xyz, new_features_dc, new_features_rest, new_opacity, new_scaling, new_rotation, new_tmp_radii,
                                   new_t=new_t, new_scaling_t=new_scaling_t, new_rotation_r=new_rotation_r)
        # Every child block is now inside the optimizer's concatenated
        # parameters; releasing them here keeps them out of the way of
        # csa_apply_value_mask's masks and of the prune below. On the 4D path
        # new_xyz and new_t are slices of new_xyzt, so dropping only the
        # slices would free nothing.
        del new_xyz, new_features_dc, new_features_rest, new_opacity, \
            new_scaling, new_rotation, new_tmp_radii, new_t, new_scaling_t, \
            new_rotation_r, new_xyzt, stds, means, samples, rots

        if self.csa_levels is not None:
            parent_levels = self.csa_levels[selected_pts_mask]
            if self.csa_topology_inherit:
                # Warm topology mirrors ordinary densification: every child
                # keeps the parent's active appearance.
                child_levels = parent_levels.repeat(N)
            else:
                # Capacity-neutral topology: replacing one parent preserves one
                # parent-level child; additional siblings start at SH0.
                child_levels = torch.cat(
                    (parent_levels, torch.zeros_like(parent_levels).repeat(N - 1)))
            if self.csa_units is not None:
                parent_units = self.csa_units[selected_pts_mask]
                self.csa_units = torch.cat((self.csa_units, (
                    parent_units.repeat(N, 1) if self.csa_topology_inherit
                    else torch.cat((parent_units, torch.zeros_like(parent_units).repeat(N - 1, 1))))))
            self.csa_levels = torch.cat((self.csa_levels, child_levels))
            if self.csa_storage == "packed":
                self._csa_build_index()
            else:
                self._csa_invalidate_active_row_cache()
                self.csa_apply_value_mask()

        prune_filter = torch.cat((selected_pts_mask, torch.zeros(N * selected_pts_mask.sum(), device="cuda", dtype=bool)))
        self.prune_points(prune_filter)
        return selected_pts_mask

    def densify_and_clone(self, grads, grad_threshold, scene_extent):
        # Extract points that satisfy the gradient condition
        selected_pts_mask = torch.where(torch.norm(grads, dim=-1) >= grad_threshold, True, False)
        selected_pts_mask = torch.logical_and(selected_pts_mask,
                                              torch.max(self.get_scaling, dim=1).values <= self.percent_dense*scene_extent)
        
        new_xyz = self._xyz[selected_pts_mask]
        new_features_dc = self._features_dc[selected_pts_mask]
        new_features_rest = None if self.csa_storage == "packed" else self._features_rest[selected_pts_mask]
        new_opacities = self._opacity[selected_pts_mask]
        new_scaling = self._scaling[selected_pts_mask]
        new_rotation = self._rotation[selected_pts_mask]

        new_tmp_radii = self.tmp_radii[selected_pts_mask]

        new_t = new_scaling_t = new_rotation_r = None
        if self.gaussian_dim == 4:
            new_t = self._t[selected_pts_mask]
            new_scaling_t = self._scaling_t[selected_pts_mask]
            if self.rot_4d:
                new_rotation_r = self._rotation_r[selected_pts_mask]

        self.densification_postfix(new_xyz, new_features_dc, new_features_rest, new_opacities, new_scaling, new_rotation, new_tmp_radii,
                                   new_t=new_t, new_scaling_t=new_scaling_t, new_rotation_r=new_rotation_r)

        if self.csa_levels is not None:
            clone_levels = (self.csa_levels[selected_pts_mask].clone()
                            if self.csa_topology_inherit
                            else torch.zeros_like(self.csa_levels[selected_pts_mask]))
            if self.csa_units is not None:
                clone_units = self.csa_units[selected_pts_mask]
                self.csa_units = torch.cat((self.csa_units, (
                    clone_units if self.csa_topology_inherit else torch.zeros_like(clone_units))))
            self.csa_levels = torch.cat(
                (self.csa_levels, clone_levels))
            if self.csa_storage == "packed":
                self._csa_build_index()
            else:
                self._csa_invalidate_active_row_cache()
                self.csa_apply_value_mask()
        return selected_pts_mask

    # ---- FastGS densification (VCD / VCP), arXiv 2511.04283 ----------------
    # Selection is a two-stage AND: a gradient stage (dual threshold -- the
    # normal gradient gates clones, the ABSOLUTE gradient gates splits, i.e.
    # AbsGS), intersected with a multi-view-consistency mask derived from how
    # many badly-reconstructed pixels fall inside each Gaussian's footprint.
    # densification_postfix / prune_points already keep csa_levels in lockstep,
    # so per-Gaussian SH degrees follow topology changes here as they do on the
    # vanilla path.

    @staticmethod
    def _remap_aux_for_children(values, parent_mask, children_per_parent,
                                remove_parents):
        """Apply clone/split owner topology to an auxiliary row tensor."""
        mask = torch.as_tensor(
            parent_mask, dtype=torch.bool, device=values.device).reshape(-1)
        if mask.numel() != values.shape[0]:
            raise ValueError(
                f"auxiliary topology mask has {mask.numel()} rows, "
                f"expected {values.shape[0]}")
        parents = values[mask]
        repeats = (int(children_per_parent),) + (1,) * (values.ndim - 1)
        children = parents.repeat(repeats)
        expanded = torch.cat((values, children), dim=0)
        if not remove_parents:
            return expanded
        keep = torch.cat((
            ~mask,
            torch.ones(children.shape[0], dtype=torch.bool, device=mask.device)))
        return expanded[keep]

    def densify_and_clone_fastgs(self, metric_mask, filter):
        sel = torch.logical_and(metric_mask, filter)
        new_t = new_scaling_t = new_rotation_r = None
        if self.gaussian_dim == 4:
            new_t = self._t[sel]
            new_scaling_t = self._scaling_t[sel]
            if self.rot_4d:
                new_rotation_r = self._rotation_r[sel]
        self.densification_postfix(
            self._xyz[sel], self._features_dc[sel],
            (self._features_rest[sel] if self.csa_storage != "packed" else None),
            self._opacity[sel], self._scaling[sel], self._rotation[sel],
            self.tmp_radii[sel],
            new_t=new_t, new_scaling_t=new_scaling_t,
            new_rotation_r=new_rotation_r)
        if self.csa_levels is not None:
            if self.csa_units is not None:
                raise RuntimeError("split band units require --fastgs_stock_densify")
            clone_levels = (self.csa_levels[sel].clone()
                            if self.csa_topology_inherit
                            else torch.zeros_like(self.csa_levels[sel]))
            self.csa_levels = torch.cat(
                (self.csa_levels, clone_levels))
            if self.csa_storage == "packed":
                self._csa_build_index()
            else:
                self._csa_invalidate_active_row_cache()
                self.csa_apply_value_mask()
        return sel

    def densify_and_split_fastgs(self, metric_mask, filter, N=2):
        n_init_points = self.get_xyz.shape[0]
        sel = torch.zeros((n_init_points,), dtype=bool, device="cuda")
        mask = torch.logical_and(metric_mask, filter)
        sel[: mask.shape[0]] = mask

        new_t = new_scaling_t = new_rotation_r = None
        if self.rot_4d:
            # 4D split: sample children jointly in (xyz, t) from the 4D
            # ellipsoid, mirroring the stock RT-4DGS split.
            stds = self.get_scaling_xyzt[sel].repeat(N, 1)
            samples = torch.normal(mean=torch.zeros((stds.size(0), 4), device="cuda"), std=stds)
            rots = build_rotation_4d(self._rotation[sel], self._rotation_r[sel]).repeat(N, 1, 1)
            new_xyzt = torch.bmm(rots, samples.unsqueeze(-1)).squeeze(-1) + self.get_xyzt[sel].repeat(N, 1)
            new_xyz = new_xyzt[..., 0:3]
            new_t = new_xyzt[..., 3:4]
            new_scaling_t = self.scaling_inverse_activation(self.get_scaling_t[sel].repeat(N, 1) / (0.8 * N))
            new_rotation_r = self._rotation_r[sel].repeat(N, 1)
        else:
            stds = self.get_scaling[sel].repeat(N, 1)
            samples = torch.normal(mean=torch.zeros((stds.size(0), 3), device="cuda"), std=stds)
            rots = build_rotation(self._rotation[sel]).repeat(N, 1, 1)
            new_xyz = torch.bmm(rots, samples.unsqueeze(-1)).squeeze(-1) + self.get_xyz[sel].repeat(N, 1)
            if self.gaussian_dim == 4:
                stds_t = self.get_scaling_t[sel].repeat(N, 1)
                new_t = torch.normal(mean=torch.zeros_like(stds_t), std=stds_t) + self.get_t[sel].repeat(N, 1)
                new_scaling_t = self.scaling_inverse_activation(self.get_scaling_t[sel].repeat(N, 1) / (0.8 * N))
        new_scaling = self.scaling_inverse_activation(self.get_scaling[sel].repeat(N, 1) / (0.8 * N))
        self.densification_postfix(
            new_xyz, self._features_dc[sel].repeat(N, 1, 1),
            (self._features_rest[sel].repeat(N, 1, 1) if self.csa_storage != "packed" else None),
            self._opacity[sel].repeat(N, 1), new_scaling,
            self._rotation[sel].repeat(N, 1), self.tmp_radii[sel].repeat(N),
            new_t=new_t, new_scaling_t=new_scaling_t,
            new_rotation_r=new_rotation_r)
        if self.csa_levels is not None:
            if self.csa_units is not None:
                raise RuntimeError("split band units require --fastgs_stock_densify")
            parent_levels = self.csa_levels[sel]
            if self.csa_topology_inherit:
                child_levels = parent_levels.repeat(N)
            else:
                child_levels = torch.cat(
                    (parent_levels, torch.zeros_like(parent_levels).repeat(N - 1)))
            self.csa_levels = torch.cat((self.csa_levels, child_levels))
            if self.csa_storage == "packed":
                self._csa_build_index()
            else:
                self._csa_invalidate_active_row_cache()
                self.csa_apply_value_mask()
        self.prune_points(torch.cat(
            (sel, torch.zeros(N * sel.sum(), device="cuda", dtype=bool))))
        return sel

    def densify_and_prune_fastgs(self, max_screen_size, min_opacity, extent, radii, args,
                                 importance_score=None, pruning_score=None):
        # Track each post-event Gaussian back to its pre-event owner.  Net point
        # count is not sufficient provenance: a split followed by a prune can
        # replace arbitrary non-tail rows while leaving N unchanged.
        owner_index = torch.arange(
            self.get_xyz.shape[0], dtype=torch.long, device=self.get_xyz.device)
        grads = self.xyz_gradient_accum / self.denom
        grads[grads.isnan()] = 0.0
        grads_abs = self.xyz_gradient_accum_abs / self.denom
        grads_abs[grads_abs.isnan()] = 0.0
        self.tmp_radii = radii

        grad_ok = torch.norm(grads, dim=-1) >= args.grad_thresh
        grad_abs_ok = torch.norm(grads_abs, dim=-1) >= args.grad_abs_thresh
        small = torch.max(self.get_scaling, dim=1).values <= args.dense * extent
        big = ~small
        # Upstream FastGS hardcodes > 5 (a Gaussian must average >5 badly
        # reconstructed pixels per sampled view). On monocular dynamic data
        # the sampled views span different timestamps, so a moving Gaussian's
        # coverage is diluted across time and the static threshold starves
        # densification; expose it for the 4D protocol.
        metric_mask = importance_score.reshape(-1) > float(
            getattr(args, "fastgs_metric_thresh", 5.0))
        # densification_postfix resets max_radii2D for the next accumulation
        # window. Preserve/remap this history for the explicit aggressive
        # pruning ablation; the default retains upstream FastGS's effectively
        # disabled screen-size branch so a bug fix is not conflated with a new
        # pruning policy.
        current_max_radii = self.max_radii2D.detach().clone()

        # VCD/VCP scores are computed on the pre-densification owner rows.
        # Carry them through the exact clone/split topology before using them
        # for pruning; prefix-padding old scores after a non-tail split assigns
        # scores to the wrong Gaussians.
        current_pruning_score = None
        if pruning_score is not None:
            current_pruning_score = pruning_score.reshape(-1)
            if current_pruning_score.numel() != self.get_xyz.shape[0]:
                raise ValueError(
                    "FastGS pruning score does not match pre-densification topology")

        clone_sel = self.densify_and_clone_fastgs(
            metric_mask, torch.logical_and(small, grad_ok))
        owner_index = self._remap_aux_for_children(
            owner_index, clone_sel, 1, remove_parents=False)
        current_max_radii = self._remap_aux_for_children(
            current_max_radii, clone_sel, 1, remove_parents=False)
        if current_pruning_score is not None:
            current_pruning_score = self._remap_aux_for_children(
                current_pruning_score, clone_sel, 1, remove_parents=False)

        # Filters were measured on the old topology; clone rows are deliberately
        # ineligible for a second densification in the same event.
        split_sel = self.densify_and_split_fastgs(
            metric_mask, torch.logical_and(big, grad_abs_ok))
        owner_index = self._remap_aux_for_children(
            owner_index, split_sel, 2, remove_parents=True)
        current_max_radii = self._remap_aux_for_children(
            current_max_radii, split_sel, 2, remove_parents=True)
        if current_pruning_score is not None:
            current_pruning_score = self._remap_aux_for_children(
                current_pruning_score, split_sel, 2, remove_parents=True)
        if current_max_radii.shape[0] != self.get_xyz.shape[0]:
            raise ValueError(
                "FastGS max-radii history does not match post-densification topology")

        prune_mask = (self.get_opacity < min_opacity).reshape(-1)
        if max_screen_size:
            if getattr(args, "fastgs_aggressive_pruning", False):
                big_vs = current_max_radii > max_screen_size
            else:
                big_vs = torch.zeros_like(prune_mask)
            big_ws = self.get_scaling.max(dim=1).values > 0.1 * extent
            prune_mask = torch.logical_or(torch.logical_or(prune_mask, big_vs), big_ws)

        # VCP computes a half-candidate budget, but upstream samples that many
        # rows globally and only then intersects with the prune mask. The
        # candidate-only variant is materially stronger, so expose it solely as
        # an explicit ablation instead of silently changing the main protocol.
        if current_pruning_score is not None:
            scores = 1 - current_pruning_score
            remove_budget = int(0.5 * int(torch.sum(prune_mask).item()))
            if remove_budget > 0:
                candidate_only = bool(
                    getattr(args, "fastgs_aggressive_pruning", False))
                if candidate_only:
                    sampling_rows = prune_mask.nonzero(as_tuple=True)[0]
                    sampling_scores = scores[sampling_rows]
                else:
                    sampling_rows = torch.arange(
                        prune_mask.numel(), device=prune_mask.device)
                    sampling_scores = scores
                weights = 1.0 / (1e-6 + sampling_scores)
                if not bool(torch.isfinite(weights).all()) \
                        or float(weights.sum().item()) <= 0.0:
                    weights = torch.ones_like(weights)
                sampled = sampling_rows[
                    torch.multinomial(weights, remove_budget, replacement=False)]
                remove = torch.zeros_like(prune_mask)
                remove[sampled] = True
                actual_prune = torch.logical_and(prune_mask, remove)
                owner_index = owner_index[~actual_prune]
                self.prune_points(actual_prune)
        else:
            owner_index = owner_index[~prune_mask]
            self.prune_points(prune_mask)

        opacities_new = self.inverse_opacity_activation(
            torch.min(self.get_opacity, torch.ones_like(self.get_opacity) * 0.8))
        self._opacity = self.replace_tensor_to_optimizer(opacities_new, "opacity")["opacity"]
        self.tmp_radii = None
        torch.cuda.empty_cache()
        if owner_index.shape[0] != self.get_xyz.shape[0]:
            raise RuntimeError(
                "FastGS topology provenance does not match final Gaussian count")
        return owner_index

    def final_prune_fastgs(self, min_opacity, pruning_score=None):
        """FastGS post-densification VCP, matching the upstream 18k--27k stage.

        Returns the pre-prune keep mask so external per-Gaussian state (such as
        the CSA allocator's probe history) can be remapped exactly.
        """
        prune_mask = (self.get_opacity < min_opacity).reshape(-1)
        if pruning_score is not None:
            score_mask = pruning_score.reshape(-1) > 0.9
            if score_mask.shape[0] != prune_mask.shape[0]:
                raise ValueError(
                    f"final VCP score has {score_mask.shape[0]} rows, "
                    f"model has {prune_mask.shape[0]}")
            prune_mask = torch.logical_or(prune_mask, score_mask)
        if prune_mask.numel() > 0 and bool(prune_mask.all()):
            # Nothing would be left to render (the next rasterizer launch fails
            # on an empty model); the rig guard refuses such a prune as well.
            print(f"\n[fastgs] final prune skipped: it would remove all {prune_mask.numel()} Gaussians")
            return torch.ones_like(prune_mask)
        keep_mask = ~prune_mask
        self.prune_points(prune_mask)
        torch.cuda.empty_cache()
        return keep_mask

    # ---- Rig guard ----------------------------------------------------------
    # Two populations carry the late test-PSNR decay and the collapses on
    # fixed multi-camera rigs, and no densification or prune rule sees either
    # (the screen-size test reads a tensor that clone/split have just zeroed,
    # the world-size test reads the raw spatial scales, both stop with
    # densification, and the kernel draws everything beyond a depth of 0.2):
    #   near   Gaussians in the empty space between the cameras and the scene.
    #          One to three neighbouring training cameras see them, so they
    #          act as a private correction layer for those views and streak
    #          across every other viewpoint. They grow by densification from a
    #          handful of seeds: on flame_steak (seed 2) the guard removed 7 to
    #          21 in 13k iterations (four runs) where four unguarded runs
    #          ended with 7,600 to 77,600 of them, so removing the seeds as
    #          they appear is all it takes.
    #   sweep  a Gaussian whose rotor tilts the time axis far into space: its
    #          slice grows by 1/cos(tilt) and travels tan(tilt) scene units
    #          per sequence. Far in the background that is harmless; one that
    #          also passes close to the rig is a sheet across the views.
    # Both are judged on the visible path of the centre, not on the canonical
    # mean: the kernel draws a 4D Gaussian while its temporal marginal exceeds
    # FOURD_MARGINAL_CUTOFF = 0.05 (fourd.cuh), i.e. |t - t_mean| < 2.448
    # sigma_t, and meanwhile the centre moves along
    # x + (cov_xt / cov_tt)(t - t_mean).
    #
    # The caller gives the lengths as multiples of the distance at which the
    # SfM cloud starts (train.py configure_rig_guard). That is not where the
    # scene starts: content the cloud lacks can lie closer. On flame_steak
    # some runs render the ceiling lamp (top left of cam01-03, above cam10's
    # image) with Gaussians that begin 0.52-0.57 of that distance from cam10,
    # others from beyond 1.5 of it; where they lie close, a radius of 0.5
    # trims their fringe (seed 0: 1 to 12 Gaussians per 1000 iterations).
    # The census and the removal statistics count how many Gaussians lie
    # inside the image of the camera they are nearest to: for the near
    # Gaussians of unguarded runs about half to two thirds overall (2% to 99%
    # per camera: a layer before one camera is often nearest to its
    # neighbour), for the lamp none. A high share marks a layer, a low one
    # decides nothing; it has not been measured on what the guard removes.

    RIG_GUARD_ALIVE_SIGMAS = math.sqrt(2.0 * math.log(1.0 / 0.05))
    RIG_GUARD_SHELL = 1.25       # the census also counts [radius, 1.25 radius): the zone just outside the near rule
    RIG_GUARD_CHUNK = 1 << 18    # rows per pass of the scan (bounds its 4x4 temporaries)
    RIG_GUARD_NEAR_PLANE = 0.2   # the kernel's near plane, for the in-view count

    def set_rig_guard(self, camera_centers, radius, drift, reach,
                      time_range=(0.0, 1.0), labels=None, views=None, undrawn=False, frames=None):
        """Bind the training rig; all three lengths in scene units.

        near  = the visible path comes within ``radius`` of a camera centre
        sweep = the visible path is longer than ``drift`` AND comes within
                ``reach`` of a camera centre
        radius <= 0 disables the first rule, drift <= 0 the second.
        ``undrawn`` also removes a Gaussian that no view of the sequence
        draws: its drawn time window lies outside ``time_range``, or holds
        none of the frame times ``frames`` (the timestamps of the training
        views, which the test views share).
        ``views`` is used by the statistics only: (world-to-view matrices
        (C, 4, 4) in the row-vector convention of Camera.world_view_transform,
        tangents of the half fields of view (C, 2) as (x, y); the principal
        point is taken to be the image centre, as on N3DV).
        """
        self.rig_guard_centers = torch.as_tensor(
            camera_centers, dtype=torch.float32, device="cuda").reshape(-1, 3)
        self.rig_guard_radius = float(radius)
        self.rig_guard_drift = float(drift)
        self.rig_guard_reach = float(reach)
        self.rig_guard_undrawn = bool(undrawn)
        self.rig_guard_frames = (
            None if frames is None or len(frames) == 0
            else torch.as_tensor(sorted(set(float(f) for f in frames)), dtype=torch.float32, device="cuda"))
        self.rig_guard_time = (float(time_range[0]), float(time_range[1]))
        self.rig_guard_labels = (
            list(labels) if labels is not None
            else [str(i) for i in range(self.rig_guard_centers.shape[0])])
        self.rig_guard_views = None
        if views is not None:
            world_view = torch.as_tensor(
                views[0], dtype=torch.float32, device="cuda").reshape(-1, 4, 4)
            tan_half = torch.as_tensor(
                views[1], dtype=torch.float32, device="cuda").reshape(-1, 2)
            if world_view.shape[0] != self.rig_guard_centers.shape[0] \
                    or tan_half.shape[0] != world_view.shape[0]:
                raise ValueError("rig guard: one view per camera centre expected")
            self.rig_guard_views = (world_view, tan_half)

    @torch.no_grad()
    def rig_guard_scan(self):
        """Visible path of every Gaussian centre against the training rig.

        Returns (closest, nearest, path, alive): the smallest distance from the
        visible path to a training camera centre, the index of that camera,
        the length of the visible path, and whether the temporal window
        overlaps the sequence at all. A Gaussian whose window lies outside the
        sequence has closest = inf and path = 0.
        """
        count = self._xyz.shape[0]
        device = self._xyz.device
        closest = torch.full((count,), float("inf"), device=device)
        nearest = torch.zeros(count, dtype=torch.long, device=device)
        path = torch.zeros(count, device=device)
        alive = torch.ones(count, dtype=torch.bool, device=device)
        first, last = self.rig_guard_time
        for begin in range(0, count, self.RIG_GUARD_CHUNK):
            rows = slice(begin, min(begin + self.RIG_GUARD_CHUNK, count))
            start = self._xyz.detach()[rows]
            segment = torch.zeros_like(start)
            if self.gaussian_dim == 4:
                t_mean = self._t.detach()[rows, 0]
                if self.rot_4d:
                    L = build_scaling_rotation_4d(
                        self.get_scaling_xyzt.detach()[rows],
                        self._rotation.detach()[rows], self._rotation_r.detach()[rows])
                    cov_t = (L[:, 3, :] ** 2).sum(-1)
                    velocity = (L[:, :3, :] * L[:, 3:4, :]).sum(-1) \
                        / cov_t.clamp_min(1e-30)[:, None]
                else:
                    cov_t = self.get_cov_t().detach()[rows, 0]      # as get_marginal_t reads it
                    velocity = torch.zeros_like(start)
                half = self.RIG_GUARD_ALIVE_SIGMAS * cov_t.clamp_min(0.0).sqrt()
                # Offsets from t_mean, not absolute times: a window narrower
                # than the float spacing around t_mean would otherwise round away.
                lo = torch.maximum(-half, first - t_mean)
                hi = torch.minimum(half, last - t_mean)
                alive[rows] = hi >= lo
                start = start + velocity * lo[:, None]
                segment = velocity * (hi - lo)[:, None]
            length_sq = (segment * segment).sum(-1)
            best = torch.full((start.shape[0],), float("inf"), device=device)
            owner = torch.zeros(start.shape[0], dtype=torch.long, device=device)
            for index in range(self.rig_guard_centers.shape[0]):
                offset = self.rig_guard_centers[index] - start
                along = ((offset * segment).sum(-1)
                         / length_sq.clamp_min(1e-20)).clamp_(0.0, 1.0)
                distance = (offset - along[:, None] * segment).norm(dim=-1)
                closer = distance < best
                best = torch.where(closer, distance, best)
                owner[closer] = index
            closest[rows], nearest[rows], path[rows] = best, owner, length_sq.sqrt()
        closest[~alive] = float("inf")
        path[~alive] = 0.0
        return closest, nearest, path, alive

    @torch.no_grad()
    def camera_support(self, world_view, tan_half):
        """How many of the given cameras' frusta contain each Gaussian's centre (its mean, at t_mean).

        world_view (C, 4, 4) in the row-vector convention of
        Camera.world_view_transform, tan_half (C, 2) the tangents of the half
        fields of view; the principal point is taken to be the image centre
        and the near plane is the kernel's (as in _rig_guard_in_view).
        """
        xyz = self._xyz.detach()
        support = torch.zeros(xyz.shape[0], dtype=torch.int32, device=xyz.device)
        for c in range(world_view.shape[0]):
            local = xyz @ world_view[c, :3, :3] + world_view[c, 3, :3]
            depth = local[:, 2]
            support += ((depth > self.RIG_GUARD_NEAR_PLANE)
                        & (local[:, 0].abs() < tan_half[c, 0] * depth)
                        & (local[:, 1].abs() < tan_half[c, 1] * depth)).int()
        return support

    @torch.no_grad()
    def rig_guard_between_frames(self, alive):
        """Gaussians alive in the sequence whose drawn window holds no frame time.

        The kernel draws a 4D Gaussian at time t while |t - t_mean| < half
        (the temporal marginal above 0.05); a window between two frame times
        is drawn by no training view and no test view of the sequence. All
        False without bound frame times or for a 3D model.
        """
        frames = getattr(self, "rig_guard_frames", None)
        between = torch.zeros_like(alive)
        if frames is None or self.gaussian_dim != 4:
            return between
        count = self._xyz.shape[0]
        for begin in range(0, count, self.RIG_GUARD_CHUNK):
            rows = slice(begin, min(begin + self.RIG_GUARD_CHUNK, count))
            t_mean = self._t.detach()[rows, 0]
            if self.rot_4d:
                L = build_scaling_rotation_4d(
                    self.get_scaling_xyzt.detach()[rows],
                    self._rotation.detach()[rows], self._rotation_r.detach()[rows])
                cov_t = (L[:, 3, :] ** 2).sum(-1)
            else:
                cov_t = self.get_cov_t().detach()[rows, 0]
            half = self.RIG_GUARD_ALIVE_SIGMAS * cov_t.clamp_min(0.0).sqrt()
            first = torch.searchsorted(frames, (t_mean - half).contiguous(), right=True)
            drawn = (first < frames.numel()) \
                & (frames[first.clamp(max=frames.numel() - 1)] < t_mean + half)
            between[rows] = alive[rows] & ~drawn
        return between

    @staticmethod
    def rig_guard_rules(closest, path, radius, drift, reach):
        """The two rules as masks over the scan (a Gaussian caught by both is 'near')."""
        near = closest < radius if radius > 0.0 else torch.zeros_like(closest, dtype=torch.bool)
        sweep = ((path > drift) & (closest < reach) & ~near if drift > 0.0
                 else torch.zeros_like(near))
        return near, sweep

    def _rig_guard_owners(self, nearest, mask, top=None):
        """(label, count) of every camera that is the nearest one of a masked Gaussian, largest first."""
        counts = torch.bincount(
            nearest[mask], minlength=self.rig_guard_centers.shape[0]).tolist()
        ranked = sorted(((n, i) for i, n in enumerate(counts) if n > 0), reverse=True)
        return [(self.rig_guard_labels[i], n) for n, i in ranked[:top]]

    @torch.no_grad()
    def _rig_guard_in_view(self, nearest, mask):
        """How many masked Gaussians lie inside the image of the camera they are nearest to.

        Judged on the canonical mean (depth beyond the near plane, inside the
        frustum of a camera whose principal point is the image centre). None
        when no views were bound.
        """
        views = getattr(self, "rig_guard_views", None)
        if views is None:
            return None
        rows = mask.nonzero(as_tuple=True)[0]
        if rows.numel() == 0:
            return 0
        world_view, tan_half = views
        owner = nearest[rows]
        matrix = world_view[owner]
        local = torch.einsum("ni,nij->nj", self._xyz.detach()[rows], matrix[:, :3, :3]) + matrix[:, 3, :3]
        depth = local[:, 2]
        inside = ((depth > self.RIG_GUARD_NEAR_PLANE)
                  & (local[:, 0].abs() < tan_half[owner, 0] * depth)
                  & (local[:, 1].abs() < tan_half[owner, 1] * depth))
        return int(inside.sum().item())

    @torch.no_grad()
    def rig_guard_census(self, radius, drift, reach):
        """Counts for the log at these thresholds (nothing is changed).

        'shell' is [radius, RIG_GUARD_SHELL x radius). The *_in_view entries
        are None when no views were bound.
        """
        closest, nearest, path, alive = self.rig_guard_scan()
        near, sweep = self.rig_guard_rules(closest, path, radius, drift, reach)
        shell = (closest >= radius) & (closest < self.RIG_GUARD_SHELL * radius)
        opacity = self.get_opacity.detach()[:, 0]
        return {
            "near": int(near.sum().item()),
            "near_opacity": float(opacity[near].sum().item()),
            "near_owners": self._rig_guard_owners(nearest, near),
            "near_in_view": self._rig_guard_in_view(nearest, near),
            "sweep": int(sweep.sum().item()),
            "shell": int(shell.sum().item()),
            "shell_opacity": float(opacity[shell].sum().item()),
            "shell_owners": self._rig_guard_owners(nearest, shell),
            "shell_in_view": self._rig_guard_in_view(nearest, shell),
            "outside": int((~alive).sum().item()),
            # None unless frame times were bound (--rig_guard_undrawn)
            "between": (int(self.rig_guard_between_frames(alive).sum().item())
                        if getattr(self, "rig_guard_frames", None) is not None else None),
            "points": int(alive.shape[0]),
        }

    @torch.no_grad()
    def rig_guard_prune(self):
        """Remove what the rig guard forbids.

        Returns (keep_mask, removed): the pre-prune keep mask and what was
        removed ({"near", "sweep", "outside", "between", "opacity",
        "near_in_view", "owners"}; opacity and owners of the near and sweep
        Gaussians, near_in_view None without views), or (None, None) when
        nothing was removed; the model and both optimizers are then untouched.
        """
        radius = float(getattr(self, "rig_guard_radius", 0.0))
        drift = float(getattr(self, "rig_guard_drift", 0.0))
        undrawn_on = bool(getattr(self, "rig_guard_undrawn", False))
        if radius <= 0.0 and drift <= 0.0 and not undrawn_on:
            return None, None
        closest, nearest, path, alive = self.rig_guard_scan()
        near, sweep = self.rig_guard_rules(
            closest, path, radius, drift, float(self.rig_guard_reach))
        # Disjoint from near and sweep: the scan gives a Gaussian outside the
        # sequence an infinite distance and an empty path; one between two
        # frame times is never drawn, whatever the rules say about its path.
        outside = ~alive if undrawn_on else torch.zeros_like(near)
        between = self.rig_guard_between_frames(alive) if undrawn_on else torch.zeros_like(near)
        rig_mask = (near | sweep) & ~between
        prune_mask = rig_mask | outside | between
        count = int(prune_mask.sum().item())
        if count == 0 or count == prune_mask.shape[0]:
            return None, None
        removed = {
            "near": int(near.sum().item()),
            "sweep": int(sweep.sum().item()),
            "outside": int(outside.sum().item()),
            "between": int(between.sum().item()),
            "opacity": float(self.get_opacity.detach()[:, 0][rig_mask].sum().item()),
            "near_in_view": self._rig_guard_in_view(nearest, near),
            "owners": self._rig_guard_owners(nearest, rig_mask),
        }
        self.prune_points(prune_mask)
        if getattr(self, "filter_3D", None) is not None:
            self.filter_3D = None      # per-Gaussian Mip filter, rebuilt on the next render
        torch.cuda.empty_cache()       # as the other prunes do: the old parameter blocks are free now
        return ~prune_mask, removed

    def densify_and_prune(self, max_grad, min_opacity, extent, max_screen_size, radii):
        owner_index = torch.arange(
            self.get_xyz.shape[0], dtype=torch.long, device=self.get_xyz.device)
        grads = self.xyz_gradient_accum / self.denom
        grads[grads.isnan()] = 0.0

        self.tmp_radii = radii
        clone_sel = self.densify_and_clone(grads, max_grad, extent)
        owner_index = self._remap_aux_for_children(
            owner_index, clone_sel, 1, remove_parents=False)
        split_sel = self.densify_and_split(grads, max_grad, extent)
        owner_index = self._remap_aux_for_children(
            owner_index, split_sel, 2, remove_parents=True)

        prune_mask = (self.get_opacity < min_opacity).reshape(-1)
        if max_screen_size:
            big_points_vs = self.max_radii2D > max_screen_size
            big_points_ws = self.get_scaling.max(dim=1).values > 0.1 * extent
            prune_mask = torch.logical_or(torch.logical_or(prune_mask, big_points_vs), big_points_ws)
        owner_index = owner_index[~prune_mask]
        self.prune_points(prune_mask)
        tmp_radii = self.tmp_radii
        self.tmp_radii = None

        if self.csa_levels is not None and self.csa_storage != "packed":
            # Clones/siblings copied parent coefficients but start at SH0:
            # re-assert the level mask on the dense tensor.  Packed storage
            # never carries copied coefficients (empty during densification),
            # so there is nothing to re-mask.
            self.csa_apply_value_mask()

        torch.cuda.empty_cache()
        if owner_index.shape[0] != self.get_xyz.shape[0]:
            raise RuntimeError(
                "3DGS topology provenance does not match final Gaussian count")
        return owner_index

    def add_densification_stats(self, viewspace_point_tensor, update_filter,
                                avg_t_grad=None):
        self.xyz_gradient_accum[update_filter] += torch.norm(viewspace_point_tensor.grad[update_filter,:2], dim=-1, keepdim=True)
        # FastGS renders with a 4-wide screen-space tensor: channels 2:4 carry
        # the ABSOLUTE gradient (AbsGS), which gates splits.
        if getattr(self, "fastgs", False) and viewspace_point_tensor.grad.shape[1] >= 4:
            self.xyz_gradient_accum_abs[update_filter] += torch.norm(
                viewspace_point_tensor.grad[update_filter, 2:], dim=-1, keepdim=True)
        if self.gaussian_dim == 4 and avg_t_grad is not None:
            self.t_gradient_accum[update_filter] += avg_t_grad[update_filter]
        self.denom[update_filter] += 1

    def add_densification_stats_grad(self, viewspace_point_grad, update_filter,
                                     avg_t_grad=None):
        # RT-4DGS batch training: the caller has already merged per-view
        # screen-space gradient norms, so accumulate the precomputed value.
        self.xyz_gradient_accum[update_filter] += viewspace_point_grad[update_filter]
        if self.gaussian_dim == 4 and avg_t_grad is not None:
            self.t_gradient_accum[update_filter] += avg_t_grad[update_filter]
        self.denom[update_filter] += 1
