"""Dynamic 4D Gaussian model built on ShStorage and RigGuard mixins."""

import math
import os

import numpy as np
import torch
from torch import nn

from flash4dgs.model.rig_guard import RigGuard
from flash4dgs.model.sh_storage import CompactSh, ShStorage
from flash4dgs.model.fourdsh import BAND_CHAIN_4D, rest_prefix_tensor, set_band_chain
from flash4dgs.utils.general_utils import (
    build_rotation_4d,
    build_scaling_rotation_4d,
    get_expon_lr_func,
    inverse_sigmoid,
    strip_symmetric,
)
from flash4dgs.utils.graphics_utils import BasicPointCloud
from flash4dgs.utils.knn import dist_knn3
from flash4dgs.utils.ply_io import read_ply, write_ply
from flash4dgs.model.sh_utils import RGB2SH
from flash4dgs.utils.system_utils import mkdir_p

__all__ = ["BasicPointCloud", "CompactSh", "GaussianModel"]

_GROUP_ATTRS = {
    "xyz": "_xyz",
    "f_dc": "_features_dc",
    "f_rest": "_features_rest",
    "opacity": "_opacity",
    "scaling": "_scaling",
    "rotation": "_rotation",
    "t": "_t",
    "scaling_t": "_scaling_t",
    "rotation_r": "_rotation_r",
}

_EMPTY_TENSOR_SLOTS = (
    "_xyz",
    "_features_dc",
    "_features_rest",
    "_scaling",
    "_rotation",
    "_opacity",
    "_t",
    "_scaling_t",
    "_rotation_r",
    "max_radii2D",
    "xyz_gradient_accum",
    "xyz_gradient_accum_abs",
    "t_gradient_accum",
    "denom",
)

# Checkpoint prefix positions 0..9 in SPEC_model 4.9; accumulators (8..9) are applied after training_setup.
_CHECKPOINT_CORE_SLOTS = (
    "active_sh_degree",
    "_xyz",
    "_features_dc",
    "_features_rest",
    "_scaling",
    "_rotation",
    "_opacity",
    "max_radii2D",
)
_CHECKPOINT_ACCUM_SLOTS = ("xyz_gradient_accum", "denom")
_CHECKPOINT_4D_EXTRA_SLOTS = (
    ("t", "_t"),
    ("scaling_t", "_scaling_t"),
    ("rotation_r", "_rotation_r"),
)


def _sorted_indexed_keys(mapping, prefix, exclude_prefix=None):
    """Return keys starting with prefix sorted numerically by their integer suffix."""
    pairs = []
    for key in mapping:
        if not key.startswith(prefix):
            continue
        if exclude_prefix is not None and key.startswith(exclude_prefix):
            continue
        suffix = key[len(prefix):]
        if suffix.isdigit():
            pairs.append((int(suffix), key))
    pairs.sort(key=lambda item: item[0])
    return [key for _, key in pairs]


class GaussianModel(ShStorage, RigGuard):
    """4D rotating Gaussian scene representation with dense or packed 4DSH storage."""

    # ---- Construction and point-cloud initialization -----------------------

    def __init__(
        self,
        sh_degree,
        optimizer_type="default",
        gaussian_dim=4,
        time_duration=(0.0, 1.0),
        rot_4d=True,
        sh_degree_t=0,
        t_init_fraction=-1.0,
    ):
        if int(gaussian_dim) != 4 or not bool(rot_4d) or str(optimizer_type) != "default":
            raise ValueError(
                "Only 4D rotating Gaussian models with optimizer_type='default' are supported"
            )
        if len(time_duration) != 2:
            raise ValueError("time_duration must be a 2-element sequence (start, end)")
        self.gaussian_dim = 4
        self.rot_4d = True
        self.optimizer_type = "default"
        self.max_sh_degree = int(sh_degree)
        self.active_sh_degree = 0
        self.max_sh_degree_t = int(sh_degree_t)
        self.active_sh_degree_t = 0
        self.time_duration = (float(time_duration[0]), float(time_duration[1]))
        self.t_init_fraction = float(t_init_fraction)
        if self.max_sh_degree_t < 0 or 3 + self.max_sh_degree_t > len(BAND_CHAIN_4D):
            raise ValueError(f"Unsupported temporal SH degree {self.max_sh_degree_t}")
        set_band_chain(BAND_CHAIN_4D[: 3 + self.max_sh_degree_t])

        self._init_parameter_slots()
        self._init_csa_state()
        self.inverse_opacity_activation = inverse_sigmoid

    def _init_parameter_slots(self):
        for slot in _EMPTY_TENSOR_SLOTS:
            setattr(self, slot, torch.empty(0))
        self.filter_3D = None
        self.mip_cameras = None
        self.mip_kernel_size = -1.0
        self.mip_filter_3d = False
        self.spatial_lr_scale = 0
        self.percent_dense = 0.0
        self.optimizer = None
        self.shoptimizer = None
        self._xyz_lr_schedule = None

        self.backbone = "flash4dgs"
        self.fastgs = True
        self.fastgs_mult = 0.5
        self.fastgs_unstride_sh = False
        self.fastgs_stride_geometry = True
        self.fastgs_active_sh_adam = False

    def _init_csa_state(self):
        self.csa_storage = "dense"
        self.csa_levels = None
        self.csa_units = None
        self.csa_topology_inherit = False
        self._csa_row_bands_cache = None
        self._csa_active_row_idx_cache = None
        self._csa_active_row_ptr_cache = None
        self._csa_active_row_cache_key = None
        self._sh_packed = None
        self._sh_row_ptr = None
        self._sh_scatter_idx = None
        self._sh_active_R = 0
        self._csa_probe_rest = None
        self._csa_probe_packed = None
        self._csa_probe_levels = None
        self._csa_probe_row_ptr = None
        self._csa_probe_len_old = None
        self._csa_frest_lr = 0.0

    def create_from_pcd(self, pcd, cam_infos, spatial_lr_scale):
        """Initialize 4D Gaussian parameters from an initial BasicPointCloud."""
        del cam_infos
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.spatial_lr_scale = float(spatial_lr_scale)
        pts = torch.as_tensor(np.asarray(pcd.points), dtype=torch.float32, device=device)
        n = int(pts.shape[0])
        print(f"Initial point count: {n}")

        colors = torch.as_tensor(np.asarray(pcd.colors), dtype=torch.float32, device=device)
        dc = RGB2SH(colors).unsqueeze(1).contiguous()
        rest = torch.zeros((n, self.get_max_sh_channels - 1, 3), dtype=torch.float32, device=device)
        dist2 = dist_knn3(pts).clamp_min(1e-7)
        log_scales = torch.log(torch.sqrt(dist2)).unsqueeze(1).repeat(1, 3)

        rot = torch.zeros((n, 4), dtype=torch.float32, device=device)
        rot[:, 0] = 1.0
        rot_r = torch.zeros((n, 4), dtype=torch.float32, device=device)
        rot_r[:, 0] = 1.0
        opacity = inverse_sigmoid(torch.full((n, 1), 0.1, dtype=torch.float32, device=device))

        t0, t1 = self.time_duration
        span = t1 - t0
        # Sole global RNG draw during initialization: temporal centres span [-0.1, 1.1] of duration.
        u = torch.rand((n, 1), dtype=torch.float32, device=device)
        t_centers = (1.2 * u - 0.1) * span + t0
        t_var = (self.t_init_fraction * span) ** 2 if self.t_init_fraction > 0.0 else span / 5.0
        log_scale_t = torch.full((n, 1), math.log(math.sqrt(t_var)), dtype=torch.float32, device=device)

        self._xyz = nn.Parameter(pts.contiguous().requires_grad_(True))
        self._features_dc = nn.Parameter(dc.requires_grad_(True))
        self._features_rest = nn.Parameter(rest.requires_grad_(True))
        self._scaling = nn.Parameter(log_scales.contiguous().requires_grad_(True))
        self._rotation = nn.Parameter(rot.requires_grad_(True))
        self._opacity = nn.Parameter(opacity.requires_grad_(True))
        self._t = nn.Parameter(t_centers.requires_grad_(True))
        self._scaling_t = nn.Parameter(log_scale_t.requires_grad_(True))
        self._rotation_r = nn.Parameter(rot_r.requires_grad_(True))
        self.max_radii2D = torch.zeros((n,), dtype=torch.float32, device=device)
        self.filter_3D = None
        self.active_sh_degree = 0
        self.active_sh_degree_t = 0
        self._csa_invalidate_active_row_cache()

    # ---- Optimizers, learning-rate schedule, and stepping ------------------

    def _all_optimizers(self):
        opts = []
        for opt in (self.optimizer, self.shoptimizer):
            if opt is not None and opt not in opts:
                opts.append(opt)
        return opts

    def _build_optimizers(self, training_args, device):
        highfeature_lr = float(getattr(training_args, "highfeature_lr", 0.005))
        lowfeature_lr = float(getattr(training_args, "lowfeature_lr", 0.0025))
        self._csa_frest_lr = highfeature_lr / 20.0
        if self.csa_storage == "packed":
            if self._sh_packed is None:
                self._sh_packed = nn.Parameter(
                    torch.zeros((0, 3), dtype=torch.float32, device=device).requires_grad_(True)
                )
            sh_param = self._sh_packed
        else:
            sh_param = self._features_rest

        pos_lr = float(training_args.position_lr_init)
        raw_t_lr = float(getattr(training_args, "position_t_lr_init", -1.0))
        t_lr = raw_t_lr if raw_t_lr >= 0.0 else pos_lr
        scaling_lr = float(training_args.scaling_lr)
        rotation_lr = float(training_args.rotation_lr)

        main_groups = [
            {"params": [self._xyz], "lr": pos_lr * self.spatial_lr_scale, "name": "xyz"},
            {"params": [self._features_dc], "lr": lowfeature_lr, "name": "f_dc"},
            {"params": [self._opacity], "lr": float(training_args.opacity_lr), "name": "opacity"},
            {"params": [self._scaling], "lr": scaling_lr, "name": "scaling"},
            {"params": [self._rotation], "lr": rotation_lr, "name": "rotation"},
            {"params": [self._t], "lr": t_lr * self.spatial_lr_scale, "name": "t"},
            {"params": [self._scaling_t], "lr": scaling_lr, "name": "scaling_t"},
            {"params": [self._rotation_r], "lr": rotation_lr, "name": "rotation_r"},
        ]
        self.optimizer = torch.optim.Adam(
            main_groups, lr=0.0, betas=(0.9, 0.999), eps=1e-15,
            weight_decay=0.0, amsgrad=False, maximize=False, fused=(device.type == "cuda"),
        )
        # Keep shoptimizer unfused so ShStorage active-row Adam remains eligible.
        self.shoptimizer = torch.optim.Adam(
            [{"params": [sh_param], "lr": self._csa_frest_lr, "name": "f_rest"}],
            lr=0.0, betas=(0.9, 0.999), eps=1e-15,
            weight_decay=0.0, amsgrad=False, maximize=False, fused=False,
        )
        self._csa_invalidate_active_row_cache()
        return pos_lr

    def training_setup(self, training_args):
        """Build main and SH Adam optimizers, accumulators, and the xyz LR schedule."""
        raw_backbone = str(getattr(training_args, "backbone", "flash4dgs")).lower()
        if raw_backbone == "fastgs":
            raw_backbone = "flash4dgs"
        if raw_backbone != "flash4dgs":
            raise ValueError(f"Unsupported backbone {raw_backbone!r}; expected 'flash4dgs'")

        self.percent_dense = float(training_args.percent_dense)
        self.backbone = "flash4dgs"
        self.fastgs = True
        self.fastgs_mult = float(getattr(training_args, "mult", 0.5))
        self.fastgs_unstride_sh = bool(getattr(training_args, "fastgs_unstride_sh", False))
        self.fastgs_stride_geometry = not bool(getattr(training_args, "fastgs_unstride_geometry", False))
        active_opt = getattr(training_args, "fastgs_active_sh_adam", "auto")
        self.fastgs_active_sh_adam = (
            active_opt not in (False, None) and str(active_opt).strip().lower() != "off"
        )

        n = int(self._xyz.shape[0])
        device = self._xyz.device
        self.xyz_gradient_accum = torch.zeros((n, 1), dtype=torch.float32, device=device)
        self.xyz_gradient_accum_abs = torch.zeros((n, 1), dtype=torch.float32, device=device)
        self.t_gradient_accum = torch.zeros((n, 1), dtype=torch.float32, device=device)
        self.denom = torch.zeros((n, 1), dtype=torch.float32, device=device)
        # Preserve restored max_radii2D when training_setup is called from restore().
        if self.max_radii2D.shape != (n,) or self.max_radii2D.device != device:
            self.max_radii2D = torch.zeros((n,), dtype=torch.float32, device=device)

        pos_lr = self._build_optimizers(training_args, device)
        raw_steps = int(getattr(training_args, "position_lr_max_steps", -1))
        self._xyz_lr_schedule = get_expon_lr_func(
            lr_init=pos_lr * self.spatial_lr_scale,
            lr_final=float(training_args.position_lr_final) * self.spatial_lr_scale,
            lr_delay_steps=0,
            lr_delay_mult=float(training_args.position_lr_delay_mult),
            max_steps=raw_steps if raw_steps > 0 else 30_000,
        )

    def update_learning_rate(self, iteration):
        """Update and return the spatial position ('xyz') learning rate for iteration."""
        lr = float(self._xyz_lr_schedule(iteration))
        for group in self.optimizer.param_groups:
            if group.get("name") == "xyz":
                group["lr"] = lr
                return lr
        raise RuntimeError("Main optimizer is missing the 'xyz' parameter group")

    def optimizer_step(self, iteration, compact_sh=None):
        """Step the main and SH optimizers on the strided Flash4DGS cadence."""
        step = int(iteration)
        if step <= 15_000:
            step_main = True
            step_sh = (step % 16 == 0)
        elif step <= 20_000:
            step_main = (step % 32 == 0)
            step_sh = (step % 32 == 0)
        else:
            step_main = (step % 64 == 0)
            step_sh = (step % 64 == 0)

        if not self.fastgs_stride_geometry:
            step_main = True
        if self.shoptimizer is not None and self.fastgs_unstride_sh:
            step_sh = True

        if step_main and self.optimizer is not None:
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)
        if self.shoptimizer is not None and step_sh:
            if not self._csa_active_sh_adam_step(compact_sh):
                self.shoptimizer.step()
            self.shoptimizer.zero_grad(set_to_none=True)

    # ---- Activations, properties, degree ramping, and 4D covariance --------

    @property
    def get_xyz(self):
        return self._xyz

    @property
    def get_t(self):
        return self._t

    @property
    def get_xyzt(self):
        return torch.cat((self._xyz, self._t), dim=1)

    @property
    def get_scaling(self):
        return torch.exp(self._scaling)

    @property
    def get_scaling_t(self):
        return torch.exp(self._scaling_t)

    @property
    def get_scaling_xyzt(self):
        return torch.exp(torch.cat((self._scaling, self._scaling_t), dim=1))

    @property
    def get_opacity(self):
        return torch.sigmoid(self._opacity)

    @property
    def get_features_dc(self):
        return self._features_dc

    @property
    def get_features_rest(self):
        if self.csa_storage == "packed":
            if self._csa_probe_rest is not None:
                return self._csa_probe_rest
            return self._csa_unpack_to_dense()
        gate = getattr(self, "band_gate", None)
        if gate is not None:
            return self._features_rest * gate()
        return self._features_rest

    @property
    def get_features(self):
        return torch.cat((self._features_dc, self.get_features_rest), dim=1)

    @property
    def get_max_sh_channels(self):
        return (self.max_sh_degree + 1) ** 2 * (self.max_sh_degree_t + 1)

    def oneupSHdegree(self):
        """Advance active angular SH degree up to max_sh_degree, then temporal degree."""
        if self.active_sh_degree < self.max_sh_degree:
            self.active_sh_degree += 1
        elif self.max_sh_degree_t > 0 and self.active_sh_degree_t < self.max_sh_degree_t:
            self.active_sh_degree_t += 1

    def get_cov_t(self, scaling_modifier=1):
        """Return (N, 1) temporal variance Sigma_tt from the 4D covariance factor."""
        factor = build_scaling_rotation_4d(
            scaling_modifier * self.get_scaling_xyzt, self._rotation, self._rotation_r
        )
        return (factor[:, 3, :] ** 2).sum(dim=-1, keepdim=True)

    def get_marginal_t(self, timestamp, scaling_modifier=1):
        """Return (N, 1) temporal Gaussian marginal evaluated at timestamp."""
        cov_t = self.get_cov_t(scaling_modifier)
        dt = timestamp - self._t
        return torch.exp(-0.5 * (dt * dt) / cov_t)

    def get_current_covariance_and_mean_offset(self, scaling_modifier=1, timestamp=0.0):
        """Return (stripped conditional 3D covariance (N, 6), 3D mean shift (N, 3)) at timestamp."""
        factor = build_scaling_rotation_4d(
            scaling_modifier * self.get_scaling_xyzt, self._rotation, self._rotation_r
        )
        cov4 = factor @ factor.transpose(1, 2)
        cov_xx = cov4[:, :3, :3]
        cov_xt = cov4[:, :3, 3:4]
        cov_tt = cov4[:, 3:4, 3:4]
        cond_cov = cov_xx - (cov_xt @ cov_xt.transpose(1, 2)) / cov_tt
        offset = (cov_xt.squeeze(-1) / cov_tt.squeeze(-1)) * (timestamp - self._t)
        return strip_symmetric(cond_cov), offset

    # ---- Mip-Splatting 3D smoothing filter ---------------------------------

    @torch.no_grad()
    def get_filter_3D(self):
        """Return contiguous (N,) Mip-Splatting 3D smoothing standard deviation, building lazily."""
        n = int(self._xyz.shape[0])
        if self.filter_3D is not None and self.filter_3D.shape[0] == n:
            return self.filter_3D
        if self.mip_cameras is None:
            raise RuntimeError("Mip 3D smoothing filter requires mip_cameras to be bound on the model")
        device = self._xyz.device
        xyz = self._xyz.detach()
        closest_depth = torch.full((n,), 100000.0, dtype=torch.float32, device=device)
        seen = torch.zeros((n,), dtype=torch.bool, device=device)
        max_focal_x = 0.0
        for cam in self.mip_cameras:
            rot = torch.as_tensor(cam.R, dtype=torch.float32, device=device)
            trans = torch.as_tensor(cam.T, dtype=torch.float32, device=device)
            width = float(cam.image_width)
            height = float(cam.image_height)
            fx = width / (2.0 * math.tan(0.5 * float(cam.FoVx)))
            fy = height / (2.0 * math.tan(0.5 * float(cam.FoVy)))
            cam_pts = xyz @ rot + trans
            depth = cam_pts[:, 2]
            safe_z = depth.clamp_min(0.001)
            u = (cam_pts[:, 0] / safe_z) * fx + 0.5 * width
            v = (cam_pts[:, 1] / safe_z) * fy + 0.5 * height
            visible = (
                (depth > 0.2)
                & (u >= -0.15 * width)
                & (u <= 1.15 * width)
                & (v >= -0.15 * height)
                & (v <= 1.15 * height)
            )
            closest_depth = torch.where(visible, torch.minimum(closest_depth, safe_z), closest_depth)
            seen |= visible
            if fx > max_focal_x:
                max_focal_x = fx
        if bool(seen.any()):
            closest_depth = torch.where(seen, closest_depth, closest_depth[seen].max())
        if max_focal_x <= 0.0:
            raise RuntimeError("Mip 3D smoothing filter requires at least one camera with positive focal length")
        self.filter_3D = ((closest_depth / max_focal_x) * math.sqrt(0.2)).contiguous()
        return self.filter_3D

    # ---- Optimizer surgery, pruning, and opacity edits ---------------------

    def _replace_param_tensor(self, tensor, group_name):
        for opt in self._all_optimizers():
            for group in opt.param_groups:
                if group.get("name") != group_name:
                    continue
                if group_name == "f_rest" and self.csa_storage == "packed":
                    continue
                old_param = group["params"][0]
                new_param = nn.Parameter(tensor.detach().requires_grad_(True))
                old_state = opt.state.pop(old_param, None)
                group["params"][0] = new_param
                if old_state:
                    new_state = {}
                    for key, val in old_state.items():
                        if key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                            new_state[key] = torch.zeros_like(new_param)
                        else:
                            new_state[key] = val
                    opt.state[new_param] = new_state
                setattr(self, _GROUP_ATTRS[group_name], new_param)
                if group_name == "f_rest":
                    self._csa_invalidate_active_row_cache()
                return new_param
        raise RuntimeError(f"Optimizer parameter group {group_name!r} was not found")

    def _prune_optimizer_params(self, keep):
        touched_frest = False
        optimizers = self._all_optimizers()
        if not optimizers:
            for name, attr in _GROUP_ATTRS.items():
                if name == "f_rest" and self.csa_storage == "packed":
                    continue
                old_param = getattr(self, attr)
                new_param = nn.Parameter(old_param.detach()[keep].clone().requires_grad_(True))
                if old_param.grad is not None:
                    new_param.grad = old_param.grad.detach()[keep].clone()
                setattr(self, attr, new_param)
                touched_frest = touched_frest or (name == "f_rest")
            if touched_frest:
                self._csa_invalidate_active_row_cache()
            return

        for opt in optimizers:
            for group in opt.param_groups:
                name = group.get("name")
                if name == "f_rest" and self.csa_storage == "packed":
                    continue
                old_param = group["params"][0]
                old_grad = old_param.grad
                kept_grad = None
                if old_grad is not None:
                    kept_grad = old_grad.detach()[keep].clone()
                    old_param.grad = None
                    del old_grad
                old_state = opt.state.pop(old_param, None)
                new_state = None
                if old_state:
                    new_state = {}
                    old_shape = tuple(old_param.shape)
                    # Pop keys one by one so old moment buffers free immediately after slicing.
                    for key in list(old_state.keys()):
                        val = old_state.pop(key)
                        if torch.is_tensor(val) and tuple(val.shape) == old_shape:
                            new_state[key] = val[keep].clone()
                        else:
                            new_state[key] = val
                new_param = nn.Parameter(old_param.detach()[keep].clone().requires_grad_(True))
                if kept_grad is not None:
                    new_param.grad = kept_grad
                group["params"][0] = new_param
                if new_state is not None:
                    opt.state[new_param] = new_state
                if name in _GROUP_ATTRS:
                    setattr(self, _GROUP_ATTRS[name], new_param)
                touched_frest = touched_frest or (name == "f_rest")
        if touched_frest:
            self._csa_invalidate_active_row_cache()

    @torch.no_grad()
    def prune_points(self, mask):
        """Remove Gaussians where mask is True across parameters, optimizers, stats, and CSA state."""
        drop = torch.as_tensor(mask, dtype=torch.bool, device=self._xyz.device)
        old_count = int(self._xyz.shape[0])
        if drop.ndim != 1 or int(drop.numel()) != old_count:
            raise ValueError(f"prune mask has shape {tuple(drop.shape)}, expected ({old_count},)")
        keep = ~drop

        self._prune_optimizer_params(keep)
        if self.xyz_gradient_accum.shape[0] == old_count:
            self.xyz_gradient_accum = self.xyz_gradient_accum[keep]
        if self.denom.shape[0] == old_count:
            self.denom = self.denom[keep]
        if self.max_radii2D.shape[0] == old_count:
            self.max_radii2D = self.max_radii2D[keep]
        if self.t_gradient_accum.shape[0] == old_count:
            self.t_gradient_accum = self.t_gradient_accum[keep]
        if self.xyz_gradient_accum_abs.shape[0] == old_count:
            self.xyz_gradient_accum_abs = self.xyz_gradient_accum_abs[keep]
        self.filter_3D = None

        if self.csa_levels is not None:
            if self.csa_storage == "packed":
                self._csa_prune_packed(keep)
                self._csa_invalidate_active_row_cache()
            else:
                self.csa_levels = self.csa_levels[keep]
                if self.csa_units is not None:
                    self.csa_units = self.csa_units[keep]
                self._csa_invalidate_active_row_cache()
                max_level = int(self.csa_levels.max().item()) if self.csa_levels.numel() > 0 else 0
                self._csa_apply_active_level(max_level)

    def _reset_densification_stats(self):
        n = int(self._xyz.shape[0])
        device = self._xyz.device
        self.xyz_gradient_accum = torch.zeros((n, 1), dtype=torch.float32, device=device)
        self.xyz_gradient_accum_abs = torch.zeros((n, 1), dtype=torch.float32, device=device)
        self.t_gradient_accum = torch.zeros((n, 1), dtype=torch.float32, device=device)
        self.denom = torch.zeros((n, 1), dtype=torch.float32, device=device)
        self.max_radii2D = torch.zeros((n,), dtype=torch.float32, device=device)

    def _append_gaussians(self, extra_params):
        optimizers = self._all_optimizers()
        if not optimizers:
            raise RuntimeError("training_setup must be called before appending Gaussians")
        touched_frest = False
        for opt in optimizers:
            for group in opt.param_groups:
                name = group.get("name")
                if name == "f_rest" and self.csa_storage == "packed":
                    continue
                extension = extra_params[name]
                old_param = group["params"][0]
                old_grad = old_param.grad
                new_grad = None
                if old_grad is not None:
                    new_grad = torch.cat((old_grad.detach(), torch.zeros_like(extension)), dim=0)
                    old_param.grad = None
                    del old_grad
                old_state = opt.state.pop(old_param, None)
                new_state = None
                if old_state:
                    new_state = {}
                    old_shape = tuple(old_param.shape)
                    for key in list(old_state.keys()):
                        val = old_state.pop(key)
                        if torch.is_tensor(val) and tuple(val.shape) == old_shape:
                            new_state[key] = torch.cat((val, torch.zeros_like(extension)), dim=0)
                        else:
                            new_state[key] = val
                new_param = nn.Parameter(
                    torch.cat((old_param.detach(), extension.detach()), dim=0).requires_grad_(True)
                )
                if new_grad is not None:
                    new_param.grad = new_grad
                group["params"][0] = new_param
                if new_state is not None:
                    opt.state[new_param] = new_state
                setattr(self, _GROUP_ATTRS[name], new_param)
                touched_frest = touched_frest or (name == "f_rest")
        if touched_frest:
            self._csa_invalidate_active_row_cache()
        self._reset_densification_stats()
        self.filter_3D = None

    @torch.no_grad()
    def reset_opacity(self):
        """Clamp activated opacity to at most 0.01 and zero its Adam moments."""
        logits = self.inverse_opacity_activation(self.get_opacity.clamp(max=0.01))
        self._replace_param_tensor(logits, "opacity")

    @torch.no_grad()
    def decay_opacity(self, val=0.9995):
        """Scale activated opacity by val and zero its Adam moments."""
        logits = self.inverse_opacity_activation(self.get_opacity * float(val))
        self._replace_param_tensor(logits, "opacity")

    # ---- Densification, pruning, and final pruning -------------------------

    def _append_packed_sh_children(self, parent_idx, child_levels):
        child_lengths = rest_prefix_tensor(child_levels.long())
        added_rows = int(child_lengths.sum().item())
        if added_rows == 0:
            return
        dev = self._features_dc.device
        old_param = self._sh_packed
        old_packed = old_param.detach()
        old_grad = old_param.grad
        owners = torch.repeat_interleave(parent_idx, child_lengths, output_size=added_rows)
        starts = torch.cumsum(child_lengths, dim=0) - child_lengths
        within = (
            torch.arange(added_rows, dtype=torch.long, device=dev)
            - torch.repeat_interleave(starts, child_lengths, output_size=added_rows)
        )
        extra_rows = old_packed[self._sh_row_ptr[owners] + within]
        new_packed = torch.cat((old_packed, extra_rows), dim=0)
        new_grad = None
        if old_grad is not None:
            new_grad = torch.cat((old_grad.detach(), torch.zeros_like(extra_rows)), dim=0)
            old_param.grad = None
            del old_grad
        opt = self.frest_optimizer()
        old_state = None
        if opt is not None:
            for group in opt.param_groups:
                if group.get("name") == "f_rest":
                    old_state = opt.state.get(group["params"][0], None)
                    break
        new_state = None
        if old_state:
            new_state = {}
            old_shape = tuple(old_param.shape)
            for key, val in old_state.items():
                if torch.is_tensor(val) and tuple(val.shape) == old_shape:
                    new_state[key] = torch.cat((val, torch.zeros_like(extra_rows)), dim=0)
                else:
                    new_state[key] = val
        self._csa_set_packed_param(new_packed, new_state, new_grad)

    def _extend_csa_children(self, parent_idx, child_levels, child_units=None):
        if self.csa_levels is None:
            return
        if self.csa_storage == "packed":
            self._append_packed_sh_children(parent_idx, child_levels)
            self.csa_levels = torch.cat((self.csa_levels, child_levels), dim=0)
            self._csa_build_index()
            self._csa_invalidate_active_row_cache()
        else:
            self.csa_levels = torch.cat((self.csa_levels, child_levels), dim=0)
            if self.csa_units is not None and child_units is not None:
                self.csa_units = torch.cat((self.csa_units, child_units), dim=0)
            self._csa_invalidate_active_row_cache()
            self.csa_apply_value_mask()

    def _clone_selected(self, selected_mask):
        parent_idx = torch.nonzero(selected_mask, as_tuple=True)[0]
        if parent_idx.numel() == 0:
            self._reset_densification_stats()
            return parent_idx
        extra = {
            "xyz": self._xyz.detach()[parent_idx],
            "f_dc": self._features_dc.detach()[parent_idx],
            "opacity": self._opacity.detach()[parent_idx],
            "scaling": self._scaling.detach()[parent_idx],
            "rotation": self._rotation.detach()[parent_idx],
            "t": self._t.detach()[parent_idx],
            "scaling_t": self._scaling_t.detach()[parent_idx],
            "rotation_r": self._rotation_r.detach()[parent_idx],
        }
        if self.csa_storage != "packed":
            extra["f_rest"] = self._features_rest.detach()[parent_idx]

        child_levels = child_units = None
        if self.csa_levels is not None:
            if self.csa_topology_inherit:
                child_levels = self.csa_levels[parent_idx]
                if self.csa_units is not None:
                    child_units = self.csa_units[parent_idx]
            else:
                child_levels = torch.zeros(
                    (parent_idx.shape[0],), dtype=self.csa_levels.dtype, device=self.csa_levels.device
                )
                if self.csa_units is not None:
                    child_units = torch.zeros(
                        (parent_idx.shape[0], self.csa_units.shape[1]),
                        dtype=self.csa_units.dtype,
                        device=self.csa_units.device,
                    )

        self._append_gaussians(extra)
        self._extend_csa_children(parent_idx, child_levels, child_units)
        return parent_idx

    def _split_selected(self, selected_mask, n_splits=2):
        parent_idx = torch.nonzero(selected_mask, as_tuple=True)[0]
        k = int(parent_idx.shape[0])
        if k == 0:
            self._reset_densification_stats()
            return selected_mask, parent_idx

        stds = self.get_scaling_xyzt.detach()[parent_idx].repeat(n_splits, 1)
        samples = torch.normal(mean=torch.zeros_like(stds), std=stds)
        rots = build_rotation_4d(
            self._rotation.detach()[parent_idx], self._rotation_r.detach()[parent_idx]
        ).repeat(n_splits, 1, 1)
        parent_xyzt = self.get_xyzt.detach()[parent_idx].repeat(n_splits, 1)
        child_xyzt = torch.bmm(rots, samples.unsqueeze(-1)).squeeze(-1) + parent_xyzt

        divisor = 0.8 * n_splits
        child_scaling = torch.log(self.get_scaling.detach()[parent_idx] / divisor).repeat(n_splits, 1)
        child_scaling_t = torch.log(self.get_scaling_t.detach()[parent_idx] / divisor).repeat(n_splits, 1)
        extra = {
            "xyz": child_xyzt[:, :3],
            "f_dc": self._features_dc.detach()[parent_idx].repeat(n_splits, 1, 1),
            "opacity": self._opacity.detach()[parent_idx].repeat(n_splits, 1),
            "scaling": child_scaling,
            "rotation": self._rotation.detach()[parent_idx].repeat(n_splits, 1),
            "t": child_xyzt[:, 3:4],
            "scaling_t": child_scaling_t,
            "rotation_r": self._rotation_r.detach()[parent_idx].repeat(n_splits, 1),
        }
        if self.csa_storage != "packed":
            extra["f_rest"] = self._features_rest.detach()[parent_idx].repeat(n_splits, 1, 1)

        child_levels = child_units = None
        if self.csa_levels is not None:
            parent_levels = self.csa_levels[parent_idx]
            if self.csa_topology_inherit:
                child_levels = parent_levels.repeat(n_splits)
                if self.csa_units is not None:
                    child_units = self.csa_units[parent_idx].repeat(n_splits, 1)
            else:
                zero_levels = torch.zeros(
                    ((n_splits - 1) * k,), dtype=parent_levels.dtype, device=parent_levels.device
                )
                child_levels = torch.cat((parent_levels, zero_levels), dim=0)
                if self.csa_units is not None:
                    zero_units = torch.zeros(
                        ((n_splits - 1) * k, self.csa_units.shape[1]),
                        dtype=self.csa_units.dtype,
                        device=self.csa_units.device,
                    )
                    child_units = torch.cat((self.csa_units[parent_idx], zero_units), dim=0)

        self._append_gaussians(extra)
        self._extend_csa_children(parent_idx.repeat(n_splits), child_levels, child_units)
        prune_filter = torch.cat(
            (selected_mask, torch.zeros((n_splits * k,), dtype=torch.bool, device=selected_mask.device)),
            dim=0,
        )
        self.prune_points(prune_filter)
        return selected_mask, parent_idx

    @torch.no_grad()
    def densify_and_prune(self, max_grad, min_opacity, extent, max_screen_size, radii):
        """Standard gradient-threshold clone, 4D split, and prune; returns provenance indices."""
        del radii
        device = self._xyz.device
        n0 = int(self._xyz.shape[0])
        raw_g = self.xyz_gradient_accum / self.denom
        g = torch.where(torch.isnan(raw_g), torch.zeros_like(raw_g), raw_g).reshape(-1)
        provenance = torch.arange(n0, dtype=torch.int64, device=device)

        clone_mask = (g.abs() >= max_grad) & (self.get_scaling.max(dim=1).values <= self.percent_dense * extent)
        cloned_idx = self._clone_selected(clone_mask)
        if cloned_idx.numel() > 0:
            provenance = torch.cat((provenance, provenance[cloned_idx]), dim=0)

        n1 = int(self._xyz.shape[0])
        g_padded = torch.zeros((n1,), dtype=g.dtype, device=device)
        g_padded[:n0] = g
        split_mask = (g_padded >= max_grad) & (
            self.get_scaling.max(dim=1).values > self.percent_dense * extent
        )
        split_mask, split_idx = self._split_selected(split_mask, n_splits=2)
        if split_idx.numel() > 0:
            provenance = torch.cat((provenance[~split_mask], provenance[split_idx].repeat(2)), dim=0)

        prune_mask = self.get_opacity.squeeze(-1) < min_opacity
        if max_screen_size:
            prune_mask = prune_mask | (self.max_radii2D > max_screen_size) | (
                self.get_scaling.max(dim=1).values > 0.1 * extent
            )
        self.prune_points(prune_mask)
        provenance = provenance[~prune_mask]

        if self.csa_levels is not None and self.csa_storage != "packed":
            self.csa_apply_value_mask()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if int(provenance.shape[0]) != int(self._xyz.shape[0]):
            raise RuntimeError("Provenance length does not match post-densification Gaussian count")
        return provenance

    def _sample_vcp_prune_mask(self, cand_mask, prune_scores, aggressive):
        budget = int(cand_mask.sum().item()) // 2
        if budget <= 0:
            return None
        n = int(cand_mask.shape[0])
        device = cand_mask.device
        pool = (
            torch.nonzero(cand_mask, as_tuple=True)[0]
            if aggressive
            else torch.arange(n, dtype=torch.long, device=device)
        )
        weights = 1.0 / (1e-6 + (1.0 - prune_scores[pool]))
        if (
            not bool(torch.isfinite(weights).all())
            or bool((weights < 0.0).any())
            or float(weights.sum().item()) <= 0.0
        ):
            weights = torch.ones_like(weights)
        picked = torch.multinomial(weights, budget, replacement=False)
        sampled = torch.zeros((n,), dtype=torch.bool, device=device)
        sampled[pool[picked]] = True
        return cand_mask & sampled

    def _fastgs_growth_masks(self, importance_score, args, extent):
        device = self._xyz.device
        n0 = int(self._xyz.shape[0])
        if importance_score is None:
            raise ValueError("importance_score is required for densify_and_prune_fastgs")
        imp = torch.as_tensor(importance_score, device=device).reshape(-1)
        if int(imp.shape[0]) != n0:
            raise ValueError(f"importance_score has length {imp.shape[0]}, expected {n0}")

        raw_g = self.xyz_gradient_accum / self.denom
        g = torch.where(torch.isnan(raw_g), torch.zeros_like(raw_g), raw_g).reshape(-1)
        raw_h = self.xyz_gradient_accum_abs / self.denom
        h = torch.where(torch.isnan(raw_h), torch.zeros_like(raw_h), raw_h).reshape(-1)
        max_scale = self.get_scaling.max(dim=1).values
        metric_thresh = float(getattr(args, "fastgs_metric_thresh", 5.0))
        size_cut = float(args.dense) * extent
        clone_mask = (imp > metric_thresh) & (max_scale <= size_cut) & (g.abs() >= float(args.grad_thresh))
        split_mask = (imp > metric_thresh) & (max_scale > size_cut) & (h.abs() >= float(args.grad_abs_thresh))
        return clone_mask, split_mask

    @torch.no_grad()
    def densify_and_prune_fastgs(
        self, max_screen_size, min_opacity, extent, radii, args, importance_score=None, pruning_score=None
    ):
        """Multi-view consistency (VCD/VCP) densification, weighted pruning, and opacity capping."""
        del radii
        device = self._xyz.device
        n0 = int(self._xyz.shape[0])
        aggressive = bool(getattr(args, "fastgs_aggressive_pruning", False))
        clone_mask, split_mask_0 = self._fastgs_growth_masks(importance_score, args, extent)
        radii_snap = self.max_radii2D.detach().clone()
        prune_scores = None
        if pruning_score is not None:
            prune_scores = torch.as_tensor(pruning_score, device=device, dtype=torch.float32).reshape(-1)
            if int(prune_scores.shape[0]) != n0:
                raise ValueError(f"pruning_score has length {prune_scores.shape[0]}, expected {n0}")

        provenance = torch.arange(n0, dtype=torch.int64, device=device)
        if self.csa_levels is not None and self.csa_units is not None:
            raise RuntimeError("Split band units require stock densification")
        cloned_idx = self._clone_selected(clone_mask)
        if cloned_idx.numel() > 0:
            provenance = torch.cat((provenance, provenance[cloned_idx]), dim=0)
            radii_snap = torch.cat((radii_snap, radii_snap[cloned_idx]), dim=0)
            if prune_scores is not None:
                prune_scores = torch.cat((prune_scores, prune_scores[cloned_idx]), dim=0)

        n1 = int(self._xyz.shape[0])
        split_mask = torch.zeros((n1,), dtype=torch.bool, device=device)
        split_mask[:n0] = split_mask_0
        split_mask, split_idx = self._split_selected(split_mask, n_splits=2)
        if split_idx.numel() > 0:
            provenance = torch.cat((provenance[~split_mask], provenance[split_idx].repeat(2)), dim=0)
            radii_snap = torch.cat((radii_snap[~split_mask], radii_snap[split_idx].repeat(2)), dim=0)
            if prune_scores is not None:
                prune_scores = torch.cat((prune_scores[~split_mask], prune_scores[split_idx].repeat(2)), dim=0)

        n2 = int(self._xyz.shape[0])
        if int(radii_snap.shape[0]) != n2:
            raise ValueError(f"Remapped max_radii2D length {radii_snap.shape[0]} != Gaussian count {n2}")

        cand_mask = self.get_opacity.squeeze(-1) < min_opacity
        if max_screen_size:
            cand_mask = cand_mask | (self.get_scaling.max(dim=1).values > 0.1 * extent)
            if aggressive:
                cand_mask = cand_mask | (radii_snap > max_screen_size)
        drop_mask = (
            cand_mask
            if prune_scores is None
            else self._sample_vcp_prune_mask(cand_mask, prune_scores, aggressive)
        )
        if drop_mask is not None:
            self.prune_points(drop_mask)
            provenance = provenance[~drop_mask]

        capped_logits = self.inverse_opacity_activation(self.get_opacity.clamp(max=0.8))
        self._replace_param_tensor(capped_logits, "opacity")
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if int(provenance.shape[0]) != int(self._xyz.shape[0]):
            raise RuntimeError("Provenance length does not match post-densification Gaussian count")
        return provenance

    @torch.no_grad()
    def final_prune_fastgs(self, min_opacity, pruning_score=None):
        """Prune low-opacity or high-pruning-score Gaussians, guarding against emptying the model."""
        n = int(self._xyz.shape[0])
        device = self._xyz.device
        drop_mask = self.get_opacity.squeeze(-1) < min_opacity
        if pruning_score is not None:
            scores = torch.as_tensor(pruning_score, device=device).reshape(-1)
            if int(scores.shape[0]) != n:
                raise ValueError(f"pruning_score has length {scores.shape[0]}, expected {n}")
            drop_mask = drop_mask | (scores > 0.9)
        if n > 0 and bool(drop_mask.all()):
            print(f"\n[fastgs] final prune skipped: it would remove all {n} Gaussians")
            return torch.ones((n,), dtype=torch.bool, device=device)
        self.prune_points(drop_mask)
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return ~drop_mask

    # ---- PLY and packed model persistence ----------------------------------

    @torch.no_grad()
    def save_ply(self, path):
        """Write the 4D model as a binary little-endian PLY via utils.ply_io.write_ply."""
        parent = os.path.dirname(path)
        if parent:
            mkdir_p(parent)
        n = int(self._xyz.shape[0])
        rest_dense = (
            self.csa_dense_rest_for_save()
            if self.csa_storage == "packed"
            else self._features_rest.detach()
        )
        r = int(rest_dense.shape[1])

        xyz = self._xyz.detach().cpu().numpy().astype(np.float32, copy=False)
        normals = np.zeros((n, 3), dtype=np.float32)
        f_dc = self._features_dc.detach().reshape(n, 3).cpu().numpy().astype(np.float32, copy=False)
        # Channel-major flatten matches existing PLY checkpoints: all R rows, then G, then B.
        f_rest = (
            rest_dense.transpose(1, 2)
            .reshape(n, 3 * r)
            .contiguous()
            .cpu()
            .numpy()
            .astype(np.float32, copy=False)
        )
        opacity = self._opacity.detach().reshape(n).cpu().numpy().astype(np.float32, copy=False)
        scale = self._scaling.detach().cpu().numpy().astype(np.float32, copy=False)
        rot = self._rotation.detach().cpu().numpy().astype(np.float32, copy=False)
        t_mean = self._t.detach().reshape(n).cpu().numpy().astype(np.float32, copy=False)
        t_scale = self._scaling_t.detach().reshape(n).cpu().numpy().astype(np.float32, copy=False)
        rquat = self._rotation_r.detach().cpu().numpy().astype(np.float32, copy=False)

        props = [
            ("x", xyz[:, 0]), ("y", xyz[:, 1]), ("z", xyz[:, 2]),
            ("nx", normals[:, 0]), ("ny", normals[:, 1]), ("nz", normals[:, 2]),
            ("f_dc_0", f_dc[:, 0]), ("f_dc_1", f_dc[:, 1]), ("f_dc_2", f_dc[:, 2]),
        ]
        props.extend((f"f_rest_{i}", f_rest[:, i]) for i in range(3 * r))
        props.append(("opacity", opacity))
        props.extend((f"scale_{i}", scale[:, i]) for i in range(3))
        props.extend((f"rot_{i}", rot[:, i]) for i in range(4))
        props.append(("t_mean", t_mean))
        props.append(("t_scale", t_scale))
        props.extend((f"rquat_{i}", rquat[:, i]) for i in range(4))
        write_ply(path, props)

    def load_ply(self, path, use_train_test_exp=False):
        """Load a 4D Gaussian model from a PLY file via utils.ply_io.read_ply."""
        del use_train_test_exp
        props = read_ply(path)
        rquat_names = _sorted_indexed_keys(props, "rquat_")
        if "t_mean" not in props or "t_scale" not in props or len(rquat_names) != 4:
            raise ValueError(
                f"4D GaussianModel cannot load a 3D PLY: missing t_mean, t_scale, or 4 rquat_* in {path}"
            )
        for required in ("x", "y", "z", "opacity", "f_dc_0", "f_dc_1", "f_dc_2"):
            if required not in props:
                raise ValueError(f"PLY file {path} is missing required property {required!r}")
        scale_names = _sorted_indexed_keys(props, "scale_", exclude_prefix="scale_t")
        rot_names = _sorted_indexed_keys(props, "rot_")
        rest_names = _sorted_indexed_keys(props, "f_rest_")
        if len(scale_names) != 3 or len(rot_names) != 4:
            raise ValueError(
                f"PLY file {path} must have 3 scale_* and 4 rot_* properties, "
                f"got {len(scale_names)} and {len(rot_names)}"
            )
        expected_rest = self.get_max_sh_channels - 1
        if len(rest_names) != 3 * expected_rest:
            raise ValueError(
                f"PLY file {path} has {len(rest_names)} f_rest_* properties, "
                f"expected {3 * expected_rest}"
            )

        xyz = np.stack([props["x"], props["y"], props["z"]], axis=1).astype(np.float32, copy=False)
        n = int(xyz.shape[0])
        f_dc = np.stack(
            [props["f_dc_0"], props["f_dc_1"], props["f_dc_2"]], axis=1
        ).astype(np.float32, copy=False)[:, None, :]
        if expected_rest > 0:
            flat_rest = np.stack([props[k] for k in rest_names], axis=1).astype(np.float32, copy=False)
            f_rest = np.ascontiguousarray(flat_rest.reshape(n, 3, expected_rest).transpose(0, 2, 1))
        else:
            f_rest = np.zeros((n, 0, 3), dtype=np.float32)
        opacity = np.asarray(props["opacity"], dtype=np.float32)[:, None]
        scale = np.stack([props[k] for k in scale_names], axis=1).astype(np.float32, copy=False)
        rot = np.stack([props[k] for k in rot_names], axis=1).astype(np.float32, copy=False)
        t_mean = np.asarray(props["t_mean"], dtype=np.float32)[:, None]
        t_scale = np.asarray(props["t_scale"], dtype=np.float32)[:, None]
        rquat = np.stack([props[k] for k in rquat_names], axis=1).astype(np.float32, copy=False)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        loaded = {
            "_xyz": xyz,
            "_features_dc": f_dc,
            "_features_rest": f_rest,
            "_opacity": opacity,
            "_scaling": scale,
            "_rotation": rot,
            "_t": t_mean,
            "_scaling_t": t_scale,
            "_rotation_r": rquat,
        }
        for attr, arr in loaded.items():
            setattr(
                self,
                attr,
                nn.Parameter(torch.tensor(arr, dtype=torch.float32, device=device).contiguous().requires_grad_(True)),
            )

        self.csa_storage = "dense"
        self.csa_levels = None
        self.csa_units = None
        self._sh_packed = None
        self._sh_row_ptr = None
        self._sh_scatter_idx = None
        self._sh_active_R = 0
        self.filter_3D = None
        self.max_radii2D = torch.zeros((n,), dtype=torch.float32, device=device)
        self.active_sh_degree = self.max_sh_degree
        self.active_sh_degree_t = self.max_sh_degree_t
        self._csa_invalidate_active_row_cache()

    def load_packed(self, path, use_train_test_exp=False):
        """Load a 4D model from a compact mixed-order .npz archive."""
        del use_train_test_exp
        with np.load(path) as archive:
            missing_4d = [k for k in ("t_mean", "t_scale", "rquat") if k not in archive]
            if missing_4d:
                raise ValueError(
                    f"4D GaussianModel cannot load packed archive {path}: missing {missing_4d}"
                )
            missing = [
                k for k in ("xyz", "dc", "opacity", "scale", "rot", "levels", "sh_packed")
                if k not in archive
            ]
            if missing:
                raise ValueError(f"Packed archive {path} is missing required keys {missing}")
            arrays = {
                k: np.array(archive[k], copy=True)
                for k in ("xyz", "dc", "opacity", "scale", "rot", "t_mean", "t_scale", "rquat", "levels", "sh_packed")
            }

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        n = int(arrays["xyz"].shape[0])
        dc_arr = arrays["dc"].astype(np.float32, copy=False)
        if dc_arr.ndim == 2:
            dc_arr = dc_arr[:, None, :]

        def _as_param(arr, shape=None):
            t = torch.tensor(arr, dtype=torch.float32, device=device)
            if shape is not None:
                t = t.reshape(shape)
            return nn.Parameter(t.contiguous().requires_grad_(True))

        self._xyz = _as_param(arrays["xyz"], (n, 3))
        self._features_dc = _as_param(dc_arr, (n, 1, 3))
        self._opacity = _as_param(arrays["opacity"], (n, 1))
        self._scaling = _as_param(arrays["scale"], (n, 3))
        self._rotation = _as_param(arrays["rot"], (n, 4))
        self._t = _as_param(arrays["t_mean"], (n, 1))
        self._scaling_t = _as_param(arrays["t_scale"], (n, 1))
        self._rotation_r = _as_param(arrays["rquat"], (n, 4))

        self._features_rest = torch.empty(0, dtype=torch.float32, device=device)
        self.csa_storage = "packed"
        self.csa_units = None
        self.csa_levels = torch.tensor(arrays["levels"], dtype=torch.uint8, device=device).reshape(-1)
        if int(self.csa_levels.shape[0]) != n:
            raise ValueError(
                f"Packed levels length {self.csa_levels.shape[0]} does not match Gaussian count {n}"
            )
        self._csa_build_index()

        packed = torch.tensor(
            arrays["sh_packed"].astype(np.float32, copy=False), dtype=torch.float32, device=device
        ).contiguous()
        expected_rows = int(self._sh_row_ptr[-1].item())
        if packed.ndim != 2 or tuple(packed.shape) != (expected_rows, 3):
            raise ValueError(
                f"Packed sh_packed shape {tuple(packed.shape)} does not match expected ({expected_rows}, 3)"
            )
        self._sh_packed = nn.Parameter(packed.requires_grad_(True))
        self.filter_3D = None
        self.max_radii2D = torch.zeros((n,), dtype=torch.float32, device=device)
        self._csa_invalidate_active_row_cache()

    # ---- Checkpoint capture and restore ------------------------------------

    def _named_optimizer_parameters(self):
        inventory = {}
        seen_ids = set()
        for opt in self._all_optimizers():
            for group in opt.param_groups:
                name = group.get("name")
                if not isinstance(name, str) or not name:
                    raise ValueError(f"Optimizer group has invalid name {name!r}")
                params = group.get("params", ())
                if len(params) != 1:
                    raise ValueError(f"Optimizer group {name!r} must hold 1 parameter, got {len(params)}")
                param = params[0]
                if name in inventory:
                    raise ValueError(f"Duplicate optimizer group name {name!r}")
                if id(param) in seen_ids:
                    raise ValueError(f"Parameter in group {name!r} appears in more than one group")
                inventory[name] = param
                seen_ids.add(id(param))
        return inventory

    def _capture_pending_gradients(self):
        pending = {}
        for name, param in self._named_optimizer_parameters().items():
            grad = None
            if param.grad is not None:
                grad = param.grad.detach()
                if name == "f_rest" and self._csa_active_sh_adam_supported():
                    grad = grad.clone()
                    grad.masked_fill_(~self.csa_row_mask().unsqueeze(-1), 0.0)
            pending[name] = {
                "shape": tuple(int(dim) for dim in param.shape),
                "dtype": str(param.dtype),
                "device": str(param.device),
                "grad": grad,
            }
        return pending

    def _restore_pending_gradients(self, pending):
        if not isinstance(pending, dict):
            raise ValueError("Checkpoint pending_gradients must be a dict")
        inventory = self._named_optimizer_parameters()
        saved_keys = set(pending.keys()) - {"exposure"}
        expected_keys = set(inventory.keys())
        if saved_keys != expected_keys:
            missing = sorted(expected_keys - saved_keys)
            unexpected = sorted(saved_keys - expected_keys)
            raise ValueError(
                f"Checkpoint pending_gradients keys mismatch: missing={missing}, unexpected={unexpected}"
            )
        required = {"shape", "dtype", "device", "grad"}
        for name, param in inventory.items():
            entry = pending[name]
            if not isinstance(entry, dict) or not required.issubset(entry.keys()):
                raise ValueError(f"Checkpoint pending_gradients[{name!r}] is malformed")
            expected_shape = tuple(int(dim) for dim in param.shape)
            if tuple(int(dim) for dim in entry["shape"]) != expected_shape:
                raise ValueError(
                    f"Pending gradient shape mismatch for {name!r}: {entry['shape']} != {expected_shape}"
                )
            if str(entry["dtype"]) != str(param.dtype):
                raise ValueError(
                    f"Pending gradient dtype mismatch for {name!r}: {entry['dtype']} != {param.dtype}"
                )
            if str(entry["device"]) != str(param.device):
                raise ValueError(
                    f"Pending gradient device mismatch for {name!r}: {entry['device']} != {param.device}"
                )
            grad = entry["grad"]
            if grad is None:
                param.grad = None
            else:
                if (
                    not torch.is_tensor(grad)
                    or tuple(grad.shape) != expected_shape
                    or grad.dtype != param.dtype
                    or grad.device != param.device
                ):
                    raise ValueError(f"Pending gradient tensor mismatch for {name!r}")
                param.grad = grad.detach()

    def capture(self):
        """Serialize model parameters, optimizer states, CSA metadata, and pending gradients (v4)."""
        packed = self.csa_storage == "packed"
        extras = {
            "version": 4,
            "gaussian_dim": 4,
            **{key: getattr(self, attr) for key, attr in _CHECKPOINT_4D_EXTRA_SLOTS},
            "t_gradient_accum": self.t_gradient_accum,
            "active_sh_degree_t": int(self.active_sh_degree_t),
            "mip_kernel_size": float(self.mip_kernel_size),
            "mip_filter_3d": bool(self.mip_filter_3d),
            "xyz_gradient_accum_abs": self.xyz_gradient_accum_abs,
            "shoptimizer": self.shoptimizer.state_dict() if self.shoptimizer is not None else None,
            "exposure": None,
            "exposure_optimizer": None,
            "exposure_mapping": None,
            "pending_gradients": self._capture_pending_gradients(),
            "csa_topology_inherit": bool(self.csa_topology_inherit),
            "csa_storage": self.csa_storage,
            "sh_packed": self._sh_packed.detach() if packed and self._sh_packed is not None else None,
            "packed_levels": self.csa_levels.detach() if packed and self.csa_levels is not None else None,
            "sh_row_ptr": self._sh_row_ptr.detach() if packed and self._sh_row_ptr is not None else None,
            "sh_active_R": int(self._sh_active_R) if packed else None,
        }
        prefix_slots = _CHECKPOINT_CORE_SLOTS + _CHECKPOINT_ACCUM_SLOTS
        return (
            *(getattr(self, slot) for slot in prefix_slots),
            self.optimizer.state_dict(),
            self.spatial_lr_scale,
            self.csa_levels,
            extras,
        )

    def _restore_packed_state(self, extras):
        packed_levels = extras.get("packed_levels")
        if self.csa_levels is None:
            self.csa_levels = packed_levels
        elif packed_levels is not None:
            if not torch.equal(
                self.csa_levels.detach().to(device="cpu", dtype=torch.uint8),
                packed_levels.detach().to(device="cpu", dtype=torch.uint8),
            ):
                raise ValueError("Checkpoint csa_levels and packed_levels disagree")
        if self.csa_levels is None:
            raise ValueError("Packed checkpoint is missing csa_levels / packed_levels")
        saved_packed = extras.get("sh_packed")
        if saved_packed is None:
            raise ValueError("Packed checkpoint is missing sh_packed")

        dev = self._features_dc.device
        self.csa_levels = self.csa_levels.to(device=dev, dtype=torch.uint8)
        self._features_rest = torch.empty(0, dtype=torch.float32, device=dev)
        self._sh_packed = nn.Parameter(
            saved_packed.detach().to(device=dev, dtype=torch.float32).requires_grad_(True)
        )
        self._csa_build_index()

        expected_rows = int(self._sh_row_ptr[-1].item())
        if self._sh_packed.ndim != 2 or tuple(self._sh_packed.shape) != (expected_rows, 3):
            raise ValueError(
                f"Packed checkpoint sh_packed shape {tuple(self._sh_packed.shape)} != ({expected_rows}, 3)"
            )
        saved_ptr = extras.get("sh_row_ptr")
        if saved_ptr is not None and not torch.equal(saved_ptr.to(device=dev, dtype=torch.long), self._sh_row_ptr):
            raise ValueError("Packed checkpoint sh_row_ptr disagrees with reconstructed CSR row offsets")
        saved_active_r = extras.get("sh_active_R")
        if saved_active_r is not None and int(saved_active_r) != int(self._sh_active_R):
            raise ValueError(
                f"Packed checkpoint sh_active_R ({saved_active_r}) != reconstructed {self._sh_active_R}"
            )

    def restore(self, model_args, training_args):
        """Restore a 4D checkpoint tuple (v0..v4) and rebind both optimizers."""
        core_end = len(_CHECKPOINT_CORE_SLOTS)
        accum_end = core_end + len(_CHECKPOINT_ACCUM_SLOTS)
        if len(model_args) < accum_end + 2:
            raise ValueError(f"Expected at least {accum_end + 2} checkpoint entries, got {len(model_args)}")
        for slot, value in zip(_CHECKPOINT_CORE_SLOTS, model_args[:core_end]):
            setattr(self, slot, value)
        deferred_accums = dict(zip(_CHECKPOINT_ACCUM_SLOTS, model_args[core_end:accum_end]))
        opt_dict = model_args[accum_end]
        self.spatial_lr_scale = model_args[accum_end + 1]
        trailing = model_args[accum_end + 2 :]

        self.csa_levels = trailing[0] if len(trailing) >= 1 else None
        extras = trailing[1] if len(trailing) >= 2 and isinstance(trailing[1], dict) else {}

        version = int(extras.get("version", 0))
        if version > 4:
            raise ValueError(f"Unsupported checkpoint version {version}")
        saved_dim = int(extras.get("gaussian_dim", 3))
        if saved_dim != 4:
            raise ValueError(f"Cannot restore a {saved_dim}D checkpoint into a 4D GaussianModel")

        saved_storage = extras.get("csa_storage")
        if saved_storage == "packed":
            self.csa_storage = "packed"
            self._restore_packed_state(extras)
        elif saved_storage in (None, "dense"):
            self.csa_storage = "dense"
        else:
            raise ValueError(f"Unsupported checkpoint csa_storage {saved_storage!r}")

        for key, attr in _CHECKPOINT_4D_EXTRA_SLOTS:
            if key not in extras or extras[key] is None:
                raise ValueError(f"4D checkpoint is missing required tensor {key!r}")
            setattr(self, attr, extras[key])
        self.active_sh_degree_t = int(extras.get("active_sh_degree_t", 0))
        self.mip_kernel_size = float(extras.get("mip_kernel_size", -1.0))
        self.mip_filter_3d = bool(extras.get("mip_filter_3d", False))
        self.filter_3D = None

        self.training_setup(training_args)
        for slot, value in deferred_accums.items():
            setattr(self, slot, value)
        if extras.get("t_gradient_accum") is not None:
            self.t_gradient_accum = extras["t_gradient_accum"]
        if extras.get("xyz_gradient_accum_abs") is not None:
            self.xyz_gradient_accum_abs = extras["xyz_gradient_accum_abs"].to(device=self._xyz.device)

        self.optimizer.load_state_dict(opt_dict)
        if extras.get("shoptimizer") is not None and self.shoptimizer is not None:
            self.shoptimizer.load_state_dict(extras["shoptimizer"])

        self.csa_topology_inherit = bool(extras.get("csa_topology_inherit", False))
        self._finalize_restored_csa(version, extras)

    def _finalize_restored_csa(self, version, extras):
        if self.csa_levels is not None:
            lvl_dev = self._features_dc.device if self.csa_storage == "packed" else self._features_rest.device
            self.csa_levels = self.csa_levels.to(device=lvl_dev, dtype=torch.uint8)
            self._csa_row_bands_cache = None
            self._csa_invalidate_active_row_cache()
            if self.csa_storage == "packed":
                self._csa_build_index()
            else:
                self.csa_apply_value_mask()
                self.csa_zero_inactive_moments()

        if version >= 4:
            if "pending_gradients" not in extras:
                raise ValueError("Version-4 checkpoint is missing 'pending_gradients'")
            self._restore_pending_gradients(extras["pending_gradients"])
            if self.csa_levels is not None:
                self.csa_zero_inactive_grads(force=True)
