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

from typing import NamedTuple
import torch.nn as nn
import torch
from . import _C

PER_GAUSSIAN_SH_AVAILABLE = bool(
    getattr(_C, "supports_per_gaussian_sh", False)
)
NATIVE_SH_MAX_DEGREE = int(getattr(_C, "native_sh_max_degree", 5))
PACKED_CPS_SH_AVAILABLE = bool(
    getattr(_C, "supports_packed_cps_sh", getattr(_C, "supports_packed_csr_sh", False))
)
PACKED_CSR_SH_AVAILABLE = PACKED_CPS_SH_AVAILABLE
INFERENCE_RENDER_AVAILABLE = bool(
    getattr(_C, "supports_inference_render", False)
)


def _sh_layout_args(sh_degrees, sh_row_ptr):
    """Optional SH layout tensors, in the order this build's kernel takes them."""
    args = ()
    if PER_GAUSSIAN_SH_AVAILABLE:
        args += (sh_degrees,)
    if PACKED_CSR_SH_AVAILABLE:
        args += (sh_row_ptr,)
    return args


def cpu_deep_copy_tuple(input_tuple):
    copied_tensors = [item.cpu().clone() if isinstance(item, torch.Tensor) else item for item in input_tuple]
    return tuple(copied_tensors)

def rasterize_gaussians(
    means3D,
    means2D,
    dc,
    sh,
    colors_precomp,
    opacities,
    scales,
    rotations,
    cov3Ds_precomp,
    raster_settings,
    ts=None,
    scales_t=None,
    rotations_r=None,
    filter_3D=None,
):
    if filter_3D is None:
        filter_3D = torch.empty(0, device=means3D.device)
    if ts is None:
        ts = torch.empty(0, device=means3D.device)
    if scales_t is None:
        scales_t = torch.empty(0, device=means3D.device)
    if rotations_r is None:
        rotations_r = torch.empty(0, device=means3D.device)
    return _RasterizeGaussians.apply(
        means3D,
        means2D,
        dc,
        sh,
        colors_precomp,
        opacities,
        scales,
        rotations,
        cov3Ds_precomp,
        ts,
        scales_t,
        rotations_r,
        filter_3D,
        raster_settings,
    )

class _RasterizeGaussians(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        means3D,
        means2D,
        dc,
        sh,
        colors_precomp,
        opacities,
        scales,
        rotations,
        cov3Ds_precomp,
        ts,
        scales_t,
        rotations_r,
        filter_3D,
        raster_settings
    ):

        # Restructure arguments the way that the C++ lib expects them
        get_flag = raster_settings.get_flag
        if get_flag == None:
            get_flag = False

        sh_degrees = raster_settings.sh_degrees
        if sh_degrees is None:
            sh_degrees = torch.empty(
                0, dtype=torch.uint8, device=means3D.device
            )
        if sh_degrees.numel() and not PER_GAUSSIAN_SH_AVAILABLE:
            raise RuntimeError(
                "this Flash4DGS rasterizer extension was built without per-Gaussian SH "
                "degrees; rebuild submodules/flash4dgs-rasterizer"
            )

        sh_row_ptr = raster_settings.sh_row_ptr
        if sh_row_ptr is None:
            sh_row_ptr = torch.empty(
                0, dtype=torch.int32, device=means3D.device
            )
        if sh_row_ptr.numel() and not PACKED_CPS_SH_AVAILABLE:
            raise RuntimeError(
                "this Flash4DGS rasterizer extension was built without Compact Prefix Storage (CPS) SH; "
                "rebuild submodules/flash4dgs-rasterizer"
            )

        args_prefix = (
            raster_settings.bg,
            means3D,
            colors_precomp,
            opacities,
            scales,
            rotations,
            raster_settings.scale_modifier,
            cov3Ds_precomp,
            raster_settings.metric_map,
            raster_settings.viewmatrix,
            raster_settings.projmatrix,
            raster_settings.tanfovx,
            raster_settings.tanfovy,
            raster_settings.image_height,
            raster_settings.image_width,
            dc,
            sh,
        )
        args_suffix = (
            raster_settings.sh_degree,
            raster_settings.campos,
            raster_settings.mult,
            raster_settings.prefiltered,
            raster_settings.debug,
            get_flag,
            ts,
            scales_t,
            rotations_r,
            raster_settings.timestamp,
            raster_settings.time_duration,
            raster_settings.sh_degree_t,
            raster_settings.kernel_size,
            filter_3D,
        )
        args = (
            args_prefix + _sh_layout_args(sh_degrees, sh_row_ptr) + args_suffix
        )

        # Invoke C++/CUDA rasterizer
        if raster_settings.debug:
            cpu_args = cpu_deep_copy_tuple(args) # Copy them before they can be corrupted
            try:
                result = _C.rasterize_gaussians(*args)
            except Exception as ex:
                torch.save(cpu_args, "snapshot_fw.dump")
                print("\nAn error occured in forward. Please forward snapshot_fw.dump for debugging.")
                raise ex
        else:
            result = _C.rasterize_gaussians(*args)
        (num_rendered, num_buckets, color, radii, geomBuffer, binningBuffer,
         imgBuffer, sampleBuffer, accum_metric_counts, out_means3D) = result

        # Keep relevant tensors for backward
        ctx.raster_settings = raster_settings
        ctx.num_rendered = num_rendered
        ctx.num_buckets = num_buckets
        ctx.save_for_backward(
            colors_precomp, means3D, scales, rotations, cov3Ds_precomp,
            radii, dc, sh, sh_degrees, geomBuffer, binningBuffer, imgBuffer,
            sampleBuffer, opacities, ts, scales_t, rotations_r, out_means3D,
            filter_3D, sh_row_ptr
        )
        return color, radii, accum_metric_counts

    @staticmethod
    def backward(ctx, grad_out_color, _, g_metric):

        # Restore necessary values from context
        num_rendered = ctx.num_rendered
        num_buckets = ctx.num_buckets
        raster_settings = ctx.raster_settings
        (
            colors_precomp, means3D, scales, rotations, cov3Ds_precomp,
            radii, dc, sh, sh_degrees, geomBuffer, binningBuffer, imgBuffer,
            sampleBuffer, opacities, ts, scales_t, rotations_r, out_means3D,
            filter_3D, sh_row_ptr
        ) = ctx.saved_tensors

        # Restructure args as C++ method expects them
        args_prefix = (
            raster_settings.bg,
            means3D,
            radii,
            colors_precomp,
            scales,
            rotations,
            raster_settings.scale_modifier,
            cov3Ds_precomp,
            raster_settings.viewmatrix,
            raster_settings.projmatrix,
            raster_settings.tanfovx,
            raster_settings.tanfovy,
            grad_out_color,
            dc,
            sh,
        )
        args_suffix = (
            raster_settings.sh_degree,
            raster_settings.campos,
            geomBuffer,
            num_rendered,
            binningBuffer,
            imgBuffer,
            num_buckets,
            sampleBuffer,
            raster_settings.debug,
            opacities,
            ts,
            scales_t,
            rotations_r,
            out_means3D,
            raster_settings.timestamp,
            raster_settings.time_duration,
            raster_settings.sh_degree_t,
            raster_settings.kernel_size,
            filter_3D,
        )
        args = (
            args_prefix + _sh_layout_args(sh_degrees, sh_row_ptr) + args_suffix
        )

        # Compute gradients for relevant tensors by invoking backward method
        if raster_settings.debug:
            cpu_args = cpu_deep_copy_tuple(args) # Copy them before they can be corrupted
            try:
                grad_means2D, grad_colors_precomp, grad_opacities, grad_means3D, grad_cov3Ds_precomp, grad_dc, grad_sh, grad_scales, grad_rotations, grad_ts, grad_scales_t, grad_rotations_r = _C.rasterize_gaussians_backward(*args)
            except Exception as ex:
                torch.save(cpu_args, "snapshot_bw.dump")
                print("\nAn error occured in backward. Writing snapshot_bw.dump for debugging.\n")
                raise ex
        else:
             grad_means2D, grad_colors_precomp, grad_opacities, grad_means3D, grad_cov3Ds_precomp, grad_dc, grad_sh, grad_scales, grad_rotations, grad_ts, grad_scales_t, grad_rotations_r = _C.rasterize_gaussians_backward(*args)

        is4d = ts.numel() != 0
        grads = (
            grad_means3D,
            grad_means2D,
            grad_dc,
            grad_sh,
            grad_colors_precomp,
            grad_opacities,
            grad_scales,
            grad_rotations,
            grad_cov3Ds_precomp,
            grad_ts if is4d else None,
            grad_scales_t if is4d else None,
            grad_rotations_r if is4d else None,
            None,
            None,
        )

        return grads

class GaussianRasterizationSettings(NamedTuple):
    image_height: int
    image_width: int
    tanfovx : float
    tanfovy : float
    bg : torch.Tensor
    scale_modifier : float
    viewmatrix : torch.Tensor
    projmatrix : torch.Tensor
    sh_degree : int
    campos : torch.Tensor
    mult : float
    prefiltered : bool
    debug : bool
    get_flag : bool
    metric_map : torch.Tensor
    # Optional uint8 tensor of shape (P,). When present, each Gaussian evaluates
    # only its own active SH prefix while the coefficient storage stays dense.
    # On the 4D path the values are LINEARIZED band levels 0..5
    # (A1, A2, A3, T1, T2).
    sh_degrees : torch.Tensor = None
    # 4D (RT-4DGS) scalars; the ts/scales_t/rotations_r tensors go through
    # the rasterizer call so autograd tracks them.
    timestamp : float = 0.0
    time_duration : float = 1.0
    sh_degree_t : int = 0
    kernel_size : float = -1.0   # Mip-Splatting 2D filter; < 0 = fixed 0.3 dilation
    # Optional int32 tensor of shape (P + 1,): CSR row offsets. When present,
    # shs is the packed (T, 3) buffer that stores only each Gaussian's active
    # rows (Gaussian i at shs[sh_row_ptr[i]:sh_row_ptr[i + 1]]), sh_degrees is
    # required, and the SH gradient comes back in the same packed shape.
    sh_row_ptr : torch.Tensor = None

class GaussianRasterizer(nn.Module):
    def __init__(self, raster_settings):
        super().__init__()
        self.raster_settings = raster_settings

    def markVisible(self, positions):
        # Mark visible points (based on frustum culling for camera) with a boolean 
        with torch.no_grad():
            raster_settings = self.raster_settings
            visible = _C.mark_visible(
                positions,
                raster_settings.viewmatrix,
                raster_settings.projmatrix)
            
        return visible

    def forward(self, means3D, means2D, opacities, dc = None, shs = None, colors_precomp = None, scales = None, rotations = None, cov3D_precomp = None,
                ts = None, scales_t = None, rotations_r = None, filter_3D = None):

        raster_settings = self.raster_settings

        if (shs is None and colors_precomp is None) or (shs is not None and colors_precomp is not None):
            raise Exception('Please provide excatly one of either SHs or precomputed colors!')

        if ((scales is None or rotations is None) and cov3D_precomp is None) or ((scales is not None or rotations is not None) and cov3D_precomp is not None):
            raise Exception('Please provide exactly one of either scale/rotation pair or precomputed 3D covariance!')

        if ts is not None and (scales_t is None or rotations_r is None):
            raise Exception('The 4D path needs ts, scales_t and rotations_r together!')

        if dc is None:
            dc = torch.Tensor([])
        if shs is None:
            shs = torch.Tensor([])
        if colors_precomp is None:
            colors_precomp = torch.Tensor([])

        if scales is None:
            scales = torch.Tensor([])
        if rotations is None:
            rotations = torch.Tensor([])
        if cov3D_precomp is None:
            cov3D_precomp = torch.Tensor([])

        # Invoke C++/CUDA rasterization routine
        return rasterize_gaussians(
            means3D,
            means2D,
            dc,
            shs,
            colors_precomp,
            opacities,
            scales,
            rotations,
            cov3D_precomp,
            raster_settings,
            ts,
            scales_t,
            rotations_r,
            filter_3D
        )

class GaussianInferenceRasterizer:
    """Forward-only draw of a model whose parameters no longer change.

    The model is bound once; a frame supplies its camera and timestamp and
    gets the image back. The kernel keeps nothing for a backward pass (no
    per-bucket blending samples, no radii), so the image carries no gradient;
    GaussianRasterizer draws the same pixels with one.

    A 4D model (ts given) is baked unless bake=False: every Gaussian's
    conditioned covariance, drift direction and temporal variance are computed
    here instead of in every frame. Precomputed colours or covariances, the
    3D mip filter and the metric counts are not part of this path.
    """

    def __init__(self, means3D, opacities, dc, shs, scales, rotations,
                 sh_degree, mult, sh_degrees = None, sh_row_ptr = None,
                 ts = None, scales_t = None, rotations_r = None,
                 time_duration = 1.0, sh_degree_t = 0, scale_modifier = 1.0,
                 kernel_size = -1.0, bake = True):
        if not INFERENCE_RENDER_AVAILABLE:
            raise RuntimeError(
                "this FastGS extension was built without the inference path; "
                "rebuild external/fastgs-rast"
            )
        if ts is not None and (scales_t is None or rotations_r is None):
            raise Exception('The 4D path needs ts, scales_t and rotations_r together!')

        device = means3D.device
        empty = torch.empty(0, device=device)

        def held(tensor):
            return empty if tensor is None else tensor.detach().contiguous()

        cov_t = drift = cov3D = empty
        if ts is not None and bake:
            cov_t, drift, cov3D = _C.bake_4d(
                held(scales), held(scales_t), held(rotations),
                held(rotations_r), scale_modifier)
            scales = rotations = scales_t = rotations_r = None
        if sh_degrees is None:
            sh_degrees = torch.empty(0, dtype=torch.uint8, device=device)
        if sh_row_ptr is None:
            sh_row_ptr = torch.empty(0, dtype=torch.int32, device=device)
        # The order of RenderGaussiansCUDA's model arguments.
        self._model = (
            held(means3D), held(opacities), held(scales), held(rotations),
            held(dc), held(shs), sh_degrees, sh_row_ptr,
            held(ts), held(scales_t), held(rotations_r), cov_t, drift, cov3D,
            int(sh_degree), int(sh_degree_t), float(time_duration),
            float(scale_modifier), float(mult), float(kernel_size),
        )

    def __call__(self, bg, viewmatrix, projmatrix, campos, tanfovx, tanfovy,
                 image_height, image_width, timestamp = 0.0):
        return _C.render_gaussians(
            *self._model, bg, viewmatrix, projmatrix, campos,
            tanfovx, tanfovy, image_height, image_width, timestamp)

class SparseGaussianAdam(torch.optim.Adam):
    def __init__(self, params, lr, eps):
        super().__init__(params=params, lr=lr, eps=eps)
    
    @torch.no_grad()
    def step(self, visibility, N):
        for group in self.param_groups:
            lr = group["lr"]
            eps = group["eps"]

            assert len(group["params"]) == 1, "more than one tensor in group"
            param = group["params"][0]
            if param.grad is None:
                continue

            # Lazy state initialization
            state = self.state[param]
            if len(state) == 0:
                state['step'] = torch.tensor(0.0, dtype=torch.float32)
                state['exp_avg'] = torch.zeros_like(param, memory_format=torch.preserve_format)
                state['exp_avg_sq'] = torch.zeros_like(param, memory_format=torch.preserve_format)


            stored_state = self.state.get(param, None)
            exp_avg = stored_state["exp_avg"]
            exp_avg_sq = stored_state["exp_avg_sq"]
            M = param.numel() // N
            _C.adamUpdate(param, param.grad, exp_avg, exp_avg_sq, visibility, lr, 0.9, 0.999, eps, N, M)
