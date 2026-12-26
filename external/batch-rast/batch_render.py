"""Single-view rendering and frozen inference on the batch 4D Gaussian rasterizer.

The kernel holds one draw at a time: differentiating after a later draw raises.
"""
import math
import weakref

import torch

import diff_gaussian_rasterization_batch as batch

PARAMETERS = ("_xyz", "_t", "_scaling", "_scaling_t", "_rotation", "_rotation_r", "_opacity", "_features_dc")
SH_C0 = 0.28209479177387814
_LEVEL_ROWS = (0, 3, 8, 15, 31, 47)
_row_ptr_cache = {}
_bg_cache = (lambda: None, -1, (0.0, 0.0, 0.0))
_int32_ptr_cache = (lambda: None, None)


def level_cap(pc):
    degree = int(pc.active_sh_degree)
    return degree + (int(pc.active_sh_degree_t) if degree >= 3 else 0)


def time_duration(pc):
    return float(pc.time_duration[1] - pc.time_duration[0])


def _background(bg_color):
    # Cache by identity and version counter to avoid a GPU sync on every frame while catching in-place edits.
    global _bg_cache
    if bg_color.is_inference():
        return tuple(bg_color.tolist())
    ref, version, value = _bg_cache
    if ref() is bg_color and bg_color._version == version:
        return value
    value = tuple(bg_color.tolist())
    _bg_cache = (weakref.ref(bg_color), bg_color._version, value)
    return value


def _dense_row_ptr(count, stride, device):
    # Reuse the offset tensor so batch.draw() skips its GPU-to-CPU length read on repeated draws.
    key = (count, stride, device)
    row_ptr = _row_ptr_cache.get(key)
    if row_ptr is None:
        if len(_row_ptr_cache) >= 2:
            _row_ptr_cache.clear()
        with torch.inference_mode(False):
            row_ptr = (torch.zeros(count + 1, dtype=torch.int32, device=device) if stride == 0
                       else torch.arange(0, (count + 1) * stride, stride, dtype=torch.int32, device=device))
        _row_ptr_cache[key] = row_ptr
    return row_ptr


def _int32_row_ptr(offsets):
    # Convert int64 offsets once per tensor identity so batch.draw() skips its GPU-to-CPU length sync.
    global _int32_ptr_cache
    if offsets.dtype == torch.int32:
        return offsets
    ref, converted = _int32_ptr_cache
    if ref() is offsets:
        return converted
    with torch.inference_mode(False):
        converted = offsets.to(dtype=torch.int32).contiguous()
    _int32_ptr_cache = (weakref.ref(offsets), converted)
    return converted


def _dense_rest(pc):
    """The stored SH rows, scaled by the band mask of the learned-mask baseline while it is set."""
    return pc._features_rest if getattr(pc, "band_gate", None) is None else pc.get_features_rest


def sh_rows(pc, count, device, override_color=None, compact_sh=None, probe=False):
    if override_color is not None:
        return (torch.empty((0, 3), dtype=torch.float32, device=device),
                torch.zeros(count, dtype=torch.uint8, device=device),
                _dense_row_ptr(count, 0, device), 0)
    if int(getattr(pc, "max_sh_degree", 3)) != 3:
        raise ValueError(
            f"batch_render requires --sh_degree 3 (max_sh_degree=3), got {getattr(pc, 'max_sh_degree', None)}"
        )
    if compact_sh is not None:
        if probe:
            raise ValueError("csa_probe_next_band cannot be used with compact_sh")
        return compact_sh.rows, compact_sh.levels, compact_sh.row_ptr, level_cap(pc)
    if getattr(pc, "_csa_probe_rest", None) is not None:
        raise ValueError("_csa_probe_rest is not supported")
    if getattr(pc, "csa_storage", "dense") == "packed":
        probe_packed = getattr(pc, "_csa_probe_packed", None)
        if probe_packed is not None:
            return (probe_packed.contiguous(), pc._csa_probe_levels.to(torch.uint8),
                    _int32_row_ptr(pc._csa_probe_row_ptr), level_cap(pc))
        if probe:
            raise ValueError("csa_probe_next_band on a packed model requires _csa_probe_packed")
        return pc._sh_packed.contiguous(), pc.csa_levels.to(torch.uint8), _int32_row_ptr(pc._sh_row_ptr), level_cap(pc)
    dense = _dense_rest(pc)
    rest = dense.contiguous().reshape(-1, 3)
    row_ptr = _dense_row_ptr(count, dense.shape[1], device)
    cap = level_cap(pc)
    chain_cap = int(getattr(pc, "csa_chain_cap", cap))
    raw_levels = getattr(pc, "csa_levels", None)
    if probe:
        cap = chain_cap
        if getattr(pc, "csa_units", None) is not None or raw_levels is None:
            levels = torch.full((count,), chain_cap, dtype=torch.uint8, device=device)
        else:
            levels = (raw_levels.to(torch.uint8) + 1).clamp(max=chain_cap)
    elif raw_levels is None:
        levels = torch.full((count,), chain_cap, dtype=torch.uint8, device=device)
    else:
        levels = raw_levels.to(torch.uint8)
    return rest, levels, row_ptr, cap


def _pack_dense_sh(pc, count, device):
    cap = level_cap(pc)
    levels = pc.csa_levels.to(torch.uint8).clamp(max=cap)
    rows_per = torch.tensor(_LEVEL_ROWS, dtype=torch.int32, device=device)[levels.long()]
    row_ptr = torch.empty(count + 1, dtype=torch.int32, device=device)
    row_ptr[0] = 0
    torch.cumsum(rows_per, 0, dtype=torch.int32, out=row_ptr[1:])
    dense = _dense_rest(pc)
    mask = torch.arange(dense.shape[1], dtype=torch.int32, device=device) < rows_per[:, None]
    return dense.detach()[mask].contiguous(), levels, row_ptr, cap


def _depth_scale(pc, xyz, camera):
    scale = getattr(pc, "batch_depth_scale", None)
    if scale is not None:
        return scale
    with torch.no_grad():
        axis = camera.world_view_transform[:, 2].to(device=xyz.device, dtype=xyz.dtype)
        depth = xyz @ axis[:3] + axis[3]
        front = depth[depth > 0.2]
        scale = float(front.median()) if front.numel() > 0 else 1.0
    pc.batch_depth_scale = scale
    return scale


def _draw_complete(views, height, width, parameters, rest, levels, row_ptr, cap,
                   duration, compact_box_mult, depth_scale, background, smoothing, mip_variance):
    for _ in range(5):
        images = batch.draw(views, height, width, parameters, rest, levels, row_ptr, cap, duration,
                            compact_box_mult, depth_scale, background, smoothing=smoothing, mip_variance=mip_variance)
        if batch.complete():
            return images
    raise RuntimeError("the batch rasterizer ran out of room five times in a row")


class _BatchDraw(torch.autograd.Function):
    @staticmethod
    def forward(ctx, xyz, t, scaling, scaling_t, rotation, rotation_r, opacity, dc, rest, draw_args, box):
        images = _draw_complete(*draw_args[:3], [xyz, t, scaling, scaling_t, rotation, rotation_r, opacity, dc],
                                rest, *draw_args[3:])
        ctx.images = images
        box.append(images)
        return images[0].detach()

    @staticmethod
    def backward(ctx, grad_output):
        images = ctx.images
        grad = grad_output.to(dtype=torch.float32)
        # Match a pixel-mean gradient scale without syncing to CPU so the kernel's FP16 path stays in range.
        peak = grad.abs().amax()
        safe_peak = torch.where((peak > 0) & torch.isfinite(peak), peak, 1.0)
        numel = float(grad.numel())
        images.grad = (grad / safe_peak).mul_(1.0 / numel).unsqueeze(0).contiguous()
        try:
            gradients, grad_rest, _ = batch.backward(images)
        finally:
            images.grad = None
        return (*(g.mul_(numel).mul_(safe_peak) if need else None
                  for need, g in zip(ctx.needs_input_grad[:9], (*gradients, grad_rest))), None, None)


def render(viewpoint_camera, pc, pipe, bg_color, scaling_modifier=1.0, separate_sh=False, override_color=None,
           use_trained_exp=False, metric_map=None, get_flag=None, clamp_output=None, csa_probe_next_band=False,
           compact_sh=None, want_visibility=True, **unsupported):
    """Draw one view of a 4D Gaussian model and return the project's render dict."""
    if use_trained_exp:
        raise ValueError("use_trained_exp is not supported")
    bad = [name for name, value in unsupported.items() if value is not None and value is not False]
    if bad:
        raise ValueError(f"unsupported render arguments: {', '.join(bad)}")
    if getattr(pc, "gaussian_dim", None) != 4:
        raise ValueError(f"batch_render supports only 4D Gaussians (gaussian_dim=4), got {getattr(pc, 'gaussian_dim', None)}")

    parameters = [getattr(pc, name) for name in PARAMETERS]
    device, count = parameters[0].device, parameters[0].shape[0]
    if scaling_modifier != 1.0:
        log_mod = math.log(scaling_modifier)
        parameters[2] = parameters[2] + log_mod
        parameters[3] = parameters[3] + log_mod
    if override_color is not None:
        parameters[7] = (override_color - 0.5) / SH_C0

    rest, levels, row_ptr, cap = sh_rows(pc, count, device, override_color, compact_sh, csa_probe_next_band)
    views = batch.camera_views([viewpoint_camera], device)
    depth_scale = _depth_scale(pc, parameters[0], viewpoint_camera)
    height, width = int(viewpoint_camera.image_height), int(viewpoint_camera.image_width)
    smoothing = pc.get_filter_3D() if pc.mip_filter_3d else None
    draw_args = (views, height, width, levels, row_ptr, cap, time_duration(pc), float(pc.fastgs_mult),
                 depth_scale, _background(bg_color), smoothing, float(pc.mip_kernel_size))

    if torch.is_grad_enabled() and any(tensor.requires_grad for tensor in (*parameters, rest)):
        box = []
        image = _BatchDraw.apply(*parameters, rest, draw_args, box)
        images = box[0]
    else:
        with torch.inference_mode(False), torch.no_grad():
            images = _draw_complete(*draw_args[:3], parameters, rest, *draw_args[3:])
            image = images[0].detach()

    with torch.no_grad():
        drawn = batch.drawn(images)[0]
        radii = drawn.to(torch.int32)
        visibility_filter = torch.nonzero(drawn, as_tuple=False) if want_visibility else None
        accum_metric_counts = (batch.count_blended(images, (metric_map == 1).reshape(1, height, width))[0]
                               if get_flag else None)

    tone = getattr(pc, "camera_tone", None)
    tone_index = getattr(viewpoint_camera, "tone_index", -1)
    if tone is not None and tone_index is not None and tone_index >= 0:
        image = image * torch.exp(tone.gain[tone_index])[:, None, None]
    if clamp_output:
        image = image.clamp(0.0, 1.0)

    return {
        "render": image,
        "radii": radii,
        "visibility_filter": visibility_filter,
        "viewspace_points": None,
        "depth": None,
        "accum_metric_counts": accum_metric_counts,
    }


def freeze(pc, pipe, bg_color, scaling_modifier=1.0):
    """Prepare static model inputs once and return an autograd-free render_one(camera) callable."""
    if getattr(pc, "gaussian_dim", None) != 4:
        raise ValueError(f"batch_render supports only 4D Gaussians (gaussian_dim=4), got {getattr(pc, 'gaussian_dim', None)}")
    with torch.inference_mode(False), torch.no_grad():
        parameters = [getattr(pc, name).detach().contiguous() for name in PARAMETERS]
        device, count = parameters[0].device, parameters[0].shape[0]
        if scaling_modifier != 1.0:
            log_mod = math.log(scaling_modifier)
            parameters[2] = parameters[2] + log_mod
            parameters[3] = parameters[3] + log_mod
        if getattr(pc, "csa_storage", "dense") != "packed" and getattr(pc, "csa_levels", None) is not None:
            rest, levels, row_ptr, cap = _pack_dense_sh(pc, count, device)
        else:
            rest, levels, row_ptr, cap = sh_rows(pc, count, device, None, None, False)
            rest = rest.detach()
        duration, compact_box_mult = time_duration(pc), float(pc.fastgs_mult)
        background = _background(bg_color)
        smoothing = pc.get_filter_3D().detach().contiguous() if pc.mip_filter_3d else None
        mip_variance = float(pc.mip_kernel_size)
        tone = getattr(pc, "camera_tone", None)
        tone_scale = None if tone is None else torch.exp(tone.gain.detach())[:, :, None, None]
        depth_scale = getattr(pc, "batch_depth_scale", None)

    def render_one(viewpoint_camera):
        nonlocal depth_scale
        if depth_scale is None:
            depth_scale = _depth_scale(pc, parameters[0], viewpoint_camera)
        height, width = int(viewpoint_camera.image_height), int(viewpoint_camera.image_width)
        with torch.inference_mode(False), torch.no_grad():
            views = batch.camera_views([viewpoint_camera], device)
            images = _draw_complete(views, height, width, parameters, rest, levels, row_ptr, cap, duration,
                                    compact_box_mult, depth_scale, background, smoothing, mip_variance)
            image = images[0].detach()
            if tone_scale is not None:
                tone_index = getattr(viewpoint_camera, "tone_index", -1)
                if tone_index is not None and tone_index >= 0:
                    image = image * tone_scale[tone_index]
        return image

    return render_one
