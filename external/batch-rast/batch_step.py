"""One training step on the batch rasterizer: draws any number of views in parts of at most MAX_VIEWS."""
from collections import deque

import torch
from fused_ssim import fused_ssim

import diff_gaussian_rasterization_batch as batch
from batch_render import PARAMETERS, sh_rows, time_duration


def _accumulate_grad(target, gradient):
    if gradient.stride() != target.stride():     # the first positions are a transposed array; Adam wants one layout
        gradient = torch.empty_like(target).copy_(gradient)
    target.grad = gradient if target.grad is None else target.grad + gradient


class BatchStep:
    def __init__(self, gaussians, cameras, background, lambda_dssim):
        self.height, self.width = int(cameras[0].image_height), int(cameras[0].image_width)
        for camera in cameras:
            size = (int(camera.image_height), int(camera.image_width))
            if size != (self.height, self.width):
                raise ValueError(f"batch step expects {self.height}x{self.width} frames, got {size[0]}x{size[1]} for {getattr(camera, 'image_name', '?')}")
        self.device = gaussians._xyz.device
        self.background, self.lambda_dssim = tuple(background.tolist()), float(lambda_dssim)
        with torch.no_grad():
            axis = cameras[0].world_view_transform[:, 2].to(device=self.device, dtype=gaussians._xyz.dtype)
            depth = gaussians._xyz @ axis[:3] + axis[3]
            front = depth[depth > 0.2]
            self.depth_scale = float(front.median()) if front.numel() > 0 else 1.0
        self.uploads = deque()
        self.full = torch.tensor(255.0, device=self.device)
        self.redrawn, self.finished = 0, False

    def frames(self, cameras):
        """The photos of one part as floats: uint8 bytes via a pinned ring on GPU, or stacked float images."""
        if not all(getattr(camera, "_gt_u8", None) is not None for camera in cameras):
            return torch.stack([camera.original_image.to(self.device, torch.float32, non_blocking=True) for camera in cameras])
        if self.device.type == "cuda":
            if len(self.uploads) < 4:
                staging = torch.empty((batch.MAX_VIEWS, 3, self.height, self.width), dtype=torch.uint8, pin_memory=True)
                uploaded = torch.cuda.Event()
            else:
                staging, uploaded = self.uploads.popleft()
                uploaded.synchronize()
            for slot, camera in zip(staging, cameras):
                slot.copy_(camera._gt_u8)
            photos = staging[:len(cameras)].to(self.device, non_blocking=True)
            uploaded.record()
            self.uploads.append((staging, uploaded))
        else:
            photos = torch.stack([camera._gt_u8 for camera in cameras]).to(self.device)
        # A tensor divisor gives the CPU's result to the bit, a Python scalar does not.
        return photos.float().div_(self.full)

    def __call__(self, gaussians, cameras, compact=None):
        """Leaves the gradients of the mean loss over ``cameras`` on the leaves (and ``compact`` or the model's SH rows).
        Returns the L1 term and the loss divided by the number of views, both as means over the views (train.py logs those of
        the first view of the step), and the kernel's per-Gaussian statistics."""
        parameters = [getattr(gaussians, name) for name in PARAMETERS]
        device, total = parameters[0].device, len(cameras)
        rest_rows, levels, row_ptr, cap = sh_rows(gaussians, parameters[0].shape[0], device, compact_sh=compact)
        gated = compact is None and getattr(gaussians, "csa_storage", "dense") != "packed" and getattr(gaussians, "band_gate", None) is not None
        draw_rest = rest_rows.detach() if gated else rest_rows
        duration, box_mult, mip_variance = time_duration(gaussians), float(gaussians.fastgs_mult), float(gaussians.mip_kernel_size)
        tone = getattr(gaussians, "camera_tone", None)
        smoothing = gaussians.get_filter_3D() if gaussians.mip_filter_3d else None
        single = total <= batch.MAX_VIEWS
        total_l1 = total_loss = statistics = rest_grad = None
        for start in range(0, total, batch.MAX_VIEWS):
            part = cameras if single else cameras[start:start + batch.MAX_VIEWS]
            views, photos = batch.camera_views(part, device), self.frames(part)
            raw_masks = [getattr(camera, "alpha_mask", None) for camera in part]
            masks = (torch.stack([torch.ones((1, self.height, self.width), device=device, dtype=torch.float32) if m is None
                                  else m.detach().to(device=device, dtype=torch.float32, non_blocking=True) for m in raw_masks])
                     if any(m is not None for m in raw_masks) else None)
            weight = None if single else len(part) / total
            prev_tone = tone.gain.grad if tone is not None else None
            if tone is not None:
                tone.gain.grad = None
            for _ in range(5):
                images = batch.draw(views, self.height, self.width, parameters, draw_rest, levels, row_ptr, cap,
                                    duration, box_mult, self.depth_scale, self.background,
                                    smoothing=smoothing, mip_variance=mip_variance)
                shown = images if tone is None else \
                    images * torch.exp(tone.gain[[camera.tone_index for camera in part]])[:, :, None, None]
                if masks is not None:
                    shown = shown * masks
                l1 = (shown - photos).abs().mean()
                loss = (1.0 - self.lambda_dssim) * l1 + self.lambda_dssim * (1.0 - fused_ssim(shown, photos))
                if not single:
                    loss = loss * weight
                loss.backward()
                gradients, rest, part_stats = batch.backward(images)
                if batch.complete():
                    break
                self.redrawn += 1
                if tone is not None:
                    tone.gain.grad = None
            else:
                if tone is not None:
                    tone.gain.grad = prev_tone
                raise RuntimeError("the batch rasterizer ran out of room five times in a row")
            if prev_tone is not None:
                tone.gain.grad = prev_tone if tone.gain.grad is None else prev_tone + tone.gain.grad
            for parameter, gradient in zip(parameters, gradients):
                _accumulate_grad(parameter, gradient)
            rest_grad = rest if rest_grad is None else rest_grad + rest
            if single:
                total_l1, total_loss, statistics = l1.detach(), loss.detach(), part_stats
            else:
                part_l1 = l1.detach() * weight
                total_l1 = part_l1 if total_l1 is None else total_l1 + part_l1
                total_loss = loss.detach() if total_loss is None else total_loss + loss.detach()
                statistics = part_stats if statistics is None else batch.ViewStatistics(
                    statistics.screen_norm + part_stats.screen_norm, statistics.views + part_stats.views,
                    torch.maximum(statistics.radii, part_stats.radii))
        if compact is not None:
            compact.rows.grad = rest_grad
        elif gated:
            if rest_rows.requires_grad:
                rest_rows.backward(rest_grad)
        else:
            sh_target = gaussians._sh_packed if getattr(gaussians, "csa_storage", "dense") == "packed" else gaussians._features_rest
            _accumulate_grad(sh_target, rest_grad.reshape(sh_target.shape))
        return total_l1, total_loss / total, statistics

    def check(self):
        """Raises if the gradients of the last step were wrong. A step does not wait to learn that; a save has to."""
        if not self.finished:
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            batch.complete()

    def finish(self, gaussians):
        """After the last step: frees the memory of the kernel. Returns the number of steps drawn again."""
        try:
            self.check()
        except RuntimeError as error:       # the last step changes no parameter, but a checkpoint would keep its gradients
            print(f"[batch] the last step: {error}")
            for optimizer in (getattr(gaussians, "optimizer", None), getattr(gaussians, "shoptimizer", None)):
                if optimizer is not None:
                    optimizer.zero_grad(set_to_none=True)
        batch.release()
        self.finished = True
        return self.redrawn


def step_gradients(gaussians, statistics, views):
    with torch.no_grad():
        seen, denom = statistics.views > 0, statistics.views.clamp_min(1)
        screen, time = statistics.screen_norm.detach(), gaussians._t.grad.detach()[:, 0]
        return (seen, statistics.radii.detach(),
                torch.where(seen, screen * views / denom, screen).unsqueeze(1),
                torch.where(seen, time * views / denom, time).unsqueeze(1))


def add_densification_stats(gaussians, seen, radii, screen_gradient, time_gradient):
    with torch.no_grad():
        mask = seen.unsqueeze(1)
        gaussians.max_radii2D.copy_(torch.where(
            seen, torch.maximum(gaussians.max_radii2D, radii.to(gaussians.max_radii2D.dtype)), gaussians.max_radii2D))
        gaussians.xyz_gradient_accum.add_(torch.where(mask, screen_gradient, 0.0))
        gaussians.t_gradient_accum.add_(torch.where(mask, time_gradient, 0.0))
        gaussians.denom.add_(mask)


def decay_opacity(gaussians, seen, factor):
    with torch.no_grad():
        decayed = gaussians.inverse_opacity_activation((gaussians.get_opacity * factor).clamp_min(1e-6))
        gaussians._opacity.data.copy_(torch.where(seen.unsqueeze(1), decayed, gaussians._opacity.data))
