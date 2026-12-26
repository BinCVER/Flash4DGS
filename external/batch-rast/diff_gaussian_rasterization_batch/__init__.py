"""Draws a batch of views of one set of 4D Gaussians at once and returns the gradients of the raw parameters.

Explicit calls instead of an autograd function: draw() gives an image leaf for any Torch loss, backward() turns the
gradient that the loss left on it into gradients of the parameters, summed over the views. The kernel guesses how many
(tile, Gaussian) pairs a draw needs; complete() tells whether the guess was enough. If it was not, the images and the
gradients of that draw are wrong: draw again, the room has grown.
"""
import math
import weakref
from typing import NamedTuple

import torch

from . import _C

MAX_VIEWS = _C.MAX_VIEWS
complete = _C.complete
release = _C.release
_draws = 0
_offsets, _rows = lambda: None, 0       # the row offsets that were read last, and the number of rows they describe


class ViewStatistics(NamedTuple):
    """What densification reads, per Gaussian."""
    screen_norm: torch.Tensor  # sum over the views of |dL / d(screen position)|
    views: torch.Tensor        # number of views that draw the Gaussian
    radii: torch.Tensor        # largest screen radius in pixels


def camera_views(cameras, device):
    """Camera tensors and lens scalars for draw(), kept on ``device`` with their existing strides."""
    views = []
    for camera in cameras:
        time = getattr(camera, "time", None)
        views.append((
            camera.world_view_transform.detach().to(device=device, dtype=torch.float32),
            camera.full_proj_transform.detach().to(device=device, dtype=torch.float32),
            camera.camera_center.detach().to(device=device, dtype=torch.float32),
            0.0 if time is None else float(time),
            math.tan(camera.FoVx * 0.5),
            math.tan(camera.FoVy * 0.5),
        ))
    return views


def draw(views, height, width, parameters, rest, levels, row_ptr, level_cap, time_duration, compact_box_mult,
         depth_scale, background=(0.0, 0.0, 0.0), smoothing=None, mip_variance=-1.0):
    """Images (views, 3, height, width) as a leaf.

    views: list from camera_views, at most MAX_VIEWS. parameters: the raw tensors xyz, t, scaling, scaling_t, rotation,
    rotation_r, opacity, features_dc. rest, levels, row_ptr: packed SH rows (T, 3) with the uint8 level 0..5 and the int32
    row offsets of each Gaussian. depth_scale: a typical view depth. It places the steps of the sort key; Gaussians within
    one step are compared by their depth, so that it changes the time of a draw but not the image.
    smoothing: optional 3D smoothing standard deviation per Gaussian (P floats on the GPU); None disables it.
    mip_variance: 2D Mip filter variance applied to every splat; negative disables it and uses the default 0.3 filter.
    """
    global _draws, _offsets, _rows
    if _offsets() is not row_ptr:       # waits for the GPU, once for each new tensor of offsets
        _offsets, _rows = weakref.ref(row_ptr), int(row_ptr[-1])
    if rest.shape[0] != _rows:
        raise ValueError(f"the row offsets describe {_rows} SH rows, there are {rest.shape[0]}")
    images = _C.forward(views, height, width, depth_scale, [p.detach().contiguous() for p in parameters], rest.detach(), levels,
                        row_ptr, level_cap, time_duration, compact_box_mult, background,
                        None if smoothing is None else smoothing.detach().contiguous(), mip_variance)
    _draws += 1
    images.draw_number = _draws
    return images.requires_grad_()


def backward(images):
    """(gradients in the order of `parameters`, gradient of `rest`, ViewStatistics) of the last draw(), once per draw."""
    if getattr(images, "draw_number", None) != _draws:
        raise RuntimeError("only the images of the last draw can be differentiated: draw again")
    *gradients, rest, screen_norm, views, radii = _C.backward(images.grad)
    return gradients, rest, ViewStatistics(screen_norm, views, radii)


def count_blended(images, mask):
    """Number of marked pixels per view in which each Gaussian was blended: int32 (views, P), before backward().

    mask: bool or uint8 tensor (views, H, W) on the GPU; non-zero marks a pixel. If the draw overflowed its pair room
    (complete() is False), the counts are wrong like the images.
    """
    if getattr(images, "draw_number", None) != _draws:
        raise RuntimeError("only the images of the last draw can be counted: draw again")
    return _C.count_blended(mask.contiguous())


def drawn(images):
    """Visibility of each Gaussian per view in the last draw(): bool (views, P), before backward().

    If the draw overflowed its pair room (complete() is False), redraw like for the images.
    """
    if getattr(images, "draw_number", None) != _draws:
        raise RuntimeError("only the images of the last draw can be queried: draw again")
    return _C.drawn()
