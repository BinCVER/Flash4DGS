from collections import deque

import torch

_GT_UPLOADS = deque()   # load_gt(): pinned buffers and the event of each one's last upload, used in turn


def load_gt(camera, device="cuda"):
    """``camera.original_image`` on ``device``, value for value.

    A uint8 frame (--cache_images_uint8) travels to the GPU as bytes, a quarter of
    the float traffic, through a pinned buffer, and becomes float there: the CPU
    neither converts the image nor waits for the copy.
    """
    device = torch.device(device)
    u8 = getattr(camera, "_gt_u8", None)
    if u8 is None or device.type != "cuda":
        return camera.original_image.to(device)
    if len(_GT_UPLOADS) < 16:   # the CPU waits once it is 16 uploads ahead of the GPU
        staging, uploaded = torch.empty_like(u8).pin_memory(), torch.cuda.Event()
    else:
        staging, uploaded = _GT_UPLOADS.popleft()
        uploaded.synchronize()
        if staging.shape != u8.shape:
            staging = torch.empty_like(u8).pin_memory()
    staging.copy_(u8)
    image = staging.to(device, non_blocking=True)
    uploaded.record()
    _GT_UPLOADS.append((staging, uploaded))
    # Dividing by a Python scalar would multiply by a rounded 1/255 on the GPU;
    # a tensor divisor gives the CPU's result to the bit.
    image = image.float()
    return image.div_(image.new_full((), 255.0))
