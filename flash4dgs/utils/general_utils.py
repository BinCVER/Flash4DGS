"""General math, 4D rotation, learning-rate schedule, RNG, and stdout helpers."""

from datetime import datetime
import math
import random
import sys

import numpy as np
import torch


def inverse_sigmoid(x):
    """Compute elementwise logit log(x / (1 - x)) without clamping."""
    return torch.log(x / (1.0 - x))


def get_expon_lr_func(
    lr_init, lr_final, lr_delay_steps=0, lr_delay_mult=1.0, max_steps=1000000
):
    """Return a float64 log-linear learning-rate schedule with optional sine delay ramp."""
    init_f = float(lr_init)
    final_f = float(lr_final)
    delay_steps = float(lr_delay_steps)
    delay_mult = float(lr_delay_mult)
    horizon = float(max_steps)

    def lr_at(step):
        if step < 0 or (init_f == 0.0 and final_f == 0.0):
            return 0.0
        if delay_steps > 0.0:
            ratio = min(max(step / delay_steps, 0.0), 1.0)
            ramp = delay_mult + (1.0 - delay_mult) * math.sin(0.5 * math.pi * ratio)
        else:
            ramp = 1.0
        tau = min(max(step / horizon, 0.0), 1.0)
        base = math.exp((1.0 - tau) * math.log(init_f) + tau * math.log(final_f))
        return float(ramp * base)

    return lr_at


def strip_symmetric(sym):
    """Extract upper-triangular entries (00, 01, 02, 11, 12, 22) from (N, 3, 3) matrices."""
    return torch.stack(
        (
            sym[:, 0, 0],
            sym[:, 0, 1],
            sym[:, 0, 2],
            sym[:, 1, 1],
            sym[:, 1, 2],
            sym[:, 2, 2],
        ),
        dim=-1,
    )


def build_rotation_4d(l, r):
    """Build (N, 4, 4) SO(4) rotation matrices from left and right (N, 4) quaternions."""
    u = l / torch.linalg.vector_norm(l, dim=-1, keepdim=True)
    w = r / torch.linalg.vector_norm(r, dim=-1, keepdim=True)
    u0, u1, u2, u3 = u.unbind(dim=-1)
    w0, w1, w2, w3 = w.unbind(dim=-1)

    left = torch.stack(
        (
            torch.stack((u0, -u1, -u2, -u3), dim=-1),
            torch.stack((u1, u0, -u3, u2), dim=-1),
            torch.stack((u2, u3, u0, -u1), dim=-1),
            torch.stack((u3, -u2, u1, u0), dim=-1),
        ),
        dim=-2,
    )
    right = torch.stack(
        (
            torch.stack((w0, w1, w2, w3), dim=-1),
            torch.stack((-w1, w0, -w3, w2), dim=-1),
            torch.stack((-w2, w3, w0, -w1), dim=-1),
            torch.stack((-w3, -w2, w1, w0), dim=-1),
        ),
        dim=-2,
    )
    # Reverse rows and columns so the quaternion scalar slot maps to the 4th (time) axis.
    return torch.flip(left @ right, dims=(-2, -1))


def build_scaling_rotation_4d(s, l, r):
    """Build (N, 4, 4) 4D scale-rotation factors Q diag(s) from scales and two quaternions."""
    return build_rotation_4d(l, r) * s.unsqueeze(-2)


class _StdoutProxy:
    """Wrap standard output to discard output when silent or stamp newline-terminated writes."""

    def __init__(self, stream, silent):
        self._stream = stream
        self._silent = bool(silent)

    def write(self, text):
        if self._silent:
            return len(text)
        if text.endswith("\n"):
            stamp = datetime.now().strftime("%d/%m %H:%M:%S")
            text = text[:-1] + f" [{stamp}]\n"
        return self._stream.write(text)

    def flush(self):
        return self._stream.flush()

    def __getattr__(self, name):
        return getattr(self._stream, name)


def safe_state(silent, seed=0):
    """Configure timestamped or silent stdout, seed global RNGs, and select CUDA device 0."""
    sys.stdout = _StdoutProxy(sys.stdout, silent)
    seed_int = int(seed)
    random.seed(seed_int)
    np.random.seed(seed_int % (2**32))
    torch.manual_seed(seed_int)
    if torch.cuda.is_available():
        torch.cuda.set_device(0)
