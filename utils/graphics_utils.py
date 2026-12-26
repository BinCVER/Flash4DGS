"""Point cloud record, camera view/projection matrices, FoV helper, and rotation quaternion."""

import math
from typing import NamedTuple

import numpy as np
import torch


class BasicPointCloud(NamedTuple):
    """Initial point cloud with (N, 3) NumPy arrays for coordinates, RGB colors, and normals."""

    points: np.ndarray
    colors: np.ndarray
    normals: np.ndarray


def getWorld2View2(R, t, translate=None, scale=1.0):
    """Build a (4, 4) float32 world-to-camera matrix from transposed rotation R and translation t."""
    offset = np.zeros(3, dtype=np.float64) if translate is None else np.asarray(translate, dtype=np.float64)
    w2c = np.eye(4, dtype=np.float64)
    w2c[:3, :3] = np.asarray(R, dtype=np.float64).T
    w2c[:3, 3] = np.asarray(t, dtype=np.float64)

    c2w = np.linalg.inv(w2c)
    c2w[:3, 3] = (c2w[:3, 3] + offset) * float(scale)
    return np.linalg.inv(c2w).astype(np.float32)


def getProjectionMatrix(znear, zfar, fovX, fovY, cx_ndc=0.0, cy_ndc=0.0):
    """Return a CPU (4, 4) float32 column-vector projection matrix with optional principal-point shift."""
    proj = torch.zeros((4, 4), dtype=torch.float32)
    proj[0, 0] = 1.0 / math.tan(0.5 * float(fovX))
    proj[1, 1] = 1.0 / math.tan(0.5 * float(fovY))
    proj[0, 2] = float(cx_ndc)
    proj[1, 2] = float(cy_ndc)
    span = float(zfar) - float(znear)
    proj[2, 2] = float(zfar) / span
    proj[2, 3] = -(float(zfar) * float(znear)) / span
    proj[3, 2] = 1.0
    return proj


def focal2fov(focal, pixels):
    """Convert a pixel focal length and image dimension to field of view in radians."""
    return float(2.0 * math.atan(float(pixels) / (2.0 * float(focal))))


def rotmat2qvec(R):
    """Convert a 3x3 world-to-camera rotation matrix to a unit COLMAP (w, x, y, z) float64 quaternion."""
    m = np.asarray(R, dtype=np.float64)
    m00, m01, m02 = m[0, 0], m[0, 1], m[0, 2]
    m10, m11, m12 = m[1, 0], m[1, 1], m[1, 2]
    m20, m21, m22 = m[2, 0], m[2, 1], m[2, 2]
    sym = np.array(
        [
            [m00 - m11 - m22, m10 + m01, m20 + m02, m21 - m12],
            [m10 + m01, m11 - m00 - m22, m21 + m12, m02 - m20],
            [m20 + m02, m21 + m12, m22 - m00 - m11, m10 - m01],
            [m21 - m12, m02 - m20, m10 - m01, m00 + m11 + m22],
        ],
        dtype=np.float64,
    ) / 3.0
    _, eigvecs = np.linalg.eigh(sym)
    vec = eigvecs[:, -1]
    q = np.array([vec[3], vec[0], vec[1], vec[2]], dtype=np.float64)
    if q[0] < 0.0:
        q = -q
    return q
