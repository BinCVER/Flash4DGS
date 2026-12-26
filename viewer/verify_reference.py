"""Independent NumPy reference for verify_math.mjs. Shares no code with the viewer.

Reads a JSON request on stdin, writes the baked geometry of every Gaussian (float64, 10 columns:
cov c00 c01 c02 c11 c12 c22, drift xyz, cov_t) to request["baked"], and prints a JSON reply with the
sampled covariances, colours, slices and projections.
"""

import json
import math
import sys

import numpy as np

PREFIX = np.array([0, 3, 8, 15, 31, 47])
UPPER = ([0, 0, 0, 1, 1, 2], [0, 1, 2, 1, 2, 2])


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def rotors_cuda(left, right):
    """R = M_r * M_l of fourd.cuh. The tables list glm columns, hence the final transposes."""
    a, b, c, d = left.T
    p, q, r, s = right.T
    m_l = np.array([[a, b, -c, d], [-b, a, d, c], [c, -d, a, b], [-d, -c, -b, a]]).transpose(2, 1, 0)
    m_r = np.array([[p, q, -r, -s], [-q, p, s, -r], [r, -s, p, -q], [s, r, q, p]]).transpose(2, 1, 0)
    return m_r @ m_l


def rotors_training(left, right):
    """build_rotation_4d of flash4dgs/utils/general_utils.py: M_l * M_r with both axes flipped."""
    a, b, c, d = left.T
    p, q, r, s = right.T
    m_l = np.array([[a, -b, -c, -d], [b, a, -d, c], [c, d, a, -b], [d, -c, b, a]]).transpose(2, 0, 1)
    m_r = np.array([[p, q, r, s], [-q, p, -s, r], [-r, s, p, -q], [-s, -r, q, p]]).transpose(2, 0, 1)
    return (m_l @ m_r)[:, ::-1, ::-1]


def real_sh(directions):
    """Real spherical harmonics of degree <= 3 from associated Legendre functions (Condon-Shortley phase)."""
    x, y, z = directions.T
    phi, sin_theta = np.arctan2(y, x), np.sqrt(x * x + y * y)
    legendre = {
        (0, 0): np.ones_like(z), (1, 0): z, (1, 1): -sin_theta,
        (2, 0): (3 * z**2 - 1) / 2, (2, 1): -3 * z * sin_theta, (2, 2): 3 * sin_theta**2,
        (3, 0): (5 * z**3 - 3 * z) / 2, (3, 1): -1.5 * (5 * z**2 - 1) * sin_theta,
        (3, 2): 15 * z * sin_theta**2, (3, 3): -15 * sin_theta**3,
    }
    columns = []
    for l in range(4):
        for m in range(-l, l + 1):
            k = abs(m)
            norm = math.sqrt((2 * l + 1) / (4 * math.pi) * math.factorial(l - k) / math.factorial(l + k))
            angular = 1.0 if m == 0 else math.sqrt(2) * (np.cos(k * phi) if m > 0 else np.sin(k * phi))
            columns.append(norm * legendre[l, k] * angular)
    return np.stack(columns, axis=1)


def main():
    request = json.load(sys.stdin)
    data = {k: np.asarray(v, dtype=np.float64) for k, v in np.load(request["npz"]).items()}
    levels = data["levels"].astype(int)
    row_ptr = np.concatenate([[0], np.cumsum(PREFIX[levels])])
    assert row_ptr[-1] == len(data["sh_packed"])

    left, right = unit(data["rot"]), unit(data["rquat"])
    s = np.exp(np.concatenate([data["scale"], data["t_scale"]], axis=1))
    m = s[:, :, None] * rotors_cuda(left, right)
    sigma = m.transpose(0, 2, 1) @ m
    l_matrix = rotors_training(left, right) * s[:, None, :]
    sigma_training = l_matrix @ l_matrix.transpose(0, 2, 1)

    cov_t, cov12 = sigma[:, 3, 3], sigma[:, :3, 3]
    drift = cov12 / cov_t[:, None]
    cov3 = sigma[:, :3, :3] - np.einsum("ni,nj->nij", cov12, cov12) / cov_t[:, None, None]
    np.concatenate([cov3[:, UPPER[0], UPPER[1]], drift, cov_t[:, None]], axis=1).tofile(request["baked"])

    camera = request["camera"]
    eye, c2w = np.array(camera["position"]), np.array(camera["rotation"])
    width, height, focal = camera["width"], camera["height"], camera["fy"]
    idx = np.array(request["samples"])
    xyz = data["xyz"][idx]
    basis = real_sh(unit(xyz - eye))

    # Dense coefficients: scatter the CSR rows, so every colour is one contraction over 47 basis functions.
    rest = np.zeros((len(idx), 47, 3))
    for n, i in enumerate(idx):
        rest[n, : PREFIX[levels[i]]] = data["sh_packed"][row_ptr[i] : row_ptr[i + 1]]

    frames = []
    for t in request["times"]:
        dt = t - data["t_mean"][idx, 0]
        marginal = np.exp(-0.5 * dt**2 / cov_t[idx])
        pos = xyz + drift[idx] * dt[:, None]

        phase = -2 * np.pi * dt
        full = np.concatenate([basis[:, 1:], basis * np.cos(phase)[:, None], basis * np.cos(2 * phase)[:, None]], axis=1)
        dc = basis[:, :1] * data["dc"][idx]
        colors = [np.maximum(dc + np.einsum("nr,nrc->nc", full[:, :rows], rest[:, :rows]) + 0.5, 0) for rows in PREFIX]

        x, y, z = ((pos - eye) @ c2w).T
        lim_x, lim_y = 1.3 * width / (2 * focal), 1.3 * height / (2 * focal)
        tx, ty, o = np.clip(x / z, -lim_x, lim_x), np.clip(y / z, -lim_y, lim_y), np.zeros_like(z)
        jacobian = np.array([[focal / z, o, -focal * tx / z], [o, focal / z, -focal * ty / z]]).transpose(2, 0, 1)
        jw = jacobian @ c2w.T
        cov2 = jw @ cov3[idx] @ jw.transpose(0, 2, 1) + 0.3 * np.eye(2)
        frames.append({
            "marginal": marginal.tolist(), "pos": pos.tolist(), "colors": np.array(colors).tolist(),
            "pixel": np.stack([focal * x / z + width / 2, focal * y / z + height / 2, z], axis=1).tolist(),
            "cov2": cov2[:, [0, 0, 1], [0, 1, 1]].tolist(),
        })

    json.dump({
        "count": len(levels), "rows": len(data["sh_packed"]), "histogram": np.bincount(levels, minlength=6).tolist(),
        "rotorGap": float(np.abs(sigma - sigma_training).max()),
        "sigma": sigma[idx].reshape(-1, 16).tolist(), "frames": frames,
    }, sys.stdout)


main()
