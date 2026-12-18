#
# Torch-side real spherical harmonics for Flash4DGS (4DSH prefix bands): arbitrary degree <= 12,
# numerically mirroring cuda_rasterizer/auxiliary.h (same Legendre recurrence,
# same normalization with the Condon-Shortley sign folded into P[m][m]).
# Used for frozen-snapshot candidate scoring and as the reference oracle for
# kernel validation.
#

import math

import torch

MAX_DEGREE = 12

# ---------------------------------------------------------------------------
# Band chain: the sequence of rest-row counts per CSA band. None selects the
# static SH ladder (band l adds 2l+1 rows). The 4D (RT-4DGS) backbone sets
# the linearized 4DSH chain [A1, A2, A3, T1, T2] = [3, 5, 7, 16, 16]: three
# angular bands of the k=0 block, then one whole temporal Fourier block per
# band. Every level is a contiguous rest-row prefix either way, which is the
# invariant all CSA machinery relies on.
#
# ponytail: process-global state set at GaussianModel construction — fine
# while one CSA-active model exists per process (always true in training);
# make it a per-model layout object if that ever changes.
# ---------------------------------------------------------------------------
BAND_CHAIN_4D = (3, 5, 7, 16, 16)
_BAND_CHAIN = None
_PREFIX = None  # cumulative rows, index by level: _PREFIX[d] = rows(<=d)


def set_band_chain(chain):
    """Install a band chain (tuple of rows per band) or None for static SH."""
    global _BAND_CHAIN, _PREFIX
    if chain is None:
        _BAND_CHAIN = None
        _PREFIX = None
    else:
        _BAND_CHAIN = tuple(int(c) for c in chain)
        prefix = [0]
        for rows in _BAND_CHAIN:
            prefix.append(prefix[-1] + rows)
        _PREFIX = tuple(prefix)


def band_chain():
    return _BAND_CHAIN


def max_chain_band():
    """Highest band level under the active chain (static: MAX_DEGREE)."""
    return MAX_DEGREE if _BAND_CHAIN is None else len(_BAND_CHAIN)


def band_rows(l):
    """Rest rows added by band l (1-based), or by split unit key l >= UNIT_KEY0."""
    if l >= UNIT_KEY0:
        return UNIT_ROWS[l - UNIT_KEY0]
    if _BAND_CHAIN is None:
        return 2 * l + 1
    return _BAND_CHAIN[l - 1]


def band_rows_tensor(bands):
    """Vectorized band_rows for a tensor of 1-based band indices."""
    if _BAND_CHAIN is None:
        return 2 * bands + 1
    table = torch.tensor((0,) + _BAND_CHAIN, device=bands.device,
                         dtype=torch.long)
    # Mirror rest_coeff_count's saturation: callers evaluate the cost of a
    # hypothetical next band for every point, including points already at the
    # chain cap (levels + 1 walks off the table there; such rows are filtered
    # by eligibility later, they must not device-assert here).
    return table[bands.long().clamp(0, len(_BAND_CHAIN))]


def rest_prefix_tensor(levels):
    """Vectorized rest_coeff_count for a tensor of levels."""
    if _BAND_CHAIN is None:
        return (levels + 1) ** 2 - 1
    table = torch.tensor(_PREFIX, device=levels.device, dtype=torch.long)
    return table[levels.long().clamp(0, len(_BAND_CHAIN))]


def _norm(l, m):
    return math.sqrt(
        (2 * l + 1) / (4.0 * math.pi)
        * math.exp(math.lgamma(l - m + 1) - math.lgamma(l + m + 1))
    )


def sh_rest_index(l, m_signed):
    return l * l + (m_signed + l) - 1


def rest_coeff_count(degree):
    if _BAND_CHAIN is not None:
        return _PREFIX[min(int(degree), len(_BAND_CHAIN))] if degree >= 0 else 0
    return (degree + 1) ** 2 - 1


# ---------------------------------------------------------------------------
# Split-temporal units (band-order ablation, --csa_band_units split_*): the 47
# non-DC 4DSH rows as 11 contiguous angular-order blocks, A1..A3 at k=0 and
# the four l-blocks (l=0..3) of T1 and T2. Unit u is promoted under the
# allocator key UNIT_KEY0 + u; keys 1..5 keep their band meaning.
# ---------------------------------------------------------------------------
UNIT_NAMES = ("A1", "A2", "A3", "T1l0", "T1l1", "T1l2", "T1l3",
              "T2l0", "T2l1", "T2l2", "T2l3")
UNIT_RANGES = ((0, 3), (3, 8), (8, 15), (15, 16), (16, 19), (19, 24),
               (24, 31), (31, 32), (32, 35), (35, 40), (40, 47))
UNIT_ROWS = tuple(hi - lo for lo, hi in UNIT_RANGES)
UNIT_BAND = (1, 2, 3, 4, 4, 4, 4, 5, 5, 5, 5)   # chain band holding the unit
UNIT_L = (1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3)      # angular order
UNIT_K = (0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2)      # temporal frequency
UNIT_KEY0 = 100
NUM_UNITS = len(UNIT_NAMES)
_ROW_UNITS = {}


def key_range(key):
    """Rest-row range [lo, hi) of an allocator key (band 1..5 or unit key)."""
    key = int(key)
    if key >= UNIT_KEY0:
        return UNIT_RANGES[key - UNIT_KEY0]
    return rest_coeff_count(key - 1), rest_coeff_count(key)


def row_units(device):
    """(47,) long: the unit of every rest row."""
    key = str(device)
    if key not in _ROW_UNITS:
        _ROW_UNITS[key] = torch.repeat_interleave(
            torch.arange(NUM_UNITS, device=device),
            torch.tensor(UNIT_ROWS, device=device))
    return _ROW_UNITS[key]


def unit_cover_levels(units):
    """(N, 11) bool -> (N,) uint8: the smallest chain level whose row prefix
    holds every active unit (exact for rendering: inactive rows are zero)."""
    band = torch.tensor((0,) + UNIT_BAND, dtype=torch.uint8, device=units.device)
    top = (units.long() * torch.arange(1, NUM_UNITS + 1, device=units.device)).amax(1)
    return band[top]


def unit_prefix(n, level, device):
    """Unit mask equal to chain level `level` for n Gaussians."""
    return (torch.tensor(UNIT_BAND, device=device) <= int(level)).expand(
        int(n), NUM_UNITS).clone()


def unit_admissible(units, variant):
    """Inactive units each Gaussian may test. split_gated: temporal units wait
    for all three static angular units; split_free: any inactive unit."""
    adm = ~units
    if variant == "split_gated":
        adm[:, 3:] &= units[:, :3].all(1, keepdim=True)
    elif variant != "split_free":
        raise ValueError(f"unknown split variant {variant!r}")
    return adm


def real_sh_basis(dirs, deg):
    """Real SH basis values for unit directions.

    dirs: (N, 3) unit vectors.  Returns (N, (deg+1)^2) with the same ordering
    and signs as the CUDA kernel: index 0 is l=0, rest index l^2+(m+l)-1 + 1.
    """
    if deg < 0 or deg > MAX_DEGREE:
        raise ValueError("deg out of range")
    n = dirs.shape[0]
    x, y, z = dirs[:, 0], dirs[:, 1], dirs[:, 2]
    zc = z.clamp(-1.0, 1.0)
    rho = (1.0 - zc * zc).clamp_min(1e-20).sqrt()

    # sin(m phi), cos(m phi) tables via the same rotation recurrence.
    rho2 = x * x + y * y
    inv_rho = torch.where(rho2 > 1e-20, rho2.clamp_min(1e-20).rsqrt(), torch.zeros_like(rho2))
    c1 = torch.where(rho2 > 1e-20, x * inv_rho, torch.ones_like(x))
    s1 = torch.where(rho2 > 1e-20, y * inv_rho, torch.zeros_like(y))
    sin_m = [torch.zeros_like(x)]
    cos_m = [torch.ones_like(x)]
    for m in range(1, deg + 1):
        sin_m.append(sin_m[m - 1] * c1 + cos_m[m - 1] * s1)
        cos_m.append(cos_m[m - 1] * c1 - sin_m[m - 1] * s1)

    # Associated Legendre P[l][m] with Condon-Shortley sign, kernel recurrence.
    P = [[None] * (deg + 1) for _ in range(deg + 1)]
    P[0][0] = torch.ones_like(zc)
    for m in range(1, deg + 1):
        P[m][m] = -float(2 * m - 1) * rho * P[m - 1][m - 1]
    for m in range(0, deg):
        P[m + 1][m] = float(2 * m + 1) * zc * P[m][m]
    for m in range(0, deg + 1):
        for l in range(m + 2, deg + 1):
            a = float(2 * l - 1)
            b = float(l + m - 1)
            P[l][m] = (a * zc * P[l - 1][m] - b * P[l - 2][m]) / float(l - m)

    sqrt2 = math.sqrt(2.0)
    out = torch.zeros((n, (deg + 1) ** 2), device=dirs.device, dtype=dirs.dtype)
    out[:, 0] = _norm(0, 0)
    for l in range(1, deg + 1):
        for m_signed in range(-l, l + 1):
            m = abs(m_signed)
            norm = _norm(l, m)
            if m_signed < 0:
                val = sqrt2 * norm * P[l][m] * sin_m[m]
            elif m_signed > 0:
                val = sqrt2 * norm * P[l][m] * cos_m[m]
            else:
                val = norm * P[l][0]
            out[:, 1 + sh_rest_index(l, m_signed)] = val
    return out


def band_basis(dirs, band):
    """Basis values of one band l=band: (N, 2*band+1), kernel slot order."""
    full = real_sh_basis(dirs, band)
    return full[:, 1 + rest_coeff_count(band - 1): 1 + rest_coeff_count(band)]


def _self_check():
    from utils.sh_utils import eval_sh

    torch.manual_seed(1)
    n = 2048
    dirs = torch.randn(n, 3)
    dirs = dirs / dirs.norm(dim=1, keepdim=True)
    shs = torch.randn(n, 3, 16)
    ours = real_sh_basis(dirs, 3)  # (N, 16)
    ref = eval_sh(3, shs, dirs)  # (N, 3)
    got = torch.einsum("nb,ncb->nc", ours, shs)
    err = (ref - got).abs().max().item()
    assert err < 1e-4, f"deg-3 mismatch vs vanilla eval_sh: {err}"
    # Orthonormality spot check at degree 6 via Monte Carlo on the sphere.
    m = 200000
    d2 = torch.randn(m, 3, dtype=torch.float64)
    d2 = d2 / d2.norm(dim=1, keepdim=True)
    b = real_sh_basis(d2, 6)
    gram = (b.T @ b) * (4.0 * math.pi / m)
    eye_err = (gram - torch.eye(b.shape[1], dtype=torch.float64)).abs().max().item()
    assert eye_err < 0.15, f"orthonormality check failed: {eye_err}"
    print(f"fourdsh self-check OK (deg3 err {err:.2e}, MC gram err {eye_err:.2f})")


if __name__ == "__main__":
    import os
    import sys

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    _self_check()
