"""Real spherical harmonic constants, RGB-to-DC conversion, and degree 0-4 evaluation."""

import math

C0 = 0.5 / math.sqrt(math.pi)

_C1 = 0.5 * math.sqrt(3.0 / math.pi)

_C2_0 = 0.5 * math.sqrt(15.0 / math.pi)
_C2_1 = 0.25 * math.sqrt(5.0 / math.pi)
_C2_2 = 0.25 * math.sqrt(15.0 / math.pi)

_C3_0 = 0.25 * math.sqrt(35.0 / (2.0 * math.pi))
_C3_1 = 0.5 * math.sqrt(105.0 / math.pi)
_C3_2 = 0.25 * math.sqrt(21.0 / (2.0 * math.pi))
_C3_3 = 0.25 * math.sqrt(7.0 / math.pi)
_C3_4 = 0.25 * math.sqrt(105.0 / math.pi)

_C4_0 = 0.75 * math.sqrt(35.0 / math.pi)
_C4_1 = 0.75 * math.sqrt(35.0 / (2.0 * math.pi))
_C4_2 = 0.75 * math.sqrt(5.0 / math.pi)
_C4_3 = 0.75 * math.sqrt(5.0 / (2.0 * math.pi))
_C4_4 = 0.1875 * math.sqrt(1.0 / math.pi)
_C4_5 = 0.375 * math.sqrt(5.0 / math.pi)
_C4_6 = 0.1875 * math.sqrt(35.0 / math.pi)


def RGB2SH(rgb):
    """Map [0, 1] RGB intensities to degree-0 spherical harmonic coefficients."""
    return (rgb - 0.5) / C0


def eval_sh(deg, sh, dirs):
    """Evaluate real spherical harmonics (degree 0..4) for (..., C, K) coeffs and (..., 3) unit dirs."""
    assert 0 <= deg <= 4, f"SH degree must be in 0..4, got {deg}"
    assert sh.shape[-1] >= (deg + 1) ** 2, (
        f"expected at least {(deg + 1) ** 2} SH coefficients for degree {deg}, got {sh.shape[-1]}"
    )

    out = C0 * sh[..., 0]
    if deg == 0:
        return out

    x = dirs[..., 0:1]
    y = dirs[..., 1:2]
    z = dirs[..., 2:3]
    out = out + _C1 * (-y * sh[..., 1] + z * sh[..., 2] - x * sh[..., 3])
    if deg == 1:
        return out

    xx = x * x
    yy = y * y
    zz = z * z
    xy = x * y
    yz = y * z
    xz = x * z
    out = (
        out
        + _C2_0 * xy * sh[..., 4]
        - _C2_0 * yz * sh[..., 5]
        + _C2_1 * (2.0 * zz - xx - yy) * sh[..., 6]
        - _C2_0 * xz * sh[..., 7]
        + _C2_2 * (xx - yy) * sh[..., 8]
    )
    if deg == 2:
        return out

    out = (
        out
        - _C3_0 * y * (3.0 * xx - yy) * sh[..., 9]
        + _C3_1 * xy * z * sh[..., 10]
        - _C3_2 * y * (4.0 * zz - xx - yy) * sh[..., 11]
        + _C3_3 * z * (2.0 * zz - 3.0 * xx - 3.0 * yy) * sh[..., 12]
        - _C3_2 * x * (4.0 * zz - xx - yy) * sh[..., 13]
        + _C3_4 * z * (xx - yy) * sh[..., 14]
        - _C3_0 * x * (xx - 3.0 * yy) * sh[..., 15]
    )
    if deg == 3:
        return out

    seven_zz = 7.0 * zz
    return (
        out
        + _C4_0 * xy * (xx - yy) * sh[..., 16]
        - _C4_1 * yz * (3.0 * xx - yy) * sh[..., 17]
        + _C4_2 * xy * (seven_zz - 1.0) * sh[..., 18]
        - _C4_3 * yz * (seven_zz - 3.0) * sh[..., 19]
        + _C4_4 * (35.0 * zz * zz - 30.0 * zz + 3.0) * sh[..., 20]
        - _C4_3 * xz * (seven_zz - 3.0) * sh[..., 21]
        + _C4_5 * (xx - yy) * (seven_zz - 1.0) * sh[..., 22]
        - _C4_1 * xz * (xx - 3.0 * yy) * sh[..., 23]
        + _C4_6 * (xx * xx - 6.0 * xx * yy + yy * yy) * sh[..., 24]
    )
