// Flash4DGS maths on the CPU: 4D covariance pre-bake, temporal slice, 4DSH colour and EWA projection.
//
// Mirrors cuda_rasterizer/{fourd.cuh, forward.cu}. The loaders bake with it, the inspector and picker
// evaluate with it, and verify_math.mjs checks it against an independent NumPy reference. The GLSL in
// renderer.js follows the same expressions; keep the two in step.

export const SH_C0 = 0.28209479177387814;
export const SH_C1 = 0.4886025119029199;
export const SH_C2 = [1.0925484305920792, -1.0925484305920792, 0.31539156525252005, -1.0925484305920792, 0.5462742152960396];
export const SH_C3 = [
  -0.5900435899266435, 2.890611442640554, -0.4570457994644658, 0.3731763325901154,
  -0.4570457994644658, 1.445305721320277, -0.5900435899266435,
];

export const BAND_CHAIN_4D = [3, 5, 7, 16, 16];
export const PREFIX = [0, 3, 8, 15, 31, 47];
export const BAND_NAMES = ['DC', 'A1', 'A2', 'A3', 'T1', 'T2'];

export const MARGINAL_CUTOFF = 0.05;
/** marginal_t > MARGINAL_CUTOFF  <=>  dt^2 < ALIVE_K * cov_t, which spares the exp() in tight loops. */
export const ALIVE_K = -2 * Math.log(MARGINAL_CUTOFF);
export const NEAR_Z = 0.2;
export const MIN_ALPHA = 1 / 255;
export const MAX_ALPHA = 0.99;
export const PIXEL_VARIANCE = 0.3;
export const FOOTPRINT_SIGMA = 3;
export const FRUSTUM_SLACK = 1.3;

/** Temporal variance given to static 3DGS splats: finite for GLSL, large enough that marginal_t == 1. */
const STATIC_COV_T = 1e30;

/** Cumulative row counts of a band chain: [3, 5, 7] -> [0, 3, 8, 15]. */
export function prefixOf(chain) {
  const prefix = [0];
  for (const rows of chain) prefix.push(prefix[prefix.length - 1] + rows);
  return prefix;
}

/**
 * Sigma = M^T M with M = S * (M_r * M_l), the 4D covariance of fourd_static_forward.
 * (a, b, c, d) is the left rotor, (p, q, r, s) the right one; both must be unit length.
 * Writes the row-major 4x4 matrix (axes x, y, z, t) into `out`.
 */
export function sigma4D(sx, sy, sz, st, a, b, c, d, p, q, r, s, out) {
  // Rows of R = M_r * M_l, each scaled by its axis: M[k][j] = s_k * R[k][j].
  const m00 = sx * (p * a - q * b - r * c + s * d);
  const m01 = sx * (-p * b - q * a + r * d + s * c);
  const m02 = sx * (p * c + q * d + r * a + s * b);
  const m03 = sx * (-p * d + q * c - r * b + s * a);
  const m10 = sy * (q * a + p * b + s * c + r * d);
  const m11 = sy * (-q * b + p * a - s * d + r * c);
  const m12 = sy * (q * c - p * d - s * a + r * b);
  const m13 = sy * (-q * d - p * c + s * b + r * a);
  const m20 = sz * (-r * a + s * b - p * c + q * d);
  const m21 = sz * (r * b + s * a + p * d + q * c);
  const m22 = sz * (-r * c - s * d + p * a + q * b);
  const m23 = sz * (r * d - s * c - p * b + q * a);
  const m30 = st * (-s * a - r * b + q * c + p * d);
  const m31 = st * (s * b - r * a - q * d + p * c);
  const m32 = st * (-s * c + r * d - q * a + p * b);
  const m33 = st * (s * d + r * c + q * b + p * a);

  out[0] = m00 * m00 + m10 * m10 + m20 * m20 + m30 * m30;
  out[1] = out[4] = m00 * m01 + m10 * m11 + m20 * m21 + m30 * m31;
  out[2] = out[8] = m00 * m02 + m10 * m12 + m20 * m22 + m30 * m32;
  out[3] = out[12] = m00 * m03 + m10 * m13 + m20 * m23 + m30 * m33;
  out[5] = m01 * m01 + m11 * m11 + m21 * m21 + m31 * m31;
  out[6] = out[9] = m01 * m02 + m11 * m12 + m21 * m22 + m31 * m32;
  out[7] = out[13] = m01 * m03 + m11 * m13 + m21 * m23 + m31 * m33;
  out[10] = m02 * m02 + m12 * m12 + m22 * m22 + m32 * m32;
  out[11] = out[14] = m02 * m03 + m12 * m13 + m22 * m23 + m32 * m33;
  out[15] = m03 * m03 + m13 * m13 + m23 * m23 + m33 * m33;
  return out;
}

/**
 * Pre-bakes the frame-independent half of the 4D slice for `count` Gaussians: the conditioned 3D
 * covariance (upper triangle), the drift cov12 / cov_t and the temporal variance cov_t.
 * Inputs are the raw checkpoint parameters (log scales, unnormalised rotors); `Float` picks the
 * output precision.
 */
export function bake4D({ scale, rot, tScale, rquat }, count, Float = Float32Array) {
  const cov6 = new Float(count * 6), drift = new Float(count * 3), covT = new Float(count);
  const S = new Float64Array(16);
  for (let i = 0; i < count; i++) {
    const i3 = i * 3, i4 = i * 4, i6 = i * 6;
    const nl = 1 / Math.hypot(rot[i4], rot[i4 + 1], rot[i4 + 2], rot[i4 + 3]);
    const nr = 1 / Math.hypot(rquat[i4], rquat[i4 + 1], rquat[i4 + 2], rquat[i4 + 3]);
    sigma4D(
      Math.exp(scale[i3]), Math.exp(scale[i3 + 1]), Math.exp(scale[i3 + 2]), Math.exp(tScale[i]),
      rot[i4] * nl, rot[i4 + 1] * nl, rot[i4 + 2] * nl, rot[i4 + 3] * nl,
      rquat[i4] * nr, rquat[i4 + 1] * nr, rquat[i4 + 2] * nr, rquat[i4 + 3] * nr, S);
    const ct = S[15];
    const vx = S[3] / ct, vy = S[7] / ct, vz = S[11] / ct;
    cov6[i6] = S[0] - S[3] * vx;
    cov6[i6 + 1] = S[1] - S[3] * vy;
    cov6[i6 + 2] = S[2] - S[3] * vz;
    cov6[i6 + 3] = S[5] - S[7] * vy;
    cov6[i6 + 4] = S[6] - S[7] * vz;
    cov6[i6 + 5] = S[10] - S[11] * vz;
    drift[i3] = vx;
    drift[i3 + 1] = vy;
    drift[i3 + 2] = vz;
    covT[i] = ct;
  }
  return { cov6, drift, covT };
}

/** Static 3DGS covariance R diag(s^2) R^T from log scales and (w, x, y, z) quaternions. */
function bake3D({ scale, rot }, count) {
  const cov6 = new Float32Array(count * 6);
  for (let i = 0; i < count; i++) {
    const i3 = i * 3, i4 = i * 4, i6 = i * 6;
    const n = 1 / Math.hypot(rot[i4], rot[i4 + 1], rot[i4 + 2], rot[i4 + 3]);
    const w = rot[i4] * n, x = rot[i4 + 1] * n, y = rot[i4 + 2] * n, z = rot[i4 + 3] * n;
    const sx = Math.exp(scale[i3]), sy = Math.exp(scale[i3 + 1]), sz = Math.exp(scale[i3 + 2]);
    const a0 = sx * (1 - 2 * (y * y + z * z)), a1 = sy * 2 * (x * y - w * z), a2 = sz * 2 * (x * z + w * y);
    const b0 = sx * 2 * (x * y + w * z), b1 = sy * (1 - 2 * (x * x + z * z)), b2 = sz * 2 * (y * z - w * x);
    const c0 = sx * 2 * (x * z - w * y), c1 = sy * 2 * (y * z + w * x), c2 = sz * (1 - 2 * (x * x + y * y));
    cov6[i6] = a0 * a0 + a1 * a1 + a2 * a2;
    cov6[i6 + 1] = a0 * b0 + a1 * b1 + a2 * b2;
    cov6[i6 + 2] = a0 * c0 + a1 * c1 + a2 * c2;
    cov6[i6 + 3] = b0 * b0 + b1 * b1 + b2 * b2;
    cov6[i6 + 4] = b0 * c0 + b1 * c1 + b2 * c2;
    cov6[i6 + 5] = c0 * c0 + c1 * c1 + c2 * c2;
  }
  return { cov6, drift: new Float32Array(count * 3), covT: new Float32Array(count).fill(STATIC_COV_T) };
}

/**
 * Turns raw checkpoint arrays into the render model used everywhere else.
 * raw: { count, chain, levels, sh, xyz, dc, opacity, scale, rot, [tMean, tScale, rquat] }, or
 * { ..., tMean, baked: { cov6, drift, covT } } when the slice is already known in closed form.
 */
export function buildModel(raw) {
  const { count, chain, levels, sh, xyz, dc, opacity } = raw;
  const is4D = Boolean(raw.tMean);
  const prefix = prefixOf(chain);
  // The evaluator's angular basis stops at degree 3, so a static SH ladder is capped there.
  const maxLevel = Math.min(chain.length, is4D ? BAND_CHAIN_4D.length : 3);

  const rowPtr = new Uint32Array(count + 1);
  const shownLevels = new Uint8Array(count);
  const alpha0 = new Float32Array(count);
  for (let i = 0; i < count; i++) {
    if (levels[i] > chain.length) throw new Error(`Gaussian ${i} has level ${levels[i]}, but the chain has ${chain.length} bands`);
    rowPtr[i + 1] = rowPtr[i] + prefix[levels[i]];
    shownLevels[i] = Math.min(levels[i], maxLevel);
    alpha0[i] = 1 / (1 + Math.exp(-opacity[i]));
  }
  if (rowPtr[count] * 3 !== sh.length) {
    throw new Error(`The level map needs ${rowPtr[count]} coefficient rows, but the file holds ${sh.length / 3}`);
  }
  return {
    count, chain, maxLevel, is4D, xyz, dc, alpha0, sh, rowPtr,
    levels: shownLevels,
    tMean: raw.tMean ?? new Float32Array(count),
    ...(raw.baked ?? (is4D ? bake4D(raw, count) : bake3D(raw, count))),
  };
}

/** The 16 angular basis values of degree <= 3 at unit direction (x, y, z). */
export function angularBasis(x, y, z, B) {
  const xx = x * x, yy = y * y, zz = z * z;
  B[0] = SH_C0;
  B[1] = -SH_C1 * y;
  B[2] = SH_C1 * z;
  B[3] = -SH_C1 * x;
  B[4] = SH_C2[0] * x * y;
  B[5] = SH_C2[1] * y * z;
  B[6] = SH_C2[2] * (2 * zz - xx - yy);
  B[7] = SH_C2[3] * x * z;
  B[8] = SH_C2[4] * (xx - yy);
  B[9] = SH_C3[0] * y * (3 * xx - yy);
  B[10] = SH_C3[1] * x * y * z;
  B[11] = SH_C3[2] * y * (4 * zz - xx - yy);
  B[12] = SH_C3[3] * z * (2 * zz - 3 * xx - 3 * yy);
  B[13] = SH_C3[4] * x * (4 * zz - xx - yy);
  B[14] = SH_C3[5] * z * (xx - yy);
  B[15] = SH_C3[6] * x * (xx - 3 * yy);
  return B;
}

const basis = new Float64Array(16);

/**
 * 4DSH colour of Gaussian i seen from `eye` at time t, with bands above `cap` dropped.
 * The view direction uses the canonical mean, not the drifted one (forward.cu, computeColorFromSH).
 */
export function evalColor(model, i, eye, t, cap = 5) {
  const { xyz, dc, sh, rowPtr, levels, tMean } = model;
  let x = xyz[i * 3] - eye[0], y = xyz[i * 3 + 1] - eye[1], z = xyz[i * 3 + 2] - eye[2];
  const inv = 1 / Math.hypot(x, y, z);
  const B = angularBasis(x * inv, y * inv, z * inv, basis);
  const level = Math.min(levels[i], cap);
  const base = rowPtr[i] * 3;
  const rgb = [B[0] * dc[i * 3], B[0] * dc[i * 3 + 1], B[0] * dc[i * 3 + 2]];

  const angularRows = PREFIX[Math.min(level, 3)];
  for (let row = 0; row < angularRows; row++) {
    for (let c = 0; c < 3; c++) rgb[c] += B[row + 1] * sh[base + row * 3 + c];
  }
  for (let k = 1; k <= level - 3; k++) {
    const tk = Math.cos(2 * Math.PI * k * (tMean[i] - t));
    const block = base + (15 + (k - 1) * 16) * 3;
    for (let row = 0; row < 16; row++) {
      for (let c = 0; c < 3; c++) rgb[c] += tk * B[row] * sh[block + row * 3 + c];
    }
  }
  return rgb.map((v) => Math.max(v + 0.5, 0));
}

/** State of Gaussian i at time t: temporal marginal, activated opacity and drifted centre. */
export function sliceAt(model, i, t) {
  const { xyz, drift, covT, tMean, alpha0 } = model;
  const dt = t - tMean[i];
  const marginal = Math.exp(-0.5 * dt * dt / covT[i]);
  return {
    marginal,
    alive: marginal > MARGINAL_CUTOFF,
    alpha: alpha0[i] * marginal,
    pos: [0, 1, 2].map((c) => xyz[i * 3 + c] + drift[i * 3 + c] * dt),
  };
}

/** Frobenius norm of each active band of Gaussian i, in BAND_NAMES order (null when inactive). */
export function bandNorms(model, i) {
  const { dc, sh, rowPtr, levels } = model;
  const norm = (a, from, to) => {
    let sum = 0;
    for (let k = from; k < to; k++) sum += a[k] * a[k];
    return Math.sqrt(sum);
  };
  const base = rowPtr[i];
  return BAND_NAMES.map((_, band) => {
    if (band === 0) return norm(dc, i * 3, i * 3 + 3);
    return band > levels[i] ? null : norm(sh, (base + PREFIX[band - 1]) * 3, (base + PREFIX[band]) * 3);
  });
}

/**
 * Screen-space covariance [xx, xy, yy] (pixels^2, y down) of a 3D covariance at view-space point
 * (x, y, z): computeCov2D of forward.cu, including the 1.3x frustum clamp and the 0.3 px^2 low-pass.
 * view: { w2c: row-major 3x3, focal, width, height, ... }
 */
export function projectCovariance(cov6, i, view, x, y, z, scale = 1) {
  const { w2c: W, focal, width, height } = view;
  const limX = FRUSTUM_SLACK * width / (2 * focal), limY = FRUSTUM_SLACK * height / (2 * focal);
  const tx = Math.min(limX, Math.max(-limX, x / z)), ty = Math.min(limY, Math.max(-limY, y / z));
  const k = focal / z * scale;
  const u0 = k * (W[0] - tx * W[6]), u1 = k * (W[1] - tx * W[7]), u2 = k * (W[2] - tx * W[8]);
  const v0 = k * (W[3] - ty * W[6]), v1 = k * (W[4] - ty * W[7]), v2 = k * (W[5] - ty * W[8]);
  const o = i * 6;
  const c00 = cov6[o], c01 = cov6[o + 1], c02 = cov6[o + 2], c11 = cov6[o + 3], c12 = cov6[o + 4], c22 = cov6[o + 5];
  const su0 = c00 * u0 + c01 * u1 + c02 * u2, su1 = c01 * u0 + c11 * u1 + c12 * u2, su2 = c02 * u0 + c12 * u1 + c22 * u2;
  const sv0 = c00 * v0 + c01 * v1 + c02 * v2, sv1 = c01 * v0 + c11 * v1 + c12 * v2, sv2 = c02 * v0 + c12 * v1 + c22 * v2;
  return [
    u0 * su0 + u1 * su1 + u2 * su2 + PIXEL_VARIANCE,
    v0 * su0 + v1 * su1 + v2 * su2,
    v0 * sv0 + v1 * sv1 + v2 * sv2 + PIXEL_VARIANCE,
  ];
}

/**
 * Eigenvalues (descending) and unit eigenvectors of the symmetric matrix [c00, c01, c02, c11, c12, c22],
 * by cyclic Jacobi rotations.
 */
export function eigenSymmetric3([c00, c01, c02, c11, c12, c22]) {
  const A = [[c00, c01, c02], [c01, c11, c12], [c02, c12, c22]];
  const V = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  for (let sweep = 0; sweep < 12; sweep++) {
    for (const [p, q] of [[0, 1], [0, 2], [1, 2]]) {
      if (A[p][q] === 0) continue;
      const theta = (A[q][q] - A[p][p]) / (2 * A[p][q]);
      const tan = (theta < 0 ? -1 : 1) / (Math.abs(theta) + Math.hypot(theta, 1));
      const cos = 1 / Math.hypot(tan, 1), sin = tan * cos;
      for (const M of [A, V]) {
        for (const row of M) [row[p], row[q]] = [cos * row[p] - sin * row[q], sin * row[p] + cos * row[q]];
      }
      for (let k = 0; k < 3; k++) [A[p][k], A[q][k]] = [cos * A[p][k] - sin * A[q][k], sin * A[p][k] + cos * A[q][k]];
    }
  }
  return [0, 1, 2].sort((i, j) => A[j][j] - A[i][i]).map((k) => ({ value: A[k][k], vector: V.map((row) => row[k]) }));
}

/** World point -> { x, y } in canvas pixels (y down) and view-space depth z. */
export function projectPoint(view, p) {
  const { w2c: W, eye, focal, width, height } = view;
  const dx = p[0] - eye[0], dy = p[1] - eye[1], dz = p[2] - eye[2];
  const x = W[0] * dx + W[1] * dy + W[2] * dz;
  const y = W[3] * dx + W[4] * dy + W[5] * dz;
  const z = W[6] * dx + W[7] * dy + W[8] * dz;
  return { x: focal * x / z + width / 2, y: focal * y / z + height / 2, z };
}

/**
 * The Gaussian contributing most to pixel (px, py) at time t: composites every splat covering the
 * pixel front to back and returns the one with the largest weight T * alpha, or null.
 */
export function pickSplat(model, view, px, py, t, { levelMask = 63, scale = 1, opacityGain = 1, opacityMin = 0 } = {}) {
  const { count, xyz, drift, covT, tMean, cov6, alpha0, levels } = model;
  const { w2c: W, eye, focal, width, height } = view;
  const reach = FOOTPRINT_SIGMA ** 2;
  const hits = [];
  for (let i = 0; i < count; i++) {
    if (!(levelMask >> levels[i] & 1)) continue;
    const dt = t - tMean[i];
    if (dt * dt >= ALIVE_K * covT[i]) continue;
    const i3 = i * 3, i6 = i * 6;
    const dx = xyz[i3] + drift[i3] * dt - eye[0];
    const dy = xyz[i3 + 1] + drift[i3 + 1] * dt - eye[1];
    const dz = xyz[i3 + 2] + drift[i3 + 2] * dt - eye[2];
    const z = W[6] * dx + W[7] * dy + W[8] * dz;
    if (z <= NEAR_Z) continue;
    const x = W[0] * dx + W[1] * dy + W[2] * dz;
    const y = W[3] * dx + W[4] * dy + W[5] * dz;
    const ox = px - (focal * x / z + width / 2), oy = py - (focal * y / z + height / 2);
    // The covariance trace bounds the footprint, which rejects almost everything before the projection.
    const spread = (focal / z * scale) ** 2 * (cov6[i6] + cov6[i6 + 3] + cov6[i6 + 5]) * (1 + (x / z) ** 2 + (y / z) ** 2);
    if (ox * ox + oy * oy > reach * (spread + PIXEL_VARIANCE)) continue;

    const [a, b, d] = projectCovariance(cov6, i, view, x, y, z, scale);
    const mahalanobis = (d * ox * ox - 2 * b * ox * oy + a * oy * oy) / (a * d - b * b);
    const opacity = alpha0[i] * Math.exp(-0.5 * dt * dt / covT[i]);
    if (mahalanobis > reach || opacity < opacityMin) continue;
    const alpha = Math.min(MAX_ALPHA, Math.min(opacity * opacityGain, 1) * Math.exp(-0.5 * mahalanobis));
    if (alpha >= MIN_ALPHA) hits.push({ index: i, depth: z, alpha });
  }
  hits.sort((p, q) => p.depth - q.depth);
  let transmittance = 1, best = null;
  for (const hit of hits) {
    const weight = transmittance * hit.alpha;
    if (!best || weight > best.weight) best = { index: hit.index, depth: hit.depth, weight };
    transmittance *= 1 - hit.alpha;
  }
  return best;
}

/** Number of alive Gaussians (marginal_t > cutoff) at each of `bins` evenly spaced times in [0, 1]. */
export function aliveCurve(model, bins, levelMask = 63) {
  const { count, tMean, covT, levels } = model;
  const delta = new Int32Array(bins + 1);
  for (let i = 0; i < count; i++) {
    if (!(levelMask >> levels[i] & 1)) continue;
    const reach = Math.sqrt(ALIVE_K * covT[i]);
    const from = Math.max(0, Math.ceil((tMean[i] - reach) * (bins - 1)));
    const to = Math.min(bins - 1, Math.floor((tMean[i] + reach) * (bins - 1)));
    if (from > to) continue;
    delta[from]++;
    delta[to + 1]--;
  }
  const curve = new Uint32Array(bins);
  for (let k = 0, alive = 0; k < bins; k++) curve[k] = alive += delta[k];
  return curve;
}

const ZIP_OVERHEAD_4D = 2700;     // np.savez headers of the eleven cps_export.npz members
const PLY_OVERHEAD_4D = 4109 + 128; // PLY header plus the header of the companion prefix_levels.npy

/**
 * Capacity accounting with bands above `cap` dropped and only the levels in `levelMask` kept.
 * Byte counts follow export_cps_model.py: dense = PLY + level map, CPS = cps_export.npz.
 */
export function capacityStats(model, cap = 5, levelMask = 63) {
  const perLevel = new Array(6).fill(0);
  for (let i = 0; i < model.count; i++) perLevel[model.levels[i]]++;
  let kept = 0, rows = 0;
  perLevel.forEach((n, level) => {
    if (!(levelMask >> level & 1)) return;
    kept += n;
    rows += n * PREFIX[Math.min(level, cap)];
  });
  const denseRows = PREFIX[model.maxLevel];
  // Floats per Gaussian without rest rows: geometry and DC, plus the zero normals PLY always carries.
  const baseFloats = model.is4D ? 20 : 14;
  return {
    perLevel, kept, rows, denseRows,
    active: kept && denseRows ? rows / (kept * denseRows) : 0,
    denseBytes: kept * ((baseFloats + 3 + denseRows * 3) * 4 + 1) + PLY_OVERHEAD_4D,
    cpsBytes: kept * (baseFloats * 4 + 1) + rows * 12 + ZIP_OVERHEAD_4D,
  };
}
