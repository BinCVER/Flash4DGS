// Scene input: NPZ / NPY / PLY / .splat / cameras.json parsers, streaming download and the demo scene.
// No DOM access, so verify_math.mjs runs the same code under Node.

import { BAND_CHAIN_4D, SH_C0, angularBasis, buildModel, prefixOf } from './fourd-math.js';

const latin1 = new TextDecoder('latin1');

// ---------------------------------------------------------------- download

/** Streams `url` into one ArrayBuffer. `onProgress(received, total)` runs per chunk; total may be 0. */
export async function fetchBytes(url, { signal, onProgress, expectedBytes = 0 } = {}) {
  const response = await fetch(url, { signal });
  if (!response.ok) throw new Error(`${response.status} ${response.statusText || 'error'} for ${url}`);
  const total = Number(response.headers.get('Content-Length')) || expectedBytes;
  let buffer = new Uint8Array(total || 1 << 20), used = 0;
  const reader = response.body.getReader();
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (used + value.length > buffer.length) {
      const grown = new Uint8Array(Math.max(buffer.length * 2, used + value.length));
      grown.set(buffer.subarray(0, used));
      buffer = grown;
    }
    buffer.set(value, used);
    used += value.length;
    onProgress?.(used, total);
  }
  return used === buffer.length ? buffer.buffer : buffer.slice(0, used).buffer;
}

// ---------------------------------------------------------------- npy / npz

const NPY_TYPES = {
  f8: Float64Array, f4: Float32Array, i8: BigInt64Array, u8: BigUint64Array, i4: Int32Array, u4: Uint32Array,
  i2: Int16Array, u2: Uint16Array, f2: Uint16Array, i1: Int8Array, u1: Uint8Array, b1: Uint8Array,
};

let halfTable;
function decodeHalf(half) {
  if (!halfTable) {
    halfTable = new Float32Array(65536);
    for (let h = 0; h < 65536; h++) {
      const sign = h & 0x8000 ? -1 : 1, exponent = h >> 10 & 31, mantissa = h & 1023;
      halfTable[h] = exponent === 31 ? (mantissa ? NaN : sign * Infinity)
        : sign * (exponent ? 2 ** (exponent - 25) * (1024 + mantissa) : 2 ** -24 * mantissa);
    }
  }
  return Float32Array.from(half, (h) => halfTable[h]);
}

/** Parses one .npy (v1.0 to v3.0) from a byte view into { shape, data }; f2 is widened to f4. */
function parseNpy(bytes) {
  if (bytes[0] !== 0x93 || latin1.decode(bytes.subarray(1, 6)) !== 'NUMPY') throw new Error('Not a .npy array');
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const wide = bytes[6] >= 2;
  const start = wide ? 12 : 10;
  const end = start + (wide ? view.getUint32(8, true) : view.getUint16(8, true));
  const header = latin1.decode(bytes.subarray(start, end));
  const descr = /'descr':\s*'([^']+)'/.exec(header)?.[1] ?? '?';
  const shape = (/'shape':\s*\(([^)]*)\)/.exec(header)?.[1] ?? '').split(',').filter((s) => s.trim()).map(Number);
  const Type = NPY_TYPES[descr.slice(1)];
  if (!Type || descr[0] === '>') throw new Error(`Unsupported .npy dtype ${descr}`);
  if (shape.length > 1 && /'fortran_order':\s*True/.test(header)) throw new Error('Fortran-ordered .npy arrays are not supported');

  const length = shape.reduce((a, b) => a * b, 1);
  const byteLength = length * Type.BYTES_PER_ELEMENT;
  if (end + byteLength > bytes.byteLength) throw new Error('Truncated .npy array');
  // Typed arrays need aligned storage, which np.savez members rarely have: view when possible, else copy.
  const offset = bytes.byteOffset + end;
  const data = offset % Type.BYTES_PER_ELEMENT === 0
    ? new Type(bytes.buffer, offset, length)
    : new Type(bytes.buffer.slice(offset, offset + byteLength));
  return { shape, data: descr.endsWith('f2') ? decodeHalf(data) : data };
}

async function inflateRaw(bytes) {
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('deflate-raw'));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

/** Reads every .npy member of an .npz archive into a Map of name -> { shape, data }. */
export async function readNpz(buffer) {
  const view = new DataView(buffer);
  let eocd = buffer.byteLength - 22;
  const lowest = Math.max(0, eocd - 65535);
  while (eocd >= lowest && view.getUint32(eocd, true) !== 0x06054b50) eocd--;
  if (eocd < lowest) throw new Error('Not a complete .npz archive (no ZIP directory found)');

  const arrays = new Map();
  let at = view.getUint32(eocd + 16, true);
  for (let k = view.getUint16(eocd + 10, true); k > 0; k--) {
    if (view.getUint32(at, true) !== 0x02014b50) throw new Error('Corrupt ZIP directory');
    const method = view.getUint16(at + 10, true);
    const size = view.getUint32(at + 20, true);
    const nameLength = view.getUint16(at + 28, true);
    const local = view.getUint32(at + 42, true);
    if (size === 0xffffffff || local === 0xffffffff) throw new Error('ZIP64 archives above 4 GB are not supported');
    const name = latin1.decode(new Uint8Array(buffer, at + 46, nameLength));
    at += 46 + nameLength + view.getUint16(at + 30, true) + view.getUint16(at + 32, true);
    if (!name.endsWith('.npy')) continue;

    // np.savez pads local headers with a zip64 field the directory omits, so the data offset comes from here.
    const start = local + 30 + view.getUint16(local + 26, true) + view.getUint16(local + 28, true);
    const stored = new Uint8Array(buffer, start, size);
    if (method !== 0 && method !== 8) throw new Error(`Unsupported ZIP compression method ${method}`);
    arrays.set(name.slice(0, -4), parseNpy(method === 0 ? stored : await inflateRaw(stored)));
  }
  return arrays;
}

/** cps_export.npz -> render model. */
export async function loadNpz(buffer) {
  const arrays = await readNpz(buffer);
  const need = (name) => {
    const array = arrays.get(name);
    if (!array) throw new Error(`Not a CPS export: "${name}" is missing`);
    return array.data;
  };
  return buildModel({
    count: need('levels').length,
    chain: Array.from(need('chain')),
    levels: need('levels'),
    sh: need('sh_packed'),
    xyz: need('xyz'), dc: need('dc'), opacity: need('opacity'), scale: need('scale'), rot: need('rot'),
    ...(arrays.has('t_mean') && { tMean: need('t_mean'), tScale: need('t_scale'), rquat: need('rquat') }),
  });
}

/** prefix_levels.npy / csa_levels.npy -> Uint8Array. */
export function parseLevels(buffer) {
  const { shape, data } = parseNpy(new Uint8Array(buffer));
  if (shape.length !== 1) throw new Error(`A level map is one-dimensional; this array has shape (${shape.join(', ')})`);
  return Uint8Array.from(data, Number);
}

// ---------------------------------------------------------------- ply / splat

const PLY_SIZES = {
  char: 1, uchar: 1, int8: 1, uint8: 1, short: 2, ushort: 2, int16: 2, uint16: 2,
  int: 4, uint: 4, int32: 4, uint32: 4, float: 4, float32: 4, double: 8, float64: 8,
};

function parsePlyHeader(text) {
  const end = text.indexOf('end_header');
  if (!text.startsWith('ply') || end < 0) throw new Error('Not a PLY file');
  const header = { count: 0, stride: 0, offsets: new Map(), dataStart: text.indexOf('\n', end) + 1 };
  let element = '';
  for (const line of text.slice(0, end).split('\n')) {
    const words = line.trim().split(/\s+/);
    if (words[0] === 'format' && words[1] !== 'binary_little_endian') throw new Error(`PLY format ${words[1]} is not supported`);
    if (words[0] === 'element') {
      element = words[1];
      if (element === 'vertex') header.count = Number(words[2]);
      else if (!header.count) throw new Error(`PLY element "${element}" comes before the vertices`);
    } else if (words[0] === 'property' && element === 'vertex') {
      if (!PLY_SIZES[words[1]]) throw new Error(`PLY property type ${words[1]} is not supported`);
      if (words[1].startsWith('float')) header.offsets.set(words[2], header.stride);
      header.stride += PLY_SIZES[words[1]];
    }
  }
  return header;
}

/** Rows per band whose prefix sum reaches the PLY's rest-row count (chain_for in export_cps_model.py). */
function chainFor(restRows, is4D) {
  const chain = [];
  for (let band = 0, sum = 0; sum < restRows; band++) {
    const rows = is4D ? BAND_CHAIN_4D[band] : 2 * band + 3;
    sum += rows;
    if (!(sum <= restRows)) throw new Error(`${restRows} rest rows is not a whole number of ${is4D ? '4DSH' : 'SH'} bands`);
    chain.push(rows);
  }
  return chain;
}

const PLY_CHUNK_BYTES = 32 << 20;

/**
 * 3DGS or Flash4DGS point_cloud.ply -> render model, packing the dense rest block to CSR on the way.
 * Without a level map, each level is the lowest one covering the last non-zero row: training keeps the
 * rows above a Gaussian's level at exactly zero.
 */
export async function loadPly(blob, levelMap, onProgress) {
  const { count, stride, offsets, dataStart } = parsePlyHeader(latin1.decode(await blob.slice(0, 65536).arrayBuffer()));
  if (blob.size < dataStart + count * stride) throw new Error('Truncated PLY file');
  const is4D = offsets.has('t_mean');
  const restRows = [...offsets.keys()].filter((name) => name.startsWith('f_rest_')).length / 3;
  const chain = chainFor(restRows, is4D);
  const prefix = prefixOf(chain);
  if (levelMap && levelMap.length !== count) throw new Error(`The level map has ${levelMap.length} entries, but the PLY has ${count} Gaussians`);

  const offsetsOf = (names) => names.map((name) => {
    if (!offsets.has(name)) throw new Error(`Not a Gaussian splat PLY: property "${name}" is missing`);
    return offsets.get(name);
  });
  const indexed = (name, n) => Array.from({ length: n }, (_, k) => name + k);
  const fields = {
    xyz: offsetsOf(['x', 'y', 'z']), dc: offsetsOf(indexed('f_dc_', 3)), opacity: offsetsOf(['opacity']),
    scale: offsetsOf(indexed('scale_', 3)), rot: offsetsOf(indexed('rot_', 4)),
    ...(is4D && { tMean: offsetsOf(['t_mean']), tScale: offsetsOf(['t_scale']), rquat: offsetsOf(indexed('rquat_', 4)) }),
  };
  const rest = offsetsOf(indexed('f_rest_', restRows * 3));
  const raw = { count, chain, levels: levelMap ?? new Uint8Array(count) };
  for (const [name, sources] of Object.entries(fields)) raw[name] = new Float32Array(count * sources.length);

  const packed = [];
  const perChunk = Math.max(1, Math.floor(PLY_CHUNK_BYTES / stride));
  for (let first = 0; first < count; first += perChunk) {
    const n = Math.min(perChunk, count - first);
    const start = dataStart + first * stride;
    const view = new DataView(await blob.slice(start, start + n * stride).arrayBuffer());
    const rows = new Float32Array(n * restRows * 3);
    let used = 0;
    for (const [name, sources] of Object.entries(fields)) {
      const target = raw[name], width = sources.length;
      for (let i = 0; i < n; i++) {
        for (let k = 0; k < width; k++) target[(first + i) * width + k] = view.getFloat32(i * stride + sources[k], true);
      }
    }
    for (let i = 0; i < n; i++) {
      const base = i * stride;
      let last = restRows - 1;   // f_rest is channel-major: row r of channel c is f_rest_{c * R + r}
      while (last >= 0 && !view.getFloat32(base + rest[last], true) && !view.getFloat32(base + rest[restRows + last], true)
        && !view.getFloat32(base + rest[2 * restRows + last], true)) last--;
      let level = 0;
      while (prefix[level] <= last) level++;
      if (!levelMap) raw.levels[first + i] = level;
      else if (level > levelMap[first + i]) throw new Error('The level map does not belong to this PLY (non-zero rows above a level)');
      for (let r = 0; r < prefix[raw.levels[first + i]]; r++) {
        for (let c = 0; c < 3; c++) rows[used++] = view.getFloat32(base + rest[c * restRows + r], true);
      }
    }
    packed.push(rows.slice(0, used));
    onProgress?.(start + n * stride, blob.size);
  }
  raw.sh = new Float32Array(packed.reduce((sum, rows) => sum + rows.length, 0));
  let at = 0;
  for (const rows of packed) {
    raw.sh.set(rows, at);
    at += rows.length;
  }
  return buildModel(raw);
}

/** antimatter15 .splat (32 bytes per Gaussian, DC colour only) -> render model. */
export function loadSplat(buffer) {
  if (!buffer.byteLength || buffer.byteLength % 32) throw new Error('Not a .splat file: its size is not a multiple of 32 bytes');
  const count = buffer.byteLength / 32;
  const floats = new Float32Array(buffer), bytes = new Uint8Array(buffer);
  const raw = {
    count, chain: [], levels: new Uint8Array(count), sh: new Float32Array(0),
    xyz: new Float32Array(count * 3), dc: new Float32Array(count * 3), opacity: new Float32Array(count),
    scale: new Float32Array(count * 3), rot: new Float32Array(count * 4),
  };
  for (let i = 0; i < count; i++) {
    for (let k = 0; k < 3; k++) {
      raw.xyz[i * 3 + k] = floats[i * 8 + k];
      raw.scale[i * 3 + k] = Math.log(floats[i * 8 + 3 + k]);
      raw.dc[i * 3 + k] = (bytes[i * 32 + 24 + k] / 255 - 0.5) / SH_C0;
    }
    const alpha = bytes[i * 32 + 27] / 255;
    raw.opacity[i] = Math.log(alpha / (1 - alpha));
    for (let k = 0; k < 4; k++) raw.rot[i * 4 + k] = (bytes[i * 32 + 28 + k] - 128) / 128;
  }
  return buildModel(raw);
}

// ---------------------------------------------------------------- local files

/** What to open among [{ path, file }]: the newest scene and its name, its level map, the camera rig and the run's settings. */
export function pickFiles(items) {
  const named = (pattern) => items.filter(({ path: at }) => pattern.test(at));
  const iteration = ({ path: at }) => Number(/iteration_(\d+)/.exec(at)?.[1] ?? 0);
  const newest = (list) => list.sort((a, b) => iteration(b) - iteration(a))[0];
  const scene = newest(named(/cps_export\.npz$/i)) ?? newest(named(/\.npz$/i)) ?? newest(named(/point_cloud\.ply$/i))
    ?? newest(named(/\.ply$/i)) ?? named(/\.splat$/i)[0];
  const [folder, ...inner] = scene?.path.split('/').filter(Boolean) ?? [];
  const beside = scene?.path.replace(/[^/]*$/, '');
  const levelFiles = [...named(/prefix_levels\.npy$/i), ...named(/levels[^/]*\.npy$/i)];
  return {
    scene, name: inner.length ? folder : folder?.replace(/\.\w+$/, ''),
    levels: scene ? levelFiles.find(({ path: at }) => at.startsWith(beside)) : levelFiles[0],
    rig: named(/(^|\/)cameras\.json$/i)[0] ?? named(/\.json$/i)[0],
    settings: [named(/(^|\/)cfg_args$/)[0], named(/(^|\/)backend_config\.json$/)[0]],
  };
}

/** A picked .npz, .ply (with an optional level map) or .splat -> render model. */
export async function loadLocal({ path, file }, levels, onProgress) {
  if (/\.ply$/i.test(path)) return loadPly(file, levels && parseLevels(await levels.file.arrayBuffer()), onProgress);
  const buffer = await file.arrayBuffer();
  return /\.splat$/i.test(path) ? loadSplat(buffer) : loadNpz(buffer);
}

// ---------------------------------------------------------------- cameras

/**
 * cameras.json -> { cameras, frames }: one entry per physical camera, however many frames it lists.
 *
 * Entries are grouped by exact pose, because names differ per dataset ("cam00_0000" is camera then frame,
 * Technicolor's "Birthday_undist_00151_10" is frame then camera). The camera's name is the part of the
 * image name that is constant within a group and differs between groups.
 *
 * With the cfg_args and backend_config.json beside it also `training`, how the training pictures were drawn: their focal
 * length in pixels and the --tile_mult of the rasterizer.
 */
export function parseCameras(text, cfgArgs, backendConfig) {
  const entries = JSON.parse(text);
  if (!Array.isArray(entries) || !entries[0]?.rotation || !entries[0]?.position) throw new Error('Not a cameras.json file');
  const groups = new Map();
  for (const entry of entries) {
    const key = JSON.stringify([entry.position, entry.rotation]);
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(entry);
  }
  const rigs = [...groups.values()].map((group) => {
    const tokens = group.map((entry) => String(entry.img_name).split('_'));
    return { entry: group[0], frames: group.length, tokens: tokens[0], fixed: tokens[0].map((token, k) => tokens.every((other) => other[k] === token)) };
  });
  const varies = rigs[0].tokens.map((token, k) => rigs.some((rig) => rig.tokens[k] !== token));
  const cameras = rigs.map(({ entry, tokens, fixed }) => {
    const name = tokens.filter((_, k) => fixed[k] && varies[k]).join('_') || String(entry.img_name);
    return {
      name: /^\d+$/.test(name) ? `cam${name}` : name,
      width: entry.width, height: entry.height, eye: entry.position, rotation: entry.rotation.flat(),
      fovY: 2 * Math.atan(entry.height / (2 * entry.fy)),
      isTest: false,
    };
  });
  // The trainer writes held-out views first, so they end where the name order first drops.
  let tests = cameras.findIndex((camera, k) => k > 0 && camera.name < cameras[k - 1].name);
  if (tests < 0) tests = 1;
  for (let k = 0; k < tests; k++) cameras[k].isTest = true;
  return {
    cameras, frames: Math.max(...rigs.map((rig) => rig.frames)),
    ...(cfgArgs && backendConfig && { training: parseTraining(cfgArgs, backendConfig, cameras[0]) }),
  };
}

function parseTraining(cfgArgs, backendConfig, { width, height, fovY }) {
  const resolution = Number(/\bresolution=(-?\d+)/.exec(cfgArgs)?.[1] ?? 1);
  const shrink = [1, 2, 4, 8].includes(resolution) ? resolution : resolution > 0 ? width / resolution : Math.max(1, width / 1600);
  const factor = /"(?:tile|fastgs)_mult":\s*([\d.]+)/.exec(backendConfig)?.[1];         // some hosts answer with a web page instead
  return { focal: trainingFocal(height / shrink, fovY), tileFactor: factor && Number(factor) };
}

/** Focal length in pixels of a picture `height` pixels high. */
export const trainingFocal = (height, fovY) => height / (2 * Math.tan(fovY / 2));

// ---------------------------------------------------------------- demo scene

function mulberry32(seed) {
  return () => {
    seed = seed + 0x6d2b79f5 | 0;
    let z = Math.imul(seed ^ seed >>> 15, 1 | seed);
    z = z + Math.imul(z ^ z >>> 7, 61 | z) ^ z;
    return ((z ^ z >>> 14) >>> 0) / 4294967296;
  };
}

const DEMO = { tiles: 7000, knot: 22000, ribbons: 5, ribbonSplats: 2200, sparks: 3000, frames: 240 };
const RIBBON_COLORS = [[0.16, 0.83, 0.75], [0.96, 0.62, 0.04], [0.93, 0.27, 0.42], [0.42, 0.55, 0.98], [0.75, 0.92, 0.45]];
const LIGHT = [0.42, -0.36, 0.83];

/**
 * Offline 4D scene that uses every prefix level: a glossy torus knot (A1..A3 highlights, T1/T2 colour
 * waves), ribbons of short-lived drifting splats, ballistic sparks and a static floor. Z is up.
 */
export function createDemoScene() {
  const random = mulberry32(20270401);
  const capacity = DEMO.tiles + DEMO.knot + DEMO.ribbons * DEMO.ribbonSplats * 1.5 + DEMO.sparks;
  const prefix = prefixOf(BAND_CHAIN_4D);
  const xyz = new Float32Array(capacity * 3), dc = new Float32Array(capacity * 3), drift = new Float32Array(capacity * 3);
  const cov6 = new Float32Array(capacity * 6), covT = new Float32Array(capacity), tMean = new Float32Array(capacity);
  const opacity = new Float32Array(capacity), levels = new Uint8Array(capacity);
  const sh = new Float32Array(capacity * 8 * 3);                      // the levels below average 6.2 rows
  const lobe = new Float64Array(16), noDrift = [0, 0, 0];
  let n = 0, rows = 0;

  // Adds a spheroid with half-width `across` around the unit axis `u` and `along` on it; returns its first SH row.
  const add = (p, u, across, along, color, alpha, level, mean, sigmaT, velocity = noDrift) => {
    const a2 = across * across, k = along * along - a2;
    cov6[n * 6] = a2 + k * u[0] * u[0]; cov6[n * 6 + 1] = k * u[0] * u[1]; cov6[n * 6 + 2] = k * u[0] * u[2];
    cov6[n * 6 + 3] = a2 + k * u[1] * u[1]; cov6[n * 6 + 4] = k * u[1] * u[2]; cov6[n * 6 + 5] = a2 + k * u[2] * u[2];
    for (let c = 0; c < 3; c++) {
      xyz[n * 3 + c] = p[c];
      dc[n * 3 + c] = (color[c] - 0.5) / SH_C0;
      drift[n * 3 + c] = velocity[c];
    }
    covT[n] = sigmaT * sigmaT;
    tMean[n] = mean;
    opacity[n] = Math.log(alpha / (1 - alpha));
    levels[n++] = level;
    rows += prefix[level];
    return rows - prefix[level];
  };
  // Angular lobe brightening the viewing direction that mirrors the light off normal u.
  const gloss = (row, level, u, gain) => {
    const facing = 2 * (LIGHT[0] * u[0] + LIGHT[1] * u[1] + LIGHT[2] * u[2]);
    angularBasis(LIGHT[0] - facing * u[0], LIGHT[1] - facing * u[1], LIGHT[2] - facing * u[2], lobe);
    for (let r = 0; r < prefix[Math.min(level, 3)]; r++) {
      for (let c = 0; c < 3; c++) sh[(row + r) * 3 + c] = gain * lobe[r + 1];
    }
  };

  const up = [0, 0, 1];
  for (let i = 0; i < DEMO.tiles; i++) {
    const radius = 3.1 * Math.sqrt((i + 0.5) / DEMO.tiles), angle = i * 2.399963;
    const ring = Math.floor(radius / 0.31), sector = Math.floor((angle % 6.283185) / 0.392699);
    const tone = (ring + sector) % 2 ? 0.115 : 0.2;
    const level = radius < 1.7 && (ring + sector) % 2 === 0 ? 2 : 0;
    const row = add([radius * Math.cos(angle), radius * Math.sin(angle), -1.25], up, 0.034, 0.004,
      [tone * 0.82, tone, tone * 1.22], 0.96, level, 0.5, 50);
    if (level) gloss(row, level, up, 0.12);
  }

  // (2, 3) torus knot; the frame around the tube comes from the tangent and the vertical.
  const knotAt = (a) => {
    const r = 0.92 + 0.36 * Math.cos(3 * a);
    return [r * Math.cos(2 * a), r * Math.sin(2 * a), 0.52 * Math.sin(3 * a)];
  };
  const step = 1e-3, p = [0, 0, 0], u = [0, 0, 0];
  for (let i = 0; i < DEMO.knot; i++) {
    const s = (i + random()) / DEMO.knot, a = 2 * Math.PI * s, b = 2 * Math.PI * random();
    const c0 = knotAt(a), c1 = knotAt(a + step);
    const tx = c1[0] - c0[0], ty = c1[1] - c0[1], tz = c1[2] - c0[2], tn = 1 / Math.hypot(tx, ty, tz);
    const h = 1 / Math.hypot(tx, ty);
    const sx = ty * h, sy = -tx * h;                                  // horizontal side vector
    const wx = -sy * tz * tn, wy = sx * tz * tn, wz = (sy * tx - sx * ty) * tn;
    const cb = Math.cos(b), sb = Math.sin(b);
    u[0] = cb * sx + sb * wx; u[1] = cb * sy + sb * wy; u[2] = sb * wz;
    for (let c = 0; c < 3; c++) p[c] = c0[c] + 0.2 * u[c];

    // Stripes along the tube pick the level: matte, glossy, then pulsing (T1) and double-rate (T2) seams.
    const stripe = (s * 24 + b / (2 * Math.PI)) % 1;
    const level = stripe < 0.36 ? 0 : stripe < 0.52 ? 1 : stripe < 0.64 ? 2 : stripe < 0.84 ? 3 : stripe < 0.93 ? 4 : 5;
    const hue = 0.5 + 0.5 * Math.cos(2 * a), lit = 0.62 + 0.38 * Math.max(0, u[0] * LIGHT[0] + u[1] * LIGHT[1] + u[2] * LIGHT[2]);
    const color = level > 3 ? [0.55, 0.45, 0.4] : [lit * (0.1 + 0.62 * hue), lit * (0.52 - 0.12 * hue), lit * (0.62 - 0.46 * hue)];
    const row = add(p, u, 0.019, 0.004, color, 0.95, level, level > 3 ? s * 4 % 1 : 0.5, 50);
    if (level) gloss(row, level, u, 0.34);
    for (let k = 1; k <= level - 3; k++) {
      const block = (row + 15 + (k - 1) * 16) * 3;                    // row 0 of T_k: the angular mean
      const gain = (k === 1 ? 0.62 : 0.5) / SH_C0;
      sh[block] = gain * (0.95 - 0.5 * hue); sh[block + 1] = gain * 0.55; sh[block + 2] = gain * (0.15 + 0.8 * hue);
    }
  }

  // Closed Lissajous paths of period 1. Each splat lives for a few frames and drifts along the tangent.
  for (let ribbon = 0; ribbon < DEMO.ribbons; ribbon++) {
    const phase = ribbon / DEMO.ribbons * 2 * Math.PI, tilt = 0.35 + 0.16 * ribbon;
    const pathAt = (t) => {
      const w = 2 * Math.PI * t + phase, r = 1.75 + 0.22 * Math.cos(3 * w + phase);
      return [r * Math.cos(w), r * Math.sin(w), 0.95 * tilt * Math.sin(2 * w + phase)];
    };
    for (let i = 0; i < DEMO.ribbonSplats; i++) {
      const mean = (i + random()) / DEMO.ribbonSplats;
      const lag = random() ** 2 * 0.16;                               // position along the tail behind the head
      const at = pathAt(mean - lag), next = pathAt(mean - lag + step);
      const velocity = [0, 1, 2].map((c) => (next[c] - at[c]) / step);
      const speed = Math.hypot(...velocity), taper = 1 - lag / 0.17;
      const center = at.map((v) => v + (random() - 0.5) * 0.11 * taper);
      const glow = 0.45 + 0.75 * taper;
      const level = i % 4 === 0 ? 2 : i % 3 === 0 ? 1 : 0;
      const sigmaT = 0.006 + 0.012 * random();
      // Splats near t = 0 or 1 get a twin one period away, which closes the loop.
      for (const shift of mean < 0.05 ? [0, 1] : mean > 0.95 ? [0, -1] : [0]) {
        const row = add(center, velocity.map((v) => v / speed), 0.011 + 0.016 * taper, 0.05 + 0.03 * taper,
          RIBBON_COLORS[ribbon].map((v) => v * glow), 0.35 + 0.5 * taper, level, mean + shift, sigmaT, velocity);
        if (level) gloss(row, level, up, 0.18);
      }
    }
  }

  for (let i = 0; i < DEMO.sparks; i++) {                             // ballistic fountain through the knot
    const birth = random() * 1.1 - 0.15, age = 0.02 + 0.2 * random();
    const angle = 2 * Math.PI * random(), out = 1.2 + 2.6 * random(), lift = 9.5 + 3 * random(), gravity = 52;
    const velocity = [out * Math.cos(angle), out * Math.sin(angle), lift - gravity * age];
    const speed = Math.hypot(...velocity), heat = 1 - age / 0.24;
    add([velocity[0] * age, velocity[1] * age, -1.2 + lift * age - 0.5 * gravity * age * age], velocity.map((v) => v / speed),
      0.0065, 0.03, [1, 0.42 + 0.5 * heat, 0.12 + 0.6 * heat * heat], 0.4 + 0.5 * heat, 0, birth + age, 0.008 + 0.01 * random(), velocity);
  }

  const raw = {
    count: n, chain: BAND_CHAIN_4D, levels: levels.subarray(0, n), sh: sh.subarray(0, rows * 3),
    xyz: xyz.subarray(0, n * 3), dc: dc.subarray(0, n * 3), opacity: opacity.subarray(0, n), tMean: tMean.subarray(0, n),
    baked: { cov6: cov6.subarray(0, n * 6), drift: drift.subarray(0, n * 3), covT: covT.subarray(0, n) },
  };
  return { model: buildModel(raw), cameras: demoRig(), frames: DEMO.frames };
}

/** Thirteen cameras on two arcs around the demo scene, looking at its centre. */
function demoRig() {
  const width = 1280, height = 720, fovY = 0.72;
  return Array.from({ length: 13 }, (_, k) => {
    const lower = k < 7;
    const azimuth = lower ? (k - 3) * 0.36 : (k - 9.5) * 0.36, radius = lower ? 5.4 : 5.1, elevation = lower ? 0.24 : 0.52;
    const f = [-Math.cos(elevation) * Math.cos(azimuth), -Math.cos(elevation) * Math.sin(azimuth), -Math.sin(elevation)];
    const h = Math.hypot(f[0], f[1]);
    const r = [f[1] / h, -f[0] / h, 0];
    const d = [f[1] * r[2] - f[2] * r[1], f[2] * r[0] - f[0] * r[2], f[0] * r[1] - f[1] * r[0]];
    return {
      name: `cam${String(k).padStart(2, '0')}`, width, height, fovY, isTest: k === 0,
      eye: f.map((v, c) => -v * radius - (c === 2 ? 0.12 : 0)),
      rotation: [r[0], d[0], f[0], r[1], d[1], f[1], r[2], d[2], f[2]],
    };
  });
}
