// Temporal culling and back-to-front depth sort, off the main thread.
//
//   in   { model: { xyz, drift, covT, tMean, levels } }                      replaces the scene
//        { t, eye, forward, levelMask, recycled }                            requests one order
//   out  { order, drawn, alive, near, far, ms }   `order` holds `drawn` indices, farthest first

import { ALIVE_K, NEAR_Z } from './fourd-math.js';

const BUCKETS = 65536;
const counts = new Uint32Array(BUCKETS);
const depthOf = new Float32Array(1), bitsOf = new Int32Array(depthOf.buffer);
let model, index, depth, depthBits, keys;

function setModel(next) {
  model = next;
  const n = model.levels.length;
  index = new Uint32Array(n);
  depth = new Float32Array(n);
  depthBits = new Int32Array(depth.buffer);
  keys = new Uint16Array(n);
}

function sort({ t, eye, forward, levelMask, recycled }) {
  const started = performance.now();
  const { xyz, drift, covT, tMean, levels } = model;
  const [fx, fy, fz] = forward;
  const eyeDepth = eye[0] * fx + eye[1] * fy + eye[2] * fz;
  let alive = 0, drawn = 0;
  for (let i = 0; i < levels.length; i++) {
    if (!(levelMask >> levels[i] & 1)) continue;
    const dt = t - tMean[i];
    if (dt * dt >= ALIVE_K * covT[i]) continue;
    alive++;
    const z = (xyz[i * 3] + drift[i * 3] * dt) * fx + (xyz[i * 3 + 1] + drift[i * 3 + 1] * dt) * fy
      + (xyz[i * 3 + 2] + drift[i * 3 + 2] * dt) * fz - eyeDepth;
    if (z <= NEAR_Z) continue;
    index[drawn] = i;
    depth[drawn++] = z;
  }

  // Positive floats order like their bit patterns, which are piecewise linear in log2(z). Bucketing the
  // bits gives every depth the same relative precision, so a distant background cannot crowd the subject.
  let low = 0x7fffffff, high = 0;
  for (let k = 0; k < drawn; k++) {
    const bits = depthBits[k];
    if (bits < low) low = bits;
    if (bits > high) high = bits;
  }
  const toBucket = (BUCKETS - 1) / Math.max(1, high - low);
  counts.fill(0);
  for (let k = 0; k < drawn; k++) {
    keys[k] = (high - depthBits[k]) * toBucket;
    counts[keys[k]]++;
  }

  const depthAtRank = (rank) => {
    let bucket = 0;
    for (let seen = counts[0]; seen <= rank && bucket < BUCKETS - 1; seen += counts[++bucket]);
    bitsOf[0] = high - bucket / toBucket;
    return depthOf[0];
  };
  const far = drawn ? depthAtRank(drawn * 0.02) : 1, near = drawn ? depthAtRank(drawn * 0.98) : NEAR_Z;

  for (let bucket = 0, offset = 0; bucket < BUCKETS; bucket++) {
    const size = counts[bucket];
    counts[bucket] = offset;
    offset += size;
  }
  const order = recycled?.length >= drawn ? recycled : new Uint32Array(levels.length);
  for (let k = 0; k < drawn; k++) order[counts[keys[k]]++] = index[k];
  postMessage({ order, drawn, alive, near, far, ms: performance.now() - started }, [order.buffer]);
}

onmessage = ({ data }) => (data.model ? setModel(data.model) : sort(data));
