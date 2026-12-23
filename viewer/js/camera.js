// Camera: orbit / pan / zoom / fly controller, eased flights, the 4D keyframe path, automatic framing
// and canvas capture.
//
// Poses use the COLMAP convention: the rotation's columns are right (+x), down (+y) and forward (+z).
// A pose is { eye, q, fovY, distance, aspect }; q = [x, y, z, w] and the orbit pivot is eye + distance * forward.
// `aspect` is the width / height of the rig sensor the pose sees through, Infinity for a free camera.

import { eigenSymmetric3 } from './fourd-math.js';

const add = (a, b, k = 1) => [a[0] + b[0] * k, a[1] + b[1] * k, a[2] + b[2] * k];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const normalize = (v) => v.map((x) => x / Math.hypot(...v));
const lerp = (a, b, s) => a + (b - a) * s;

// ---------------------------------------------------------------- quaternions

const quatMultiply = ([ax, ay, az, aw], [bx, by, bz, bw]) => [
  aw * bx + ax * bw + ay * bz - az * by,
  aw * by - ax * bz + ay * bw + az * bx,
  aw * bz + ax * by - ay * bx + az * bw,
  aw * bw - ax * bx - ay * by - az * bz,
];

const quatAround = (axis, angle) => [...axis.map((v) => v * Math.sin(angle / 2)), Math.cos(angle / 2)];

/** Unit quaternion -> row-major rotation matrix. */
function quatToMatrix([x, y, z, w]) {
  return [
    1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
    2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
    2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
  ];
}

function matrixToQuat([m00, m01, m02, m10, m11, m12, m20, m21, m22]) {
  const q = m22 < 0
    ? (m00 > m11 ? [1 + m00 - m11 - m22, m01 + m10, m20 + m02, m21 - m12] : [m01 + m10, 1 - m00 + m11 - m22, m12 + m21, m02 - m20])
    : (m00 < -m11 ? [m20 + m02, m12 + m21, 1 - m00 - m11 + m22, m10 - m01] : [m21 - m12, m02 - m20, m10 - m01, 1 + m00 + m11 + m22]);
  return normalize(q);
}

function slerp(a, b, s) {
  let cos = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
  const sign = cos < 0 ? -1 : 1;
  cos = Math.min(1, cos * sign);
  const angle = Math.acos(cos);
  const [ka, kb] = angle < 1e-4 ? [1 - s, s] : [Math.sin((1 - s) * angle) / Math.sin(angle), Math.sin(s * angle) / Math.sin(angle)];
  return normalize(a.map((v, k) => ka * v + sign * kb * b[k]));
}

/** Orientation looking along `forward` with `up` pointing up on screen. */
function lookRotation(forward, up) {
  const f = normalize(forward);
  const r = normalize(cross(f, up)), d = cross(f, r);
  return matrixToQuat([r[0], d[0], f[0], r[1], d[1], f[1], r[2], d[2], f[2]]);
}

// ---------------------------------------------------------------- controller

const FLY_KEYS = {
  KeyW: [0, 0, 1], KeyS: [0, 0, -1], KeyA: [-1, 0, 0], KeyD: [1, 0, 0], KeyQ: [0, 1, 0], KeyE: [0, -1, 0],
};
const ORBIT_SPEED = 0.0055;       // radians per CSS pixel
const ZOOM_SPEED = 0.0011;        // log distance per wheel pixel
const SMOOTHING = 20;             // 1/s: how fast queued input is applied
const FLIGHT_MS = 750;
const POLE_LIMIT = 0.996;         // |forward . up| at which orbit pitch stops
const TAP_SLOP = 4;               // CSS pixels a click may wander

export class CameraController {
  pose = { eye: [0, 0, 0], q: [0, 0, 0, 1], fovY: 0.8, distance: 1, aspect: Infinity };
  up = [0, 0, 1];
  sceneRadius = 1;

  #pending = { yaw: 0, pitch: 0, panX: 0, panY: 0, zoom: 0 };
  #velocity = [0, 0, 0];
  #keys = new Set();
  #pointers = new Map();
  #flight = null;

  /** Callbacks: wake() asks for a frame, moved() reports user input, tap(x, y, event) and focus(x, y). */
  constructor(element, { wake, moved, tap, focus }) {
    this.element = element;
    this.wake = wake;
    this.moved = moved;
    element.addEventListener('contextmenu', (event) => event.preventDefault());
    element.addEventListener('pointerdown', (event) => {
      element.setPointerCapture(event.pointerId);
      const pan = event.button === 1 || event.button === 2 || event.shiftKey;
      this.#pointers.set(event.pointerId, { x: event.offsetX, y: event.offsetY, pan, travel: 0 });
      if (event.button === 1) event.preventDefault();
    });
    element.addEventListener('pointermove', (event) => this.#drag(event));
    element.addEventListener('pointerup', (event) => {
      const pointer = this.#pointers.get(event.pointerId);
      this.#pointers.delete(event.pointerId);
      if (pointer && pointer.travel <= TAP_SLOP && event.button === 0) tap?.(event.offsetX, event.offsetY, event);
    });
    element.addEventListener('pointercancel', (event) => this.#pointers.delete(event.pointerId));
    element.addEventListener('dblclick', (event) => focus?.(event.offsetX, event.offsetY));
    element.addEventListener('wheel', (event) => {
      event.preventDefault();
      this.#input({ zoom: event.deltaY * [1, 16, 400][event.deltaMode] * ZOOM_SPEED });
    }, { passive: false });
    window.addEventListener('blur', () => this.#keys.clear());
  }

  #drag(event) {
    const pointer = this.#pointers.get(event.pointerId);
    if (!pointer) return;
    const dx = event.offsetX - pointer.x, dy = event.offsetY - pointer.y;
    pointer.travel += Math.hypot(dx, dy);
    if (this.#pointers.size === 2) {                         // two fingers: pinch to zoom, drag to pan
      const other = [...this.#pointers].find(([id]) => id !== event.pointerId)[1];
      const before = Math.hypot(pointer.x - other.x, pointer.y - other.y);
      const after = Math.hypot(event.offsetX - other.x, event.offsetY - other.y);
      this.#input({ panX: dx / 2, panY: dy / 2, zoom: Math.log(Math.max(before, 1) / Math.max(after, 1)) });
    } else if (pointer.travel > TAP_SLOP) {
      this.#input(pointer.pan ? { panX: dx, panY: dy } : { yaw: -dx * ORBIT_SPEED, pitch: -dy * ORBIT_SPEED });
    }
    pointer.x = event.offsetX;
    pointer.y = event.offsetY;
  }

  #input(deltas) {
    this.#flight = null;
    if (this.pose.aspect < Infinity) {                       // leave the rig sensor at the field of view now on screen
      const { clientWidth, clientHeight } = this.element;
      const { focal } = this.view(clientWidth, clientHeight);
      this.pose = { ...this.pose, fovY: 2 * Math.atan(clientHeight / (2 * focal)), aspect: Infinity };
    }
    for (const [name, delta] of Object.entries(deltas)) this.#pending[name] += delta;
    this.moved();
    this.wake();
  }

  /** Fly-mode keys. Returns true when the event was one of them. */
  key(event, down) {
    if (event.code === 'ShiftLeft' || event.code === 'ShiftRight') this.fast = down;
    if (!FLY_KEYS[event.code]) return false;
    if (down) {
      this.#keys.add(event.code);
      this.#input({});
    } else {
      this.#keys.delete(event.code);
    }
    return true;
  }

  get rotation() {
    return quatToMatrix(this.pose.q);
  }

  get forward() {
    const R = this.rotation;
    return [R[2], R[5], R[8]];
  }

  get pivot() {
    return add(this.pose.eye, this.forward, this.pose.distance);
  }

  /** Pinhole view for a width x height target. One wider than the rig sensor crops it, never looks past its frustum. */
  view(width, height) {
    const R = this.rotation;
    return {
      eye: this.pose.eye, w2c: [R[0], R[3], R[6], R[1], R[4], R[7], R[2], R[5], R[8]],
      focal: Math.max(height, width / this.pose.aspect) / (2 * Math.tan(this.pose.fovY / 2)), width, height,
    };
  }

  /** Applies queued input and flights for `dt` seconds. Returns true while the camera is moving. */
  update(dt, now) {
    if (this.#flight) return this.#advanceFlight(now);
    const applied = 1 - Math.exp(-SMOOTHING * dt);
    const step = {};
    let remaining = 0;
    for (const name in this.#pending) {
      step[name] = this.#pending[name] * applied;
      this.#pending[name] -= step[name];
      remaining += Math.abs(this.#pending[name]) * (name.startsWith('pan') ? ORBIT_SPEED : 1);
    }
    if (remaining < 1e-5) for (const name in this.#pending) this.#pending[name] = 0;

    const R = this.rotation, column = (c) => [R[c], R[c + 3], R[c + 6]];
    if (step.panX || step.panY) {
      const worldPerPixel = 2 * Math.tan(this.pose.fovY / 2) * this.pose.distance / this.element.clientHeight;
      this.pose.eye = add(add(this.pose.eye, column(0), -step.panX * worldPerPixel), column(1), -step.panY * worldPerPixel);
    }
    if (step.yaw || step.pitch || step.zoom) this.#orbit(step.yaw, step.pitch, step.zoom);

    const speed = this.sceneRadius * (this.fast ? 2.4 : 0.6);
    const target = [0, 0, 0];
    for (const code of this.#keys) {
      const [x, y, z] = FLY_KEYS[code];
      for (let r = 0; r < 3; r++) target[r] += speed * (R[r * 3] * x + R[r * 3 + 1] * y + R[r * 3 + 2] * z);
    }
    this.#velocity = this.#velocity.map((v, r) => lerp(v, target[r], 1 - Math.exp(-10 * dt)));
    if (Math.hypot(...this.#velocity) < speed * 1e-3) this.#velocity = [0, 0, 0];
    this.pose.eye = add(this.pose.eye, this.#velocity, dt);
    return remaining >= 1e-5 || this.#keys.size > 0 || this.#velocity.some(Boolean);
  }

  #orbit(yaw, pitch, zoom) {
    const pivot = this.pivot;
    let q = quatMultiply(quatAround(this.up, yaw), this.pose.q);
    const pitched = quatMultiply(q, quatAround([1, 0, 0], pitch));
    const lean = (candidate) => {
      const R = quatToMatrix(candidate);
      return Math.abs(dot([R[2], R[5], R[8]], this.up));
    };
    if (lean(pitched) < POLE_LIMIT || lean(pitched) < lean(q)) q = pitched;
    this.pose.q = normalize(q);
    this.pose.distance = Math.max(this.pose.distance * Math.exp(zoom), this.sceneRadius * 1e-3);
    this.pose.eye = add(pivot, this.forward, -this.pose.distance);
  }

  #advanceFlight(now) {
    const { from, to, started, pivot } = this.#flight;
    const s = Math.min(1, (now - started) / FLIGHT_MS);
    const eased = s < 0.5 ? 4 * s ** 3 : 1 - (2 - 2 * s) ** 3 / 2;
    this.pose = {
      eye: from.eye.map((v, c) => lerp(v, to.eye[c], eased)), q: slerp(from.q, to.q, eased),
      fovY: lerp(from.fovY, to.fovY, eased), distance: lerp(from.distance, to.distance, eased),
      aspect: 1 / lerp(1 / from.aspect, 1 / to.aspect, eased),
    };
    if (pivot) this.pose.eye = add(pivot, this.forward, -this.pose.distance);
    if (s < 1) return true;
    this.#flight.landed?.();
    this.#flight = null;
    return true;
  }

  /** Jumps to `pose` and drops any motion in progress. */
  snapTo(pose) {
    this.#flight = null;
    for (const name in this.#pending) this.#pending[name] = 0;
    this.pose = { ...this.pose, aspect: Infinity, ...pose };
    this.wake();
  }

  /** Cubic-ease flight. With `pivot`, the camera swings around that point instead of moving straight. */
  flyTo(pose, { pivot, landed } = {}) {
    this.snapTo(this.pose);
    this.#flight = { from: this.pose, to: { ...this.pose, aspect: Infinity, ...pose }, started: performance.now(), pivot, landed };
  }

  /** Moves the orbit pivot to a world point, keeping the viewing direction. */
  focusOn(point) {
    const distance = Math.max(dot(add(point, this.pose.eye, -1), this.forward), this.sceneRadius * 1e-3);
    this.flyTo({ eye: add(point, this.forward, -distance), distance });
  }

  /** Swings around the pivot to look from the world direction `axis`. */
  viewFrom(axis) {
    const forward = axis.map((v) => -v);
    const R = this.rotation;
    // Looking straight along the up axis leaves the roll open; keep the current heading.
    const vertical = Math.abs(dot(forward, this.up)) > POLE_LIMIT;
    const heading = dot(forward, this.up) > 0 ? -1 : 1;
    const up = vertical ? [R[2], R[5], R[8]].map((v) => v * heading) : this.up;
    const degenerate = Math.hypot(...cross(forward, up)) < 1e-3;
    this.flyTo({ q: lookRotation(forward, degenerate ? [-R[1], -R[4], -R[7]] : up) }, { pivot: this.pivot });
  }
}

/** Pose of a cameras.json entry, with the orbit pivot at the depth of `target`. */
export function rigPose({ eye, rotation, fovY, width, height }, target) {
  const depth = dot(add(target, eye, -1), [rotation[2], rotation[5], rotation[8]]);
  return {
    eye, q: matrixToQuat(rotation), fovY, aspect: width / height || Infinity,
    distance: Math.max(depth, 0.1 * Math.hypot(...add(target, eye, -1))),
  };
}

// ---------------------------------------------------------------- keyframe path

/** Camera keyframes over playback time: Catmull-Rom position, SLERP rotation, at most one key per time. */
export class CameraPath {
  keys = [];

  add(t, pose) {
    this.remove(t);
    this.keys.push({ ...pose, t });
    this.keys.sort((a, b) => a.t - b.t);
  }

  remove(t) {
    this.keys = this.keys.filter((key) => Math.abs(key.t - t) > 1e-6);
  }

  /** Pose at time t; holds the first and last keys outside their range. */
  at(t) {
    const { keys } = this;
    const last = keys.length - 1;
    if (t <= keys[0].t) return keys[0];
    if (t >= keys[last].t) return keys[last];
    const k = keys.findIndex((key) => key.t > t) - 1;
    const a = keys[k], b = keys[k + 1];
    const span = b.t - a.t, s = (t - a.t) / span;
    const before = keys[Math.max(0, k - 1)], after = keys[Math.min(last, k + 2)];
    // Hermite form of a Catmull-Rom segment whose knots are the key times.
    const spline = (get) => {
      const slopeA = (get(b) - get(before)) / (b.t - before.t) * span, slopeB = (get(after) - get(a)) / (after.t - a.t) * span;
      const s2 = s * s, s3 = s2 * s;
      return (2 * s3 - 3 * s2 + 1) * get(a) + (s3 - 2 * s2 + s) * slopeA + (3 * s2 - 2 * s3) * get(b) + (s3 - s2) * slopeB;
    };
    return {
      eye: [0, 1, 2].map((c) => spline((key) => key.eye[c])), q: slerp(a.q, b.q, s),
      fovY: lerp(a.fovY, b.fovY, s), distance: lerp(a.distance, b.distance, s),
      aspect: 1 / lerp(1 / a.aspect, 1 / b.aspect, s),
    };
  }
}

// ---------------------------------------------------------------- framing

const FRAMING_SAMPLES = 20000;

/** Median centre, radius and covariance of the central 90% of the visible Gaussians. */
export function sceneBounds({ count, xyz, alpha0 }) {
  const stride = Math.max(1, Math.floor(count / FRAMING_SAMPLES));
  const picked = [];
  for (let i = 0; i < count; i += stride) if (alpha0[i] > 0.1) picked.push(i);
  if (!picked.length) for (let i = 0; i < count; i += stride) picked.push(i);
  const quantiles = [0, 1, 2].map((c) => {
    const sorted = Float32Array.from(picked, (i) => xyz[i * 3 + c]).sort();
    return [0.05, 0.5, 0.95].map((p) => sorted[Math.floor(p * (sorted.length - 1))]);
  });
  const center = quantiles.map(([, median]) => median);
  const inside = picked.filter((i) => quantiles.every(([low, , high], c) => xyz[i * 3 + c] >= low && xyz[i * 3 + c] <= high));
  const covariance = [[0, 0], [0, 1], [0, 2], [1, 1], [1, 2], [2, 2]].map(([a, b]) => inside.reduce(
    (sum, i) => sum + (xyz[i * 3 + a] - center[a]) * (xyz[i * 3 + b] - center[b]), 0) / Math.max(1, inside.length));
  const radius = Math.max(1e-3, Math.hypot(...quantiles.map(([low, , high]) => (high - low) / 2)));
  return { center, radius, covariance };
}

/** Height below which only `fraction` of the visible Gaussians lie, along `up`. */
export function groundHeight({ count, xyz, alpha0 }, up, fraction = 0.03) {
  const stride = Math.max(1, Math.floor(count / FRAMING_SAMPLES));
  const heights = [];
  for (let i = 0; i < count; i += stride) {
    if (alpha0[i] > 0.1) heights.push(xyz[i * 3] * up[0] + xyz[i * 3 + 1] * up[1] + xyz[i * 3 + 2] * up[2]);
  }
  return Float32Array.from(heights).sort()[Math.floor(fraction * heights.length)] ?? 0;
}

/** World up of a camera rig: the mean direction of "up" on its images. */
export function rigUp(cameras) {
  return normalize(cameras.reduce((sum, { rotation: R }) => add(sum, [R[1], R[4], R[7]], -1), [0, 0, 0]));
}

/** Up axis for a scene without cameras: its thinnest principal axis, on the side COLMAP scenes call up (-y). */
export function guessUp({ covariance }) {
  const { vector } = eigenSymmetric3(covariance)[2];
  const side = Math.abs(vector[1]) > 0.3 ? -vector[1] : vector[2];
  return side < 0 ? vector.map((v) => -v) : vector;
}

/** Upright three-quarter view that fits the central 90% of the scene, looking across its widest side. */
export function framingPose({ center, radius, covariance }, up, fovY = 0.8) {
  const wide = eigenSymmetric3(covariance).map(({ vector }) => vector).find((v) => Math.abs(dot(v, up)) < 0.7);
  const side = normalize(add(wide, up, -dot(wide, up)));
  const elevation = 0.3, distance = 0.8 * radius / Math.sin(fovY / 2);
  const forward = add(cross(up, side).map((v) => v * Math.cos(elevation)), up, -Math.sin(elevation));
  return { eye: add(center, forward, -distance), q: lookRotation(forward, up), fovY, distance };
}

// ---------------------------------------------------------------- capture

export function download(blob, name) {
  const link = document.createElement('a');
  link.href = URL.createObjectURL(blob);
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 10000);
}

/** Saves the canvas as PNG. Call it in the same task as the draw: the buffer is cleared afterwards. */
export function savePng(canvas, name) {
  return new Promise((resolve) => canvas.toBlob((blob) => {
    download(blob, name);
    resolve();
  }));
}

/** Records the canvas to WebM until stop(); resolves `finished` with the encoded Blob. */
export function recordWebm(canvas) {
  const mimeType = ['video/webm;codecs=vp9', 'video/webm;codecs=vp8', 'video/webm'].find((type) => window.MediaRecorder?.isTypeSupported(type));
  if (!mimeType) throw new Error('This browser cannot record WebM video');
  const recorder = new MediaRecorder(canvas.captureStream(60), { mimeType, videoBitsPerSecond: 24e6 });
  const chunks = [];
  recorder.ondataavailable = ({ data }) => chunks.push(data);
  const finished = new Promise((resolve) => {
    recorder.onstop = () => resolve(new Blob(chunks, { type: 'video/webm' }));
  });
  recorder.start(1000);
  return { stop() { if (recorder.state !== 'inactive') recorder.stop(); }, finished };
}
