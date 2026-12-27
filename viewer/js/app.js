// Flash4DGS 4D studio: state, scene input, the frame loop and the interface around the viewport.

import { aliveCurve, eigenSymmetric3, pickSplat, sliceAt } from './fourd-math.js';
import { fetchBytes, loadLocal, loadNpz, loadPly, loadSplat, parseCameras, parseLevels, pickFiles, trainingFocal } from './loaders.js';
import { LEVEL_COLORS, MODES, RAMP, Renderer, SUPPORT_RANGE, Segments, parseColor } from './renderer.js';
import {
  CameraController, CameraPath, download, framingPose, groundHeight, guessUp, recordWebm, rigPose, rigUp, savePng, sceneBounds,
} from './camera.js';
import { AxisGizmo } from './gizmo.js';
import { Timeline } from './timeline.js';
import { CapacityPanel, levelName, showGaussian } from './inspector.js';

const HUB = 'https://huggingface.co/laputazz/Flash4DGS/resolve/main';
// Checkpoints on the Hub: variant -> { label, prefix, datasets: { folder -> { title, iteration, scenes: { name: bytes } } } }.
const VARIANTS = {
  flash4dgs: {
    label: 'Flash4DGS', prefix: '',
    datasets: {
      n3dv: {
        title: 'Neural 3D Video', iteration: 7000,
        scenes: { sear_steak: 48995166, flame_steak: 59846181, cook_spinach: 69499251, cut_roasted_beef: 72041427, coffee_martini: 86792688, flame_salmon: 88611525 },
      },
      meetroom: { title: 'Meet Room', iteration: 7000, scenes: { trimming: 36113391, vrheadset: 36351015, discussion: 66619713 } },
      technicolor: {
        title: 'Technicolor', iteration: 20000,
        scenes: { Fabien: 93652785, Painter: 123374238, Train: 185484876, Theater: 187914738, Birthday: 463255668 },
      },
      vru: { title: 'VRU Basketball', iteration: 7000, scenes: { gz: 87444867, dg: 88093533 } },
    },
  },
  uniform: {
    label: 'Uniform 4DSH', prefix: 'uniform/',
    datasets: {
      n3dv: {
        title: 'Neural 3D Video', iteration: 7000,
        scenes: { sear_steak: 291499485, flame_steak: 314963940, cook_spinach: 339302370, cut_roasted_beef: 347121060, coffee_martini: 366380115, flame_salmon: 384250485 },
      },
      meetroom: { title: 'Meet Room', iteration: 7000, scenes: { vrheadset: 191552865, trimming: 203368620, discussion: 360894390 } },
      technicolor: {
        title: 'Technicolor', iteration: 15000,
        scenes: { Fabien: 262117800, Painter: 343100130, Birthday: 445446795, Theater: 462765690, Train: 482756175 },
      },
      vru: { title: 'VRU Basketball', iteration: 10000, scenes: { dg: 536398245, gz: 567189255 } },
    },
  },
};

const MODE_LABELS = {
  rgb: 'RGB', levels: 'Band level', residual: 'Non-DC', velocity: 'Drift', support: 'Lifespan', rings: 'Ellipsoids', depth: 'Depth',
};
const REFERENCES = {
  'rgb:0': 'DC only (L0)', 'rgb:1': 'Capped at L1', 'rgb:2': 'Capped at L2', 'rgb:3': 'Capped at L3', 'rgb:4': 'Capped at L4', 'rgb:5': 'Full 4DSH',
  levels: 'Band level heatmap', residual: 'Non-DC contribution', velocity: 'Drift speed', support: 'Lifespan', rings: 'Ellipsoids', depth: 'Depth',
};
const DISPLAY_DEFAULTS = { scale: 1, opacityGain: 1, opacityMin: 0, residualGain: 4 };
const CLIP_FPS = 30;
const DEFAULT_FRAMES = 300;                              // when no cameras.json lists several frames per camera
const CURVE_BINS = 300;
const FULL = { mode: 'rgb', cap: 5 };

const $ = (id) => document.getElementById(id);
const megabytes = (bytes) => (bytes / 2 ** 20).toFixed(1);
const clipFrames = (listed) => (listed > 1 ? listed : DEFAULT_FRAMES);

const state = {
  scene: null,                                   // once open: { name, model, cameras, training, frames, preset, up, radius, center, grid, velocityRange }
  variant: 'flash4dgs',
  time: 0, playing: false, direction: 1, pingpong: false, speed: 1,
  main: { ...FULL }, reference: { mode: 'rgb', cap: 0 }, compare: false, wipe: 0.5,
  levelMask: 63, display: { ...DISPLAY_DEFAULTS }, background: '#f5f5f5',
  layers: { grid: true, frustums: false, path: true, selection: true },
  inspecting: false, selected: null, camera: null, hoveredCamera: null, followPath: false, recording: null,
};
/** The look that the pills, the band slider and the legend edit: the left half while comparing. */
const activeLook = () => (state.compare ? state.reference : state.main);

const canvas = $('canvas');
const renderer = new Renderer(canvas);
const path = new CameraPath();
const camera = new CameraController(canvas, {
  wake,
  moved: releaseCamera,
  tap(x, y, event) {
    if (state.inspecting || event.altKey) select(pickAt(x, y)?.index ?? null);
  },
  focus(x, y) {
    const hit = pickAt(x, y);
    if (hit) focusOn(hit.index);
  },
});
const gizmo = new AxisGizmo($('gizmo'), (axis) => {
  releaseCamera();
  camera.viewFrom(axis);
});
const timeline = new Timeline({ seek, openKey: goToKey, deleteKey(key) { path.remove(key.t); keysChanged(); } });
const capacity = new CapacityPanel({
  setCap(cap) { activeLook().cap = cap; lookChanged(); },
  setMask(mask) { state.levelMask = mask; lookChanged(); updateCurve(); },
});

// ---------------------------------------------------------------- depth order

const sorter = new Worker(new URL('./sort-worker.js', import.meta.url), { type: 'module' });
const sort = { busy: false, sent: '', done: '', recycled: null, waiting: [], alive: 0, ms: 0, depthRange: [1, 2] };

const orderKey = () => [state.scene.id, state.time, state.levelMask, ...camera.pose.eye, ...camera.forward].join();

function requestOrder() {
  if (!state.scene) return;
  const key = orderKey();
  if (sort.busy || key === sort.done) return;
  sort.busy = true;
  sort.sent = key;
  const message = { t: state.time, eye: camera.pose.eye, forward: camera.forward, levelMask: state.levelMask, recycled: sort.recycled };
  sorter.postMessage(message, sort.recycled ? [sort.recycled.buffer] : []);
  sort.recycled = null;
}

sorter.onmessage = ({ data }) => {
  sort.busy = false;
  if (sort.sent.startsWith(`${state.scene.id},`)) {        // otherwise the scene changed underneath the request
    renderer.setOrder(data.order, data.drawn);
    Object.assign(sort, { done: sort.sent, recycled: data.order, alive: data.alive, ms: data.ms, depthRange: [data.near, Math.max(data.far, data.near * 1.01)] });
  }
  wake();
  sort.waiting.splice(0).forEach((resolve) => resolve());
};

/** Resolves once the uploaded order belongs to the current camera, time and level mask. */
async function settled() {
  while (sort.done !== orderKey()) {
    requestOrder();
    await new Promise((resolve) => sort.waiting.push(resolve));
  }
}

// ---------------------------------------------------------------- frame loop

let scheduled = false, lastFrame = 0, frameMs = 0, updateCard = null;

function wake() {
  if (scheduled) return;
  scheduled = true;
  requestAnimationFrame(frame);
}

function frame(now) {
  scheduled = false;
  const dt = lastFrame ? Math.min((now - lastFrame) / 1000, 1) : 0;    // 0 after a pause; capped for a tab that was hidden
  if (dt) frameMs = frameMs ? frameMs * 0.92 + dt * 1000 * 0.08 : dt * 1000;
  lastFrame = now;

  const playing = state.playing && state.scene !== null;
  if (playing) advance(dt);
  if (state.followPath && playing && path.keys.length > 1) camera.snapTo(path.at(state.time));
  const moving = camera.update(dt, now);
  requestOrder();
  draw(state.recording !== null);
  drawInterface(moving || playing);
  if (moving || playing) wake();
  else lastFrame = 0;
}

function advance(dt) {
  const duration = state.scene.frames / CLIP_FPS;
  let t = state.time + state.direction * dt * state.speed / duration;
  if (state.recording && t >= 1) {
    t = 1;
    finishRecording();
  } else if (state.pingpong && (t > 1 || t < 0)) {
    state.direction = t > 1 ? -1 : 1;
    t = t > 1 ? 2 - t : -t;
  } else {
    t -= Math.floor(t);
  }
  state.time = t;
}

/** Renders the viewport: just its background without a scene. `clean` leaves out the studio helpers, for exported images and video. */
function draw(clean) {
  const { scene } = state;
  const ratio = Math.min(window.devicePixelRatio, 2);
  renderer.resize(Math.max(1, Math.round(canvas.clientWidth * ratio)), Math.max(1, Math.round(canvas.clientHeight * ratio)));
  renderer.render({
    view: camera.view(canvas.width, canvas.height),
    time: state.time,
    panes: !scene ? [] : state.compare
      ? [{ ...state.reference, from: 0, to: state.wipe }, { ...FULL, from: state.wipe, to: 1 }]
      : [{ ...state.main, from: 0, to: 1 }],
    display: { ...state.display, velocityRange: scene?.velocityRange, depthRange: sort.depthRange },
    background: parseColor(state.background),
    grid: !clean && state.layers.grid ? scene?.grid : null,
    segments: clean || !scene ? null : helpers(),
    pixelRatio: ratio,
    training: scene?.training,
  });
}

/** Camera frustums, the keyframe path and the selected Gaussian as line segments. */
function helpers() {
  const { scene, layers } = state;
  const segments = new Segments();
  const size = scene.frustumDepth;
  const away = ({ eye }) => Math.hypot(...eye.map((v, c) => v - camera.pose.eye[c])) > size * 1.1;
  const lightBg = parseColor(state.background)[0] > 0.5;
  const hiHex = lightBg ? '#111111' : '#ffffff';
  const hiRgb = lightBg ? [0.07, 0.07, 0.07] : [1, 1, 1];
  scene.cameras.forEach((rig, k) => {                      // the hovered list row shows even with the layer off
    const lit = k === state.hoveredCamera;
    if (!(layers.frustums || lit) || !away(rig)) return;
    segments.frustum(rig, size, parseColor(lit ? hiHex : rig.isTest ? '#d9622b' : '#297d77'), lit ? 1 : 0.78, lit ? 2.5 : 1.25);
  });
  if (layers.path && path.keys.length && !(state.followPath && state.playing)) {
    const amber = parseColor('#d9622b');
    const first = path.keys[0].t, last = path.keys.at(-1).t;
    if (last > first) segments.polyline(Array.from({ length: 129 }, (_, k) => path.at(first + (last - first) * k / 128).eye), amber, 0.9, 2);
    for (const key of path.keys) {
      const [x, y, z] = key.eye, r = size * 0.18;
      if (away(key)) for (const [a, b] of [[[x - r, y, z], [x + r, y, z]], [[x, y - r, z], [x, y + r, z]], [[x, y, z - r], [x, y, z + r]]]) segments.add(a, b, amber, 1, 2);
    }
  }
  if (layers.selection && state.selected !== null) {
    const { model } = scene;
    const i = state.selected;
    const at = (t) => sliceAt(model, i, t);
    const { pos, alive } = at(state.time);
    const axes = eigenSymmetric3(model.cov6.subarray(i * 6, i * 6 + 6))
      .map(({ value, vector }) => vector.map((v) => 2 * state.display.scale * Math.sqrt(Math.max(value, 0)) * v));
    segments.ellipsoid(pos, axes, hiRgb, alive ? 0.95 : 0.35, 1.5);
    if (model.is4D) {                                      // drift over mu +- 2 sigma; brighter inside the clip
      const sigma = Math.sqrt(model.covT[i]), from = model.tMean[i] - 2 * sigma, to = model.tMean[i] + 2 * sigma;
      segments.add(at(from).pos, at(to).pos, parseColor('#d9622b'), 0.35, 1.5);
      if (to > 0 && from < 1) segments.add(at(Math.max(0, from)).pos, at(Math.min(1, to)).pos, parseColor('#d9622b'), 1, 2.5);
    }
  }
  return segments;
}

function drawInterface(running) {
  timeline.draw(state.time);
  gizmo.draw(camera.view(1, 1).w2c);
  updateCard?.(state.time);
  $('hud-fps').textContent = running && frameMs ? `${Math.round(1000 / frameMs)}` : 'idle';
  $('hud-alive').textContent = `${sort.alive.toLocaleString('en-US')} / ${(state.scene?.model.count ?? 0).toLocaleString('en-US')}`;
  $('hud-sort').textContent = `${sort.ms.toFixed(1)} ms`;
  $('hud-size').textContent = `${canvas.width} × ${canvas.height}`;
  if (activeLook().mode === 'depth') drawLegend();
  if (state.recording) $('recording-text').textContent = `${Math.round(state.time * 100)}%`;
}

// ---------------------------------------------------------------- scenes

let sceneCounter = 0, sceneSource = null;                  // the last PLY blob, so a level map can follow it

function openScene({ name, model, cameras = [], training, frames, preset = null, keepView = false, meta = null }) {
  const prev = state.scene;
  const sameScene = keepView || Boolean(preset && prev?.preset && prev.preset.folder === preset.folder && prev.preset.scene === preset.scene);
  const kept = sameScene && prev && {
    camera: state.camera, time: state.time, direction: state.direction, playing: state.playing, keys: path.keys.slice(),
  };

  renderer.setModel(model);
  if (state.recording) finishRecording();
  state.scene = { id: ++sceneCounter, name, model, cameras, training, frames: clipFrames(frames), preset };
  const copy = Object.fromEntries(['xyz', 'drift', 'covT', 'tMean', 'levels'].map((key) => [key, model[key].slice()]));
  sorter.postMessage({ model: copy }, Object.values(copy).map((array) => array.buffer));
  sort.recycled = null;

  const speeds = Float32Array.from({ length: Math.min(model.count, 20000) }, (_, k) => {
    const i = Math.floor(k * model.count / Math.min(model.count, 20000)) * 3;
    return Math.hypot(model.drift[i], model.drift[i + 1], model.drift[i + 2]);
  }).sort();
  state.scene.velocityRange = speeds[Math.floor(speeds.length * 0.98)] || 1;
  state.time = kept ? kept.time : 0;
  state.direction = kept ? kept.direction : 1;
  setPlaying(kept ? kept.playing : model.is4D);
  path.keys = kept ? kept.keys : [];
  keysChanged();
  select(null);

  $('scene-name').textContent = name;
  const variantLabel = preset ? VARIANTS[preset.variant].label : (model.is4D ? '4DSH' : 'static SH');
  $('scene-meta').textContent = meta ?? `${model.count.toLocaleString('en-US')} Gaussians · ${variantLabel}`;
  const swap = $('switch-variant');
  if (preset) {
    const other = preset.variant === 'flash4dgs' ? 'uniform' : 'flash4dgs';
    swap.textContent = `⇄ ${VARIANTS[other].label}`;
    swap.title = `Switch ${preset.scene} to ${VARIANTS[other].label} (keeps camera and time)`;
    swap.hidden = false;
  } else {
    swap.hidden = true;
  }
  $('wipe-after').textContent = preset?.variant === 'uniform' ? 'Full Uniform 4DSH' : 'Full CPS 4DSH';
  markActivePreset();

  timeline.frames = state.scene.frames;
  updateCurve();
  lookChanged();
  arrangeScene(kept);
  if (kept) markCamera(kept.camera !== null && kept.camera < cameras.length ? kept.camera : null);
}

/** Everything that follows from the camera rig and the up axis, then the opening view unless the current one is kept. */
function arrangeScene(keepView = false) {
  const { scene } = state;
  if (!scene) return;
  const { cameras, model } = scene;
  const bounds = sceneBounds(model);
  const choice = $('up-axis').value;
  const up = choice !== 'auto' ? choice.split(',').map(Number) : cameras.length ? rigUp(cameras) : guessUp(bounds);
  scene.bounds = bounds;
  camera.up = up;
  camera.sceneRadius = bounds.radius;

  const nearest = cameras.map((a) => Math.min(...cameras.filter((b) => b !== a).map((b) => Math.hypot(...a.eye.map((v, c) => v - b.eye[c])))));
  const spacing = nearest.sort((a, b) => a - b)[nearest.length >> 1];
  scene.frustumDepth = Number.isFinite(spacing) ? Math.min(spacing * 0.4, bounds.radius * 0.2) : bounds.radius * 0.08;
  // Two axes spanning the ground, aligned with the world axes when `up` is one of them.
  const least = up.map(Math.abs).indexOf(Math.min(...up.map(Math.abs)));
  const seed = [0, 1, 2].map((c) => (c === least ? 1 : 0) - up[least] * up[c]);
  const axisA = seed.map((v) => v / Math.hypot(...seed));
  const axisB = [up[1] * axisA[2] - up[2] * axisA[1], up[2] * axisA[0] - up[0] * axisA[2], up[0] * axisA[1] - up[1] * axisA[0]];
  scene.grid = { up, axisA, axisB, height: groundHeight(model, up), spacing: 10 ** Math.floor(Math.log10(bounds.radius / 2)) };

  $('camera-count').textContent = cameras.length || '';
  $('cameras').replaceChildren(...(cameras.length ? cameras.map(cameraRow) : [emptyNote('Open a cameras.json to list the capture rig.')]));
  state.camera = null;
  if (!keepView) resetView();
}

function cameraRow(rig, k) {
  const row = document.createElement('button');
  row.className = 'camera';
  row.innerHTML = `${rig.isTest ? '<i class="badge" title="Held-out test view">TEST</i>' : ''}<span></span>`;
  row.lastChild.textContent = `${rig.width}×${rig.height}`;
  row.prepend(rig.name);
  row.addEventListener('click', () => {
    setFollow(false);
    camera.flyTo(rigPose(rig, state.scene.bounds.center), { landed: settlePivot });
    markCamera(k);
  });
  row.addEventListener('pointerenter', () => { state.hoveredCamera = k; wake(); });
  row.addEventListener('pointerleave', () => { state.hoveredCamera = null; wake(); });
  return row;
}

function emptyNote(text) {
  const note = document.createElement('p');
  note.className = 'empty';
  note.textContent = text;
  return note;
}

/** The user takes the camera: it leaves the rig view and the keyframe path being played. */
function releaseCamera() {
  if (state.playing && state.followPath) setFollow(false);
  markCamera(null);
}

function markCamera(index) {
  if (state.camera === index) return;
  state.camera = index;
  [...$('cameras').children].forEach((row, k) => row.setAttribute('aria-current', k === index));
}

/** The first held-out rig camera, or an upright framing of the scene when it has no cameras. */
function resetView() {
  if (!state.scene) return;
  const { cameras, bounds } = state.scene;
  setFollow(false);
  if (cameras.length) {
    const index = Math.max(0, cameras.findIndex((rig) => rig.isTest));
    camera.snapTo(rigPose(cameras[index], bounds.center));
    settlePivot();
    markCamera(index);
  } else {
    camera.snapTo(framingPose(bounds, camera.up));
  }
}

/** Puts the orbit pivot on the surface at the centre of the view. */
function settlePivot() {
  const hit = pickAt(canvas.clientWidth / 2, canvas.clientHeight / 2);
  if (hit) camera.pose = { ...camera.pose, distance: hit.depth };
}

function focusOn(index) {
  releaseCamera();
  camera.focusOn(sliceAt(state.scene.model, index, state.time).pos);
}

function pickAt(x, y) {
  if (!state.scene) return null;
  const { scale, opacityGain, opacityMin } = state.display;
  const view = camera.view(canvas.clientWidth, canvas.clientHeight);
  return pickSplat(state.scene.model, view, x, y, state.time, { levelMask: state.levelMask, scale, opacityGain, opacityMin });
}

function updateCurve() {
  if (state.scene) timeline.setCurve(aliveCurve(state.scene.model, CURVE_BINS, state.levelMask));
}

// ---------------------------------------------------------------- scene input

let loading = null;                                        // AbortController of the download in progress

/** Runs one load with the progress card, cancellation and error reporting around it. */
async function withProgress(name, load, label = name) {
  loading?.abort();
  const controller = loading = new AbortController();
  const samples = [];                                      // recent [time, bytes] pairs for the transfer rate
  $('progress-name').textContent = label;
  $('progress-text').textContent = 'Connecting';
  $('progress-bar').style.width = 0;
  $('progress').hidden = false;
  const onProgress = (done, total, status) => {
    if (controller.signal.aborted) return;
    const now = performance.now();
    samples.push([now, done]);
    while (now - samples[0][0] > 1500) samples.shift();
    const rate = (done - samples[0][1]) / Math.max(now - samples[0][0], 1) * 1000;
    $('progress-bar').style.width = `${total ? done / total * 100 : 100}%`;
    $('progress-text').textContent = status ?? `${megabytes(done)} / ${total ? megabytes(total) : '?'} MB · ${megabytes(rate)} MB/s`;
  };
  const preparing = async () => {                          // lets the card repaint before the blocking parse
    onProgress(1, 1, 'Preparing the scene');
    await new Promise((resolve) => setTimeout(resolve, 30));
    controller.signal.throwIfAborted();
  };
  try {
    const loaded = await load({ signal: controller.signal, onProgress, preparing });
    controller.signal.throwIfAborted();
    openScene({ name, ...loaded });
  } catch (error) {
    if (!controller.signal.aborted) toast(`Could not open ${name}: ${error.message}`, true);
  } finally {
    if (loading === controller) {
      loading = null;
      $('progress').hidden = true;
    }
  }
}

/** Streams a checkpoint, its cameras.json and the settings beside that; missing cameras only cost the rig. */
function openRemote(name, url, camerasUrl, expectedBytes, preset = null) {
  if (live.active) disconnectLive();
  const label = preset ? `${name} · ${VARIANTS[preset.variant].label}` : name;
  return withProgress(name, async ({ signal, onProgress, preparing }) => {
    const read = async (path) => new TextDecoder().decode(await fetchBytes(path, { signal }));
    const setting = (file) => read(camerasUrl.replace(/[^/]*$/, file)).catch(() => null);
    const [bytes, rig] = await Promise.all([
      fetchBytes(url, { signal, onProgress, expectedBytes }),
      camerasUrl && Promise.all([read(camerasUrl), setting('cfg_args'), setting('backend_config.json')]).then((texts) => parseCameras(...texts)).catch((error) => {
        if (!signal.aborted) toast(`Opened without cameras: ${error.message}`, true);
      }),
    ]);
    await preparing();
    const kind = new URL(url, location.href).pathname.split('.').pop().toLowerCase();
    sceneSource = kind === 'ply' ? new Blob([bytes]) : null;
    const model = kind === 'ply' ? await loadPly(sceneSource) : kind === 'splat' ? loadSplat(bytes) : await loadNpz(bytes);
    return { model, preset, ...rig };
  }, label);
}

function openPreset(variant, folder, scene) {
  if (state.variant !== variant) setVariant(variant);
  const { prefix, datasets } = VARIANTS[variant];
  const { iteration, scenes } = datasets[folder];
  const base = `${HUB}/${prefix}${folder}/${scene}`;
  return openRemote(scene, `${base}/point_cloud/iteration_${iteration}/cps_export.npz`, `${base}/cameras.json`, scenes[scene], { variant, folder, scene });
}

function markActivePreset() {
  const active = state.scene?.preset;
  for (const row of $('presets').querySelectorAll('.preset')) {
    const current = Boolean(active && active.variant === state.variant && row.dataset.folder === active.folder && row.dataset.scene === active.scene);
    row.setAttribute('aria-current', current);
    if (current) row.parentElement.open = true;
  }
}

function setVariant(variant) {
  state.variant = variant;
  for (const tab of $('variants').children) tab.setAttribute('aria-selected', tab.dataset.variant === variant);
  const openFolder = $('presets').querySelector('details[open]')?.dataset.folder ?? state.scene?.preset?.folder ?? 'n3dv';
  const groups = Object.entries(VARIANTS[variant].datasets).map(([folder, { title, scenes }]) => {
    const group = document.createElement('details');
    group.name = 'dataset';                                // an exclusive accordion
    group.dataset.folder = folder;
    group.open = folder === openFolder;
    group.innerHTML = `<summary>${title}<span class="note">${Object.keys(scenes).length}</span></summary>`;
    group.append(...Object.entries(scenes).map(([scene, bytes]) => {
      const row = document.createElement('button');
      row.className = 'preset';
      row.dataset.folder = folder;
      row.dataset.scene = scene;
      row.innerHTML = `${scene}<span>${Math.round(bytes / 2 ** 20)} MB</span>`;
      row.addEventListener('click', () => openPreset(variant, folder, scene));
      return row;
    }));
    return group;
  });
  $('presets').replaceChildren(...groups);
  markActivePreset();
}

/** Opens whatever a drop or the file picker delivered: [{ path, file }]. */
async function openFiles(items) {
  if (live.active) disconnectLive();
  const { scene, name: sceneName, levels, rig, settings } = pickFiles(items);
  const readRig = async () => parseCameras(...await Promise.all([rig, ...settings].map((item) => item?.file.text())));
  if (scene) {
    await withProgress(sceneName, async ({ onProgress, preparing }) => {
      await preparing();
      sceneSource = /\.ply$/i.test(scene.path) ? scene.file : null;
      return { model: await loadLocal(scene, levels, onProgress), ...(rig && await readRig()) };
    });
  } else if (levels && sceneSource) {
    const { name = 'point_cloud', cameras, training, frames } = state.scene ?? {};
    await withProgress(name, async ({ onProgress }) => ({
      model: await loadPly(sceneSource, parseLevels(await levels.file.arrayBuffer()), onProgress), cameras, training, frames,
    }));
  } else if (rig && state.scene) {
    try {
      const { cameras, training, frames } = await readRig();
      Object.assign(state.scene, { cameras, training });
      state.scene.frames = timeline.frames = clipFrames(frames);
      arrangeScene();
    } catch (error) {
      toast(`Could not read ${rig.path}: ${error.message}`, true);
    }
  } else {
    toast(levels ? 'Open a point_cloud.ply first, then its level map.' : rig ? 'Open a scene first, then its cameras.json.' : 'No .npz, .ply, .splat or cameras.json among those files.', true);
  }
}

/** Files of a drop, walking into folders. */
async function droppedFiles(transfer) {
  const walk = async (entry) => {
    if (entry.isFile) return [{ path: entry.fullPath.slice(1), file: await new Promise((resolve, reject) => entry.file(resolve, reject)) }];
    const reader = entry.createReader(), children = [];
    for (;;) {                                             // readEntries returns at most 100 entries per call
      const batch = await new Promise((resolve, reject) => reader.readEntries(resolve, reject));
      if (!batch.length) break;
      children.push(...batch);
    }
    return (await Promise.all(children.map(walk))).flat();
  };
  return (await Promise.all([...transfer.items].map((item) => item.webkitGetAsEntry()).filter(Boolean).map(walk))).flat();
}

// ---------------------------------------------------------------- live training stream

const live = {
  url: '', active: false, paused: false, timer: null, fetching: false,
  statusCtrl: null, snapCtrl: null,
  version: -1, shown: '', hasRig: false, cameras: [], training: null, frames: DEFAULT_FRAMES, errors: 0,
};

function formatDuration(sec) {
  const s = Math.max(0, Math.round(sec));
  return s >= 60 ? `${Math.floor(s / 60)}m ${s % 60}s` : `${s}s`;
}

function disconnectLive(note = 'Idle') {
  clearTimeout(live.timer);
  live.timer = null;
  live.statusCtrl?.abort();
  live.snapCtrl?.abort();
  live.statusCtrl = live.snapCtrl = null;
  live.active = false;
  live.fetching = false;
  $('live-connect').textContent = 'Connect';
  $('live-state').textContent = note;
  $('live-pill').hidden = true;
}

function connectLive(rawUrl = $('live-url').value) {
  const url = rawUrl.trim().replace(/\/+$/, '');
  if (!url) return;
  loading?.abort();                                        // a checkpoint still on its way would replace the live scene
  disconnectLive('Connecting…');
  $('live-url').value = url;
  $('live-details').open = true;
  Object.assign(live, { url, active: true, paused: false, version: -1, shown: '', hasRig: false, cameras: [], training: null, frames: DEFAULT_FRAMES, errors: 0 });
  $('live-connect').textContent = 'Disconnect';
  $('live-pause').setAttribute('aria-pressed', false);
  $('live-pause').textContent = 'Pause sync';
  pollLive();
}

async function requestLiveSnapshot() {
  if (!live.active) connectLive();
  if (!live.url) return;
  try {
    await fetch(`${live.url}/api/live/request_snapshot`, { method: 'POST' });
    live.paused = false;
    $('live-pause').setAttribute('aria-pressed', false);
    $('live-pause').textContent = 'Pause sync';
    pollLive();
  } catch (error) {
    toast(`Live snapshot request failed: ${error.message}`, true);
  }
}

async function pollLive() {
  if (!live.active) return;
  clearTimeout(live.timer);
  live.statusCtrl?.abort();                                // ends a poll still under way, so only one loop goes on
  const controller = live.statusCtrl = new AbortController();
  try {
    const res = await fetch(`${live.url}/api/live/status`, { signal: controller.signal, cache: 'no-store' });
    if (!res.ok) throw new Error(`${res.status} ${res.statusText}`);
    const info = await res.json();
    if (!live.active) return;
    live.errors = 0;

    const pct = info.total_iterations ? Math.min(100, info.iteration / info.total_iterations * 100) : 0;
    $('live-panel').hidden = false;
    $('live-bar').style.width = `${pct.toFixed(1)}%`;
    const tag = info.state === 'complete' ? 'Done' : live.paused ? 'Paused' : `Iter ${info.iteration.toLocaleString('en-US')}`;
    $('live-state').textContent = tag;
    $('live-pill').hidden = false;
    $('live-pill').textContent = `${info.state === 'complete' ? 'DONE' : 'LIVE'} · ${info.iteration.toLocaleString('en-US')} / ${info.total_iterations.toLocaleString('en-US')}`;

    const line = (...texts) => {
      const row = document.createElement('div');
      row.append(...['dt', 'dd'].map((tag, k) => Object.assign(document.createElement(tag), { textContent: texts[k] })));
      return row;
    };
    $('live-metrics').replaceChildren(
      line('Scene', info.scene || 'training'),
      line('Iteration', `${info.iteration.toLocaleString('en-US')} / ${info.total_iterations.toLocaleString('en-US')}`),
      line('EMA loss', info.ema_loss?.toFixed(4) ?? '—'),    // null once the loss has diverged
      line('Gaussians', Number(info.num_gaussians ?? 0).toLocaleString('en-US')),
      line('Active non-DC', `${(Number(info.active_ratio ?? 0) * 100).toFixed(1)}%`),
      line('Elapsed', formatDuration(info.elapsed_sec ?? 0)),
    );

    if (!live.paused && !live.fetching && info.snapshot_version > 0 && info.snapshot_version !== live.version) {
      live.fetching = true;
      const snapCtrl = live.snapCtrl = new AbortController();
      (async () => {
        try {
          if (!live.hasRig && info.has_cameras) {
            const camBytes = await fetchBytes(`${live.url}/api/live/cameras.json`, { signal: snapCtrl.signal });
            const parsed = parseCameras(new TextDecoder().decode(camBytes));
            live.cameras = parsed.cameras;
            live.training = info.train_height && { focal: trainingFocal(info.train_height, live.cameras[0].fovY), tileFactor: info.tile_mult };
            live.frames = parsed.frames;
            live.hasRig = true;
          }
          const npzBytes = await fetchBytes(`${live.url}/api/live/snapshot.npz?v=${info.snapshot_version}`, {
            signal: snapCtrl.signal, expectedBytes: info.snapshot_bytes || 0,
          });
          const model = await loadNpz(npzBytes);
          if (live.active && !snapCtrl.signal.aborted) {
            const name = info.scene || 'Live training', keepView = live.shown === name;
            Object.assign(live, { version: info.snapshot_version, shown: name });
            sceneSource = null;
            openScene({
              name,
              model,
              cameras: live.cameras,
              training: live.training,
              frames: live.frames,
              keepView,
              meta: `${model.count.toLocaleString('en-US')} Gaussians · Iter ${(info.snapshot_iter || info.iteration).toLocaleString('en-US')}`,
            });
          }
        } catch (err) {
          if (!snapCtrl.signal.aborted && live.active) toast(`Live snapshot failed: ${err.message}`, true);
        } finally {
          if (live.snapCtrl === snapCtrl) live.fetching = false;
        }
      })();
    }
  } catch (error) {
    if (controller.signal.aborted || !live.active) return;
    live.errors++;
    Object.assign(live, { version: -1, hasRig: false });   // a restarted train.py counts from 1 again, maybe on another scene
    $('live-state').textContent = live.errors > 2 ? 'Waiting…' : 'Reconnecting…';
    if (live.errors === 1) toast(`Waiting for live training server at ${live.url} (${error.message})`, true);
  }
  if (live.active) live.timer = setTimeout(pollLive, live.errors ? 1500 : 650);
}

// ---------------------------------------------------------------- appearance

function setMode(mode) {
  if (state.compare) state.reference = { mode, cap: mode === 'rgb' ? 0 : 5 };
  else state.main.mode = mode;
  lookChanged();
}

function setCompare(on) {
  state.compare = on;
  lookChanged();
}

function lookChanged() {
  const look = activeLook();
  capacity.update(state.scene?.model, look.cap, state.levelMask);
  $('capacity-target').textContent = state.compare ? 'left side' : '';
  for (const pill of $('modes').children) pill.setAttribute('aria-checked', pill.dataset.mode === look.mode);
  $('compare').setAttribute('aria-pressed', state.compare);
  $('wipe').hidden = !state.compare;
  $('reference').value = look.mode === 'rgb' ? `rgb:${look.cap}` : look.mode;
  drawLegend();
  wake();
}

function drawLegend() {
  const { mode, cap } = activeLook();
  const velocityRange = state.scene?.velocityRange ?? 1;
  const ramp = (title, low, high) => `<b>${title}</b><div class="ramp" style="background:linear-gradient(to right, ${RAMP})"></div><div class="ends"><span>${low}</span><span>${high}</span></div>`;
  const [near, far] = sort.depthRange;
  const html = {
    rgb: '',
    levels: `<b>Verified prefix level</b><ul>${LEVEL_COLORS.slice(0, cap + 1).map((color, level) => `<li><i class="swatch" style="background:${color}"></i>${levelName(level)}</li>`).join('')}</ul>`,
    residual: `<b>Non-DC contribution</b>|RGB − DC| × ${state.display.residualGain}`,
    velocity: ramp('Drift speed, scene units per clip', '0', velocityRange.toPrecision(3)),
    support: ramp('Temporal support σ', `${SUPPORT_RANGE[1]} clip or longer`, `${SUPPORT_RANGE[0]} clip`),
    rings: '<b>Gaussian outlines at 2σ</b>Shrink the splats to see their centres',
    depth: ramp('Depth', far.toFixed(2), near.toFixed(2)),
  }[mode];
  $('legend').innerHTML = html;
  $('legend').hidden = !html;
}

function setDisplay(name, value) {
  state.display[name] = value;
  const input = document.querySelector(`[data-display="${name}"]`);
  input.value = value;
  input.style.setProperty('--fill', `${(value - input.min) / (input.max - input.min) * 100}%`);
  input.previousElementSibling.textContent = name === 'opacityMin' ? value.toFixed(2) : `${value.toFixed(2)}×`;
  if (state.scene) drawLegend();
  wake();
}

function setLayer(name, on) {
  state.layers[name] = on;
  for (const control of document.querySelectorAll(`[data-layer="${name}"]`)) {
    if (control.type === 'checkbox') control.checked = on;
    else control.setAttribute('aria-pressed', on);
  }
  wake();
}

// ---------------------------------------------------------------- selection

function setInspecting(on) {
  state.inspecting = on;
  $('tool-inspect').setAttribute('aria-pressed', on);
  $('tool-orbit').setAttribute('aria-pressed', !on);
  $('viewport').classList.toggle('inspecting', on);
  if (state.scene && state.selected === null) select(null);
}

function select(index) {
  state.selected = index;
  $('deselect').hidden = index === null;
  if (index === null) {
    updateCard = null;
    $('inspector').replaceChildren(emptyNote(state.inspecting ? 'Click a Gaussian in the viewport.' : 'Alt+click a Gaussian, or press I for the inspect tool.'));
  } else {
    updateCard = showGaussian($('inspector'), state.scene.model, index);
    $('inspector').scrollIntoView({ block: 'nearest' });
  }
  wake();
}

// ---------------------------------------------------------------- time, keyframes, export

function setPlaying(on) {
  state.playing = on;
  $('play').querySelector('use').setAttribute('href', on ? '#i-pause' : '#i-play');
  wake();
}

function seek(t) {
  setPlaying(false);
  state.time = t;
  if (state.followPath && path.keys.length > 1) camera.snapTo(path.at(t));
}

function stepFrame(delta) {
  const last = timeline.frames - 1;
  seek(((Math.round(state.time * last) + delta) % (last + 1) + last + 1) % (last + 1) / last);
}

function setFollow(on) {
  state.followPath = on;
  $('follow-path').setAttribute('aria-pressed', on);
  wake();
}

function addKey() {
  path.add(state.time, camera.pose);
  keysChanged();
  if (path.keys.length > 1) setFollow(true);
  toast(path.keys.length > 1 ? `${path.keys.length} keyframes. Press Space to fly the path.` : 'Keyframe added. Move in time and space, then add another.');
}

function keysChanged() {
  timeline.setKeys(path.keys);
  $('clear-keys').disabled = !path.keys.length;
  $('follow-path').disabled = path.keys.length < 2;
  if (path.keys.length < 2) setFollow(false);
  wake();
}

function goToKey(key) {
  setPlaying(false);
  state.time = key.t;
  camera.flyTo(key);
  wake();
}

const exportName = () => `${state.scene.name}${state.scene.preset ? `-${state.scene.preset.variant}` : ''}`.replace(/[^\w.-]+/g, '-');

async function exportPng() {
  if (!state.scene) return;
  const { playing } = state;
  setPlaying(false);
  await settled();
  draw(true);
  await savePng(canvas, `${exportName()}-t${state.time.toFixed(3)}.png`);
  setPlaying(playing);
}

/** Plays the clip once from t = 0 at the chosen speed and saves it; stopping early keeps what was recorded. */
async function exportWebm() {
  if (!state.scene) return;
  const name = `${exportName()}.webm`;
  setPlaying(false);
  state.time = 0;
  state.direction = 1;
  if (state.followPath && path.keys.length > 1) camera.snapTo(path.at(0));
  await settled();
  draw(true);
  let recorder;
  try {
    recorder = recordWebm(canvas);
  } catch (error) {
    toast(error.message, true);
    return;
  }
  state.recording = recorder;
  $('recording').hidden = false;
  $('record').disabled = true;
  setPlaying(true);
  const video = await recorder.finished;
  state.recording = null;
  $('recording').hidden = true;
  $('record').disabled = false;
  download(video, name);
}

function finishRecording() {
  state.recording.stop();
  setPlaying(false);
}

// ---------------------------------------------------------------- interface wiring

let toastTimer;
function toast(text, isError = false) {
  const node = $('toast');
  node.textContent = text;
  node.classList.toggle('error', isError);
  node.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { node.hidden = true; }, isError ? 9000 : 3500);
}

function toggleDock(side) {
  const hidden = $('studio').classList.toggle(`no-${side}`);
  $(`toggle-${side}`).setAttribute('aria-pressed', !hidden);
}

function toggleZen() {
  if ($('studio').classList.toggle('zen')) toast('Press H to bring the interface back.');
}

const SHORTCUTS = {
  ' ': () => setPlaying(!state.playing),
  '[': () => stepFrame(-1),
  ']': () => stepFrame(1),
  r: resetView,
  g: () => setLayer('grid', !state.layers.grid),
  c: () => setLayer('frustums', !state.layers.frustums),
  h: toggleZen,
  i: () => setInspecting(!state.inspecting),
  k: addKey,
  v: () => setCompare(!state.compare),
  f: () => state.selected !== null && focusOn(state.selected),
  '?': () => $('shortcuts').showModal(),
  escape: () => select(null),
  ...Object.fromEntries(MODES.map((mode, k) => [String(k + 1), () => setMode(mode)])),
};

function wireInterface() {
  const click = (id, handler) => $(id).addEventListener('click', handler);
  $('modes').append(...MODES.map((mode, k) => {
    const pill = document.createElement('button');
    pill.dataset.mode = mode;
    pill.setAttribute('role', 'radio');
    pill.textContent = MODE_LABELS[mode];
    pill.title = `${REFERENCES[mode] ?? 'Full 4DSH colour'} (${k + 1})`;
    pill.addEventListener('click', () => setMode(mode));
    return pill;
  }));
  for (const tab of $('variants').children) {
    tab.addEventListener('click', () => setVariant(tab.dataset.variant));
  }
  setVariant(state.variant);
  click('switch-variant', () => {
    const active = state.scene?.preset;
    if (active) openPreset(active.variant === 'flash4dgs' ? 'uniform' : 'flash4dgs', active.folder, active.scene);
  });

  click('toggle-left', () => toggleDock('left'));
  click('toggle-right', () => toggleDock('right'));
  click('zen', toggleZen);
  click('help', () => $('shortcuts').showModal());
  click('open-files', () => $('file-input').click());
  click('open-folder', () => $('folder-input').click());
  click('save-png', exportPng);
  click('live-connect', () => (live.active ? disconnectLive() : connectLive()));
  click('live-pause', () => {
    live.paused = !live.paused;
    $('live-pause').setAttribute('aria-pressed', live.paused);
    $('live-pause').textContent = live.paused ? 'Resume sync' : 'Pause sync';
  });
  click('live-snap', requestLiveSnapshot);
  $('live-url').addEventListener('keydown', (event) => {
    if (event.key === 'Enter') { event.preventDefault(); connectLive(); }
  });
  click('tool-orbit', () => setInspecting(false));
  click('tool-inspect', () => setInspecting(true));
  click('compare', () => setCompare(!state.compare));
  click('deselect', () => select(null));
  click('progress-cancel', () => loading?.abort());
  click('play', () => setPlaying(!state.playing));
  click('step-back', () => stepFrame(-1));
  click('step-forward', () => stepFrame(1));
  click('add-key', addKey);
  click('follow-path', () => setFollow(!state.followPath));
  click('clear-keys', () => { path.keys = []; keysChanged(); });
  click('record', exportWebm);
  click('recording-stop', finishRecording);
  click('display-reset', () => Object.entries(DISPLAY_DEFAULTS).forEach(([name, value]) => setDisplay(name, value)));
  click('loop', () => {
    state.pingpong = !state.pingpong;
    state.direction = 1;
    $('loop').title = state.pingpong ? 'Ping-pong' : 'Loop';
    $('loop').querySelector('use').setAttribute('href', state.pingpong ? '#i-pingpong' : '#i-loop');
  });
  $('speed').addEventListener('change', (event) => { state.speed = Number(event.target.value); });
  $('background').addEventListener('change', (event) => { state.background = event.target.value; wake(); });
  $('up-axis').addEventListener('change', () => arrangeScene());
  $('file-input').addEventListener('change', (event) => {
    openFiles([...event.target.files].map((file) => ({ path: file.name, file })));
    event.target.value = '';
  });
  $('folder-input').addEventListener('change', (event) => {
    openFiles([...event.target.files].map((file) => ({ path: file.webkitRelativePath || file.name, file })));
    event.target.value = '';
  });
  for (const input of document.querySelectorAll('[data-display]')) {
    input.addEventListener('input', () => setDisplay(input.dataset.display, Number(input.value)));
  }
  for (const control of document.querySelectorAll('[data-layer]')) {
    control.addEventListener('click', () => setLayer(control.dataset.layer, !state.layers[control.dataset.layer]));
  }
  // Controls used with the mouse give up the focus, so that Space goes back to play and pause.
  let byPointer = false;
  window.addEventListener('pointerdown', () => { byPointer = true; }, true);
  window.addEventListener('keydown', () => { byPointer = false; }, true);
  const releaseFocus = (kinds) => () => setTimeout(() => {
    if (byPointer && document.activeElement.matches(kinds)) document.activeElement.blur();
  });
  window.addEventListener('click', releaseFocus('button, summary, [type="checkbox"]'));
  window.addEventListener('change', releaseFocus('select'));

  $('reference').append(...Object.entries(REFERENCES).map(([value, label]) => new Option(label, value)));
  $('reference').addEventListener('change', (event) => {
    const [mode, cap] = event.target.value.split(':');
    state.reference = { mode, cap: Number(cap ?? 5) };
    lookChanged();
  });
  const setWipe = (fraction) => {
    state.wipe = Math.min(0.98, Math.max(0.02, fraction));
    $('wipe').style.left = `${state.wipe * 100}%`;
    $('wipe-handle').setAttribute('aria-valuenow', Math.round(state.wipe * 100));
    wake();
  };
  $('wipe-handle').addEventListener('pointerdown', (event) => event.target.setPointerCapture(event.pointerId));
  $('wipe-handle').addEventListener('pointermove', (event) => {
    if (!event.target.hasPointerCapture(event.pointerId)) return;
    const { left, width } = $('viewport').getBoundingClientRect();
    setWipe((event.clientX - left) / width);
  });
  $('wipe-handle').addEventListener('keydown', (event) => {
    const step = { ArrowLeft: -0.02, ArrowRight: 0.02 }[event.key];
    if (step) setWipe(state.wipe + step);
  });

  let dragDepth = 0;
  const dragging = (delta) => (event) => {
    event.preventDefault();
    dragDepth += delta;
    $('drop-target').hidden = dragDepth <= 0;
  };
  window.addEventListener('dragenter', dragging(1));
  window.addEventListener('dragleave', dragging(-1));
  window.addEventListener('dragover', (event) => event.preventDefault());
  window.addEventListener('drop', async (event) => {
    event.preventDefault();
    dragDepth = 0;
    $('drop-target').hidden = true;
    const files = await droppedFiles(event.dataTransfer);
    if (files.length) openFiles(files);
  });

  window.addEventListener('keydown', (event) => {
    if (event.ctrlKey || event.metaKey || $('shortcuts').open || event.target.matches('select, input, textarea')) return;
    if (event.key === ' ' && event.target.matches('button, summary, [type="checkbox"]')) return;
    if (camera.key(event, true)) return;
    const action = SHORTCUTS[event.key.toLowerCase()];
    if (!action || (event.repeat && !'[]'.includes(event.key))) return;
    event.preventDefault();
    action();
  });
  window.addEventListener('keyup', (event) => {
    if (!event.target.matches('input, textarea')) camera.key(event, false);
  });
  new ResizeObserver(wake).observe(canvas);
}

window.flash4dgsOpenFiles = openFiles;
window.flash4dgsConnectLive = connectLive;

// ---------------------------------------------------------------- start

wireInterface();
for (const [name, value] of Object.entries(DISPLAY_DEFAULTS)) setDisplay(name, value);
for (const [name, on] of Object.entries(state.layers)) setLayer(name, on);
if (window.innerWidth <= 900) ['left', 'right'].forEach(toggleDock);
keysChanged();
select(null);
lookChanged();

// ?scene=n3dv/sear_steak, ?scene=uniform/n3dv/sear_steak, ?live=http://127.0.0.1:6010, or ?url=...&cameras=...
const query = new URLSearchParams(location.search);
const parts = (query.get('scene') ?? '').split('/').filter(Boolean);
const [variant, folder, scene] = parts[0] === 'uniform' ? ['uniform', parts[1], parts[2]] : ['flash4dgs', parts[0], parts[1]];
if (query.has('live')) {
  const target = query.get('live');
  connectLive(!target || target === '1' || target === 'self' ? location.origin : target);
} else if (VARIANTS[variant]?.datasets[folder]?.scenes[scene]) {
  openPreset(variant, folder, scene);
} else if (query.has('url')) {
  openRemote(query.get('url').replace(/^.*\/|\.\w+$/g, ''), query.get('url'), query.get('cameras'));
} else {
  openPreset('flash4dgs', 'n3dv', 'sear_steak');
}
