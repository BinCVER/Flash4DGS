// Flash4DGS Live Training Studio: real-time 4D optimization monitor, curves, and WebGL2 viewport.
// Reuses the core Flash4DGS viewer ES modules (fourd-math, loaders, renderer, camera, gizmo, timeline, sort-worker).

import { BAND_CHAIN_4D, BAND_NAMES, aliveCurve, capacityStats } from './fourd-math.js';
import { fetchBytes, loadLocal, loadNpz, parseCameras, pickFiles, trainingFocal } from './loaders.js';
import { LEVEL_COLORS, MODES, Renderer, Segments, parseColor } from './renderer.js';
import { CameraController, framingPose, groundHeight, guessUp, rigPose, rigUp, sceneBounds } from './camera.js';
import { AxisGizmo } from './gizmo.js';
import { Timeline } from './timeline.js';

const MODE_LABELS = {
  rgb: 'RGB', levels: 'Band level', residual: 'Non-DC', velocity: 'Drift', support: 'Lifespan', rings: 'Ellipsoids', depth: 'Depth',
};
const PLAY_SVG = '<polygon points="7,5 19,12 7,19"/>';
const PAUSE_SVG = '<rect x="6" y="5" width="4" height="14"/><rect x="14" y="5" width="4" height="14"/>';
const CLIP_FPS = 30;
const $ = (id) => document.getElementById(id);
const fmt = (n) => n.toLocaleString('en-US');
const percent = (share) => `${(share * 100).toFixed(1)}%`;
const lossText = (value) => value?.toFixed(4) ?? '—';        // null once the loss has diverged
const sum = (list) => list.reduce((a, b) => a + b, 0);

const state = {
  scene: null,
  time: 0,
  playing: true,
  mode: 'rgb',
  background: '#f5f5f5',
  grid: true,
  frustums: false,
  selectedCam: '',
};

const canvas = $('canvas');
const renderer = new Renderer(canvas);
const camera = new CameraController(canvas, {
  wake,
  moved() {
    if (state.selectedCam !== '') {
      state.selectedCam = '';
      $('cam-select').value = '';
    }
  },
});
const gizmo = new AxisGizmo($('gizmo'), (axis) => {
  state.selectedCam = '';
  $('cam-select').value = '';
  camera.viewFrom(axis);
});
const timeline = new Timeline({
  seek(t) {
    setPlaying(false);
    state.time = t;
    wake();
  },
  openKey() {},
  deleteKey() {},
});

// ---------------------------------------------------------------- depth sorter
const sorter = new Worker(new URL('./sort-worker.js', import.meta.url), { type: 'module' });
const sort = { busy: false, sent: '', done: '', recycled: null, alive: 0, ms: 0, depthRange: [1, 2] };
const orderKey = () => [state.scene.id, state.time, ...camera.pose.eye, ...camera.forward].join();

function requestOrder() {
  if (!state.scene) return;
  const key = orderKey();
  if (sort.busy || key === sort.done) return;
  sort.busy = true;
  sort.sent = key;
  sorter.postMessage({ t: state.time, eye: camera.pose.eye, forward: camera.forward, levelMask: 63, recycled: sort.recycled },
    sort.recycled ? [sort.recycled.buffer] : []);
  sort.recycled = null;
}

sorter.onmessage = ({ data }) => {
  sort.busy = false;
  if (state.scene && sort.sent.startsWith(`${state.scene.id},`)) {
    renderer.setOrder(data.order, data.drawn);
    Object.assign(sort, { done: sort.sent, recycled: data.order, alive: data.alive, ms: data.ms, depthRange: [data.near, Math.max(data.far, data.near * 1.01)] });
  }
  wake();
};

// ---------------------------------------------------------------- frame loop
let scheduled = false, lastFrame = 0, frameMs = 0, sceneId = 0;

function wake() {
  if (scheduled) return;
  scheduled = true;
  requestAnimationFrame(frame);
}

function frame(now) {
  scheduled = false;
  if (!state.scene) {                                      // on standby only the playhead moves
    timeline.draw(state.time);
    return;
  }
  const dt = lastFrame ? Math.min((now - lastFrame) / 1000, 1) : 0;    // 0 after a pause; capped for a tab that was hidden
  if (dt) frameMs = frameMs ? frameMs * 0.9 + dt * 1000 * 0.1 : dt * 1000;
  lastFrame = now;

  if (state.playing) {
    const duration = state.scene.frames / CLIP_FPS;
    state.time = (state.time + dt / duration) % 1;
  }
  const moving = camera.update(dt, now);
  requestOrder();

  const ratio = Math.min(window.devicePixelRatio, 2);
  renderer.resize(Math.max(1, Math.round(canvas.clientWidth * ratio)), Math.max(1, Math.round(canvas.clientHeight * ratio)));
  renderer.render({
    view: camera.view(canvas.width, canvas.height),
    time: state.time,
    panes: [{ mode: state.mode, cap: 5, from: 0, to: 1 }],
    display: { scale: 1, opacityGain: 1, opacityMin: 0, residualGain: 4, velocityRange: state.scene.velocityRange, depthRange: sort.depthRange },
    background: parseColor(state.background),
    grid: state.grid ? state.scene.grid : null,
    segments: state.frustums ? buildFrustums() : null,
    pixelRatio: ratio,
    training: state.scene.training,
  });

  timeline.draw(state.time);
  gizmo.draw(camera.view(1, 1).w2c);
  $('hud-fps').textContent = (moving || state.playing) && frameMs ? `${Math.round(1000 / frameMs)}` : 'idle';
  $('hud-sort').textContent = `${sort.ms.toFixed(1)} ms`;
  $('kpi-alive').textContent = `${fmt(sort.alive)} alive at t = ${state.time.toFixed(2)}`;

  if (moving || state.playing) wake();
  else lastFrame = 0;
}

function buildFrustums() {
  const segs = new Segments();
  const size = state.scene.frustumDepth;
  for (const rig of state.scene.cameras) {
    if (Math.hypot(...rig.eye.map((v, c) => v - camera.pose.eye[c])) <= size * 1.1) continue;
    segs.frustum(rig, size, parseColor(rig.isTest ? '#d9622b' : '#297d77'), 0.8, 1.3);
  }
  return segs;
}

function setPlaying(on) {
  state.playing = on;
  $('play-icon').innerHTML = on ? PAUSE_SVG : PLAY_SVG;
  wake();
}

/** Puts a model on screen. A newer snapshot of the same `source` leaves the camera, the time and the frame alone. */
function installScene({ model, cameras = [], training, frames = 300, source, label }) {
  const sameScene = state.scene?.source === source;

  renderer.setModel(model);
  const bounds = sceneBounds(model);
  const up = sameScene ? camera.up : cameras.length ? rigUp(cameras) : guessUp(bounds);
  camera.up = up;
  camera.sceneRadius = bounds.radius;

  const nearest = cameras.map((a) => Math.min(...cameras.filter((b) => b !== a).map((b) => Math.hypot(...a.eye.map((v, c) => v - b.eye[c])))));
  const spacing = nearest.sort((a, b) => a - b)[nearest.length >> 1];
  const frustumDepth = Number.isFinite(spacing) ? Math.min(spacing * 0.4, bounds.radius * 0.2) : bounds.radius * 0.08;
  const least = up.map(Math.abs).indexOf(Math.min(...up.map(Math.abs)));
  const seed = [0, 1, 2].map((c) => (c === least ? 1 : 0) - up[least] * up[c]);
  const axisA = seed.map((v) => v / Math.hypot(...seed));
  const axisB = [up[1] * axisA[2] - up[2] * axisA[1], up[2] * axisA[0] - up[0] * axisA[2], up[0] * axisA[1] - up[1] * axisA[0]];
  const grid = { up, axisA, axisB, height: groundHeight(model, up), spacing: 10 ** Math.floor(Math.log10(Math.max(bounds.radius / 2, 1e-3))) };

  const speeds = Float32Array.from({ length: Math.min(model.count, 10000) }, (_, k) => {
    const i = Math.floor(k * model.count / Math.min(model.count, 10000)) * 3;
    return Math.hypot(model.drift[i], model.drift[i + 1], model.drift[i + 2]);
  }).sort();

  const stats = capacityStats(model);
  state.scene = {
    id: ++sceneId, source, model, stats, cameras, training, bounds, grid, frustumDepth,
    frames: frames > 1 ? frames : 300,
    velocityRange: speeds[Math.floor(speeds.length * 0.98)] || 1,
  };

  const copy = Object.fromEntries(['xyz', 'drift', 'covT', 'tMean', 'levels'].map((k) => [k, model[k].slice()]));
  sorter.postMessage({ model: copy }, Object.values(copy).map((a) => a.buffer));
  sort.recycled = null;

  timeline.frames = state.scene.frames;
  timeline.setCurve(aliveCurve(model, 240, 63));

  $('viewport-standby').hidden = true;
  $('hud-snap').textContent = label;
  $('kpi-cps').textContent = `${(stats.cpsBytes / 2 ** 20).toFixed(1)} MB CPS (${(stats.denseBytes / stats.cpsBytes).toFixed(2)}× smaller)`;

  if (!sameScene) {
    const [first] = cameras;
    $('viewport').style.setProperty('--aspect', first?.width / first?.height || 1.6);
    $('cam-select').replaceChildren(new Option('Free orbit', ''), ...cameras.map((rig, k) => new Option(`${rig.name}${rig.isTest ? ' (TEST)' : ''}`, String(k))));
    state.time = 0;
    setPlaying(model.is4D);
    resetCamera();
  }
  wake();
}

function resetCamera() {
  if (!state.scene) return;
  const { cameras, bounds } = state.scene;
  if (cameras.length) {
    const idx = Math.max(0, cameras.findIndex((c) => c.isTest));
    camera.snapTo(rigPose(cameras[idx], bounds.center));
    state.selectedCam = String(idx);
    $('cam-select').value = String(idx);
  } else {
    camera.snapTo(framingPose(bounds, camera.up));
    state.selectedCam = '';
    $('cam-select').value = '';
  }
  wake();
}

// ---------------------------------------------------------------- telemetry: KPIs, curves, bands, milestones
const TEAL = '#297d77', MARK = '#d9622b', MARK_SOFT = 'rgba(217, 98, 43, 0.5)';
const INK = '#111111', MUTED = '#666666', AUDIT = '#a3a3a3', SURFACE = '#fafafa';
const PLOT = { left: 46, right: 12, top: 12, bottom: 20 };
const OUTCOMES = { commit: 'accepted', 'refine-reject': 'rejected on R', 'verify-reject': 'rejected on V' };
const RUN_BUTTONS = ['btn-pause', 'btn-snap', 'btn-export'];

// Shown without a run; also fills in what an older train.py leaves out of its status, such as csa_state.
const NO_RUN = {
  state: 'idle', paused: false, scene: '', iteration: 0, total_iterations: 0, iter_per_sec: 0, loss: null, ema_loss: null,
  num_gaussians: 0, levels: [], active_ratio: 0, elapsed_sec: 0, snapshot_version: 0, snapshot_iter: 0, snapshot_bytes: 0, has_cameras: false,
  history: [], events: [], planned_events: [], csa_state: null, evals: [], latest_test_psnr: null,
};
const live = {
  url: '', active: false, lost: false, timer: null, fetching: false, statusCtrl: null, snapCtrl: null,
  version: -1, rig: null, info: NO_RUN,
};
let hoverIter = null;                                      // the iteration under the pointer, shared by both charts

const bandRows = BAND_NAMES.map((name, lvl) => {
  const row = document.createElement('div');
  row.className = 'band-row';
  row.innerHTML = `<span class="band-label"><i class="swatch" style="background:${LEVEL_COLORS[lvl]}"></i>L${lvl} ${lvl ? '+' : ''}${name}</span>
    <div class="band-track"><div class="band-fill" style="background:${LEVEL_COLORS[lvl]}"></div></div>
    <span class="band-count">0</span><span class="band-pct">0.0%</span>`;
  $('band-bars').append(row);
  return row;
});

const span = (textContent, className = '') => Object.assign(document.createElement('span'), { textContent, className });
const testEvals = () => live.info.evals.filter(({ split, psnr }) => split === 'test' && psnr !== null);

/** The mark that `color` has under the active-row chart, for the text that explains it. */
function tick(color) {
  const mark = span('', 'tick');
  mark.style.background = color;
  return mark;
}

/** Where the run stands in its audit schedule. */
function scheduleNote({ planned_count: planned, next_event_iter: next, audits_run: run, commits_accepted: accepted }) {
  if (!planned && !run) return ['No CSA schedule in this run'];
  if (!run && next) return ['Warm-up · ', tick(AUDIT), `Next R/V audit @ iter ${fmt(next)}`];
  return [tick(AUDIT), `Audits: ${run} · `, tick(MARK), `Accepted: ${accepted}`, next ? ` · Next @ ${fmt(next)}` : planned ? ' · Schedule complete' : ''];
}

/** Why the milestone list is still empty. */
function whyEmpty({ state: phase, total_iterations: total, csa_state: csa }) {
  if (phase === 'local') return 'A saved checkpoint carries no audit history.';
  if (!total || !csa) return 'Waiting for verification-gated band activations…';
  if (!csa.planned_count && !csa.audits_run) return 'No CSA audits in this run.';
  if (!csa.audits_run && csa.next_event_iter) return `Geometry warm-up: every Gaussian stays at DC until the first audit at iteration ${fmt(csa.next_event_iter)}.`;
  return 'No band has passed both gates yet.';
}

/** An accepted promotion as a milestone; an older train.py sends only the levels it led to. */
const promotion = ({ iter, target_band: band, band_name: name = 'L1+', promoted_now: gained, levels, active_ratio: share }) => [
  iter, band ? `+${name}` : name, LEVEL_COLORS[band] ?? MUTED, gained ? `+${fmt(gained)} GS` : `${fmt(sum(levels.slice(1)))} GS`, `${percent(share)} rows`,
];

function milestoneRow([iter, name, tint, gain, share]) {
  const row = document.createElement('li'), tag = span(name, 'band-tag');
  tag.style.setProperty('--tint', tint);
  row.append(span(fmt(iter)), tag, span(gain), span(share, 'share'));
  return row;
}

function renderTelemetry() {
  const { info } = live, { csa_state: csa, events, total_iterations: total } = info;
  const started = info.iteration > 0;
  $('iter-bar').style.width = percent(total ? info.iteration / total : 0);
  $('kpi-iter').textContent = total ? `${fmt(info.iteration)} / ${fmt(total)}` : '—';
  $('kpi-speed').textContent = { idle: 'Waiting for connection', initializing: 'Loading the dataset', local: 'Saved checkpoint' }[info.state]
    ?? `${info.iter_per_sec ? `${info.iter_per_sec.toFixed(1)} it/s · ` : ''}Elapsed ${fmtSec(info.elapsed_sec)}`;
  $('kpi-loss').textContent = started ? lossText(info.ema_loss) : '—';
  $('kpi-loss-sub').textContent = started
    ? `Instant loss ${lossText(info.loss)}${info.latest_test_psnr ? ` · Test ${info.latest_test_psnr.toFixed(2)} dB` : ''}` : '0.8 L₁ + 0.2 D-SSIM';
  $('kpi-gs').textContent = info.num_gaussians ? fmt(info.num_gaussians) : '—';
  $('kpi-active').textContent = info.num_gaussians ? percent(info.active_ratio) : '—';

  $('csa-schedule').hidden = !total || !csa;
  if (csa) $('csa-schedule').replaceChildren(...scheduleNote(csa));
  const audit = csa?.last_audit;
  $('last-audit').hidden = !audit;
  if (audit) {
    const candidate = audit.target_band ? `+${audit.band_name} for ${fmt(audit.proposed_now)} GS · ` : '';
    $('last-audit').textContent = `Last audit @ ${fmt(audit.iter)} · ${candidate}${OUTCOMES[audit.outcome] ?? audit.outcome.replaceAll('-', ' ')}`;
  }

  $('event-count').textContent = csa?.audits_run ? `${csa.commits_accepted} accepted · ${csa.audits_rejected} rejected`
    : info.state === 'local' ? '' : `${events.length} accepted`;
  const milestones = [
    ...events.map(promotion),
    ...testEvals().map(({ iter, psnr }) => [iter, 'Test', MARK, 'PSNR', `${psnr.toFixed(2)} dB`]),
  ].sort(([a], [b]) => b - a);
  $('event-list').replaceChildren(...(milestones.length ? milestones.map(milestoneRow)
    : [Object.assign(document.createElement('li'), { className: 'empty', textContent: whyEmpty(info) })]));
  renderCurves();
}

/** Both charts and the band bars, at the iteration under the pointer or else the latest one. */
function renderCurves() {
  const { info } = live;
  const closer = (best, row) => (best && Math.abs(best[0] - hoverIter) <= Math.abs(row[0] - hoverIter) ? best : row);
  const hovered = hoverIter === null ? undefined : info.history.reduce(closer, undefined);
  drawLoss(info, hovered);
  drawActive(info, hovered);

  const levels = hovered?.[4] ?? info.levels, total = sum(levels) || 1;
  bandRows.forEach((row, lvl) => {
    const count = levels[lvl] ?? 0;
    row.querySelector('.band-fill').style.width = percent(count / total);
    row.querySelector('.band-count').textContent = fmt(count);
    row.querySelector('.band-pct').textContent = percent(count / total);
  });
  $('band-summary').textContent = hovered ? `iter ${fmt(hovered[0])}`
    : levels.length ? `${percent(1 - levels[0] / total)} above DC` : '[DC, A₁, A₂, A₃, T₁, T₂]';
}

/** Sizes and clears a chart, then draws its axes. Returns the pen and the data-to-pixel maps, or null before the first sample. */
function openChart(canvasEl, low, high, format) {
  const ratio = Math.min(window.devicePixelRatio, 2);
  const width = canvasEl.clientWidth, height = canvasEl.clientHeight;
  canvasEl.width = Math.round(width * ratio);
  canvasEl.height = Math.round(height * ratio);
  const pen = canvasEl.getContext('2d');
  pen.scale(ratio, ratio);
  const { left, top } = PLOT, right = width - PLOT.right, bottom = height - PLOT.bottom;
  const { history, total_iterations: total } = live.info;
  pen.fillStyle = MUTED;
  if (!history.length) {
    pen.font = '11.5px "Inter", sans-serif';
    pen.textAlign = 'center';
    pen.fillText('Curves appear while a run is training', width / 2, height / 2 + 4);
    return null;
  }

  const x = (iter) => left + iter / total * (right - left);
  const y = (value) => bottom - (value - low) / (high - low) * (bottom - top);
  const line = (x0, y0, x1, y1, color, dash = []) => {
    pen.beginPath();
    pen.moveTo(x0, y0);
    pen.lineTo(x1, y1);
    pen.setLineDash(dash);
    pen.strokeStyle = color;
    pen.lineWidth = 1;
    pen.stroke();
    pen.setLineDash([]);
  };
  for (const at of [top, (top + bottom) / 2, bottom]) line(left, Math.round(at) + 0.5, right, Math.round(at) + 0.5, '#ececec');
  pen.font = '10px ui-monospace, "SF Mono", Consolas, monospace';
  pen.fillText('0', left, height - 5);
  pen.textAlign = 'right';
  pen.fillText(fmt(total), right, height - 5);
  pen.fillText(format(high), left - 5, top + 7);
  pen.fillText(format(low), left - 5, bottom + 3);
  return { pen, x, y, top, bottom, right, rule: (iter, color, dash) => line(x(iter), top, x(iter), bottom, color, dash) };
}

/** A marker with a ring in the surface colour, so that it stays readable on top of a line. */
function dot(pen, x, y, color) {
  pen.beginPath();
  pen.arc(x, y, 4, 0, 2 * Math.PI);
  pen.strokeStyle = SURFACE;
  pen.lineWidth = 4;
  pen.stroke();
  pen.fillStyle = color;
  pen.fill();
}

function drawLoss({ history, events }, hovered) {
  const points = history.filter(([, loss]) => loss !== null), losses = points.map(([, loss]) => loss);
  const [low, high] = points.length ? [Math.min(...losses), Math.max(...losses)] : [0, 1];
  const tests = testEvals();
  const latest = tests.length ? ` · Test ${tests.at(-1).psnr.toFixed(2)} dB` : '';
  $('loss-range').textContent = hovered ? `iter ${fmt(hovered[0])} · ${lossText(hovered[1])}`
    : points.length ? `min ${lossText(low)}${latest}` : '0.8 L₁ + 0.2 D-SSIM';

  const margin = (high - low) * 0.08 || 0.01;
  const chart = openChart($('chart-loss'), Math.max(0, low - margin), high + margin, (v) => v.toFixed(3));
  if (!chart) return;
  const { pen, x, y, top, bottom, right, rule } = chart;
  for (const { iter } of events) rule(iter, MARK_SOFT, [3, 3]);
  if (points.length) {
    pen.beginPath();
    for (const [iter, loss] of points) pen.lineTo(x(iter), y(loss));
    pen.strokeStyle = TEAL;
    pen.lineWidth = 2;
    pen.lineJoin = 'round';
    pen.stroke();
    pen.lineTo(x(points.at(-1)[0]), bottom);
    pen.lineTo(x(points[0][0]), bottom);
    pen.fillStyle = 'rgba(41, 125, 119, 0.1)';
    pen.fill();
  }

  // PSNR has its own unit, so each marker carries its value instead of a second y-axis.
  pen.textAlign = 'center';
  let free = Infinity;
  for (const { iter, psnr } of tests.reverse()) {
    dot(pen, x(iter), top + 5, MARK);
    const text = psnr.toFixed(2), half = pen.measureText(text).width / 2;
    const center = Math.min(x(iter), right + PLOT.right - half - 2);
    if (center + half > free) continue;                    // too close to a later value
    pen.fillStyle = SURFACE;
    pen.fillRect(center - half - 1, top + 12, 2 * half + 2, 11);
    pen.fillStyle = INK;
    pen.fillText(text, center, top + 21);
    free = center - half - 4;
  }
  const at = hovered ?? points.at(-1);
  if (hovered) rule(hovered[0], MUTED);
  if (at && at[1] !== null) dot(pen, x(at[0]), y(at[1]), TEAL);
}

/** Percent of all non-DC rows that each band holds; together they make the active share. */
function bandShares([, , , ratio, levels = []]) {
  const held = BAND_CHAIN_4D.map((rows, k) => rows * sum(levels.slice(k + 1))), total = sum(held) || 1;
  return held.map((rows) => rows / total * ratio * 100);
}

function drawActive({ history, events, planned_events, active_ratio }, hovered) {
  $('active-range').textContent = hovered ? `iter ${fmt(hovered[0])} · ${percent(hovered[3])}`
    : history.length ? `${percent(1 - active_ratio)} skipped` : 'verification-gated';

  const peak = Math.max(0, ...history.map(([, , , ratio]) => ratio));
  const chart = openChart($('chart-active'), 0, Math.min(100, Math.max(1, peak * 108)), (v) => `${v.toFixed(1)}%`);
  if (!chart) return;
  const { pen, x, y, bottom, rule } = chart;
  pen.fillStyle = AUDIT;
  for (const iter of planned_events) pen.fillRect(x(iter) - 0.5, bottom + 2, 1, 4);
  pen.fillStyle = MARK;
  for (const { iter } of events) {
    rule(iter, MARK_SOFT, [3, 3]);
    pen.fillRect(x(iter) - 1, bottom + 2, 2, 4);
  }

  const shares = history.map(bandShares);
  const trace = (value) => {
    pen.beginPath();
    history.forEach(([iter], k) => pen.lineTo(x(iter), y(value(k))));
  };
  for (let band = BAND_CHAIN_4D.length; band > 0; band--) { // T2 down to A1: each area reaches the axis and covers part of the last
    trace((k) => sum(shares[k].slice(0, band)));
    pen.strokeStyle = SURFACE;                             // a gap between neighbouring bands
    pen.lineWidth = 3;
    pen.stroke();
    pen.lineTo(x(history.at(-1)[0]), bottom);
    pen.lineTo(x(history[0][0]), bottom);
    pen.fillStyle = LEVEL_COLORS[band];
    pen.fill();
  }
  trace((k) => history[k][3] * 100);
  pen.strokeStyle = INK;
  pen.lineWidth = 2;
  pen.stroke();

  const at = hovered ?? history.at(-1);
  if (hovered) rule(hovered[0], MUTED);
  dot(pen, x(at[0]), y(at[3] * 100), INK);
}

for (const chart of [$('chart-loss'), $('chart-active')]) {
  chart.addEventListener('pointermove', ({ offsetX }) => {
    hoverIter = (offsetX - PLOT.left) / (chart.clientWidth - PLOT.left - PLOT.right) * live.info.total_iterations;
    renderCurves();
  });
  chart.addEventListener('pointerleave', () => { hoverIter = null; renderCurves(); });
}

// ---------------------------------------------------------------- live training connection
let toastTimer;
function toast(msg) {
  const el = $('toast');
  el.textContent = msg;
  el.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { el.hidden = true; }, 4200);
}

function fmtSec(sec) {
  const s = Math.max(0, Math.round(sec));
  return s >= 60 ? `${Math.floor(s / 60)}m ${s % 60}s` : `${s}s`;
}

function setBadge(stateKey, label) {
  const b = $('status-badge');
  b.dataset.state = stateKey;
  b.textContent = label;
  $('standby-tag').textContent = standbyTag(label);
}

/** The badge in more words, for the card that covers the viewport until the first scene. */
function standbyTag(label) {
  if (!live.active) return label === 'Idle' ? 'FLASH4DGS · LIVE STREAM STANDBY' : label.toUpperCase();    // a local file is opening
  if (live.lost || live.info === NO_RUN) return `CONNECTING TO ${live.url.replace(/^\w+:\/\//, '')}…`;
  return live.info.snapshot_version ? 'RECEIVING SNAPSHOT…' : 'LOADING DATASET…';
}

function disconnect() {
  clearTimeout(live.timer);
  live.statusCtrl?.abort();
  live.snapCtrl?.abort();
  Object.assign(live, { active: false, fetching: false });
  $('btn-connect').textContent = 'Connect';
  for (const id of RUN_BUTTONS) $(id).disabled = true;
  $('cli-card').hidden = false;
  setBadge('idle', 'Idle');
}

function connect(rawUrl = $('server-url').value) {
  const url = rawUrl.trim().replace(/\/+$/, '');
  if (!url) return;
  disconnect();
  $('server-url').value = url;
  Object.assign(live, { url, active: true, lost: false, version: -1, rig: null, info: NO_RUN });
  $('btn-connect').textContent = 'Disconnect';
  setBadge('training', 'Connecting…');
  renderTelemetry();
  poll();
}

/** Connects without a click when a run already streams at the default address, and says nothing when none does. */
async function probe() {
  const controller = live.statusCtrl = new AbortController();    // disconnect() ends it, so a click or a local file comes first
  setTimeout(() => controller.abort(), 1200);
  try {
    const { ok } = await fetch(`${$('server-url').value}/api/live/status`, { signal: controller.signal, cache: 'no-store' });
    if (ok && !controller.signal.aborted) connect($('server-url').value);
  } catch { /* no run: stay on standby */ }
}

async function poll() {
  clearTimeout(live.timer);
  live.statusCtrl?.abort();                                // ends a poll still under way, so only one loop goes on
  if (!live.active) return;
  const { signal } = live.statusCtrl = new AbortController();
  let info;
  try {
    const res = await fetch(`${live.url}/api/live/status`, { signal, cache: 'no-store' });
    if (!res.ok) throw new Error(`${res.status} ${res.statusText}`);
    info = { ...NO_RUN, ...await res.json() };
  } catch (err) {
    if (signal.aborted) return;
    connectionLost(err);
  }
  live.timer = setTimeout(poll, info ? 600 : 1500);
  if (info) receive(info);
}

function connectionLost(err) {
  const finished = live.info.state === 'complete';         // train.py exits after its last iteration
  if (!live.lost && !finished) toast(`Waiting for train.py at ${live.url} (${err.message})`);
  live.lost = true;
  for (const id of RUN_BUTTONS) $(id).disabled = true;
  if (finished) return;
  setBadge('idle', 'Waiting for train.py…');
  $('cli-card').hidden = false;
}

function receive(info) {
  // A restarted train.py counts its snapshots from 1 again, and may train another scene.
  if (live.lost || info.scene !== live.info.scene || info.iteration < live.info.iteration) Object.assign(live, { version: -1, rig: null });
  Object.assign(live, { info, lost: false });

  const at = fmt(info.iteration);
  const running = info.paused ? ['paused', `Paused · ${at}`] : ['training', `Training · ${at}`];
  setBadge(...({ initializing: ['training', 'Loading dataset…'], complete: ['complete', 'Complete'] }[info.state] ?? running));
  $('cli-card').hidden = true;
  $('scene-heading').textContent = info.scene ? `${info.scene} · Live 4D Optimization` : 'Real-Time 4D Optimization';
  $('btn-pause').disabled = $('btn-snap').disabled = info.state !== 'training';
  $('btn-pause').setAttribute('aria-pressed', info.paused);
  $('btn-pause').textContent = info.paused ? 'Resume Training' : 'Pause Training';
  $('btn-export').disabled = !info.snapshot_version;
  renderTelemetry();
  if (!live.fetching && info.snapshot_version && info.snapshot_version !== live.version) fetchSnapshot(info);
}

/** Downloads the newest snapshot, and the rig before the first one, and puts it on screen. */
async function fetchSnapshot(info) {
  live.fetching = true;
  const { signal } = live.snapCtrl = new AbortController();
  try {
    if (!live.rig && info.has_cameras) {
      const bytes = await fetchBytes(`${live.url}/api/live/cameras.json`, { signal });
      live.rig = parseCameras(new TextDecoder().decode(bytes));
      if (info.train_height) live.rig.training = { focal: trainingFocal(info.train_height, live.rig.cameras[0].fovY), tileFactor: info.tile_mult };
    }
    const bytes = await fetchBytes(`${live.url}/api/live/snapshot.npz?v=${info.snapshot_version}`, { signal, expectedBytes: info.snapshot_bytes });
    const model = await loadNpz(bytes);
    if (signal.aborted) return;
    live.version = info.snapshot_version;
    installScene({ model, ...live.rig, source: `${live.url}|${info.scene}`, label: `iter ${fmt(info.snapshot_iter)}` });
  } catch (err) {
    if (!signal.aborted) toast(`Snapshot stream error: ${err.message}`);
  } finally {
    if (live.snapCtrl.signal === signal) live.fetching = false;
  }
}

// ---------------------------------------------------------------- UI wiring
$('mode-pills').append(...MODES.map((m) => {
  const btn = document.createElement('button');
  btn.type = 'button';
  btn.dataset.mode = m;
  btn.setAttribute('role', 'radio');
  btn.setAttribute('aria-checked', m === state.mode);
  btn.textContent = MODE_LABELS[m];
  btn.addEventListener('click', () => {
    state.mode = m;
    for (const p of $('mode-pills').children) p.setAttribute('aria-checked', p.dataset.mode === m);
    wake();
  });
  return btn;
}));

$('btn-connect').addEventListener('click', () => (live.active ? disconnect() : connect()));
$('server-url').addEventListener('keydown', (e) => { if (e.key === 'Enter') { e.preventDefault(); connect(); } });

/** Sends a command to train.py and shows its effect right away. */
async function command(route, body) {
  try {
    await fetch(`${live.url}/api/live/${route}`, { method: 'POST', body: JSON.stringify(body) });
    poll();
  } catch (err) {
    toast(`Request to train.py failed: ${err.message}`);
  }
}
$('btn-pause').addEventListener('click', () => command('control', { paused: !live.info.paused }));
$('btn-snap').addEventListener('click', () => command('request_snapshot', {}));
$('btn-export').addEventListener('click', () => {
  if (live.active) window.open(`${live.url}/api/live/snapshot.npz`, '_blank');
});
$('copy-cli').addEventListener('click', async () => {
  try {
    await navigator.clipboard.writeText($('cli-text').textContent);
    $('copy-cli').textContent = 'Copied';
  } catch {                                                // a plain-http host has no clipboard: select the text instead
    getSelection().selectAllChildren($('cli-text'));
    $('copy-cli').textContent = 'Press Ctrl+C';
  }
  setTimeout(() => { $('copy-cli').textContent = 'Copy'; }, 1500);
});

$('standby-connect').addEventListener('click', () => connect());
for (const id of ['open-local', 'standby-open']) $(id).addEventListener('click', () => $('local-files').click());
$('local-files').addEventListener('change', async ({ target }) => {
  const { scene, levels, rig, settings } = pickFiles([...target.files].map((file) => ({ path: file.name, file })));
  target.value = '';
  if (!scene) {
    toast('No .npz, .ply or .splat among those files.');
    return;
  }
  disconnect();
  setBadge('training', 'Opening…');
  try {
    const model = await loadLocal(scene, levels, (done, total) => setBadge('training', `Opening · ${percent(done / total)}`));
    const { cameras, training, frames } = rig ? parseCameras(...await Promise.all([rig, ...settings].map((item) => item?.file.text()))) : {};
    if (live.active) return;                               // connected in the meantime
    installScene({ model, cameras, training, frames, source: scene.file, label: 'local file' });
    const { perLevel, active } = state.scene.stats;
    live.info = { ...NO_RUN, state: 'local', num_gaussians: model.count, levels: perLevel, active_ratio: active };
    $('scene-heading').textContent = scene.path;
    setBadge('idle', 'Local checkpoint');
    renderTelemetry();
  } catch (err) {
    if (live.active) return;
    setBadge('idle', 'Idle');
    toast(`Could not open ${scene.path}: ${err.message}`);
  }
});

$('btn-play').addEventListener('click', () => setPlaying(!state.playing));
$('btn-grid').addEventListener('click', () => {
  state.grid = !state.grid;
  $('btn-grid').setAttribute('aria-pressed', state.grid);
  wake();
});
$('btn-frustums').addEventListener('click', () => {
  state.frustums = !state.frustums;
  $('btn-frustums').setAttribute('aria-pressed', state.frustums);
  wake();
});
$('btn-reset').addEventListener('click', resetCamera);
$('bg-select').addEventListener('change', (e) => { state.background = e.target.value; wake(); });
$('cam-select').addEventListener('change', (e) => {
  const val = e.target.value;
  state.selectedCam = val;
  if (val !== '' && state.scene?.cameras[Number(val)]) {
    camera.flyTo(rigPose(state.scene.cameras[Number(val)], state.scene.bounds.center));
  }
});

window.addEventListener('keydown', (e) => {
  if (!state.scene || e.target.matches('input, select, textarea') || e.ctrlKey || e.metaKey) return;
  if (camera.key(e, true)) return;
  if (e.key === ' ') { e.preventDefault(); setPlaying(!state.playing); }
  else if (e.key >= '1' && e.key <= '7') {
    const m = MODES[Number(e.key) - 1];
    state.mode = m;
    for (const p of $('mode-pills').children) p.setAttribute('aria-checked', p.dataset.mode === m);
    wake();
  } else if (e.key.toLowerCase() === 'r') resetCamera();
});
window.addEventListener('keyup', (e) => { if (!e.target.matches('input, select, textarea')) camera.key(e, false); });
const resized = new ResizeObserver(() => { wake(); renderCurves(); });
resized.observe(canvas);
resized.observe($('chart-loss'));

renderTelemetry();

const query = new URLSearchParams(location.search);
if (query.has('live')) {
  const target = query.get('live');
  connect(!target || target === '1' || target === 'self' ? location.origin : target);
} else if (location.port === '6010') {
  connect(location.origin);
} else if (location.hostname === '127.0.0.1' || location.hostname === 'localhost') {
  probe();
}
