// Flash4DGS Live Training Studio: real-time 4D optimization monitor, curves, and WebGL2 viewport.
// Reuses the core FlashSplat ES modules (fourd-math, loaders, renderer, camera, gizmo, timeline, sort-worker).

import { BAND_NAMES, aliveCurve, capacityStats } from './fourd-math.js';
import { createDemoScene, fetchBytes, loadNpz, parseCameras } from './loaders.js';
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
  const continuous = now - lastFrame < 250;
  const dt = continuous ? (now - lastFrame) / 1000 : 0;
  if (continuous) frameMs = frameMs ? frameMs * 0.9 + (now - lastFrame) * 0.1 : now - lastFrame;
  lastFrame = now;

  if (state.playing && state.scene) {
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
  });

  timeline.draw(state.time);
  gizmo.draw(camera.view(1, 1).w2c);
  $('hud-fps').textContent = (moving || state.playing) && frameMs ? `${Math.round(1000 / frameMs)}` : 'idle';
  $('hud-sort').textContent = `${sort.ms.toFixed(1)} ms`;
  if (live.active && state.scene.isLive) {
    $('kpi-alive').textContent = `${sort.alive.toLocaleString('en-US')} alive at t = ${state.time.toFixed(2)}`;
  }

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

function installScene({ model, cameras = [], frames = 300, keepView = false, isLive = false }) {
  const keptPose = keepView && state.scene && {
    pose: { ...camera.pose, eye: [...camera.pose.eye], q: [...camera.pose.q] },
    time: state.time, playing: state.playing, selectedCam: state.selectedCam,
  };

  renderer.setModel(model);
  const bounds = sceneBounds(model);
  const up = cameras.length ? rigUp(cameras) : guessUp(bounds);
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

  state.scene = {
    id: ++sceneId, isLive, model, cameras, bounds, grid, frustumDepth,
    frames: frames > 1 ? frames : 300,
    velocityRange: speeds[Math.floor(speeds.length * 0.98)] || 1,
  };

  const copy = Object.fromEntries(['xyz', 'drift', 'covT', 'tMean', 'levels'].map((k) => [k, model[k].slice()]));
  sorter.postMessage({ model: copy }, Object.values(copy).map((a) => a.buffer));
  sort.recycled = null;

  timeline.frames = state.scene.frames;
  timeline.setCurve(aliveCurve(model, 240, 63));

  if (!keepView) {
    const sel = $('cam-select');
    sel.replaceChildren(new Option('Free orbit', ''), ...cameras.map((rig, k) => new Option(`${rig.name}${rig.isTest ? ' (TEST)' : ''}`, String(k))));
    state.time = 0;
    setPlaying(model.is4D);
    resetCamera();
  } else {
    state.time = keptPose.time;
    setPlaying(keptPose.playing);
    state.selectedCam = keptPose.selectedCam;
    camera.snapTo(keptPose.pose);
  }
  wake();
}

function resetCamera() {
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

// ---------------------------------------------------------------- analytics charts & band bars
const bandRows = BAND_NAMES.map((name, lvl) => {
  const row = document.createElement('div');
  row.className = 'band-row';
  row.innerHTML = `<span class="band-label"><i class="swatch" style="background:${LEVEL_COLORS[lvl]}"></i>L${lvl} ${lvl ? '+' : ''}${name}</span>
    <div class="band-track"><div class="band-fill" style="background:${LEVEL_COLORS[lvl]}"></div></div>
    <span class="band-count">0</span><span class="band-pct">0.0%</span>`;
  $('band-bars').append(row);
  return row;
});

function updateBandBars(levels, totalPoints) {
  const n = Math.max(1, totalPoints || levels.reduce((a, b) => a + b, 0));
  bandRows.forEach((row, lvl) => {
    const c = levels[lvl] ?? 0;
    const pct = c / n * 100;
    row.querySelector('.band-fill').style.width = `${pct.toFixed(1)}%`;
    row.querySelector('.band-count').textContent = c.toLocaleString('en-US');
    row.querySelector('.band-pct').textContent = `${pct.toFixed(1)}%`;
  });
}

function drawChart(canvasEl, points, events, totalIters, { color, fill, formatY, yFloorZero = false }) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = canvasEl.clientWidth, h = canvasEl.clientHeight;
  if (!w || !h) return;
  canvasEl.width = Math.round(w * dpr);
  canvasEl.height = Math.round(h * dpr);
  const ctx = canvasEl.getContext('2d');
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, w, h);

  const pad = { l: 46, r: 12, t: 12, b: 20 };
  const pw = w - pad.l - pad.r, ph = h - pad.t - pad.b;

  // Hairline horizontal grid
  ctx.strokeStyle = '#ececec';
  ctx.lineWidth = 1;
  for (let g = 0; g <= 2; g++) {
    const gy = Math.round(pad.t + ph * g / 2) + 0.5;
    ctx.beginPath(); ctx.moveTo(pad.l, gy); ctx.lineTo(w - pad.r, gy); ctx.stroke();
  }

  if (!points.length) {
    ctx.fillStyle = '#999999';
    ctx.font = '11.5px "Inter", sans-serif';
    ctx.fillText('Streaming points appear as iterations advance…', pad.l + 8, pad.t + ph / 2 + 4);
    return;
  }

  const maxX = Math.max(totalIters || 1, points.at(-1)[0], 1);
  const ys = points.map((p) => p[1]);
  let minY = yFloorZero ? 0 : Math.min(...ys);
  let maxY = Math.max(...ys);
  if (maxY - minY < 1e-6) { maxY += 0.01; if (!yFloorZero) minY = Math.max(0, minY - 0.01); }
  else { const m = (maxY - minY) * 0.08; maxY += m; if (!yFloorZero) minY = Math.max(0, minY - m); }

  const xAt = (it) => pad.l + Math.min(1, Math.max(0, it / maxX)) * pw;
  const yAt = (val) => pad.t + (1 - (val - minY) / (maxY - minY)) * ph;

  // Terracotta vertical markers for verification-gated band promotions
  ctx.strokeStyle = 'rgba(217, 98, 43, 0.45)';
  ctx.setLineDash([3, 3]);
  for (const ev of events) {
    const ex = xAt(ev.iter);
    ctx.beginPath(); ctx.moveTo(ex, pad.t); ctx.lineTo(ex, pad.t + ph); ctx.stroke();
  }
  ctx.setLineDash([]);

  // Soft area under curve
  ctx.beginPath();
  points.forEach(([it, val], k) => {
    const px = xAt(it), py = yAt(val);
    if (k === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
  });
  ctx.lineTo(xAt(points.at(-1)[0]), pad.t + ph);
  ctx.lineTo(xAt(points[0][0]), pad.t + ph);
  ctx.closePath();
  ctx.fillStyle = fill;
  ctx.fill();

  // Main curve
  ctx.beginPath();
  points.forEach(([it, val], k) => {
    const px = xAt(it), py = yAt(val);
    if (k === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
  });
  ctx.strokeStyle = color;
  ctx.lineWidth = 1.75;
  ctx.lineJoin = 'round';
  ctx.stroke();

  // Latest dot
  const [lx, ly] = [xAt(points.at(-1)[0]), yAt(points.at(-1)[1])];
  ctx.beginPath();
  ctx.arc(lx, ly, 3, 0, Math.PI * 2);
  ctx.fillStyle = color;
  ctx.fill();

  // Axis labels
  ctx.fillStyle = '#777777';
  ctx.font = '10px ui-monospace, "SF Mono", Consolas, monospace';
  ctx.textAlign = 'right';
  ctx.fillText(formatY(maxY), pad.l - 5, pad.t + 7);
  ctx.fillText(formatY(minY), pad.l - 5, pad.t + ph + 3);
  ctx.textAlign = 'left';
  ctx.fillText('0', pad.l, h - 5);
  ctx.textAlign = 'right';
  ctx.fillText(maxX.toLocaleString('en-US'), w - pad.r, h - 5);
}

// ---------------------------------------------------------------- live training connection
const live = {
  url: '', active: false, paused: false, timer: null, fetching: false,
  statusCtrl: null, snapCtrl: null,
  version: -1, hasRig: false, cameras: [], frames: 300, errors: 0,
  lastHistory: [], lastEvents: [], totalIters: 0,
};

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
}

function disconnect() {
  clearTimeout(live.timer);
  live.statusCtrl?.abort();
  live.snapCtrl?.abort();
  Object.assign(live, { active: false, fetching: false, timer: null });
  $('btn-connect').textContent = 'Connect';
  $('btn-pause').disabled = true;
  $('btn-snap').disabled = true;
  $('btn-export').disabled = true;
  setBadge('idle', 'Idle');
}

function connect(rawUrl = $('server-url').value) {
  const url = rawUrl.trim().replace(/\/+$/, '');
  if (!url) return;
  disconnect();
  $('server-url').value = url;
  Object.assign(live, { url, active: true, version: -1, hasRig: false, cameras: [], frames: 300, errors: 0 });
  $('btn-connect').textContent = 'Disconnect';
  setBadge('training', 'Connecting…');
  poll();
}

async function poll() {
  if (!live.active) return;
  const ctrl = live.statusCtrl = new AbortController();
  try {
    const res = await fetch(`${live.url}/api/live/status`, { signal: ctrl.signal, cache: 'no-store' });
    if (!res.ok) throw new Error(`${res.status} ${res.statusText}`);
    const info = await res.json();
    if (!live.active) return;
    live.errors = 0;
    live.paused = Boolean(info.paused);
    live.totalIters = info.total_iterations || 0;
    live.lastHistory = info.history || [];
    live.lastEvents = info.events || [];

    $('cli-card').hidden = true;
    $('btn-pause').disabled = info.state === 'complete';
    $('btn-pause').setAttribute('aria-pressed', live.paused);
    $('btn-pause').textContent = live.paused ? 'Resume Training' : 'Pause Training';
    $('btn-snap').disabled = false;
    $('btn-export').disabled = !(info.snapshot_version > 0);

    const badgeState = info.state === 'complete' ? 'complete' : live.paused ? 'paused' : 'training';
    const badgeText = info.state === 'complete' ? 'Complete' : live.paused ? `Paused · ${info.iteration}` : `Training · ${info.iteration}`;
    setBadge(badgeState, badgeText);

    $('scene-heading').textContent = info.scene ? `${info.scene} · Live 4D Optimization` : 'Real-Time 4D Optimization';
    const pct = info.total_iterations ? Math.min(100, info.iteration / info.total_iterations * 100) : 0;
    $('iter-bar').style.width = `${pct.toFixed(1)}%`;

    $('kpi-iter').textContent = `${info.iteration.toLocaleString('en-US')} / ${info.total_iterations.toLocaleString('en-US')}`;
    $('kpi-speed').textContent = `${info.iter_per_sec ? `${info.iter_per_sec.toFixed(1)} it/s · ` : ''}Elapsed ${fmtSec(info.elapsed_sec ?? 0)}`;
    $('kpi-loss').textContent = info.iteration > 0 ? Number(info.ema_loss ?? 0).toFixed(4) : '—';
    $('kpi-loss-sub').textContent = info.iteration > 0 ? `Instant loss ${Number(info.loss ?? 0).toFixed(4)}` : '0.8 L₁ + 0.2 D-SSIM';
    $('kpi-gs').textContent = Number(info.num_gaussians ?? 0).toLocaleString('en-US');
    $('kpi-active').textContent = `${(Number(info.active_ratio ?? 0) * 100).toFixed(1)}%`;

    if (info.levels?.length) updateBandBars(info.levels, info.num_gaussians);
    renderCharts();

    const events = live.lastEvents;
    $('event-count').textContent = `${events.length} event${events.length === 1 ? '' : 's'}`;
    if (events.length) {
      $('event-list').replaceChildren(...events.slice().reverse().map((ev) => {
        const li = document.createElement('li');
        const hi = (ev.levels || []).slice(1).reduce((a, b) => a + b, 0);
        li.innerHTML = `<span>Iter ${ev.iter.toLocaleString('en-US')}</span><span>${hi.toLocaleString('en-US')} GS · ${(ev.active_ratio * 100).toFixed(1)}% rows</span>`;
        return li;
      }));
    }

    if (!live.fetching && info.snapshot_version > 0 && info.snapshot_version !== live.version) {
      live.fetching = true;
      const snapCtrl = live.snapCtrl = new AbortController();
      (async () => {
        try {
          if (!live.hasRig && info.has_cameras) {
            const camBytes = await fetchBytes(`${live.url}/api/live/cameras.json`, { signal: snapCtrl.signal });
            const parsed = parseCameras(new TextDecoder().decode(camBytes));
            live.cameras = parsed.cameras;
            live.frames = parsed.frames;
            live.hasRig = true;
          }
          const npzBytes = await fetchBytes(`${live.url}/api/live/snapshot.npz?v=${info.snapshot_version}`, {
            signal: snapCtrl.signal, expectedBytes: info.snapshot_bytes || 0,
          });
          const model = await loadNpz(npzBytes);
          if (live.active && !snapCtrl.signal.aborted) {
            const keepView = live.version > 0;
            live.version = info.snapshot_version;
            installScene({ model, cameras: live.cameras, frames: live.frames, keepView, isLive: true });
            const st = capacityStats(model);
            $('kpi-cps').textContent = `${(st.cpsBytes / 2 ** 20).toFixed(1)} MB CPS (${(st.denseBytes / st.cpsBytes).toFixed(2)}× smaller)`;
            $('hud-snap').textContent = `iter ${(info.snapshot_iter || info.iteration).toLocaleString('en-US')}`;
          }
        } catch (err) {
          if (!snapCtrl.signal.aborted && live.active) toast(`Snapshot stream error: ${err.message}`);
        } finally {
          if (live.snapCtrl === snapCtrl) live.fetching = false;
        }
      })();
    }
  } catch (err) {
    if (ctrl.signal.aborted || !live.active) return;
    live.errors++;
    setBadge('idle', 'Waiting for train.py…');
    $('cli-card').hidden = false;
    if (live.errors === 1) toast(`Waiting for train.py at ${live.url} (${err.message})`);
  }
  if (live.active) live.timer = setTimeout(poll, live.errors ? 1500 : 600);
}

function renderCharts() {
  const hist = live.lastHistory;
  const lossPts = hist.filter((r) => r[0] > 0).map((r) => [r[0], r[1]]);
  const activePts = hist.map((r) => [r[0], r[3] * 100]);
  if (lossPts.length) $('loss-range').textContent = `min ${Math.min(...lossPts.map((p) => p[1])).toFixed(4)}`;
  if (activePts.length) $('active-range').textContent = `${(100 - activePts.at(-1)[1]).toFixed(1)}% skipped`;

  drawChart($('chart-loss'), lossPts, live.lastEvents, live.totalIters, {
    color: '#297d77', fill: 'rgba(41, 125, 119, 0.10)', formatY: (v) => v.toFixed(3),
  });
  drawChart($('chart-active'), activePts, live.lastEvents, live.totalIters, {
    color: '#111111', fill: 'rgba(17, 17, 17, 0.07)', formatY: (v) => `${v.toFixed(1)}%`, yFloorZero: true,
  });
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
$('btn-pause').addEventListener('click', async () => {
  if (!live.active) return;
  try {
    await fetch(`${live.url}/api/live/control`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ paused: !live.paused }),
    });
    clearTimeout(live.timer);
    poll();
  } catch (err) {
    toast(`Control request failed: ${err.message}`);
  }
});
$('btn-snap').addEventListener('click', async () => {
  if (!live.active) return;
  await fetch(`${live.url}/api/live/request_snapshot`, { method: 'POST' }).catch(() => {});
  clearTimeout(live.timer);
  poll();
});
$('btn-export').addEventListener('click', () => {
  if (live.active) window.open(`${live.url}/api/live/snapshot.npz`, '_blank');
});
$('copy-cli').addEventListener('click', async () => {
  await navigator.clipboard.writeText($('cli-text').textContent.trim()).catch(() => {});
  $('copy-cli').textContent = 'Copied';
  setTimeout(() => { $('copy-cli').textContent = 'Copy'; }, 1500);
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
  if (val !== '' && state.scene.cameras[Number(val)]) {
    camera.flyTo(rigPose(state.scene.cameras[Number(val)], state.scene.bounds.center));
  }
});

window.addEventListener('keydown', (e) => {
  if (e.target.matches('input, select, textarea') || e.ctrlKey || e.metaKey) return;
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
new ResizeObserver(() => { wake(); renderCharts(); }).observe(document.body);

// Boot with procedural preview until live snapshot arrives
const demo = createDemoScene();
installScene({ ...demo, isLive: false });
updateBandBars(capacityStats(demo.model).perLevel, demo.model.count);
renderCharts();

const query = new URLSearchParams(location.search);
if (query.has('live')) {
  const target = query.get('live');
  connect(!target || target === '1' || target === 'self' ? location.origin : target);
} else if (location.port === '6010') {
  connect(location.origin);
}
