// Verifies loaders.js and fourd-math.js against verify_reference.py on a real checkpoint, and camera.js on its rig.
//
//   node verify_math.mjs [checkpoint_dir]
//
// checkpoint_dir holds cps_export.npz and cameras_rig.json of sear_steak (default: $FLASH4DGS_CHECKPOINT).
// Set $PYTHON to use a specific interpreter; it only needs NumPy.

import { execFileSync, spawnSync } from 'node:child_process';
import { mkdtempSync, readFileSync, readdirSync, rmSync } from 'node:fs';
import { homedir, tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  aliveCurve, bake4D, capacityStats, evalColor, projectCovariance, projectPoint, sigma4D, sliceAt,
} from './js/fourd-math.js';
import { createDemoScene, loadNpz, parseCameras, pickFiles, readNpz } from './js/loaders.js';
import { CameraController, rigPose } from './js/camera.js';

const HERE = fileURLToPath(new URL('.', import.meta.url));
const CHECKPOINT = process.argv[2] ?? process.env.FLASH4DGS_CHECKPOINT;
if (!CHECKPOINT) {
  console.error('Usage: node verify_math.mjs <checkpoint_dir>  (or set FLASH4DGS_CHECKPOINT)');
  process.exit(2);
}
const PYTHON = process.env.PYTHON ?? 'python';
const TIMES = [0, 0.37, 0.85];
const TOLERANCE = 1e-5;
const FLOAT32_RELATIVE = 2 ** -23;

let failures = 0;
function check(label, ok, detail) {
  if (!ok) failures++;
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${label.padEnd(58)} ${detail}`);
}
function checkError(label, error) {
  check(label, error < TOLERANCE, `max abs err ${error.toExponential(2)}`);
}
/** Largest |a - b| over [a, b] pairs; NaN counts as infinite. */
const worst = (pairs) => pairs.reduce((max, [a, b]) => Math.max(max, Number.isNaN(a - b) ? Infinity : Math.abs(a - b)), 0);
const zip = (a, b) => Array.from(a, (v, k) => [v, b[k]]);

// ---------------------------------------------------------------- loader

console.log(`checkpoint ${CHECKPOINT}\nabsolute tolerance ${TOLERANCE}\n`);
const file = readFileSync(join(CHECKPOINT, 'cps_export.npz'));
const buffer = file.buffer.slice(file.byteOffset, file.byteOffset + file.byteLength);
const model = await loadNpz(buffer);
const stats = capacityStats(model);
check('npz: Gaussian count', model.count === 450886, model.count.toLocaleString('en-US'));
check('npz: packed coefficient rows', model.sh.length / 3 === 1039225, (model.sh.length / 3).toLocaleString('en-US'));
check('capacity: CPS byte count equals the file size', stats.cpsBytes === file.byteLength,
  `${stats.cpsBytes} B, ${(stats.active * 100).toFixed(3)}% of rows active`);

const samples = [];
for (let level = 0; level <= 5; level++) {
  const members = [];
  for (let i = 0; i < model.count; i++) if (model.levels[i] === level) members.push(i);
  const quota = level < 4 ? 17 : 16;
  for (let k = 0; k < quota; k++) samples.push(members[Math.floor((k + 0.5) * members.length / quota)]);
}

// ---------------------------------------------------------------- reference

const rigText = readFileSync(join(CHECKPOINT, 'cameras_rig.json'), 'utf8');
const scratch = mkdtempSync(join(tmpdir(), 'flash4dgs-'));
const bakedPath = join(scratch, 'baked.f64');
let reference, bakedReference;
try {
  const run = spawnSync(PYTHON, [join(HERE, 'verify_reference.py')], {
    input: JSON.stringify({
      npz: join(CHECKPOINT, 'cps_export.npz'), baked: bakedPath, samples, times: TIMES, camera: JSON.parse(rigText)[0],
    }),
    encoding: 'utf8', maxBuffer: 1 << 28,
  });
  if (run.status !== 0) throw new Error(`reference failed: ${run.error ?? run.stderr}`);
  reference = JSON.parse(run.stdout);
  const bytes = readFileSync(bakedPath);
  bakedReference = new Float64Array(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength));
} finally {
  rmSync(scratch, { recursive: true });
}
check('reference: same count, rows and level histogram',
  reference.count === model.count && reference.rows === model.sh.length / 3
  && reference.histogram.every((n, level) => n === stats.perLevel[level]), reference.histogram.join(' / '));
checkError('fourd.cuh vs build_scaling_rotation_4d, all Gaussians', reference.rotorGap);

// ---------------------------------------------------------------- bake

const arrays = await readNpz(buffer);
const raw = {
  scale: arrays.get('scale').data, rot: arrays.get('rot').data,
  tScale: arrays.get('t_scale').data, rquat: arrays.get('rquat').data,
};
const unitRotor = (a, i) => {
  const q = Array.from(a.subarray(i * 4, i * 4 + 4)), norm = Math.hypot(...q);
  return q.map((v) => v / norm);
};
checkError(`Sigma4D, ${samples.length} samples over L0..L5`, worst(samples.flatMap((i, k) => {
  const scales = [...raw.scale.subarray(i * 3, i * 3 + 3), raw.tScale[i]].map(Math.exp);
  return zip(sigma4D(...scales, ...unitRotor(raw.rot, i), ...unitRotor(raw.rquat, i), new Float64Array(16)), reference.sigma[k]);
})));

const exact = bake4D(raw, model.count, Float64Array);
const sampled = new Set(samples);
for (const [name, width, offset] of [['cov6', 6, 0], ['drift', 3, 6], ['covT', 1, 9]]) {
  let sampleError = 0, allError = 0, relative = 0;
  for (let i = 0; i < model.count; i++) {
    const row = bakedReference.subarray(i * 10 + offset, i * 10 + offset + width);
    let size = 0, error = 0, stored = 0;
    for (let k = 0; k < width; k++) {
      size = Math.max(size, Math.abs(row[k]));
      error = Math.max(error, Math.abs(exact[name][i * width + k] - row[k]));
      stored = Math.max(stored, Math.abs(model[name][i * width + k] - row[k]));
    }
    allError = Math.max(allError, error);
    if (sampled.has(i)) sampleError = Math.max(sampleError, error);
    relative = Math.max(relative, stored / size);
  }
  checkError(`baked ${name}, ${samples.length} samples`, sampleError);
  checkError(`baked ${name}, all Gaussians`, allError);
  check(`baked ${name}, Float32 arrays sent to the GPU`, relative < FLOAT32_RELATIVE, `max rel err ${relative.toExponential(2)} (< 2^-23)`);
}

// ---------------------------------------------------------------- slice, colour, projection

const { cameras } = parseCameras(rigText);
const [cam00] = cameras;
const view = {
  eye: cam00.eye, width: cam00.width, height: cam00.height, focal: cam00.height / (2 * Math.tan(cam00.fovY / 2)),
  w2c: [0, 3, 6, 1, 4, 7, 2, 5, 8].map((k) => cam00.rotation[k]),
};
const float64Model = { ...model, ...exact };
TIMES.forEach((t, f) => {
  const frame = reference.frames[f];
  const slices = samples.map((i) => sliceAt(float64Model, i, t));
  checkError(`t=${t}: marginal_t`, worst(slices.map((slice, k) => [slice.marginal, frame.marginal[k]])));
  checkError(`t=${t}: drifted centre`, worst(slices.flatMap((slice, k) => zip(slice.pos, frame.pos[k]))));
  for (let cap = 0; cap <= 5; cap++) {
    checkError(`t=${t}: 4DSH colour, band cap L${cap}`,
      worst(samples.flatMap((i, k) => zip(evalColor(model, i, cam00.eye, t, cap), frame.colors[cap][k]))));
  }
  // Pixel covariances span many orders of magnitude, so each is compared relative to its own size.
  let error = 0, compared = 0;
  samples.forEach((i, k) => {
    if (frame.pixel[k][2] <= 0.2) return;
    const [x, y, z] = [0, 3, 6].map((row) => slices[k].pos.reduce((sum, v, c) => sum + view.w2c[row + c] * (v - view.eye[c]), 0));
    const pixel = projectPoint(view, slices[k].pos);
    for (const [ours, theirs] of [
      [[pixel.x, pixel.y, pixel.z], frame.pixel[k]],
      [projectCovariance(exact.cov6, i, view, x, y, z), frame.cov2[k]],
    ]) error = Math.max(error, worst(zip(ours, theirs)) / Math.max(1, ...theirs.map(Math.abs)));
    compared++;
  });
  check(`t=${t}: EWA projection into cam00, ${compared} samples`, compared > 50 && error < TOLERANCE, `max rel err ${error.toExponential(2)}`);
});

const curve = aliveCurve(model, 5);
const counted = [0, 1, 2, 3, 4].map((k) => {
  let alive = 0;
  for (let i = 0; i < model.count; i++) alive += sliceAt(model, i, k / 4).alive;
  return alive;
});
check('alive curve vs direct marginal_t > 0.05 count', worst(zip(curve, counted)) <= 1, counted.join(' / '));

// ---------------------------------------------------------------- cameras

const tests = cameras.filter((camera) => camera.isTest).map((camera) => camera.name);
check('cameras_rig.json: 21 cameras, cam00 held out', cameras.length === 21 && tests.join() === 'cam00', `${cameras.length}, test: ${tests}`);
const centroid = [0, 1, 2].map((c) => {
  let sum = 0;
  for (let i = 0; i < model.count; i++) sum += model.xyz[i * 3 + c];
  return sum / model.count;
});
const p = projectPoint(view, centroid);
check('cam00: scene centroid in front and near the image centre',
  p.z > 0.2 && Math.abs(p.x / view.width - 0.5) < 0.25 && Math.abs(p.y / view.height - 0.5) < 0.25,
  `z ${p.z.toFixed(2)}, pixel (${p.x.toFixed(0)}, ${p.y.toFixed(0)}) of ${view.width}x${view.height}`);

const handlers = {};
globalThis.window = { addEventListener() {} };
const controller = new CameraController(
  { clientWidth: 1200, clientHeight: 600, addEventListener(name, handler) { handlers[name] = handler; } },
  { wake() {}, moved() {} },
);
controller.snapTo(rigPose(cam00, centroid));
const shown = [[1200, 600], [800, 600], [600, 800], [2560, 1080], [390, 844]].map(([width, height]) => {
  const { focal } = controller.view(width, height);
  return [Math.max(width / view.width, height / view.height) * view.focal / focal, 1];
});
check('cam00: every window shape shows the sensor frustum, never more', worst(shown) < 1e-12, `${shown.length} shapes, off by ${worst(shown).toExponential(1)}`);
const locked = controller.view(1200, 600).focal;
handlers.wheel({ preventDefault() {}, deltaY: 0, deltaMode: 0 });
check('cam00: free orbit starts from the field of view on screen',
  controller.pose.aspect === Infinity && Math.abs(controller.view(1200, 600).focal / locked - 1) < 1e-12, `focal ${locked.toFixed(1)} px`);
const picked = pickFiles([3000, 7000].flatMap((it) => ['point_cloud.ply', 'csa_levels.npy'].map((name) => ({ path: `run/point_cloud/iteration_${it}/${name}` }))));
check('local files: the newest iteration with its own level map', picked.scene.path.includes('_7000/') && picked.levels.path.includes('_7000/'), picked.scene.path);
const run = pickFiles(['backend_config.json', 'cameras.json', 'cfg_args', 'point_cloud/iteration_7000/cps_export.npz'].map((name) => ({ path: `run/${name}` })));
check('local files: the cameras and the settings of a run',
  [run.rig, ...run.settings].map((item) => item?.path).join() === 'run/cameras.json,run/cfg_args,run/backend_config.json', run.scene.path);
const { training } = parseCameras(rigText, 'Namespace(resolution=2, sh_degree=3)', '{"fastgs_mult": 0.5, "tile_mult": 0.25}');
const unknown = parseCameras(rigText, '<html>', '<html>').training;
const photoFocal = cam00.height / (2 * Math.tan(cam00.fovY / 2));
check('training pictures: size and tile factor from the settings',
  Math.abs(training.focal * 2 / photoFocal - 1) < 1e-12 && training.tileFactor === 0.5
  && Math.abs(unknown.focal / photoFocal - 1) < 1e-12 && unknown.tileFactor === undefined, `focal ${training.focal.toFixed(1)} px`);

// ---------------------------------------------------------------- demo scene and syntax

const demo = createDemoScene();
check('demo scene: all six levels, thirteen cameras',
  capacityStats(demo.model).perLevel.every((n) => n > 0) && demo.cameras.length === 13, `${demo.model.count} Gaussians`);
for (const name of readdirSync(join(HERE, 'js')).filter((entry) => entry.endsWith('.js'))) {
  let message = '';
  try {
    execFileSync(process.execPath, ['--check', join(HERE, 'js', name)], { stdio: 'pipe' });
  } catch (error) {
    message = String(error.stderr);
  }
  check(`node --check js/${name}`, !message, message || 'ok');
}

console.log(failures ? `\n${failures} check(s) FAILED` : '\nAll checks passed');
process.exit(failures ? 1 : 0);
