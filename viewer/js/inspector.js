// Right dock: the CPS capacity panel and the telemetry card of the selected Gaussian.

import { BAND_NAMES, MARGINAL_CUTOFF, PREFIX, bandNorms, capacityStats, sliceAt } from './fourd-math.js';
import { LEVEL_COLORS } from './renderer.js';

const $ = (id) => document.getElementById(id);
const integer = (n) => n.toLocaleString('en-US');
const percent = (x) => `${(x * 100).toFixed(1)}%`;
const megabytes = (bytes) => `${(bytes / 2 ** 20).toFixed(1)} MB`;
const vector = (v) => v.map((x) => x.toFixed(3)).join('  ');

/** "L0 DC", "L1 +A1", ... */
export const levelName = (level) => `L${level} ${level ? '+' : ''}${BAND_NAMES[level]}`;

export class CapacityPanel {
  /** Callbacks: setCap(cap), setMask(mask). */
  constructor({ setCap, setMask }) {
    this.setMask = setMask;
    $('cap').addEventListener('input', (event) => setCap(Number(event.target.value)));
    $('cap-ticks').append(...BAND_NAMES.map((name, level) => {
      const tick = document.createElement('button');
      tick.textContent = level ? `+${name}` : name;
      tick.addEventListener('click', () => setCap(level));
      return tick;
    }));
    this.rows = BAND_NAMES.map((name, level) => {
      const row = document.createElement('div');
      row.className = 'level';
      row.innerHTML = `<input type="checkbox" aria-label="Show L${level}"><i class="swatch" style="background:${LEVEL_COLORS[level]}"></i>
        <span>L${level} <span class="band">${name}</span></span><span class="bar"><i style="background:${LEVEL_COLORS[level]}"></i></span>
        <span class="count"></span><span class="share"></span><button class="solo" title="Show only L${level}">Solo</button>`;
      row.querySelector('input').addEventListener('change', () => setMask(this.mask ^ 1 << level));
      row.querySelector('.solo').addEventListener('click', () => setMask(this.mask === 1 << level ? 63 : 1 << level));
      return row;
    });
    $('levels').append(...this.rows);
  }

  /** Shows `cap` and `mask`, and what they keep of `model` once there is one. */
  update(model, cap, mask) {
    this.mask = mask;
    const input = $('cap');
    input.value = cap;
    input.style.setProperty('--fill', `${cap * 20}%`);
    $('cap-value').textContent = levelName(cap);
    [...$('cap-ticks').children].forEach((tick, level) => tick.setAttribute('aria-current', level === cap));
    this.rows.forEach((row, level) => {
      const shown = Boolean(mask >> level & 1);
      row.classList.toggle('off', !shown);
      row.querySelector('input').checked = shown;
      row.querySelector('.solo').setAttribute('aria-pressed', mask === 1 << level);
    });
    if (!model) return;

    const stats = capacityStats(model, cap, mask);
    const most = Math.max(...stats.perLevel);
    this.rows.forEach((row, level) => {
      const count = stats.perLevel[level];
      row.title = `Level ${level}: ${integer(count)} Gaussians with ${PREFIX[level]} coefficient rows each`;
      row.querySelector('.bar i').style.width = `${count / most * 100}%`;
      row.querySelector('.count').textContent = integer(count);
      row.querySelector('.share').textContent = percent(count / model.count);
    });
    const partial = mask !== 63 || cap < model.maxLevel;
    const line = (name, value) => `<div><dt>${name}</dt><dd>${value}</dd></div>`;
    $('stats').innerHTML = `
      <div class="headline"><dt>Smaller than dense</dt><dd>${(stats.denseBytes / stats.cpsBytes).toFixed(2)}×</dd></div>
      ${line('Dense PLY to CPS', `${megabytes(stats.denseBytes)} → ${megabytes(stats.cpsBytes)}`)}
      ${stats.denseRows ? `${line('Active rows', `${percent(stats.active)} active · ${percent(1 - stats.active)} skipped`)}
      <span class="meter"><i style="width:${stats.active * 100}%"></i></span>
      ${line('Rows stored', `${integer(stats.rows)} of ${integer(stats.kept * stats.denseRows)}`)}` : ''}
      ${line('Gaussians', integer(stats.kept))}
      ${partial ? `<div><dt>Estimate for the bands and levels shown</dt></div>` : ''}`;
  }
}

/** Fills the card for Gaussian `index`; the returned function updates its time-dependent fields. */
export function showGaussian(container, model, index) {
  const { is4D, tMean, covT, drift, xyz, levels } = model;
  const at = (array) => Array.from(array.subarray(index * 3, index * 3 + 3));
  const level = levels[index], sigma = Math.sqrt(covT[index]);
  const norms = bandNorms(model, index);
  const largest = Math.max(...norms, 1e-9);
  const plot = Array.from({ length: 101 }, (_, k) => `${k},${(1 - sliceAt(model, index, k / 100).marginal) * 100}`).join(' ');
  const line = (name, value) => `<div><dt>${name}</dt><dd>${value}</dd></div>`;

  container.innerHTML = `<div class="card">
    <div class="card-head"><b>#${index}</b><span><i class="swatch" style="background:${LEVEL_COLORS[level]}"></i>${levelName(level)} · ${PREFIX[level]} / ${PREFIX[model.maxLevel]} rows</span></div>
    <dl>
      ${line('Canonical xyz', vector(at(xyz)))}
      ${is4D ? line('Position at t', '<span data-live="pos"></span>') : ''}
      ${line('Opacity', '<span data-live="alpha"></span>')}
      ${is4D ? line('Drift speed', `${Math.hypot(...at(drift)).toFixed(4)} / clip`) : ''}
    </dl>
    ${is4D ? `<figure>
      <figcaption>Temporal support, marginal at t = <span data-live="marginal"></span></figcaption>
      <div class="lifespan">
        <svg viewBox="0 0 100 100" preserveAspectRatio="none">
          <path class="cutoff" d="M0 ${100 - MARGINAL_CUTOFF * 100}H100"/><path class="area" d="M0,100 L${plot} L100,100"/>
        </svg><i></i>
      </div>
      <div class="scale-ends"><span>0</span><span>μ ${tMean[index].toFixed(3)} ± σ ${sigma.toFixed(3)}</span><span>1</span></div>
    </figure>` : ''}
    <div><h4>Coefficient norm per band</h4>
      ${norms.map((norm, band) => `<div class="norm${norm === null ? ' off' : ''}"><span>${BAND_NAMES[band]}</span>
        <span class="bar">${norm === null ? '' : `<i style="width:${norm / largest * 100}%"></i>`}</span><span>${norm === null ? 'none' : norm.toFixed(3)}</span></div>`).join('')}
    </div>
  </div>`;

  const live = Object.fromEntries([...container.querySelectorAll('[data-live]')].map((node) => [node.dataset.live, node]));
  const marker = container.querySelector('.lifespan i');
  return (t) => {
    const slice = sliceAt(model, index, t);
    live.alpha.textContent = is4D ? `${slice.alpha.toFixed(3)} of ${model.alpha0[index].toFixed(3)}` : slice.alpha.toFixed(3);
    if (!is4D) return;
    live.pos.textContent = vector(slice.pos);
    live.marginal.textContent = `${slice.marginal.toFixed(3)}${slice.alive ? '' : ' (culled)'}`;
    marker.style.left = `${t * 100}%`;
  };
}
