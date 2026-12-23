// Timeline track: alive-count sparkline, playhead, hover readout and camera keyframe diamonds.

const $ = (id) => document.getElementById(id);

export class Timeline {
  frames = 300;
  curve = null;                                            // set once there is a scene

  /** Callbacks: seek(t), openKey(key), deleteKey(key). */
  constructor({ seek, openKey, deleteKey }) {
    this.track = $('track');
    this.openKey = openKey;
    this.deleteKey = deleteKey;
    const timeAt = (event) => {
      const { left, width } = this.track.getBoundingClientRect();
      return Math.min(1, Math.max(0, (event.clientX - left) / width));
    };
    this.track.addEventListener('pointerdown', (event) => {
      if (event.button !== 0 || event.target.closest('button')) return;
      this.track.setPointerCapture(event.pointerId);
      seek(timeAt(event));
    });
    this.track.addEventListener('pointermove', (event) => {
      if (this.track.hasPointerCapture(event.pointerId)) seek(timeAt(event));
      this.#hover(timeAt(event));
    });
    this.track.addEventListener('pointerleave', () => { $('crosshair').hidden = true; });
    this.track.addEventListener('keydown', (event) => {
      const step = { ArrowLeft: -1, ArrowRight: 1, PageDown: -10, PageUp: 10 }[event.key];
      if (!step) return;
      event.preventDefault();
      seek(Math.min(1, Math.max(0, this.time + step / (this.frames - 1))));
    });
    new ResizeObserver(() => this.#plot()).observe(this.track);
  }

  /** Alive counts at evenly spaced times over [0, 1]. */
  setCurve(curve) {
    this.curve = curve;
    this.#plot();
  }

  setKeys(keys) {
    $('keys').replaceChildren(...keys.map((key) => {
      const diamond = document.createElement('button');
      diamond.style.left = `${key.t * 100}%`;
      diamond.title = `Keyframe at t ${key.t.toFixed(3)} (right-click deletes)`;
      diamond.addEventListener('click', () => this.openKey(key));
      diamond.addEventListener('contextmenu', (event) => {
        event.preventDefault();
        this.deleteKey(key);
      });
      return diamond;
    }));
  }

  draw(time) {
    this.time = time;
    $('playhead').style.left = `${time * 100}%`;
    $('time-value').textContent = time.toFixed(3);
    $('frame-value').textContent = `${Math.round(time * (this.frames - 1))} / ${this.frames - 1}`;
    this.track.setAttribute('aria-valuenow', time.toFixed(3));
  }

  #hover(t) {
    if (!this.curve) return;
    const alive = this.curve[Math.round(t * (this.curve.length - 1))];
    const crosshair = $('crosshair');
    crosshair.hidden = false;
    crosshair.style.left = `${t * 100}%`;
    crosshair.firstElementChild.textContent = `t ${t.toFixed(3)} · frame ${Math.round(t * (this.frames - 1))} · ${alive.toLocaleString('en-US')} alive`;
  }

  /** A line rather than an area: the axis runs from the lowest to the highest count, not from zero. */
  #plot() {
    if (!this.curve) return;
    const canvas = $('sparkline');
    const ratio = window.devicePixelRatio;
    const width = canvas.clientWidth, height = canvas.clientHeight;
    canvas.width = width * ratio;
    canvas.height = height * ratio;
    const pen = canvas.getContext('2d');
    pen.scale(ratio, ratio);
    const high = Math.max(...this.curve), low = Math.min(...this.curve);
    const y = (count) => 16 + (high - count) / Math.max(1, high - low) * (height - 33);   // label above, keys below
    pen.beginPath();
    this.curve.forEach((count, k) => pen.lineTo(k / (this.curve.length - 1) * width, y(count)));
    pen.strokeStyle = '#297d77';
    pen.lineWidth = 1.5;
    pen.lineJoin = 'round';
    pen.stroke();
    pen.font = '10px ui-monospace, "SF Mono", Consolas, monospace';
    pen.fillStyle = '#777777';
    pen.textBaseline = 'top';
    pen.fillText(`alive ${low.toLocaleString('en-US')} to ${high.toLocaleString('en-US')}`, 5, 3);
  }
}
