// Pulse measurement and the trust rules: the same maths and limits as the
// Python app (pulse.py, spectrum.py, trust.py and monitor.py).

import { FaceTracker, WallPatch, foreheadIsSkin, meanColour, skinBoxes } from "./face.js";

export const PULSE_BAND = [0.7, 3.0]; // Hz, i.e. 42 to 180 beats per minute
const PEAK_HALF_WIDTH = 0.17;
const WINDOW_SECONDS = 12;
const UPDATE_SECONDS = 0.5;

const mean = (a) => a.reduce((s, v) => s + v, 0) / a.length;
const deviation = (a) => {
  const m = mean(a);
  return Math.sqrt(a.reduce((s, v) => s + (v - m) ** 2, 0) / a.length);
};

/** Keeps the last few seconds of samples with their timestamps. */
export class TimedBuffer {
  times = [];
  values = [];
  constructor(seconds) {
    this.seconds = seconds;
  }
  push(time, value) {
    this.times.push(time);
    this.values.push(value);
    while (time - this.times[0] > this.seconds) {
      this.times.shift();
      this.values.shift();
    }
  }
  clear() {
    this.times = [];
    this.values = [];
  }
  get duration() {
    return this.times.length > 1 ? this.times.at(-1) - this.times[0] : 0;
  }
  get rate() {
    return this.duration > 0 ? (this.times.length - 1) / this.duration : 0;
  }
  /** Cameras deliver frames unevenly, so resample onto an even time grid. */
  uniform() {
    const n = this.times.length;
    const step = this.duration / (n - 1);
    let k = 0;
    return this.times.map((_, i) => {
      const t = this.times[0] + i * step;
      while (k < n - 2 && this.times[k + 1] < t) k++;
      const f = Math.min(1, (t - this.times[k]) / Math.max(1e-9, this.times[k + 1] - this.times[k]));
      return this.values[k].map((v, c) => v + f * (this.values[k + 1][c] - v));
    });
  }
}

/** Mean skin colours ([r, g, b] per frame) to a pulse wave, with the POS
    method (Wang et al., 2017). Brightness changes hit all three channels
    equally, and this projection cancels them. */
export function posSignal(rgb, rate) {
  const n = rgb.length;
  const length = Math.max(8, Math.round(1.6 * rate));
  const out = new Array(n).fill(0);
  for (let start = 0; start + length <= n; start++) {
    const part = rgb.slice(start, start + length);
    const m = [0, 1, 2].map((c) => Math.max(1e-6, mean(part.map((p) => p[c]))));
    const x = part.map((p) => p[1] / m[1] - p[2] / m[2]);
    const y = part.map((p) => p[1] / m[1] + p[2] / m[2] - (2 * p[0]) / m[0]);
    const ratio = deviation(x) / Math.max(1e-9, deviation(y));
    const wave = x.map((v, i) => v + ratio * y[i]);
    const middle = mean(wave);
    wave.forEach((v, i) => (out[start + i] += (v - middle) / length));
  }
  return out;
}

/** Remove slow drift: a least-squares quadratic on x in [-1, 1]. */
function detrend(signal) {
  const n = signal.length;
  const xs = signal.map((_, i) => (2 * i) / (n - 1) - 1);
  let x2 = 0, x4 = 0, y = 0, xy = 0, x2y = 0;
  xs.forEach((x, i) => {
    x2 += x * x;
    x4 += x ** 4;
    y += signal[i];
    xy += x * signal[i];
    x2y += x * x * signal[i];
  });
  const a = (n * x2y - x2 * y) / (n * x4 - x2 * x2);
  const c = (y - a * x2) / n;
  return signal.map((v, i) => v - a * xs[i] ** 2 - (xy / x2) * xs[i] - c);
}

/** Power at each frequency of the pulse band (Hann window, fine grid). */
export function bandPower(signal, rate) {
  const n = signal.length;
  const hann = signal.map((_, i) => 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (n - 1)));
  const wave = detrend(signal).map((v, i) => v * hann[i]);
  const size = Math.max(4096, 4 * n);
  const scale = 2 / (size * hann.reduce((s, v) => s + v * v, 0));
  const freqs = [];
  const power = [];
  const last = Math.floor((PULSE_BAND[1] * size) / rate);
  for (let k = Math.ceil((PULSE_BAND[0] * size) / rate); k <= last; k++) {
    // Goertzel's algorithm: one frequency of a Fourier transform.
    const twice = 2 * Math.cos((2 * Math.PI * k) / size);
    let s1 = 0, s2 = 0;
    for (let i = 0; i < n; i++) {
      const s0 = wave[i] + twice * s1 - s2;
      s2 = s1;
      s1 = s0;
    }
    freqs.push((k * rate) / size);
    power.push(scale * (s1 * s1 + s2 * s2 - twice * s1 * s2));
  }
  return { freqs, power };
}

/** The strongest rhythm, or the one at a given frequency: how much of the
    signal it holds (share) and how big it is (amplitude). */
export function findPeak(signal, rate, frequency = null) {
  const { freqs, power } = bandPower(signal, rate);
  const total = power.reduce((s, v) => s + v, 0);
  if (!(total > 1e-20)) return { frequency: frequency ?? 0, share: 0, amplitude: 0 };
  const at = frequency ?? freqs[power.indexOf(Math.max(...power))];
  let inside = 0;
  freqs.forEach((f, i) => {
    if (Math.abs(f - at) <= PEAK_HALF_WIDTH) inside += power[i];
  });
  return { frequency: at, share: inside / total, amplitude: Math.sqrt(inside) };
}

// ---- "Can you trust this?" ----

export const LIMITS = {
  seconds: 10,
  frameRate: 12,
  brightness: [50, 225],
  travel: 0.12,
  share: 0.5,
  spread: 8,
  wallShare: 0.35,
  wallSize: 0.5,
};

const check = (name, passed, detail) => ({ name, passed, detail });

export function runChecks({ seconds, rate, brightness, travel, face, wall, recent, wallVisible }) {
  const percent = face && Math.round(face.share * 100);
  const spread = Math.max(...recent) - Math.min(...recent);
  const [dark, bright] = LIMITS.brightness;
  return [
    seconds < LIMITS.seconds
      ? check("Enough data", null, `Hold still for ${Math.ceil(LIMITS.seconds - seconds)} more seconds`)
      : check("Enough data", true, `${Math.round(seconds)} seconds recorded`),
    rate < LIMITS.frameRate
      ? check("Frame rate", false, `Only ${Math.round(rate)} frames a second. Add light or close other apps`)
      : check("Frame rate", true, `${Math.round(rate)} frames a second`),
    brightness < dark
      ? check("Light", false, "Too dark. Face a window or lamp")
      : brightness > bright
        ? check("Light", false, "Too bright. Skin is washed out")
        : check("Light", true, "Good"),
    travel > LIMITS.travel
      ? check("Stillness", false, "Too much movement. Sit still")
      : check("Stillness", true, "Still"),
    !face
      ? check("Clear rhythm", null, "Waiting for data")
      : check("Clear rhythm", face.share >= LIMITS.share,
          face.share >= LIMITS.share ? `${percent}% of the signal is one rhythm` : `Weak: only ${percent}% is one rhythm`),
    recent.length < 6
      ? check("Steady reading", null, "Watching for jumps")
      : check("Steady reading", spread <= LIMITS.spread, `Varies by ${Math.round(spread)} BPM`),
    !wallVisible
      ? check("Wall test", false, "Move so some plain background shows beside you")
      : !face || !wall
        ? check("Wall test", null, "Waiting for data")
        : wall.share >= LIMITS.wallShare && wall.amplitude >= LIMITS.wallSize * face.amplitude
          ? check("Wall test", false, "The wall has this pulse too, so it isn't yours")
          : check("Wall test", true, "The wall has no matching pulse"),
  ];
}

export function verdict(checks) {
  if (checks.some((c) => c.passed === false)) return "rejected";
  return checks.some((c) => c.passed === null) ? "measuring" : "trusted";
}

/** Python's percentile rule, so both versions judge movement alike. */
function percentile(values, p) {
  const sorted = [...values].sort((a, b) => a - b);
  const at = (p / 100) * (sorted.length - 1);
  const low = Math.floor(at);
  return sorted[low] + (at - low) * ((sorted[low + 1] ?? sorted[low]) - sorted[low]);
}

export class PulseMonitor {
  constructor() {
    this.tracker = new FaceTracker();
    this.wallPatch = new WallPatch();
    this.skin = new TimedBuffer(WINDOW_SECONDS);
    this.wall = new TimedBuffer(WINDOW_SECONDS);
    this.position = new TimedBuffer(WINDOW_SECONDS);
    this.reset();
  }

  reset() {
    for (const buffer of [this.skin, this.wall, this.position]) buffer.clear();
    this.recent = [];
    this.lastUpdate = -Infinity;
    this.forehead = null;
    this.reading = { verdict: "searching", bpm: null, checks: [], wave: [], wallWave: [], face: null, wall: null, skin: [] };
  }

  update(rgba, width, height, time) {
    // After a pause (a hidden tab, say) the old samples no longer connect.
    if (this.skin.times.length && time - this.skin.times.at(-1) > 1) this.reset();
    const face = this.tracker.update(rgba, width, height);
    if (!face) {
      if (this.skin.times.length) this.reset();
      return this.reading;
    }
    // Decided once per recording: switching areas midway would look like a beat.
    this.forehead ??= foreheadIsSkin(rgba, width, height, face);
    const boxes = skinBoxes(face, this.forehead);
    if (this.wallPatch.update(rgba, width, height, face)) this.wall.clear();
    const colour = meanColour(rgba, width, height, boxes);
    if (colour) {
      this.skin.push(time, colour);
      this.position.push(time, [face[0] + face[2] / 2, face[1] + face[3] / 2, face[2]]);
    }
    const wallBox = this.wallPatch.box;
    if (wallBox) this.wall.push(time, meanColour(rgba, width, height, [wallBox]));
    Object.assign(this.reading, { face, wall: wallBox, skin: boxes });
    if (time - this.lastUpdate >= UPDATE_SECONDS && this.skin.times.length > 8) {
      this.lastUpdate = time;
      this.analyse();
    }
    return this.reading;
  }

  analyse() {
    const { skin, wall, recent, reading } = this;
    const colours = skin.uniform();
    const wave = posSignal(colours, skin.rate);
    let facePeak = null;
    let wallPeak = null;
    let wallWave = [];
    if (skin.duration >= LIMITS.seconds) {
      facePeak = findPeak(wave, skin.rate);
      recent.push(facePeak.frequency * 60);
      if (recent.length > 10) recent.shift();
      if (wall.duration >= LIMITS.seconds) {
        wallWave = posSignal(wall.uniform(), wall.rate);
        wallPeak = findPeak(wallWave, wall.rate, facePeak.frequency);
      }
    }
    const spans = [0, 1].map((axis) => {
      const track = this.position.values.map((p) => p[axis]);
      return percentile(track, 97) - percentile(track, 3);
    });
    const checks = runChecks({
      seconds: skin.duration,
      rate: skin.rate,
      brightness: mean(colours.slice(-15).map(mean)),
      travel: Math.hypot(...spans) / mean(this.position.values.map((p) => p[2])),
      face: facePeak,
      wall: wallPeak,
      recent,
      wallVisible: Boolean(this.wallPatch.box),
    });
    const outcome = verdict(checks);
    Object.assign(reading, {
      checks,
      verdict: outcome,
      raw: facePeak && facePeak.frequency * 60,
      bpm: outcome === "trusted" ? facePeak.frequency * 60 : null,
      wave,
      wallWave,
    });
  }
}

// ---- Eulerian colour magnification (after Wu et al., 2012) ----

const CELL = 24;

export class ColourMagnifier {
  gain = 60;

  design(rate) {
    this.rate = rate;
    const [low, high] = [0.8, Math.min(2.5, 0.45 * rate)].map((f) => Math.tan((Math.PI * f) / rate));
    const a0 = 1 + (high - low) + low * high;
    this.b = (high - low) / a0;
    this.a1 = (2 * (low * high - 1)) / a0;
    this.a2 = (1 - (high - low) + low * high) / a0;
  }

  /** Exaggerates colour changes in place. A pulse is smaller than one pixel
      level, so each cell averages hundreds of pixels to dig it out. */
  apply(rgba, width, height, rate) {
    const cols = Math.round(width / CELL);
    const rows = Math.round(height / CELL);
    const size = cols * rows * 3;
    const cells = new Float32Array(size);
    const counts = new Uint32Array(cols * rows);
    for (let y = 0; y < height; y++) {
      const row = Math.floor((y * rows) / height) * cols;
      for (let x = 0; x < width; x++) {
        const cell = row + Math.floor((x * cols) / width);
        const at = 4 * (y * width + x);
        cells[3 * cell] += rgba[at];
        cells[3 * cell + 1] += rgba[at + 1];
        cells[3 * cell + 2] += rgba[at + 2];
        counts[cell]++;
      }
    }
    for (let i = 0; i < size; i++) cells[i] /= counts[Math.floor(i / 3)];

    if (this.first?.length !== size) {
      this.first = cells.slice();
      this.s1 = new Float32Array(size);
      this.s2 = new Float32Array(size);
      this.rate = 0;
    }
    if (!this.rate || Math.abs(rate - this.rate) > 0.2 * this.rate) this.design(rate);
    const change = new Float32Array(size);
    for (let i = 0; i < size; i++) {
      const x = cells[i] - this.first[i];
      const y = this.b * x + this.s1[i];
      this.s1[i] = this.s2[i] - this.a1 * y;
      this.s2[i] = -this.b * x - this.a2 * y;
      change[i] = Math.max(-70, Math.min(70, this.gain * y));
    }

    // Spread the cell values smoothly back over the full picture.
    for (let y = 0; y < height; y++) {
      const cy = Math.max(0, Math.min(rows - 1, ((y + 0.5) * rows) / height - 0.5));
      const y0 = Math.min(rows - 2, Math.floor(cy));
      const fy = cy - y0;
      for (let x = 0; x < width; x++) {
        const cx = Math.max(0, Math.min(cols - 1, ((x + 0.5) * cols) / width - 0.5));
        const x0 = Math.min(cols - 2, Math.floor(cx));
        const fx = cx - x0;
        const p = 3 * (y0 * cols + x0);
        const q = p + 3 * cols;
        const at = 4 * (y * width + x);
        for (let c = 0; c < 3; c++) {
          rgba[at + c] +=
            (change[p + c] * (1 - fx) + change[p + 3 + c] * fx) * (1 - fy) +
            (change[q + c] * (1 - fx) + change[q + 3 + c] * fx) * fy;
        }
      }
    }
  }
}
