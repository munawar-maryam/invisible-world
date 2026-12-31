// Pulse measurement and the trust rules. The maths and limits match the Python
// app (pulse.py, spectrum.py, trust.py and monitor.py), with one extra step:
// light changes seen on the wall are subtracted from the skin.

import { FaceTracker, WallPatch, foreheadIsSkin, meanColour, skinBoxes } from "./face.js";

export const PULSE_BAND = [0.7, 3.0]; // Hz, i.e. 42 to 180 beats per minute
const PEAK_HALF_WIDTH = 0.17;
const WINDOW_SECONDS = 18;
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

/** Average pairs of samples when there are plenty: 15 a second is enough for
    a pulse, and the analysis runs about four times faster. */
function thin(samples, rate) {
  if (rate < 24) return [samples, rate];
  const half = [];
  for (let i = samples.length % 2; i < samples.length; i += 2) {
    half.push(samples[i].map((v, c) => (v + samples[i + 1][c]) / 2));
  }
  return [half, rate / 2];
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

/** Each colour as a fraction of its own recent average, minus one. */
function ripple(rgb, rate) {
  const reach = Math.max(4, Math.round(0.8 * rate));
  return rgb.map((colour, i) => {
    const near = rgb.slice(Math.max(0, i - reach), i + reach + 1);
    return colour.map((v, c) => v / Math.max(1e-6, mean(near.map((n) => n[c]))) - 1);
  });
}

/** Remove light changes that the wall shows too: a lamp, the sky or this very
    screen lighting the room. Least squares finds how strongly each wall colour
    shows up in the skin. The wall has no heart, so your pulse is left alone. */
export function removeRoomLight(skin, wall, rate) {
  const face = ripple(skin, rate);
  const room = ripple(wall, rate);
  const dot = (a, i, b, j) => a.reduce((sum, row, k) => sum + row[i] * b[k][j], 0);
  const m = [0, 1, 2].map((i) => [0, 1, 2].map((j) => dot(room, i, room, j)));
  const ridge = 1e-3 * (m[0][0] + m[1][1] + m[2][2]) + 1e-12;
  m.forEach((row, i) => {
    row[i] += ridge;
    row.push(...[0, 1, 2].map((c) => dot(room, i, face, c)));
  });
  // Gauss-Jordan elimination on the 3 by 3 system, for all three skin colours.
  for (let i = 0; i < 3; i++) {
    const pivot = m[i][i];
    m[i] = m[i].map((v) => v / pivot);
    for (let j = 0; j < 3; j++) {
      if (j !== i) {
        const f = m[j][i];
        m[j] = m[j].map((v, k) => v - f * m[i][k]);
      }
    }
  }
  return face.map((row, k) =>
    row.map((v, c) => 1 + v - [0, 1, 2].reduce((sum, i) => sum + m[i][3 + c] * room[k][i], 0)),
  );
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

/** Does the wall show the face's rhythm, at a similar size? */
const sameRhythm = (face, wall) =>
  wall.share >= LIMITS.wallShare && wall.amplitude >= LIMITS.wallSize * face.amplitude;

const check = (name, passed, detail) => ({ name, passed, detail });

export function runChecks({ seconds, rate, brightness, travel, face, wall, recent, wallVisible, fromLight, overloaded }) {
  const percent = face && Math.round(face.share * 100);
  const spread = Math.max(...recent) - Math.min(...recent);
  const [dark, bright] = LIMITS.brightness;
  return [
    seconds < LIMITS.seconds
      ? check("Enough data", null, `Hold still for ${Math.ceil(LIMITS.seconds - seconds)} more seconds`)
      : check("Enough data", true, `${Math.round(seconds)} seconds recorded`),
    rate < LIMITS.frameRate
      ? check("Frame rate", false, `Only ${Math.round(rate)} frames a second. ${overloaded ? "Close other tabs and apps" : "Add light, since cameras slow down in dim rooms"}`)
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
      : check("Steady reading", spread <= LIMITS.spread,
          spread < 1 ? "Not jumping around" : `Varies by ${Math.round(spread)} BPM`),
    !wallVisible
      ? check("Wall test", false, "Move so some plain background shows beside you")
      : !face || !wall
        ? check("Wall test", null, "Waiting for data")
        : fromLight
          ? check("Wall test", false, "This rhythm is on the wall too, so it's the light and not you")
        : sameRhythm(face, wall)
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
  overloaded = false; // set by the page when frames take too long to process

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
    const face = this.tracker.update(rgba, width, height, time);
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
    const [colours, rate] = thin(skin.uniform(), skin.rate);
    let wave = posSignal(colours, rate);
    let facePeak = null;
    let wallPeak = null;
    let wallWave = [];
    let fromLight = false;
    if (skin.duration >= LIMITS.seconds) {
      facePeak = findPeak(wave, rate);
      if (wall.duration >= LIMITS.seconds) {
        const [room] = thin(wall.uniform(), skin.rate);
        wallWave = posSignal(room, rate);
        const before = facePeak;
        const wallBefore = findPeak(wallWave, rate, before.frequency);
        wave = posSignal(removeRoomLight(colours.slice(-room.length), room.slice(-colours.length), rate), rate);
        facePeak = findPeak(wave, rate);
        wallPeak = findPeak(wallWave, rate, facePeak.frequency);
        // A rhythm that vanishes along with the room light was never a pulse.
        fromLight = facePeak.share < LIMITS.share && before.share >= LIMITS.share && sameRhythm(before, wallBefore);
      }
      recent.push(facePeak.frequency * 60);
      if (recent.length > 10) recent.shift();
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
      fromLight,
      overloaded: this.overloaded,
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

  /** Which cell each column or row falls in, and how to blend its neighbours. */
  static layout(length, cells) {
    const cell = new Uint16Array(length);
    const first = new Uint16Array(length);
    const blend = new Float32Array(length);
    for (let i = 0; i < length; i++) {
      cell[i] = Math.floor((i * cells) / length);
      const at = Math.max(0, Math.min(cells - 1, ((i + 0.5) * cells) / length - 0.5));
      first[i] = Math.min(cells - 2, Math.floor(at));
      blend[i] = at - first[i];
    }
    return { cell, first, blend };
  }

  start(width, height) {
    this.shape = `${width}x${height}`;
    this.cols = Math.round(width / CELL);
    this.rows = Math.round(height / CELL);
    this.across = ColourMagnifier.layout(width, this.cols);
    this.down = ColourMagnifier.layout(height, this.rows);
    const size = this.cols * this.rows * 3;
    this.first = null;
    this.s1 = new Float32Array(size);
    this.s2 = new Float32Array(size);
    this.change = new Float32Array(size);
    this.line = new Float32Array(this.cols * 3);
    this.rate = 0;
  }

  /** Exaggerates colour changes in place. A pulse is smaller than one pixel
      level, so each cell averages hundreds of pixels to dig it out. */
  apply(rgba, width, height, rate) {
    if (this.shape !== `${width}x${height}`) this.start(width, height);
    const { cols, rows, across, down, change, line, s1, s2 } = this;
    const cells = new Float32Array(change.length);
    const counts = new Uint32Array(cols * rows);
    for (let y = 0, at = 0; y < height; y++) {
      const row = down.cell[y] * cols;
      for (let x = 0; x < width; x++, at += 4) {
        const cell = row + across.cell[x];
        cells[3 * cell] += rgba[at];
        cells[3 * cell + 1] += rgba[at + 1];
        cells[3 * cell + 2] += rgba[at + 2];
        counts[cell]++;
      }
    }
    for (let i = 0; i < cells.length; i++) cells[i] /= counts[(i / 3) | 0];

    this.first ??= cells.slice();
    if (!this.rate || Math.abs(rate - this.rate) > 0.2 * this.rate) this.design(rate);
    for (let i = 0; i < cells.length; i++) {
      const x = cells[i] - this.first[i];
      const y = this.b * x + s1[i];
      s1[i] = s2[i] - this.a1 * y;
      s2[i] = -this.b * x - this.a2 * y;
      change[i] = Math.max(-70, Math.min(70, this.gain * y));
    }

    // Spread the cell values smoothly back over the full picture.
    for (let y = 0, at = 0; y < height; y++) {
      const above = down.first[y] * cols * 3;
      const fy = down.blend[y];
      for (let i = 0; i < line.length; i++) {
        line[i] = change[above + i] + fy * (change[above + line.length + i] - change[above + i]);
      }
      for (let x = 0; x < width; x++, at += 4) {
        const p = 3 * across.first[x];
        const fx = across.blend[x];
        rgba[at] += line[p] + fx * (line[p + 3] - line[p]);
        rgba[at + 1] += line[p + 1] + fx * (line[p + 4] - line[p + 1]);
        rgba[at + 2] += line[p + 2] + fx * (line[p + 5] - line[p + 2]);
      }
    }
  }
}
