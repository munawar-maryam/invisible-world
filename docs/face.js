// Finds a face, the skin to measure, and a plain patch of background.
// This is the Viola-Jones detector: a sliding window passes through 25 stages
// of light/dark rectangle tests, and most windows are thrown out by the first.

import { STAGES } from "./cascade.js";

const WINDOW = 24;
const DETECT_WIDTH = 240;
const MIN_FACE = 40;

// Skin areas as fractions of the face box: forehead, then the two cheeks.
const FOREHEAD = [0.3, 0.08, 0.4, 0.15];
const CHEEKS = [
  [0.17, 0.52, 0.2, 0.2],
  [0.63, 0.52, 0.2, 0.2],
];

/** Shrink an RGBA frame to an evenly lit grey image. */
export function toGray(rgba, width, height, targetWidth = DETECT_WIDTH) {
  const scale = width / targetWidth;
  const w = targetWidth;
  const h = Math.floor(height / scale);
  const gray = new Uint8Array(w * h);
  const counts = new Uint32Array(256);
  for (let y = 0; y < h; y++) {
    const y0 = Math.floor(y * scale);
    const y1 = Math.min(height - 1, Math.floor((y + 0.5) * scale));
    for (let x = 0; x < w; x++) {
      const x0 = Math.floor(x * scale);
      const x1 = Math.min(width - 1, Math.floor((x + 0.5) * scale));
      let sum = 0;
      for (const at of [y0 * width + x0, y0 * width + x1, y1 * width + x0, y1 * width + x1]) {
        sum += 0.299 * rgba[4 * at] + 0.587 * rgba[4 * at + 1] + 0.114 * rgba[4 * at + 2];
      }
      counts[(gray[y * w + x] = Math.round(sum / 4))]++;
    }
  }
  // Histogram equalisation, so dim and bright rooms look alike.
  const map = new Uint8Array(256);
  const first = counts.find((n) => n > 0);
  for (let i = 0, total = 0; i < 256; i++) {
    total += counts[i];
    map[i] = Math.round((255 * Math.max(0, total - first)) / Math.max(1, w * h - first));
  }
  for (let i = 0; i < gray.length; i++) gray[i] = map[gray[i]];
  return { gray, width: w, height: h, scale };
}

function shrink(image, factor) {
  const w = Math.round(image.width / factor);
  const h = Math.round(image.height / factor);
  const out = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    const sy = Math.min(image.height - 1.001, Math.max(0, (y + 0.5) * factor - 0.5));
    const y0 = Math.floor(sy);
    const fy = sy - y0;
    for (let x = 0; x < w; x++) {
      const sx = Math.min(image.width - 1.001, Math.max(0, (x + 0.5) * factor - 0.5));
      const x0 = Math.floor(sx);
      const fx = sx - x0;
      const at = y0 * image.width + x0;
      const top = image.gray[at] * (1 - fx) + image.gray[at + 1] * fx;
      const below = image.gray[at + image.width] * (1 - fx) + image.gray[at + image.width + 1] * fx;
      out[y * w + x] = Math.round(top * (1 - fy) + below * fy);
    }
  }
  return { gray: out, width: w, height: h };
}

/** Summed-area tables: any rectangle's total in four lookups. */
function integrals({ gray, width, height }) {
  const stride = width + 1;
  const sum = new Float64Array(stride * (height + 1));
  const squares = new Float64Array(stride * (height + 1));
  for (let y = 0; y < height; y++) {
    let row = 0;
    let rowSquares = 0;
    for (let x = 0; x < width; x++) {
      const v = gray[y * width + x];
      row += v;
      rowSquares += v * v;
      const at = (y + 1) * stride + x + 1;
      sum[at] = sum[at - stride] + row;
      squares[at] = squares[at - stride] + rowSquares;
    }
  }
  return { sum, squares, stride };
}

function isFace(sum, squares, stride, origin) {
  const area = (WINDOW - 2) ** 2;
  const a = origin + stride + 1;
  const b = a + WINDOW - 2;
  const c = a + stride * (WINDOW - 2);
  const d = c + WINDOW - 2;
  const total = sum[a] - sum[b] - sum[c] + sum[d];
  const spread = area * (squares[a] - squares[b] - squares[c] + squares[d]) - total * total;
  if (spread <= 0) return false;
  const norm = 1 / Math.sqrt(spread);
  for (const [threshold, stumps] of STAGES) {
    let score = 0;
    for (const s of stumps) {
      let value = 0;
      for (let i = 3; i < s.length; i += 5) {
        const p = origin + s[i + 1] * stride + s[i];
        const q = p + s[i + 3] * stride;
        value += s[i + 4] * (sum[p] - sum[p + s[i + 2]] - sum[q] + sum[q + s[i + 2]]);
      }
      score += value * norm < s[0] ? s[1] : s[2];
    }
    if (score < threshold) return false;
  }
  return true;
}

/** A real face triggers many overlapping windows, so link similar ones and
    average each group. Lone hits are mistakes. */
function group(hits, minimum = 5) {
  const similar = (a, b) => {
    const slack = 0.2 * Math.min(a[2], b[2]);
    return (
      Math.abs(a[0] - b[0]) <= slack &&
      Math.abs(a[1] - b[1]) <= slack &&
      Math.abs(a[0] + a[2] - b[0] - b[2]) <= slack &&
      Math.abs(a[1] + a[3] - b[1] - b[3]) <= slack
    );
  };
  const faces = [];
  const waiting = new Set(hits);
  for (const hit of waiting) {
    waiting.delete(hit);
    const members = [hit];
    for (const member of members) {
      for (const other of waiting) {
        if (similar(member, other)) {
          waiting.delete(other);
          members.push(other);
        }
      }
    }
    if (members.length > minimum) {
      faces.push([0, 1, 2, 3].map((i) => members.reduce((s, m) => s + m[i], 0) / members.length));
    }
  }
  return faces;
}

/** Largest face as [x, y, width, height] in frame pixels, or null. Knowing
    where it was `last` time makes the search several times quicker. */
export function detectFace(rgba, width, height, last = null) {
  const image = toGray(rgba, width, height, Math.min(DETECT_WIDTH, width));
  const near = last && last.map((v) => v / image.scale);
  const hits = [];
  for (let size = MIN_FACE; size <= Math.min(image.width, image.height); size *= 1.1) {
    if (near && (size < 0.7 * near[2] || size > 1.4 * near[2])) continue;
    const factor = size / WINDOW;
    const small = shrink(image, factor);
    const { sum, squares, stride } = integrals(small);
    let [left, top, right, bottom] = [0, 0, small.width - WINDOW, small.height - WINDOW];
    if (near) {
      const reach = 0.35 * near[2];
      left = Math.max(left, Math.floor((near[0] - reach) / factor));
      top = Math.max(top, Math.floor((near[1] - reach) / factor));
      right = Math.min(right, Math.ceil((near[0] + reach) / factor));
      bottom = Math.min(bottom, Math.ceil((near[1] + reach) / factor));
    }
    for (let y = top; y <= bottom; y++) {
      for (let x = left; x <= right; x++) {
        if (isFace(sum, squares, stride, y * stride + x)) {
          hits.push([x * factor, y * factor, size, size]);
        }
      }
    }
  }
  const faces = group(hits);
  if (!faces.length) return null;
  return faces.reduce((a, b) => (b[2] > a[2] ? b : a)).map((v) => v * image.scale);
}

export class FaceTracker {
  constructor(detectEvery = 0.3, smoothing = 0.4) {
    Object.assign(this, { detectEvery, smoothing, last: -Infinity, misses: 0, box: null });
  }

  update(rgba, width, height, time) {
    if (time - this.last >= this.detectEvery) {
      this.last = time;
      const found = detectFace(rgba, width, height, this.misses ? null : this.box);
      if (found) {
        this.misses = 0;
        // Detection jitters by a pixel or two even for a still head. Ignore that,
        // since a shifting skin area changes colour and looks like a pulse.
        const shift = this.box && Math.max(...found.map((v, i) => Math.abs(v - this.box[i])));
        if (!this.box) this.box = found;
        else if (shift > 0.05 * this.box[2]) {
          this.box = this.box.map((v, i) => v + this.smoothing * (found[i] - v));
        }
      } else if (++this.misses >= 4) {
        this.box = null;
      }
    }
    return this.box && this.box.map(Math.round);
  }
}

const place = ([x, y, w, h], [fx, fy, fw, fh]) =>
  [x + fx * w, y + fy * h, fw * w, fh * h].map(Math.floor);

export function skinBoxes(face, withForehead = true) {
  return (withForehead ? [FOREHEAD, ...CHEEKS] : CHEEKS).map((area) => place(face, area));
}

/** Mean [r, g, b] over several boxes. */
export function meanColour(rgba, width, height, boxes) {
  let r = 0, g = 0, b = 0, n = 0;
  for (const [x, y, w, h] of boxes) {
    for (let j = Math.max(0, y); j < Math.min(height, y + h); j++) {
      for (let i = Math.max(0, x); i < Math.min(width, x + w); i++) {
        const at = 4 * (j * width + i);
        r += rgba[at];
        g += rgba[at + 1];
        b += rgba[at + 2];
        n++;
      }
    }
  }
  return n ? [r / n, g / n, b / n] : null;
}

/** Hair, a cap or a headscarf may cover the forehead. Compare its colour with
    the cheeks, ignoring brightness, and leave it out if it isn't skin. */
export function foreheadIsSkin(rgba, width, height, face) {
  const forehead = meanColour(rgba, width, height, [place(face, FOREHEAD)]);
  const cheeks = meanColour(rgba, width, height, skinBoxes(face, false));
  if (!forehead || !cheeks) return false;
  const total = (c) => c[0] + c[1] + c[2] + 1;
  const hue = Math.max(...forehead.map((v, i) => Math.abs(v / total(forehead) - cheeks[i] / total(cheeks))));
  const light = total(forehead) / total(cheeks);
  return hue < 0.04 && light > 0.6 && light < 1.6;
}

const overlap = (a, b) =>
  a[0] < b[0] + b[2] && b[0] < a[0] + a[2] && a[1] < b[1] + b[3] && b[1] < a[1] + a[3];

/** Boxes the person may cover: head with hair, then shoulders downwards. */
function personBoxes([x, y, w, h], width, height) {
  const top = y - 0.35 * h;
  const shoulders = y + 1.05 * h;
  return [
    [x - 0.25 * w, top, 1.5 * w, shoulders - top],
    [0, shoulders, width, height - shoulders],
  ];
}

/** Chooses a plain bit of background and sticks with it. */
export class WallPatch {
  box = null;

  /** Returns true when the patch changed, so old samples must go. */
  update(rgba, width, height, face) {
    const person = personBoxes(face, width, height);
    if (this.box && !person.some((part) => overlap(this.box, part))) return false;
    const before = this.box;
    this.box = this.choose(rgba, width, height, person);
    return this.box !== before;
  }

  choose(rgba, width, height, person) {
    const size = Math.floor(Math.max(width, height) / 9);
    let best = null;
    let least = Infinity;
    for (let y = 4; y + size < 0.75 * height; y += size / 2) {
      for (let k = 0; k <= 12; k++) {
        const x = 4 + (k / 12) * (width - size - 8);
        const box = [Math.floor(x), Math.floor(y), size, size];
        if (person.some((part) => overlap(box, part))) continue;
        let sum = 0, squares = 0;
        for (let j = box[1]; j < box[1] + size; j++) {
          for (let i = box[0]; i < box[0] + size; i++) {
            const v = rgba[4 * (j * width + i) + 1];
            sum += v;
            squares += v * v;
          }
        }
        const mean = sum / size ** 2;
        const texture = squares / size ** 2 - mean * mean;
        if (mean > 30 && mean < 245 && texture < least) {
          best = box;
          least = texture;
        }
      }
    }
    return best;
  }
}
