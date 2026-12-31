// A drawn person with a known pulse, for the demo and the tests.

const PULSE_COLOUR = [0.25, 1.0, 0.5]; // how strongly a heartbeat shows in r, g, b

export const SCENARIOS = {
  normal: { pulse: 0.008, lamp: 0 },
  none: { pulse: 0, lamp: 0 },
  lamp: { pulse: 0, lamp: 0.008 },
};

export class FaceScene {
  constructor({ bpm = 72, width = 640, height = 480, noise = 2, scenario = "normal" } = {}) {
    Object.assign(this, { bpm, width, height, scenario });
    this.draw();
    this.noise = new Float32Array(1 << 17);
    for (let i = 0; i < this.noise.length; i++) {
      this.noise[i] =
        noise * Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(2 * Math.PI * Math.random());
    }
    this.pixels = new Uint8ClampedArray(4 * width * height).fill(255);
  }

  draw() {
    const { width, height } = this;
    const image = new Float32Array(3 * width * height);
    const skin = new Float32Array(width * height);
    const size = Math.min(1, height / 480); // drawn for a 480-pixel-high picture
    const paint = (inside, colour, isSkin = false) => {
      for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) {
          if (!inside(x / size, y / size)) continue;
          image.set(colour, 3 * (y * width + x));
          skin[y * width + x] = isSkin ? 1 : 0;
        }
      }
    };
    const oval = (cx, cy, rx, ry) => (x, y) => ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 <= 1;
    const cx = width / size / 2;
    const cy = (height / size) * 0.46;

    for (let i = 0; i < width * height; i++) {
      const shade = 165 - (25 * (i % width)) / width;
      image.set([shade, shade, shade * 0.95], 3 * i);
    }
    paint(oval(cx, height / size + 30, 175, 130), [44, 98, 112]);
    paint((x, y) => Math.abs(x - cx) < 38 && y > cy + 80 && y < cy + 165, [185, 135, 105], true);
    paint(oval(cx, cy - 25, 108, 128), [50, 40, 35]);
    paint(oval(cx, cy + 8, 90, 120), [205, 155, 125], true);
    for (const side of [-1, 1]) {
      const ex = cx + side * 37;
      paint(oval(ex, cy - 12, 25, 15), [168, 122, 95], true);
      paint(oval(ex, cy - 12, 17, 8), [235, 235, 235]);
      paint(oval(ex, cy - 12, 8, 8), [60, 45, 40]);
      const brow = oval(ex, cy - 27, 26, 9);
      const under = oval(ex, cy - 22, 26, 9);
      paint((x, y) => brow(x, y) && !under(x, y), [55, 45, 40]);
    }
    paint(oval(cx, cy + 42, 15, 6), [160, 115, 90], true);
    paint(oval(cx, cy + 74, 30, 9), [165, 95, 95]);
    paint((x, y) => Math.abs(x - cx) < 27 && Math.abs(y - cy - 74) < 1.2, [110, 60, 60]);

    this.base = soften(image, width, height, 3);
    this.skin = soften(skin, width, height, 1);
  }

  beat(time) {
    const phase = (2 * Math.PI * this.bpm * time) / 60;
    return Math.sin(phase) + 0.3 * Math.sin(2 * phase + 0.6);
  }

  /** RGBA pixels at a moment in time. The same array is reused each call. */
  frame(time) {
    const { base, skin, noise, pixels } = this;
    const { pulse, lamp } = SCENARIOS[this.scenario];
    const beat = this.beat(time);
    const mask = noise.length - 1;
    const [red, green, blue] = PULSE_COLOUR.map((v) => v * beat);
    let n = 0;
    for (let i = 0, p = 0, q = 0; i < skin.length; i++, p += 3, q += 4) {
      if ((i & 1023) === 0) n = Math.floor(Math.random() * noise.length);
      const change = pulse * skin[i] + lamp;
      pixels[q] = base[p] * (1 - change * red) + noise[n++ & mask];
      pixels[q + 1] = base[p + 1] * (1 - change * green) + noise[n++ & mask];
      pixels[q + 2] = base[p + 2] * (1 - change * blue) + noise[n++ & mask];
    }
    return pixels;
  }
}

/** Repeated 1-2-1 blur, so drawn edges look photographed. */
function soften(source, width, height, channels) {
  let from = source;
  for (let pass = 0; pass < 6; pass++) {
    const step = pass % 2 ? channels * width : channels;
    const to = from.slice();
    for (let i = step; i < from.length - step; i++) {
      to[i] = (from[i - step] + 2 * from[i] + from[i + step]) / 4;
    }
    from = to;
  }
  return from;
}
