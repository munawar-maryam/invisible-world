// Run with:  node --test tests/web.test.mjs
import assert from "node:assert/strict";
import { test } from "node:test";

import { ColourMagnifier, PulseMonitor } from "../docs/core.js";
import { detectFace, foreheadIsSkin } from "../docs/face.js";
import { FaceScene } from "../docs/scene.js";

function watch(options, { seconds = 16, change = (pixels) => pixels } = {}) {
  const scene = new FaceScene(options);
  const monitor = new PulseMonitor();
  for (let i = 0; i < seconds * 30; i++) {
    monitor.update(change(scene.frame(i / 30), i / 30), scene.width, scene.height, i / 30);
  }
  return monitor.reading;
}

const failed = (reading) => reading.checks.filter((c) => c.passed === false).map((c) => c.name);

for (const bpm of [50, 72, 95, 130]) {
  test(`reads a known pulse of ${bpm} BPM`, () => {
    const reading = watch({ bpm });
    assert.equal(reading.verdict, "trusted");
    assert.ok(Math.abs(reading.bpm - bpm) < 2, `got ${reading.bpm}`);
  });
}

test("works in a phone's portrait shape", () => {
  const reading = watch({ width: 480, height: 640 });
  assert.equal(reading.verdict, "trusted");
  assert.ok(Math.abs(reading.bpm - 72) < 2);
});

test("a face with no pulse gets no BPM", () => {
  const reading = watch({ scenario: "none" });
  assert.equal(reading.bpm, null);
  assert.ok(failed(reading).includes("Clear rhythm"));
});

test("only the wall test catches a pulsing lamp", () => {
  const reading = watch({ scenario: "lamp" });
  assert.ok(Math.abs(reading.raw - 72) < 2);
  assert.deepEqual(failed(reading), ["Wall test"]);
});

test("rejects a dark picture", () => {
  const dim = (pixels) => pixels.map((v, i) => (i % 4 === 3 ? v : v * 0.2));
  assert.ok(failed(watch({}, { change: dim })).includes("Light"));
});

test("finds no face on a blank wall", () => {
  assert.equal(detectFace(new Uint8ClampedArray(4 * 640 * 480).fill(128), 640, 480), null);
});

test("leaves out a covered forehead", () => {
  const scene = new FaceScene();
  const pixels = scene.frame(0);
  const face = detectFace(pixels, 640, 480).map(Math.round);
  assert.equal(foreheadIsSkin(pixels, 640, 480, face), true);
  for (let y = 0; y < face[1] + 0.3 * face[3]; y++) {
    for (let x = 0; x < 640; x++) pixels.set([40, 70, 130], 4 * (y * 640 + x));
  }
  assert.equal(foreheadIsSkin(pixels, 640, 480, face), false);
});

test("starts again after a long pause", () => {
  const scene = new FaceScene();
  const monitor = new PulseMonitor();
  for (let i = 0; i < 90; i++) monitor.update(scene.frame(i / 30), 640, 480, i / 30);
  monitor.update(scene.frame(20), 640, 480, 20);
  assert.equal(monitor.skin.times.length, 1);
});

test("magnifier makes skin pulse but not the wall", () => {
  const scene = new FaceScene({ noise: 1 });
  const magnifier = new ColourMagnifier();
  const skin = [], wall = [];
  const green = (p, x, y) => {
    let sum = 0;
    for (let j = 0; j < 30; j++) for (let i = 0; i < 30; i++) sum += p[4 * ((y + j) * 640 + x + i) + 1];
    return sum / 900;
  };
  for (let i = 0; i < 240; i++) {
    const pixels = scene.frame(i / 30);
    magnifier.apply(pixels, 640, 480, 30);
    if (i > 120) {
      skin.push(green(pixels, 270, 270));
      wall.push(green(pixels, 30, 50));
    }
  }
  const range = (a) => Math.max(...a) - Math.min(...a);
  assert.ok(range(skin) > 30);
  assert.ok(range(wall) < range(skin) / 5);
});
