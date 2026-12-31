// Grows the figure of blood vessels on the start screen: docs/vessels.js.
// Run:  node tools/grow_vessels.mjs
//
// This is the "space colonisation" algorithm (Runions et al., 2005), made for
// leaf veins and trees. Points scattered through the body each pull the nearest
// branch towards them, and disappear once a branch arrives.

import { writeFileSync } from "node:fs";

let seed = 7;
const random = () => (seed = (seed * 16807) % 2147483647) / 2147483647;

const WIDTH = 800;
const HEIGHT = 900;
const HEART = [425, 800];
const STEP = 5;
const BANDS = 7;

const oval = (cx, cy, rx, ry) => (x, y) => ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 < 1;
const skull = oval(400, 232, 150, 178);
const jaw = oval(400, 322, 134, 166);
const ears = [oval(248, 285, 19, 46), oval(552, 285, 19, 46)];
const holes = [oval(334, 262, 36, 17), oval(466, 262, 36, 17), oval(400, 408, 48, 13)];

function shoulderLine(x) {
  const out = Math.abs(x - 400);
  if (out < 78) return 440;
  return 560 + 125 * Math.min(1, (out - 78) / 242) ** 0.8 + (out > 320 ? ((out - 320) / 60) ** 2 * 90 : 0);
}
const body = (x, y) =>
  skull(x, y) || jaw(x, y) || ears.some((e) => e(x, y)) ||
  (y > 440 && y < 560 && Math.abs(x - 400) < 78 + ((y - 440) / 120) ** 4 * 22) ||
  (y >= shoulderLine(x) && y < HEIGHT && Math.abs(x - 400) < 392);
const inside = (x, y) => body(x, y) && !holes.some((h) => h(x, y));

/** Is this point close to the outline (or an eye or the mouth)? */
const nearEdge = (x, y) =>
  [[9, 0], [-9, 0], [0, 9], [0, -9]].some(([dx, dy]) => !inside(x + dx, y + dy) && y < HEIGHT - 12);

function scatter(count) {
  const points = [];
  while (points.length < count) {
    const p = [random() * WIDTH, random() * HEIGHT];
    if (!inside(...p)) continue;
    // Extra points on the outline make the face readable; fewer in the chest.
    const lowerFace = p[1] > 320 && p[1] < 490 && jaw(...p);
    const keep = nearEdge(...p) ? 1 : p[1] > 560 ? 0.2 : lowerFace ? 0.6 : 0.3;
    if (random() < keep) points.push(p);
  }
  // Rings of extra points draw the rims of the eyes and the lips.
  for (const [cx, cy, rx, ry, n] of [[334, 262, 40, 21, 60], [466, 262, 40, 21, 60], [400, 408, 52, 17, 60]]) {
    for (let i = 0; i < n; i++) {
      const a = (2 * Math.PI * i) / n;
      points.push([cx + (rx + 3 * random()) * Math.cos(a), cy + (ry + 3 * random()) * Math.sin(a)]);
    }
  }
  return points;
}

function grow(trunk, forks, count) {
  const nodes = trunk.map((p, i) => ({ p, parent: i - 1, depth: i, pull: [0, 0], n: 0 }));
  for (const fork of forks) {
    fork.forEach((p, i) => {
      const parent = i ? nodes.length - 1 : trunk.length - 1;
      nodes.push({ p, parent, depth: nodes[parent].depth + 1, pull: [0, 0], n: 0 });
    });
  }
  let points = scatter(count);
  const cell = 40;
  const grid = new Map();
  const key = (x, y) => Math.floor(x / cell) * 1000 + Math.floor(y / cell);
  const file = (i) => {
    const k = key(...nodes[i].p);
    if (!grid.has(k)) grid.set(k, []);
    grid.get(k).push(i);
  };
  nodes.forEach((_, i) => file(i));
  for (let round = 0; round < 400 && points.length; round++) {
    const active = new Set();
    points = points.filter(([x, y]) => {
      let best = -1, least = Infinity;
      const reach = round < 60 ? 5 : 3;
      for (let i = -reach; i <= reach; i++) {
        for (let j = -reach; j <= reach; j++) {
          for (const n of grid.get(key(x + i * cell, y + j * cell)) ?? []) {
            const d = (nodes[n].p[0] - x) ** 2 + (nodes[n].p[1] - y) ** 2;
            if (d < least) [best, least] = [n, d];
          }
        }
      }
      if (best < 0) return true;
      if (least < 9 ** 2) return false;
      const node = nodes[best];
      const length = Math.sqrt(least);
      node.pull[0] += (x - node.p[0]) / length;
      node.pull[1] += (y - node.p[1]) / length;
      active.add(best);
      return true;
    });
    if (!active.size) break;
    for (const i of active) {
      const node = nodes[i];
      const angle = Math.atan2(node.pull[1], node.pull[0]) + (random() - 0.5) * 0.7;
      node.pull = [0, 0];
      if (++node.n > 6) continue;
      const p = [node.p[0] + STEP * Math.cos(angle), node.p[1] + STEP * Math.sin(angle)];
      if (!inside(...p)) continue;
      nodes.push({ p, parent: i, depth: node.depth + 1, pull: [0, 0], n: 0 });
      file(nodes.length - 1);
    }
  }
  return nodes;
}

/** Murray's law: a parent vessel's radius cubed is the sum of its children's. */
function toPaths(nodes) {
  const flow = nodes.map(() => 0);
  const children = nodes.map(() => []);
  for (let i = nodes.length - 1; i >= 0; i--) {
    if (!children[i].length) flow[i] = 1;
    const { parent } = nodes[i];
    if (parent >= 0) {
      flow[parent] += flow[i];
      children[parent].push(i);
    }
  }
  const deepest = Math.max(...nodes.map((n) => n.depth));
  const width = (i) => Math.max(0.8, Math.min(13, 0.95 * flow[i] ** (1 / 2.6)));
  const step = (w) => (w < 1.2 ? 0.8 : w < 3 ? Math.round(w * 2) / 2 : Math.round(w));
  const groups = new Map();
  const point = (i) => nodes[i].p.map(Math.round).join(" ");
  const walk = [[0, null]];
  while (walk.length) {
    let [i, from] = walk.pop();
    const style = (k) => `${step(width(k))}|${Math.min(BANDS - 1, Math.floor((BANDS * nodes[k].depth) / (deepest * 0.8)))}`;
    const own = style(i);
    let d = from === null ? `M${point(i)}` : `M${point(from)}L${point(i)}`;
    for (let run = 1; children[i].length; run++) {
      const [main, ...rest] = [...children[i]].sort((a, b) => flow[b] - flow[a]);
      for (const other of rest) walk.push([other, i]);
      if (style(main) !== own) {
        d += `L${point(i)}`;
        walk.push([main, i]);
        break;
      }
      i = main;
      if (run % 2 === 0 || !children[i].length) d += `L${point(i)}`;
    }
    groups.set(own, (groups.get(own) ?? "") + d);
  }
  return [...groups].map(([style, d]) => [...style.split("|").map(Number), d]);
}

const line = (points) => {
  const out = [];
  points.slice(1).forEach((b, i) => {
    const a = points[i];
    const n = Math.ceil(Math.hypot(b[0] - a[0], b[1] - a[1]) / STEP);
    for (let k = 0; k < n; k++) out.push([a[0] + ((b[0] - a[0]) * k) / n, a[1] + ((b[1] - a[1]) * k) / n]);
  });
  return out;
};

const [hx, hy] = HEART;
const arteries = toPaths(
  grow(line([[hx, hy], [hx + 2, hy - 70], [hx - 12, hy - 105], [400, 690]]), [
    line([[400, 690], [374, 640], [362, 560], [350, 480], [330, 420]]),
    line([[400, 690], [428, 640], [438, 560], [450, 480], [470, 420]]),
  ], 5600),
);
const veins = toPaths(
  grow(line([[hx - 58, hy], [hx - 58, hy - 80], [372, 700]]), [
    line([[372, 700], [346, 630], [340, 560], [332, 480], [300, 400]]),
    line([[372, 700], [410, 668], [454, 630], [460, 560], [468, 480], [500, 400]]),
  ], 4400),
);

const js = (paths) => `[\n${paths.map((p) => `  ${JSON.stringify(p)}`).join(",\n")}\n]`;
const file = new URL("../docs/vessels.js", import.meta.url);
writeFileSync(
  file,
  `// Generated by tools/grow_vessels.mjs. Each entry: [width, distance from the heart 0-${BANDS - 1}, path].\n` +
    `export const BANDS = ${BANDS};\nexport const ARTERIES = ${js(arteries)};\nexport const VEINS = ${js(veins)};\n`,
);
console.log(arteries.length, veins.length, "paths");
