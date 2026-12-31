// The page: gets frames from the camera or the drawn scene, and shows results.

import { ColourMagnifier, PulseMonitor, TimedBuffer } from "./core.js";
import { FaceScene } from "./scene.js";
import { ARTERIES, BANDS, VEINS } from "./vessels.js";

const $ = (id) => document.getElementById(id);
const PICTURE_SIZE = 480; // longest side in pixels; small enough for older laptops
const INK = "#1b1147";
const picture = $("picture");
const pen = picture.getContext("2d", { willReadFrequently: true });

let monitor = new PulseMonitor();
let magnifier = new ColourMagnifier();
let clock = new TimedBuffer(2);
let stopSource = null; // ends the current camera or demo
let busy = 0; // average milliseconds of work per frame
let revealWhenTrusted = false;
let shownChecks = "";
const IDLE = $("verdict").textContent;

const MESSAGES = {
  searching: "Looking for a face. Look straight at the camera",
  measuring: "Measuring",
  trusted: "Yes. All seven checks pass",
  rejected: "Not yet",
};

function processFrame(image, time) {
  const { data, width, height } = image;
  const began = performance.now();
  clock.push(time, [0]);
  // Always measure the untouched frame, before any magnification.
  const reading = monitor.update(data, width, height, time);
  // Colour flashing on the screen can light up a face in a dim room, so the
  // camera view stays plain until the first trusted reading.
  if (revealWhenTrusted && reading.verdict === "trusted") {
    revealWhenTrusted = false;
    $("magnify").checked = true;
    $("gain").disabled = false;
  }
  if ($("magnify").checked) {
    magnifier.gain = Number($("gain").value);
    magnifier.apply(data, width, height, clock.duration > 0.5 ? clock.rate : 30);
  }
  pen.putImageData(image, 0, 0);
  if ($("areas").checked) markAreas(reading);
  showReading(reading);
  busy += 0.05 * (performance.now() - began - busy);
  monitor.overloaded = busy > 45;
}

function markAreas({ skin, wall }) {
  pen.font = "600 15px Grenze, serif";
  const mark = (box, colour, label) => {
    for (const [width, ink] of [[4, INK], [2, colour]]) {
      pen.lineWidth = width;
      pen.strokeStyle = ink;
      pen.strokeRect(...box);
    }
    if (!label) return;
    const y = box[1] > 24 ? box[1] - 7 : box[1] + box[3] + 18;
    pen.lineWidth = 4;
    pen.lineJoin = "round";
    pen.strokeStyle = INK;
    pen.strokeText(label, box[0], y);
    pen.fillStyle = "#fff";
    pen.fillText(label, box[0], y);
  };
  skin.forEach((box, i) => mark(box, "#ffb3bc", i === 0 && "skin"));
  if (wall) mark(wall, "#a9c0ff", "wall test");
}

let lastWave = null;
function showReading(reading) {
  $("bpm").textContent = reading.bpm ? Math.round(reading.bpm) : "--";
  // The wall test explains the others when it fails, so mention it first.
  const failed = reading.checks.filter((c) => c.passed === false);
  const blocker =
    failed.find((c) => c.name === "Wall test") ?? failed[0] ?? reading.checks.find((c) => c.passed === null);
  const text =
    blocker && reading.verdict !== "trusted"
      ? `${MESSAGES[reading.verdict]}. ${blocker.detail}`
      : MESSAGES[reading.verdict];
  // The heart beats at your rate, and stands still until the reading is trusted.
  const heart = $("heart");
  heart.classList.toggle("beating", Boolean(reading.bpm));
  const beat = reading.bpm ? `${(60 / reading.bpm).toFixed(2)}s` : "";
  if (heart.dataset.beat !== beat) {
    heart.dataset.beat = beat;
    heart.style.setProperty("--beat", beat || "1s");
  }
  const box = $("verdict");
  // Only touch the page when the words change, so screen readers aren't flooded.
  if (box.textContent !== text) box.textContent = text;
  box.dataset.state = reading.verdict;

  const key = JSON.stringify(reading.checks);
  if (key !== shownChecks) {
    shownChecks = key;
    $("checks").replaceChildren(
      ...reading.checks.map(({ name, passed, detail }) => {
        const item = document.createElement("li");
        item.dataset.passed = passed;
        const words = document.createElement("div");
        const small = document.createElement("small");
        small.textContent = detail;
        words.append(name, small);
        item.append(words);
        return item;
      }),
    );
  }
  if (reading.wave !== lastWave) {
    lastWave = reading.wave;
    drawTrace(reading);
  }
}

/** Two traces in the page's two inks, with a faint line for every second. */
function drawTrace({ wave = [], wallWave = [] } = {}) {
  const canvas = $("trace");
  const ratio = window.devicePixelRatio || 1;
  const { clientWidth: width, clientHeight: height } = canvas;
  if (!width) return;
  canvas.width = width * ratio;
  canvas.height = height * ratio;
  const c = canvas.getContext("2d");
  c.scale(ratio, ratio);
  const left = 72;
  const seconds = Math.max(1, monitor.skin.duration);
  c.strokeStyle = "#b9c9cf";
  c.lineWidth = 1;
  c.beginPath();
  for (let s = 0; s <= seconds; s++) {
    const x = Math.round(width - (s / seconds) * (width - left)) - 0.5;
    c.moveTo(x, 0);
    c.lineTo(x, height);
  }
  c.stroke();
  const limit = wave.reduce((most, v) => Math.max(most, Math.abs(v)), 1e-9);
  const line = (values, middle, colour, label) => {
    c.fillStyle = INK;
    c.font = "600 20px Grenze, serif";
    c.fillText(label, 0, middle + 6);
    c.beginPath();
    c.moveTo(left, middle);
    values.forEach((v, i) => {
      const x = left + ((width - left) * i) / (values.length - 1);
      c.lineTo(x, middle - height * 0.23 * Math.max(-1, Math.min(1, v / limit)));
    });
    if (!values.length) c.lineTo(width, middle);
    c.strokeStyle = colour;
    c.lineWidth = 3;
    c.lineJoin = "round";
    c.stroke();
  };
  line(wave, height * 0.26, "#dc2740", "Face");
  line(wallWave, height * 0.76, "#2447b5", "Wall");
}

/** The figure on the start screen: veins, arteries, then one brighter layer per
    distance from the heart, lit in turn so a pulse seems to run outwards. */
function drawBody() {
  const NS = "http://www.w3.org/2000/svg";
  const layer = (vessels, name) => {
    const svg = document.createElementNS(NS, "svg");
    svg.setAttribute("viewBox", "0 0 800 900");
    svg.setAttribute("class", name);
    svg.setAttribute("aria-hidden", "true");
    for (const [width, , d] of vessels) {
      const path = document.createElementNS(NS, "path");
      path.setAttribute("d", d);
      path.setAttribute("stroke-width", width);
      svg.append(path);
    }
    return svg;
  };
  $("body").prepend(
    layer(VEINS, "veins"),
    layer(ARTERIES, "arteries"),
    ...Array.from({ length: BANDS }, (_, band) =>
      layer(ARTERIES.filter((vessel) => vessel[1] === band).map(([w, b, d]) => [w + 2, b, d]), `wave wave-${band}`),
    ),
  );
}

function begin(width, height, isDemo) {
  picture.width = width;
  picture.height = height;
  restart();
  document.body.dataset.mode = "live";
  $("scenarios").hidden = !isDemo;
  drawTrace();
}

function showBloodFlow(now) {
  revealWhenTrusted = !now;
  $("magnify").checked = now;
  $("gain").disabled = !now;
}

function restart() {
  monitor = new PulseMonitor();
  magnifier = new ColourMagnifier();
  clock = new TimedBuffer(2);
}

function stop(message) {
  const hadFocus = $("controls").contains(document.activeElement);
  stopSource?.();
  stopSource = null;
  restart();
  showReading(monitor.reading);
  $("checks").replaceChildren();
  shownChecks = "";
  $("verdict").textContent = IDLE;
  $("verdict").dataset.state = "idle";
  pen.clearRect(0, 0, picture.width, picture.height);
  document.body.dataset.mode = "idle";
  if (message) $("message").textContent = message;
  if (hadFocus) $("camera").focus();
}

const CAMERA_PROBLEMS = {
  NotAllowedError: "Camera access is blocked. Allow it from the icon in the address bar, then press Start camera again.",
  NotFoundError: "No camera found. Plug one in, or try it without a camera.",
  NotReadableError: "Another app is using the camera. Close it, then press Start camera again.",
};

async function startCamera() {
  if (!navigator.mediaDevices?.getUserMedia) {
    $("message").textContent = "This browser can't open the camera here. Open the page in Chrome, Edge, Firefox or Safari.";
    return;
  }
  $("camera").disabled = $("demo").disabled = true;
  $("message").textContent = "Allow the camera when your browser asks.";
  let stream;
  const video = document.createElement("video");
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 30 } },
    });
    video.srcObject = stream;
    video.muted = video.playsInline = true;
    await video.play();
  } catch (error) {
    stream?.getTracks().forEach((track) => track.stop());
    $("message").textContent = CAMERA_PROBLEMS[error.name] ?? `The camera didn't start (${error.name}). Reload the page and try again.`;
    return;
  } finally {
    $("camera").disabled = $("demo").disabled = false;
  }

  let running = true;
  stopSource = () => {
    running = false;
    stream.getTracks().forEach((track) => track.stop());
  };
  stream.getVideoTracks()[0].addEventListener("ended", () => {
    if (running) stop("The camera was disconnected. Press Start camera to try again.");
  });
  const size = () => {
    const shrink = Math.min(1, PICTURE_SIZE / Math.max(video.videoWidth, video.videoHeight));
    return [Math.round(video.videoWidth * shrink), Math.round(video.videoHeight * shrink)];
  };
  begin(...size(), false);
  showBloodFlow(false);

  let lastSeen = -1;
  const handle = (now) => {
    if (!running) return;
    // Without frame callbacks, skip repeats of the same camera frame.
    if (video.requestVideoFrameCallback || video.currentTime !== lastSeen) {
      lastSeen = video.currentTime;
      const [width, height] = size();
      if (width !== picture.width || height !== picture.height) begin(width, height, false); // phone turned
      pen.setTransform(-1, 0, 0, 1, width, 0); // mirror, like a selfie
      pen.drawImage(video, 0, 0, width, height);
      pen.setTransform(1, 0, 0, 1, 0, 0);
      processFrame(pen.getImageData(0, 0, width, height), now / 1000);
    }
    next();
  };
  const next = () =>
    video.requestVideoFrameCallback
      ? video.requestVideoFrameCallback((now, info) => handle(info.captureTime ?? now))
      : requestAnimationFrame(handle);
  next();
}

function startDemo() {
  const scene = new FaceScene({ width: PICTURE_SIZE, height: PICTURE_SIZE * 0.75 });
  let running = true;
  let last = -Infinity;
  stopSource = () => (running = false);
  begin(scene.width, scene.height, true);
  showBloodFlow(true);
  const choose = () => {
    scene.scenario = document.querySelector("[name=scenario]:checked").value;
    restart();
  };
  $("scenarios").onchange = choose;
  choose();
  const handle = (now) => {
    if (!running) return;
    if (now - last >= 32) {
      last = now;
      const pixels = scene.frame(now / 1000).slice();
      processFrame(new ImageData(pixels, scene.width, scene.height), now / 1000);
    }
    requestAnimationFrame(handle);
  };
  requestAnimationFrame(handle);
}

$("camera").addEventListener("click", startCamera);
$("demo").addEventListener("click", startDemo);
$("stop").addEventListener("click", () => stop());
$("magnify").addEventListener("change", (event) => {
  revealWhenTrusted = false;
  $("gain").disabled = !event.target.checked;
  magnifier = new ColourMagnifier();
});
window.addEventListener("resize", () => drawTrace(monitor.reading));
drawBody();
