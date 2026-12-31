// The page: gets frames from the camera or the drawn scene, and shows results.

import { ColourMagnifier, PulseMonitor, TimedBuffer } from "./core.js";
import { FaceScene } from "./scene.js";

const $ = (id) => document.getElementById(id);
const PICTURE_SIZE = 480; // longest side in pixels; small enough for older laptops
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
  pen.font = "13px sans-serif";
  const mark = (box, colour, label) => {
    pen.lineWidth = 2;
    pen.strokeStyle = colour;
    pen.strokeRect(...box);
    if (!label) return;
    const y = box[1] > 24 ? box[1] - 7 : box[1] + box[3] + 18;
    pen.lineWidth = 4;
    pen.strokeStyle = "#1b2340";
    pen.strokeText(label, box[0], y);
    pen.fillStyle = "#fff";
    pen.fillText(label, box[0], y);
  };
  skin.forEach((box, i) => mark(box, "#7be0c3", i === 0 && "skin"));
  if (wall) mark(wall, "#ffd27a", "wall test");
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

/** Two traces on the squared paper used for heart recordings. */
function drawTrace({ wave = [], wallWave = [] } = {}) {
  const canvas = $("trace");
  const ratio = window.devicePixelRatio || 1;
  const { clientWidth: width, clientHeight: height } = canvas;
  canvas.width = width * ratio;
  canvas.height = height * ratio;
  const c = canvas.getContext("2d");
  c.scale(ratio, ratio);
  for (const [gap, colour] of [[8, "#f8d5d8"], [40, "#eba9af"]]) {
    c.beginPath();
    for (let x = 0.5; x < width; x += gap) c.rect(x, 0, 0, height);
    for (let y = 0.5; y < height; y += gap) c.rect(0, y, width, 0);
    c.strokeStyle = colour;
    c.lineWidth = 1;
    c.stroke();
  }
  const limit = wave.reduce((most, v) => Math.max(most, Math.abs(v)), 1e-9);
  const left = 64;
  const line = (values, middle, reach, colour, label) => {
    c.fillStyle = "#1b2340";
    c.font = "16px 'Gill Sans', 'Trebuchet MS', sans-serif";
    c.fillText(label, 16, middle + 5);
    c.beginPath();
    if (values.length > 1) {
      values.forEach((v, i) => {
        const x = left + ((width - left - 16) * i) / (values.length - 1);
        c.lineTo(x, middle - reach * Math.max(-1, Math.min(1, v / limit)));
      });
    } else {
      c.setLineDash([2, 6]);
      c.moveTo(left, middle);
      c.lineTo(width - 16, middle);
    }
    c.strokeStyle = colour;
    c.lineWidth = 2;
    c.lineJoin = "round";
    c.stroke();
    c.setLineDash([]);
  };
  line(wave, height * 0.27, height * 0.22, "#1b2340", "Face");
  line(wallWave, height * 0.75, height * 0.22, "#6b5a86", "Wall");
}

function begin(width, height, isDemo) {
  picture.width = width;
  picture.height = height;
  restart();
  $("start").hidden = true;
  $("controls").hidden = false;
  $("scenarios").hidden = !isDemo;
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
  $("start").hidden = false;
  $("controls").hidden = true;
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
drawTrace();
