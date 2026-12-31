"""The program itself: reads frames, runs the chosen mode, shows the result."""

from __future__ import annotations

import argparse
import csv
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from . import panel
from .magnify import ColourMagnifier, MotionMagnifier
from .monitor import PulseMonitor
from .spectrum import TimedBuffer
from .synthetic import BeamScene, FaceScene
from .vibration import VibrationMap, VibrationMeter, VibrationReading, paint_heatmap

WINDOW = "Invisible World"
VIDEO_WIDTH = 640
MODES = ("pulse", "blood", "motion", "heatmap")
TITLES = {
    "pulse": "1  Pulse",
    "blood": "2  Blood flow",
    "motion": "3  Motion magnifier",
    "heatmap": "4  Vibration map",
}


class Pipeline:
    """Everything between a raw frame and the finished picture."""

    def __init__(self, mode: str = "pulse"):
        self.monitor = PulseMonitor()
        self.show_checks = True
        self.recording = False
        self._clock = TimedBuffer(2.0)
        self._meter = VibrationMeter()
        self._vibration = VibrationReading(None, 0.0, False, "Starting")
        self.set_mode(mode)

    def set_mode(self, mode: str) -> None:
        self.mode = mode
        # Fresh filters, so a mode never starts with stale history.
        self._colour, self._motion, self._map = ColourMagnifier(), MotionMagnifier(), VibrationMap()
        self._meter.set_box(self._meter.box)
        self.monitor.reset()

    @property
    def _magnifier(self) -> ColourMagnifier | MotionMagnifier | None:
        return {"blood": self._colour, "motion": self._motion}.get(self.mode)

    def change_gain(self, factor: float) -> None:
        if self._magnifier:
            self._magnifier.gain = float(np.clip(self._magnifier.gain * factor, 1, 300))

    def select(self, box: tuple[int, int, int, int]) -> None:
        self._meter.set_box(box)

    @property
    def rate(self) -> float:
        return self._clock.rate if self._clock.duration > 0.5 else 30.0

    def process(self, frame: np.ndarray, now: float) -> np.ndarray:
        self._clock.append(now, 0.0)
        side = panel.new_panel(frame.shape[0], TITLES[self.mode])
        if self.mode in ("pulse", "blood"):
            # Measurements always use the raw frame, never the magnified one.
            reading = self.monitor.update(frame, now)
            video = self._colour(frame, self.rate) if self.mode == "blood" else frame.copy()
            if self.mode == "pulse":
                panel.mark_pulse_areas(video, reading)
            panel.draw_pulse(side, reading, self.show_checks)
        else:
            self._vibration = self._meter.update(frame, now)
            if self.mode == "motion":
                video = self._motion(frame, self.rate)
            else:
                movement = self._map(frame, self.rate)
                scale = max(0.3, float(np.percentile(movement[::4, ::4], 99.5)))
                video = paint_heatmap(frame, movement, scale)
            panel.mark_box(video, self._meter.box)
            panel.draw_vibration(side, self._vibration, self.rate)
        gain = self._magnifier.gain if self._magnifier else None
        panel.draw_footer(side, self.rate, gain, self.recording)
        return np.hstack([video, side])


def resize(frame: np.ndarray) -> np.ndarray:
    height = round(frame.shape[0] * VIDEO_WIDTH / frame.shape[1])
    if frame.shape[1] != VIDEO_WIDTH:
        frame = cv2.resize(frame, (VIDEO_WIDTH, height), interpolation=cv2.INTER_AREA)
    if height < 480:  # widescreen: the side panel needs the room
        above = (480 - height) // 2
        frame = cv2.copyMakeBorder(frame, above, 480 - height - above, 0, 0, cv2.BORDER_CONSTANT)
    return frame


class CameraSource:
    def __init__(self, index: int):
        self._capture = cv2.VideoCapture(index)
        if not self._capture.isOpened():
            raise RuntimeError(
                f"Can't open camera {index}. Close other apps using it, or try --camera 1."
            )
        self._capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self._capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self._start = time.perf_counter()

    def read(self) -> tuple[np.ndarray, float] | None:
        ok, frame = self._capture.read()
        now = time.perf_counter() - self._start
        return (cv2.flip(resize(frame), 1), now) if ok else None

    def close(self) -> None:
        self._capture.release()


class FileSource:
    def __init__(self, path: str):
        self._capture = cv2.VideoCapture(path)
        if not self._capture.isOpened():
            raise RuntimeError(f"Can't open video file: {path}")
        self.rate = self._capture.get(cv2.CAP_PROP_FPS) or 30.0
        self._index = 0

    def read(self) -> tuple[np.ndarray, float] | None:
        ok, frame = self._capture.read()
        if not ok:
            return None
        self._index += 1
        return resize(frame), (self._index - 1) / self.rate

    def close(self) -> None:
        self._capture.release()


class DemoSource:
    """Synthetic scenes, so the app can be tried without a camera."""

    rate = 30.0

    def __init__(self, mode: str):
        self._index = 0
        self.set_mode(mode)

    def set_mode(self, mode: str) -> None:
        self._scene = FaceScene() if mode in ("pulse", "blood") else BeamScene()

    def read(self) -> tuple[np.ndarray, float]:
        frame = self._scene.frame(self._index)
        self._index += 1
        return frame, (self._index - 1) / self.rate

    def close(self) -> None:
        pass


def log_reading(pipeline: Pipeline, path: Path = Path("readings.csv")) -> None:
    """Save a reading. The manual_bpm column is for your own finger count."""
    reading = pipeline.monitor.reading
    new = not path.exists()
    with path.open("a", newline="") as file:
        writer = csv.writer(file)
        if new:
            writer.writerow(["time", "app_bpm", "verdict", "manual_bpm"])
        bpm = f"{reading.bpm:.1f}" if reading.bpm else ""
        now = datetime.now().isoformat(timespec="seconds")
        writer.writerow([now, bpm, reading.report.verdict.value, ""])
    print(f"Saved to {path}. Fill in manual_bpm with your counted pulse.")


def open_writer(path: Path, picture: np.ndarray, rate: float) -> cv2.VideoWriter:
    size = (picture.shape[1], picture.shape[0])
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), rate, size)
    if not writer.isOpened():
        raise RuntimeError(f"Can't write video to {path}")
    return writer


def run_window(source, pipeline: Pipeline) -> None:
    drag: dict = {}
    video_size = [VIDEO_WIDTH, 480]

    def on_mouse(event, x, y, *_):
        x, y = (int(np.clip(v, 0, limit - 1)) for v, limit in zip((x, y), video_size))
        if event == cv2.EVENT_LBUTTONDOWN:
            drag.update(start=(x, y), end=(x, y))
        elif event == cv2.EVENT_MOUSEMOVE and drag:
            drag["end"] = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and drag:
            (x0, y0), (x1, y1) = drag["start"], (x, y)
            drag.clear()
            if abs(x1 - x0) > 20 and abs(y1 - y0) > 20:
                pipeline.select((min(x0, x1), min(y0, y1), abs(x1 - x0), abs(y1 - y0)))

    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WINDOW, on_mouse)
    writer: cv2.VideoWriter | None = None
    started = time.perf_counter()
    try:
        while (item := source.read()) is not None:
            frame, now = item
            video_size[1] = frame.shape[0]
            picture = pipeline.process(frame, now)
            if writer:
                writer.write(picture)
            if drag:
                cv2.rectangle(picture, drag["start"], drag["end"], (255, 255, 255), 1)
            cv2.imshow(WINDOW, picture)

            wait = 1
            if not isinstance(source, CameraSource):  # play files at normal speed
                wait = max(1, int(1000 * (started + now - time.perf_counter())))
            key = cv2.waitKey(wait) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if ord("1") <= key <= ord("4"):
                mode = MODES[key - ord("1")]
                pipeline.set_mode(mode)
                if isinstance(source, DemoSource):
                    source.set_mode(mode)
            elif key in (ord("+"), ord("=")):
                pipeline.change_gain(1.25)
            elif key in (ord("-"), ord("_")):
                pipeline.change_gain(0.8)
            elif key == ord("t"):
                pipeline.show_checks = not pipeline.show_checks
            elif key == ord("l"):
                log_reading(pipeline)
            elif key == ord("s"):
                name = datetime.now().strftime("invisible-%Y%m%d-%H%M%S.png")
                cv2.imwrite(name, picture)
                print(f"Saved {name}")
            elif key == ord("r"):
                if writer:
                    writer.release()
                    writer = None
                    print("Recording saved")
                else:
                    name = datetime.now().strftime("invisible-%Y%m%d-%H%M%S.mp4")
                    writer = open_writer(Path(name), picture, pipeline.rate)
                    print(f"Recording to {name}")
                pipeline.recording = writer is not None
    finally:
        if writer:
            writer.release()
        cv2.destroyAllWindows()


def run_to_file(source, pipeline: Pipeline, output: Path, seconds: float | None) -> None:
    writer = None
    try:
        while (item := source.read()) is not None:
            frame, now = item
            if seconds is not None and now >= seconds:
                break
            picture = pipeline.process(frame, now)
            writer = writer or open_writer(output, picture, source.rate)
            writer.write(picture)
    finally:
        if writer:
            writer.release()
    print(f"Saved {output}")


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="invisible_world", description="See pulses and tiny vibrations through a webcam."
    )
    where = parser.add_mutually_exclusive_group()
    where.add_argument("--camera", type=int, default=0, help="camera number (default 0)")
    where.add_argument("--video", help="use a video file instead of the camera")
    where.add_argument("--demo", action="store_true", help="use a synthetic scene, no camera")
    parser.add_argument("--mode", choices=MODES, default="pulse")
    parser.add_argument("--output", type=Path, help="save to this .mp4 without opening a window")
    parser.add_argument("--seconds", type=float, help="with --output, stop after this long")
    options = parser.parse_args(arguments)
    if options.output and not (options.video or options.demo):
        parser.error("--output needs --video or --demo")
    if options.output and options.demo and options.seconds is None:
        options.seconds = 20.0

    try:
        if options.demo:
            source = DemoSource(options.mode)
        elif options.video:
            source = FileSource(options.video)
        else:
            source = CameraSource(options.camera)
        try:
            pipeline = Pipeline(options.mode)
            if options.demo:
                pipeline.select((400, 205, 140, 70))
            if options.output:
                run_to_file(source, pipeline, options.output, options.seconds)
            else:
                run_window(source, pipeline)
        finally:
            source.close()
    except RuntimeError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0
