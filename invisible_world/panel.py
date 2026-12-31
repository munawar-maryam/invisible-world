"""Draws the side panel and the on-video markings."""

from __future__ import annotations

import cv2
import numpy as np

from .face import Box, skin_boxes
from .monitor import PulseReading
from .trust import Verdict
from .vibration import VibrationReading

WIDTH = 380
BACKGROUND = (26, 22, 20)
LINE = (62, 54, 50)
TEXT = (238, 234, 230)
MUTED = (168, 158, 150)
GOOD = (140, 205, 110)
BAD = (105, 110, 245)
WAIT = (90, 190, 245)
VERDICT_COLOUR = {Verdict.TRUSTED: GOOD, Verdict.REJECTED: BAD, Verdict.MEASURING: WAIT}


def _write(image, text, x, y, scale=0.45, colour=TEXT, weight=1) -> None:
    cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, colour, weight, cv2.LINE_AA)


def _plot(image, wave: np.ndarray, box: Box, colour, limit: float | None = None) -> None:
    x, y, w, h = box
    cv2.rectangle(image, (x, y), (x + w, y + h), LINE, 1)
    if len(wave) < 2:
        return
    limit = limit or max(float(np.abs(wave).max()), 1e-9)
    xs = np.linspace(x + 4, x + w - 4, len(wave))
    ys = y + h / 2 - np.clip(wave / limit, -1, 1) * (h / 2 - 5)
    points = np.stack([xs, ys], axis=1).round().astype(np.int32)
    cv2.polylines(image, [points], False, colour, 1, cv2.LINE_AA)


def _mark(image, x: int, y: int, passed: bool | None) -> None:
    """Tick, cross or dot: the state never depends on colour alone."""
    if passed is None:
        cv2.circle(image, (x + 5, y - 5), 3, WAIT, -1, cv2.LINE_AA)
    elif passed:
        points = np.array([(x, y - 5), (x + 4, y - 1), (x + 11, y - 10)], np.int32)
        cv2.polylines(image, [points], False, GOOD, 2, cv2.LINE_AA)
    else:
        cv2.line(image, (x, y - 10), (x + 10, y), BAD, 2, cv2.LINE_AA)
        cv2.line(image, (x + 10, y - 10), (x, y), BAD, 2, cv2.LINE_AA)


def new_panel(height: int, title: str) -> np.ndarray:
    panel = np.full((height, WIDTH, 3), BACKGROUND, np.uint8)
    _write(panel, title, 20, 32, 0.6, TEXT, 1)
    return panel


def draw_pulse(panel: np.ndarray, reading: PulseReading, show_checks: bool = True) -> None:
    report = reading.report
    colour = VERDICT_COLOUR[report.verdict]
    bpm = reading.trusted_bpm
    _write(panel, f"{bpm:.0f}" if bpm else "--", 20, 92, 1.7, TEXT, 3)
    _write(panel, "BPM", 122, 92, 0.55, MUTED)
    _write(panel, report.verdict.value, 185, 66, 0.55, colour, 1)
    _write(panel, "Can you trust this?", 185, 90, 0.42, MUTED)

    # Same vertical scale for both, so the comparison is fair.
    wave = reading.wave
    limit = max(float(np.abs(wave).max()), 1e-9) if len(wave) else None
    _write(panel, "Face", 20, 118, 0.4, MUTED)
    _plot(panel, wave, (64, 104, WIDTH - 84, 54), colour, limit)
    _write(panel, "Wall", 20, 176, 0.4, MUTED)
    _plot(panel, reading.wall_wave, (64, 162, WIDTH - 84, 34), MUTED, limit)

    if not show_checks:
        _write(panel, report.reason, 20, 226, 0.45, colour)
        return
    y = 224
    for check in report.checks:
        _mark(panel, 20, y, check.passed)
        _write(panel, check.name, 42, y, 0.43, TEXT)
        _write(panel, check.detail, 42, y + 15, 0.38, MUTED)
        y += 32


def draw_vibration(panel: np.ndarray, reading: VibrationReading, rate: float) -> None:
    colour = GOOD if reading.trusted else WAIT
    shown = reading.frequency if reading.trusted else None
    _write(panel, f"{shown:.1f}" if shown else "--", 20, 92, 1.7, TEXT, 3)
    _write(panel, "Hz", 135, 92, 0.55, MUTED)
    _write(panel, "TRUSTED" if reading.trusted else "NO READING", 205, 66, 0.55, colour, 1)
    _write(panel, reading.detail, 20, 128, 0.42, TEXT)
    _write(panel, f"Movement: {reading.movement:.2f} pixels (RMS)", 20, 156, 0.42, MUTED)
    _write(panel, "Drag a box on the video to choose an object.", 20, 204, 0.42, TEXT)
    _write(panel, f"At {rate:.0f} FPS, only vibrations under {rate / 2:.0f} Hz", 20, 240, 0.42, WAIT)
    _write(panel, "are real. Faster ones show up as a false,", 20, 258, 0.42, WAIT)
    _write(panel, "slower rhythm (most engines, many fans).", 20, 276, 0.42, WAIT)


def draw_footer(panel: np.ndarray, rate: float, gain: float | None, recording: bool) -> None:
    height = panel.shape[0]
    cv2.line(panel, (20, height - 38), (WIDTH - 20, height - 38), LINE, 1)
    _write(panel, "1-4 mode   +/- gain   T checks   R rec   Q quit", 20, height - 21, 0.38, MUTED)
    status = f"{rate:.0f} FPS"
    if gain is not None:
        status += f"   gain x{gain:.0f}"
    _write(panel, status, 20, height - 6, 0.38, MUTED)
    if recording:
        cv2.circle(panel, (WIDTH - 54, height - 10), 4, BAD, -1, cv2.LINE_AA)
        _write(panel, "REC", WIDTH - 45, height - 6, 0.38, BAD)


def _label(image, text: str, x: int, y: int) -> None:
    _write(image, text, x, y, 0.42, (0, 0, 0), 3)
    _write(image, text, x, y, 0.42, (255, 255, 255), 1)


def mark_pulse_areas(video: np.ndarray, reading: PulseReading) -> None:
    if reading.face is not None:
        for x, y, w, h in skin_boxes(reading.face):
            cv2.rectangle(video, (x, y), (x + w, y + h), GOOD, 1)
        _label(video, "skin", reading.face[0], max(14, reading.face[1] - 8))
    if reading.wall is not None:
        x, y, w, h = reading.wall
        cv2.rectangle(video, (x, y), (x + w, y + h), WAIT, 1)
        _label(video, "wall test", x, max(14, y - 6))


def mark_box(video: np.ndarray, box: Box | None) -> None:
    if box is not None:
        x, y, w, h = box
        cv2.rectangle(video, (x, y), (x + w, y + h), WAIT, 1)
