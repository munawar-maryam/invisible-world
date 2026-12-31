"""Combines face tracking, pulse extraction and the trust rules."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from . import trust
from .face import Box, FaceTracker, WallPatch, mean_colour, skin_boxes
from .pulse import PULSE_BAND, pos_signal
from .spectrum import Peak, TimedBuffer, find_peak, peak_at

WINDOW_SECONDS = 12.0
UPDATE_SECONDS = 0.5


@dataclass
class PulseReading:
    bpm: float | None = None  # raw estimate, whether or not it is trusted
    report: trust.Report = field(
        default_factory=lambda: trust.judge([trust.Check("Face", None, "Looking for a face")])
    )
    wave: np.ndarray = field(default_factory=lambda: np.zeros(0))
    wall_wave: np.ndarray = field(default_factory=lambda: np.zeros(0))
    face: Box | None = None
    wall: Box | None = None

    @property
    def trusted_bpm(self) -> float | None:
        return self.bpm if self.report.verdict is trust.Verdict.TRUSTED else None


class PulseMonitor:
    def __init__(self) -> None:
        self._tracker = FaceTracker()
        self._wall = WallPatch()
        self._skin = TimedBuffer(WINDOW_SECONDS)
        self._wall_colour = TimedBuffer(WINDOW_SECONDS)
        self._position = TimedBuffer(WINDOW_SECONDS)
        self._recent: deque[float] = deque(maxlen=10)
        self._last_update = -np.inf
        self.reading = PulseReading()

    def reset(self) -> None:
        for buffer in (self._skin, self._wall_colour, self._position):
            buffer.clear()
        self._recent.clear()
        self._last_update = -np.inf
        self.reading = PulseReading()

    def update(self, frame: np.ndarray, time: float) -> PulseReading:
        face = self._tracker.update(frame)
        if face is None:
            if len(self._skin):
                self.reset()
            return self.reading

        if self._wall.update(frame, face):
            self._wall_colour.clear()
        colour = mean_colour(frame, skin_boxes(face))
        if colour is not None:
            self._skin.append(time, colour)
            x, y, w, h = face
            self._position.append(time, (x + w / 2, y + h / 2, w))
        if self._wall.box is not None:
            self._wall_colour.append(time, mean_colour(frame, [self._wall.box]))

        self.reading.face, self.reading.wall = face, self._wall.box
        if time - self._last_update >= UPDATE_SECONDS and len(self._skin) > 8:
            self._last_update = time
            self._analyse()
        return self.reading

    def _analyse(self) -> None:
        colours, rate = self._skin.uniform()
        seconds = self._skin.duration
        face_peak: Peak | None = None
        wall_peak: Peak | None = None
        wave = pos_signal(colours, rate)
        wall_wave = np.zeros(0)
        if seconds >= trust.MIN_SECONDS:
            face_peak = find_peak(wave, rate, PULSE_BAND)
            self._recent.append(face_peak.frequency * 60)
            if self._wall_colour.duration >= trust.MIN_SECONDS:
                wall_colours, wall_rate = self._wall_colour.uniform()
                wall_wave = pos_signal(wall_colours, wall_rate)
                wall_peak = peak_at(wall_wave, wall_rate, PULSE_BAND, face_peak.frequency)

        self.reading.bpm = face_peak.frequency * 60 if face_peak else None
        self.reading.wave, self.reading.wall_wave = wave, wall_wave
        self.reading.report = trust.judge(
            [
                trust.check_duration(seconds),
                trust.check_frame_rate(rate),
                trust.check_light(float(colours[-15:].mean())),
                trust.check_stillness(self._face_travel()),
                trust.check_strength(face_peak),
                trust.check_steadiness(list(self._recent)),
                trust.check_wall(face_peak, wall_peak, self._wall.box is not None),
            ]
        )

    def _face_travel(self) -> float:
        track = self._position.values()
        spans = np.percentile(track[:, :2], 97, axis=0) - np.percentile(track[:, :2], 3, axis=0)
        return float(np.hypot(*spans) / track[:, 2].mean())
