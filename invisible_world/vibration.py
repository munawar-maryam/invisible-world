"""Measures vibrations: where they are, how big, and at what frequency."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .face import Box
from .magnify import TemporalBandpass
from .spectrum import TimedBuffer, find_peak, peak_at

VIBRATION_WINDOW_SECONDS = 6.0
MIN_VIBRATION_SECONDS = 4.0
LOWEST_HZ = 0.8
MIN_MOVEMENT_PX = 0.03
MIN_VIBRATION_SHARE = 0.4


class VibrationMap:
    """Heatmap of movement size, in pixels.

    For a small shift d, brightness changes by about d * gradient. Solving
    that for d in each neighbourhood (least squares) gives real movement, not
    just "this edge has high contrast".
    """

    def __init__(self, band: tuple[float, float] = (0.8, 10.0)):
        self._filter = TemporalBandpass(*band)
        self._energy: np.ndarray | None = None

    def __call__(self, frame: np.ndarray, rate: float) -> np.ndarray:
        """Returns RMS movement in pixels of the full-size frame."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        small = cv2.pyrDown(gray).astype(np.float32)
        small = cv2.GaussianBlur(small, (0, 0), 1.2)
        gx = cv2.Sobel(small, cv2.CV_32F, 1, 0, scale=1 / 8)
        gy = cv2.Sobel(small, cv2.CV_32F, 0, 1, scale=1 / 8)
        slope = gx * gx + gy * gy
        change = self._filter(small, rate) ** 2
        if self._energy is None or self._energy.shape != change.shape:
            self._energy = np.zeros_like(change)
        self._energy += min(1.0, 1.5 / rate) * (change - self._energy)

        size = (0, 0)
        energy = cv2.GaussianBlur(self._energy, size, 6)
        texture = cv2.GaussianBlur(slope, size, 6)
        # The +4 keeps blank areas, where movement can't be seen, near zero.
        # Two axes share the slope but movement is seen along one, hence *2.
        movement = 2 * np.sqrt(2 * energy / (texture + 4.0))
        return cv2.resize(movement, (frame.shape[1], frame.shape[0]))


def paint_heatmap(frame: np.ndarray, movement: np.ndarray, full_scale: float) -> np.ndarray:
    strength = np.clip(movement / full_scale, 0, 1)
    colours = cv2.applyColorMap((strength * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    opacity = cv2.merge([np.clip(strength * 1.6, 0, 0.8).astype(np.float32)] * 3)
    dim = frame.astype(np.float32) * 0.6
    return (dim * (1 - opacity) + colours * opacity).astype(np.uint8)


@dataclass(frozen=True)
class VibrationReading:
    frequency: float | None
    movement: float  # RMS pixels
    trusted: bool
    detail: str


class VibrationMeter:
    """Follows texture inside a box with optical flow and finds its frequency.

    Points are always tracked from one reference frame, so errors don't pile
    up. The rest of the picture is tracked too: if it shakes the same way, the
    camera is what's moving.
    """

    def __init__(self) -> None:
        self.box: Box | None = None
        self._reference: np.ndarray | None = None
        self._inside = self._outside = None
        self._object = TimedBuffer(VIBRATION_WINDOW_SECONDS)
        self._scene = TimedBuffer(VIBRATION_WINDOW_SECONDS)

    def set_box(self, box: Box | None) -> None:
        self.box = box
        self._reference = None
        self._object.clear()
        self._scene.clear()

    def update(self, frame: np.ndarray, time: float) -> VibrationReading:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if self.box is None:
            height, width = gray.shape
            self.set_box((width // 3, height // 3, width // 3, height // 3))
        if self._reference is None:
            self._set_reference(gray)
        moved = self._shift(gray, self._inside)
        if moved is None:
            self.set_box(self.box)
            return VibrationReading(None, 0.0, False, "Nothing to track, pick a textured area")
        self._object.append(time, moved)
        scene = self._shift(gray, self._outside)
        if scene is not None:
            self._scene.append(time, scene)
        return self._analyse()

    def _set_reference(self, gray: np.ndarray) -> None:
        self._reference = gray
        x, y, w, h = self.box
        inside = np.zeros_like(gray)
        inside[y : y + h, x : x + w] = 255
        margin = 20
        outside = np.full_like(gray, 255)
        outside[max(0, y - margin) : y + h + margin, max(0, x - margin) : x + w + margin] = 0
        self._inside = cv2.goodFeaturesToTrack(gray, 40, 0.05, 6, mask=inside)
        self._outside = cv2.goodFeaturesToTrack(gray, 40, 0.05, 12, mask=outside)

    def _shift(self, gray: np.ndarray, points: np.ndarray | None) -> np.ndarray | None:
        if points is None or len(points) < 3:
            return None
        found, status, _ = cv2.calcOpticalFlowPyrLK(
            self._reference, gray, points, None, winSize=(21, 21), maxLevel=2
        )
        good = status.ravel() == 1
        if good.sum() < 3:
            return None
        return np.median((found - points).reshape(-1, 2)[good], axis=0)

    def _analyse(self) -> VibrationReading:
        seconds = self._object.duration
        if seconds < MIN_VIBRATION_SECONDS:
            left = MIN_VIBRATION_SECONDS - seconds
            return VibrationReading(None, 0.0, False, f"Measuring, {left:.0f}s to go")
        track, rate = self._object.uniform()
        band = (LOWEST_HZ, 0.45 * rate)
        centred = track - track.mean(axis=0)
        direction = np.linalg.svd(centred, full_matrices=False)[2][0]
        peak = find_peak(centred @ direction, rate, band)

        if peak.amplitude < MIN_MOVEMENT_PX:
            return VibrationReading(None, peak.amplitude, False, "No clear vibration here")
        if peak.share < MIN_VIBRATION_SHARE:
            return VibrationReading(peak.frequency, peak.amplitude, False, "Movement has no steady rhythm")
        if self._scene.duration >= MIN_VIBRATION_SECONDS:
            scene, scene_rate = self._scene.uniform()
            shake = peak_at(scene @ direction, scene_rate, band, peak.frequency)
            if shake.amplitude > 0.5 * peak.amplitude:
                return VibrationReading(
                    peak.frequency, peak.amplitude, False, "Everything moves: camera is shaking"
                )
        return VibrationReading(
            peak.frequency, peak.amplitude, True, "Background is still, so it's the object"
        )
