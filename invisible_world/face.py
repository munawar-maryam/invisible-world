"""Finds the face, the skin to measure, and a patch of background."""

from __future__ import annotations

import cv2
import numpy as np

Box = tuple[int, int, int, int]  # x, y, width, height

# Skin areas as fractions of the face box: forehead, then the two cheeks.
# They avoid the eyes and mouth, which move on their own.
SKIN_AREAS = (
    (0.30, 0.08, 0.40, 0.15),
    (0.17, 0.52, 0.20, 0.20),
    (0.63, 0.52, 0.20, 0.20),
)


class FaceTracker:
    """Haar-cascade detection every few frames, with smoothing in between."""

    def __init__(self, detect_every: int = 5, smoothing: float = 0.25):
        path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self._cascade = cv2.CascadeClassifier(path)
        self._detect_every = detect_every
        self._smoothing = smoothing
        self._frame_number = 0
        self._misses = 0
        self._box: np.ndarray | None = None

    def update(self, frame: np.ndarray) -> Box | None:
        if self._frame_number % self._detect_every == 0:
            self._detect(frame)
        self._frame_number += 1
        if self._box is None:
            return None
        return tuple(round(v) for v in self._box)

    def _detect(self, frame: np.ndarray) -> None:
        scale = 320 / frame.shape[1]
        small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        gray = cv2.equalizeHist(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
        faces = self._cascade.detectMultiScale(gray, 1.1, 5, minSize=(50, 50))
        if len(faces) == 0:
            self._misses += 1
            if self._misses >= 6:
                self._box = None
            return
        self._misses = 0
        found = max(faces, key=lambda f: f[2] * f[3]) / scale
        if self._box is None:
            self._box = found
        else:
            self._box = self._box + self._smoothing * (found - self._box)


def skin_boxes(face: Box) -> list[Box]:
    x, y, w, h = face
    return [
        (int(x + fx * w), int(y + fy * h), int(fw * w), int(fh * h))
        for fx, fy, fw, fh in SKIN_AREAS
    ]


def crop(frame: np.ndarray, box: Box) -> np.ndarray:
    x, y, w, h = box
    return frame[max(0, y) : max(0, y + h), max(0, x) : max(0, x + w)]


def mean_colour(frame: np.ndarray, boxes: list[Box]) -> np.ndarray | None:
    pixels = [crop(frame, box).reshape(-1, 3) for box in boxes]
    pixels = np.concatenate(pixels)
    return pixels.mean(axis=0) if len(pixels) else None


def _overlaps(a: Box, b: Box) -> bool:
    return (
        a[0] < b[0] + b[2]
        and b[0] < a[0] + a[2]
        and a[1] < b[1] + b[3]
        and b[1] < a[1] + a[3]
    )


def person_area(face: Box, frame_height: int) -> Box:
    """A generous box around the head and shoulders."""
    x, y, w, h = face
    top = int(y - 0.35 * h)
    return int(x - 0.35 * w), top, int(1.7 * w), frame_height - top


class WallPatch:
    """Chooses a plain bit of background and sticks with it."""

    def __init__(self) -> None:
        self.box: Box | None = None

    def update(self, frame: np.ndarray, face: Box) -> bool:
        """Returns True when the patch changed, so old samples must go."""
        height, _width = frame.shape[:2]
        person = person_area(face, height)
        if self.box is not None and not _overlaps(self.box, person):
            return False
        previous = self.box
        self.box = self._choose(frame, person)
        return self.box != previous

    @staticmethod
    def _choose(frame: np.ndarray, person: Box) -> Box | None:
        height, width = frame.shape[:2]
        w, h = width // 8, height // 6
        best, best_texture = None, np.inf
        for y in (h // 4, h // 4 + h, h // 4 + 2 * h):
            for x in (w // 8, width - w - w // 8):
                box = (x, y, w, h)
                pixels = cv2.cvtColor(crop(frame, box), cv2.COLOR_BGR2GRAY)
                if _overlaps(box, person) or not 30 < pixels.mean() < 245:
                    continue
                texture = pixels.std()
                if texture < best_texture:
                    best, best_texture = box, texture
        return best
