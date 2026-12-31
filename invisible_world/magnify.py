"""Real-time Eulerian video magnification (after Wu et al., 2012).

"Eulerian" means watching fixed pixels rather than following objects. Each
pixel is a signal over time: keep only the changes in a chosen frequency band,
multiply them, and add them back.
"""

from __future__ import annotations

import cv2
import numpy as np


class TemporalBandpass:
    """Band-pass filter applied to every pixel, one frame at a time.

    A second-order recursive (biquad) filter needs only two stored frames, so
    it works live, unlike an FFT over a whole recorded clip.
    """

    def __init__(self, low: float, high: float):
        self.low, self.high = low, high
        self._rate = 0.0
        self._state: tuple[np.ndarray, np.ndarray] | None = None
        self._first: np.ndarray | None = None

    def _design(self, rate: float) -> None:
        self._rate = rate
        high = min(self.high, 0.45 * rate)
        low = min(self.low, 0.5 * high)
        w_low, w_high = (np.tan(np.pi * f / rate) for f in (low, high))
        width, centre = w_high - w_low, w_low * w_high
        a0 = 1 + width + centre
        self._b = np.float32(width / a0)
        self._a1 = np.float32(2 * (centre - 1) / a0)
        self._a2 = np.float32((1 - width + centre) / a0)

    def __call__(self, image: np.ndarray, rate: float) -> np.ndarray:
        if self._first is None or self._first.shape != image.shape:
            # Measuring from the first frame avoids a flash at start-up.
            self._first = image.copy()
            self._state = (np.zeros_like(image), np.zeros_like(image))
            self._rate = 0.0
        if self._rate == 0 or abs(rate - self._rate) > 0.2 * self._rate:
            self._design(rate)
        x = image - self._first
        s1, s2 = self._state
        y = self._b * x + s1
        self._state = (s2 - self._a1 * y, -self._b * x - self._a2 * y)
        return y


class ColourMagnifier:
    """Exaggerates tiny colour changes, such as blood flow."""

    def __init__(self, gain: float = 60.0, band: tuple[float, float] = (0.8, 2.5)):
        self.gain = gain
        self._filter = TemporalBandpass(*band)

    def __call__(self, frame: np.ndarray, rate: float) -> np.ndarray:
        # A pulse is about 0.5 of a pixel level, below the camera's noise.
        # Shrinking the picture averages hundreds of pixels and digs it out.
        height, width = frame.shape[:2]
        # The averaging must happen in float: rounding would erase the pulse.
        small = cv2.resize(
            frame.astype(np.float32), (width // 24, height // 24), interpolation=cv2.INTER_AREA
        )
        change = np.clip(self.gain * self._filter(small, rate), -70, 70)
        change = cv2.resize(change, (width, height), interpolation=cv2.INTER_CUBIC)
        return cv2.add(frame, change, dtype=cv2.CV_8U)


class MotionMagnifier:
    """Exaggerates tiny movements using a Laplacian pyramid."""

    def __init__(
        self,
        gain: float = 12.0,
        band: tuple[float, float] = (0.5, 10.0),
        levels: int = 4,
        cutoff_wavelength: float = 16.0,
    ):
        self.gain = gain
        self.levels = levels
        self.cutoff_wavelength = cutoff_wavelength
        self._filters = [TemporalBandpass(*band) for _ in range(levels)]

    def __call__(self, frame: np.ndarray, rate: float) -> np.ndarray:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
        layers = []
        current = gray
        for _ in range(self.levels):
            smaller = cv2.pyrDown(current)
            size = (current.shape[1], current.shape[0])
            layers.append(current - cv2.pyrUp(smaller, dstsize=size))
            current = smaller

        change = np.zeros_like(current)
        for level in reversed(range(self.levels)):
            layer = layers[level]
            change = cv2.pyrUp(change, dstsize=(layer.shape[1], layer.shape[0]))
            # Fine detail tears apart when pushed too far, so it gets less gain.
            wavelength = 4.0 * 2**level
            gain = self.gain * min(1.0, wavelength / self.cutoff_wavelength)
            change += gain * self._filters[level](layer, rate)
        change = np.clip(change, -120, 120)
        return cv2.add(frame, cv2.merge([change] * 3), dtype=cv2.CV_8U)
