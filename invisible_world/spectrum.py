"""Frequency analysis shared by the pulse and vibration modes."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

# Half-width of the window counted as "the peak". A Hann-windowed 12 s
# recording smears a pure tone over about this much of the spectrum.
PEAK_HALF_WIDTH_HZ = 0.17


@dataclass(frozen=True)
class Peak:
    frequency: float  # Hz
    share: float  # fraction of the in-band power that sits in the peak, 0..1
    amplitude: float  # RMS of the signal inside the peak, in input units


class TimedBuffer:
    """Keeps the last `seconds` of samples together with their timestamps."""

    def __init__(self, seconds: float):
        self.seconds = seconds
        self._times: deque[float] = deque()
        self._values: deque[np.ndarray] = deque()

    def append(self, time: float, value) -> None:
        self._times.append(time)
        self._values.append(np.asarray(value, dtype=np.float64))
        while time - self._times[0] > self.seconds:
            self._times.popleft()
            self._values.popleft()

    def clear(self) -> None:
        self._times.clear()
        self._values.clear()

    def __len__(self) -> int:
        return len(self._times)

    @property
    def duration(self) -> float:
        return self._times[-1] - self._times[0] if len(self._times) > 1 else 0.0

    @property
    def rate(self) -> float:
        return (len(self._times) - 1) / self.duration if self.duration > 0 else 0.0

    def values(self) -> np.ndarray:
        return np.array(self._values)

    def uniform(self) -> tuple[np.ndarray, float]:
        """Resample onto an even time grid. Webcams deliver frames unevenly,
        and an FFT assumes they are even. Returns (samples, sample_rate)."""
        rate = self.rate
        times = np.array(self._times)
        values = self.values().reshape(len(times), -1)
        grid = np.linspace(times[0], times[-1], len(times))
        columns = [np.interp(grid, times, column) for column in values.T]
        return np.stack(columns, axis=1), rate


def detrend(signal: np.ndarray) -> np.ndarray:
    """Remove slow drift (a fitted quadratic) from a 1-D signal."""
    x = np.linspace(-1, 1, len(signal))
    return signal - np.polyval(np.polyfit(x, signal, 2), x)


def power_spectrum(signal: np.ndarray, rate: float) -> tuple[np.ndarray, np.ndarray]:
    """Hann-windowed, zero-padded power spectrum. Summing the power over a
    peak gives the variance of that component of the signal."""
    window = np.hanning(len(signal))
    size = max(4096, 4 * len(signal))
    transform = np.fft.rfft(detrend(signal) * window, size)
    power = 2 * np.abs(transform) ** 2 / (size * np.sum(window**2))
    return np.fft.rfftfreq(size, 1 / rate), power


def find_peak(signal: np.ndarray, rate: float, band: tuple[float, float]) -> Peak:
    """Strongest frequency within `band`, and how dominant it is."""
    freqs, power = power_spectrum(signal, rate)
    in_band = (freqs >= band[0]) & (freqs <= band[1])
    if not in_band.any() or power[in_band].sum() <= 1e-20:
        return Peak(0.0, 0.0, 0.0)
    frequency = freqs[in_band][np.argmax(power[in_band])]
    return peak_at(signal, rate, band, float(frequency))


def peak_at(
    signal: np.ndarray, rate: float, band: tuple[float, float], frequency: float
) -> Peak:
    """Measure how much of `signal` sits at one given frequency."""
    freqs, power = power_spectrum(signal, rate)
    in_band = (freqs >= band[0]) & (freqs <= band[1])
    near = in_band & (np.abs(freqs - frequency) <= PEAK_HALF_WIDTH_HZ)
    total = power[in_band].sum()
    inside = power[near].sum()
    share = float(inside / total) if total > 1e-20 else 0.0
    return Peak(frequency, share, float(np.sqrt(inside)))
