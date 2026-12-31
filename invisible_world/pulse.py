"""Pulse from skin colour (remote photoplethysmography).

Every heartbeat pushes blood into the skin, which then absorbs slightly more
green light. The change is well under 1% of the pixel value: invisible to us,
but recoverable by averaging thousands of skin pixels.
"""

from __future__ import annotations

import numpy as np

PULSE_BAND = (0.7, 3.0)  # Hz, i.e. 42 to 180 beats per minute


def pos_signal(bgr: np.ndarray, rate: float) -> np.ndarray:
    """Turn a series of mean skin colours, shape (n, 3) in BGR order, into a
    pulse wave with the POS method (Wang et al., 2017).

    Brightness changes affect all three channels equally, so projecting onto
    a plane where equal changes cancel removes most of the lighting noise.
    """
    n = len(bgr)
    rgb = bgr[:, ::-1]
    length = max(8, round(1.6 * rate))
    output = np.zeros(n)
    if n < length:
        return output
    for start in range(n - length + 1):
        window = rgb[start : start + length]
        normal = window / np.maximum(window.mean(axis=0), 1e-6)
        x = normal[:, 1] - normal[:, 2]
        y = normal[:, 1] + normal[:, 2] - 2 * normal[:, 0]
        wave = x + (x.std() / max(y.std(), 1e-9)) * y
        output[start : start + length] += wave - wave.mean()
    return output / length
