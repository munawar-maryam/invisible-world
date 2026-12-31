"""Computer-made scenes with a known pulse and vibration, for tests and --demo.

Because the right answer is known exactly, these show whether the maths works.
They do not show how well it works on real people.
"""

from __future__ import annotations

import cv2
import numpy as np

# How strongly a heartbeat shows in blue, green and red.
PULSE_COLOUR = np.array([0.5, 1.0, 0.25], dtype=np.float32)


class FaceScene:
    """A drawn face in front of a wall."""

    def __init__(
        self,
        bpm: float = 72,
        rate: float = 30,
        pulse: float = 0.008,
        lamp_pulse: float = 0.0,
        sway: float = 0.0,
        brightness: float = 1.0,
        noise: float = 2.0,
        size: tuple[int, int] = (640, 480),
        seed: int = 0,
    ):
        self.bpm, self.rate, self.pulse = bpm, rate, pulse
        self.lamp_pulse, self.sway = lamp_pulse, sway
        self.brightness, self.noise = brightness, noise
        self._random = np.random.default_rng(seed)
        self._base, self._skin = self._draw(*size)

    @staticmethod
    def _draw(width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
        image = np.zeros((height, width, 3), np.float32)
        image[:] = np.linspace(165, 140, width, dtype=np.float32)[None, :, None]
        image *= np.array([0.95, 1.0, 1.0], np.float32)
        cx, cy = width // 2, int(height * 0.46)
        skin_tone = (125, 155, 205)
        skin = np.zeros((height, width), np.uint8)
        cv2.ellipse(image, (cx, height + 30), (175, 130), 0, 0, 360, (120, 90, 60), -1)
        for canvas, colour in ((image, (105, 135, 185)), (skin, 255)):
            cv2.rectangle(canvas, (cx - 38, cy + 80), (cx + 38, cy + 165), colour, -1)
        cv2.ellipse(image, (cx, cy - 25), (108, 128), 0, 0, 360, (35, 40, 50), -1)
        for canvas, colour in ((image, skin_tone), (skin, 255)):
            cv2.ellipse(canvas, (cx, cy + 8), (90, 120), 0, 0, 360, colour, -1)
        for side in (-1, 1):
            eye = (cx + side * 37, cy - 12)
            cv2.ellipse(image, eye, (25, 15), 0, 0, 360, (95, 122, 168), -1)
            cv2.ellipse(image, eye, (17, 8), 0, 0, 360, (235, 235, 235), -1)
            cv2.circle(image, eye, 8, (40, 45, 60), -1)
            cv2.ellipse(image, (eye[0], eye[1] - 21), (24, 6), 0, 180, 360, (40, 45, 55), 6)
        cv2.line(image, (cx - 5, cy + 5), (cx - 12, cy + 42), (105, 133, 180), 4)
        cv2.ellipse(image, (cx, cy + 44), (16, 7), 0, 0, 180, (90, 115, 160), 4)
        cv2.ellipse(image, (cx, cy + 74), (30, 9), 0, 0, 360, (95, 95, 165), -1)
        cv2.line(image, (cx - 28, cy + 74), (cx + 28, cy + 74), (60, 60, 110), 2)
        mask = skin.astype(np.float32) / 255
        return cv2.GaussianBlur(image, (0, 0), 2.0), cv2.GaussianBlur(mask, (0, 0), 3)

    def beat(self, time: float) -> float:
        phase = 2 * np.pi * self.bpm / 60 * time
        return float(np.sin(phase) + 0.3 * np.sin(2 * phase + 0.6))

    def frame(self, index: int) -> np.ndarray:
        time = index / self.rate
        beat = self.beat(time)
        change = (self.pulse * beat * self._skin)[..., None] * PULSE_COLOUR
        # A lamp that flickers in colour hits the wall and the face alike.
        change = change + self.lamp_pulse * beat * PULSE_COLOUR
        image = self._base * (1 - change) * self.brightness
        if self.sway:
            shift = np.float32([[1, 0, self.sway * np.sin(2 * np.pi * 0.4 * time)], [0, 1, 0]])
            image = cv2.warpAffine(
                image.astype(np.float32), shift, (image.shape[1], image.shape[0]),
                borderMode=cv2.BORDER_REPLICATE,
            )
        noise = self._random.standard_normal(image.shape, dtype=np.float32) * self.noise
        return np.clip(image + noise, 0, 255).astype(np.uint8)


class BeamScene:
    """A beam clamped on the left whose free end vibrates by under a pixel."""

    def __init__(
        self,
        frequency: float = 4.0,
        movement: float = 0.6,
        rate: float = 30,
        camera_shake: float = 0.0,
        noise: float = 1.5,
        size: tuple[int, int] = (640, 480),
        seed: int = 0,
    ):
        self.frequency, self.movement, self.rate = frequency, movement, rate
        self.camera_shake, self.noise = camera_shake, noise
        self.size = size
        self._random = np.random.default_rng(seed)
        width, height = size
        self._wall = self._speckle(width, height, 150, 14)
        self._beam = self._speckle(width, height, 90, 30)
        self._x, self._y = np.meshgrid(
            np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32)
        )
        self._along = np.clip((self._x - 60) / (width - 140), 0, 1)

    def _speckle(self, width: int, height: int, mean: float, spread: float) -> np.ndarray:
        dots = self._random.standard_normal((height, width), dtype=np.float32)
        dots = cv2.GaussianBlur(dots, (0, 0), 3)
        return mean + spread * dots / dots.std()

    def frame(self, index: int) -> np.ndarray:
        width, height = self.size
        swing = np.sin(2 * np.pi * self.frequency * index / self.rate)
        shake = np.float32(self.camera_shake * swing)
        bend = np.float32(self.movement * swing) * self._along**2 + shake
        beam = cv2.remap(self._beam, self._x, self._y - bend, cv2.INTER_CUBIC, None, cv2.BORDER_REFLECT)
        wall = cv2.remap(self._wall, self._x, self._y - shake, cv2.INTER_CUBIC, None, cv2.BORDER_REFLECT)
        # Soft edges, so the beam can move by a fraction of a pixel.
        distance = 28 - np.abs(self._y - bend - height / 2)
        cover = np.clip(distance / 2 + 0.5, 0, 1)
        cover *= np.clip((self._x - 20) / 2, 0, 1) * np.clip((width - 80 - self._x) / 2, 0, 1)
        image = wall * (1 - cover) + beam * cover
        image += self._random.standard_normal(image.shape, dtype=np.float32) * self.noise
        gray = np.clip(image, 0, 255).astype(np.uint8)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
