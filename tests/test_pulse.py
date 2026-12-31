import numpy as np
import pytest

from invisible_world.monitor import PulseMonitor
from invisible_world.pulse import PULSE_BAND, pos_signal
from invisible_world.spectrum import find_peak
from invisible_world.synthetic import FaceScene
from invisible_world.trust import Verdict


def watch(seconds=16, **scene_options):
    scene = FaceScene(**scene_options)
    monitor = PulseMonitor()
    for index in range(int(seconds * scene.rate)):
        reading = monitor.update(scene.frame(index), index / scene.rate)
    return reading


def failed(reading):
    return {check.name for check in reading.report.checks if check.passed is False}


@pytest.mark.parametrize("bpm", [50, 72, 95, 130])
def test_reads_a_known_pulse(bpm):
    reading = watch(bpm=bpm)
    assert reading.report.verdict is Verdict.TRUSTED
    assert reading.trusted_bpm == pytest.approx(bpm, abs=2)


@pytest.mark.parametrize("seed", range(4))
def test_no_bpm_for_a_face_without_a_pulse(seed):
    reading = watch(pulse=0, seed=seed)
    assert reading.trusted_bpm is None
    assert "Clear rhythm" in failed(reading)


def test_wall_test_catches_a_pulsing_lamp():
    reading = watch(pulse=0, lamp_pulse=0.008)
    assert reading.bpm == pytest.approx(72, abs=2)  # looks convincing...
    assert failed(reading) == {"Wall test"}  # ...and only the wall gives it away


def test_rejects_movement():
    assert "Stillness" in failed(watch(sway=40))


def test_rejects_darkness():
    assert "Light" in failed(watch(brightness=0.2))


def test_shows_nothing_before_there_is_enough_data():
    reading = watch(seconds=5)
    assert reading.report.verdict is Verdict.MEASURING
    assert reading.trusted_bpm is None


def test_no_face_means_no_reading():
    monitor = PulseMonitor()
    blank = np.full((480, 640, 3), 128, np.uint8)
    for index in range(60):
        reading = monitor.update(blank, index / 30)
    assert reading.face is None and reading.trusted_bpm is None


def test_colour_projection_ignores_brightness_changes():
    time = np.arange(360) / 30
    flicker = 1 + 0.05 * np.sin(2 * np.pi * 1.5 * time)
    pulse = 1 - 0.005 * np.sin(2 * np.pi * 1.1 * time)
    colours = np.stack([120 * flicker, 150 * flicker * pulse, 200 * flicker], axis=1)
    peak = find_peak(pos_signal(colours, 30), 30, PULSE_BAND)
    assert peak.frequency == pytest.approx(1.1, abs=0.05)
