import pytest

from invisible_world.magnify import ColourMagnifier, MotionMagnifier
from invisible_world.synthetic import BeamScene, FaceScene
from invisible_world.vibration import VibrationMap, VibrationMeter

TIP = (400, 205, 140, 70)


def measure(magnifier=None, **scene_options):
    scene, meter = BeamScene(**scene_options), VibrationMeter()
    meter.set_box(TIP)
    for index in range(180):
        frame = scene.frame(index)
        if magnifier:
            frame = magnifier(frame, 30)
        reading = meter.update(frame, index / 30)
    return reading


@pytest.mark.parametrize("frequency", [2, 4, 7, 11])
def test_finds_the_frequency_of_a_sub_pixel_vibration(frequency):
    reading = measure(frequency=frequency, movement=0.4)
    assert reading.trusted
    assert reading.frequency == pytest.approx(frequency, abs=0.1)


def test_reports_nothing_for_a_still_object():
    assert measure(movement=0).frequency is None


def test_notices_camera_shake():
    reading = measure(movement=0, camera_shake=0.6)
    assert not reading.trusted
    assert "camera" in reading.detail


def test_vibration_above_half_the_frame_rate_is_aliased():
    """Documents a real limit: at 30 FPS, 26 Hz is seen as 30 - 26 = 4 Hz."""
    assert measure(frequency=26).frequency == pytest.approx(4, abs=0.1)


def test_magnifier_enlarges_movement_and_keeps_its_frequency():
    before = measure(movement=0.3)
    after = measure(MotionMagnifier(), movement=0.3)
    assert after.movement > 3 * before.movement
    assert after.frequency == pytest.approx(before.frequency, abs=0.1)


def test_map_is_hottest_at_the_free_end():
    scene, heat = BeamScene(), VibrationMap()
    for index in range(120):
        movement = heat(scene.frame(index), 30)
    assert movement[240, 530] > 4 * movement[240, 120]
    assert movement[240, 530] > 4 * movement[60, 300]


def test_colour_magnifier_makes_skin_pulse_but_not_the_wall():
    scene, magnify = FaceScene(noise=1.0), ColourMagnifier()
    skin, wall = [], []
    for index in range(240):
        frame = magnify(scene.frame(index), 30)
        skin.append(frame[330:360, 270:300, 1].mean())
        wall.append(frame[40:100, 30:90, 1].mean())
    skin_range = max(skin[120:]) - min(skin[120:])
    assert skin_range > 30
    assert max(wall[120:]) - min(wall[120:]) < skin_range / 5
