import cv2
import pytest

from invisible_world.app import MODES, Pipeline, log_reading, main
from invisible_world.synthetic import FaceScene
from tools.accuracy import summary


@pytest.mark.parametrize("mode", MODES)
def test_every_mode_writes_a_video(mode, tmp_path):
    output = tmp_path / "out.mp4"
    assert main(["--demo", "--mode", mode, "--output", str(output), "--seconds", "2"]) == 0
    video = cv2.VideoCapture(str(output))
    assert video.get(cv2.CAP_PROP_FRAME_COUNT) == 60


def test_missing_video_gives_a_clear_error(capsys):
    assert main(["--video", "missing.mp4", "--output", "x.mp4"]) == 1
    assert "Can't open" in capsys.readouterr().err


def test_switching_modes_clears_the_old_reading():
    scene, pipeline = FaceScene(), Pipeline()
    for index in range(400):
        pipeline.process(scene.frame(index), index / 30)
    assert pipeline.monitor.reading.trusted_bpm
    pipeline.set_mode("motion")
    assert pipeline.monitor.reading.trusted_bpm is None


def test_log_and_accuracy_table(tmp_path):
    path = tmp_path / "readings.csv"
    log_reading(Pipeline(), path)
    log_reading(Pipeline(), path)
    assert len(path.read_text().splitlines()) == 3
    rows = [
        {"app_bpm": "72", "manual_bpm": "70", "verdict": "TRUSTED"},
        {"app_bpm": "76", "manual_bpm": "72", "verdict": "TRUSTED"},
        {"app_bpm": "150", "manual_bpm": "70", "verdict": "NOT TRUSTED"},
        {"app_bpm": "80", "manual_bpm": "", "verdict": "TRUSTED"},
    ]
    assert "| Trusted | 2 | 3.0 | 4.0 |" in summary(rows)
    assert "| Not trusted | 1 | 80.0 | 80.0 |" in summary(rows)
