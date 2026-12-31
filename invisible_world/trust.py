"""The "Can you trust this?" rules.

Pulse software will happily print a number for a coffee mug. Every rule here
is a way a reading can be wrong. A BPM is only shown when all of them pass.
The limits are plain constants so they are easy to question and tune.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from .spectrum import Peak

MIN_SECONDS = 10.0
MIN_FRAME_RATE = 12.0
BRIGHTNESS_RANGE = (50.0, 225.0)
MAX_FACE_TRAVEL = 0.12  # fraction of the face width
MIN_PEAK_SHARE = 0.50
MAX_BPM_SPREAD = 8.0
WALL_SHARE = 0.35
WALL_RELATIVE_SIZE = 0.5


class Verdict(Enum):
    MEASURING = "MEASURING"
    TRUSTED = "TRUSTED"
    REJECTED = "NOT TRUSTED"


@dataclass(frozen=True)
class Check:
    name: str
    passed: bool | None  # None means "not known yet"
    detail: str


@dataclass(frozen=True)
class Report:
    verdict: Verdict
    checks: tuple[Check, ...]

    @property
    def reason(self) -> str:
        """The first thing standing in the way of a trusted reading."""
        for wanted in (False, None):
            for check in self.checks:
                if check.passed is wanted:
                    return check.detail
        return "All checks passed"


def judge(checks: list[Check]) -> Report:
    if any(check.passed is False for check in checks):
        verdict = Verdict.REJECTED
    elif any(check.passed is None for check in checks):
        verdict = Verdict.MEASURING
    else:
        verdict = Verdict.TRUSTED
    return Report(verdict, tuple(checks))


def check_duration(seconds: float) -> Check:
    if seconds < MIN_SECONDS:
        return Check("Enough data", None, f"Hold still, {MIN_SECONDS - seconds:.0f}s to go")
    return Check("Enough data", True, f"{seconds:.0f}s recorded")


def check_frame_rate(rate: float) -> Check:
    ok = rate >= MIN_FRAME_RATE
    return Check("Frame rate", ok, f"{rate:.0f} FPS" + ("" if ok else ", too slow"))


def check_light(brightness: float) -> Check:
    low, high = BRIGHTNESS_RANGE
    if brightness < low:
        return Check("Light", False, "Too dark, face a window or lamp")
    if brightness > high:
        return Check("Light", False, "Too bright, skin is washed out")
    return Check("Light", True, "Good")


def check_stillness(travel: float) -> Check:
    """`travel` is how far the face wandered, as a fraction of its width."""
    ok = travel <= MAX_FACE_TRAVEL
    return Check("Stillness", ok, "Still" if ok else "Too much movement, sit still")


def check_strength(face: Peak | None) -> Check:
    if face is None:
        return Check("Clear rhythm", None, "Waiting for data")
    ok = face.share >= MIN_PEAK_SHARE
    detail = f"{face.share:.0%} of signal is one rhythm"
    return Check("Clear rhythm", ok, detail if ok else f"Weak, only {face.share:.0%} is one rhythm")


def check_steadiness(recent_bpm: list[float], needed: int = 6) -> Check:
    if len(recent_bpm) < needed:
        return Check("Steady reading", None, "Watching for jumps")
    spread = max(recent_bpm) - min(recent_bpm)
    ok = spread <= MAX_BPM_SPREAD
    return Check("Steady reading", ok, f"Varies by {spread:.0f} BPM")


def check_wall(face: Peak | None, wall: Peak | None, wall_visible: bool) -> Check:
    """The control experiment. `wall` is the wall's signal measured at the
    face's frequency. A wall has no heart, so if it shows the same rhythm at a
    similar size, the rhythm comes from the light or the camera."""
    if not wall_visible:
        return Check("Wall test", False, "No plain background in view")
    if face is None or wall is None:
        return Check("Wall test", None, "Waiting for data")
    relative = wall.amplitude / max(face.amplitude, 1e-12)
    if wall.share >= WALL_SHARE and relative >= WALL_RELATIVE_SIZE:
        return Check("Wall test", False, "The wall has this pulse too!")
    return Check("Wall test", True, "Wall has no matching pulse")
