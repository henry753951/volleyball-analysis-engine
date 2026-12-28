"""Touches from the state of the ball, the hands and the flight."""

from __future__ import annotations

from volleyball_analysis_engine.records import (
    ActionObservation,
    BallObservation,
    PersonPoseObservation,
)
from volleyball_analysis_engine.touch_finder import TouchFinder, phase_changes

FPS = 60.0


def test_only_a_state_that_lasts_is_a_change() -> None:
    """One wrong answer in between does not count."""
    phases = dict.fromkeys(range(30), "set") | dict.fromkeys(range(30, 60), "spike") | {12: "dead"}
    assert phase_changes(phases, 60, FPS) == [(30, "set", "spike")]


def test_an_attack_is_found_without_a_flight_after_it() -> None:
    """The hand at the turn of the ball decides; the same change far from everybody does not."""
    balls = {
        f: BallObservation(
            f,
            (0.3 + 0.002 * f, 0.3) if f < 30 else (0.36 + 0.02 * (f - 30), 0.3 + 0.01 * (f - 30)),
            0.9,
        )
        for f in range(60)
    }

    def pose(frame: int, x: float) -> PersonPoseObservation:
        joints = [(x, 0.32, 0.9)] * 17
        return PersonPoseObservation(
            frame,
            7,
            "DETECTOR",
            (x - 0.02, 0.28, x + 0.02, 0.68),
            (1.0, 1.0, 0.0, 0.0),
            "AVAILABLE",
            tuple(joints),
        )

    def found(x: float) -> list[int]:
        finder = TouchFinder(
            balls,
            {f: (pose(f, x),) for f in range(60)},
            {(f, 7): ActionObservation(f, 7, "spiking", 0.9) for f in range(60)},
            fps=FPS,
            aspect_ratio=16 / 9,
        )
        return [p.frame_index for p in finder.find([], [(33, "set", "spike")])]

    assert len(found(0.36)) == 1
    assert abs(found(0.36)[0] - 30) <= 4
    assert found(0.95) == []
