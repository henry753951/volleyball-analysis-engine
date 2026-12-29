"""One view for a camera that turns."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pytest

from volleyball_analysis_engine.ball.reference_view import place_at
from volleyball_analysis_engine.records import BallObservation


def test_between_two_frames_the_ball_lies_between_them_in_the_view_of_one_camera() -> None:
    """The camera turns, so the same place in the picture is another one in the hall."""
    frames = np.arange(3)
    turns = np.stack([cv2.Rodrigues(np.asarray([0.0, 0.05 * at, 0.0]))[0] for at in frames])
    lens = np.diag([1000.0, 1000.0, 1.0])

    def view(at: int) -> tuple[Any, Any]:
        return lens, turns[at]

    shot: Any = SimpleNamespace(at=view)
    reference = SimpleNamespace(K=lens, R=turns[0])
    balls = {at: BallObservation(at, (0.1 * at, 0.0), 0.9) for at in (0, 1)}
    seen = [place_at(at, balls, shot, reference, size=(1000, 1000)) for at in (0.0, 0.5, 1.0, 1.5)]
    assert seen[0] is not None
    assert seen[1] is not None
    assert seen[2] is not None
    assert seen[3] is None, "one of the two frames shows no ball"
    np.testing.assert_allclose(seen[1], (seen[0] + seen[2]) / 2)
    assert seen[2][0] != pytest.approx(100.0, abs=10)
