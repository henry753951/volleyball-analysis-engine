"""A camera that stands still sees one court, also where the model misses it."""

from typing import Any

import numpy as np

from volleyball_analysis_engine.perception.provider import REFERENCE, TO_CENTRED, court_matrix
from volleyball_analysis_engine.scan.still_camera import keep_court


def _row(shift: float | None, shot: int = 0) -> dict[str, Any]:
    """Show somebody who stands on the court; the court itself may have been missed."""
    court = np.asarray([[0.04, 0.0, 0.14 + (shift or 0.0)], [0.0, 0.05, 0.4], [0.0, 0.0, 1.0]])
    raw = np.linalg.inv(REFERENCE) @ court @ np.linalg.inv(TO_CENTRED)
    person = {"role": "player", "box": [[600, 300], [680, 500]], "court_xy_m": None}
    return {
        "shot": shot,
        "people": [person],
        "court_homography": None if shift is None else raw.tolist(),
    }


def _placed(rows: list[Any]) -> list[bool]:
    return [row["people"][0]["court_xy_m"] is not None for row in rows]


def test_the_court_stays_where_a_still_camera_saw_it() -> None:
    rows = [_row(None), _row(0.0), _row(None), _row(0.003), _row(None)]
    kept = keep_court(rows)
    assert all(_placed(kept))
    assert all(row["court_homography"] is not None for row in kept)


def test_a_moving_camera_and_another_shot_are_left_alone() -> None:
    moving = [_row(0.0), _row(None), _row(0.1), _row(None), _row(0.2)]
    assert keep_court(moving) == moving
    cut = keep_court([_row(0.0), _row(0.0), _row(None), _row(None, 1), _row(None, 1)])
    assert _placed(cut) == [True, True, True, False, False]


def test_one_look_is_not_enough() -> None:
    rows = [_row(None), _row(0.0), _row(None)]
    assert keep_court(rows) == rows
    assert court_matrix(rows[1]) is not None
