"""Between two pictures everybody moves on evenly."""

from __future__ import annotations

from typing import Any

from volleyball_analysis_engine.perception.rows import SHOWN, halfway, spread


def picture(number: int, x: float, *, shot: int = 0, ball: bool = True) -> dict[str, Any]:
    person = {"id": 3, "action": "moving", "height_m": 0.0, "court_xy_m": None}
    place = [[x, 0.0], [x + 2, 4.0]]
    return {
        "frame": number,
        "shot": shot,
        "hit": x / 10,
        "ball": {"score": 0.9, "center": [x, 1.0], "box": place, "court_xyz_m": [x, 0, 1]}
        if ball
        else None,
        "people": [
            {**person, "box": place, "joints2d": place, "joints3d_m": [[x]], "anchor": [x, 0.0]},
            {**person, "id": -1, "box": place},
        ],
    }


def test_the_picture_between_two_others_lies_halfway() -> None:
    before, after = picture(1, 1.0), picture(3, 2.0)
    row = halfway(before, after)
    assert row["ball"]["center"] == [1.5, 1.0]
    assert row["people"][0]["box"] == [[1.5, 0.0], [3.5, 4.0]]
    assert row["people"][0]["court_xy_m"] is None
    assert row["people"][1]["box"] == before["people"][1]["box"]
    assert before["ball"]["center"] == [1.0, 1.0]
    assert halfway(before, picture(3, 2.0, ball=False))["ball"] is None
    assert halfway(before, picture(3, 2.0, shot=1)) == before


def test_a_picture_fills_the_frames_that_show_it() -> None:
    rows = list(spread(picture(5, 1.0) | {SHOWN: (2, 1)}, picture(8, 2.0)))
    assert [row["frame"] for row in rows] == [5, 6, 7]
    assert [row["hit"] for row in rows] == [0.1, 0.1, 0.15]
    assert not any(SHOWN in row for row in rows)
