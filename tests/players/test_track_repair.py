"""Pieces of a player belong together again."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from volleyball_analysis_engine.players import track_repair
from volleyball_analysis_engine.players.track_repair import repair_shot

FPS = 60.0


def person(number: int, x: float, role: str = "player", court: float = 3.0) -> dict[str, Any]:
    """Somebody 200 pixels tall."""
    return {
        "id": number,
        "score": 0.9,
        "role": role,
        "box": [[x, 100.0], [x + 80, 300.0]],
        "joints2d": [[x + i, 100.0 + 10 * i] for i in range(17)],
        "joints3d_m": [[0.0, 0.0, 0.1 * i] for i in range(17)],
        "court_xy_m": [court, 0.0],
        "anchor": [x / 1920, 0.3],
        "height_m": 0.0,
    }


def shot(count: int, people: Callable[[int], list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Rows of one shot."""
    return [{"people": people(frame)} for frame in range(count)]


def tracks(rows: list[dict[str, Any]]) -> list[list[int]]:
    """Numbers in every frame."""
    return [[p["track"] for p in row["players"]] for row in rows]


def test_a_number_that_flickers_stays_one_player() -> None:
    """Also when the model calls the player a referee for some frames."""
    rows = shot(
        60,
        lambda f: [
            person(9 if f in {20, 21} else 4, 500 + 3 * f, "coach" if f in {30, 31} else "player")
        ],
    )
    assert repair_shot(rows, FPS) == 2
    assert tracks(rows) == [[1]] * 60


def test_a_short_hole_is_bridged_and_marked() -> None:
    """Half way between its edges."""
    rows = shot(40, lambda f: [] if f in {20, 21, 22} else [person(4, 500 + 4 * f)])
    repair_shot(rows, FPS)
    middle = rows[21]["players"][0]
    assert middle["filled"]
    assert middle["box"][0][0] == 584
    assert "filled" not in rows[19]["players"][0]


def test_somebody_seen_twice_and_people_beside_the_court_are_left_out() -> None:
    """Only the same limbs make it the same person."""
    rows = shot(
        40,
        lambda f: [
            person(1, 500),
            person(2, 1200),
            person(3, 1500, "line judge"),
            *([person(50 + f, 503)] if f % 3 == 0 else []),
        ],
    )
    repair_shot(rows, FPS)
    assert tracks(rows) == [[1, 2]] * 40


def test_nobody_walks_through_the_net() -> None:
    """Two players who meet at the net keep apart, even if the number jumps over."""
    rows = shot(60, lambda f: [person(4, 900, court=-1.0) if f < 30 else person(4, 910, court=1.0)])
    repair_shot(rows, FPS)
    assert tracks(rows) == [[1]] * 30 + [[2]] * 30


def test_a_server_whom_the_model_calls_a_line_judge_stays() -> None:
    """Whoever serves plays; who only stands there does not."""

    def people(frame: int) -> list[dict[str, Any]]:
        server = person(3, 300, "line judge", -9.5)
        server["detail"] = "serve" if frame > 25 else "ready"
        return [server, {**person(4, 1500, "line judge", 9.5), "detail": "ready"}]

    rows = shot(40, people)
    repair_shot(rows, FPS)
    assert [p["id"] for p in rows[0]["players"]] == [3]


def test_a_restless_tracker_does_not_fill_the_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without a table of all links the cheapest ones are taken, one after the other."""
    monkeypatch.setattr(track_repair, "LARGEST_TABLE", 10)
    rows = shot(60, lambda f: [person(1, 500), person(10 + f // 3, 900 + 2 * f)])
    repair_shot(rows, FPS)
    assert tracks(rows) == [[1, 2]] * 60
