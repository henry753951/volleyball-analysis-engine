"""Six on each side and nobody else."""

from __future__ import annotations

from typing import Any

import numpy as np

from volleyball_analysis_engine.players.court_roster import settle_shot

FPS = 60.0


def person(track: int, x: float, y: float, **more: Any) -> dict[str, Any]:  # noqa: ANN401
    """Somebody at `x` along and `y` across the court; every place has a box of its own."""
    left = 100 * x
    return {
        "id": track,
        "track": track,
        "score": 0.9,
        "role": "player",
        "box": [[left, 50 * y], [left + 40, 50 * y + 150]],
        "joints2d": [[left, 50 * y + 5 * i] for i in range(17)],
        "court_xy_m": [x - 9, 4.5 - y],
        "height_m": 0.0,
        **more,
    }


def team(frame: int) -> list[dict[str, Any]]:
    """Twelve players who move a little."""
    sway = 0.8 * np.sin(frame / 20)
    left = [person(n, 1.2 * n + sway, 1 + n) for n in range(1, 7)]
    return left + [person(n, 10 + 1.2 * (n - 7) + sway, n - 5.5) for n in range(7, 13)]


def tracks(rows: list[dict[str, Any]]) -> list[int]:
    return sorted({p["track"] for row in rows for p in row["players"]})


def test_a_coach_beside_the_court_does_not_play() -> None:
    rows = [{"players": [*team(f), person(13, 5.0, -0.8)]} for f in range(240)]
    assert settle_shot(rows, FPS, 1) == 13
    assert all(len(row["players"]) == 12 for row in rows)
    assert all(p["court_xy_m"][1] < 5 for row in rows for p in row["players"])


def test_somebody_found_again_under_another_number_is_one_player() -> None:
    rows = [
        {"players": [p for p in team(f) if p["track"] != 4 or not 80 <= f < 140]}
        for f in range(240)
    ]
    for row in rows[140:]:
        for p in row["players"]:
            if p["track"] == 4:
                p.update(track=14, id=14)
    assert settle_shot(rows, FPS, 21) == 33
    assert tracks(rows) == list(range(21, 33))


def test_a_server_far_behind_the_line_stays_whatever_the_model_calls_them() -> None:
    def server(frame: int) -> dict[str, Any]:
        return person(6, -5.0, 6.7, role="line judge") if frame < 200 else person(6, 1.0, 6.0)

    rows = [
        {
            "players": [*(p for p in team(f) if p["track"] != 6), server(f)],
            "ball": {"center": [-500, 335 + 45]},
        }
        for f in range(240)
    ]
    settle_shot(rows, FPS)
    assert len(rows[50]["players"]) == 12


def test_a_thirteenth_who_surely_plays_is_kept_in_doubt() -> None:
    def extra(frame: int) -> dict[str, Any]:
        return person(13, 3 + np.sin(frame / 15), 1.5)

    rows = [{"players": [*team(f), *([extra(f)] if f > 100 else [])]} for f in range(240)]
    settle_shot(rows, FPS)
    assert len(rows[200]["players"]) == 13


def test_a_picture_without_the_court_keeps_its_people() -> None:
    rows = [{"players": [person(3, 2, 2, court_xy_m=None)]} for _ in range(90)]
    assert settle_shot(rows, FPS) == 4
    assert tracks(rows) == [3]
