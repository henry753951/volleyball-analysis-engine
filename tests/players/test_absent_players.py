"""Players who are out of sight stay on the court."""

from __future__ import annotations

from typing import Any

import numpy as np

from tests.players.test_body_solver import bodies
from volleyball_analysis_engine.players.absent_players import keep_on_court

FPS = 60.0


def person(number: int, x: float, y: float) -> dict[str, Any]:
    """Somebody who was steadied already."""
    xyz = bodies()[0] + [x, y, 0]
    return {
        "id": number,
        "ground": [x, y, 0.0],
        "height": 0.0,
        "xyz": xyz.tolist(),
        "action": "spiking",
    }


def test_a_covered_player_walks_from_where_they_left_to_where_they_come_back() -> None:
    frames: list[dict[str, Any]] = [
        {"people": [] if 60 <= f < 120 else [person(1, 3 if f < 60 else 4, 4)]} for f in range(180)
    ]
    keep_on_court(frames, FPS)
    ways = np.array([frame["people"][0]["ground"][0] for frame in frames])
    assert (np.diff(ways) > -0.01).all()
    assert np.abs(np.diff(ways)).max() * FPS < 5
    held = [bool(frame["people"][0].get("held")) for frame in frames]
    assert held == [60 <= f < 120 for f in range(180)]
    assert frames[90]["people"][0]["action"] == "standing"


def test_who_is_seen_late_or_lost_early_is_there_all_the_time() -> None:
    frames: list[dict[str, Any]] = [
        {"people": [person(1, 3, 4)] if 40 <= f < 90 else []} for f in range(140)
    ]
    keep_on_court(frames, FPS)
    assert all(len(frame["people"]) == 1 for frame in frames)
    assert abs(frames[0]["people"][0]["ground"][0] - 3) < 0.05


def test_a_side_never_has_more_than_six() -> None:
    """The one who was lost came back under another number."""
    frames: list[dict[str, Any]] = [
        {"people": [person(n, n, 4) for n in range(1, 6)] + [person(6 if f < 60 else 7, 7, 2)]}
        for f in range(120)
    ]
    keep_on_court(frames, FPS)
    assert all(len(frame["people"]) == 6 for frame in frames)
