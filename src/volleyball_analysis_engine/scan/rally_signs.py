"""What every sample of a sparse scan shows about play.

A few times a second the perception model names the state of the ball, what the teams do and what
every player does. No single sign tells a rally: players walk, throw balls back and warm up. So
every sample gets one row with what was seen around it, from some seconds before to a few after.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import pairwise
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]
WIDTH, HEIGHT = 1280.0, 720.0
COURT_M, NET_M = 18.0, 9.0
PHASES = ("dead", "serve", "receive", "set", "spike", "block")
GROUPS = ("serve", "pass", "set", "spike", "winpoint")
SKILLS = ("receiving", "setting", "spiking", "blocking")
SERVING = frozenset({"serve", "serve run-up"})
READY = frozenset({"ready", "side-step", "run-up", "jump", "jump set", "dig", "dive", "spike"})
BEHIND_M, FAR_BEHIND_M = 0.3, 5.0
MAX_STEP = 0.25
"""Share of the picture. A ball that jumps farther between two samples is another ball."""
EDGES = (-6.0, -3.0, -1.6, -0.8, -0.3, 0.3, 0.8, 1.6, 3.0)
"""Seconds beside the sample. Nothing later is used, so a live match waits no longer."""
NAMES = (
    *(f"ball {name}" for name in PHASES),
    "ball seen",
    "ball score",
    "ball speed",
    "ball height",
    *(f"team {name}" for name in GROUPS),
    "team one-sided",
    *(f"does {name}" for name in SKILLS),
    "serves",
    "tosses",
    "moves",
    "walks",
    "airborne",
    "players",
    "placed",
    "close-up",
    "server behind",
    "at the net",
    "court",
)


def _number(value: Any) -> float:  # noqa: ANN401
    return float(value) if value is not None and np.isfinite(value) else 0.0


def sample_signs(row: Mapping[str, Any]) -> list[float]:
    """Say what one sample shows, without its neighbours; the speed of the ball comes later."""
    players = [p for p in row["people"] if p.get("role") == "player"]
    count = max(1, len(players))
    ball = cast("Mapping[str, Any]", row.get("ball") or {})
    phase, score = ball.get("phase"), _number(ball.get("score"))
    team = str(row.get("group") or "").replace("_", " ").split(" ")
    side, play = (team[0], team[1]) if len(team) == 2 else ("", "")  # noqa: PLR2004
    details = [str(p.get("detail")) for p in players]
    skills = [p.get("skill") for p in players]
    places = [NET_M + p["court_xy_m"][0] for p in players if p.get("court_xy_m") is not None]
    heights = [(p["box"][1][1] - p["box"][0][1]) / HEIGHT for p in players]
    center = ball.get("center")
    return [
        *(score * (phase == name) for name in PHASES),
        float(center is not None),
        score,
        0.0,
        1.0 - center[1] / HEIGHT if center is not None else 0.5,
        *(float(play == name) for name in GROUPS),
        float(side in {"left", "l"}),
        *(min(3, skills.count(name)) / 3 for name in SKILLS),
        float(any(item in SERVING for item in details)),
        float("toss" in details),
        sum(item in READY for item in details) / count,
        sum(item == "walk" for item in details) / count,
        min(4, sum(_number(p.get("height_m")) > 0.15 for p in players)) / 4,  # noqa: PLR2004
        min(14, len(players)) / 14,
        min(12, len(places)) / 12,
        float(np.median(heights)) if heights else 0.0,
        float(
            any(
                -FAR_BEHIND_M < x < BEHIND_M or COURT_M - BEHIND_M < x < COURT_M + FAR_BEHIND_M
                for x in places
            )
        ),
        sum(abs(x - NET_M) < 1.5 for x in places) / 6,  # noqa: PLR2004
        float(bool(row.get("court") or row.get("court_homography") is not None)),
    ]


def ball_place(row: Mapping[str, Any]) -> tuple[float, float] | None:
    """Give the place of the ball in shares of the picture."""
    ball = cast("Mapping[str, Any]", row.get("ball") or {})
    center = ball.get("center")
    return None if center is None else (float(center[0]) / WIDTH, float(center[1]) / HEIGHT)


def rally_table(times: Array, signs: Array, balls: Sequence[tuple[float, float] | None]) -> Array:
    """Give every sample one row: the means of all signs in the windows around it."""
    signs = signs.copy()
    speed = NAMES.index("ball speed")
    for index in range(1, len(times)):
        here, before, gap = balls[index], balls[index - 1], times[index] - times[index - 1]
        if here is not None and before is not None and 0 < gap < 1:
            step = float(np.hypot(here[0] - before[0], here[1] - before[1]))
            signs[index, speed] = min(MAX_STEP, step) / MAX_STEP if step < 2 * MAX_STEP else 0.0
    total = np.concatenate([np.zeros((1, signs.shape[1])), np.cumsum(signs, axis=0)])
    columns: list[Array] = []
    for first, last in pairwise(EDGES):
        begin = np.searchsorted(times, times + first - 1e-6)
        end = np.maximum(begin, np.searchsorted(times, times + last - 1e-6))
        columns.append((total[end] - total[begin]) / np.maximum(1, end - begin)[:, None])
    return np.concatenate(columns, axis=1)
