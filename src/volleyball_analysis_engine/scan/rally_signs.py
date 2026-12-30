"""What every sample of a sparse scan shows about play.

A few pictures a second are too few for the names that the perception model gives to the state of
the ball and of the teams, and in a hall it never saw they are wrong at any rate. So play is told
from what can be measured: how many stand on each side, how fast they go, how many stand still, and
whether the ball flies above everybody. No single sign tells a rally: players walk, throw balls
back and warm up. So `rally_model` reads them as a sequence.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from volleyball_analysis_engine.court.fixed_court import CourtMatch, project

Array = NDArray[np.float64]
Row = Mapping[str, Any]
WIDTH, HEIGHT = 1280.0, 720.0
COURT_M, NET_M = 18.0, 9.0
SKILLS = ("receiving", "setting", "spiking", "blocking")
SERVING = frozenset({"serve", "serve run-up"})
READY = frozenset({"ready", "side-step", "run-up", "jump", "jump set", "dig", "dive", "spike"})
SIDESTEPS = frozenset({"side-step", "backwards"})
BEHIND_M, FAR_BEHIND_M = 0.3, 5.0
STEPS_IN_M, SERVES_WITHIN_M = 0.6, 6.0
SERVES = SERVING | {"toss", "holds the ball"}
LISTENING = frozenset({"ready", "side-step", "dig", "dive", "receive"})
"""How the team waits that receives the serve."""
AT_NET_M, DEEP_M = 2.5, 5.0
SIDE_NAMES = ("players", "at the net", "deep", "depth", "spread", "listens", "stands", "server")
AROUND_M = 0.5, 1.0
"""So far beside the long and the side line somebody still belongs to the court."""
FASTEST = 8.0
"""Metres a second. More is another player with the same number."""
JOGGING = 3.0
MAX_STEP = 0.25
"""Share of the picture. A ball that jumps farther between two samples is another ball."""
NAMES = (
    "ball seen",
    "ball score",
    "ball speed",
    "ball height",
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
    "both sides",
    "mean speed",
    "top speed",
    "stands",
    "sidesteps",
    "ball above all",
)


def _number(value: Any) -> float:  # noqa: ANN401
    return float(value) if value is not None and np.isfinite(value) else 0.0


def _players(row: Row) -> list[Row]:
    return [person for person in row["people"] if person.get("role") == "player"]


def _places(row: Row) -> dict[int, tuple[float, float]]:
    """Where every player stands, in metres from the middle of the court."""
    return {
        player["id"]: (player["court_xy_m"][0], player["court_xy_m"][1])
        for player in _players(row)
        if player.get("court_xy_m") is not None
    }


def _speeds(row: Row, before: Row | None, step_s: float) -> list[float]:
    """Metres a second of everybody who was also seen in the sample before."""
    if before is None or before["shot"] != row["shot"]:
        return []
    earlier = _places(before)
    return [
        min(FASTEST, float(np.hypot(x - earlier[track][0], y - earlier[track][1])) / step_s)
        for track, (x, y) in _places(row).items()
        if track >= 0 and track in earlier
    ]


def _sample_signs(row: Row, before: Row | None, step_s: float) -> list[float]:
    players, places = _players(row), list(_places(row).values())
    count = max(1, len(players))
    ball = cast("Row", row.get("ball") or {})
    center = ball.get("center")
    details = [str(player.get("detail")) for player in players]
    skills = [player.get("skill") for player in players]
    tops = [player["box"][0][1] for player in players]
    heights = [(player["box"][1][1] - player["box"][0][1]) / HEIGHT for player in players]
    along = [NET_M + x for x, _ in places]
    on_court = [
        x for x, y in places if abs(x) <= NET_M + AROUND_M[0] and abs(y) <= NET_M / 2 + AROUND_M[1]
    ]
    left = sum(x < 0 for x in on_court)
    speeds = _speeds(row, before, step_s)
    return [
        float(center is not None),
        _number(ball.get("score")),
        0.0,
        1.0 - center[1] / HEIGHT if center is not None else 0.5,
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
                for x in along
            )
        ),
        sum(abs(x - NET_M) < 1.5 for x in along) / 6,  # noqa: PLR2004
        float(row.get("court_homography") is not None),
        min(left, len(on_court) - left, 6) / 6,
        float(np.mean(speeds)) / JOGGING if speeds else 0.0,
        max(speeds, default=0.0) / FASTEST,
        sum(item == "stand" for item in details) / count,
        sum(item in SIDESTEPS for item in details) / count,
        float(center is not None and bool(tops) and center[1] < min(tops)),
    ]


def on_marked_court(rows: Sequence[Row], court: CourtMatch) -> list[Row]:
    """Put everybody on the court that a person locked, by the feet.

    In a hall whose floor has one colour the model finds the court in one picture of four. Without
    it nobody stands behind an end line and no side has players, and most rallies are missed.
    """
    to_court = np.linalg.inv(court.court_to_image)
    placed: list[Row] = []
    for row in rows:
        people: list[Row] = []
        for person in row["people"]:
            (left, _), (right, bottom) = person["box"]
            foot = np.asarray([[(left + right) / 2 / WIDTH, bottom / HEIGHT]])
            place = project(to_court, foot)[0] - (NET_M, NET_M / 2)
            seen = bool(np.isfinite(place).all())
            people.append({**person, "court_xy_m": place.tolist() if seen else None})
        placed.append({**row, "people": people, "court_homography": court.court_to_image})
    return placed


def sample_signs(rows: Sequence[Row], step_s: float) -> list[list[float]]:
    """Say what every sample of one sequence shows; the speed of the ball comes later."""
    befores = [None, *rows[:-1]]
    return [_sample_signs(row, before, step_s) for before, row in zip(befores, rows, strict=True)]


def at_the_end_lines(row: Row) -> tuple[float, float]:
    """How much somebody behind the left and the right end line looks like the server."""
    behind = [0.0, 0.0]
    for player in _players(row):
        if player.get("court_xy_m") is None:
            continue
        along, across = player["court_xy_m"][:2]
        beyond = abs(along) - NET_M
        if not -STEPS_IN_M < beyond < FAR_BEHIND_M or abs(across) > SERVES_WITHIN_M:
            continue
        weight = 1.0 if beyond > 0 else 0.3
        behind[int(along > 0)] += weight * (2 if player.get("detail") in SERVES else 1)
    return behind[0], behind[1]


def ball_place(row: Row) -> tuple[float, float] | None:
    """Give the place of the ball in shares of the picture."""
    center = cast("Row", row.get("ball") or {}).get("center")
    return None if center is None else (float(center[0]) / WIDTH, float(center[1]) / HEIGHT)


def side_signs(row: Row) -> tuple[float, ...]:
    """Say how the left and then the right side stand; who serves stands unlike who receives."""
    placed = [player for player in _players(row) if player.get("court_xy_m") is not None]
    signs: list[float] = []
    for sign, server in zip((-1, 1), at_the_end_lines(row), strict=True):
        team = [
            player
            for player in placed
            if 0 < player["court_xy_m"][0] * sign <= NET_M + 1
            and abs(player["court_xy_m"][1]) <= NET_M / 2 + 1
        ]
        depth = np.asarray([abs(player["court_xy_m"][0]) for player in team])
        count = max(1, len(team))
        signs += [
            min(7, len(team)) / 6,
            min(4, int((depth < AT_NET_M).sum())) / 3,
            int((depth > DEEP_M).sum()) / 3,
            float(depth.mean()) / NET_M if team else 0.0,
            float(np.std([player["court_xy_m"][1] for player in team])) / 3 if team else 0.0,
            sum(p.get("detail") in LISTENING or p.get("skill") == "receiving" for p in team)
            / count,
            sum(player.get("detail") == "stand" for player in team) / count,
            min(3.0, server) / 2,
        ]
    return tuple(signs)


def rally_inputs(
    times: Array,
    signs: Array,
    balls: Sequence[tuple[float, float] | None],
    cuts: Sequence[bool],
    sides: Array,
) -> Array:
    """Put everything about the samples of one stretch side by side, one row for each sample."""
    signs = signs.copy()
    ball = np.zeros((len(times), 4))
    speed = NAMES.index("ball speed")
    for index, here in enumerate(balls):
        if here is None:
            continue
        ball[index, :2] = 2 * (here[0] - 0.5), 2 * (here[1] - 0.5)
        before = balls[index - 1] if index else None
        if before is None or not 0 < times[index] - times[index - 1] < 1:
            continue
        across, down = here[0] - before[0], here[1] - before[1]
        step = float(np.hypot(across, down))
        if step < 2 * MAX_STEP:
            signs[index, speed] = min(MAX_STEP, step) / MAX_STEP
            ball[index, 2:] = 6 * across, 6 * down
    return np.column_stack([signs, ball, np.asarray(cuts, dtype=float), sides])
