"""Decide who plays: six people on each side of the net and nobody else.

A coach at the line, a referee and a line judge look like players in many frames, and a player who
was hidden often comes back under another number. Both are settled for the whole shot at once: every
side has six places, every place is one way through the pieces of the tracks, and the best six ways
together win. Whoever fits none of them does not play.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import (  # pyright: ignore[reportMissingTypeStubs]
    percentile_filter as rank_filter,  # pyright: ignore[reportUnknownVariableType]
)
from scipy.optimize import linear_sum_assignment  # pyright: ignore[reportUnknownVariableType]

type Person = dict[str, Any]
type Array = NDArray[np.float64]

SIDE_PLAYERS = 6
LENGTH_M, WIDTH_M = 18.0, 9.0
PLAYER = "player"
PLACED_SHARE, SHORT_S = 0.7, 1.0

STILL_S = 1.0
STILL_M = (0.5, 1.2)
"""Who stays within this reach, along and across, for this long either waits or watches."""
BESIDE_M, WITHIN_M = -0.3, 0.8
"""Somebody still watches the game this far beside the side lines and plays this far within them."""
COACH_M, FRONT_M = 0.7, 2.8
"""Coaches stay away from the net, and their place is this much less certain."""
WATCHER, SERVER, VISITOR = -1.0, 0.2, 0.5
"""Worth of a second outside the court: a watcher, a server who waits, somebody who moves."""
SERVING = frozenset({"serve", "serve run-up", "toss"})
HANDS = [9, 10]
HOLD, HOLD_S = 0.45, 0.1
"""The ball is this near to a hand, in heights of the person, for this long."""
PLAYS, JUMP_M_RANGE, STAND_M = 3.0, (0.15, 0.9), 1.2
"""Only players hit the ball and jump, and who stays higher than that stands on something."""

EDGE_FRAMES = 5
JUMP_M, FASTEST = 1.3, 8.0
"""A track that jumps further than somebody can run is two people."""
OVERLAP_S, OVERLAP_COST = 1.0, 0.7
"""The end of a track often clings to the next person for a while."""
EDGE_S = 0.15
SPREAD_M, SPREAD_SPEED = 0.7, 2.5
LINK_COST = 0.15
OTHER_TRACK = 0.1
LONG_GAP = 0.05
UNLIKELY, UNLIKELY_M = 0.7, 0.1
"""A jump may cost no more than this: the place of somebody half hidden can be far off."""
FURTHEST_M = 5.0
SAME = 0.2
"""The place jumps now and then in the air, while the tracker is sure of the person."""
SCRAP = 0.1
RESCUE_S, RESCUE_SHARE = 0.3, 0.6
"""Length of a part that is kept in doubt, and how much of it must be play."""
SURE_S, TWICE = 0.5, 0.45
LOST_WATCHER = -0.2
LATE = 0.4
"""Seconds of play that a new place must be worth when it begins or ends within the shot."""
BLOCKED = 1e6


@dataclass
class _Part:
    """A stretch of one track that is certainly one person."""

    track: int
    source: int
    frames: list[int] = field(default_factory=list[int])
    people: list[Person] = field(default_factory=list[Person])
    places: Array = field(default_factory=lambda: np.zeros((0, 2)))
    serves: NDArray[np.bool_] = field(default_factory=lambda: np.zeros(0, bool))
    still: NDArray[np.bool_] = field(default_factory=lambda: np.zeros(0, bool))
    """Who stays about where they are; seen on the whole track, so a torn one tells it too."""
    worth: float = 0.0

    @property
    def side(self) -> bool:
        return bool(np.median(self.places[:, 0]) < LENGTH_M / 2)


def _place(person: Mapping[str, Any]) -> tuple[float, float] | None:
    """Metres along the court and across it."""
    xy = person.get("court_xy_m")
    if xy is None or not np.isfinite(xy).all():
        return None
    return LENGTH_M / 2 + xy[0], WIDTH_M / 2 - xy[1]


def _serves(row: Mapping[str, Any], person: Person, place: tuple[float, float]) -> bool:
    """Tell a server, whom the model likes to call a line judge, by the ball and the movement."""
    if 0 <= place[0] <= LENGTH_M:
        return person.get("detail") in SERVING
    if person.get("detail") in SERVING:
        return True
    ball = row.get("ball")
    joints = person.get("joints2d")
    if not ball or ball.get("center") is None or joints is None:
        return False
    hands: Array = np.asarray(joints, np.float64)[HANDS] - np.asarray(ball["center"], np.float64)
    away = float(np.hypot(hands[:, 0], hands[:, 1]).min())
    return bool(away < HOLD * (person["box"][1][1] - person["box"][0][1]))


def _cuts(frames: Array, places: Array, plays: NDArray[np.bool_], fps: float) -> set[int]:
    """Where a track stops being the same person: it jumps, or it changes its trade."""
    count = len(frames)
    beyond = np.zeros(count)
    for index in range(1, count):
        before = np.median(places[max(0, index - EDGE_FRAMES) : index], axis=0)
        after = np.median(places[index : index + EDGE_FRAMES], axis=0)
        gap = (frames[index] - frames[index - 1] + EDGE_FRAMES - 1) / fps
        beyond[index] = float(np.linalg.norm(after - before)) / (JUMP_M + FASTEST * gap)
    # One jump is seen from all the frames around it.
    most = cast(
        "Array", rank_filter(beyond, size=2 * EDGE_FRAMES + 1, mode="nearest", percentile=100)
    )
    cuts = set(np.flatnonzero((beyond > 1) & (beyond == most)).tolist())
    window = max(3, round(fps / 2)) | 1
    padded = np.pad(plays.astype(float), window // 2, mode="edge")
    mostly = np.convolve(padded, np.ones(window) / window, "valid") > 0.5  # noqa: PLR2004
    cuts.update((np.flatnonzero(mostly[1:] != mostly[:-1]) + 1).tolist())
    return cuts


def _parts(rows: Sequence[Mapping[str, Any]], fps: float) -> list[_Part]:
    tracks: dict[int, list[tuple[int, Person, tuple[float, float]]]] = {}
    latest: dict[int, tuple[float, float]] = {}
    for row in reversed(rows):
        for person in row["players"]:
            if place := _place(person):
                latest[int(person["track"])] = place
    for frame, row in enumerate(rows):
        for person in row["players"]:
            track = int(person["track"])
            place = _place(person) or latest.get(track)
            if place is not None:
                latest[track] = place
                tracks.setdefault(track, []).append((frame, person, place))
    parts: list[_Part] = []
    for track, seen in tracks.items():
        frames = np.array([s[0] for s in seen], float)
        places = np.array([s[2] for s in seen])
        serves = np.array([_serves(rows[s[0]], s[1], s[2]) for s in seen])
        plays = np.array([s[1]["role"] == PLAYER for s in seen]) | serves
        still = _still(places, fps)
        cuts = _cuts(frames, places, plays, fps)
        sources = [int(s[1]["id"]) for s in seen]
        cuts.update(i for i in range(1, len(seen)) if sources[i] != sources[i - 1])
        cuts.update((np.flatnonzero(np.diff(frames) > 1) + 1).tolist())
        for first, last in pairwise([0, *sorted(cuts), len(seen)]):
            parts.append(
                _Part(
                    track,
                    sources[first],
                    [s[0] for s in seen[first:last]],
                    [s[1] for s in seen[first:last]],
                    places[first:last],
                    serves[first:last],
                    still[first:last],
                )
            )
    return parts


def _still(places: Array, fps: float) -> NDArray[np.bool_]:
    count = len(places)
    if count < STILL_S * fps / 2:
        return np.zeros(count, bool)
    window = max(3, min(count, round(STILL_S * fps) | 1))
    low, high = (
        cast("Array", rank_filter(places, size=(window, 1), mode="nearest", percentile=share))
        for share in (10, 90)
    )
    return ((high - low) < STILL_M).all(axis=1)


def _worth(part: _Part, fps: float) -> float:
    """Seconds of play that this part shows; less than nothing for somebody who watches."""
    serves = part.serves if part.serves.sum() > HOLD_S * fps else np.zeros(len(part.frames), bool)
    plays = np.array([p["role"] == PLAYER for p in part.people]) | serves
    if plays.mean() < 0.5 and not serves.any():  # noqa: PLR2004
        return WATCHER * len(part.frames) / fps
    x, y = part.places.T
    still = part.still | _still(part.places, fps)
    lasts = len(x) > STILL_S * fps / 2
    window = max(3, min(len(x), round(STILL_S * fps) | 1))
    # How far within the nearer side line.
    middle = cast("Array", rank_filter(y, size=window, mode="nearest", percentile=50))
    within = np.minimum(middle, WIDTH_M - middle)
    doubt = np.where(np.abs(x - LENGTH_M / 2) > FRONT_M, COACH_M, 0)
    waits = np.interp(within - doubt, (BESIDE_M, WITHIN_M), (WATCHER, 1.0))
    behind = (x < 0) | (x > LENGTH_M)
    waits = np.where(behind & (within > 0), SERVER, waits)
    outside = behind | (y < 0) | (y > WIDTH_M)
    # Too short a stretch does not tell whether somebody outside waits or runs.
    value = np.where(still, waits, np.where(outside, VISITOR if lasts else 0.0, 1.0))
    height = np.array([p.get("height_m") or 0.0 for p in part.people], float)
    jumps = (height > JUMP_M_RANGE[0]) & (height < JUMP_M_RANGE[1]) & ~still
    hits = serves | np.array([p.get("skill") not in {None, "none"} for p in part.people])
    value = np.where(jumps | hits, PLAYS, np.where(height > STAND_M, WATCHER, value))
    score = np.array([p["score"] for p in part.people], float)
    return float((value * np.where(value > 0, score, 1)).sum() / fps)


def _link(before: _Part, after: _Part, fps: float) -> float:
    """Return what it costs to believe that both parts are one person."""
    gap = (after.frames[0] - before.frames[-1]) / fps
    if gap < -OVERLAP_S or after.frames[-1] <= before.frames[-1]:
        return BLOCKED
    if after.frames[0] <= before.frames[0]:
        return BLOCKED
    clings = max(0.0, -gap)
    end = int(np.searchsorted(before.frames, after.frames[0]))
    there = np.median(before.places[max(0, end - EDGE_FRAMES) : max(1, end)], axis=0)
    here = np.median(after.places[:EDGE_FRAMES], axis=0)
    away, gap = float(np.linalg.norm(here - there)), max(gap, 1 / fps)
    if away > FURTHEST_M + FASTEST * gap:
        return BLOCKED
    cost = LINK_COST * (away / (SPREAD_M + SPREAD_SPEED * gap)) ** 2
    cost = min(cost, UNLIKELY + UNLIKELY_M * away) + LONG_GAP * min(gap, 5)
    cost += OVERLAP_COST * clings
    if before.source == after.source and before.track == after.track:
        cost *= SAME
    return cost + (OTHER_TRACK if before.track != after.track else 0)


def _ways(parts: list[_Part], length: int, fps: float) -> list[list[_Part]]:
    """Choose the best ways through the parts of one side, one for every place of the team.

    Every part leads to another one, to the end of its way, or to itself when it is left out.
    """
    count = len(parts)
    edge = round(EDGE_S * fps)
    costs = np.full((count + SIDE_PLAYERS, count + SIDE_PLAYERS), BLOCKED)
    for i, before in enumerate(parts):
        for j, after in enumerate(parts):
            costs[i, j] = 0.0 if i == j else _link(before, after, fps) - after.worth
        costs[count:, i] = (LATE if before.frames[0] > edge else 0) - before.worth
        costs[i, count:] = LATE if before.frames[-1] < length - 1 - edge else 0
    costs[count:, count:] = 0
    starts, ends = cast("tuple[Array, Array]", linear_sum_assignment(costs))
    chosen = {int(i): int(j) for i, j in zip(starts, ends, strict=True)}
    ways: list[list[_Part]] = []
    for place in range(count, count + SIDE_PLAYERS):
        way: list[_Part] = []
        at = chosen[place]
        while at < count:
            way.append(parts[at])
            at = chosen[at]
        # A scrap at either end is as likely somebody else.
        while way and way[0].worth < SCRAP:
            way.pop(0)
        while way and way[-1].worth < SCRAP:
            way.pop()
        if way:
            ways.append(way)
    return ways


def _whole(way: list[_Part], parts: Sequence[_Part], taken: set[int]) -> list[_Part]:
    """Put back the scraps of the same tracks before, between and after the parts of a way.

    A jump tears a track into pieces too small to be worth a link.
    """
    result: list[_Part] = []
    for before, after in pairwise([None, *way, None]):
        tracks = {part.track for part in (before, after) if part}
        result += [
            other
            for other in parts
            if id(other) not in taken
            and other.track in tracks
            and other.worth > LOST_WATCHER
            and (before is None or before.frames[-1] < other.frames[0])
            and (after is None or other.frames[-1] < after.frames[0])
        ]
        if after:
            result.append(after)
    taken.update(id(part) for part in result)
    return result


def _overlap(first: Person, second: Person) -> float:
    (a, b), (c, d) = first["box"]
    (e, f), (g, h) = second["box"]
    shared = max(0.0, min(c, g) - max(a, e)) * max(0.0, min(d, h) - max(b, f))
    whole = (c - a) * (d - b) + (g - e) * (h - f) - shared
    return shared / whole if whole > 0 else 0.0


def _rescued(own: Sequence[_Part], ways: list[dict[int, Person]], fps: float) -> None:
    """Never lose somebody who plays: in doubt a side has one more, but nobody twice.

    Who was left out gets a way of their own when the side is short, or when they surely play and
    are no second sight of somebody who was chosen.
    """
    present: dict[int, list[Person]] = {}
    for way in ways:
        for frame, person in way.items():
            present.setdefault(frame, []).append(person)
    kept = {id(person) for people in present.values() for person in people}
    extra: dict[int, list[_Part]] = {}
    for part in sorted(own, key=lambda p: -p.worth):
        seconds = len(part.frames) / fps
        if seconds < RESCUE_S or id(part.people[0]) in kept:
            continue
        others = [present.get(frame, []) for frame in part.frames]
        twice = np.median(
            [
                max((_overlap(person, other) for other in people), default=0.0)
                for person, people in zip(part.people, others, strict=True)
            ]
        )
        if twice > TWICE:
            continue
        x, y = np.median(part.places, axis=0)
        plays = part.worth > RESCUE_SHARE * seconds
        server = not 0 < x < LENGTH_M and 0 < y < WIDTH_M
        short = np.median([len(people) for people in others]) < SIDE_PLAYERS
        if (short and (plays or server)) or (plays and seconds > SURE_S):
            extra.setdefault(part.track, []).append(part)
            for frame, person in zip(part.frames, part.people, strict=True):
                present.setdefault(frame, []).append(person)
    ways += [_people(sorted(parts, key=lambda p: p.frames[0])) for parts in extra.values()]


def _people(way: Iterable[_Part]) -> dict[int, Person]:
    """One person per frame; where two parts overlap the later one counts."""
    return {
        frame: person
        for part in way
        for frame, person in zip(part.frames, part.people, strict=True)
    }


def settle_shot(rows: Sequence[Mapping[str, Any]], fps: float, first_track: int = 1) -> int:
    """Keep in `row["players"]` only who plays, one `track` for each; return the next number.

    Without the court or without time nothing tells who plays: such a shot keeps everybody.
    """
    people = [person for row in rows for person in row["players"]]
    if (
        len(rows) < SHORT_S * fps
        or sum(_place(person) is not None for person in people) < len(people) * PLACED_SHARE
    ):
        return max((int(person["track"]) + 1 for person in people), default=first_track)
    parts = _parts(rows, fps)
    for part in parts:
        part.worth = _worth(part, fps)
    ways: list[dict[int, Person]] = []
    for side in (True, False):
        own = [part for part in parts if part.side is side]
        chosen = _ways(own, len(rows), fps)
        taken = {id(part) for way in chosen for part in way}
        found = [_people(_whole(way, own, taken)) for way in chosen]
        _rescued(own, found, fps)
        ways += found
    ways.sort(key=lambda way: (min(way), -len(way)))
    lists: list[list[Person]] = [[] for _ in rows]
    for track, way in enumerate(ways, first_track):
        for frame, person in way.items():
            lists[frame].append({**person, "track": track})
    for row, chosen_people in zip(rows, lists, strict=True):
        cast("dict[str, Any]", row)["players"] = chosen_people
    return first_track + len(ways)
