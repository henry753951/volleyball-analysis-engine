"""Join the pieces of a player that a causal tracker has torn apart.

A live tracker must decide at once. A finished clip can be read in both directions: a number that
changed for two frames, a referee's label on a player and a person seen twice are all visible
afterwards. Nothing is detected here; short holes are bridged from both of their edges.
"""

from __future__ import annotations

from bisect import bisect_right
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment  # pyright: ignore[reportUnknownVariableType]
from scipy.sparse import coo_array
from scipy.sparse.csgraph import (  # pyright: ignore[reportMissingTypeStubs]
    connected_components,  # pyright: ignore[reportUnknownVariableType]
)

type Person = dict[str, Any]
type Vector = NDArray[np.float64]

PLAYER = "player"
SERVING = frozenset({"serve", "serve run-up", "toss"})
SERVES_SECONDS = 0.1
# All distances are shares of the height of the person in the picture.
STEP = 0.22
SLACK = 0.3
DRIFT = 0.035
LINK_SECONDS = 1.5
SWAP_COST = 0.35
SIZE_COST = 1.5
FORBIDDEN = 1e6
LARGEST_TABLE = 4_000_000
"""Links to choose from at once. A tracker that loses everybody all the time gets the cheapest."""
DUPLICATE_IOU = 0.6
DUPLICATE_POSE = 0.12
SPEED_FRAMES = 8
KEEP_SECONDS = 0.25
FILL_SECONDS = 0.25
MOST_PEOPLE = 18
"""More than play: who of them does is decided later, see `court_roster`."""
NET_M = 0.6
FLAT = ("box", "joints2d", "joints3d_m", "court_xy_m", "anchor")


@dataclass
class _Piece:
    """Consecutive sightings under one number."""

    source: int
    frames: list[int] = field(default_factory=list[int])
    people: list[Person] = field(default_factory=list[Person])

    def place(self, index: int) -> Vector:
        """Middle of the feet line and the height of the box."""
        (left, top), (right, bottom) = self.people[index]["box"]
        return np.array([(left + right) / 2, bottom, bottom - top], float)

    def speed(self, *, end: bool) -> Vector:
        """Movement per frame at one edge."""
        count = min(SPEED_FRAMES, len(self.frames))
        if count < 2:  # noqa: PLR2004
            return np.zeros(2)
        first, last = (len(self.frames) - count, -1) if end else (0, count - 1)
        span = self.frames[last] - self.frames[first]
        return (self.place(last)[:2] - self.place(first)[:2]) / max(1, span)


def _overlap(first: Person, second: Person) -> float:
    (a, b), (c, d) = first["box"]
    (e, f), (g, h) = second["box"]
    shared = max(0.0, min(c, g) - max(a, e)) * max(0.0, min(d, h) - max(b, f))
    whole = (c - a) * (d - b) + (g - e) * (h - f) - shared
    return shared / whole if whole > 0 else 0.0


def _same_body(first: Person, second: Person) -> bool:
    """Players may stand in front of each other. Only the same limbs make it the same person."""
    if _overlap(first, second) < DUPLICATE_IOU:
        return False
    height = max(1.0, first["box"][1][1] - first["box"][0][1])
    joints = np.asarray(first["joints2d"], float) - np.asarray(second["joints2d"], float)
    return float(np.median(np.hypot(*joints.T))) < DUPLICATE_POSE * height


def _pieces(rows: Sequence[Mapping[str, Any]]) -> list[_Piece]:
    lengths = Counter(int(p["id"]) for row in rows for p in row.get("people", ()))
    done: list[_Piece] = []
    active: dict[int, _Piece] = {}
    for frame, row in enumerate(rows):
        seen: list[Person] = []
        ranked = sorted(row.get("people", ()), key=lambda p: (-lengths[int(p["id"])], -p["score"]))
        for person in ranked:
            if int(person["id"]) < 0 or any(_same_body(person, other) for other in seen):
                continue
            seen.append(person)
        current: dict[int, _Piece] = {}
        for person in seen:
            source = int(person["id"])
            piece = active.get(source)
            if piece is not None:
                before, now = piece.place(-1), _Piece(source, [frame], [person]).place(0)
                gap = frame - piece.frames[-1]
                limit = (STEP + STEP * gap) * max(before[2], now[2])
                if np.hypot(*(now[:2] - before[:2])) > limit or _across_net(
                    piece.people[-1], person
                ):
                    piece = None
            if piece is None:
                piece = _Piece(source)
                done.append(piece)
            piece.frames.append(frame)
            piece.people.append(person)
            current[source] = piece
        active = current
    return done


def _across_net(first: Person, second: Person) -> bool:
    here, there = first.get("court_xy_m"), second.get("court_xy_m")
    return (
        here is not None
        and there is not None
        and here[0] * there[0] < 0
        and min(abs(here[0]), abs(there[0])) > NET_M
    )


def _cost(before: _Piece, after: _Piece, reach: int) -> float:
    gap = after.frames[0] - before.frames[-1]
    if not 0 < gap <= reach or _across_net(before.people[-1], after.people[0]):
        return FORBIDDEN
    a, b = before.place(-1), after.place(0)
    height = max(a[2], b[2], 1.0)
    # Meet in the middle: each side goes on as it moved, less and less certain with time.
    trust = gap / (1 + gap / SPEED_FRAMES)
    ahead = a[:2] + before.speed(end=True) * trust
    back = b[:2] - after.speed(end=False) * trust
    away = min(np.hypot(*(ahead - b[:2])), np.hypot(*(back - a[:2])), np.hypot(*(a[:2] - b[:2])))
    cost = away / height / (SLACK + DRIFT * gap)
    cost += SIZE_COST * abs(np.log(max(a[2], 1.0) / max(b[2], 1.0))) / (1 + gap / SPEED_FRAMES)
    if before.source != after.source:
        cost += SWAP_COST
    return cost if cost < 1 + SWAP_COST else FORBIDDEN


def _best_links(links: Mapping[tuple[int, int], float], count: int) -> dict[int, int]:
    """Choose the links that cost least together; everybody can also stay alone.

    Pieces that no chain of links connects cannot take each other's place, so every group is solved
    by itself. One table for all of a long shot with a restless tracker would fill the memory.
    """
    if not links:
        return {}
    first, second = np.array(list(links)).T
    graph = coo_array((np.ones(len(links)), (first, second)), shape=(count, count))
    groups = cast("list[int]", connected_components(graph, directed=False)[1])
    members: dict[int, list[tuple[int, int]]] = {}
    for link in links:
        members.setdefault(int(groups[link[0]]), []).append(link)
    following: dict[int, int] = {}
    for group in members.values():
        befores, afters = sorted({i for i, _ in group}), sorted({j for _, j in group})
        rows, columns = len(befores), len(afters)
        if rows * columns > LARGEST_TABLE:
            taken: set[int] = set()
            for i, j in sorted(group, key=lambda link: links[link]):
                if i not in following and j not in taken and links[i, j] < 2 * (1 + SWAP_COST):
                    following[i] = j
                    taken.add(j)
            continue
        table = np.zeros((rows + columns, columns + rows))
        table[:rows, :columns] = FORBIDDEN
        table[:rows, columns:] = table[rows:, :columns] = 1 + SWAP_COST
        for i, j in group:
            table[befores.index(i), afters.index(j)] = links[i, j]
        chosen = cast("tuple[Vector, Vector]", linear_sum_assignment(table))
        for at, to in zip(*(side.tolist() for side in chosen), strict=True):
            if at < rows and to < columns and (befores[at], afters[to]) in links:
                following[befores[at]] = afters[to]
    return following


def _joined(pieces: list[_Piece], reach: int) -> list[_Piece]:
    """Give every end at most one beginning, the best choice for all of them together."""
    pieces = sorted(pieces, key=lambda p: p.frames[0])
    count = len(pieces)
    begins = [piece.frames[0] for piece in pieces]
    links: dict[tuple[int, int], float] = {}
    for i, before in enumerate(pieces):
        end = before.frames[-1]
        for j in range(bisect_right(begins, end), bisect_right(begins, end + reach)):
            if (cost := _cost(before, pieces[j], reach)) < FORBIDDEN:
                links[i, j] = cost
    following = _best_links(links, count)
    result: list[_Piece] = []
    for start in sorted(set(range(count)) - set(following.values())):
        whole = _Piece(pieces[start].source)
        at: int | None = start
        while at is not None:
            whole.frames += pieces[at].frames
            whole.people += pieces[at].people
            at = following.get(at)
        result.append(whole)
    return result


def _between(first: Person, second: Person, share: float) -> Person:
    person = {**(first if share < 0.5 else second)}  # noqa: PLR2004
    for key in FLAT:
        a, b = first.get(key), second.get(key)
        if a is None or b is None:
            person[key] = None if key != "box" else person[key]
        else:
            person[key] = (
                np.asarray(a, float) * (1 - share) + np.asarray(b, float) * share
            ).tolist()
    a, b = first.get("height_m"), second.get("height_m")
    person["height_m"] = None if a is None or b is None else a * (1 - share) + b * share
    person["score"] = min(first["score"], second["score"])
    person["filled"] = True
    return person


def _plays(piece: _Piece, fps: float) -> bool:
    """Tell a player. Who waits behind the line to serve is a line judge to the model."""
    if sum(p["role"] == PLAYER for p in piece.people) * 2 > len(piece.people):
        return True
    return sum(p.get("detail") in SERVING for p in piece.people) > SERVES_SECONDS * fps


def repair_shot(rows: Sequence[Mapping[str, Any]], fps: float, first_track: int = 1) -> int:
    """Write the players of one uninterrupted shot to `row["players"]`; return the next number.

    Every player carries a `track` that holds for the whole shot. The model's own list stays.
    """
    pieces = _joined(_pieces(rows), max(1, round(LINK_SECONDS * fps)))
    keep = max(2, round(KEEP_SECONDS * fps))
    players = [
        piece
        for piece in pieces
        if len(piece.frames) >= min(keep, max(1, len(rows) // 2)) and _plays(piece, fps)
    ]
    players.sort(key=lambda p: (-len(p.frames), p.frames[0]))
    crowd = np.zeros(len(rows), int)
    chosen: list[_Piece] = []
    for piece in players:
        at = np.asarray(piece.frames)
        # Whoever is mostly one too many is somebody at the side of the court.
        if np.median(crowd[at]) >= MOST_PEOPLE:
            continue
        crowd[at] += 1
        chosen.append(piece)
    chosen.sort(key=lambda p: p.frames[0])
    lists: list[list[Person]] = [[] for _ in rows]
    reach = max(1, round(FILL_SECONDS * fps))
    for track, piece in enumerate(chosen, first_track):
        for index, (frame, person) in enumerate(zip(piece.frames, piece.people, strict=True)):
            lists[frame].append({**person, "track": track})
            if index + 1 == len(piece.frames):
                continue
            gap = piece.frames[index + 1] - frame
            if 1 < gap <= reach:
                for step in range(1, gap):
                    filled = _between(person, piece.people[index + 1], step / gap)
                    lists[frame + step].append({**filled, "track": track})
    for row, people in zip(rows, lists, strict=True):
        cast("dict[str, Any]", row)["players"] = people
    return first_track + len(chosen)
