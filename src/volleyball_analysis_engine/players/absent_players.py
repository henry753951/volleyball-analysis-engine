"""Keep a player on the court who is out of sight.

Six people play on each side until the rally is over. Somebody who is covered, or whom the camera
left behind, has not gone: they stay where they were seen last, stand quietly and walk to where
they are seen next. Such samples carry `held`. They are memory, and nothing may be measured on them.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from volleyball_analysis_engine.court.floor_camera import FloorCamera

from .body_solver import bone_lengths, possible, trunk_axes

type Person = dict[str, Any]
type Array = NDArray[np.float64]
type Frames = NDArray[np.int64]

SIDE_PLAYERS = 6
MIDDLE_M = 9.0
ANKLE_M = 0.09
FEWEST_FRAMES = 15
FADE_S = 0.3
"""A movement dies away in about this time, and a pose becomes a quiet one."""
CALM_SPEED = 0.6
SPAN = 5
WALK_SPEED, NEAR_M, CHEST_M = 2.5, 0.7, 1.1
QUIET = {"action": "standing", "detail": "stand", "body": "standing", "skill": "none"}


def _ease(value: Array) -> Array:
    value = np.clip(value, 0, 1)
    return value * value * (3 - 2 * value)


def _turn(angle: Array) -> Array:
    """Rotations about the vertical, [n, 3, 3]."""
    cos, sin, one, zero = np.cos(angle), np.sin(angle), np.ones_like(angle), np.zeros_like(angle)
    return np.stack([cos, -sin, zero, sin, cos, zero, zero, zero, one], -1).reshape(-1, 3, 3)


def _heading(body: Array) -> Array:
    """Angle on the floor to which the hips point, [n]."""
    ahead = trunk_axes(body, 11).ahead + 0.3 * trunk_axes(body, 5).ahead
    return np.arctan2(ahead[:, 1], ahead[:, 0])


class _Cover:
    """Which places on the court are hidden behind people, or outside the picture."""

    def __init__(self, frames: Sequence[Mapping[str, Any]], camera: FloorCamera) -> None:
        self.camera = camera
        self.boxes: list[Array] = [
            np.array([p["box"] for p in frame["people"] if p.get("box")], float).reshape(-1, 4)
            for frame in frames
        ]

    def hidden(self, places: Array, times: Frames) -> float:
        """Share of the times at which somebody at these places would not be seen."""
        points = np.column_stack([places, np.full(len(places), CHEST_M)])[:, None]
        pixels = self.camera.look(points, times)[0][:, 0]
        count = 0
        for index, time in enumerate(cast("list[int]", times.tolist())):
            x, y = float(pixels[index, 0]), float(pixels[index, 1])
            left, top, right, bottom = self.boxes[time].T
            inside = (left < x) & (x < right) & (top < y) & (y < bottom)
            count += x < 0 or bool(np.any(inside))
        return count / max(1, len(times))


class _Seen:
    """What is known of one player: place, height and joints relative to the place."""

    def __init__(self, frames: list[int], people: list[Person], fps: float) -> None:
        self.at: Frames = np.array(frames, np.int64)
        self.people = people
        self.place: Array = np.array([p["ground"][:2] for p in people], float)
        self.height = np.array([p["height"] or 0.0 for p in people], float)
        body = np.array([p["xyz"] for p in people], float)
        body[..., :2] -= self.place[:, None]
        body[..., 2] += (ANKLE_M - body[:, 15:, 2].min(axis=1))[:, None]
        self.body = body
        self.fps = fps
        self.heading = _heading(body)
        # The usual quiet stance of this player, turned to one direction.
        step = np.linalg.norm(np.diff(self.place, axis=0, prepend=self.place[:1]), axis=1) * fps
        calm = (step < CALM_SPEED) & (self.height < 0.03)  # noqa: PLR2004
        chosen = np.flatnonzero(calm) if calm.sum() >= FEWEST_FRAMES else np.arange(len(body))
        turned = np.einsum("nij,nkj->nki", _turn(-self.heading[chosen]), body[chosen])
        middle = np.median(turned, axis=0)
        self.stance = turned[np.argmin(np.abs(turned - middle).sum((1, 2)))]
        self.lengths = bone_lengths(body)

    def walk(self, before: int, after: int, times: Frames, cover: _Cover | None) -> Array:
        """How much of the way from one side of a hole to the other is done.

        Somebody who stands in the open would have been seen, so they walk when that fits the film
        best: at once, in the middle or at the end.
        """
        whole = float(self.at[after] - self.at[before])
        way = float(np.hypot(*(self.place[after] - self.place[before]).tolist()))
        needed = min(whole, max(2 * FADE_S, way / WALK_SPEED) * self.fps)
        since = times - self.at[before]
        shares = [_ease((since - start) / needed) for start in np.linspace(0, whole - needed, 3)]
        if cover is None or whole - needed < FADE_S * self.fps or way < NEAR_M:
            return shares[1]
        steps = slice(None, None, max(1, round(self.fps / 10)))
        return max(
            shares,
            key=lambda share: cover.hidden(
                self.place[before]
                + (self.place[after] - self.place[before]) * share[steps][:, None],
                times[steps],
            ),
        )

    def speed(self, index: int, *, after: bool) -> Array:
        """Metres per second at one end of a hole."""
        other = index + SPAN if after else index - SPAN
        other = min(max(other, 0), len(self.at) - 1)
        span = self.at[other] - self.at[index]
        if not span or abs(span) > 2 * SPAN:
            return np.zeros(2)
        speed = (self.place[other] - self.place[index]) * self.fps / span
        return speed * min(1.0, 5.0 / max(1e-6, float(np.hypot(*speed.tolist()))))

    def between(
        self, before: int | None, after: int | None, times: Frames, cover: _Cover | None = None
    ) -> tuple[Array, Array]:
        """Place and joints at `times` in a hole after sample `before` and ahead of `after`."""
        fade = FADE_S * self.fps
        weights: list[Array] = []
        places: list[Array] = []
        angles: list[float] = []
        for index, later in ((before, False), (after, True)):
            if index is None:
                weights.append(np.zeros(len(times)))
                places.append(np.zeros((len(times), 2)))
                angles.append(0.0)
                continue
            away = np.abs(times - self.at[index])
            carried = FADE_S * (1 - np.exp(-away / fade))[:, None] * self.speed(index, after=later)
            places.append(self.place[index] + (-carried if later else carried))
            weights.append(1 - _ease(away / (2 * fade)))
            angles.append(float(self.heading[index]))
        if before is None or after is None:
            share = np.full(len(times), 0.0 if after is None else 1.0)
            angles = [angles[0] if after is None else angles[1]] * 2
        else:
            share = self.walk(before, after, times, cover)
        place = places[0] * (1 - share[:, None]) + places[1] * share[:, None]
        turn = (angles[1] - angles[0] + np.pi) % (2 * np.pi) - np.pi
        stance = np.einsum("nij,kj->nki", _turn(angles[0] + turn * share), self.stance)
        # In a short hole the poses of both sides meet, in a long one the player stands in between.
        total = np.maximum(1.0, weights[0] + weights[1])
        body = stance * (1 - (weights[0] + weights[1]) / total)[:, None, None]
        for index, weight in zip((before, after), weights, strict=True):
            if index is not None:
                body = body + self.body[index] * (weight / total)[:, None, None]
        body = possible(body, self.lengths, self.fps)
        body[..., 2] += (ANKLE_M - body[:, 15:, 2].min(axis=1))[:, None]
        # Somebody who vanished in the air comes down.
        lift = np.zeros(len(times))
        for index, weight in zip((before, after), weights, strict=True):
            if index is not None:
                lift = np.maximum(lift, self.height[index] * weight)
        body[..., :2] += place[:, None]
        body[..., 2] += lift[:, None]
        return place, body


def _sides(tracks: Mapping[int, _Seen]) -> dict[int, bool]:
    return {k: bool(np.median(t.place[:, 0]) < MIDDLE_M) for k, t in tracks.items()}


def _held(
    seen: Person, place: Array, body: Array, frame: int, camera: FloorCamera | None
) -> Person:
    """Return a sample like the last one that was seen, at another place, marked as memory."""
    low = float(body[15:, 2].min() - ANKLE_M)
    person = {
        **seen,
        "ground": [*place.round(3).tolist(), 0.0],
        "xyz": body.round(3).tolist(),
        "height": round(max(0.0, low), 3),
        "steady": True,
        "held": True,
        **{key: value for key, value in QUIET.items() if key in seen},
    }
    if "airborne" in seen:
        person["airborne"] = False
    if "prob" in seen:
        person["prob"] = 0.0
    if camera is not None and seen.get("uv") is not None:
        at = np.array([frame], np.int64)
        pixels, _ = camera.look(body[None], at)
        foot, _ = camera.look(np.array([[[*place, 0.0]]]), at)
        person["uv"] = pixels[0].round(1).tolist()
        person["foot"] = foot[0, 0].round(2).tolist()
        low_corner, high_corner = pixels[0].min(axis=0), pixels[0].max(axis=0)
        margin = 0.06 * float((high_corner - low_corner)[1])
        person["box"] = [*(low_corner - margin).round(1), *(high_corner + margin).round(1)]
        person["box"] = [float(v) for v in person["box"]]
    return person


def keep_on_court(
    frames: Sequence[Mapping[str, Any]], fps: float, camera: FloorCamera | None = None
) -> None:
    """Add everybody who is out of sight for a while to `people` of a shot, in place."""
    found: dict[int, tuple[list[int], list[Person]]] = {}
    for index, frame in enumerate(frames):
        for person in frame["people"]:
            if person["ground"] is not None and person["xyz"] is not None:
                at, people = found.setdefault(int(person["id"]), ([], []))
                at.append(index)
                people.append(person)
    tracks = {
        key: _Seen(at, people, fps)
        for key, (at, people) in found.items()
        if len(at) >= min(FEWEST_FRAMES, len(frames))
    }
    sides = _sides(tracks)
    cover = _Cover(frames, camera) if camera else None
    crowd = np.zeros((len(frames), 2), int)
    for key, (at, people) in found.items():
        side = sides.get(key, bool(people[0]["ground"][0] < MIDDLE_M))
        crowd[at, int(side)] += 1
    # Whoever was seen longest has the first right to one of the six places.
    for key, track in sorted(tracks.items(), key=lambda item: -len(item[1].at)):
        side = int(sides[key])
        edges = [-1, *np.flatnonzero(np.diff(track.at) > 1).tolist(), len(track.at) - 1]
        for edge in edges:
            before = edge if edge >= 0 else None
            after = edge + 1 if edge + 1 < len(track.at) else None
            first = 0 if before is None else int(track.at[before]) + 1
            last = len(frames) if after is None else int(track.at[after])
            times = np.arange(first, last)
            free = crowd[times, side] < SIDE_PLAYERS
            if not free.any():
                continue
            places, bodies = track.between(before, after, times, cover)
            seen = track.people[before if before is not None else after or 0]
            for time, place, body in zip(
                times[free].tolist(), places[free], bodies[free], strict=True
            ):
                held = _held(seen, place, body, time, camera)
                people_now = cast("list[Person]", frames[time]["people"])
                half = [p for p in people_now if int(p["id"]) == key]
                if half:
                    # Seen in the picture, but not where on the court: that part is memory.
                    body_keys = ("ground", "xyz", "height", "steady", "held")
                    half[0].update({name: held[name] for name in body_keys})
                else:
                    people_now.append(held)
                crowd[time, side] += 1
