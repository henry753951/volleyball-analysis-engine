"""Make the 3D bodies of a shot move like people.

Every frame is estimated on its own, so a player who stands still slides about, bones change their
length and feet skate, and whoever is covered for a moment is gone. This pass sees the whole shot at
once: it holds the place of somebody who stands, lets a jump follow gravity, finds the body that a
person can have and the film shows, pins a foot for as long as it carries weight, and keeps a player
on the court until they are seen again.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import (  # pyright: ignore[reportMissingTypeStubs]
    grey_closing,  # pyright: ignore[reportUnknownVariableType]
    maximum_filter1d,  # pyright: ignore[reportUnknownVariableType]
    median_filter,  # pyright: ignore[reportUnknownVariableType]
)

from volleyball_analysis_engine.court.floor_camera import FloorCamera, floor_camera

from .absent_players import keep_on_court
from .body_solver import LIMBS, Bones, Sight, bend_leg, follow, smooth, solve_body, trunk_axes, unit

__all__ = ["GRAVITY", "LIMBS", "steady_shot", "steady_track"]

Array = NDArray[np.float64]
Flags = NDArray[np.bool_]
JOINTS = 17
ANKLE_M = 0.09
GRAVITY = 9.81
PICTURES = ((1280, 720), (1920, 1080), (2560, 1440), (3840, 2160))

GAP_S = 0.25
"""A player whose 3D is missing for less than this gets it from both sides."""
STAND_SPEED = 0.35
STAND_S = 0.3
STAND_PIECE_S = 1.5
CONTACT_HEIGHT_M = 0.17
CONTACT_SPEED = 1.12
CONTACT_REACH_M = 0.16
PIN_M, SWING_M, STEP_FORCE = 0.0005, 0.08, 20.0
"""How exactly a standing foot keeps its place, how freely a stepping one is drawn towards it, and
the acceleration (m/s2) that this may cost."""
FLIGHT_S = (0.2, 0.87)
OFF_FLOOR_M = 0.05
RISES = (0.3, 1.6, 0.15)
EDGE_S = 0.08
DASH_M, DASH_FORCE = 0.5, 12.0
SIZES = (0.88, 1.08)
"""The model gives everybody about the same size; the film tells how tall they are."""
DEEPER_M = 0.35
HIDDEN, GUESSED = 0.15, 0.3
"""Trust in a joint behind somebody else and in a person who was filled in."""
_WEIGHTS = np.array(
    [0.016] * 5 + [0.15] * 2 + [0.03] * 2 + [0.02] * 2 + [0.14] * 2 + [0.1] * 2 + [0.02] * 2
)
MASS = _WEIGHTS / _WEIGHTS.sum()
"""Share of the weight that each joint stands for."""


@dataclass(frozen=True, slots=True)
class _Build:
    """How a player is built: the same in every part of the track."""

    size: float
    bones: Bones


@dataclass(slots=True)
class _Track:
    frames: list[int]
    people: list[dict[str, Any]]
    build: _Build | None = None


def _median(values: Array, size: int) -> Array:
    return cast("Array", median_filter(values, size=(size | 1, 1), mode="nearest"))


def smoothed(values: Array, penalty: float, tolerance: float) -> Array:
    """Follow the samples; one that is far off the path counts less and less."""
    if len(values) < 5:  # noqa: PLR2004
        return values.copy()
    weights = np.ones(len(values))
    path = values
    for _ in range(4):
        path = follow(values, weights, np.full(len(values) - 2, penalty))
        weights = 1 / (1 + (np.linalg.norm(path - values, axis=1) / tolerance) ** 2)
    return path


def _speed(values: Array, fps: float) -> Array:
    if len(values) < 2:  # noqa: PLR2004
        return np.zeros(len(values))
    return np.linalg.norm(np.gradient(values, axis=0), axis=-1) * fps


def _runs(flags: Flags) -> list[tuple[int, int]]:
    edges = np.flatnonzero(np.diff(np.concatenate(([0], flags.astype(int), [0]))))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2], strict=True)]


def _place(ground: Array, fps: float) -> Array:
    """Smooth the way over the floor; somebody who stands keeps one place."""
    scale = fps / 60
    path = smooth(_median(ground, round(15 * scale)), 7 * scale)
    slow = smooth(_median(ground, round(31 * scale)), 24 * scale)
    standing = _speed(slow, fps) < STAND_SPEED
    held = path.copy()
    weight = np.zeros(len(path))
    for first, last in _runs(standing):
        if last - first < STAND_S * fps:
            continue
        weight[first:last] = 1
        pieces = max(1, round((last - first) / (STAND_PIECE_S * fps)))
        bounds = np.linspace(first, last, pieces + 1).astype(int)
        places = np.array([np.median(path[a:b], axis=0) for a, b in pairwise(bounds)])
        # Only a step is a new place; what is left of a slow drift is the camera's.
        place = places[0]
        for (a, b), new in zip(pairwise(bounds), places, strict=True):
            if np.linalg.norm(new - place) > 0.25:  # noqa: PLR2004
                place = new
            held[a:b] = place
    blend = smooth(weight, 6 * scale)[:, None]
    return smooth(held, 6 * scale) * blend + path * (1 - blend)


def _not_away(ground: Array, fps: float) -> Array:
    """Take back a dash away from the camera and back again that nobody can run.

    The place of somebody whose feet are hidden, or who is off the floor, slips into the depth.
    """
    result = ground.copy()
    window = round(FLIGHT_S[1] * fps)
    if len(ground) < window // 2:
        return result
    calm = smooth(ground, 1.5 * fps / 60)
    dip = cast("Array", grey_closing(calm[:, 1], size=window, mode="nearest")) - calm[:, 1]
    for first, last in _runs(dip > 0.15):  # noqa: PLR2004
        time, deep = (last - first) / fps, float(dip[first:last].max())
        if deep < DASH_M or time > FLIGHT_S[1] or 8 * deep / time**2 < DASH_FORCE:
            continue
        a, b = max(0, first - 1), min(len(ground) - 1, last)
        share = (np.arange(first, last) - a)[:, None] / (b - a)
        result[first:last] = calm[a] * (1 - share) + calm[b] * share
    return result


def _flight(height: Array, centre: Array, fps: float) -> tuple[Array, list[tuple[int, int]]]:
    """Raise the body by this much, and tell from when to when it flies.

    `centre` is the height of the centre of mass above the lowest foot. How long somebody is off
    the floor is seen well and how high is not, but gravity says it: the centre of mass is thrown
    from where it was at the start to where it is at the end, and the feet may do what they like.
    """
    scale = fps / 60
    lift = np.maximum(0, smoothed(height[:, None], 3 * scale**4, 0.08)[:, 0])
    result = np.where(lift > 0.03, lift, 0)  # noqa: PLR2004
    calm = smooth(centre[:, None], 2 * scale)[:, 0]
    flights: list[tuple[int, int]] = []
    margin = max(1, round(3 * scale))
    off = _median(height[:, None], 3)[:, 0] > OFF_FLOOR_M / 2
    for start, stop in _runs(lift > OFF_FLOOR_M):
        # A smooth height does not leave the floor and come back at the right moments.
        near = max(0, start - margin)
        seen = np.flatnonzero(off[near : stop + margin])
        if not len(seen):
            continue
        first, last = near + int(seen[0]), near + int(seen[-1]) + 1
        time = (last - first) / fps
        if not FLIGHT_S[0] <= time <= FLIGHT_S[1]:
            continue
        rise = GRAVITY / 8 * time**2
        # A foot can be drawn up, but a jump of another size was none.
        if not rise * RISES[0] < float(lift[first:last].max()) < rise * RISES[1] + RISES[2]:
            continue
        a, b = max(0, first - 1), min(len(height) - 1, last)
        now = (np.arange(first, last) - a) / fps
        whole = (b - a) / fps
        thrown = calm[a] + (calm[b] - calm[a]) * now / whole + GRAVITY / 2 * now * (whole - now)
        result[start:stop] = 0
        result[first:last] = np.maximum(0, thrown - calm[first:last])
        flights.append((first, last))
    return result, flights


def _jump_way(
    ground: Array, across: Array, flights: Sequence[tuple[int, int]], fps: float
) -> Array:
    """Fly straight: from the last place on the floor to the next one, where the film agrees.

    `across` is the place across the court that the film shows for the height of each frame.
    """
    result = ground.copy()
    edge = max(2, round(EDGE_S * fps))
    count = len(ground)
    for first, last in flights:
        before = np.arange(max(0, first - edge), max(first, 1))
        after = np.arange(min(last, count - 1), min(count, last + edge))
        inside = np.arange(first, last)
        floor = np.concatenate([before, after])
        samples = np.concatenate([floor, inside])
        weights = np.concatenate(
            [np.full(len(floor), 1 / len(floor)), np.full(len(inside), 1 / len(inside))]
        )
        for axis, values in (
            (0, ground[samples, 0]),
            (1, np.concatenate([ground[floor, 1], across[inside]])),
        ):
            design = np.stack([samples - first, np.ones(len(samples))], 1).astype(float)
            sure = weights
            line = np.zeros(2)
            for _ in range(3):
                root = np.sqrt(sure)[:, None]
                line = np.linalg.lstsq(design * root, values * root[:, 0], rcond=None)[0]
                sure = weights / (1 + ((design @ line - values) / 0.3) ** 2)
            result[inside, axis] = design[len(floor) :] @ line
    return result


def _supports(ankle: Array, flies: Flags, fps: float) -> tuple[Array, Flags]:
    """Where a foot carries weight it stays in one place."""
    low = (ankle[:, 2] < CONTACT_HEIGHT_M) & (_speed(ankle[:, :2], fps) < CONTACT_SPEED) & ~flies
    target, pinned = ankle.copy(), np.zeros(len(ankle), bool)
    shortest, loose = max(3, round(0.06 * fps)), max(2, round(0.04 * fps))
    for first, last in _runs(low):
        start = first
        while start < last:
            away = np.linalg.norm(ankle[start:last, :2] - ankle[start, :2], axis=1)
            beyond = np.flatnonzero(away > CONTACT_REACH_M)
            end = start + int(beyond[0]) if len(beyond) else last
            if end - start >= shortest:
                pinned[start:end] = True
                target[start:end, :2] = np.median(ankle[start:end, :2], axis=0)
                target[start:end, 2] = ANKLE_M
            if start > first:
                # From one place to the next a foot needs its time.
                pinned[max(first, start - loose) : start + loose] = False
            start = end
    if not pinned.any() or len(ankle) < 5:  # noqa: PLR2004
        return ankle, pinned
    # The way into and out of a place is spread over the step, or the foot would twitch.
    target = np.where(pinned[:, None], target, ankle)
    weights = np.where(pinned, 1 / PIN_M**2, 1 / SWING_M**2)
    stiffness = np.full(len(ankle) - 2, (fps**2 / STEP_FORCE) ** 2)
    return ankle + follow(target - ankle, weights, stiffness), pinned


def _stand(world: Array, bones: Bones, flies: Flags, fps: float) -> Array:
    """Pin the feet and let hips and knees follow."""
    feet = {side: _supports(world[:, 15 + side], flies, fps)[0] for side in (0, 1)}
    thigh, shin = bones[11, 13], bones[13, 15]
    reach = (thigh + shin) * 0.998
    drop = np.zeros(len(world))
    for side, ankle in feet.items():
        hip = world[:, 11 + side]
        flat = np.linalg.norm(hip[:, :2] - ankle[:, :2], axis=1)
        highest = ankle[:, 2] + np.sqrt(np.maximum(0, reach**2 - flat**2))
        drop = np.maximum(drop, hip[:, 2] - highest)
    size = max(3, round(7 * fps / 60)) | 1
    highest_drop = cast("Array", maximum_filter1d(drop, size))
    drop = np.clip(smooth(highest_drop, size / 3), 0, 0.25)
    result = world.copy()
    result[:, :13, 2] -= drop[:, None]
    axes = trunk_axes(result, 11)
    for side, ankle in feet.items():
        # A foot that is still out of reach gives way instead of stretching the leg.
        result[:, 15 + side] = ankle
        bend_leg(result, side, axes, (thigh, shin), 2 * fps / 60)
    return result


def _thrown_sizes(points: Array, body: Array, trust: Array) -> float:
    """How large the film shows the person compared with the model."""
    share = trust[..., None] / np.maximum(1e-6, trust.sum(1))[:, None, None]
    mine = body - (body * share).sum(1, keepdims=True)
    seen = points - (points * share).sum(1, keepdims=True)
    ratio = (seen * mine * share).sum((1, 2)) / np.maximum(1e-9, (mine * mine * share).sum((1, 2)))
    return float(np.clip(np.median(ratio), *SIZES))


@dataclass(frozen=True, slots=True)
class _View:
    """What the film shows of one track."""

    camera: FloorCamera
    rays: Array
    trust: Array
    frames: NDArray[np.int64]

    def points(self, world: Array) -> Array:
        """Return the point of each line of sight that is nearest to the joint."""
        far = ((world - self.camera.center) * self.rays).sum(-1, keepdims=True)
        return self.camera.center + self.rays * far

    def shift(self, world: Array) -> Array:
        """How the whole body has to move to be where the film shows it."""
        share = self.trust[..., None] / np.maximum(1e-6, self.trust.sum(1))[:, None, None]
        return ((self.points(world) - world) * share).sum(1)

    def across(self, shift: Array) -> Array:
        """How far somebody has to go across the court to be seen that much higher."""
        away = unit(np.median(self.rays, axis=(0, 1)))
        return -shift[:, 2] / max(1e-3, away[1] * away[2])

    def deeper(self, shift: Array, height: Array) -> Array:
        """How far the whole track is from where the film shows it, across the court."""
        stands = height < 0.03  # noqa: PLR2004
        whole = float(np.median(self.across(shift)[stands])) if stands.any() else 0.0
        return np.full(len(shift), np.clip(whole, -DEEPER_M, DEEPER_M))


def steady_track(
    ground: Array,
    body: Array,
    height: Array,
    fps: float,
    *,
    view: _View | None = None,
    build: _Build | None = None,
) -> tuple[Array, Array, Array, _Build]:
    """Return place, joints, height and build of one player for consecutive frames.

    `ground` is the place on the floor (metres), `body` the joints with the feet on the floor below
    the origin, `height` how far the feet are above the floor.
    """
    size = build.size if build else 1.0
    if view is not None:
        world = body + np.column_stack([ground, height])[:, None]
        size = build.size if build else _size(view, world)
        body = body * size
        body[:, :, 2] += (ANKLE_M - body[:, :, 2].min(axis=1))[:, None]
    centre = body[:, :, 2] @ MASS
    lift, flights = _flight(height, centre, fps)
    flies = np.zeros(len(height), bool)
    for first, last in flights:
        flies[first:last] = True
    if view is not None:
        shift = view.shift(body + np.column_stack([ground, height])[:, None])
        ground = _not_away(ground, fps)
        ground = ground + np.column_stack([shift[:, 0], view.deeper(shift, height)])
        shift = view.shift(body + np.column_stack([ground, lift])[:, None])
        ground = _jump_way(ground, ground[:, 1] + view.across(shift), flights, fps)
    place = _place(ground, fps)
    root = np.column_stack([place, lift])
    world = body + root[:, None]
    path = np.column_stack([place, smooth(lift + centre, 2 * fps / 60)])
    sight = None
    if view is not None:
        away = unit(np.median(world.mean(1), axis=0) - view.camera.center)
        points = view.points(world) - view.shift(world)[:, None]
        sight = Sight(points - path[:, None], away, view.trust)
    solved, bones = solve_body(world - path[:, None], sight, fps, build.bones if build else None)
    solved = solved + path[:, None]
    lowest = solved[:, 15:, 2].min(axis=1)
    flying = smooth(flies.astype(float), 2 * fps / 60)
    floor = smooth(ANKLE_M - lowest + np.where(flies, 0, lift), 2 * fps / 60)
    solved[:, :, 2] += np.maximum(floor * (1 - flying), ANKLE_M - lowest - 0.02)[:, None]
    solved = _stand(solved, bones, flies, fps)
    raised = np.where(lift > 0, np.maximum(0, solved[:, 15:, 2].min(axis=1) - ANKLE_M), 0)
    return place, solved, raised, _Build(size, bones)


def _size(view: _View, world: Array) -> float:
    return _thrown_sizes(view.points(world), world, view.trust)


def _tracks(frames: Sequence[Mapping[str, Any]]) -> list[_Track]:
    tracks: dict[int, _Track] = {}
    for index, frame in enumerate(frames):
        for person in frame["people"]:
            track = tracks.setdefault(int(person["id"]), _Track([], []))
            track.frames.append(index)
            track.people.append(person)
    return list(tracks.values())


def _replaced(frames: Sequence[Mapping[str, Any]], camera: FloorCamera) -> None:
    """Put everybody back in place, in place, where the court of a frame was taken for another."""
    for index in np.flatnonzero(~camera.known).tolist():
        for person in frames[index]["people"]:
            if person["ground"] is None or person.get("foot") is None:
                continue
            place = camera.floor(np.array(person["foot"]), index)
            move = np.array([*(place - person["ground"][:2]), 0.0])
            person["ground"] = (np.array(person["ground"]) + move).tolist()
            if person["xyz"] is not None:
                person["xyz"] = (np.array(person["xyz"]) + move).tolist()


def _picture(frames: Sequence[Mapping[str, Any]]) -> tuple[int, int]:
    """Smallest usual picture that holds everybody."""
    corners = [p["box"][2:] for frame in frames for p in frame["people"] if p.get("box")]
    right, bottom = np.max(corners, axis=0) if corners else (0, 0)
    fitting = (s for s in PICTURES if right <= s[0] + 1 and bottom <= s[1] + 1)
    return next(fitting, PICTURES[-1])


def _trusts(frames: Sequence[Mapping[str, Any]]) -> list[dict[int, Array]]:
    """How sure every joint of everybody is: a body in front hides what is behind it."""
    result: list[dict[int, Array]] = []
    for frame in frames:
        people = [p for p in frame["people"] if p.get("uv") is not None and p.get("box")]
        trust = {id(p): np.ones(JOINTS) for p in people}
        result.append(trust)
        if not people:
            continue
        box = np.array([p["box"] for p in people], float)
        joints = np.array([p["uv"] for p in people], float)
        inside = (joints[:, None] > box[None, :, None, :2]) & (
            joints[:, None] < box[None, :, None, 2:]
        )
        nearer = box[None, :, 3] > box[:, None, 3] + 1
        hidden = (inside.all(-1) & nearer[..., None]).any(1)
        for person, covered in zip(people, hidden, strict=True):
            trust[id(person)][covered] = HIDDEN
            if person.get("filled"):
                trust[id(person)] *= GUESSED
    return result


def steady_shot(
    frames: Sequence[Mapping[str, Any]], fps: float, picture: tuple[int, int] | None = None
) -> None:
    """Steady `ground`, `xyz` and `height` of all people of one uninterrupted shot, in place.

    A person needs `id`, `ground` ([x, y, 0] or None), `xyz` (17 joints with the place and the
    height in them, or None) and `height`; with `foot` and `uv` (pixels) the film counts as well.
    What was steadied is marked with `steady`. A player who is out of sight is added with `held`:
    that is memory and no measurement.
    """
    width, height = picture or _picture(frames)
    camera = floor_camera(frames, width, height, fps)
    trusts = _trusts(frames) if camera else []
    if camera:
        _replaced(frames, camera)
    longest = max(1, round(GAP_S * fps))
    tracks = _tracks(frames)
    for track in tracks:
        seen = [
            index
            for index, person in enumerate(track.people)
            if person["ground"] is not None and person["xyz"] is not None
        ]
        start = 0
        pieces: list[list[int]] = []
        for stop in range(1, len(seen) + 1):
            if (
                stop < len(seen)
                and track.frames[seen[stop]] - track.frames[seen[stop - 1]] <= longest
            ):
                continue
            pieces.append(seen[start:stop])
            start = stop
        # The longest part tells best how the player is built.
        for piece in sorted(pieces, key=len, reverse=True):
            _steady_piece(track, piece, fps, camera, trusts)
    keep_on_court(frames, fps, camera)


def _steady_piece(
    track: _Track,
    seen: list[int],
    fps: float,
    camera: FloorCamera | None,
    trusts: list[dict[int, Array]],
) -> None:
    people = [track.people[index] for index in seen]
    at = np.array([track.frames[index] for index in seen])
    every = np.arange(track.frames[seen[0]], track.frames[seen[-1]] + 1)
    ground = np.array([p["ground"][:2] for p in people], float)
    height = np.array([p["height"] or 0.0 for p in people], float)
    body = np.array([p["xyz"] for p in people], float)
    body[:, :, :2] -= ground[:, None]
    body[:, :, 2] -= height[:, None]

    def full(values: Array) -> Array:
        flat = values.reshape(len(values), -1)
        columns: list[Array] = [np.interp(every, at, flat[:, k]) for k in range(flat.shape[1])]
        return np.stack(columns, 1).reshape(len(every), *values.shape[1:])

    view = None
    if camera is not None and all(p.get("uv") is not None for p in people):
        trust: Array = np.array(
            [trusts[f][id(p)] for f, p in zip(at.tolist(), people, strict=True)], float
        )
        known = np.isin(every, at)[:, None]
        pixels = full(np.array([p["uv"] for p in people], float))
        trust = full(trust) * np.where(known, 1, GUESSED)
        view = _View(camera, camera.rays(pixels, every), trust, every)
    place, joints, lift, track.build = steady_track(
        full(ground), full(body), full(height), fps, view=view, build=track.build
    )
    for index in range(seen[0], seen[-1] + 1):
        person, k = track.people[index], track.frames[index] - int(at[0])
        person["ground"] = [*place[k].round(3).tolist(), 0.0]
        person["xyz"] = joints[k].round(3).tolist()
        person["height"] = round(float(lift[k]), 3)
        person["steady"] = True
