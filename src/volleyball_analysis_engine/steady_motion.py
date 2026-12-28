"""Make the 3D bodies of a shot move like people.

Every frame is estimated on its own, so a player who stands still slides about, bones change their
length and feet skate. This pass sees the whole track at once: it holds the place of somebody who
stands, smooths a joint only as much as its speed allows, keeps the bones of a player at one length,
pins a foot for as long as it carries weight and lets a jump follow gravity.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import solveh_banded  # pyright: ignore[reportUnknownVariableType]
from scipy.ndimage import (  # pyright: ignore[reportMissingTypeStubs]
    gaussian_filter1d,  # pyright: ignore[reportUnknownVariableType]
    maximum_filter1d,  # pyright: ignore[reportUnknownVariableType]
    median_filter,  # pyright: ignore[reportUnknownVariableType]
)

Array = NDArray[np.float64]
Flags = NDArray[np.bool_]
JOINTS = 17
ANKLE_M = 0.09
GRAVITY = 9.81

GAP_S = 0.25
"""A player whose 3D is missing for less than this gets it from both sides."""
STAND_SPEED = 0.35
STAND_S = 0.3
STAND_PIECE_S = 1.5
CONTACT_HEIGHT_M = 0.148
CONTACT_SPEED = 1.12
CONTACT_REACH_M = 0.115
FLIGHT_S = (0.2, 1.1)
FLIGHT_ERROR_M = 0.08

# Penalty of the second difference at 60 frames per second and how far a joint may be off (metres).
_TRUNK, _LEG, _ELBOW, _HAND = (30.0, 0.06), (8.0, 0.08), (2.0, 0.12), (0.5, 0.25)
SMOOTHING = (*[_TRUNK] * 7, *[_ELBOW] * 2, *[_HAND] * 2, *[_TRUNK] * 2, *[_LEG] * 4)
REST_PENALTY = 3000.0
ARM_SHARE = 0.75
REST_SPEED, BUSY_SPEED = 0.15, 0.6

LIMBS = ((5, 7), (7, 9), (6, 8), (8, 10), (11, 13), (13, 15), (12, 14), (14, 16))
"""From the trunk outwards; the pairs of the left and the right side follow each other."""
MIRRORED = {(5, 7): (6, 8), (7, 9): (8, 10), (11, 13): (12, 14), (13, 15): (14, 16)}


@dataclass(slots=True)
class _Track:
    frames: list[int]
    people: list[dict[str, Any]]


def _gauss(values: Array, sigma: float) -> Array:
    return cast("Array", gaussian_filter1d(values, max(sigma, 1e-3), axis=0, mode="nearest"))


def _median(values: Array, size: int) -> Array:
    return cast("Array", median_filter(values, size=(size | 1, 1), mode="nearest"))


def _relaxed(values: Array, weights: Array, penalty: float) -> Array:
    """Smallest bend that still follows the weighted samples."""
    count = len(values)
    bands = np.zeros((3, count))
    bands[2] = 6
    bands[2, [0, -1]], bands[2, [1, -2]] = 1, 5
    bands[1, 1:] = -4
    bands[1, [1, -1]] = -2
    bands[0, 2:] = 1
    bands *= penalty
    bands[2] += weights
    return cast("Array", solveh_banded(bands, weights[:, None] * values))


def smoothed(values: Array, penalty: float, tolerance: float) -> Array:
    """Follow the samples; one that is far off the path counts less and less."""
    if len(values) < 5:  # noqa: PLR2004
        return values.copy()
    weights = np.ones(len(values))
    path = values
    for _ in range(4):
        path = _relaxed(values, weights, penalty)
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
    path = _gauss(_median(ground, round(15 * scale)), 7 * scale)
    slow = _gauss(_median(ground, round(31 * scale)), 24 * scale)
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
    blend = _gauss(weight, 6 * scale)[:, None]
    return _gauss(held, 6 * scale) * blend + path * (1 - blend)


def _flight(height: Array, fps: float) -> Array:
    """Height of the feet; a jump that looks like one becomes the throw it is."""
    scale = fps / 60
    lift = np.maximum(0, smoothed(height[:, None], 3 * scale**4, 0.08)[:, 0])
    result = np.where(lift > 0.03, lift, 0)  # noqa: PLR2004
    for first, last in _runs(lift > 0.05):  # noqa: PLR2004
        if not FLIGHT_S[0] <= (last - first) / fps <= FLIGHT_S[1]:
            continue
        time = np.arange(first, last) / fps
        fall = height[first:last] + GRAVITY / 2 * time**2
        weights = np.ones(len(time))
        rise, start = 0.0, 0.0
        error = weights
        for _ in range(4):
            design = np.stack([time, np.ones_like(time)], 1) * weights[:, None]
            rise, start = np.linalg.lstsq(design, fall * weights, rcond=None)[0]
            error = np.abs(rise * time + start - fall)
            weights = 1 / (1 + (error / 0.06) ** 2)
        if float(np.median(error)) > FLIGHT_ERROR_M:
            continue
        reach = range(max(0, first - round(6 * scale)), min(len(height), last + round(6 * scale)))
        for index in reach:
            now = index / fps
            result[index] = max(0.0, rise * now + start - GRAVITY / 2 * now**2)
    return result


def _pose(body: Array, fps: float) -> Array:
    """Quiet joints get quiet; fast ones keep their speed."""
    scale = (fps / 60) ** 4
    result = np.empty_like(body)
    for joint, (penalty, tolerance) in enumerate(SMOOTHING):
        moving = smoothed(body[:, joint], penalty * scale, tolerance)
        resting = smoothed(body[:, joint], REST_PENALTY * scale, tolerance)
        speed = _gauss(_speed(_gauss(moving, 4 * fps / 60), fps), 6 * fps / 60)
        busy = np.clip((speed - REST_SPEED) / (BUSY_SPEED - REST_SPEED), 0, 1)
        busy = (busy * busy * (3 - 2 * busy))[:, None]
        result[:, joint] = moving * busy + resting * (1 - busy)
    return result


def _unit(vector: Array) -> Array:
    return vector / np.maximum(1e-6, np.linalg.norm(vector, axis=-1, keepdims=True))


def _length(body: Array, first: int, second: int, share: float = 0.5) -> float:
    return float(np.quantile(np.linalg.norm(body[:, first] - body[:, second], axis=1), share))


def _bones(body: Array) -> tuple[Array, dict[tuple[int, int], float]]:
    """Give the bones one length for the whole track, equal on both sides."""
    lengths: dict[tuple[int, int], float] = {}
    for left, right in MIRRORED.items():
        # A bent arm looks too short; a stretched one shows how long it is.
        share = ARM_SHARE if left[0] < 11 else 0.5  # noqa: PLR2004
        lengths[left] = lengths[right] = (
            _length(body, *left, share) + _length(body, *right, share)
        ) / 2
    result = body.copy()
    for left, right in ((5, 6), (11, 12)):
        middle = (body[:, left] + body[:, right]) / 2
        half = _unit(body[:, right] - body[:, left]) * _length(body, left, right) / 2
        result[:, left], result[:, right] = middle - half, middle + half
    hips, neck = (result[:, 11] + result[:, 12]) / 2, (result[:, 5] + result[:, 6]) / 2
    trunk = float(np.median(np.linalg.norm(neck - hips, axis=1)))
    move = hips + _unit(neck - hips) * trunk - neck
    result[:, :7] += move[:, None]
    for first, second in LIMBS:
        along = _unit(body[:, second] - body[:, first])
        result[:, second] = result[:, first] + along * lengths[first, second]
    return result, lengths


def _supports(ankle: Array, fps: float) -> tuple[Array, Flags]:
    """Where a foot carries weight it stays in one place."""
    low = (ankle[:, 2] < CONTACT_HEIGHT_M) & (_speed(ankle[:, :2], fps) < CONTACT_SPEED)
    target, pinned = ankle.copy(), np.zeros(len(ankle), bool)
    shortest = max(3, round(0.06 * fps))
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
            start = end
    offset = _gauss(target - ankle, 2.5 * fps / 60)
    return np.where(pinned[:, None], target, ankle + offset), pinned


def _knee(hip: Array, knee: Array, ankle: Array, lengths: tuple[float, float]) -> Array:
    """Put the knee where both bones fit, on the side to which it bends already."""
    upper, lower = lengths
    way = ankle - hip
    distance = np.clip(np.linalg.norm(way, axis=1), abs(upper - lower) + 1e-3, upper + lower - 1e-4)
    along = _unit(way)
    share = (distance**2 + upper**2 - lower**2) / (2 * distance)
    side = knee - hip
    side = _unit(side - (side * along).sum(1, keepdims=True) * along)
    out = np.sqrt(np.maximum(0, upper**2 - share**2))
    return hip + along * share[:, None] + side * out[:, None]


def _stand(world: Array, lengths: Mapping[tuple[int, int], float], fps: float) -> Array:
    """Pin the feet and let hips and knees follow."""
    feet = {side: _supports(world[:, 15 + side], fps)[0] for side in (0, 1)}
    drop = np.zeros(len(world))
    for side, ankle in feet.items():
        reach = (lengths[11 + side, 13 + side] + lengths[13 + side, 15 + side]) * 0.998
        hip = world[:, 11 + side]
        flat = np.linalg.norm(hip[:, :2] - ankle[:, :2], axis=1)
        highest = ankle[:, 2] + np.sqrt(np.maximum(0, reach**2 - flat**2))
        drop = np.maximum(drop, hip[:, 2] - highest)
    size = max(3, round(7 * fps / 60)) | 1
    drop = np.clip(_gauss(cast("Array", maximum_filter1d(drop, size)), size / 3), 0, 0.25)
    result = world.copy()
    result[:, :13, 2] -= drop[:, None]
    for side, ankle in feet.items():
        bones = lengths[11 + side, 13 + side], lengths[13 + side, 15 + side]
        hip = result[:, 11 + side]
        # A foot that is still out of reach gives way instead of stretching the leg.
        way = ankle - hip
        far = np.linalg.norm(way, axis=1)
        foot = hip + _unit(way) * np.minimum(far, sum(bones) - 1e-4)[:, None]
        result[:, 13 + side] = _knee(hip, result[:, 13 + side], foot, bones)
        result[:, 15 + side] = foot
    return result


def steady_track(
    ground: Array, body: Array, height: Array, fps: float
) -> tuple[Array, Array, Array]:
    """Return place, joints and height of one player for consecutive frames.

    `ground` is the place on the floor (metres), `body` the joints with the feet on the floor below
    the origin, `height` how far the feet are above the floor.
    """
    place, lift = _place(ground, fps), _flight(height, fps)
    fixed, lengths = _bones(_pose(body, fps))
    lowest = np.minimum(fixed[:, 15, 2], fixed[:, 16, 2])
    fixed[:, :, 2] += (ANKLE_M - _gauss(lowest, 2 * fps / 60))[:, None]
    fixed[:, :, :2] += place[:, None]
    fixed[:, :, 2] += lift[:, None]
    return place, _stand(fixed, lengths, fps), lift


def _tracks(frames: Sequence[Mapping[str, Any]]) -> list[_Track]:
    tracks: dict[int, _Track] = {}
    for index, frame in enumerate(frames):
        for person in frame["people"]:
            track = tracks.setdefault(int(person["id"]), _Track([], []))
            track.frames.append(index)
            track.people.append(person)
    return list(tracks.values())


def steady_shot(frames: Sequence[Mapping[str, Any]], fps: float) -> None:
    """Steady `ground`, `xyz` and `height` of all people of one uninterrupted shot, in place.

    A person needs `id`, `ground` ([x, y, 0] or None), `xyz` (17 joints with the place and the
    height in them, or None) and `height`. What was steadied is marked with `steady`.
    """
    longest = max(1, round(GAP_S * fps))
    for track in _tracks(frames):
        seen = [
            index
            for index, person in enumerate(track.people)
            if person["ground"] is not None and person["xyz"] is not None
        ]
        start = 0
        for stop in range(1, len(seen) + 1):
            if (
                stop < len(seen)
                and track.frames[seen[stop]] - track.frames[seen[stop - 1]] <= longest
            ):
                continue
            _steady_piece(track, seen[start:stop], fps)
            start = stop


def _steady_piece(track: _Track, seen: list[int], fps: float) -> None:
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

    place, joints, lift = steady_track(full(ground), full(body), full(height), fps)
    for index in range(seen[0], seen[-1] + 1):
        person, k = track.people[index], track.frames[index] - int(at[0])
        person["ground"] = [*place[k].round(3).tolist(), 0.0]
        person["xyz"] = joints[k].round(3).tolist()
        person["height"] = round(float(lift[k]), 3)
        person["steady"] = True
