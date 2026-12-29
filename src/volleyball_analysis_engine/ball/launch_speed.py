"""How fast a ball leaves the hand, from the ball in the picture instead of a smoothed 3D path.

A path of the whole rally has to be smooth, and that takes away exactly the moment in which a hit
makes the ball fast. Here only the frames after one hit are used: each of them gives a line of
sight, and one thrown ball, with gravity and the drag of the air, has to meet all of them. Who hit
it and who touched it next say how deep in the picture the ball flew.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from volleyball_analysis_engine.court.shot_camera import ShotCamera

Array = NDArray[np.float64]
GRAVITY = np.asarray([0.0, 0.0, -9.81])
# A volleyball of 270 g and 21 cm.
DRAG_PER_M = 0.028
PIXEL_SIGMA = 3.0
LEAST_FRAMES_S, MOST_FRAMES_S = 0.075, 0.3
WORST_RMS_PX = 9.0
# The mark of a hit can be a few frames beside the hand.
EARLIEST_S, LATEST_S = -0.05, 0.12
FASTEST_MPS = 36.0
STEP_S = 0.01
# A few frames catch the noise of a slow ball; only without a longer stretch they have to do, and
# only when the next touch confirms them.
ENOUGH_S = 0.1
# Spread of what a stretch of ENOUGH_S tells, as a share of the speed; shorter ones know less.
STRETCH_SPREAD = 0.1
# The way to the next player: where both stood in metres, and when both touched the ball.
PLACE_SPREAD_M, TOUCH_SPREAD_S, FLIGHT_SPREAD = 0.9, 0.025, 0.06
# The ball flies in an arc, a little longer than the straight way.
ARC = 1.03
# No ball leaves the hand this much faster than it gets to the next player on average.
MOST_OVER_AVERAGE = 1.6
# The air only brakes it, so it cannot arrive sooner than it left the hand: a slower stretch is
# the ball that still falls towards the hand.
LEAST_OF_AVERAGE = 0.8


@dataclass(frozen=True, slots=True)
class Place:
    """Somewhere the ball has to have been, in metres, and how well that is known."""

    point: tuple[float, float, float]
    sigma: tuple[float, float, float]


@dataclass(frozen=True, slots=True)
class Launch:
    """The ball as it leaves the hand, and the stretch of film that tells it."""

    speed_mps: float
    velocity: tuple[float, float, float]
    frames: tuple[int, ...]
    rms_px: float
    path: tuple[tuple[float, float, float], ...]


def _flight(velocity: Array, times: Array) -> Array:
    """Return the way of a thrown ball from the origin, with drag, at the given times."""
    steps = max(1, int(np.ceil(float(times[-1]) / STEP_S)))
    step = float(times[-1]) / steps
    place, speed = np.zeros(3), velocity.copy()
    places = [place]
    for _ in range(steps):
        pull = GRAVITY - DRAG_PER_M * float(np.linalg.norm(speed)) * speed
        place = place + speed * step + 0.5 * pull * step * step
        speed = speed + pull * step
        places.append(place)
    grid = np.linspace(0.0, float(times[-1]), steps + 1)
    ways = np.asarray(places)
    return np.column_stack([np.interp(times, grid, ways[:, axis]) for axis in range(3)])


def _solve(
    sights: Sequence[tuple[float, Array, Array, float]],
    center: Array,
    start: Place,
    end: tuple[float, Place] | None,
) -> tuple[Array, Array, float] | None:
    """Fit one thrown ball to lines of sight: (time, across the line, across the line, focal)."""
    times = np.asarray([item[0] for item in sights])
    velocity = np.zeros(3)
    place = np.asarray(start.point)
    everything = times if end is None else np.append(times, end[0])
    order = np.argsort(everything)
    for turn in range(6):
        bent = np.zeros((len(everything), 3))
        if turn:
            ways = _flight(velocity, everything[order])
            bent[order] = ways - velocity * everything[order][:, None]
        rows: list[Array] = []
        values: list[float] = []
        for index, (time, first, second, focal) in enumerate(sights):
            depth = max(4.0, float(np.linalg.norm(place + velocity * time - center)))
            weight = focal / depth / PIXEL_SIGMA
            for side in (first, second):
                row: Array = np.concatenate([side, side * time]) * weight
                rows.append(row)
                values.append(float(side @ (center - bent[index])) * weight)
        for axis in range(3):
            row = np.zeros(6)
            row[axis] = 1 / start.sigma[axis]
            rows.append(row)
            values.append(start.point[axis] / start.sigma[axis])
            if end is not None:
                last = np.zeros(6)
                last[axis] = 1 / end[1].sigma[axis]
                last[3 + axis] = end[0] / end[1].sigma[axis]
                rows.append(last)
                values.append((end[1].point[axis] - bent[-1][axis]) / end[1].sigma[axis])
        solved: Any = np.linalg.lstsq(np.asarray(rows), np.asarray(values), rcond=None)
        answer = cast("Array", solved[0])
        place, velocity = answer[:3], answer[3:]
        if float(np.linalg.norm(velocity)) > FASTEST_MPS * 1.5:
            return None
    misses: list[float] = []
    ways = _flight(velocity, times)
    for (_, first, second, focal), way in zip(sights, ways, strict=True):
        seen = place + cast("Array", way) - center
        depth = float(np.linalg.norm(seen))
        aside = float(first @ seen) ** 2 + float(second @ seen) ** 2
        misses.append(aside * (focal / depth) ** 2)
    return place, velocity, float(np.sqrt(np.mean(misses)))


def launch_speed(
    camera: ShotCamera,
    balls: Mapping[int, tuple[float, float]],
    anchor: int,
    *,
    fps: float,
    start: Place,
    end: tuple[int, Place] | None,
    until: int | None = None,
    clock: Array | None = None,
) -> Launch | None:
    """Measure the ball after one hit; `balls` are places in the picture in pixels.

    `clock` says when each frame was taken, for films that repeat pictures.
    """
    last = anchor + round(MOST_FRAMES_S * fps) + round(LATEST_S * fps)
    if until is not None:
        last = min(last, until)
    sights: dict[int, tuple[Array, Array, float]] = {}
    for frame in range(anchor + round(EARLIEST_S * fps), last + 1):
        if frame not in balls or np.min(np.abs(camera.frames - frame)) > fps * 0.05:
            continue
        intrinsic, rotation = camera.at(frame)
        ray = rotation.T @ np.linalg.inv(intrinsic) @ np.asarray([*balls[frame], 1.0])
        ray /= np.linalg.norm(ray)
        first = np.cross(ray, np.asarray([0.0, 0.0, 1.0]))
        first /= np.linalg.norm(first)
        sights[frame] = (first, np.cross(ray, first), float(intrinsic[0, 0]))
    least = max(4, round(LEAST_FRAMES_S * fps))
    slowest, limit = 0.0, FASTEST_MPS
    told: tuple[float, float] | None = None
    if end is not None and end[0] > anchor:
        way = float(np.linalg.norm(np.subtract(end[1].point, start.point)))
        average = way * fps / (end[0] - anchor)
        slowest, limit = LEAST_OF_AVERAGE * average, MOST_OVER_AVERAGE * average
        told = _from_flight(way, (end[0] - anchor) / fps)
    found: list[Launch] = []
    for first_frame in sorted(sights):
        if first_frame > anchor + round(LATEST_S * fps):
            break
        launch = _longest(
            camera, sights, first_frame, least, fps=fps, start=start, end=end, clock=clock
        )
        if launch is not None and slowest <= launch.speed_mps <= limit:
            found.append(launch)
    long = [item for item in found if (item.frames[-1] - item.frames[0]) / fps >= ENOUGH_S]
    if told is None:
        found = long
    # The first frames after the hand are the fastest: what comes later is the same flight.
    best = max(long or found, key=lambda item: item.speed_mps, default=None)
    if best is None or told is None:
        return best
    stretch = (best.frames[-1] - best.frames[0]) / fps
    spread = STRETCH_SPREAD * max(1.0, ENOUGH_S / stretch)
    weight = told[1] ** 2 / (told[1] ** 2 + spread**2)
    speed = best.speed_mps**weight * told[0] ** (1 - weight)
    scale = speed / best.speed_mps
    x, y, z = best.velocity
    return replace(best, speed_mps=speed, velocity=(x * scale, y * scale, z * scale))


def way_speed(way: float, seconds: float) -> float:
    """Give the launch speed that brings a ball this many metres in this time."""
    return _from_flight(way, seconds)[0]


def _from_flight(way: float, seconds: float) -> tuple[float, float]:
    """Give the launch speed that brings a ball this far in this time, and its spread."""
    braked = DRAG_PER_M * max(way, 0.1)
    speed = ARC * way / seconds * braked / -float(np.expm1(-braked))
    return speed, float(
        np.hypot(np.hypot(PLACE_SPREAD_M / max(way, 0.1), TOUCH_SPREAD_S / seconds), FLIGHT_SPREAD)
    )


def _longest(
    camera: ShotCamera,
    sights: Mapping[int, tuple[Array, Array, float]],
    first_frame: int,
    least: int,
    *,
    fps: float,
    start: Place,
    end: tuple[int, Place] | None,
    clock: Array | None,
) -> Launch | None:
    """Take as many frames as still belong to one thrown ball."""
    frames = [
        frame
        for frame in sorted(sights)
        if first_frame <= frame <= first_frame + round(MOST_FRAMES_S * fps)
    ]
    chosen: Launch | None = None

    def since(frame: int) -> float:
        if clock is None or frame >= len(clock):
            return (frame - first_frame) / fps
        return float(clock[frame] - clock[first_frame])

    for count in sorted({least, *range(least, len(frames) + 1, 2), len(frames)}):
        used = frames[:count]
        if len(used) < least or used[-1] - used[0] > (len(used) - 1) * 1.6 + 1:
            break
        target = None if end is None or end[0] <= used[-1] else (since(end[0]), end[1])
        lines = [(since(frame), *sights[frame]) for frame in used]
        solved = _solve(lines, camera.center, start, target)
        if solved is None or solved[2] > WORST_RMS_PX:
            break
        place, velocity, rms = solved
        speed = float(np.linalg.norm(velocity))
        if speed > FASTEST_MPS:
            continue
        times = np.asarray([line[0] for line in lines])
        path = place + _flight(velocity, times)
        chosen = Launch(
            speed,
            (float(velocity[0]), float(velocity[1]), float(velocity[2])),
            tuple(used),
            rms,
            tuple((float(x), float(y), float(z)) for x, y, z in path),
        )
    return chosen
