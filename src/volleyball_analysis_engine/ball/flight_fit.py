"""Correct the 3D ball with the ball in the picture and the laws of a flight.

Mono reads a whole rally as one smooth path. A hard hit is not smooth, so its path lags behind the
ball for some frames, and where the ball is hidden there is none at all. Between two touches
nothing but gravity and the air acts on the ball. Every flight is therefore fitted anew: it has to
meet the ball in every picture, start at the hand that hit it, and end where the next one begins.
How deep in the picture the ball is comes from Mono, from the players and from the floor.

World coordinates are metres, x across the court (0-9), y along it (0-18) and z up.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from itertools import pairwise
from statistics import median

import numpy as np
from numpy.typing import NDArray

from volleyball_analysis_engine.court.shot_camera import ShotCamera

from .film_clock import FilmClock

Array = NDArray[np.float64]
GRAVITY = np.asarray([0.0, 0.0, -9.81])
DRAG_PER_M = 0.028
BALL_RADIUS_M = 0.105
LEAST_CONFIDENCE = 0.3
PIXEL_SIGMA = 3.0
OUTLIER_PX = 12.0
ROUGH_JITTER, FRAME_JITTER = 0.8, 0.3
"""How much of a frame a picture may be off, before and after the clock of the film is known."""
CLEAR_PX_S = 200.0
DEPTH_BIAS_M, DEPTH_SIGMA_M, DEPTH_VOTES = 0.4, 0.25, 10.0
"""Mono errs by much the same distance in all frames of a flight. How the distance changes is told
better, but neighbouring frames repeat each other, so all of them only count as a few."""
CURVE_SIGMA = np.asarray([1.0, 1.5, 3.0])
"""Metres per second squared that spin may add; a camera at the side hardly sees the first."""
MOST_CURVE = np.asarray([4.0, 5.0, 9.0])
LOWEST_M, NEAREST_CAMERA_M = -0.4, 8.0
UNKNOWNS = 10
"""Start, speed and curve of a flight, and how much too far away Mono has it."""
JOIN_SIGMA_M = 0.1
PLACE_SIGMA_M = 0.6
HEIGHTS = {
    "serve": (2.7, 0.45),
    "spike": (2.9, 0.35),
    "block": (2.75, 0.3),
    "set": (2.2, 0.5),
    "dig": (0.8, 0.45),
}
"""Usual height of the ball at a touch, in metres, and its spread."""
STEP_S = 0.01
ROUNDS = 7
GOOD_PX, GOOD_SHARE = 7.0, 0.6
FARTHEST_PX = 2000.0
SPEED_SIGMA = 25.0
TOUCH_GUARD_S, TOUCH_MOVES_S, TOUCH_SIGMA_S = 0.05, 0.085, 0.02
MOVE_COST = 0.08
LEAST_FRAMES = 5
LEAST_SPLIT_S, SPLIT_GAIN = 0.1, 0.5
MOST_SPLITS = 3
FLOOR_BELOW_M = 1.0
MOST_FILLED_S, MOST_FALL_S = 0.7, 0.9
DECOY_M = 1.5
"""A ball in the picture this far from the way Mono found is some other ball."""
FASTEST_MPS = 45.0
BOUNCE_S, BOUNCE_LEAST = 0.09, 4
"""So long before and after a bounce the ball flies evenly, and so often it has to be seen."""
FALLS_PX_S, TURNS_PX_S = 90.0, 220.0
"""Down in the picture before a bounce, and how much of that turns round in one frame."""
STRAIGHT_PX = 7.0
MOST_DEPTH_OFF_M, FLOOR_PLACE_SIGMA_M = 4.0, 0.12
"""Mono may have a low ball this much too near or too far; more means that it was no bounce."""


@dataclass(frozen=True, slots=True)
class Touch:
    """A moment at which the ball changes its way, and what is known about its place."""

    frame: int
    kind: str = ""
    place: tuple[float, float] | None = None
    """Where the player stands: across and along the court in metres."""


@dataclass(slots=True)
class Flight:
    """One stretch between two touches."""

    first: int
    last: int
    start: Array = field(default_factory=lambda: np.zeros(3))
    speed: Array = field(default_factory=lambda: np.zeros(3))
    curve: Array = field(default_factory=lambda: np.zeros(3))
    rms_px: float = float("inf")
    share: float = 0.0
    """How many of the pictures show the ball where this flight has it."""
    cost: float = 0.0
    seen: tuple[int, ...] = ()
    fits: tuple[int, ...] = ()
    possible: bool = False
    """Neither below the floor, nor next to the camera."""

    @property
    def good(self) -> bool:
        """Tell whether the pictures confirm this flight."""
        return self.possible and self.seems

    @property
    def seems(self) -> bool:
        """Tell whether one flight meets the ball in the pictures."""
        return self.rms_px <= GOOD_PX and self.share >= GOOD_SHARE


@dataclass(frozen=True, slots=True)
class _Sight:
    frame: int
    ray: Array
    first: Array
    second: Array
    focal: float
    depth: float | None


def _pull(speed: Array, curve: Array) -> Array:
    return GRAVITY + curve - DRAG_PER_M * float(np.linalg.norm(speed)) * speed


def flight_places(start: Array, speed: Array, curve: Array, times: Array) -> Array:
    """Places of a thrown ball at rising times from its start."""
    end = max(float(times.max(initial=0.0)), STEP_S)
    steps = max(1, int(np.ceil(end / STEP_S)))
    step = end / steps
    place, now = start.astype(np.float64), speed.astype(np.float64)
    places = [place]
    for _ in range(steps):
        pull = _pull(now, curve)
        place = place + now * step + 0.5 * pull * step * step
        now = now + pull * step
        places.append(place)
    grid, ways = np.linspace(0.0, end, steps + 1), np.asarray(places)
    return np.column_stack([np.interp(times, grid, ways[:, axis]) for axis in range(3)])


def _drift(flight: Flight, span: float) -> Array:
    """How much the speed has changed at the end of a flight."""
    return _pull(flight.speed, flight.curve) * span


def _sights(
    camera: ShotCamera,
    balls: Mapping[int, tuple[float, float]],
    mono: Mapping[int, Array],
    fps: float,
) -> dict[int, _Sight]:
    found: dict[int, _Sight] = {}
    for frame, picture in balls.items():
        if np.min(np.abs(camera.frames - frame)) > fps * 0.05:
            continue
        intrinsic, rotation = camera.at(frame)
        ray = rotation.T @ np.linalg.inv(intrinsic) @ np.asarray([*picture, 1.0])
        ray /= np.linalg.norm(ray)
        first = np.cross(ray, np.asarray([0.0, 0.0, 1.0]))
        first /= np.linalg.norm(first)
        place = mono.get(frame)
        depth = None if place is None else float(ray @ (place - camera.center))
        found[frame] = _Sight(
            frame, ray, first, np.cross(ray, first), float(intrinsic[0, 0]), depth
        )
    return found


class _Rally:
    """All flights of one shot, solved together."""

    def __init__(
        self,
        camera: ShotCamera,
        sights: Mapping[int, _Sight],
        touches: Sequence[Touch],
        first: int,
        last: int,
        *,
        fps: float,
        clock: Array,
        jitter: float,
    ) -> None:
        self.camera, self.fps, self.clock, self.jitter = camera, fps, clock, jitter
        self.touches = {touch.frame: touch for touch in touches if first < touch.frame < last}
        self.given = frozenset(self.touches)
        self.first, self.last = first, last
        size = last - first + 1
        self.known = np.zeros(size, dtype=bool)
        self.deep = np.zeros(size, dtype=bool)
        self.axes = np.zeros((size, 3, 3))
        """Across the sight line, twice, and along it."""
        self.focal: Array = np.ones(size)
        self.depth: Array = np.zeros(size)
        for frame, sight in sights.items():
            at = frame - first
            self.known[at] = True
            self.axes[at] = sight.first, sight.second, sight.ray
            self.focal[at] = sight.focal
            if sight.depth is not None:
                self.deep[at], self.depth[at] = True, sight.depth

    def bounce_seen(self, pictures: Mapping[int, tuple[float, float]]) -> Touch | None:
        """Find where the picture shows the ball jump up from the floor after the last touch.

        It falls evenly, turns round and rises evenly. The two lines cross at the moment it was on
        the floor, also when just that picture was left out, and there one sight line is enough to
        tell the place.
        """
        if not self.given:
            return None
        reach = max(BOUNCE_LEAST, round(BOUNCE_S * self.fps))
        for at in range(max(self.given) + reach, self.last - 2):
            before = self._line(pictures, range(at - reach, at + 1), at)
            after = self._line(pictures, range(at + 1, at + reach + 2), at)
            if before is None or after is None:
                continue
            down, up = float(before[1][1]), float(after[1][1])
            if down < FALLS_PX_S or down - up < TURNS_PX_S or up > 0.3 * down:
                continue
            meets = float(np.clip((after[0][1] - before[0][1]) / (down - up), 0.0, 0.06))
            place = self._floor_at(at, before[0] + before[1] * meets)
            if place is not None:
                return Touch(at, "floor", place)
        return None

    def _line(
        self, pictures: Mapping[int, tuple[float, float]], frames: range, at: int
    ) -> Array | None:
        """Place and speed in the picture at a frame, if the ball moves on evenly around it."""
        seen = [frame for frame in frames if frame in pictures]
        if len(seen) < BOUNCE_LEAST - 1:
            return None
        times = self.clock[np.asarray(seen)] - self.clock[at]
        rows = np.column_stack([np.ones(len(seen)), times])
        places = np.asarray([pictures[frame] for frame in seen])
        line = np.asarray(np.linalg.lstsq(rows, places, rcond=None)[0], np.float64)
        return line if float(np.abs(rows @ line - places).max()) <= STRAIGHT_PX else None

    def _floor_at(self, at: int, picture: Array) -> tuple[float, float] | None:
        """Return the floor behind a point of the picture, if the ball can have been that low."""
        intrinsic, rotation = self.camera.at(at)
        ray = rotation.T @ np.linalg.inv(intrinsic) @ np.asarray([*picture, 1.0])
        if ray[2] >= 0:
            return None
        way: Array = ray * (BALL_RADIUS_M - self.camera.center[2]) / ray[2]
        place = self.camera.center + way
        near = [
            f - self.first for f in range(at - 3, at + 4) if 0 <= f - self.first < len(self.deep)
        ]
        depths = [float(self.depth[f]) for f in near if self.deep[f]]
        if not depths or abs(float(np.linalg.norm(way)) - median(depths)) > MOST_DEPTH_OFF_M:
            return None
        return float(place[0]), float(place[1])

    def solve(self) -> list[Flight]:
        """Fit every flight; where one does not fit, look for a touch that nobody saw."""
        flights = self._settle()
        for _ in range(MOST_SPLITS):
            added = False
            for flight in flights:
                # What happens before the serve is nobody's flight.
                early = bool(self.given) and flight.last <= min(self.given)
                if flight.seems or early or len(flight.seen) < 2 * LEAST_FRAMES:
                    continue
                frame = self._break(flight)
                if frame is not None:
                    self.touches[frame] = self._bounce(frame)
                    added = True
            if not added:
                break
            flights = self._settle()
        return flights

    def _settle(self) -> list[Flight]:
        """Fit, move every touch to the frame at which the two flights meet, and fit again."""
        guard = max(1, round(TOUCH_GUARD_S * self.fps))
        flights = self._fit([self.first, *sorted(self.touches), self.last], guard=guard)
        for _ in range(2):
            moved = False
            for before, after in pairwise(flights):
                if not (before.good or after.good):
                    continue
                frame = self._meeting(before, after)
                if frame != after.first and frame not in self.touches:
                    self.touches[frame] = replace(self.touches.pop(after.first), frame=frame)
                    moved = True
            flights = self._fit([self.first, *sorted(self.touches), self.last], guard=0)
            if not moved:
                break
        return flights

    def _meeting(self, before: Flight, after: Flight) -> int:
        """Find the frame up to which the first flight explains the pictures better."""
        reach = max(1, round(TOUCH_MOVES_S * self.fps))
        old = after.first
        first = max(before.first + LEAST_FRAMES, old - reach)
        last = min(after.last - LEAST_FRAMES, old + reach)
        frames = np.asarray(
            [f for f in range(first, last + 1) if self.known[f - self.first]], np.int64
        )
        if last <= first or not len(frames):
            return old
        costs: list[Array] = []
        for flight in (before, after):
            miss = self._misses(flight, frames)
            costs.append(np.asarray(miss**2 / (miss**2 + OUTLIER_PX**2), np.float64))
        total = [
            (
                float(costs[0][frames <= at].sum() + costs[1][frames > at].sum())
                + MOVE_COST * abs(at - old),
                at,
            )
            for at in range(first, last + 1)
        ]
        return min(total)[1]

    def _bounce(self, frame: int) -> Touch:
        """Tell the floor from anything else by how low the ball is there."""
        beside = max(2, round(0.1 * self.fps))
        around = [
            at
            for at in range(frame - beside - self.first, frame + beside + 1 - self.first)
            if 0 <= at < len(self.known) and self.known[at] and self.deep[at]
        ]
        heights = [
            float(self.camera.center[2] + self.axes[at][2][2] * self.depth[at]) for at in around
        ]
        return Touch(frame, "floor" if heights and min(heights) < FLOOR_BELOW_M else "")

    def _break(self, flight: Flight) -> int | None:
        """Find the frame at which two flights explain the pictures much better than one."""
        least = max(LEAST_FRAMES, round(LEAST_SPLIT_S * self.fps))
        inside = [
            frame
            for frame in flight.seen
            if frame - flight.first >= least and flight.last - frame >= least
        ]
        best: tuple[float, int] | None = None
        for frame in inside[:: max(1, len(inside) // 16)]:
            parts = self._fit([flight.first, frame, flight.last], guard=0, rounds=4)
            cost = sum(part.cost for part in parts)
            if best is None or cost < best[0]:
                best = (cost, frame)
        return best[1] if best is not None and best[0] < SPLIT_GAIN * flight.cost else None

    def _misses(self, flight: Flight, frames: NDArray[np.int64]) -> Array:
        """How many pixels the flight passes beside the ball, also before its start."""
        times = self.clock[frames] - self.clock[flight.first]
        ahead, behind = times >= 0, times < 0
        places = np.zeros((len(frames), 3))
        if ahead.any():
            places[ahead] = flight_places(flight.start, flight.speed, flight.curve, times[ahead])
        if behind.any():
            back = times[behind][:, None]
            pull = _pull(flight.speed, flight.curve)
            places[behind] = flight.start + flight.speed * back + 0.5 * pull * back**2
        at = frames - self.first
        ways = np.einsum("nij,nj->ni", self.axes[at], places - self.camera.center)
        scale = self.focal[at] / np.maximum(ways[:, 2], 1.0)
        # Beside the way counts in full, along it only what a frame more or less cannot explain.
        step = np.einsum("nij,j->ni", self.axes[at][:, :2], flight.speed / self.fps * self.jitter)
        late = np.hypot(step[:, 0], step[:, 1])
        way = step / np.maximum(late, 1e-9)[:, None]
        along = (ways[:, 0] * way[:, 0] + ways[:, 1] * way[:, 1]) * scale
        across = (ways[:, 0] * way[:, 1] - ways[:, 1] * way[:, 0]) * scale
        aside = np.hypot(across, along / np.hypot(1.0, late * scale / PIXEL_SIGMA / 2))
        return np.minimum(aside, FARTHEST_PX)

    def _fit(self, edges: Sequence[int], *, guard: int, rounds: int = ROUNDS) -> list[Flight]:
        flights = [
            Flight(
                first,
                last,
                seen=tuple(f for f in range(first, last + 1) if self.known[f - self.first]),
            )
            for first, last in pairwise(edges)
            if last > first
        ]
        misses = [np.zeros(len(flight.seen)) for flight in flights]
        for turn in range(rounds):
            # Decoys are only told apart once the way of most pictures is known.
            self._round(flights, misses, first=turn == 0, guard=guard)
            misses = [
                self._misses(flight, np.asarray(flight.seen, np.int64)) if flight.seen else miss
                for flight, miss in zip(flights, misses, strict=True)
            ]
        for flight, miss in zip(flights, misses, strict=True):
            inner = miss[guard : len(miss) - guard] if len(miss) > 2 * guard + 4 else miss
            close = inner <= OUTLIER_PX
            flight.cost = float((inner**2 / (inner**2 + OUTLIER_PX**2)).sum())
            flight.fits = tuple(
                f for f, m in zip(flight.seen, miss.tolist(), strict=True) if m <= OUTLIER_PX
            )
            if close.sum() < LEAST_FRAMES:
                continue
            flight.share = float(close.mean())
            flight.rms_px = float(np.sqrt(np.mean(inner[close] ** 2)))
            whole = float(self.clock[flight.fits[-1]] - self.clock[flight.first])
            span = np.asarray(np.linspace(0.0, whole, 5), np.float64)
            places = flight_places(flight.start, flight.speed, flight.curve, span)
            away = np.linalg.norm(places - self.camera.center, axis=1)
            flight.possible = bool(places[:, 2].min() > LOWEST_M and away.min() > NEAREST_CAMERA_M)
        return flights

    def _round(
        self, flights: list[Flight], misses: Sequence[Array], *, first: bool, guard: int
    ) -> None:
        """Solve for all flights at once with the bend of the last round."""
        size = UNKNOWNS * len(flights)
        matrix, target = np.zeros((size, size)), np.zeros(size)

        def add(at: int, rows: Array, values: Array, sigma: Array | float) -> None:
            scaled = rows / np.reshape(sigma, (-1, 1))
            matrix[at : at + rows.shape[1], at : at + rows.shape[1]] += scaled.T @ scaled
            target[at : at + rows.shape[1]] += scaled.T @ (values / sigma)

        for index, (flight, miss) in enumerate(zip(flights, misses, strict=True)):
            at = UNKNOWNS * index
            span = float(self.clock[flight.last] - self.clock[flight.first])
            frames = np.asarray(flight.seen, np.int64)
            times = np.append(self.clock[frames] - self.clock[flight.first], span)
            if first:
                bent = 0.5 * GRAVITY * times[:, None] ** 2
            else:
                straight = flight.start + flight.speed * times[:, None]
                straight = straight + 0.5 * flight.curve * times[:, None] ** 2
                bent = flight_places(flight.start, flight.speed, flight.curve, times) - straight
            if len(frames):
                self._pictures(
                    add,
                    at,
                    frames=frames,
                    times=times[:-1],
                    bent=bent[:-1],
                    miss=miss,
                    flight=flight,
                    guard=guard,
                    first=first,
                )
            unit = np.eye(3)
            add(at + 6, unit, np.zeros(3), CURVE_SIGMA)
            add(at + 9, np.ones((1, 1)), np.zeros(1), DEPTH_BIAS_M)
            add(at + 3, unit, np.zeros(3), SPEED_SIGMA)
            add(at, unit, np.asarray([4.5, 9.0, 2.0]), 15.0)
            self._start(add, at, flight.first)
            if index + 1 < len(flights):
                rows = np.concatenate(
                    [unit, unit * span, unit * 0.5 * span**2, np.zeros((3, 1)), -unit], axis=1
                )
                loose = JOIN_SIGMA_M if guard == 0 else 5 * JOIN_SIGMA_M
                # A frame too early or too late leaves a gap along the change of speed.
                turn = flights[index + 1].speed - flight.speed - _drift(flight, span)
                spread = np.eye(3) * loose**2 + np.outer(turn, turn) * (TOUCH_SIGMA_S**2)
                white = np.linalg.inv(np.linalg.cholesky(spread))
                add(at, white @ rows, -white @ bent[-1], 1.0)
        solved = np.linalg.solve(matrix, target)
        for index, flight in enumerate(flights):
            own = solved[UNKNOWNS * index : UNKNOWNS * index + 9]
            pace = float(np.linalg.norm(own[3:6]))
            flight.start = np.clip(own[:3], -60.0, 60.0)
            flight.curve = np.clip(own[6:], -MOST_CURVE, MOST_CURVE)
            flight.speed = own[3:6] * min(1.0, FASTEST_MPS / max(pace, 1e-9))

    def _pictures(
        self,
        add: Callable[[int, Array, Array, Array | float], None],
        at: int,
        *,
        frames: NDArray[np.int64],
        times: Array,
        bent: Array,
        miss: Array,
        flight: Flight,
        guard: int,
        first: bool,
    ) -> None:
        """Let the flight meet the ball in every picture, and Mono's distance a little."""
        place = frames - self.first
        axes, deep = self.axes[place], self.deep[place]
        depth = np.where(deep, self.depth[place], 28.0)
        loose = 1 + (miss / OUTLIER_PX) ** 2
        if guard and flight.last - flight.first > 4 * guard:
            edge = np.minimum(frames - flight.first, flight.last - frames)
            loose = np.where(edge < guard, 10 * loose, loose)
        offset = np.einsum("nij,nj->ni", axes, self.camera.center - bent)
        ways = np.concatenate(
            [axes, axes * times[:, None, None], axes * 0.5 * times[:, None, None] ** 2], axis=2
        )
        now = np.zeros((len(frames), 3))
        here = np.zeros((len(frames), 3))
        if first:
            now[:, 2] = depth
        else:
            t = times[:, None]
            here = flight.start + flight.speed * t + 0.5 * flight.curve * t**2 + bent
            now = np.einsum("nij,nj->ni", axes, here - self.camera.center)
            now[:, 2] = np.maximum(now[:, 2], 4.0)
        sigma = PIXEL_SIGMA * now[:, 2] / self.focal[place] * loose
        for side in (0, 1):
            # Measured in the picture: coming closer to the camera must not make a miss smaller.
            tilt = now[:, side] / now[:, 2]
            rows = ways[:, side] - tilt[:, None] * ways[:, 2]
            add(at, rows, offset[:, side] - tilt * offset[:, 2] - now[:, side], sigma)
        if not first:
            # As long as the picture shows it flying on it has not touched the floor yet.
            low = here[:, 2] < BALL_RADIUS_M
            if low.any():
                up = np.concatenate(
                    [
                        np.repeat(np.asarray([[0.0, 0.0, 1.0]]), int(low.sum()), axis=0) * scale
                        for scale in (1.0, times[low][:, None], 0.5 * times[low][:, None] ** 2)
                    ],
                    axis=1,
                )
                add(at, up, BALL_RADIUS_M - bent[low, 2], 0.05)
        if deep.any():
            far = DEPTH_SIGMA_M * np.sqrt(max(1.0, float(deep.sum()) / DEPTH_VOTES))
            rows = np.column_stack([ways[deep, 2], -np.ones(int(deep.sum()))])
            add(at, rows, offset[deep, 2] + depth[deep], far * loose[deep])

    def _start(
        self, add: Callable[[int, Array, Array, Array | float], None], at: int, frame: int
    ) -> None:
        touch = self.touches.get(frame)
        if touch is None:
            return
        up = np.asarray([[0.0, 0.0, 1.0]])
        if touch.kind == "floor":
            add(at, up, np.asarray([BALL_RADIUS_M]), 0.04)
            if touch.place is not None:
                add(at, np.eye(3)[:2], np.asarray(touch.place), FLOOR_PLACE_SIGMA_M)
            return
        if touch.kind in HEIGHTS:
            height, spread = HEIGHTS[touch.kind]
            add(at, up, np.asarray([height]), spread)
        if touch.place is not None:
            add(at, np.eye(3)[:2], np.asarray(touch.place), PLACE_SIGMA_M)

    def late(self, flights: Sequence[Flight]) -> dict[int, float]:
        """How many frames later than the clock says every picture was taken."""
        found: dict[int, float] = {}
        for flight in flights:
            if not flight.good:
                continue
            frames = np.asarray(flight.fits, np.int64)
            times = self.clock[frames] - self.clock[flight.first]
            here, soon = (
                flight_places(
                    flight.start, flight.speed, flight.curve, np.maximum(times, 0.0) + more
                )
                for more in (0.0, 0.01)
            )
            axes = self.axes[frames - self.first]
            ways, on = (
                np.einsum("nij,nj->ni", axes, item - self.camera.center) for item in (here, soon)
            )
            scale = self.focal[frames - self.first] / np.maximum(ways[:, 2], 1.0)
            moves = (on[:, :2] / on[:, 2:] - ways[:, :2] / ways[:, 2:]) * ways[:, 2:] / 0.01
            pace = np.einsum("ni,ni->n", moves, moves)
            clear = np.sqrt(pace) * scale > CLEAR_PX_S
            value = -np.einsum("ni,ni->n", ways[:, :2], moves) / np.maximum(pace, 1e-9) * self.fps
            found.update(
                {
                    frame: float(item)
                    for frame, item, sure in zip(
                        frames.tolist(), value.tolist(), clear.tolist(), strict=True
                    )
                    if sure
                }
            )
        return found


@dataclass(frozen=True, slots=True)
class FittedShot:
    """The corrected ball of one shot and what it was made of."""

    positions: dict[int, tuple[float, float, float]]
    """Metres along the court, across it and up, as `BallFlight` keeps them."""
    flights: tuple[Flight, ...] = ()
    clock: FilmClock | None = None
    camera: ShotCamera | None = None
    bounce: Touch | None = None
    """Where and when the picture shows the ball on the floor after the last touch."""


def fit_flights(
    camera: ShotCamera,
    balls: Mapping[int, tuple[float, float]],
    mono: Mapping[int, tuple[float, float, float]],
    touches: Sequence[Touch],
    *,
    first: int,
    last: int,
    clock: FilmClock,
) -> FittedShot:
    """Correct the ball between two frames.

    `balls` are places in the picture in pixels; `mono` has the axes of `BallFlight`. The result
    runs evenly, so that a film with repeated pictures gives no jerky ball.
    """
    fps = clock.fps
    kept = {frame: place for frame, place in mono.items() if first <= frame <= last}
    world = {frame: np.asarray([y, x, z]) for frame, (x, y, z) in kept.items()}
    inside = {frame: ball for frame, ball in balls.items() if first <= frame <= last}
    flights: list[Flight] = []
    sights: dict[int, _Sight] = {}
    bounce: Touch | None = None
    for jitter in (ROUGH_JITTER, FRAME_JITTER):
        camera = camera.at_times(clock.times)
        sights = _sights(camera, inside, world, fps)
        if len(sights) < LEAST_FRAMES:
            return FittedShot(kept)
        rally = _Rally(
            camera,
            sights,
            touches,
            min(sights),
            max(sights),
            fps=fps,
            clock=clock.times,
            jitter=jitter,
        )
        bounce = rally.bounce_seen(inside)
        if bounce is not None:
            for beside in range(bounce.frame - LEAST_FRAMES, bounce.frame + LEAST_FRAMES + 1):
                if beside not in rally.given:
                    rally.touches.pop(beside, None)
            rally.touches[bounce.frame] = bounce
        flights = rally.solve()
        if not clock.cycle or jitter == FRAME_JITTER:
            break
        clock = clock.corrected(rally.late(flights))
    result = _positions(camera, sights, kept, world, flights, last=last, clock=clock)
    return FittedShot(result, tuple(flights), clock, camera, bounce)


def _positions(
    camera: ShotCamera,
    sights: Mapping[int, _Sight],
    mono: Mapping[int, tuple[float, float, float]],
    world: Mapping[int, Array],
    flights: Sequence[Flight],
    *,
    last: int,
    clock: FilmClock,
) -> dict[int, tuple[float, float, float]]:
    fps, result = clock.fps, dict(mono)
    even = np.arange(last + 2) / fps
    for flight in flights:
        if not flight.good:
            # The place in the picture is known all the same, only its depth comes from Mono.
            for frame in flight.seen:
                sight = sights[frame]
                if sight.depth is None:
                    continue
                at = camera.center + sight.ray * sight.depth
                if float(np.linalg.norm(at - world[frame])) <= DECOY_M:
                    result[frame] = (float(at[1]), float(at[0]), max(0.0, float(at[2])))
            continue
        stop = flight.last + (round(MOST_FALL_S * fps) if flight is flights[-1] else 0)
        frames = np.arange(flight.first, min(stop, last) + 1)
        since = np.maximum(0.0, even[frames] - clock.times[flight.first])
        places = flight_places(flight.start, flight.speed, flight.curve, since)
        # The last flight ends on the floor, whatever is seen of the ball afterwards.
        ended = flight.first + LEAST_FRAMES if flight is flights[-1] else flight.last
        for frame, place in zip(frames.tolist(), places, strict=True):
            if frame > ended and place[2] < BALL_RADIUS_M:
                result = {at: item for at, item in result.items() if at < frame}
                result[frame] = (float(place[1]), float(place[0]), BALL_RADIUS_M)
                break
            beside = max(flight.fits[0] - frame, frame - flight.fits[-1])
            if frame <= flight.last and beside > MOST_FILLED_S * fps / 2:
                continue
            result[frame] = (float(place[1]), float(place[0]), max(0.0, float(place[2])))
    return result
