"""Let the 3D ball go on where no picture shows it.

Between two places that are known only gravity and the air act on the ball, so the way between them
is the one throw that leads from the first to the second in that time. After the last touch the ball
falls, jumps, is stopped by the net and rolls until it lies still. Before the serve it is in the
server's hand. Every place found here is marked as calculated: it is drawn, but proves nothing.

World coordinates are metres, x across the court (0-9), y along it (0-18) and z up.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise

import numpy as np
from numpy.typing import NDArray

from volleyball_analysis_engine.court.shot_camera import ShotCamera

from .flight_fit import BALL_RADIUS_M, GRAVITY, HEIGHTS, Flight, Touch, flight_places

Array = NDArray[np.float64]
Place = tuple[float, float, float]
Shot = tuple[int, int, ShotCamera]
DRAG_PER_M = 0.028
STEP_S = 1 / 240
JUMPS_BACK, KEEPS_PACE = 0.72, 0.8
"""What a bounce on the court leaves of the speed upwards and along the floor."""
LIES_BELOW_MPS, ROLLS_OFF_MPS2 = 0.6, 0.7
NET_ALONG_M, NET_TOP_M, NET_LOW_M = 9.0, 2.43, 1.43
NET_SIDES_M = (-0.2, 9.2)
NET_RETURNS, NET_LEAVES = 0.12, 0.4
HALL_M = ((-5.5, 14.5), (-8.5, 26.5))
"""Behind the free zone stand the boards."""
BOARD_RETURNS = 0.3
LONGEST_THROW_S, HIGHEST_M, FASTEST_MPS = 2.2, 13.0, 38.0
GOES_ON_S = 3.0
END_FRAMES = 7
LEAST_SIGHTS, SIGHT_PX, BELIEVED_PX = 5, 6.0, 25.0
SPEED_SPREAD = np.asarray([2.0, 2.5, 1.5])
SIGHTS_S = 0.5
HAND_REACH_M = 4.0
"""From where the ball is hit back to where the run of the server began."""
BEFORE_HIT, MEETS_FRAMES = 8, 20
REACHES_MPS, REACHES_M = 40.0, 0.25
"""Faster than this between two neighbouring frames one of the two places is wrong."""
LEAP_FRAMES = 10
"""A way that goes on after an impossible leap has to be longer than this."""
TURNS_M = 1.4
"""At a touch the two flights may miss each other by this much."""
SMOOTH_FRAMES, LEAST_GAP_M, MOST_GAP_M, SPREAD_M = 5, 0.12, 4.0, 0.25
TOSS_S, TOSS_FALL_MPS, HELD_M = 0.75, 1.5, 1.2


@dataclass(frozen=True, slots=True)
class MovingBall:
    """The places of the ball, and which of them no picture shows."""

    positions: dict[int, Place]
    """Metres along the court, across it and up."""
    calculated: frozenset[int]


def _world(place: Place) -> Array:
    return np.asarray([place[1], place[0], place[2]], np.float64)


def _wire(place: Array) -> Place:
    return float(place[1]), float(place[0]), max(BALL_RADIUS_M, float(place[2]))


def go_on(start: Array, speed: Array, frames: int, fps: float) -> Array:
    """Places of a ball that nobody touches any more, one for every frame after the start."""
    place, now = start.astype(np.float64).copy(), speed.astype(np.float64).copy()
    steps = max(1, round(1 / fps / STEP_S))
    step = 1 / fps / steps
    places = np.zeros((frames, 3))
    rolls = False
    for frame in range(frames):
        for _ in range(steps):
            pull = GRAVITY - DRAG_PER_M * float(np.linalg.norm(now)) * now
            if rolls:
                pace = float(np.hypot(now[0], now[1]))
                pull = -now / max(pace, 1e-6) * min(ROLLS_OFF_MPS2, pace / step)
                pull[2] = 0.0
            before = place[1]
            place = place + now * step + 0.5 * pull * step * step
            now = now + pull * step
            _net(place, now, float(before))
            for axis, (low, high) in enumerate(HALL_M):
                if (place[axis] < low and now[axis] < 0) or (place[axis] > high and now[axis] > 0):
                    now[axis] *= -BOARD_RETURNS
            if not rolls and place[2] <= BALL_RADIUS_M and now[2] < 0:
                place[2] = BALL_RADIUS_M
                now *= np.asarray([KEEPS_PACE, KEEPS_PACE, -JUMPS_BACK])
                if now[2] < LIES_BELOW_MPS:
                    now[2], rolls = 0.0, True
        places[frame] = place
    return places


def _net(place: Array, speed: Array, before: float) -> None:
    """Stop a ball that flies into the net; it falls down in front of it."""
    if (before - NET_ALONG_M) * (place[1] - NET_ALONG_M) >= 0:
        return
    if not NET_LOW_M < place[2] < NET_TOP_M or not NET_SIDES_M[0] < place[0] < NET_SIDES_M[1]:
        return
    place[1] = NET_ALONG_M + np.copysign(BALL_RADIUS_M, before - NET_ALONG_M)
    speed *= np.asarray([NET_LEAVES, -NET_RETURNS, NET_LEAVES])


def throw(start: Array, end: Array, times: Array) -> Array | None:
    """Return the way of the throw that is at `start` first and at `end` last."""
    span = float(times[-1])
    if not 0 < span <= LONGEST_THROW_S:
        return None
    none = np.zeros(3)
    speed = (end - start) / span - 0.5 * GRAVITY * span
    for _ in range(6):
        speed = speed + (end - flight_places(start, speed, none, np.asarray([span]))[0]) / span
    ways = flight_places(start, speed, none, times)
    possible = (
        float(np.linalg.norm(speed)) <= FASTEST_MPS
        and float(ways[:, 2].max()) <= HIGHEST_M
        and float(ways[:, 2].min()) >= 0
    )
    return ways if possible else None


def _speed_at_end(positions: Mapping[int, Place], last: int, fps: float) -> Array | None:
    """Speed of the ball at its last known place, from the frames before it."""
    frames = [f for f in range(last - END_FRAMES, last + 1) if f in positions]
    # Where it touches the floor the fall ends: that place is kept, its time is not exact.
    if len(frames) > LEAST_SIGHTS and positions[last][2] <= BALL_RADIUS_M + 0.01:
        frames = frames[:-1]
    if len(frames) < 4:  # noqa: PLR2004
        return None
    times = (np.asarray(frames, np.float64) - last) / fps
    places = np.asarray([_world(positions[f]) for f in frames])
    places = places - 0.5 * GRAVITY * times[:, None] ** 2
    centred = times - times.mean()
    slope = np.asarray(centred @ places / (centred @ centred), np.float64)
    pace = float(np.linalg.norm(slope))
    return np.asarray(slope * min(1.0, FASTEST_MPS / max(pace, 1e-9)), np.float64)


def in_picture(camera: ShotCamera, frame: int, place: Array) -> tuple[float, float] | None:
    """Return the pixel at which the camera has a place."""
    intrinsic, rotation = camera.at(frame)
    seen = intrinsic @ (rotation @ (place - camera.center))
    return None if seen[2] <= 0 else (float(seen[0] / seen[2]), float(seen[1] / seen[2]))


def _meet_pictures(
    start: Array,
    speed: Array,
    camera: ShotCamera,
    sights: Mapping[int, tuple[float, float]],
    *,
    last: int,
    fps: float,
) -> Array:
    """Turn the way after the last known place so that it meets the ball in the pictures."""
    frames = sorted(f for f in sights if last < f <= last + SIGHTS_S * fps)
    if len(frames) < LEAST_SIGHTS:
        return speed
    count = frames[-1] - last
    targets = np.asarray([sights[f] for f in frames])

    def beside(now: Array) -> Array:
        ways = go_on(start, now, count, fps)
        seen = [in_picture(camera, f, ways[f - last - 1]) for f in frames]
        return np.asarray([(1e3, 1e3) if s is None else s for s in seen]) - targets

    found = speed.copy()
    for _ in range(6):
        miss = beside(found)
        away = np.hypot(miss[:, 0], miss[:, 1])
        weight = np.repeat(1 / (SIGHT_PX * (1 + (away / BELIEVED_PX) ** 2)), 2)
        turns = np.column_stack(
            [((beside(found + step) - miss) / 0.05).ravel() for step in np.eye(3) * 0.05]
        )
        rows = np.vstack([turns * weight[:, None], np.diag(1 / SPEED_SPREAD)])
        aims = np.concatenate([-miss.ravel() * weight, (speed - found) / SPEED_SPREAD])
        found = found + np.linalg.lstsq(rows, aims, rcond=None)[0]
    miss = beside(found)
    fits = float(np.median(np.hypot(miss[:, 0], miss[:, 1]))) <= BELIEVED_PX
    return found if fits and float(np.linalg.norm(found)) <= FASTEST_MPS else speed


class _Mover:
    def __init__(
        self,
        positions: Mapping[int, Place],
        shots: Sequence[Shot],
        sights: Mapping[int, tuple[float, float]],
        touches: Sequence[Touch],
        *,
        flights: Sequence[Flight],
        fps: float,
    ) -> None:
        self.positions, self.calculated = dict(positions), set[int]()
        self.shots, self.sights, self.fps = shots, sights, fps
        self.sure = [flight for flight in flights if flight.good]
        self.starts = [flight.first for flight in self.sure]
        self.touches = sorted(touches, key=lambda touch: touch.frame)

    def shot(self, frame: int) -> Shot | None:
        return next((shot for shot in self.shots if shot[0] <= frame < shot[1]), None)

    def put(self, frame: int, place: Array) -> None:
        self.positions[frame] = _wire(place)
        self.calculated.add(frame)

    def clean(self) -> None:
        """Forget places that the ball cannot have reached; of two ways the longer one stays."""
        near = {touch.frame + beside for touch in self.touches for beside in range(-4, 5)}
        for start, stop, _ in self.shots:
            frames = [f for f in sorted(self.positions) if start <= f < stop]
            if not frames:
                continue
            places = {f: np.asarray(self.positions[f]) for f in frames}

            def reaches(before: int, after: int, places: dict[int, Array] = places) -> bool:
                slack = TURNS_M if before in near or after in near else REACHES_M
                way = float(np.linalg.norm(places[after] - places[before]))
                return way <= REACHES_MPS * (after - before) / self.fps + slack

            pieces = [[frames[0]]]
            for frame in frames[1:]:
                last = pieces[-1][-1]
                if frame - last == 1 and reaches(last, frame):
                    pieces[-1].append(frame)
                else:
                    pieces.append([frame])
            kept = self._longest(pieces, reaches)
            for frame in frames:
                if frame not in kept:
                    del self.positions[frame]

    @staticmethod
    def _longest(pieces: list[list[int]], reaches: Callable[[int, int], bool]) -> set[int]:
        """Choose the pieces that together show the ball longest, at a price for every leap."""
        worth = [float(len(piece)) for piece in pieces]
        source = [-1] * len(pieces)
        for index, piece in enumerate(pieces):
            for earlier in range(max(0, index - 40), index):
                leap = 0 if reaches(pieces[earlier][-1], piece[0]) else LEAP_FRAMES
                value = worth[earlier] + len(piece) - leap
                if value > worth[index]:
                    worth[index], source[index] = value, earlier
        kept = set[int]()
        at = int(np.argmax(worth))
        while at >= 0:
            kept.update(pieces[at])
            at = source[at]
        return kept

    def calm(self) -> None:
        """Smooth what no flight explains: there every frame was measured alone and trembles."""
        sure = {f for flight in self.sure for f in range(flight.first, flight.last + 1)}
        loose = [f for f in self.positions if f not in sure]
        shots = {frame: self.shot(frame) for frame in self.positions}
        for reduce in (np.median, np.mean):
            everything = {f: np.asarray(place) for f, place in self.positions.items()}
            for frame in loose:
                # Nothing on the other side of a cut says where the ball is here.
                now = {
                    f: everything[f]
                    for f in range(frame - 3, frame + 4)
                    if f in everything and shots[f] is shots[frame]
                }
                around = [now[f] for f in range(frame - 3, frame + 4) if f in now]
                even = min(frame - min(f for f in range(frame - 3, frame + 1) if f in now), 3)
                even = min(even, max(f for f in range(frame, frame + 4) if f in now) - frame)
                if even and len(around) > 2 * even:
                    around = [now[f] for f in range(frame - even, frame + even + 1) if f in now]
                    x, y, z = reduce(np.asarray(around), axis=0)
                    self.positions[frame] = (float(x), float(y), float(z))

    def join(self) -> None:
        """Spread what two flights miss each other by at a touch over the frames beside it."""
        for turn in sorted({touch.frame for touch in self.touches} | set(self.starts)):
            gaps = [
                (float(np.linalg.norm(np.subtract(self.positions[f + 1], self.positions[f]))), f)
                for f in range(turn - 4, turn + 4)
                if f in self.positions and f + 1 in self.positions
            ]
            if not gaps:
                continue
            _, at = max(gaps)
            if at - 1 not in self.positions or at + 2 not in self.positions:
                continue
            before, here, there, after = (
                np.asarray(self.positions[f]) for f in range(at - 1, at + 3)
            )
            # So far the ball would have come by itself, half with the old speed, half with the new.
            miss = there - here - 0.5 * ((here - before) + (after - there))
            gap = float(np.linalg.norm(miss))
            if not LEAST_GAP_M < gap <= MOST_GAP_M:
                continue
            spread = max(SMOOTH_FRAMES, round(gap / SPREAD_M))
            for beside in range(spread):
                share = 0.5 * (1 - beside / spread) ** 2
                for frame, side in ((at - beside, 1.0), (at + 1 + beside, -1.0)):
                    if frame in self.positions:
                        x, y, z = np.asarray(self.positions[frame]) + side * share * miss
                        self.positions[frame] = (float(x), float(y), max(BALL_RADIUS_M, float(z)))

    def fill(self, first: int, last: int) -> None:
        """Close every hole between two known places by a throw, by way of the touches in it."""
        known = [f for f in sorted(self.positions) if first <= f <= last]
        for before, after in pairwise(known):
            if after - before < 2:  # noqa: PLR2004
                continue
            nodes = [(before, _world(self.positions[before]))]
            for touch in self.touches:
                if before < touch.frame < after and touch.place is not None:
                    height = HEIGHTS.get(touch.kind, (1.5, 0.5))[0]
                    nodes.append((touch.frame, np.asarray([*touch.place, height], np.float64)))
            nodes.append((after, _world(self.positions[after])))
            for (start, origin), (stop, end) in pairwise(nodes):
                times = np.arange(1, stop - start + 1) / self.fps
                ways = throw(origin, end, times)
                if ways is None:
                    if times[-1] > LONGEST_THROW_S / 2:
                        continue
                    ways = origin + (end - origin) * (times / times[-1])[:, None]
                for frame, way in zip(range(start + 1, stop + 1), ways, strict=True):
                    if frame not in self.positions:
                        self.put(frame, way)

    def fall(self, touched: int) -> None:
        """Let the ball go on after the last touch until it lies still."""
        shot = self.shot(touched)
        if shot is None:
            return
        known = [f for f in self.positions if touched - 2 <= f < shot[1]]
        if not known:
            return
        last = max(known)
        speed = _speed_at_end(self.positions, last, self.fps)
        if speed is None:
            return
        start = _world(self.positions[last])
        speed = _meet_pictures(start, speed, shot[2], self.sights, last=last, fps=self.fps)
        count = min(shot[1] - 1 - last, round(GOES_ON_S * self.fps))
        for frame, way in enumerate(go_on(start, speed, max(0, count), self.fps), last + 1):
            self.put(frame, way)

    def hold(self, serve: Touch) -> None:
        """Before the serve the ball is in the hand of the server, or in the air above it."""
        shot = self.shot(serve.frame)
        if shot is None or serve.place is None:
            return
        stands = np.asarray(serve.place)
        _, _, camera = shot
        # Mono learned flights. A ball that somebody holds or bounces it puts almost anywhere.
        flies = [f for f in self.starts if abs(f - serve.frame) <= BEFORE_HIT]
        leaves = min(flies, key=lambda f: abs(f - serve.frame), default=serve.frame)
        for frame in range(shot[0], leaves):
            self.positions.pop(frame, None)
        found: dict[int, Array] = {}
        for frame in range(shot[0], leaves):
            sight = self.sights.get(frame)
            if frame in self.positions or sight is None:
                continue
            intrinsic, rotation = camera.at(frame)
            ray = rotation.T @ np.linalg.inv(intrinsic) @ np.asarray([*sight, 1.0])
            far = float(ray[:2] @ (stands - camera.center[:2]) / (ray[:2] @ ray[:2]))
            at = camera.center + ray * far
            if far > 0 and np.hypot(*(at[:2] - stands)) <= HAND_REACH_M and 0 < at[2] < HIGHEST_M:
                found[frame] = at
        # How far away he stands is not exactly known: the ball in the hand meets the ball hit.
        last = max(found, default=0)
        miss = np.zeros(3)
        if found and leaves in self.positions and leaves - last <= BEFORE_HIT:
            ray = found[last] - camera.center
            away = float((_world(self.positions[leaves]) - found[last]) @ ray / (ray @ ray))
            miss = ray * away
        for frame, at in found.items():
            near = [found[f] for f in range(frame - 2, frame + 3) if f in found]
            place = np.mean(near, axis=0) if len(near) > 2 else at  # noqa: PLR2004
            share = max(0.0, 1 - (leaves - frame) / (MEETS_FRAMES * 2))
            self.put(frame, place + miss * share * share * (3 - 2 * share))
        self.fill(shot[0], max(leaves, serve.frame))
        self.toss(shot[0], serve.frame, stands)

    def toss(self, first: int, hit: int, stands: Array) -> None:
        """Without any picture of it: thrown up from the hand so that it is there at the hit."""
        known = min((f for f in self.positions if first <= f <= hit + 3), default=None)
        if known is None or hit - known > 0.1 * self.fps:
            return
        place = _world(self.positions[known])
        for back in range(1, round(TOSS_S * self.fps) + 1):
            since = back / self.fps
            height = place[2] + TOSS_FALL_MPS * since + 0.5 * GRAVITY[2] * since**2
            if known - back < first or height < HELD_M:
                return
            aside = place[:2] + (stands - place[:2]) * (since / TOSS_S)
            self.put(known - back, np.asarray([*aside, height]))


def keep_moving(
    positions: Mapping[int, Place],
    shots: Sequence[Shot],
    sights: Mapping[int, tuple[float, float]],
    touches: Sequence[Touch],
    *,
    flights: Sequence[Flight],
    frames: int,
    fps: float,
) -> MovingBall:
    """Return the ball without holes from the hand of the server until it lies on the floor.

    Where the pictures confirm a flight it stays as it is; everything else gives way to it.
    """
    mover = _Mover(positions, shots, sights, touches, flights=flights, fps=fps)
    if not mover.touches or not positions:
        return MovingBall(dict(positions), frozenset())
    first, last = mover.touches[0], mover.touches[-1]
    mover.clean()
    mover.calm()
    if first.kind == "serve":
        mover.hold(first)
    shot = mover.shot(last.frame)
    # What another camera shows after the last touch is mostly the point once more.
    mover.fill(first.frame, max(positions) if shot is None else min(max(positions), shot[1] - 1))
    mover.join()
    mover.fall(last.frame)
    kept = {f: place for f, place in sorted(mover.positions.items()) if 0 <= f < frames}
    return MovingBall(kept, frozenset(f for f in mover.calculated if f in kept))


def meet(places: Mapping[int, Place], frame: int, known: Place) -> dict[int, Place]:
    """Lead the ball through a known place; the frames beside it move with it, less and less."""
    miss = np.subtract(known, places[frame])
    result = dict(places)
    for beside in range(-MEETS_FRAMES + 1, MEETS_FRAMES):
        if frame + beside in places:
            share = 1 - abs(beside) / MEETS_FRAMES
            x, y, z = np.asarray(places[frame + beside]) + miss * share * share * (3 - 2 * share)
            result[frame + beside] = (float(x), float(y), max(BALL_RADIUS_M, float(z)))
    return result


def stretches(frames: Iterable[int]) -> list[tuple[int, int]]:
    """Return the first and the last frame of every unbroken stretch."""
    found: list[tuple[int, int]] = []
    for frame in sorted(frames):
        if found and frame == found[-1][1] + 1:
            found[-1] = (found[-1][0], frame)
        else:
            found.append((frame, frame))
    return found
