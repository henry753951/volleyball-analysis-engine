"""Tell when every frame of a film was really taken.

A transmission can show every sixth picture twice and make up for it by leaving out one or two
pictures right before. The ball then stands still for a frame and jumps in another. For a hard hit
that is a metre, so flights and speeds need the time at which a picture was taken, not the one at
which it is shown.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]
CYCLES = (4, 5, 6, 7)
LEAST_STEPS = 40
STANDS_STILL = 0.3
"""A repeated picture moves the ball less than this share of the usual step."""
LONGEST_STEP = 0.08
"""Share of the picture; a longer one goes to another ball."""
MOST_LEFT_OUT = 3
MOST_BEHIND = 2
LATE_SPREAD = 0.35
LEAST_PICTURES = 3
CHANGE_COST, BEHIND_COST = 0.4, 0.05
FAST_STEP = 0.01
"""Share of the picture; only a ball this fast tells by one step how many pictures are missing."""
JUMP_SPREAD = 0.4


def _steps(balls: Mapping[int, tuple[float, float]]) -> dict[int, float]:
    return {
        frame: float(np.hypot(place[0] - before[0], place[1] - before[1]))
        for frame, place in balls.items()
        if (before := balls.get(frame - 1)) is not None
    }


def repeated_pictures(
    balls: Mapping[int, tuple[float, float]], *, size: float
) -> tuple[int, int] | None:
    """Return the length of the cycle and the place in it of the picture that is shown twice."""
    kept = np.asarray(
        [item for item in sorted(_steps(balls).items()) if item[1] < LONGEST_STEP * size]
    )
    if len(kept) < LEAST_STEPS:
        return None
    best: tuple[float, int, int] | None = None
    for cycle in CYCLES:
        places = kept[:, 0].astype(np.int64) % cycle
        for place in range(cycle):
            here, others = kept[places == place, 1], kept[places != place, 1]
            if len(here) < LEAST_STEPS // cycle or not len(others):
                continue
            share = float(np.median(here)) / max(float(np.median(others)), 1e-6)
            if best is None or share < best[0]:
                best = (share, cycle, place)
    return None if best is None or best[0] > STANDS_STILL else best[1:]


def _jumps(
    steps: Mapping[int, float], cycle: int, place: int, *, blocks: int, size: float
) -> tuple[float | None, ...]:
    found: list[float | None] = []
    for block in range(blocks):
        frame = (block - 1) * cycle + place - 1
        beside = [
            step
            for near in (frame - 2, frame - 1, frame + 2, frame + 3)
            if (step := steps.get(near)) is not None and step < LONGEST_STEP * size
        ]
        usual = float(np.median(beside)) if len(beside) > 2 else 0.0  # noqa: PLR2004
        here = steps.get(frame)
        clear = here is not None and usual > FAST_STEP * size and max(beside) < 2 * min(beside)
        found.append(here / usual - 2 if clear and here is not None else None)
    return tuple(found)


@dataclass(frozen=True, slots=True)
class FilmClock:
    """The time of every frame, and how far the clock is ahead between two repeated pictures."""

    times: Array
    fps: float
    cycle: int = 0
    place: int = 0
    ahead: tuple[int, ...] = ()
    jumps: tuple[float | None, ...] = ()
    """How many more pictures than one seem to be missing before each block, where it is clear."""

    @classmethod
    def read(
        cls, balls: Mapping[int, tuple[float, float]], *, frames: int, fps: float, size: float
    ) -> FilmClock:
        """Begin with one picture left out for every repeated one."""
        found = repeated_pictures(balls, size=size)
        if found is None:
            return cls(np.arange(frames, dtype=np.float64) / fps, fps)
        blocks = (frames - 1 - (found[1] - 1)) // found[0] + 2
        jumps = _jumps(_steps(balls), *found, blocks=blocks, size=size)
        clock = cls._made(frames, fps, *found, (0,) * blocks)
        return replace(clock, jumps=jumps).corrected({})

    @classmethod
    def _made(
        cls, frames: int, fps: float, cycle: int, place: int, ahead: tuple[int, ...]
    ) -> FilmClock:
        index = np.arange(frames)
        block = (index - (place - 1)) // cycle + 1
        # The picture before the repeated one comes late, the repeated one adds nothing.
        within = (index - (place - 1)) % cycle
        taken = index + np.where(within >= 1, 0, 1) + np.asarray(ahead, np.float64)[block]
        return cls(np.asarray(taken / fps, np.float64), fps, cycle, place, ahead)

    def corrected(self, late: Mapping[int, float]) -> FilmClock:
        """Take in how many frames later than thought pictures were taken, as flights tell it."""
        if not self.cycle:
            return self
        told: dict[int, list[float]] = {}
        for frame, value in late.items():
            told.setdefault((frame - (self.place - 1)) // self.cycle + 1, []).append(value)
        states = np.arange(-MOST_BEHIND, MOST_BEHIND + 1)
        cost = BEHIND_COST * np.abs(states).astype(np.float64)
        change = states[:, None] - states[None, :]
        allowed = (change >= -1) & (change <= MOST_LEFT_OUT - 1)
        step = np.where(allowed, CHANGE_COST * np.abs(change), np.inf)
        paths: list[NDArray[np.int64]] = []
        for block, now in enumerate(self.ahead):
            jump = self.jumps[block] if block < len(self.jumps) else None
            total = step + cost[None, :]
            if jump is not None:
                total = total + np.minimum(((change - jump) / JUMP_SPREAD) ** 2, 9.0)
            came = np.argmin(total, axis=1)
            cost = total[np.arange(len(states)), came] + BEHIND_COST * np.abs(states)
            values = told.get(block, [])
            if len(values) >= LEAST_PICTURES:
                away = (states - now - float(np.median(values))) / LATE_SPREAD
                cost = cost + np.minimum(away**2, 12.0)
            paths.append(came)
        at = int(np.argmin(cost))
        found: list[int] = []
        for came in reversed(paths):
            found.append(int(states[at]))
            at = int(came[at])
        ahead = tuple(found[::-1])
        made = self._made(len(self.times), self.fps, self.cycle, self.place, ahead)
        return replace(made, jumps=self.jumps)


def film_clock(
    balls: Mapping[int, tuple[float, float]], *, frames: int, fps: float, size: float
) -> Array:
    """Seconds at which each frame was taken, as far as repeated pictures tell."""
    return FilmClock.read(balls, frames=frames, fps=fps, size=size).times
