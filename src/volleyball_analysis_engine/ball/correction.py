"""Bring the 3D ball of a rally together with the ball in the picture, touch by touch."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray

from volleyball_analysis_engine.records import BallObservation

from .film_clock import FilmClock
from .flight_fit import BALL_RADIUS_M, LEAST_CONFIDENCE, Flight, Touch, fit_flights
from .launch_speed import way_speed
from .match_ball import match_ball
from .mono import BallFlight
from .physics import in_picture, keep_moving, meet

Array = NDArray[np.float64]
KINDS = {
    "serving": "serve",
    "spiking": "spike",
    "blocking": "block",
    "setting": "set",
    "digging": "dig",
}
"""What a player does, and what that says about the height of the ball."""
SAME_TOUCH_S = 0.14
AGREES, CONFIRMS = 1.33, 1.45
"""Two measures of one speed may differ by this factor."""
LEAST_ALONE_S = 0.1
SHOWN_S = 0.3


@dataclass(frozen=True, slots=True)
class CorrectedBall:
    """The corrected path, the flights it is made of and the time of every frame."""

    flight: BallFlight
    flights: tuple[Flight, ...]
    clock: Array
    balls: Mapping[int, tuple[float, float]]
    """Places of the ball of the match in the picture, in pixels."""
    calculated: frozenset[int] = frozenset()
    """Frames whose place no picture shows: it follows from the laws of a flight."""
    bounce: int | None = None
    """The frame in which the picture shows the ball on the floor after the last touch."""

    def lands_after(self, frame: int) -> int | None:
        """Find where the ball comes down; what the picture shows goes before the calculated way."""
        if self.bounce is not None and self.bounce > frame:
            return self.bounce
        return self.flight.lands_after(frame)

    def unseen_in_picture(self, *, after: int | None = None) -> dict[int, tuple[float, float]]:
        """Return where the picture would show the ball in the frames in which nobody saw it.

        `after` this frame it does not matter whether a ball was seen.
        """
        found: dict[int, tuple[float, float]] = {}
        for frame, (along, across, height) in self.flight.positions.items():
            seen = frame in self.balls and (after is None or frame <= after)
            shot = None if seen else self.flight.camera_at(frame)
            if shot is None:
                continue
            place = in_picture(shot[2], frame, np.asarray([across, along, height]))
            if place is not None:
                found[frame] = place
        return found

    def leaving(self, frame: int, before: int | None = None) -> Flight | None:
        """Return the flight that a touch at this frame begins, ahead of the touch `before`."""
        reach = SAME_TOUCH_S * self.flight.fps
        near = [
            item
            for item in self.flights
            if item.good
            and abs(item.first - frame) <= reach
            and (before is None or item.first < before)
        ]
        return min(near, key=lambda item: abs(item.first - frame), default=None)

    def speed(
        self,
        frame: int,
        measured: float | None,
        way: tuple[float, float] | None,
        before: int | None = None,
    ) -> float | None:
        """Speed after a touch in metres per second.

        `measured` is what the first pictures after the touch say, `way` how many metres it is to
        the next player and how many seconds the ball takes. The next touch is at `before`: what
        leaves a block is not the speed of the attack.
        """
        flight = self.leaving(frame, before)
        if flight is None:
            # Without a flight that fits, the figure has at least to fit the way that is drawn.
            drawn = self._drawn_speed(frame, before)
            if measured is None or drawn is None:
                return None
            return measured if 1 / AGREES < drawn / max(measured, 0.1) < AGREES else drawn
        speed = float(np.linalg.norm(flight.speed))
        if measured is not None:
            agrees = 1 / AGREES < speed / max(measured, 0.1) < AGREES
            return float(np.sqrt(speed * measured)) if agrees else measured
        if way is not None:
            told = way_speed(*way)
            confirms = 1 / CONFIRMS < speed / max(told, 0.1) < CONFIRMS
            return float(np.sqrt(speed * told)) if confirms else None
        seen = self.clock[flight.fits[-1]] - self.clock[flight.fits[0]]
        return speed if seen >= LEAST_ALONE_S else None

    def _drawn_speed(self, frame: int, before: int | None) -> float | None:
        way = self.path(frame, before)
        if len(way) < 6:  # noqa: PLR2004
            return None
        # The first pictures may still belong to the hand.
        (start, *here), (end, *there) = way[2], way[-1]
        return float(np.linalg.norm(np.subtract(there, here))) / max(end - start, 1e-3)

    def path(
        self, frame: int, before: int | None = None
    ) -> list[tuple[float, float, float, float]]:
        """Seconds after a touch and the place of the ball then, for the start of its flight."""
        flight = self.leaving(frame, before)
        reach = round(SHOWN_S * self.flight.fps)
        first, last = (
            (frame, frame + reach)
            if flight is None
            else (flight.first, min(flight.last, flight.first + reach))
        )
        if before is not None:
            last = min(last, before)
        return [
            ((item - frame) / self.flight.fps, *self.flight.positions[item])
            for item in range(first, last + 1)
            if item in self.flight.positions
        ]


def correct_ball(
    flight: BallFlight,
    sightings: Mapping[int, BallObservation],
    touches: Sequence[tuple[int, str | None, tuple[float, float] | None]],
    *,
    frames: int,
    size: tuple[int, int],
) -> CorrectedBall:
    """Correct every shot.

    A touch is a frame, what the player did and where on the court, 0-1 along and across.
    """
    width, height = size
    seen = {
        frame: (ball.frame_pos[0] * width, ball.frame_pos[1] * height)
        for frame, ball in sightings.items()
        if (ball.confidence or 0.5) >= LEAST_CONFIDENCE
    }
    weights = {frame: ball.confidence or 0.5 for frame, ball in sightings.items()}
    cuts = [start for start, _, _ in flight.cameras if start > 0]
    balls = match_ball(seen, weights, size=width, cuts=cuts)
    rough = FilmClock.read(balls, frames=frames + 2, fps=flight.fps, size=width)
    clock = rough.times.copy()
    positions = dict(flight.positions)
    cameras = list(flight.cameras)
    played = [
        Touch(
            frame,
            KINDS.get(label or "", ""),
            None if place is None else (place[1] * 9, place[0] * 18),
        )
        for frame, label, place in touches
    ]
    flights: list[Flight] = []
    bounce: Touch | None = None
    for index, (start, stop, camera) in enumerate(flight.cameras):
        fitted = fit_flights(
            camera,
            balls,
            flight.positions,
            [touch for touch in played if start < touch.frame < stop],
            first=start,
            last=stop - 1,
            clock=rough,
        )
        for frame in range(start, stop):
            positions.pop(frame, None)
        positions.update(fitted.positions)
        flights.extend(fitted.flights)
        bounce = fitted.bounce or bounce
        if fitted.clock is not None and fitted.camera is not None:
            clock[start:stop] = fitted.clock.times[start:stop]
            cameras[index] = (start, stop, fitted.camera)
    moving = keep_moving(
        positions, cameras, balls, played, flights=flights, frames=frames, fps=flight.fps
    )
    places = moving.positions
    calculated = set(moving.calculated)
    for start, stop, _ in cameras:
        # The last flight is drawn on to the floor, also when nobody saw the ball come down.
        shown = max((frame for frame in balls if start <= frame < stop), default=start)
        calculated.update(frame for frame in places if shown + 1 < frame < stop)
    if bounce is not None and bounce.place is not None:
        floor = (bounce.place[1], bounce.place[0], BALL_RADIUS_M)
        places = (
            meet(places, bounce.frame, floor)
            if bounce.frame in places
            else dict(sorted({**places, bounce.frame: floor}.items()))
        )
    corrected = replace(
        flight,
        positions=places,
        cameras=tuple(cameras),
        metadata={**flight.metadata, "correction": "flights_v2"},
    )
    return CorrectedBall(
        corrected, tuple(flights), clock, balls, frozenset(calculated), bounce and bounce.frame
    )
