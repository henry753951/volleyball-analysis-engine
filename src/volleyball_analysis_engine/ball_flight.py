"""Find contacts by splitting the whole ball track into free flights.

Between two contacts the ball follows a smooth arc that a quadratic describes well. Dynamic
programming chooses the split of the whole track into arcs with the lowest total cost, and a
contact is a place where one arc ends and a clearly different one begins. The hands usually hide
the ball at that moment, so the two arcs may be separated by a short gap in the track.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import pairwise

import numpy as np
from numpy.typing import NDArray

from .contact_detection import MIN_BALL_CONFIDENCE, ContactProposal
from .records import BallObservation

Array = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class FlightConfig:
    """Distances are fractions of the frame height; speeds are frame heights per second."""

    noise: float = 0.0035
    flight_penalty: float = 60.0
    skip_penalty: float = 11.0
    maximum_flight_seconds: float = 1.5
    maximum_gap_seconds: float = 0.35
    minimum_samples: int = 4
    minimum_velocity_change: float = 0.35
    meeting_distance: float = 0.05
    minimum_spacing_seconds: float = 0.12


@dataclass(frozen=True, slots=True)
class _Flights:
    times: Array
    coefficients: Array
    cost: Array
    segments: list[tuple[int, int]]

    def position(self, first: int, last: int, times: Array) -> Array:
        delta = times - self.times[first]
        design = np.stack([np.ones_like(delta), delta, delta * delta], axis=1)
        return design @ self.coefficients[first, last - first]

    def velocity(self, first: int, last: int, time: float) -> Array:
        terms = self.coefficients[first, last - first]
        return terms[1] + 2.0 * terms[2] * (time - self.times[first])


def _fit_all(times: Array, points: Array, config: FlightConfig, width: int) -> tuple[Array, Array]:
    """Least-squares arc of every allowed run ``first .. first + offset``."""
    count = len(times)
    index = np.arange(count)[:, None] + np.arange(width)
    inside = index < count
    index = np.minimum(index, count - 1)
    delta = times[index] - times[:, None]
    # Never fit across a gap that is too long to know what happened inside it.
    broken = np.concatenate([[True], np.diff(times) > config.maximum_gap_seconds])
    run = np.maximum.accumulate(np.where(broken, np.arange(count), 0))
    inside &= (delta <= config.maximum_flight_seconds) & (run[index] == run[:, None])
    weight = inside.astype(np.float64)
    powers = [np.cumsum(weight * delta**power, axis=1) for power in range(5)]
    samples = points[index]
    moments = np.stack(
        [np.cumsum((weight * delta**power)[..., None] * samples, axis=1) for power in range(3)],
        axis=-2,
    )
    energy = np.cumsum(weight * (samples**2).sum(-1), axis=1)
    normal = np.stack([np.stack(powers[row : row + 3], axis=-1) for row in range(3)], axis=-2)
    usable = inside & (powers[0] >= config.minimum_samples)
    normal[~usable] = 0.0
    normal += np.eye(3) * np.where(usable, 1e-9, 1.0)[..., None, None]
    coefficients = np.linalg.solve(normal, moments)
    error = np.maximum(energy - (coefficients * moments).sum((-1, -2)), 0.0)
    return coefficients, np.where(usable, error / config.noise**2, np.inf)


def _split(times: Array, points: Array, config: FlightConfig, fps: float) -> _Flights:
    width = min(len(times), int(config.maximum_flight_seconds * fps) + 1)
    coefficients, cost = _fit_all(times, points, config, width)
    count = len(times)
    best = np.full(count + 1, np.inf)
    best[0] = 0.0
    origin = np.zeros(count + 1, np.int64)
    for first in range(count):
        # A stray detection may be left out of every flight.
        if best[first] + config.skip_penalty < best[first + 1]:
            best[first + 1] = best[first] + config.skip_penalty
            origin[first + 1] = -1
        ends = first + 1 + np.arange(min(width, count - first))
        total = best[first] + config.flight_penalty + cost[first, : len(ends)]
        better = total < best[ends]
        best[ends[better]] = total[better]
        origin[ends[better]] = first
    segments: list[tuple[int, int]] = []
    end = count
    while end > 0:
        if origin[end] < 0:
            end -= 1
            continue
        segments.append((int(origin[end]), end - 1))
        end = int(origin[end])
    return _Flights(times, coefficients, cost, segments[::-1])


def _contact(
    flights: _Flights,
    before: tuple[int, int],
    after: tuple[int, int],
    config: FlightConfig,
    fps: float,
) -> ContactProposal | None:
    start, stop = float(flights.times[before[1]]), float(flights.times[after[0]])
    gap = stop - start
    if gap > config.maximum_gap_seconds:
        return None
    grid = np.linspace(start - 0.02, stop + 0.02, max(3, int((gap + 0.04) * fps * 2)))
    distance = np.linalg.norm(
        flights.position(*before, grid) - flights.position(*after, grid), axis=1
    )
    nearest = int(np.argmin(distance))
    time = float(grid[nearest])
    incoming, outgoing = flights.velocity(*before, time), flights.velocity(*after, time)
    change = float(np.linalg.norm(outgoing - incoming))
    # The arcs are extrapolated across the gap, so they may miss each other by more there.
    if (
        distance[nearest] > config.meeting_distance + 0.1 * gap
        or change < config.minimum_velocity_change
    ):
        return None
    slow, fast = sorted((float(np.linalg.norm(incoming)), float(np.linalg.norm(outgoing))))
    support = sum(min((last - first + 1) / 10, 1.0) for first, last in (before, after))
    confidence = 0.35 + 0.45 * min(change / 2, 1.0) + 0.1 * support
    confidence -= 0.25 * gap / config.maximum_gap_seconds
    joint = after[1] - before[0]
    whole = flights.cost[before[0], joint] if joint < flights.cost.shape[1] else np.inf
    parts = (
        flights.cost[before[0], before[1] - before[0]] + flights.cost[after[0], after[1] - after[0]]
    )
    return ContactProposal(
        frame_index=round(time * fps),
        confidence=float(np.clip(confidence, 0.0, 1.0)),
        direction_change=float(1.0 - incoming @ outgoing / max(slow * fast, 1e-9)),
        acceleration=change,
        speed_ratio=(fast - slow) / max(fast, 1e-9),
        model_improvement=float(1.0 - np.sqrt(parts / max(whole, 1e-9))),
        prediction_error=float(distance[nearest]),
    )


def detect_flight_contacts(
    balls: dict[int, BallObservation],
    *,
    start_frame: int,
    end_frame: int,
    fps: float,
    aspect_ratio: float = 16 / 9,
    config: FlightConfig | None = None,
    times: NDArray[np.float64] | None = None,
) -> list[ContactProposal]:
    """Return ordered contact proposals strictly inside the given frames.

    `times` says when each frame was taken, for films that repeat pictures.
    """
    options = config or FlightConfig()
    samples = [
        ball
        for frame, ball in sorted(balls.items())
        if start_frame < frame < end_frame and (ball.confidence or 0.0) >= MIN_BALL_CONFIDENCE
    ]
    if len(samples) < 2 * options.minimum_samples:
        return []
    taken = np.asarray(
        [ball.frame_index / fps if times is None else times[ball.frame_index] for ball in samples],
        dtype=np.float64,
    )
    points = np.asarray([ball.frame_pos for ball in samples], dtype=np.float64)
    flights = _split(taken, points * [aspect_ratio, 1.0], options, fps)
    found = [
        contact
        for before, after in pairwise(flights.segments)
        if (contact := _contact(flights, before, after, options, fps)) is not None
        and start_frame < contact.frame_index < end_frame
    ]
    if times is not None:
        found = [
            replace(item, frame_index=int(np.argmin(np.abs(times - item.frame_index / fps))))
            for item in found
        ]
    selected: list[ContactProposal] = []
    for contact in sorted(found, key=lambda item: (-item.confidence, item.frame_index)):
        spacing = options.minimum_spacing_seconds * fps
        if all(abs(contact.frame_index - other.frame_index) > spacing for other in selected):
            selected.append(contact)
    return sorted(selected, key=lambda item: item.frame_index)
