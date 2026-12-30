"""Find the rallies of a match in a sparse scan.

`rally_model` says for every sample how likely the ball is in play, that somebody serves just now
and that the rally just ended. Then the whole stretch is read at once: the rallies are chosen that
together fit best, with pauses between them as a match has them. After a dead ball the next serve
comes in some twenty seconds; so a serve that nobody returned is believed when a pause would be too
long without it, and play right after a dead ball is a replay or a ball thrown back.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .rally_model import RallyModel, rally_model

Array = NDArray[np.float64]
READY = 3.0
"""How readily play is believed: a rally too many is seen later, a missed one never."""
COST = -1.0
"""What a rally has to be worth at least."""
SHORTEST_S, LONGEST_S = 1.4, 75.0
UNSURE = 1e-3
PAUSE_S, PAUSE_SPREAD = 19.5, 0.3
"""From the dead ball to the next serve. The middle of 460 pauses of four matches was 18 to 21
seconds, whatever the hall, one in ten was shorter than 14 and none shorter than 9."""
SHORTEST_PAUSE_S, LONGEST_PAUSE_S = 8.0, 300.0
UNUSUAL = 0.1
"""Share of the pauses that may be of any length: time-outs, challenges, a wet floor."""
SERVER_BEFORE_S, SERVER_AFTER_S = 2.0, 0.6


@dataclass(frozen=True, slots=True)
class FoundRally:
    """One rally, from the serve to the dead ball, as positions in the samples."""

    first: int
    last: int
    confidence: float
    left_serves: float = 0.0
    """Log odds."""


def pause_fit(step_s: float) -> Array:
    """How well pauses of 1, 2, 3... samples fit a match, as log odds beside the usual one."""
    seconds = np.arange(1, round(LONGEST_PAUSE_S / step_s) + 1) * step_s
    away = np.log(seconds / PAUSE_S) / PAUSE_SPREAD
    usual = np.exp(-0.5 * away**2) / (seconds * PAUSE_SPREAD * np.sqrt(2 * np.pi))
    other = np.where(seconds >= SHORTEST_PAUSE_S, UNUSUAL / LONGEST_PAUSE_S, 1e-9)
    fit = np.log((1 - UNUSUAL) * usual + other)
    return fit - fit.max()


def best_rallies(chances: Array, step_s: float) -> list[FoundRally]:
    """Choose the rallies that together are likeliest, for samples of one cadence."""
    count = len(chances)
    shortest, longest = max(1, round(SHORTEST_S / step_s)), round(LONGEST_S / step_s)
    play = np.clip(chances[:, 0], 1e-4, 1 - 1e-4)
    inside = np.concatenate([[0.0], np.cumsum((np.log(play / (1 - play)) + READY) * step_s)])
    begins, ends = (np.log(np.clip(chances[:, column], UNSURE, 1)) for column in (1, 2))
    fits = pause_fit(step_s)
    # `ended[after]` is worth the best choice whose last rally ends right before `after`.
    ended = np.full(count + 1, -np.inf)
    opening = np.zeros(count, dtype=int)
    before = np.full(count, -1)
    long_ago, long_ago_at = -np.inf, -1
    opened: deque[int] = deque()
    worth = np.full(count, -np.inf)
    for first in range(count):
        # The first rally of a stretch has no pause before it.
        value, source = 0.0, -1
        earliest = first - len(fits)
        if earliest >= 0 and ended[earliest] > long_ago:
            long_ago, long_ago_at = float(ended[earliest]), earliest
        recent = ended[max(0, earliest + 1) : first]
        if len(recent):
            values = recent + fits[: len(recent)][::-1]
            at = int(values.argmax())
            if values[at] > value:
                value, source = float(values[at]), max(0, earliest + 1) + at
        if long_ago + fits[-1] > value:
            value, source = long_ago + float(fits[-1]), long_ago_at
        before[first] = source
        worth[first] = value + begins[first] - inside[first] - COST
        # A rally needs its shortest length before it may end.
        if (since := first - shortest) < 0:
            continue
        # Of two openings only the later one matters when it is worth more.
        while opened and worth[opened[-1]] <= worth[since]:
            opened.pop()
        opened.append(since)
        while opened[0] < first - longest:
            opened.popleft()
        opening[first] = opened[0]
        ended[first + 1] = worth[opened[0]] + inside[first + 1] + ends[first]
    found: list[FoundRally] = []
    after = int(ended.argmax())
    while after > 0 and np.isfinite(ended[after]) and ended[after] > 0:
        first = int(opening[after - 1])
        found.append(FoundRally(first, after - 1, float(play[first:after].mean())))
        after = int(before[first])
    return found[::-1]


def find_play(times: Array, inputs: Array, model: RallyModel | None = None) -> list[FoundRally]:
    """Find the rallies in one unbroken stretch of samples."""
    if not len(times):
        return []
    step = float(np.median(np.diff(times))) if len(times) > 1 else 1.0
    reading = (model or rally_model()).read(inputs)
    found: list[FoundRally] = []
    for rally in best_rallies(reading.chances, step):
        begun = times[rally.first]
        around = (times >= begun - SERVER_BEFORE_S) & (times <= begun + SERVER_AFTER_S)
        serves = float(reading.left_serves[around].mean())
        found.append(FoundRally(rally.first, rally.last, rally.confidence, serves))
    return found
