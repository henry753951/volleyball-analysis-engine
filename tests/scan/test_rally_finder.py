"""The choice of rallies from chances, without the network."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from volleyball_analysis_engine.scan.rally_finder import best_rallies, pause_fit

STEP_S = 0.2
Array = NDArray[np.float64]


def _chances(seconds: float, rallies: list[tuple[float, float, float]]) -> Array:
    """Chances of a film with rallies as (serve, dead ball, chance of play)."""
    chances = np.full((round(seconds / STEP_S), 3), 0.005)
    for serve, dead, chance in rallies:
        first, last = round(serve / STEP_S), round(dead / STEP_S)
        chances[first : last + 1, 0] = chance
        chances[first, 1] = chances[last, 2] = chance
    return chances


def _found(chances: Array) -> list[tuple[int, int]]:
    return [
        (round(rally.first * STEP_S), round(rally.last * STEP_S))
        for rally in best_rallies(chances, STEP_S)
    ]


def test_the_usual_pause_fits_best() -> None:
    fit = pause_fit(STEP_S)
    usual, short, long, longer = (fit[round(s / STEP_S) - 1] for s in (19.5, 5, 60, 200))
    assert usual > -0.1
    assert short < longer < -3
    assert abs(long - longer) < 0.1


def test_a_doubtful_serve_is_believed_when_the_pause_is_too_long_without_it() -> None:
    clear = [(20, 30, 0.95), (72, 80, 0.95)]
    doubtful = (50, 52.4, 0.2)
    assert _found(_chances(120, [*clear, doubtful])) == [(20, 30), (50, 52), (72, 80)]
    # The same thing right after a dead ball is a ball that somebody throws back.
    close = [(20, 30, 0.95), (50, 60, 0.95)]
    assert _found(_chances(90, [*close, (36, 38.4, 0.2)])) == [(20, 30), (50, 60)]


def test_nothing_is_chosen_from_nothing() -> None:
    assert _found(_chances(60, [])) == []
    assert best_rallies(np.zeros((0, 3)), STEP_S) == []
