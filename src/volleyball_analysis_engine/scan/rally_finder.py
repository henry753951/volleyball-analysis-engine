"""Find the rallies of a match in a sparse scan.

A small model says for every sample how likely the ball is in play, that somebody serves just now
and that the rally just ended. Then the whole stretch is read at once: the rallies are chosen that
together fit best, with a pause between them that the rules of the game always leave.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from importlib.resources import files
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .rally_signs import NAMES, rally_table

Array = NDArray[np.float64]
WEIGHTS = "rally_weights.json"
CLIP = 5.0
READY = 1.0
"""How readily play is believed: a rally too many is seen later, a missed one never."""
COST = -1.0
"""What a rally has to be worth at least. A broadcast shows an ace for three seconds between two
close-ups; with 1.0 half of those were lost, for one false rally in a hundred less."""
SHORTEST_S, LONGEST_S, PAUSE_S = 1.4, 75.0, 6.0
UNSURE = 1e-3


@dataclass(frozen=True, slots=True)
class FoundRally:
    """One rally, from the serve to the dead ball, as positions in the samples."""

    first: int
    last: int
    confidence: float


@dataclass(frozen=True, slots=True)
class RallyModel:
    """Weights fitted by `scripts/fit_rallies.py`."""

    mean: Array
    scale: Array
    networks: tuple[tuple[tuple[Array, Array], ...], ...]

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> RallyModel:
        """Read what the fitting script wrote."""
        if tuple(data["names"]) != NAMES:
            message = "the rally weights were fitted on other signs; run scripts/fit_rallies.py"
            raise ValueError(message)

        def array(values: Sequence[Any]) -> Array:
            return np.asarray(values, dtype=np.float64)

        return cls(
            array(data["mean"]),
            array(data["scale"]),
            tuple(
                tuple((array(layer["weights"]), array(layer["bias"])) for layer in network)
                for network in data["networks"]
            ),
        )

    def chances(self, table: Array) -> Array:
        """Chance of play, of a serve and of the end at every sample."""
        scaled = np.clip((table - self.mean) / self.scale, -CLIP, CLIP)
        total = np.zeros((len(table), 3))
        for network in self.networks:
            values = scaled
            for index, (weights, bias) in enumerate(network):
                values = (np.tanh(values) if index else values) @ weights + bias
            total += 1.0 / (1.0 + np.exp(-values))
        return total / len(self.networks)


@cache
def rally_model() -> RallyModel:
    """Load the weights that ship with the engine."""
    text = files(__package__).joinpath(WEIGHTS).read_text(encoding="utf-8")
    return RallyModel.from_json(json.loads(text))


def best_rallies(chances: Array, step_s: float) -> list[FoundRally]:
    """Choose the rallies that together are likeliest, for samples of one cadence."""
    count = len(chances)
    shortest, pause = max(1, round(SHORTEST_S / step_s)), round(PAUSE_S / step_s)
    longest = round(LONGEST_S / step_s)
    play = np.clip(chances[:, 0], 1e-4, 1 - 1e-4)
    gained = (np.log(play / (1 - play)) + READY) * step_s
    inside = np.concatenate([[0.0], np.cumsum(gained)])
    begins, ends = (np.log(np.clip(chances[:, column], UNSURE, 1)) for column in (1, 2))
    best = np.zeros(count + 1)
    source: list[int | None] = [None] * (count + 1)
    opened: list[tuple[float, int]] = []
    for after in range(1, count + 1):
        first = after - 1 - shortest
        if first >= 0:
            value = best[max(0, first - pause)] + begins[first] - inside[first] - COST
            # Of two openings only the later one matters when it is worth more.
            while opened and opened[-1][0] <= value:
                opened.pop()
            opened.append((float(value), first))
            while opened[0][1] < after - 1 - longest:
                opened.pop(0)
        best[after] = best[after - 1]
        if opened:
            value = opened[0][0] + inside[after] + ends[after - 1]
            if value > best[after]:
                best[after], source[after] = value, opened[0][1]
    found: list[FoundRally] = []
    after = count
    while after > 0:
        first = source[after]
        if first is None:
            after -= 1
            continue
        found.append(FoundRally(first, after - 1, float(play[first:after].mean())))
        after = max(0, first - pause)
    return found[::-1]


def find_play(
    times: Array,
    signs: Array,
    balls: Sequence[tuple[float, float] | None],
    model: RallyModel | None = None,
) -> list[FoundRally]:
    """Find the rallies in one unbroken stretch of samples."""
    if not len(times):
        return []
    step = float(np.median(np.diff(times))) if len(times) > 1 else 1.0
    chances = (model or rally_model()).chances(rally_table(times, signs, balls))
    return best_rallies(chances, step)
