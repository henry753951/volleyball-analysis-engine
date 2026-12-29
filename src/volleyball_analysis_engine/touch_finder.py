"""Find the touches of a rally from many weak signs and from the order of a rally.

No single sign is enough: the hands hide the ball at a touch, a hard attack leaves few samples
behind, and the block follows the attack within a few frames. A small model reads the signs around
every frame and says how likely each kind of touch is there. Then the whole rally is read at once:
the best sequence starts with a serve, a block follows an attack, and nothing follows the ball on
the floor.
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

from .touch_signs import TouchSigns

Array = NDArray[np.float64]
KINDS = ("none", "serve", "spike", "block", "other", "floor")
"""``other`` is a reception, a dig or a set; ``floor`` is the ball that lands."""
NONE, SERVE, SPIKE, BLOCK, OTHER, FLOOR = range(len(KINDS))
WEIGHTS = "touch_weights.json"
CLIP = 5.0
MARK_SECONDS = 0.03
"""Spread of a marked moment in the training data; a sure touch fills this much time."""
SPREAD_SECONDS = MARK_SECONDS * 2.5
REACH_SECONDS = 0.06
PEAK_SECONDS = 0.05
LEAST_CHANCE = 0.08
SUREST = 0.985
SPACING_SECONDS = 0.22
CLOSE_SECONDS = {
    (SPIKE, BLOCK): 0.025,
    (SPIKE, FLOOR): 0.1,
    (BLOCK, FLOOR): 0.1,
    (BLOCK, OTHER): 0.12,
    (SPIKE, OTHER): 0.15,
}
"""Least time between two touches where it is shorter than usual."""


@dataclass(frozen=True, slots=True)
class FoundTouch:
    """One touch, what kind it is and how likely."""

    frame_index: int
    kind: str
    confidence: float


@dataclass(frozen=True, slots=True)
class TouchModel:
    """Weights fitted by `scripts/fit_touches.py`."""

    names: tuple[str, ...]
    mean: Array
    scale: Array
    networks: tuple[tuple[tuple[Array, Array], ...], ...]
    order: Array
    """How much more often a kind follows another one than by chance, as a logarithm. The last
    column is the end of the rally, and the row of ``none`` is its start."""
    bias: Array
    order_weight: float

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> TouchModel:
        """Read what the fitting script wrote."""

        def array(values: Sequence[Any]) -> Array:
            return np.asarray(values, dtype=np.float64)

        return cls(
            tuple(data["names"]),
            array(data["mean"]),
            array(data["scale"]),
            tuple(
                tuple((array(layer["weights"]), array(layer["bias"])) for layer in network)
                for network in data["networks"]
            ),
            array(data["order"]),
            array(data["bias"]),
            float(data["order_weight"]),
        )

    def chances(self, signs: Array) -> Array:
        """Chance of every kind at each row, averaged over the networks."""
        scaled = np.clip((signs - self.mean) / self.scale, -CLIP, CLIP)
        total = np.zeros((len(signs), len(KINDS)))
        for network in self.networks:
            values = scaled
            for index, (weights, bias) in enumerate(network):
                values = (np.tanh(values) if index else values) @ weights + bias
            values = np.exp(values - values.max(axis=1, keepdims=True))
            total += values / values.sum(axis=1, keepdims=True)
        return total / len(self.networks)


@cache
def touch_model() -> TouchModel:
    """Load the weights that ship with the engine."""
    text = files(__package__).joinpath(WEIGHTS).read_text(encoding="utf-8")
    return TouchModel.from_json(json.loads(text))


def _candidates(chances: Array, fps: float) -> list[tuple[int, int, float]]:
    """Give the frame, kind and chance of every moment at which some kind is likeliest."""
    count, reach = len(chances), max(1, round(REACH_SECONDS * fps))
    beside = max(1, round(PEAK_SECONDS * fps))
    total = np.concatenate([np.zeros((1, len(KINDS))), np.cumsum(chances, axis=0)])
    frames = np.arange(count)
    inside = total[np.minimum(frames + reach + 1, count)] - total[np.maximum(frames - reach, 0)]
    amount = np.minimum(inside / (SPREAD_SECONDS * fps), SUREST)
    found: list[tuple[int, int, float]] = []
    for kind in range(SERVE, len(KINDS)):
        height = chances[:, kind] + 1e-3 * amount[:, kind]
        found.extend(
            (frame, kind, float(amount[frame, kind]))
            for frame in np.flatnonzero(amount[:, kind] > LEAST_CHANCE).tolist()
            if height[frame] >= height[max(0, frame - beside) : frame + beside + 1].max()
        )
    return sorted(found)


def best_sequence(
    chances: Array, fps: float, *, order: Array, bias: Array, order_weight: float
) -> list[FoundTouch]:
    """Choose the touches that together are likeliest, the ball on the floor left out."""
    moments = _candidates(chances, fps)
    follows = order_weight * order
    best: list[float] = []
    before: list[int] = []
    for frame, kind, chance in moments:
        value, source = follows[NONE, kind], -1
        # A serve opens the rally, so nothing may come before it.
        for index, (earlier, previous, _) in enumerate(moments[: len(best)]):
            if kind == SERVE or previous == FLOOR:
                continue
            spacing = CLOSE_SECONDS.get((previous, kind), SPACING_SECONDS)
            joined = best[index] + follows[previous, kind]
            if (frame - earlier) / fps >= spacing and joined > value:
                value, source = joined, index
        best.append(value + float(np.log(chance / (1 - chance))) - bias[kind])
        before.append(source)
    ends = [value + follows[item[1], -1] / 2 for value, item in zip(best, moments, strict=True)]
    if not ends or max(ends) < 0:
        return []
    chosen: list[FoundTouch] = []
    index = int(np.argmax(ends))
    while index >= 0:
        frame, kind, chance = moments[index]
        if kind != FLOOR:
            chosen.append(FoundTouch(frame, KINDS[kind], chance))
        index = before[index]
    return chosen[::-1]


SAYS = {
    "serve": {"serve", "serving"},
    "spike": {"spike", "spiking"},
    "block": {"block", "blocking"},
    "other": {"receive", "set", "digging", "setting"},
}
"""What the perception model calls the ball and the player at each kind of touch."""
DOUBTFUL = 0.4


def in_doubt(kind: str, confidence: float | None, said: set[str]) -> bool:
    """Tell whether a person should look at a touch.

    The perception model names every player and the ball by itself. On matches that this model was
    not fitted on, 96 % of the touches were right when both agreed and this one was sure, and 50 to
    80 % when it was not sure or the other said something else.
    """
    return (confidence or 0.0) < DOUBTFUL or not SAYS.get(kind, set[str]()) & said


def find_touches(
    signs: TouchSigns,
    *,
    first: int = 0,
    last: int | None = None,
    model: TouchModel | None = None,
) -> list[FoundTouch]:
    """Find the touches between two frames of a clip."""
    model = model or touch_model()
    table = signs.table()
    if tuple(signs.names) != model.names:
        message = "the touch weights were fitted on other signs; run scripts/fit_touches.py"
        raise ValueError(message)
    found = best_sequence(
        model.chances(table)[first : None if last is None else last + 1],
        signs.fps,
        order=model.order,
        bias=model.bias,
        order_weight=model.order_weight,
    )
    return [FoundTouch(item.frame_index + first, item.kind, item.confidence) for item in found]
