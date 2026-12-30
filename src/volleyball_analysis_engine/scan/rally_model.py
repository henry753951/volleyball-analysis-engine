"""A small network that reads what the samples of a scan show as one sequence.

For every sample it says how likely the ball is in play, that somebody serves just now, that the
rally just ended, and whether the left side is the one that serves. It looks back 25 seconds, so it
knows how players get ready, and less than three seconds ahead, so a live match does not wait.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
from importlib.resources import files
from io import BytesIO
from typing import cast

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor, nn
from torch.nn import functional

from .rally_signs import NAMES, SIDE_NAMES

Array = NDArray[np.float64]
WEIGHTS = "rally_weights.npz"
CLIP = 5.0
CHANNELS, OUTPUTS, KERNEL = 48, 4, 5
LAYERS = ((1, 2), (2, 2), (4, 2), (8, 0), (16, 0))
"""How far apart the samples are that a layer compares, and how many of them lie ahead."""
BALL = len(NAMES)
SIDES = BALL + 5
INPUTS = SIDES + 2 * len(SIDE_NAMES)


class _Layer(nn.Module):
    def __init__(self, distance: int, ahead: int, dropout: float) -> None:
        super().__init__()
        self.around = ((KERNEL - 1 - ahead) * distance, ahead * distance)
        self.norm = nn.GroupNorm(1, CHANNELS)
        self.compare = nn.Conv1d(CHANNELS, CHANNELS, KERNEL, dilation=distance)
        self.mix = nn.Conv1d(CHANNELS, CHANNELS, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, values: Tensor) -> Tensor:
        """Add what the samples around say to every sample."""
        around = functional.pad(self.norm(values), self.around)
        return values + self.dropout(self.mix(functional.gelu(self.compare(around))))


class RallyNetwork(nn.Module):
    """Channels first: (films, inputs, samples) in, (films, outputs, samples) out."""

    def __init__(self, dropout: float = 0.0) -> None:
        """Build the layers; `scripts/fit_rallies.py` fits them with dropout."""
        super().__init__()
        self.first = nn.Sequential(nn.Dropout(dropout / 2), nn.Conv1d(INPUTS, CHANNELS, 1))
        self.layers = nn.Sequential(*[_Layer(*layer, dropout) for layer in LAYERS])
        self.last = nn.Conv1d(CHANNELS, OUTPUTS, 1)

    def forward(self, values: Tensor) -> Tensor:
        """Return log odds."""
        return self.last(functional.gelu(self.layers(self.first(values))))


@dataclass(frozen=True, slots=True)
class Reading:
    """What the network says about every sample of one stretch."""

    chances: Array
    """Play, serve and end."""
    left_serves: Array
    """Log odds that the left side serves; they mean something around a serve only."""


@dataclass(frozen=True, slots=True)
class RallyModel:
    """Several networks that were fitted from different starts; their mean counts."""

    mean: Array
    scale: Array
    networks: tuple[RallyNetwork, ...]

    def read(self, inputs: Array) -> Reading:
        """Read one unbroken stretch."""
        scaled = np.clip((inputs - self.mean) / self.scale, -CLIP, CLIP).T
        values = torch.from_numpy(scaled.astype(np.float32))[None]
        with torch.inference_mode():
            odds = torch.stack([network(values)[0] for network in self.networks]).mean(0)
        said = cast("Array", odds.numpy().T.astype(np.float64))
        return Reading(1.0 / (1.0 + np.exp(-said[:, :3])), said[:, 3])


def pack(mean: Array, scale: Array, networks: Sequence[RallyNetwork]) -> bytes:
    """Write a model the way `rally_model` reads it."""
    kept = {
        f"{index}.{name}": values.numpy().astype(np.float16)
        for index, network in enumerate(networks)
        for name, values in network.state_dict().items()
    }
    file = BytesIO()
    np.savez_compressed(file, mean=mean, scale=scale, **kept)
    return file.getvalue()


def unpack(data: bytes) -> RallyModel:
    """Read what `pack` wrote."""
    with np.load(BytesIO(data)) as kept:
        if kept["mean"].shape != (INPUTS,):
            message = "the rally weights were fitted on other signs; run scripts/fit_rallies.py"
            raise ValueError(message)
        count = 1 + max(int(name.split(".")[0]) for name in kept.files if name[0].isdigit())
        networks: list[RallyNetwork] = []
        for index in range(count):
            network, start = RallyNetwork(), f"{index}."
            network.load_state_dict(
                {
                    name.removeprefix(start): torch.from_numpy(kept[name].astype(np.float32))
                    for name in kept.files
                    if name.startswith(start)
                }
            )
            networks.append(network.eval())
        return RallyModel(kept["mean"], kept["scale"], tuple(networks))


@cache
def rally_model() -> RallyModel:
    """Load the weights that ship with the engine."""
    return unpack(files(__package__).joinpath(WEIGHTS).read_bytes())
