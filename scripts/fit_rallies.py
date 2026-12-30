"""Fit the weights of `scan/rally_model.py` to the rallies of whole films.

Every film is one .npz: `times` and `inputs` (from `rally_inputs`), `rallies` as pairs of seconds
from the serve to the dead ball, `servers` as rows of (second of the serve, 1 when the left side
serves) and `unsure` as pairs of seconds of which nobody knows whether they are play. Who served
does not have to be marked: it is who won the point before, so a scoreboard in the film tells it.

    python -m scripts.fit_rallies film.npz... src/volleyball_analysis_engine/scan/rally_weights.npz
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor, nn

from volleyball_analysis_engine.scan.rally_model import (
    BALL,
    CLIP,
    INPUTS,
    SIDES,
    RallyNetwork,
    pack,
)
from volleyball_analysis_engine.scan.rally_signs import SIDE_NAMES

Array = NDArray[np.float64]
SERVE_S, END_S = 0.45, 0.6
"""Spread of a marked moment."""
USUAL_S = 9.0
"""Every rally counts about the same, however long it is: an ace is over in two seconds."""
SERVER_BEFORE_S, SERVER_AFTER_S = 2.5, 1.0
PASSES, SAMPLES, FILMS_AT_ONCE, RATE = 30, 300, 24, 2e-3
SETTLING = 60
"""The first samples of a piece do not see what was before them."""
SEEDS = (0, 1, 2)
THREADS = 4
"""More only wait for each other in a network this small."""
DROPOUT = 0.25
LEFT = slice(SIDES, SIDES + len(SIDE_NAMES))
RIGHT = slice(SIDES + len(SIDE_NAMES), INPUTS)


@dataclass(frozen=True, slots=True)
class Film:
    """What the network sees and what it should say, one row for each sample."""

    inputs: Array
    wanted: Array
    """Play, serve, end and whether the left side serves."""
    counts: Array
    """How much play, the moments and the server count here."""


def read(path: Path) -> Film:
    """Turn marked seconds into what is wanted at every sample."""
    with np.load(path) as film:
        times, inputs = film["times"], film["inputs"]
        wanted, counts = np.zeros((len(times), 4)), np.ones((len(times), 3))
        counts[:, 2] = 0
        for first, last in film["rallies"]:
            during = (times >= first) & (times <= last)
            wanted[during, 0] = 1
            for column, at, spread in ((1, first, SERVE_S), (2, last, END_S)):
                near = np.exp(-0.5 * ((times - at) / spread) ** 2)
                wanted[:, column] = np.maximum(wanted[:, column], near)
            counts[(np.abs(times - first) < 0.3) | (np.abs(times - last) < 0.5), 0] = 0.3  # noqa: PLR2004
            counts[during, 0] *= np.clip(USUAL_S / (last - first + 0.5), 0.7, 4)
        for serve, left in film["servers"]:
            around = (times >= serve - SERVER_BEFORE_S) & (times <= serve + SERVER_AFTER_S)
            wanted[around, 3], counts[around, 2] = left, 1
        for first, last in film["unsure"]:
            counts[(times >= first) & (times <= last)] = 0
    return Film(inputs, wanted, counts)


def scales(films: list[Film]) -> tuple[Array, Array]:
    """Mean and spread of the inputs; the two sides share theirs, so a mirrored film is a film."""
    every = np.concatenate([film.inputs for film in films])
    mean, spread = every.mean(0), every.std(0) + 0.05
    for values in (mean, spread):
        values[LEFT] = values[RIGHT] = (values[LEFT] + values[RIGHT]) / 2
    mean[[BALL, BALL + 2]] = 0
    return mean, spread


def mirrored(inputs: Tensor) -> Tensor:
    """Swap left and right."""
    swapped = inputs.clone()
    swapped[:, LEFT], swapped[:, RIGHT] = inputs[:, RIGHT], inputs[:, LEFT]
    swapped[:, [BALL, BALL + 2]] *= -1
    return swapped


def fit(films: list[Film], mean: Array, spread: Array, seed: int) -> RallyNetwork:
    """Fit one network on pieces of a minute, of every film as many."""
    torch.manual_seed(seed)
    chance = np.random.default_rng(seed)

    def channels_first(values: Array) -> Tensor:
        return torch.from_numpy(values.T.astype(np.float32))

    seen = [channels_first(np.clip((film.inputs - mean) / spread, -CLIP, CLIP)) for film in films]
    goals = [channels_first(np.column_stack([film.wanted, film.counts])) for film in films]
    network = RallyNetwork(DROPOUT).train()
    steps = PASSES * sum(len(film.inputs) for film in films) // (SAMPLES * FILMS_AT_ONCE)
    optimizer = torch.optim.AdamW(network.parameters(), RATE, weight_decay=0.03)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 2 * RATE, total_steps=steps)
    loss_of = nn.BCEWithLogitsLoss(reduction="none")
    for _ in range(steps):
        pieces: list[tuple[Tensor, Tensor]] = []
        for index in chance.integers(0, len(films), FILMS_AT_ONCE):
            first = int(chance.integers(0, seen[index].shape[1] - SAMPLES))
            piece = slice(first, first + SAMPLES)
            pieces.append((seen[index][:, piece], goals[index][:, piece]))
        inputs, goal = (torch.stack(items).clone() for items in zip(*pieces, strict=True))
        turned = torch.rand(len(inputs)) < 0.5  # noqa: PLR2004
        inputs[turned] = mirrored(inputs[turned])
        goal[turned, 3] = 1 - goal[turned, 3]
        wanted, counts = goal[:, :4], goal[:, 4:]
        counts[:, :, :SETTLING] *= 0.2
        losses = loss_of(network(inputs), wanted)
        server = (losses[:, 3] * counts[:, 2]).sum() / (counts[:, 2].sum() + 1)
        moments = (losses[:, 1:3] * counts[:, 1:2]).mean()
        loss = (losses[:, 0] * counts[:, 0]).mean() + 1.5 * moments + 0.15 * server
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(network.parameters(), 1.0)
        optimizer.step()
        schedule.step()
    return network.eval()


def main() -> None:
    """Read the films, fit and write."""
    *sources, target = map(Path, sys.argv[1:])
    torch.set_num_threads(THREADS)
    films = [read(source) for source in sources]
    mean, spread = scales(films)
    target.write_bytes(pack(mean, spread, [fit(films, mean, spread, seed) for seed in SEEDS]))


if __name__ == "__main__":
    main()
