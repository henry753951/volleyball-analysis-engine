"""Fit the weights of `rally_finder` to rallies that people marked in whole films.

The input has one JSON object per line and film: `times`, `signs` (from `sample_signs`), `balls`
(from `ball_place`) and `rallies` as pairs of seconds, from the serve to the dead ball. Needs
PyTorch (the `cpu` extra); the engine itself does not.

    python -m scripts.fit_rallies films.jsonl src/volleyball_analysis_engine/scan/rally_weights.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray

from volleyball_analysis_engine.scan.rally_finder import CLIP
from volleyball_analysis_engine.scan.rally_signs import NAMES, rally_table

Array = NDArray[np.float64]
SERVE_S, END_S = 0.45, 0.6
"""Spread of a marked moment."""
EPOCHS, BATCH, RATE = 25, 512, 3e-3
NETWORKS = ((32, 0), (32, 1), (0, 0))
"""Hidden units and seed: two small networks and a plain linear one, averaged."""


def targets(times: Array, rallies: list[list[float]]) -> tuple[Array, Array]:
    """Play, serve and end at every sample, and how much its state of play counts."""
    wanted, counts = np.zeros((len(times), 3)), np.ones(len(times))
    for first, last in rallies:
        wanted[(times >= first) & (times <= last), 0] = 1
        for column, at, spread in ((1, first, SERVE_S), (2, last, END_S)):
            near = np.exp(-0.5 * ((times - at) / spread) ** 2)
            wanted[:, column] = np.maximum(wanted[:, column], near)
        counts[(np.abs(times - first) < 0.3) | (np.abs(times - last) < 0.5)] = 0.3  # noqa: PLR2004
    return wanted, counts


def network(
    table: Array, wanted: Array, counts: Array, hidden: int, seed: int
) -> list[dict[str, Any]]:
    """Train one network on scaled signs."""
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    inputs, goal, weight = (
        torch.tensor(item, dtype=torch.float32) for item in (table, wanted, counts)
    )
    width = inputs.shape[1]
    model = (
        torch.nn.Sequential(
            torch.nn.Dropout(0.1),
            torch.nn.Linear(width, hidden),
            torch.nn.Tanh(),
            torch.nn.Dropout(0.3),
            torch.nn.Linear(hidden, 3),
        )
        if hidden
        else torch.nn.Sequential(torch.nn.Linear(width, 3))
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=RATE, weight_decay=0.02)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, 2 * RATE, total_steps=EPOCHS * (len(inputs) // BATCH + 1) + 1
    )
    loss_of = torch.nn.BCEWithLogitsLoss(reduction="none")
    for _ in range(EPOCHS):
        for rows in torch.randperm(len(inputs)).split(BATCH):
            losses = loss_of(model(inputs[rows]), goal[rows])
            loss = (losses[:, 0] * weight[rows]).mean() + 1.5 * losses[:, 1:].mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
    return [
        {
            "weights": layer.weight.detach().numpy().T.round(4).tolist(),
            "bias": layer.bias.detach().numpy().round(4).tolist(),
        }
        for layer in model
        if isinstance(layer, torch.nn.Linear)
    ]


def fit(films: list[dict[str, Any]]) -> dict[str, Any]:
    """Fit all networks on all films."""
    tables, wanted, counts = [], [], []
    for film in films:
        times = np.asarray(film["times"])
        balls = [None if ball is None else (ball[0], ball[1]) for ball in film["balls"]]
        tables.append(rally_table(times, np.asarray(film["signs"]), balls))
        goal, count = targets(times, film["rallies"])
        wanted.append(goal)
        counts.append(count)
    table = np.concatenate(tables)
    mean, scale = table.mean(axis=0).round(5), (table.std(axis=0) + 0.05).round(5)
    scaled = np.clip((table - mean) / scale, -CLIP, CLIP)
    return {
        "names": list(NAMES),
        "mean": mean.tolist(),
        "scale": scale.tolist(),
        "networks": [
            network(scaled, np.concatenate(wanted), np.concatenate(counts), hidden, seed)
            for hidden, seed in NETWORKS
        ],
    }


def main() -> None:
    """Read the films, fit and write."""
    source, target = map(Path, sys.argv[1:3])
    with source.open(encoding="utf-8") as lines:
        films = [json.loads(line) for line in lines]
    target.write_text(json.dumps(fit(films), separators=(",", ":")) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
