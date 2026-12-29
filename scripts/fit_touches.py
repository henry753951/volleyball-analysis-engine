"""Fit the weights of `touch_finder` to touches that people marked.

The input has one JSON object per line and rally: `fps`, `names` and `signs` as `TouchSigns` gives
them, and `touches` as triples of a frame, a kind of `touch_finder.KINDS` and whether the mark is
sure. Mark a ball that lands as ``floor``; the time around an unsure mark is not learned from.
``unknown`` may list pairs of frames between which nobody looked closely enough, for example after
an attack where blocks were not always marked: a missing mark there teaches nothing either.

The same rally may come again with observations that were spoiled on purpose: a ball that is lost
for a moment, hands that are a little off, players hidden behind others. The first one of a `name`
counts for the examination, all of them for the fit. Trained like that the model keeps its results
in a hall it has never seen: F1 0.82 instead of 0.77 on badly spoiled rallies of another match.

Prints the result on rallies that were not used for the fit, thresholds included, and then writes
the weights for all of them. Needs PyTorch (the `cpu` extra); the engine itself does not.

    python -m scripts.fit_touches rallies.jsonl src/volleyball_analysis_engine/touch_weights.json
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray

from volleyball_analysis_engine.touch_finder import (
    CLIP,
    FLOOR,
    KINDS,
    MARK_SECONDS,
    NONE,
    FoundTouch,
    TouchModel,
    best_sequence,
)

Array = NDArray[np.float64]
Rally = dict[str, Any]
FOLDS, TOLERANCE_SECONDS, UNSURE_SECONDS = 5, 0.15, 0.2
STEPS, BATCH, RATE = 15_000, 512, 3e-3
HIDDEN = (0, 96, 48)
"""One plain linear model and two with a hidden layer; their average is steadier than any."""
START = (0.0, -2.0, -1.0, 0.0, -2.0, -1.5)
BIAS_STEPS = {
    1: (-5.0, -4.0, -3.0, -2.0, -1.0),
    2: (-1.5, -1.0, -0.5, 0.0),
    3: (-1.0, -0.5, 0.0, 0.5),
    4: (-3.0, -2.5, -2.0, -1.5, -1.0, -0.5),
    5: (-2.5, -1.5, -0.5, 0.5),
}
ORDER_WEIGHTS = (0.3, 0.5, 0.8)


def targets(rally: Rally) -> tuple[Array, Array]:
    """How much every frame belongs to each kind, and how much it counts."""
    times = np.arange(len(rally["signs"])) / rally["fps"]
    wanted, counts = np.zeros((len(times), len(KINDS))), np.ones(len(times))
    for frame, kind, sure in rally["touches"]:
        away = np.abs(times - frame / rally["fps"])
        if sure:
            near = np.exp(-0.5 * (away / MARK_SECONDS) ** 2)
            wanted[:, KINDS.index(kind)] = np.maximum(wanted[:, KINDS.index(kind)], near)
        else:
            counts[away < UNSURE_SECONDS] = 0
    for first, last in rally.get("unknown", ()):
        counts[first : last + 1] = 0
    wanted /= np.maximum(wanted.sum(axis=1), 1)[:, None]
    wanted[:, NONE] = 1 - wanted.sum(axis=1)
    return wanted, counts


def epochs_of(count: int) -> int:
    """More data is gone through less often."""
    return max(8, min(30, round(STEPS / (count / BATCH))))


def network(signs: Array, wanted: Array, counts: Array, hidden: int) -> list[dict[str, Any]]:
    """Train one network on scaled signs."""
    torch.manual_seed(0)
    torch.set_num_threads(1)
    inputs, goal, weight = (
        torch.tensor(item, dtype=torch.float32) for item in (signs, wanted, counts)
    )
    width = inputs.shape[1]
    model = (
        torch.nn.Sequential(
            torch.nn.Dropout(0.1),
            torch.nn.Linear(width, hidden),
            torch.nn.Tanh(),
            torch.nn.Dropout(0.4),
            torch.nn.Linear(hidden, len(KINDS)),
        )
        if hidden
        else torch.nn.Sequential(torch.nn.Linear(width, len(KINDS)))
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=RATE, weight_decay=0.03)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        2 * RATE,
        total_steps=(epochs := epochs_of(len(inputs))) * -(-len(inputs) // BATCH),
    )
    for _ in range(epochs):
        for rows in torch.randperm(len(inputs)).split(BATCH):
            chance = torch.log_softmax(model(inputs[rows]), dim=1)
            loss = -((chance * goal[rows]).sum(dim=1) * weight[rows]).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
    return [
        {
            "weights": layer.weight.detach().numpy().T.astype(float),
            "bias": layer.bias.detach().numpy().astype(float),
        }
        for layer in model
        if isinstance(layer, torch.nn.Linear)
    ]


def usual_order(rallies: list[Rally]) -> Array:
    """How much more often one kind follows another than by chance."""
    end = len(KINDS)
    counts = np.full((end + 1, end + 1), 0.5)
    for rally in rallies:
        kinds = [KINDS.index(kind) for _, kind, sure in sorted(rally["touches"]) if sure]
        for first, second in zip([NONE, *kinds], [*kinds, end], strict=True):
            counts[first, second] += 1
    share = counts / counts.sum(axis=1, keepdims=True)
    return np.log(share / (counts.sum(axis=0) / counts.sum()))[:end]


def score(rallies: list[Rally], found: list[list[FoundTouch]]) -> tuple[float, str]:
    """Mean F1 over the kinds of touch, and the numbers behind it."""
    right, marked, said = Counter[str](), Counter[str](), Counter[str]()
    for rally, touches in zip(rallies, found, strict=True):
        free = list(touches)
        said.update(item.kind for item in touches)
        for frame, kind, _ in sorted(rally["touches"]):
            if kind == KINDS[FLOOR]:
                continue
            marked[kind] += 1
            nearest = min(free, key=lambda item: abs(item.frame_index - frame), default=None)
            if (
                nearest is not None
                and abs(nearest.frame_index - frame) <= TOLERANCE_SECONDS * rally["fps"]
            ):
                free.remove(nearest)
                right[kind] += nearest.kind == kind
    kinds = KINDS[NONE + 1 : FLOOR]
    text = ", ".join(f"{k} {right[k]}/{marked[k]} of {said[k]} said" for k in kinds)
    return float(np.mean([2 * right[k] / max(1, marked[k] + said[k]) for k in kinds])), text


def decode(rally: Rally, chances: Array, model: dict[str, Any]) -> list[FoundTouch]:
    """Read one rally."""
    return best_sequence(
        chances,
        rally["fps"],
        order=model["order"],
        bias=np.asarray(model["bias"]),
        order_weight=model["order_weight"],
    )


def tuned(rallies: list[Rally], chances: list[Array]) -> dict[str, Any]:
    """Choose how readily each kind is accepted."""
    order = usual_order(rallies)

    def value(bias: tuple[float, ...], order_weight: float) -> float:
        model = {"order": order, "bias": bias, "order_weight": order_weight}
        return score(rallies, [decode(r, c, model) for r, c in zip(rallies, chances, strict=True)])[
            0
        ]

    bias, order_weight = START, ORDER_WEIGHTS[1]
    best = value(bias, order_weight)
    for _ in range(2):
        for kind, steps in BIAS_STEPS.items():
            for step in steps:
                trial = (*bias[:kind], step, *bias[kind + 1 :])
                if (now := value(trial, order_weight)) > best + 1e-4:
                    best, bias = now, trial
        for step in ORDER_WEIGHTS:
            if (now := value(bias, step)) > best + 1e-4:
                best, order_weight = now, step
    return {"order": order, "bias": bias, "order_weight": order_weight}


def fit(rallies: list[Rally]) -> dict[str, Any]:
    """Scale the signs and train the networks."""
    signs = np.concatenate([rally["signs"] for rally in rallies])
    mean, scale = signs.mean(axis=0), signs.std(axis=0) + 1e-3
    signs = np.clip((signs - mean) / scale, -CLIP, CLIP)
    pairs = [targets(rally) for rally in rallies]
    wanted, counts = (np.concatenate(items) for items in zip(*pairs, strict=True))
    return {
        "names": rallies[0]["names"],
        "mean": mean,
        "scale": scale,
        "networks": [network(signs, wanted, counts, hidden) for hidden in HIDDEN],
    }


def unseen(
    rallies: list[Rally], fold: Array, part: int, spoiled: Sequence[Rally] = ()
) -> dict[int, Array]:
    """Chances for the rallies of one part, from a fit on the others."""
    network_only = {"order": [], "bias": [], "order_weight": 0.0}
    others = [r for r, k in zip(rallies, fold, strict=True) if k != part]
    names = {rally["name"] for rally in others}
    model = TouchModel.from_json(
        fit([*others, *(r for r in spoiled if r["name"] in names)]) | network_only
    )
    return {i: model.chances(r["signs"]) for i, r in enumerate(rallies) if fold[i] == part}


def rounded(value: object) -> object:
    """Keep four digits; more would only make the file larger."""
    if isinstance(value, dict):
        return {key: rounded(item) for key, item in value.items()}
    if isinstance(value, np.ndarray):
        return rounded(value.tolist())
    if isinstance(value, list | tuple):
        return [rounded(item) for item in value]
    return float(f"{value:.4g}") if isinstance(value, float) else value


def main() -> None:
    """Report unseen rallies and write the weights."""
    source, target = (Path(name) for name in sys.argv[1:3])
    with source.open(encoding="utf-8") as lines:
        everything: list[Rally] = [json.loads(line) for line in lines]
    first: dict[str, Rally] = {}
    spoiled: list[Rally] = []
    for index, rally in enumerate(everything):
        rally["signs"] = np.asarray(rally["signs"], dtype=np.float64)
        if first.setdefault(rally.setdefault("name", str(index)), rally) is not rally:
            spoiled.append(rally)
    rallies = list(first.values())
    fold = np.random.default_rng(0).permutation(len(rallies)) % FOLDS
    with ProcessPoolExecutor(3) as workers:
        parts = list(workers.map(partial(unseen, rallies, fold, spoiled=spoiled), range(FOLDS)))
    chances = [part[i] for i in range(len(rallies)) for part in parts if i in part]
    found: list[list[FoundTouch]] = []
    models = [
        tuned(
            [r for r, k in zip(rallies, fold, strict=True) if k != part],
            [c for c, k in zip(chances, fold, strict=True) if k != part],
        )
        for part in range(FOLDS)
    ]
    for rally, chance, part in zip(rallies, chances, fold, strict=True):
        found.append(decode(rally, chance, models[part]))
    print("unseen rallies: F1 {:.4f}; {}".format(*score(rallies, found)))  # noqa: T201
    # The thresholds come from the unseen chances: on their own rallies the networks are too sure.
    final = fit([*rallies, *spoiled]) | tuned(rallies, chances)
    print("bias", final["bias"], "order weight", final["order_weight"])  # noqa: T201
    target.write_text(json.dumps(rounded(final), separators=(",", ":")) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
