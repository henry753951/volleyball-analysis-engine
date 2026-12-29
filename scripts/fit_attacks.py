"""Fit the weights of `attack_reader` to touches that people typed.

The input is one JSON file: a list of rallies as `attack_signs` gives them, each with `attacks`,
one true or false for every touch. Prints the result on rallies that were not used for the fit and
then the weights for all of them.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from volleyball_analysis_engine.touches.attacks import with_neighbours

Array = NDArray[np.float64]
FOLDS, INNER = 8, 6


def fit(rows: list[Array], truth: list[Array]) -> Array:
    """Logistic regression with a small pull towards zero."""
    signs, answer = np.concatenate(rows), np.concatenate(truth)
    weights = np.zeros(signs.shape[1])
    pull = np.r_[0.0, np.ones(len(weights) - 1)]
    for _ in range(40):
        chance = 1 / (1 + np.exp(-np.clip(signs @ weights, -30, 30)))
        curve = (signs.T * (chance * (1 - chance))) @ signs + np.diag(pull + 1e-6)
        weights -= np.linalg.solve(curve, signs.T @ (chance - answer) + pull * weights)
    return weights


def two_steps(rallies: list[Any]) -> tuple[Array, Array]:
    """Weights alone and with neighbours; the second step learns from guesses on unseen rallies."""
    rows = [np.array(rally["signs"], float) for rally in rallies]
    truth = [np.array(rally["attacks"], float) for rally in rallies]
    part = np.random.default_rng(1).permutation(len(rallies)) % INNER
    guess: dict[int, Array] = {}
    for held in range(INNER):
        kept = [i for i in range(len(rallies)) if part[i] != held]
        weights = fit([rows[i] for i in kept], [truth[i] for i in kept])
        for i in np.flatnonzero(part == held):
            guess[int(i)] = 1 / (1 + np.exp(-rows[i] @ weights))
    wide = [
        with_neighbours(rows[i], guess[i], rally["anchors"], rally["fps"])
        for i, rally in enumerate(rallies)
    ]
    return fit(rows, truth), fit(wide, truth)


def main() -> None:
    """Report unseen rallies and print the weights."""
    rallies: list[Any] = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    part = np.random.default_rng(0).permutation(len(rallies)) % FOLDS
    found = false = attacks = 0
    for held in range(FOLDS):
        first, second = two_steps([r for r, k in zip(rallies, part, strict=True) if k != held])
        for rally in (r for r, k in zip(rallies, part, strict=True) if k == held):
            rows = np.array(rally["signs"], float)
            alone = 1 / (1 + np.exp(-rows @ first))
            wide = with_neighbours(rows, alone, rally["anchors"], rally["fps"])
            said, truth = wide @ second > 0, np.array(rally["attacks"], bool)
            found += int((said & truth).sum())
            false += int((said & ~truth).sum())
            attacks += int(truth.sum())
    print(f"unseen rallies: {found} of {attacks} attacks found, {false} wrong")  # noqa: T201
    for name, weights in zip(("FIRST", "SECOND"), two_steps(rallies), strict=True):
        print(f"{name} =", tuple(np.round(weights, 3).tolist()))  # noqa: T201


if __name__ == "__main__":
    main()
