"""Fit the weights of `touch_finder` to touches that people marked.

The input is one JSON file: a list of rallies, each with `touches` (marked frames) and `moments`
(pairs of a frame and its signs, as `TouchFinder` computes them). Prints the result on rallies that
were not used for the fit, and then the weights for all of them.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]
SPACING, TOLERANCE, FOLDS = 12, 9, 5


def labels(touches: list[int], moments: list[Any]) -> Array:
    """Mark the moment that is nearest to each touch."""
    result, used = np.zeros(len(moments)), set[int]()
    for touch in touches:
        near = [
            (abs(moment[0] - touch), index)
            for index, moment in enumerate(moments)
            if index not in used and abs(moment[0] - touch) <= SPACING
        ]
        if near:
            index = min(near)[1]
            result[index] = 1
            used.add(index)
    return result


def fit(rallies: list[Any]) -> Array:
    """Logistic regression with a small pull towards zero."""
    kept = [rally for rally in rallies if rally["moments"]]
    signs = np.concatenate([np.array([m[1] for m in rally["moments"]], float) for rally in kept])
    truth = np.concatenate([labels(rally["touches"], rally["moments"]) for rally in kept])
    weights = np.zeros(signs.shape[1])
    pull = np.r_[0.0, np.ones(len(weights) - 1)]
    for _ in range(40):
        chance = 1 / (1 + np.exp(-signs @ weights))
        slope = signs.T @ (chance - truth) + pull * weights
        curve = (signs.T * (chance * (1 - chance))) @ signs + np.diag(pull)
        weights -= np.linalg.solve(curve, slope)
    return weights


def pick(moments: list[Any], weights: Array, threshold: float) -> list[int]:
    """Take the surest moments first, each at a distance from the others."""
    ranked = sorted(
        ((1 / (1 + np.exp(-np.dot(m[1], weights))), m[0]) for m in moments), reverse=True
    )
    chosen: list[int] = []
    for chance, frame in ranked:
        if chance < threshold:
            break
        if all(abs(frame - other) > SPACING for other in chosen):
            chosen.append(frame)
    return chosen


def main() -> None:
    """Report unseen rallies per threshold and the final weights."""
    rallies: list[Any] = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    fold = np.random.default_rng(0).permutation(len(rallies)) % FOLDS
    fitted = [
        fit([r for r, k in zip(rallies, fold, strict=True) if k != part]) for part in range(FOLDS)
    ]
    for threshold in (0.3, 0.38, 0.45, 0.55):
        found = extra = marked = 0
        for rally, part in zip(rallies, fold, strict=True):
            chosen = pick(rally["moments"], fitted[part], threshold)
            free = set(chosen)
            for touch in rally["touches"]:
                near = [(abs(f - touch), f) for f in free if abs(f - touch) <= TOLERANCE]
                if near:
                    free.remove(min(near)[1])
                    found += 1
            extra += len(free)
            marked += len(rally["touches"])
        print(f"{threshold}: found {found}/{marked}, extra {extra}")  # noqa: T201
    print("WEIGHTS =", tuple(np.round(fit(rallies), 3).tolist()))  # noqa: T201


if __name__ == "__main__":
    main()
