"""Keep the ball of the match and drop the other balls of the hall.

When the ball is hidden or leaves the picture, the model may jump to a ball beside the court. The
sightings are cut wherever the ball would have to be faster than any ball is. Of the pieces, the
chain is kept that shows the ball most and never has to jump.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import pairwise

import numpy as np

STEP, SLACK = 0.045, 0.06
"""Shares of the picture's width: how far a ball gets in a frame, and what else may add to it."""
FARTHEST = 0.45
"""However long it was hidden: a ball seen farther away is another one."""
JOINS_FRAMES = 3


def match_ball(
    balls: Mapping[int, tuple[float, float]],
    weights: Mapping[int, float] | None = None,
    *,
    size: float,
    cuts: Sequence[int] = (),
) -> dict[int, tuple[float, float]]:
    """Return the sightings that belong to one ball; at a cut of the film it may be anywhere."""
    kept: dict[int, tuple[float, float]] = {}
    for start, stop in pairwise([-1, *sorted(cuts), max(balls, default=0) + 1]):
        shot = {frame: place for frame, place in balls.items() if start <= frame < stop}
        kept.update(_one_shot(shot, weights, size))
    return kept


def _one_shot(
    balls: Mapping[int, tuple[float, float]], weights: Mapping[int, float] | None, size: float
) -> dict[int, tuple[float, float]]:
    frames = sorted(frame for frame, place in balls.items() if np.isfinite(place).all())
    if not frames:
        return {}

    def reachable(before: int, after: int) -> bool:
        way = float(np.hypot(*np.subtract(balls[after], balls[before])))
        return way <= min(STEP * (after - before) + SLACK, FARTHEST) * size

    pieces: list[list[int]] = [[frames[0]]]
    for frame in frames[1:]:
        last = pieces[-1][-1]
        if frame - last <= JOINS_FRAMES and reachable(last, frame):
            pieces[-1].append(frame)
        else:
            pieces.append([frame])
    worth = [
        sum(1.0 if weights is None else weights.get(frame, 1.0) for frame in piece)
        for piece in pieces
    ]
    best, before = list(worth), [-1] * len(pieces)
    for index, piece in enumerate(pieces):
        for earlier in range(index):
            value = best[earlier] + worth[index]
            if value > best[index] and reachable(pieces[earlier][-1], piece[0]):
                best[index], before[index] = value, earlier
    chain: dict[int, tuple[float, float]] = {}
    at = int(np.argmax(best))
    while at >= 0:
        chain.update({frame: balls[frame] for frame in pieces[at]})
        at = before[at]
    return dict(sorted(chain.items()))
