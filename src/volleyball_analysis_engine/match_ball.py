"""Keep the ball of the match and drop the other balls of the hall.

When the ball is hidden or leaves the picture, the model may jump to a ball beside the court. The
sightings are cut wherever the ball does not move on smoothly. Of the pieces, the chain is kept that
shows the ball most; every jump in it costs, so that it does not change from one ball to another and
back only to be seen more often.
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
LEFT_OUT = 3
"""A broadcast may leave pictures out just when the ball is hit: it then goes this much farther."""
SMOOTH_STEP, SMOOTH_SLACK = 0.03, 0.02
JUMP_COST = 20.0
"""Sightings that a jump over the whole width of the picture has to be worth."""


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

    def way(before: int, after: int) -> float:
        return float(np.hypot(*np.subtract(balls[after], balls[before]))) / size

    pieces: list[list[int]] = [[frames[0]]]
    for frame in frames[1:]:
        last = pieces[-1][-1]
        passed = frame - last
        if passed <= JOINS_FRAMES and way(last, frame) <= SMOOTH_STEP * passed + SMOOTH_SLACK:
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
            last = pieces[earlier][-1]
            jump = way(last, piece[0])
            if jump > min(STEP * (piece[0] - last + LEFT_OUT) + SLACK, FARTHEST):
                continue
            value = best[earlier] + worth[index] - JUMP_COST * jump
            if value > best[index]:
                best[index], before[index] = value, earlier
    chain: dict[int, tuple[float, float]] = {}
    at = int(np.argmax(best))
    while at >= 0:
        chain.update({frame: balls[frame] for frame in pieces[at]})
        at = before[at]
    return dict(sorted(chain.items()))
