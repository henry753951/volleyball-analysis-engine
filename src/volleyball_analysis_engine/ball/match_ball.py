"""Keep the ball of the match and drop the other balls of the hall.

When the ball is hidden or leaves the picture, the model may jump to a ball beside the court. The
sightings are cut wherever the ball does not move on smoothly. Of the pieces, the chain is kept that
shows the ball most; every jump in it costs, so that it does not change from one ball to another and
back only to be seen more often.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from itertools import pairwise
from math import dist, inf

import numpy as np

from volleyball_analysis_engine.perception.result import InferenceResult
from volleyball_analysis_engine.records import MIN_BALL_CONFIDENCE
from volleyball_analysis_engine.touches.hitter import hand_distance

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
SAME_BALL = 0.1
"""Share of the width of the picture: two sightings this close in a few frames are one ball."""
AT_MARK_FRAMES = 3


def keep_match_ball(seen: InferenceResult, marked: Iterable[int] = ()) -> InferenceResult:
    """Forget the other balls of the hall before anything is concluded from them.

    Where a person marked a touch the ball at a hand at that moment is the ball of the match.
    """
    width, height = seen.frame_width, seen.frame_height
    places = {
        frame: (ball.frame_pos[0] * width, ball.frame_pos[1] * height)
        for frame, ball in seen.balls.items()
        if ball.confidence is None or ball.confidence >= MIN_BALL_CONFIDENCE
    }
    weights = {frame: ball.confidence or 0.5 for frame, ball in seen.balls.items()}
    cuts = [start for start in seen.metadata.get("shot_starts", ()) if start > 0]
    kept = set(match_ball(places, weights, size=width, cuts=cuts))
    for mark in marked:
        around = range(mark - AT_MARK_FRAMES, mark + AT_MARK_FRAMES + 1)
        beside = [frame for frame in around if frame in places]
        touched = min(beside, key=lambda frame: abs(frame - mark), default=None)
        if touched is None or touched in kept:
            continue
        here = places[touched]
        others = kept.intersection(beside)
        same = {frame for frame in beside if dist(places[frame], here) <= SAME_BALL * width}
        # Two balls are seen: the one that is touched is at a hand.
        if _from_hand(seen, same) < _from_hand(seen, others):
            kept = kept - others | same
    return replace(seen, balls={frame: seen.balls[frame] for frame in sorted(kept)})


def _from_hand(seen: InferenceResult, frames: Iterable[int]) -> float:
    """Return how close the ball comes to a hand of anybody in these frames."""
    ratio = seen.frame_width / seen.frame_height
    reaches = [
        found[0]
        for frame in frames
        for pose in seen.poses.get(frame, ())
        if (found := hand_distance(seen.balls[frame], pose, ratio)) is not None
    ]
    return min(reaches, default=inf)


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
