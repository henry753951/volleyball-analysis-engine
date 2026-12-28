"""Find touches of the ball from several weak signs that rarely fail together.

The flight of the ball breaks at a touch, but the hands hide it there and a hard attack leaves few
samples behind. The perception model also says what the ball is doing, and that answer changes at a
touch. Either sign proposes a moment; how near a hand was, whether somebody played the ball and how
sharply it turned decide.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import replace
from itertools import pairwise
from math import exp, hypot

import numpy as np

from .association import hand_distance
from .contact_detection import ContactProposal
from .records import ActionObservation, BallObservation, PersonPoseObservation

PHASE_WINDOW_SECONDS = 0.12
PHASE_HOLD_SECONDS = 0.08
SAME_TOUCH_SECONDS = 0.16
NEAR_SECONDS = 0.07
ACTION_SECONDS = 0.1
TURN_SECONDS = (0.03, 0.14)
SPACING_SECONDS = 0.2
SNAP_SECONDS = 0.1
FAR_HAND = 1.5
REACHING = 1.0
FASTEST_TURN = 4.0
IN_PLAY = frozenset(
    {
        ("dead", "serve"),
        ("serve", "receive"),
        ("serve", "set"),
        ("receive", "set"),
        ("receive", "spike"),
        ("set", "spike"),
        ("spike", "receive"),
        ("spike", "block"),
        ("spike", "set"),
        ("block", "receive"),
        ("block", "set"),
        ("block", "spike"),
    }
)
"""Changes that follow the order of a rally. Any other change is mostly a flicker."""
HANDS_ON = frozenset({"serving", "digging", "setting", "spiking", "blocking"})
# Logistic regression on 845 hand-marked touches of 128 rallies; see `scripts/fit_touches.py`.
WEIGHTS = (-3.693, 2.574, 0.448, 1.69, 0.985, -1.418, 1.836, 0.456)
THRESHOLD = 0.38


def phase_changes(phases: Mapping[int, str], count: int, fps: float) -> list[tuple[int, str, str]]:
    """Frames at which the state of the ball changes and stays so for a moment."""
    half = max(1, round(PHASE_WINDOW_SECONDS * fps / 2))
    runs: list[tuple[str, int, int]] = []
    for frame in range(count):
        votes = Counter(
            phases[near] for near in range(frame - half, frame + half + 1) if near in phases
        )
        if not votes:
            continue
        name = votes.most_common(1)[0][0]
        if runs and runs[-1][0] == name:
            runs[-1] = (name, runs[-1][1], frame)
        else:
            runs.append((name, frame, frame))
    hold = max(1, round(PHASE_HOLD_SECONDS * fps))
    kept: list[tuple[str, int, int]] = []
    for name, first, last in runs:
        if last - first + 1 < hold:
            continue
        if kept and kept[-1][0] == name:
            kept[-1] = (name, kept[-1][1], last)
        else:
            kept.append((name, first, last))
    return [(b[1], a[0], b[0]) for a, b in pairwise(kept)]


class TouchFinder:
    """Judges moments of one clip."""

    def __init__(
        self,
        balls: Mapping[int, BallObservation],
        poses: Mapping[int, Sequence[PersonPoseObservation]],
        actions: Mapping[tuple[int, int], ActionObservation],
        *,
        fps: float,
        aspect_ratio: float,
    ) -> None:
        """Keep the observations; every moment is measured when it is asked for."""
        self.balls, self.poses, self.actions = balls, poses, actions
        self.fps, self.aspect = fps, aspect_ratio
        self.points = {
            frame: np.array([ball.frame_pos[0] * aspect_ratio, ball.frame_pos[1]])
            for frame, ball in balls.items()
        }

    def _frames(self, seconds: float) -> int:
        return max(1, round(seconds * self.fps))

    def hands(self, frame: int) -> dict[int, float]:
        """Nearest approach of every player's hand around a moment, in box heights."""
        near: dict[int, float] = {}
        reach = self._frames(NEAR_SECONDS)
        for at in range(frame - reach, frame + reach + 1):
            ball = self.balls.get(at)
            if ball is None:
                continue
            for pose in self.poses.get(at, ()):
                found = hand_distance(ball, pose, self.aspect)
                if found is not None:
                    near[pose.track_id] = min(near.get(pose.track_id, FAR_HAND), found[0])
        return near

    def turn(self, frame: int) -> float:
        """Change of the velocity of the ball in frame heights per second."""
        near, far = (self._frames(seconds) for seconds in TURN_SECONDS)

        def velocity(first: int, last: int) -> np.ndarray | None:
            frames = [at for at in range(first, last + 1) if at in self.points]
            if len(frames) < 3:  # noqa: PLR2004
                return None
            times = np.asarray(frames, float) / self.fps
            centred = times - times.mean()
            places = np.asarray([self.points[at] for at in frames])
            return centred @ places / (centred @ centred)

        before, after = velocity(frame - far, frame - near), velocity(frame + near, frame + far)
        if before is None or after is None:
            return 0.0
        return min(FASTEST_TURN, hypot(*(after - before)))

    def features(self, frame: int, flight: float, change: tuple[str, str] | None) -> list[float]:
        """Signs of a touch at this moment."""
        near = self.hands(frame)
        reach = self._frames(ACTION_SECONDS)
        span = range(frame - reach, frame + reach + 1)
        playing = max(
            (
                sum(
                    (seen := self.actions.get((at, track))) is not None and seen.label in HANDS_ON
                    for at in span
                )
                / len(span)
                for track, distance in near.items()
                if distance <= REACHING
            ),
            default=0.0,
        )
        return [
            1.0,
            flight,
            float(flight > 0),
            float(change in IN_PLAY),
            float(change is not None and change not in IN_PLAY),
            min(near.values(), default=FAR_HAND),
            playing,
            self.turn(frame),
        ]

    def moments(
        self, flights: Sequence[ContactProposal], changes: Sequence[tuple[int, str, str]]
    ) -> list[tuple[ContactProposal, list[float]]]:
        """Every proposed moment once, with its signs."""
        same = self._frames(SAME_TOUCH_SECONDS)
        left = list(changes)
        found: list[tuple[ContactProposal, list[float]]] = []
        for proposal in flights:
            beside = min(left, key=lambda c: abs(c[0] - proposal.frame_index), default=None)
            if beside is not None and abs(beside[0] - proposal.frame_index) <= same:
                left.remove(beside)
            else:
                beside = None
            signs = self.features(
                proposal.frame_index, proposal.confidence, None if beside is None else beside[1:]
            )
            found.append((proposal, signs))
        for frame, before, after in left:
            at = self._snapped(frame)
            turn = self.turn(at)
            proposal = ContactProposal(at, 0.0, 0.0, turn, 0.0, 0.0, 0.0)
            found.append((proposal, self.features(at, 0.0, (before, after))))
        return found

    def _snapped(self, frame: int) -> int:
        """Move to the turn of the ball; its state changes a few frames beside the touch."""
        reach = self._frames(SNAP_SECONDS)

        def rank(at: int) -> float:
            return self.turn(at) - min(self.hands(at).values(), default=FAR_HAND)

        return max(range(max(0, frame - reach), frame + reach + 1, 2), key=rank)

    def find(
        self, flights: Sequence[ContactProposal], changes: Sequence[tuple[int, str, str]]
    ) -> list[ContactProposal]:
        """Keep the moments that are more likely a touch than not, the surest of close ones."""
        scored = [
            (replace(proposal, confidence=likelihood(signs)), signs)
            for proposal, signs in self.moments(flights, changes)
        ]
        spacing = SPACING_SECONDS * self.fps
        chosen: list[ContactProposal] = []
        for proposal, _ in sorted(scored, key=lambda item: -item[0].confidence):
            if proposal.confidence < THRESHOLD:
                break
            if all(abs(proposal.frame_index - other.frame_index) > spacing for other in chosen):
                chosen.append(proposal)
        return sorted(chosen, key=lambda item: item.frame_index)


def likelihood(signs: Sequence[float], weights: Sequence[float] = WEIGHTS) -> float:
    """Probability that a moment with these signs is a touch."""
    return 1.0 / (1.0 + exp(-sum(a * b for a, b in zip(signs, weights, strict=True))))
