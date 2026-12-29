"""Decide which touches of a rally are attacks, from all of them together.

In a single picture a jump set, an overhead pass and an attack look alike, and the block stands
nearer to the ball than the attacker it answers. The rally tells them apart: how fast the ball left,
how soon it was touched again and on which side, and whether the touches around it are attacks
themselves.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import hypot
from typing import Any

import numpy as np
from numpy.typing import NDArray

from volleyball_analysis_engine.records import (
    ActionObservation,
    BallObservation,
    PersonPoseObservation,
    PlayerObservation,
)

from .hit_type import END_LINE_MARGIN, BallMotion, measure_ball_motion
from .hitter import hand_distance

Array = NDArray[np.float64]
HAND_REACH = 0.95
FARTHEST = 1.2
NEAR_S, VOTE_S = 0.1, 0.2
SHORT_GAP_S, SOON_S = 0.5, 0.7
NO_NEIGHBOUR_S = 9.0
OVERHEAD = 0.12

# Fitted on the typed touches of two matches, 245 rallies; see `scripts/fit_attacks.py`.
FIRST = (-7.407, 4.081, 1.912, 0.219, -1.037, 1.68, 0.978, 0.084, 1.895, 0.403, 1.119)
SECOND = (
    -4.584,
    2.091,
    2.243,
    -0.713,
    0.098,
    1.335,
    1.397,
    -1.105,
    0.952,
    0.308,
    1.264,
    -2.562,
    -0.21,
    -3.461,
    -3.638,
    -0.782,
)
THRESHOLD = 0.5


@dataclass(frozen=True, slots=True)
class Attack:
    """How likely a touch is an attack, and who would have made it."""

    chance: float
    attacker: int | None


@dataclass(frozen=True, slots=True)
class _Reach:
    track: int
    distance: float
    votes: Mapping[str, float]
    side: bool | None
    behind: bool
    motion: BallMotion | None


def _chance(signs: Array, weights: Sequence[float]) -> Array:
    return 1 / (1 + np.exp(-np.clip(signs @ np.asarray(weights), -30, 30)))


def with_neighbours(signs: Array, chance: Array, anchors: Sequence[int], fps: float) -> Array:
    """Add what the touches before and after are, the more the sooner they come."""
    count = len(anchors)
    extra = np.zeros((count, 5))
    for index in range(count):
        if index:
            wait = (anchors[index] - anchors[index - 1]) / fps
            extra[index, 0] = chance[index - 1] * max(0.0, 1 - wait / SOON_S)
            extra[index, 2] = chance[index - 1]
        if index + 1 < count:
            wait = (anchors[index + 1] - anchors[index]) / fps
            extra[index, 1] = chance[index + 1] * max(0.0, 1 - wait / SOON_S)
        extra[index, 3], extra[index, 4] = index == 0, index == 1
    return np.hstack([signs, extra])


class AttackReader:
    """Reads the attacks of one clip."""

    def __init__(
        self,
        *,
        balls: dict[int, BallObservation],
        players: Mapping[int, Sequence[PlayerObservation]],
        poses: Mapping[int, Sequence[PersonPoseObservation]],
        actions: Mapping[tuple[int, int], ActionObservation],
        groups: Mapping[int, str],
        fps: float,
        aspect_ratio: float,
    ) -> None:
        """Keep what the clip shows."""
        self.balls, self.players, self.actions = balls, players, actions
        self.groups = groups
        self.fps, self.aspect_ratio = fps, aspect_ratio
        self.poses = {(f, p.track_id): p for f, items in poses.items() for p in items}

    def _around(self, anchor: int, first_s: float, last_s: float) -> range:
        return range(anchor + round(first_s * self.fps), anchor + round(last_s * self.fps) + 1)

    def _share(self, source: Mapping[int, str], frames: range, wanted: Sequence[str]) -> float:
        found = Counter(source.get(frame) for frame in frames)
        return sum(found[name] for name in wanted) / max(1, len(frames))

    def reachers(self, anchor: int) -> list[_Reach]:
        """Everybody whose hand comes near the ball around this moment, the nearest first."""
        nearest: dict[int, tuple[float, int, PlayerObservation]] = {}
        for frame in self._around(anchor, -NEAR_S, NEAR_S):
            ball = self.balls.get(frame)
            if ball is None:
                continue
            for player in self.players.get(frame, ()):
                pose = self.poses.get((frame, player.track_id))
                hand = None if pose is None else hand_distance(ball, pose, self.aspect_ratio)
                if hand is None or hand[0] > FARTHEST:
                    continue
                if player.track_id not in nearest or hand[0] < nearest[player.track_id][0]:
                    nearest[player.track_id] = hand[0], frame, player
        result: list[_Reach] = []
        for track, (distance, frame, player) in nearest.items():
            seen = Counter(
                action.label
                for item in self._around(anchor, -VOTE_S, VOTE_S)
                if (action := self.actions.get((item, track))) is not None
            )
            total = max(1, sum(seen.values()))
            motion = measure_ball_motion(
                self.balls,
                player,
                anchor_frame=anchor,
                contact_ball=self.balls[frame],
                fps=self.fps,
                aspect_ratio=self.aspect_ratio,
            )
            result.append(
                _Reach(
                    track,
                    distance,
                    {label: number / total for label, number in seen.items()},
                    None if player.court_pos is None else player.court_pos[0] < 0.5,  # noqa: PLR2004
                    player.court_pos is not None
                    and not END_LINE_MARGIN < player.court_pos[0] < 1 - END_LINE_MARGIN,
                    motion,
                )
            )
        return sorted(result, key=lambda item: item.distance)

    def server(self, anchor: int) -> int | None:
        """Find who serves at the first touch: near the ball and near an end line."""
        behind = [item for item in self.reachers(anchor) if item.behind]
        return behind[0].track if behind else None

    def signs(self, anchors: Sequence[int]) -> tuple[Array, list[int | None]]:
        """One row of signs for each touch, and the player who would be the attacker."""
        everybody = [self.reachers(anchor) for anchor in anchors]
        rows: list[list[float]] = []
        attackers: list[int | None] = []
        for index, (anchor, reachers) in enumerate(zip(anchors, everybody, strict=True)):
            near = [item for item in reachers if item.distance < HAND_REACH] or reachers[:1]
            best = max(
                near,
                key=lambda item: item.votes.get("spiking", 0.0) - 0.4 * item.distance,
                default=None,
            )
            attackers.append(None if best is None else best.track)
            after = everybody[index + 1] if index + 1 < len(anchors) else []
            wait = (
                (anchors[index + 1] - anchor) / self.fps
                if index + 1 < len(anchors)
                else NO_NEIGHBOUR_S
            )
            rows.append(self._row(anchor, near, best, after[0].side if after else None, wait))
        return np.array(rows, dtype=np.float64).reshape(len(anchors), -1), attackers

    def _row(
        self,
        anchor: int,
        near: Sequence[_Reach],
        best: _Reach | None,
        next_side: bool | None,  # noqa: FBT001
        wait: float,
    ) -> list[float]:
        votes: Mapping[str, float] = {} if best is None else best.votes
        motion = None if best is None else best.motion
        speed = 6.0 if motion is None or motion.outgoing is None else hypot(*motion.outgoing)
        other = 0.0
        if best is not None and best.side is not None and next_side is not None:
            other = 1.0 if next_side != best.side else -1.0
        frames = self._around(anchor, -NEAR_S, NEAR_S)
        teams = ("left", "right")
        return [
            1.0,
            votes.get("spiking", 0.0),
            max((item.votes.get("blocking", 0.0) for item in near), default=0.0),
            votes.get("setting", 0.0) + votes.get("digging", 0.0),
            1.0 if best is None else best.distance,
            min(speed, 25.0) / 15,
            self._share(
                self.groups, frames, [f"{t} {k}" for t in teams for k in ("spike", "winpoint")]
            ),
            self._share(self.groups, frames, [f"{t} {k}" for t in teams for k in ("set", "pass")]),
            float(wait < SHORT_GAP_S),
            other,
            float(motion is not None and motion.reach < OVERHEAD),
        ]

    def read(self, anchors: Sequence[int]) -> list[Attack]:
        """Judge the touches once alone and once more with their neighbours."""
        if not anchors:
            return []
        signs, attackers = self.signs(anchors)
        alone = _chance(signs, FIRST)
        chance = _chance(with_neighbours(signs, alone, anchors, self.fps), SECOND)
        return [Attack(float(value), track) for value, track in zip(chance, attackers, strict=True)]


def attack_signs(reader: AttackReader, anchors: Sequence[int]) -> dict[str, Any]:
    """Give the input of `scripts/fit_attacks.py` for one rally."""
    signs, _ = reader.signs(anchors)
    return {"anchors": list(anchors), "fps": reader.fps, "signs": signs.round(4).tolist()}


__all__ = ["THRESHOLD", "Attack", "AttackReader", "attack_signs"]
