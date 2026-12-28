"""What every frame of a rally shows about a touch of the ball.

Each frame gets one row: how the ball moves before and after, what the perception model says the
ball and the teams are doing around it, how near the hands are and what their owners do. Windows
are in seconds and lengths in body heights, so the frame rate and the zoom do not matter.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from itertools import pairwise
from math import exp

import numpy as np
from numpy.typing import NDArray

from .association import hand_distance
from .ball_flight import detect_flight_contacts
from .contact_detection import MIN_BALL_CONFIDENCE
from .records import ActionObservation, BallObservation, PersonPoseObservation, PlayerObservation

Array = NDArray[np.float64]
PHASES = ("dead", "serve", "receive", "set", "spike", "block")
GROUPS = ("serve", "pass", "set", "spike", "winpoint")
ACTIONS = ("serving", "digging", "setting", "spiking", "blocking")
FAR_HAND = 1.5
"""Body heights. Hands farther from the ball than this all count the same."""
IN_REACH = 1.2
BODY_HEIGHT = 0.2
"""Share of the picture that a player fills when nobody is in it."""
MOTIONS = (("near", 0.02, 0.12), ("wide", 0.05, 0.3))
PHASE_EDGES = (-1.5, -0.4, -0.2, -0.08, 0.0, 0.08, 0.2, 0.4, 1.0)
GROUP_EDGES = (-0.4, -0.1, 0.1, 0.4)
HAND_WINDOWS = ((-0.17, -0.07), (-0.05, 0.05), (0.07, 0.17))
PLACE_EDGES = (-0.2, -0.05, 0.05, 0.2)
ACTION_SECONDS = 0.1
FLIGHT_SECONDS = 0.05
MINIMUM_SAMPLES = 3
STEADY_PLAYERS = 4
LARGEST_CAMERA_STEP = 0.05


def _sums(values: Array) -> Array:
    return np.concatenate([np.zeros((1, *values.shape[1:])), np.cumsum(values, axis=0)])


def _signed_log(values: Array) -> Array:
    return np.sign(values) * np.log1p(np.abs(values))


class TouchSigns:
    """Measures one clip."""

    def __init__(
        self,
        *,
        balls: dict[int, BallObservation],
        players: Mapping[int, Sequence[PlayerObservation]],
        poses: Mapping[int, Sequence[PersonPoseObservation]],
        actions: Mapping[tuple[int, int], ActionObservation],
        phases: Mapping[int, str],
        groups: Mapping[int, str],
        count: int,
        fps: float,
        aspect_ratio: float,
        times: Array | None = None,
    ) -> None:
        """Keep what the clip shows; `times` says when each frame was taken."""
        self.times = np.arange(count) / fps if times is None else times[:count]
        self.balls, self.players, self.poses, self.actions = balls, players, poses, actions
        self.phases, self.groups = phases, groups
        self.count, self.fps, self.aspect_ratio = count, fps, aspect_ratio
        self.names: list[str] = []
        self._columns: list[Array] = []
        self.ball = np.zeros((count, 2))
        self.seen = np.zeros(count)
        for frame, ball in balls.items():
            if 0 <= frame < count and (
                ball.confidence is None or ball.confidence >= MIN_BALL_CONFIDENCE
            ):
                self.ball[frame] = ball.frame_pos[0] * aspect_ratio, ball.frame_pos[1]
                self.seen[frame] = 1.0
        self.height = self._body_heights()

    def table(self) -> Array:
        """One row for each frame; `names` tells the columns."""
        self.names, self._columns = [], []
        self._add_motion()
        self._add_states()
        self._add_hands()
        self._add_flights()
        return np.stack(self._columns, axis=1)

    def _add(self, name: str, values: Array) -> None:
        self.names.append(name)
        self._columns.append(values)

    def _window(self, first_s: float, last_s: float) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
        frames = np.arange(self.count)
        first = np.clip(frames + round(first_s * self.fps), 0, self.count)
        last = np.clip(frames + round(last_s * self.fps) + 1, 0, self.count)
        return first, np.maximum(first, last)

    def _share(self, values: Array, first_s: float, last_s: float) -> Array:
        first, last = self._window(first_s, last_s)
        total = _sums(values)
        return (total[last] - total[first]) / np.maximum(last - first, 1)[:, None]

    def _while_seen(self, values: Array, first_s: float, last_s: float) -> Array:
        found = self._share(np.stack([values * self.seen, self.seen], axis=1), first_s, last_s)
        return found[:, 0] / np.maximum(found[:, 1], 0.05)

    def _extreme(
        self,
        values: Array,
        first_s: float,
        last_s: float,
        pick: Callable[..., Array],
        missing: float,
    ) -> Array:
        first, last = round(first_s * self.fps), round(last_s * self.fps)
        reach = max(-first, last, 0)
        wide = np.pad(values, reach, constant_values=missing)
        shifted = [
            wide[reach + step : reach + step + self.count] for step in range(first, last + 1)
        ]
        return pick(np.stack(shifted), axis=0)

    def _body_heights(self) -> Array:
        known = [
            (frame, float(np.median([p.frame_bbox[3] - p.frame_bbox[1] for p in people])))
            for frame, people in sorted(self.players.items())
            if people and 0 <= frame < self.count
        ]
        if not known:
            return np.full(self.count, BODY_HEIGHT)
        frames, heights = zip(*known, strict=True)
        return np.interp(np.arange(self.count), frames, heights)

    def _camera(self) -> Array:
        """Where the camera has moved to, from the median step of the players."""
        steps = np.zeros((self.count, 2))
        previous: dict[int, tuple[float, float]] = {}
        for frame in range(self.count):
            current = {
                player.track_id: (
                    (player.frame_bbox[0] + player.frame_bbox[2]) / 2 * self.aspect_ratio,
                    (player.frame_bbox[1] + player.frame_bbox[3]) / 2,
                )
                for player in self.players.get(frame, ())
            }
            moved = [
                (x - previous[track][0], y - previous[track][1])
                for track, (x, y) in current.items()
                if track in previous
            ]
            if len(moved) >= STEADY_PLAYERS:
                steps[frame] = np.median(moved, axis=0)
            previous = current
        steps[np.abs(steps).max(axis=1) > LARGEST_CAMERA_STEP] = 0.0
        return np.cumsum(steps, axis=0)

    def _add_motion(self) -> None:
        times = self.times
        places = np.where(self.seen[:, None] > 0, self.ball - self._camera(), 0.0)
        sums = _sums(
            np.column_stack(
                [
                    self.seen,
                    self.seen * times,
                    self.seen * times**2,
                    places,
                    places * times[:, None],
                ]
            )
        )

        def velocity(first_s: float, last_s: float) -> tuple[Array, Array]:
            first, last = self._window(first_s, last_s)
            number, t, tt, x, y, tx, ty = (sums[last] - sums[first]).T
            spread = tt * number - t * t
            enough = (number >= MINIMUM_SAMPLES) & (spread > 1e-9)  # noqa: PLR2004
            safe = np.where(enough, spread, 1.0)
            slope = np.stack([tx * number - x * t, ty * number - y * t], axis=1) / safe[:, None]
            return np.where(enough[:, None], slope, 0.0) / self.height[:, None], enough.astype(
                float
            )

        for name, near, far in MOTIONS:
            before, known_before = velocity(-far, -near)
            after, known_after = velocity(near, far)
            speed_in, speed_out = np.hypot(*before.T), np.hypot(*after.T)
            both = known_before * known_after
            along = before[:, 0] * after[:, 0]
            straight = (before * after).sum(axis=1) / np.maximum(speed_in * speed_out, 0.3)
            self._add(f"{name} speed before", np.log1p(speed_in))
            self._add(f"{name} speed after", np.log1p(speed_out))
            self._add(f"{name} fall before", _signed_log(before[:, 1]))
            self._add(f"{name} fall after", _signed_log(after[:, 1]))
            self._add(f"{name} turn", np.log1p(np.hypot(*(after - before).T)) * both)
            self._add(f"{name} straight", both * straight)
            self._add(f"{name} same way", both * _signed_log(along))
            self._add(f"{name} known before", known_before)
            self._add(f"{name} known after", known_after)

    def _add_states(self) -> None:
        """Add what the ball and the teams are doing before, at and after the frame."""
        phase = np.zeros((self.count, len(PHASES) + 1))
        group, side = np.zeros((self.count, len(GROUPS))), np.zeros((self.count, 1))
        for frame in range(self.count):
            name = self.phases.get(frame, "")
            phase[frame, PHASES.index(name) if name in PHASES else -1] = 1.0
            team, _, doing = self.groups.get(frame, "").partition(" ")
            if doing in GROUPS:
                group[frame, GROUPS.index(doing)] = 1.0
                side[frame] = 1.0 if team == "left" else -1.0
        for first, last in pairwise(PHASE_EDGES):
            share = self._share(phase, first, last)
            for column, name in enumerate((*PHASES, "unknown")):
                self._add(f"ball {name} from {first}", share[:, column])
        for first, last in pairwise(GROUP_EDGES):
            share = self._share(group, first, last)
            for column, name in enumerate(GROUPS):
                self._add(f"team {name} from {first}", share[:, column])
        change = self._share(side, -0.3, 0.0) - self._share(side, 0.0, 0.3)
        self._add("team change", np.abs(change[:, 0]))

    def _action_shares(self) -> dict[int, Array]:
        """For every player, how much of the time around each frame each action takes."""
        labels: dict[int, Array] = {}
        for (frame, track), action in self.actions.items():
            if action.label in ACTIONS and 0 <= frame < self.count:
                rows = labels.setdefault(track, np.zeros((self.count, len(ACTIONS))))
                rows[frame, ACTIONS.index(action.label)] = 1.0
        reach = max(1, round(ACTION_SECONDS * self.fps))
        frames = np.arange(self.count)
        first, last = np.maximum(frames - reach, 0), np.minimum(frames + reach + 1, self.count)
        shares: dict[int, Array] = {}
        for track, rows in labels.items():
            total = _sums(rows)
            shares[track] = (total[last] - total[first]) / (2 * reach + 1)
        return shares

    def _add_hands(self) -> None:
        shares = self._action_shares()
        hands = np.full((self.count, 3), FAR_HAND)
        at_ball, about = np.zeros((2, self.count, len(ACTIONS)))
        reach, above_floor, to_end = np.zeros((3, self.count))
        for frame in np.flatnonzero(self.seen).tolist():
            near = self._nearest(frame)
            if not near:
                continue
            for distance, pose in near:
                share = shares.get(pose.track_id)
                if share is None:
                    continue
                at_ball[frame] = np.maximum(at_ball[frame], share[frame] * exp(-8 * distance**2))
                if distance < IN_REACH:
                    about[frame] = np.maximum(about[frame], share[frame])
            y = self.ball[frame, 1]
            top, bottom = near[0][1].frame_bbox[1], near[0][1].frame_bbox[3]
            hands[frame, 0] = near[0][0]
            if len(near) > 1:
                hands[frame, 1] = near[1][0]
            reach[frame] = np.clip((y - top) / max(bottom - top, 1e-6), -1.5, 1.5)
            feet = sorted(pose.frame_bbox[3] for _, pose in near)
            above_floor[frame] = np.clip((y - feet[len(feet) // 4]) / self.height[frame], -3, 3)
            to_end[frame], hands[frame, 2] = self._across_the_net(frame, near)
        self._add_hand_columns(hands, at_ball, about)
        for first, last in pairwise(PLACE_EDGES):
            self._add(f"below the head from {first}", self._while_seen(reach, first, last))
            self._add(f"above the floor from {first}", self._while_seen(above_floor, first, last))
            self._add(f"to the end line from {first}", self._while_seen(to_end, first, last))
            self._add(f"seen from {first}", self._share(self.seen[:, None], first, last)[:, 0])
            self._add(f"low from {first}", self._while_seen(self.ball[:, 1], first, last))

    def _add_hand_columns(self, hands: Array, at_ball: Array, about: Array) -> None:
        for first, last in HAND_WINDOWS:
            for column, name in enumerate(("nearest", "second", "other team")):
                values = self._extreme(hands[:, column], first, last, np.min, FAR_HAND)
                self._add(f"{name} hand from {first}", values)
            for column, name in enumerate(ACTIONS):
                values = self._extreme(at_ball[:, column], first, last, np.max, 0.0)
                self._add(f"{name} at the ball from {first}", values)
        for column, name in enumerate(ACTIONS):
            values = self._extreme(about[:, column], *HAND_WINDOWS[1], np.max, 0.0)
            self._add(f"{name} in reach", values)

    def _across_the_net(
        self, frame: int, near: Sequence[tuple[float, PersonPoseObservation]]
    ) -> tuple[float, float]:
        """How near the closest player is to an end line, and the nearest hand of the others."""
        along = {
            player.track_id: player.court_pos[0]
            for player in self.players.get(frame, ())
            if player.court_pos is not None
        }
        nearest = along.get(near[0][1].track_id)
        if nearest is None:
            return 0.0, FAR_HAND
        others = (
            distance
            for distance, pose in near
            if (place := along.get(pose.track_id)) is not None and (place < 0.5) != (nearest < 0.5)  # noqa: PLR2004
        )
        return min(abs(nearest - 0.5) * 2, 1.5), next(others, FAR_HAND)

    def _nearest(self, frame: int) -> list[tuple[float, PersonPoseObservation]]:
        ball = self.balls[frame]
        found: list[tuple[float, PersonPoseObservation]] = []
        for pose in self.poses.get(frame, ()):
            hand = hand_distance(ball, pose, self.aspect_ratio)
            if pose.status == "AVAILABLE":
                found.append((FAR_HAND if hand is None else min(FAR_HAND, hand[0]), pose))
        return sorted(found, key=lambda item: item[0])

    def _add_flights(self) -> None:
        """Add how surely one free flight of the ball ends here and another begins."""
        flights = detect_flight_contacts(
            self.balls,
            start_frame=0,
            end_frame=self.count - 1,
            fps=self.fps,
            aspect_ratio=self.aspect_ratio,
            times=self.times,
        )
        values = np.zeros(self.count)
        for flight in flights:
            away = (np.arange(self.count) - flight.frame_index) / self.fps / FLIGHT_SECONDS
            values = np.maximum(values, flight.confidence * np.exp(-(away**2)))
        self._add("flight breaks", values)


__all__ = ["TouchSigns"]
