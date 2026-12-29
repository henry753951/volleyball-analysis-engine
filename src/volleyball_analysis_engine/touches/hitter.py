"""Action-aware ball-to-hitter association and temporary A/B action rules."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from math import hypot
from statistics import median
from typing import Any

from volleyball_analysis_engine.records import (
    ActionObservation,
    BallObservation,
    CourtSide,
    PersonPoseObservation,
    PlayerObservation,
)

COURT_MIDLINE_X = 0.5
CONTACT_ACTION_PRIORITY = {"spiking": 0, "passing": 1, "setting": 1, "digging": 2}
BALL_ACTION_FRAME_TOLERANCE = 3
POSE_KEYPOINT_CONFIDENCE = 0.3
HAND_REACH = 0.3
"""The hand ends this share of the forearm beyond the wrist."""
HAND_MAXIMUM_DISTANCE = 0.8
"""In box heights. A fast ball has left the hand by the time the next frame is taken."""
HAND_WINDOW_SHARE = 0.2
"""Frames around the contact that are compared, as a share of the search radius."""
ACTION_WINDOW_SHARE = 0.4
PLAYING_BONUS = 0.25
"""Box heights that a player who plays the ball throughout may be farther away than a bystander."""
TEAM_BONUS = 0.15
"""Box heights that a player of the team that plays the ball next may be farther away."""
PLAYING_ACTIONS = frozenset({"spiking", "setting", "digging", "blocking", "falling"})
ATTACK_REACH_DISTANCE = 1.3
"""Box heights. The ball has often left the hitter while it is still beside the block."""
ATTACK_SHARE = 0.15


def _empty_evidence() -> dict[str, Any]:
    return {}


@dataclass(frozen=True, slots=True)
class HitAssociation:
    """Resolved evidence for one human key point."""

    ball: BallObservation | None
    player: PlayerObservation | None
    observation_frame: int | None
    mode: str
    confidence: float | None
    evidence: dict[str, Any] = field(default_factory=_empty_evidence)

    @property
    def hand_distance(self) -> float | None:
        """Box heights between the ball and the nearest hand, when a hand was seen."""
        best = self.evidence.get("best")
        return None if best is None else float(best["normalized_distance"])

    def wire_actor(self) -> dict[str, Any] | None:
        """Write down who hit the ball and where, when somebody was found."""
        if self.player is None or self.observation_frame is None:
            return None
        return {
            "track_id": self.player.track_id,
            "observation_frame_index": str(self.observation_frame),
            "association_confidence": self.confidence,
            **self.player.wire_place(),
        }


def hand_distance(
    ball: BallObservation, pose: PersonPoseObservation, aspect_ratio: float
) -> tuple[float, str] | None:
    """Distance from the ball to the nearer hand in box heights, equal in both directions."""
    if pose.status != "AVAILABLE" or pose.keypoints is None:
        return None
    height = max(pose.frame_bbox[3] - pose.frame_bbox[1], 1e-6)
    found: list[tuple[float, str]] = []
    for side, elbow_index, wrist_index in (("left", 7, 9), ("right", 8, 10)):
        elbow, wrist = pose.keypoints[elbow_index], pose.keypoints[wrist_index]
        if wrist[2] < POSE_KEYPOINT_CONFIDENCE:
            continue
        reach = HAND_REACH if elbow[2] >= POSE_KEYPOINT_CONFIDENCE else 0.0
        x = wrist[0] + reach * (wrist[0] - elbow[0])
        y = wrist[1] + reach * (wrist[1] - elbow[1])
        distance = hypot((ball.frame_pos[0] - x) * aspect_ratio, ball.frame_pos[1] - y) / height
        found.append((distance, f"{side}_hand"))
    return min(found, default=None)


def _playing_share(
    actions: dict[tuple[int, int], ActionObservation], track_id: int, frames: range
) -> float:
    """Share of the frames in which the model sees this player play the ball."""
    seen = (actions.get((frame, track_id)) for frame in frames)
    return sum(item is not None and item.label.lower() in PLAYING_ACTIONS for item in seen) / len(
        frames
    )


def _action_share(
    actions: dict[tuple[int, int], ActionObservation], track_id: int, frames: range, label: str
) -> float:
    seen = (actions.get((frame, track_id)) for frame in frames)
    return sum(item is not None and item.label.lower() == label for item in seen) / len(frames)


def _without_early_block(
    ranked: list[tuple[float, int, dict[str, Any]]],
    observed: dict[int, PlayerObservation],
    actions: dict[tuple[int, int], ActionObservation],
    around: range,
) -> list[tuple[float, int, dict[str, Any]]]:
    """Put the hitter before the block that jumps in front of them.

    A block answers an attack. Before the attack its hands may be nearest to the ball, but the ball
    belongs to whoever swings at it on the other side of the net.
    """

    def share(track_id: int, label: str) -> float:
        return _action_share(actions, observed[track_id].source_track_id, around, label)

    track_id = ranked[0][1]
    if share(track_id, "blocking") <= share(track_id, "spiking"):
        return ranked
    side = observed[track_id].court_side
    hitters = [
        item
        for item in ranked[1:]
        if item[2]["normalized_distance"] <= ATTACK_REACH_DISTANCE
        and share(item[1], "spiking") >= ATTACK_SHARE
        and (
            "unknown" in {side, observed[item[1]].court_side}
            or observed[item[1]].court_side != side
        )
    ]
    if not hitters:
        return ranked
    best = min(hitters, key=lambda item: item[0] - share(item[1], "spiking"))
    return [best, *(item for item in ranked if item is not best)]


def _hand_candidate(
    *,
    anchor_frame: int,
    lower_frame: int,
    upper_frame: int,
    search_radius: int,
    balls: dict[int, BallObservation],
    players: dict[int, tuple[PlayerObservation, ...]],
    poses: dict[int, tuple[PersonPoseObservation, ...]],
    actions: dict[tuple[int, int], ActionObservation],
    aspect_ratio: float,
    expected_side: CourtSide,
    after_attack: bool,
) -> tuple[HitAssociation | None, dict[str, Any]]:
    """Choose the player whose hand is at the ball, compared within the same frames.

    Two players at the net are often equally near in the picture. Then the one who is seen playing
    the ball, or whose team has the ball, counts as nearer.
    """
    radius = max(1, round(search_radius * HAND_WINDOW_SHARE))
    seen = [
        frame
        for frame in _nearby_frames(
            anchor_frame, lower_frame=lower_frame, upper_frame=upper_frame, radius=search_radius
        )
        if frame in balls
    ]
    if not seen:
        return None, {"pose_fallback_reason": "ball_missing_in_pose_window"}
    frames = [frame for frame in seen if abs(frame - anchor_frame) <= radius] or seen[:1]
    distances: dict[int, list[tuple[float, str]]] = defaultdict(list)
    observed: dict[int, PlayerObservation] = {}
    for frame in frames:
        in_frame = {player.track_id: player for player in players.get(frame, ())}
        for pose in poses.get(frame, ()):
            player = in_frame.get(pose.track_id)
            measured = hand_distance(balls[frame], pose, aspect_ratio)
            if player is None or measured is None:
                continue
            distances[pose.track_id].append(measured)
            observed.setdefault(pose.track_id, player)
    if not distances:
        return None, {"pose_fallback_reason": "no_reliable_arm_keypoints"}
    span = max(1, round(search_radius * ACTION_WINDOW_SHARE))
    around = range(anchor_frame - span, anchor_frame + span + 1)
    ranked: list[tuple[float, int, dict[str, Any]]] = []
    for track_id, values in distances.items():
        distance = median(value for value, _ in values)
        playing = _playing_share(actions, observed[track_id].source_track_id, around)
        of_team = expected_side != "unknown" and observed[track_id].court_side == expected_side
        score = distance - PLAYING_BONUS * playing - TEAM_BONUS * of_team
        ranked.append(
            (
                score,
                track_id,
                {
                    "track_id": track_id,
                    "geometry": min(values)[1],
                    "normalized_distance": distance,
                    "playing_share": playing,
                    "expected_team": of_team,
                    "rank_score": score,
                    "pose_frame_index": observed[track_id].frame_index,
                },
            )
        )
    ranked.sort(key=lambda item: item[:2])
    if not after_attack:
        ranked = _without_early_block(ranked, observed, actions, around)
    _, track_id, best = ranked[0]
    audit = {
        "pose_recipe": "coco17-hand-at-ball-v2",
        "absolute_distance_gate": HAND_MAXIMUM_DISTANCE,
        "best": best,
        "runner_up": ranked[1][2] if len(ranked) > 1 else None,
        "runner_up_margin": ranked[1][0] - ranked[0][0] if len(ranked) > 1 else None,
    }
    distance = best["normalized_distance"]
    swings = _action_share(actions, observed[track_id].source_track_id, around, "spiking")
    reach = ATTACK_REACH_DISTANCE if swings >= ATTACK_SHARE else HAND_MAXIMUM_DISTANCE
    if distance > reach:
        return None, {**audit, "pose_fallback_reason": "outside_distance_gate"}
    player = observed[track_id]
    return HitAssociation(
        balls[seen[0]],
        player,
        player.frame_index,
        "pose_hand_nearest",
        max(0.0, 1.0 - distance / HAND_MAXIMUM_DISTANCE),
        audit,
    ), audit


def _iou(
    first: tuple[float, float, float, float],
    second: tuple[float, float, float, float],
) -> float:
    left, top = max(first[0], second[0]), max(first[1], second[1])
    right, bottom = min(first[2], second[2]), min(first[3], second[3])
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    first_area = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
    second_area = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
    union = first_area + second_area - intersection
    return intersection / union if intersection > 0.0 and union > 0.0 else 0.0


def _best_player(
    ball: BallObservation,
    players: tuple[PlayerObservation, ...],
    *,
    frame_width: int,
    frame_height: int,
    action_label: str | None = None,
) -> tuple[PlayerObservation | None, float]:
    radius_px = max(4.0, min(frame_width, frame_height) * 0.018)
    radius_x, radius_y = radius_px / frame_width, radius_px / frame_height
    ball_box = (
        ball.frame_pos[0] - radius_x,
        ball.frame_pos[1] - radius_y,
        ball.frame_pos[0] + radius_x,
        ball.frame_pos[1] + radius_y,
    )
    best: PlayerObservation | None = None
    best_score = 0.0
    for player in players:
        x1, y1, x2, y2 = player.frame_bbox
        width, height = max(1 / frame_width, x2 - x1), max(1 / frame_height, y2 - y1)
        horizontal_margin = max(radius_x, width * 0.35)
        if action_label in {"spiking", "setting"}:
            # Overhead contacts must be close to the head/arms, not merely the feet.
            expanded = (
                x1 - horizontal_margin,
                y1 - max(radius_y, height * 0.50),
                x2 + horizontal_margin,
                y1 + height * 0.65,
            )
        elif action_label in {"passing", "digging"}:
            # Forearm contacts happen around the torso and below, but not far overhead.
            expanded = (
                x1 - horizontal_margin,
                y1 + height * 0.10,
                x2 + horizontal_margin,
                y2 + max(radius_y, height * 0.20),
            )
        else:
            expanded = (
                x1 - horizontal_margin,
                y1 - max(radius_y, height * 0.35),
                x2 + horizontal_margin,
                y2 + max(radius_y, height * 0.35),
            )
        score = _iou(ball_box, expanded)
        if score > best_score:
            best, best_score = player, score
    return (best, best_score) if best_score > 0 else (None, 0.0)


def _nearby_frames(
    anchor_frame: int,
    *,
    lower_frame: int,
    upper_frame: int,
    radius: int,
) -> list[int]:
    start = max(lower_frame, anchor_frame - radius)
    end = min(upper_frame, anchor_frame + radius)
    return sorted(range(start, end + 1), key=lambda frame: (abs(frame - anchor_frame), frame))


def _nearest_ball(
    balls: dict[int, BallObservation],
    frame_index: int,
    *,
    lower_frame: int,
    upper_frame: int,
    max_distance: int | None = None,
) -> BallObservation | None:
    candidates = [
        ball
        for candidate_frame, ball in balls.items()
        if lower_frame <= candidate_frame <= upper_frame
        and (max_distance is None or abs(candidate_frame - frame_index) <= max_distance)
    ]
    return min(candidates, key=lambda ball: abs(ball.frame_index - frame_index), default=None)


def _action_candidate(
    *,
    anchor_frame: int,
    lower_frame: int,
    upper_frame: int,
    search_radius: int,
    balls: dict[int, BallObservation],
    players: dict[int, tuple[PlayerObservation, ...]],
    actions: dict[tuple[int, int], ActionObservation],
    frame_width: int,
    frame_height: int,
) -> HitAssociation | None:
    """Prefer the closest spike/set/dig evidence before spatial-only fallback."""
    for frame_index in _nearby_frames(
        anchor_frame,
        lower_frame=lower_frame,
        upper_frame=upper_frame,
        radius=search_radius,
    ):
        action_players: list[tuple[PlayerObservation, ActionObservation]] = []
        for player in players.get(frame_index, ()):
            action = actions.get((frame_index, player.source_track_id))
            if action is not None and action.label.lower() in CONTACT_ACTION_PRIORITY:
                action_players.append((player, action))
        if not action_players:
            continue

        ball = _nearest_ball(
            balls,
            frame_index,
            lower_frame=lower_frame,
            upper_frame=upper_frame,
            max_distance=BALL_ACTION_FRAME_TOLERANCE,
        )
        if ball is None:
            continue
        ranked: list[tuple[float, PlayerObservation, ActionObservation]] = []
        for candidate_player, candidate_action in action_players:
            matched_player, score = _best_player(
                ball,
                (candidate_player,),
                frame_width=frame_width,
                frame_height=frame_height,
                action_label=candidate_action.label.lower(),
            )
            if matched_player is not None:
                ranked.append((score, matched_player, candidate_action))
        if ranked:
            score, player, action = max(ranked, key=lambda candidate: candidate[0])
            return HitAssociation(
                ball,
                player,
                frame_index,
                f"action_{action.label.lower()}_ball_iou",
                score,
            )
    return None


def associate_hit(
    *,
    anchor_frame: int,
    previous_anchor_frame: int,
    next_anchor_frame: int,
    is_terminal: bool,
    balls: dict[int, BallObservation],
    players: dict[int, tuple[PlayerObservation, ...]],
    actions: dict[tuple[int, int], ActionObservation],
    poses: dict[int, tuple[PersonPoseObservation, ...]] | None = None,
    frame_width: int,
    frame_height: int,
    action_search_radius: int,
    expected_side: CourtSide = "unknown",
    after_attack: bool = True,
) -> HitAssociation:
    """Resolve a hitter from reusable pose evidence, then degrade deterministically."""
    lower_frame = max(0, previous_anchor_frame + 1)
    upper_frame = max(lower_frame, next_anchor_frame - 1)
    pose_audit: dict[str, Any]
    if poses:
        pose_match, pose_audit = _hand_candidate(
            anchor_frame=anchor_frame,
            lower_frame=lower_frame,
            upper_frame=upper_frame,
            search_radius=action_search_radius,
            balls=balls,
            players=players,
            poses=poses,
            actions=actions,
            aspect_ratio=frame_width / frame_height,
            expected_side=expected_side,
            after_attack=after_attack,
        )
        if pose_match is not None:
            return pose_match
    else:
        pose_audit = {"pose_fallback_reason": "pose_evidence_unavailable"}
    action_match = _action_candidate(
        anchor_frame=anchor_frame,
        lower_frame=lower_frame,
        upper_frame=upper_frame,
        search_radius=action_search_radius,
        balls=balls,
        players=players,
        actions=actions,
        frame_width=frame_width,
        frame_height=frame_height,
    )
    if action_match is not None:
        return replace(action_match, evidence=pose_audit)
    if not balls:
        return HitAssociation(None, None, None, "ball_missing", None, pose_audit)
    ball = _nearest_ball(
        balls,
        anchor_frame,
        lower_frame=lower_frame,
        upper_frame=upper_frame,
    )
    if ball is None:
        return HitAssociation(
            None,
            None,
            None,
            "ball_missing_in_event_window",
            None,
            pose_audit,
        )
    for frame_index in _nearby_frames(
        anchor_frame,
        lower_frame=lower_frame,
        upper_frame=upper_frame,
        radius=action_search_radius,
    ):
        player, score = _best_player(
            ball,
            players.get(frame_index, ()),
            frame_width=frame_width,
            frame_height=frame_height,
        )
        if player is not None:
            mode = (
                "direct_hit_ball_iou"
                if frame_index == ball.frame_index
                else ("nearby_player_frames_at_fixed_hit_ball")
            )
            return HitAssociation(ball, player, frame_index, mode, score, pose_audit)
    mode = "terminal_ground_candidate" if is_terminal else "no_player"
    return HitAssociation(ball, None, ball.frame_index, mode, None, pose_audit)


def with_known_hitter(
    found: HitAssociation,
    *,
    track: int,
    anchor_frame: int,
    balls: dict[int, BallObservation],
    players: Mapping[int, Sequence[PlayerObservation]],
    radius: int,
) -> HitAssociation:
    """Keep a hitter whom the rest of the rally names, also when the hand was not close enough."""
    if found.player is not None:
        return found
    frames = _nearby_frames(
        anchor_frame,
        lower_frame=max(0, anchor_frame - radius),
        upper_frame=anchor_frame + radius,
        radius=radius,
    )
    for frame in frames:
        player = next((p for p in players.get(frame, ()) if p.track_id == track), None)
        ball = balls.get(frame, found.ball)
        if player is not None and ball is not None:
            return HitAssociation(ball, player, frame, "known_from_rally", None, found.evidence)
    return found
