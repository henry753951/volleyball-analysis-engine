"""Say of every touch of a rally who hit the ball, where and how."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from volleyball_monitoring_ai import AIJobRequest

from volleyball_analysis_engine.court.ground import Homographies, ball_on_floor
from volleyball_analysis_engine.perception.result import InferenceResult
from volleyball_analysis_engine.records import ActionObservation, CourtSide, PlayerObservation

from .attacks import THRESHOLD, Attack, AttackReader
from .finder import in_doubt
from .hit_type import RECEPTION_SECONDS, contact_action, hit_label, motion_at_touch, next_side
from .hitter import HitAssociation, associate_hit, with_known_hitter
from .marks import TouchMark, marked_touches, touches_in_film

ACTION_TAXONOMY = {"taxonomy_id": "volleyball-inference-sdk.actions", "taxonomy_version": "2.0"}


HITTER_S, HIT_TYPE_S = 0.25, 0.1
"""So long before and after a touch its player may be seen, and what they do counts."""


@dataclass(frozen=True, slots=True)
class _Touch:
    """One moment, who hit the ball there, what the model saw them do and what it was."""

    mark: TouchMark
    hitter: HitAssociation
    action: ActionObservation | None
    label: str | None


def build_events(
    job: AIJobRequest,
    seen: InferenceResult,
    homographies: Homographies,
    *,
    source: str,
) -> list[dict[str, Any]]:
    """Return the touches of a rally.

    What a person marked is an order: then exactly these touches are described and no other is
    added. `source` names the model that saw the actions.
    """
    radius = max(3, round(seen.fps * HITTER_S))
    type_radius = max(2, round(seen.fps * HIT_TYPE_S))
    reader = _attack_reader(seen)
    marks = marked_touches(job) or touches_in_film(job, seen)
    touches = _follow_rally(marks, seen, reader, radius=radius, type_radius=type_radius)
    return [
        _describe(index, touch, seen, homographies, source) for index, touch in enumerate(touches)
    ]


def contact_event(
    mark: TouchMark,
    hitter: HitAssociation,
    *,
    index: int,
    action: dict[str, Any] | None,
    place: dict[str, Any] | None,
    flags: Sequence[str],
) -> dict[str, Any]:
    """Write down one touch."""
    actor, ball, point = hitter.wire_actor(), hitter.ball, mark.point
    if actor is not None and action is not None:
        actor["action"] = action
    return {
        "key_point_id": mark.key_point_id,
        "source_key_point_id": None if point is None else point.key_point_id,
        "anchor_origin": "ai_detected" if point is None else "human_anchor",
        "detection_confidence": mark.confidence,
        "sequence_index": index,
        "marker_kind": "contact" if point is None else point.marker_kind,
        "is_terminal": point is not None and point.is_terminal,
        "anchor_frame_index": str(mark.frame),
        "resolved_frame_index": (
            None if hitter.observation_frame is None else str(hitter.observation_frame)
        ),
        "association_state": "no_player" if actor is None else "resolved_single",
        "actors": [] if actor is None else [actor],
        "actor_candidates": [],
        "ball": (
            {"state": "missing"}
            if ball is None
            else {
                "state": "observed",
                "sample_frame_index": str(ball.frame_index),
                "frame_pos": {"x": ball.frame_pos[0], "y": ball.frame_pos[1]},
                "confidence": ball.confidence,
            }
        ),
        "representative_court_positions": [] if place is None else [place],
        "quality_flags": list(flags),
        "extensions": (
            {"detection": mark.detection}
            if point is None
            else {
                "authoritative_clip_pts": point.clip_pts,
                "authoritative_clip_time_us": point.clip_time_us,
            }
        ),
    }


def _attack_reader(seen: InferenceResult) -> AttackReader:
    return AttackReader(
        balls=seen.balls,
        players=seen.players,
        poses=seen.poses,
        actions=seen.actions,
        groups={frame: activity.label for frame, activity in seen.group_activities.items()},
        fps=seen.fps,
        aspect_ratio=seen.frame_width / seen.frame_height,
    )


def _follow_rally(
    marks: Sequence[TouchMark],
    seen: InferenceResult,
    reader: AttackReader,
    *,
    radius: int,
    type_radius: int,
) -> list[_Touch]:
    """Go from touch to touch; each one says which side and what kind the next may be."""
    attacks = reader.read([mark.frame for mark in marks])
    touches: list[_Touch] = []
    side: CourtSide = "unknown"
    label: str | None = None
    served_at: int | None = None
    for index, mark in enumerate(marks):
        opens_rally = index == 0
        attack = _is_attack(mark, attacks[index], opens_rally=opens_rally)
        server = reader.server(mark.frame) if opens_rally else None
        hitter = _find_hitter(
            marks,
            index,
            seen,
            known=attacks[index].attacker if attack else server,
            radius=radius,
            known_radius=type_radius * 2,
            side=side,
            after_attack=label in {"spiking", "blocking"},
        )
        previous, label = label, None
        played_from, side = side, "unknown"
        action = _action_of(hitter, mark.frame, seen, radius=type_radius, fallback_radius=radius)
        if action is not None and hitter.player is not None:
            label = hit_label(
                action.label,
                motion_at_touch(
                    seen.balls,
                    hitter,
                    frame=mark.frame,
                    fps=seen.fps,
                    aspect_ratio=seen.frame_width / seen.frame_height,
                ),
                hitter,
                opens_rally=opens_rally,
                serves=server is not None or (opens_rally and mark.kind == "serve"),
                attack=attack,
                blocks=None if mark.kind is None else mark.kind == "block",
                receives_serve=served_at is not None
                and index == 1
                and mark.frame - served_at <= RECEPTION_SECONDS * seen.fps,
                previous=previous,
                same_side=played_from != "unknown" and hitter.player.court_side == played_from,
            )
            if label == "serving":
                served_at = mark.frame
            side = next_side(hitter.player.court_side, label)
        touches.append(_Touch(mark, hitter, action, label))
    return touches


def _is_attack(mark: TouchMark, attack: Attack, *, opens_rally: bool) -> bool:
    if mark.kind is not None:
        return mark.kind == "spike"
    return not opens_rally and attack.chance > THRESHOLD


def _find_hitter(
    marks: Sequence[TouchMark],
    index: int,
    seen: InferenceResult,
    *,
    known: int | None,
    radius: int,
    known_radius: int,
    side: CourtSide,
    after_attack: bool,
) -> HitAssociation:
    """Find who hit the ball between the touches before and after; `known` is told by the rally."""
    mark = marks[index]
    hitter = associate_hit(
        anchor_frame=mark.frame,
        previous_anchor_frame=marks[index - 1].frame if index > 0 else -1,
        next_anchor_frame=marks[index + 1].frame if index + 1 < len(marks) else seen.frame_count,
        is_terminal=mark.point is not None and mark.point.is_terminal,
        balls=seen.balls,
        players=seen.players if known is None else _only(seen.players, known),
        actions=seen.actions,
        poses=seen.poses,
        frame_width=seen.frame_width,
        frame_height=seen.frame_height,
        action_search_radius=radius,
        expected_side=side,
        after_attack=after_attack,
    )
    if known is None:
        return hitter
    return with_known_hitter(
        hitter,
        track=known,
        anchor_frame=mark.frame,
        balls=seen.balls,
        players=seen.players,
        radius=known_radius,
    )


def _only(
    players: dict[int, tuple[PlayerObservation, ...]], track: int
) -> dict[int, tuple[PlayerObservation, ...]]:
    """Leave one player on the court, who is known to have played the ball."""
    return {
        frame: tuple(item for item in items if item.track_id == track)
        for frame, items in players.items()
    }


def _action_of(
    hitter: HitAssociation, frame: int, seen: InferenceResult, *, radius: int, fallback_radius: int
) -> ActionObservation | None:
    if hitter.player is None:
        return None
    return contact_action(
        seen.actions,
        frame=frame,
        track=hitter.player.source_track_id,
        radius=radius,
        fallback_radius=fallback_radius,
    )


def _describe(
    index: int, touch: _Touch, seen: InferenceResult, homographies: Homographies, source: str
) -> dict[str, Any]:
    mark, hitter = touch.mark, touch.hitter
    flags = [hitter.mode]
    if mark.point is None:
        flags.append("trajectory_contact_proposal")
    if mark.kind is not None and in_doubt(
        mark.kind, mark.confidence, _actions_of_hitter(touch, seen)
    ):
        flags.append("touch_in_doubt")
    action = None
    if touch.action is not None:
        action = {
            "label": touch.label,
            **ACTION_TAXONOMY,
            "confidence": touch.action.confidence,
            "attributes": {"source": source, "model_label": touch.action.label},
        }
    event = contact_event(
        mark,
        hitter,
        index=index,
        action=action,
        place=_place(hitter, seen, homographies),
        flags=flags,
    )
    event["extensions"]["hitter_association"] = hitter.evidence
    return event


def _place(
    hitter: HitAssociation, seen: InferenceResult, homographies: Homographies
) -> dict[str, Any] | None:
    """Tell where on the court the ball was hit: at the hitter, or else below the ball."""
    player, ball, frame = hitter.player, hitter.ball, hitter.observation_frame
    if player is not None and player.court_pos is not None:
        return {
            "track_id": player.track_id,
            "basis": "player_footprint_proxy",
            "court_pos": {"x": player.court_pos[0], "y": player.court_pos[1]},
            "confidence": 0.85,
        }
    if ball is None:
        return None
    floor = ball_on_floor(
        ball,
        ball.frame_index if frame is None else frame,
        homographies,
        size=(seen.frame_width, seen.frame_height),
    )
    if floor is None:
        return None
    return {
        "track_id": None,
        "basis": "terminal_projection",
        "court_pos": {"x": floor[0], "y": floor[1]},
        "confidence": 0.65,
    }


def _actions_of_hitter(touch: _Touch, seen: InferenceResult) -> set[str]:
    """Collect what the perception model saw the hitter do around a touch."""
    if touch.hitter.player is None:
        return set()
    at, reach = touch.mark.frame, round(0.12 * seen.fps)
    track = touch.hitter.player.source_track_id
    return {
        action.label
        for frame in range(at - reach, at + reach + 1)
        if (action := seen.actions.get((frame, track)))
    }
