"""Put the result of an analysis into the form in which it leaves the engine."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from itertools import pairwise
from typing import Any
from uuid import uuid4

from volleyball_monitoring_ai import (
    AIJobRequest,
    AnalysisDataBundle,
    AnalysisDomainData,
    build_analysis_data,
    validate_passthrough,
)

from .ball.correction import CorrectedBall
from .ball.physics import stretches
from .court.ground import court_sides
from .perception.result import InferenceResult
from .players.jersey_numbers import JerseyNumber
from .records import ActionObservation, CourtFrame, PlayerObservation
from .touches.events import ACTION_TAXONOMY


def analysis_domain(
    job: AIJobRequest,
    seen: InferenceResult,
    events: list[dict[str, Any]],
    *,
    version: str,
    numbers: Sequence[JerseyNumber],
    corrected: CorrectedBall | None,
) -> AnalysisDomainData:
    """Write down who played, every touch and the ways between them."""
    tracks, paths = _tracks(seen.players), _paths(events)
    extensions = _extensions(seen, numbers)
    if corrected is not None:
        extensions["ball_trajectory_3d"] = _trajectory(corrected)
    domain = AnalysisDomainData.model_validate(
        {
            "schema_version": "1.0.0",
            "analysis_id": str(uuid4()),
            "analysis_version": version,
            "ai_job_id": job.ai_job_id,
            "rally_submission_id": job.rally_submission_id,
            "rally_id": job.rally_id,
            "match_id": job.match_id,
            "annotation_revision": job.annotation_revision,
            "clip_asset_id": job.clip.clip_asset_id,
            "input_clip_sha256": job.clip.sha256,
            "producer": {
                "name": "volleyball-analysis-engine",
                "build_id": version,
                "sdk_version": "0.5.0",
            },
            "tracks": tracks,
            "contact_events": events,
            "path_segments": paths,
            "summary": {
                "track_count": len(tracks),
                "contact_event_count": len(events),
                "path_segment_count": len(paths),
                "unresolved_event_count": sum(
                    event["association_state"] in {"ambiguous", "unresolved"} for event in events
                ),
                "multiple_event_count": 0,
                "warnings": [],
            },
            "extensions": extensions,
        }
    )
    validate_passthrough(job, domain)
    return domain


def analysis_bundle(
    job: AIJobRequest, domain: AnalysisDomainData, seen: InferenceResult
) -> AnalysisDataBundle:
    """Pack the analysis together with what was seen in every frame."""
    data = build_analysis_data(
        job,
        domain=domain,
        frame_records=_frame_records(seen.players, seen.actions),
        ball_positions={
            frame: {"x": ball.frame_pos[0], "y": ball.frame_pos[1], "confidence": ball.confidence}
            for frame, ball in seen.balls.items()
        },
        court_keypoints=_court_keypoints(seen.courts, size=(seen.frame_width, seen.frame_height)),
        action_taxonomy_id=ACTION_TAXONOMY["taxonomy_id"],
        action_taxonomy_version=ACTION_TAXONOMY["taxonomy_version"],
    )
    return AnalysisDataBundle(domain=domain, analysis_data_bytes=data)


def _extensions(
    seen: InferenceResult,
    numbers: Sequence[JerseyNumber],
) -> dict[str, Any]:
    told = seen.metadata
    return {
        "inference_source": "canonical_clip",
        "court_detection": told.get("court_detector", "unknown"),
        "tracking": told.get("tracker", "unknown"),
        "action_source": told.get("action_source", "unknown"),
        "group_activity": {
            "status": "stored_not_interpreted",
            "taxonomy": told.get("group_activity_taxonomy"),
            "frames": [
                {
                    "frame_index": frame,
                    "label": activity.label,
                    "confidence": activity.confidence,
                }
                for frame, activity in sorted(seen.group_activities.items())
            ],
        },
        "provider_metadata": told,
        # Always the same number: a clip that was not seen frame by frame is refused.
        "decoded_source_frame_count": seen.frame_count,
        "canonical_frame_count": seen.frame_count,
        "provider_work_boundary": "base-analysis-without-identity",
        "jersey_numbers": [asdict(item) for item in numbers],
    }


def _trajectory(corrected: CorrectedBall) -> dict[str, Any]:
    flight = corrected.flight
    return {
        **flight.metadata,
        "axes": ["frame_index", "along_court_m", "across_court_m", "height_m"],
        "frames": [
            [frame, *(round(value, 2) for value in position)]
            for frame, position in sorted(flight.positions.items())
        ],
        # First and last frame of every stretch that no picture shows.
        "calculated": [list(stretch) for stretch in stretches(corrected.calculated)],
    }


def _tracks(players: Mapping[int, tuple[PlayerObservation, ...]]) -> list[dict[str, Any]]:
    sides = court_sides(players)
    observations: dict[int, list[PlayerObservation]] = defaultdict(list)
    for people in players.values():
        for player in people:
            observations[player.track_id].append(player)
    tracks: list[dict[str, Any]] = []
    for track, sightings in sorted(observations.items()):
        frames = [player.frame_index for player in sightings]
        sure = [player.confidence for player in sightings if player.confidence is not None]
        tracks.append(
            {
                "track_id": track,
                "court_side": sides[track],
                "first_frame_index": str(min(frames)),
                "last_frame_index": str(max(frames)),
                "mean_confidence": sum(sure) / len(sure) if sure else None,
                "metadata": {
                    "identity_basis": "run_local_tracker_id",
                    "source_track_ids": sorted({player.source_track_id for player in sightings}),
                },
            }
        )
    return tracks


def _paths(events: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Join every touch to the next one."""
    paths: list[dict[str, Any]] = []
    for index, (start, end) in enumerate(pairwise(events)):
        first = start["representative_court_positions"]
        last = end["representative_court_positions"]
        paths.append(
            {
                "sequence_index": index,
                "start_key_point_id": start["key_point_id"],
                "end_key_point_id": end["key_point_id"],
                "start_frame_index": start["anchor_frame_index"],
                "end_frame_index": end["anchor_frame_index"],
                "start_court_positions": first,
                "end_court_positions": last,
                "render_state": "complete" if first and last else "unavailable",
                "is_terminal_segment": bool(end["is_terminal"]),
                "quality_flags": ["canonical_anchor_frames"],
            }
        )
    return paths


def _frame_records(
    players: Mapping[int, tuple[PlayerObservation, ...]],
    actions: Mapping[tuple[int, int], ActionObservation],
) -> list[dict[str, Any]]:
    def record(frame: int, player: PlayerObservation) -> dict[str, Any]:
        action = actions.get((frame, player.source_track_id))
        return {
            "track_id": player.track_id,
            "confidence": player.confidence,
            **player.wire_place(),
            "action_label": None if action is None else action.label,
            "action_confidence": None if action is None else action.confidence,
        }

    return [
        {"frame_index": frame, "players": [record(frame, player) for player in people]}
        for frame, people in players.items()
    ]


def _court_keypoints(
    courts: Mapping[int, CourtFrame], *, size: tuple[int, int]
) -> dict[int, list[dict[str, Any]]]:
    return {
        frame: [
            {
                "keypoint_id": point.index,
                "frame_pos": {
                    "x": point.frame_pos_px[0] / size[0],
                    "y": point.frame_pos_px[1] / size[1],
                },
                "confidence": point.confidence,
            }
            for point in court.keypoints
            if point.frame_pos_px is not None
        ]
        for frame, court in sorted(courts.items())
        if court.available
    }
