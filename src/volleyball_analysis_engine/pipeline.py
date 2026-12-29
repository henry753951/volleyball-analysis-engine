"""Model-backed analysis pipeline with canonical frame alignment."""

from __future__ import annotations

import logging
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace
from functools import partial
from itertools import pairwise
from math import dist, hypot, inf
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Any, cast
from uuid import NAMESPACE_URL, uuid4, uuid5

import numpy as np
from numpy.typing import NDArray
from volleyball_monitoring_ai import (
    AIJobRequest,
    AnalysisDataBundle,
    AnalysisDomainData,
    build_analysis_data,
    validate_passthrough,
)
from volleyball_monitoring_ai.models import KeyPointInput

from .artifacts import write_inference_artifacts
from .association import HitAssociation, associate_hit, hand_distance, with_known_hitter
from .attack_reader import THRESHOLD as ATTACK_THRESHOLD
from .attack_reader import AttackReader
from .ball_correction import CorrectedBall, correct_ball
from .ball_flight import detect_flight_contacts
from .ball_physics import stretches
from .contact_detection import MIN_BALL_CONFIDENCE
from .evidence_artifacts import AnalysisEvidenceArtifacts, build_analysis_evidence_artifacts
from .fixed_court import CourtMatch
from .geometry import estimate_homography, project_normalized_frame_point
from .ground_position import grounded_players, settle_court_positions
from .hit_type import (
    RECEPTION_SECONDS,
    BallMotion,
    first_touch_in_play,
    is_serve,
    is_touch,
    likely_touch,
    measure_ball_motion,
    next_side,
    no_attack,
    refine_hit_type,
)
from .inference import InferenceResult, ObservationProvider
from .jersey_numbers import JerseyNumber, JerseyNumberFinder
from .launch_speed import Place, launch_speed
from .match_ball import match_ball
from .mono_ball import BallFlight, Hit, MonoBall, nearby_hits
from .opening import ball_from_other_end, is_at_end_line
from .records import (
    ActionObservation,
    BallObservation,
    CourtFrame,
    CourtSide,
    FrameObservation,
    PersonPoseObservation,
    PlayerObservation,
)
from .touch_finder import FoundTouch, find_touches, in_doubt
from .touch_signs import TouchSigns

ProgressReporter = Callable[[float, str], None]
COURT_SIDE_DEADBAND = 0.04
SAME_BALL = 0.1
"""Share of the width of the picture: two sightings this close in a few frames are one ball."""
MIN_COURT_SIDE_OBSERVATIONS = 5
MIN_COURT_SIDE_SHARE = 0.65


LOGGER = logging.getLogger(__name__)
LIFT_ATTEMPTS = 2
SERVER_MARGIN = 0.02
"""Share of the court length a player must stand behind the end line to be the server."""
SERVER_DISTANCE_M = 3.0


def _noop_progress(_progress: float, _stage: str) -> None:
    """Accept progress updates when no reporter was supplied."""


def resolve_track_court_sides(frames: list[FrameObservation]) -> dict[int, str]:
    """Resolve a stable side while abstaining through court jitter and short tracks."""
    counts: dict[int, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for frame in frames:
        for player in frame.players:
            if player.court_pos is None:
                counts[player.track_id]["unknown"] += 1
            elif player.court_pos[0] < 0.5 - COURT_SIDE_DEADBAND:
                counts[player.track_id]["left"] += 1
            elif player.court_pos[0] > 0.5 + COURT_SIDE_DEADBAND:
                counts[player.track_id]["right"] += 1
            else:
                counts[player.track_id]["unknown"] += 1
    resolved: dict[int, str] = {}
    for track_id, side_counts in counts.items():
        left_count = side_counts["left"]
        right_count = side_counts["right"]
        usable = left_count + right_count
        leading = max(left_count, right_count)
        if usable < MIN_COURT_SIDE_OBSERVATIONS or leading / usable < MIN_COURT_SIDE_SHARE:
            resolved[track_id] = "unknown"
        else:
            resolved[track_id] = "left" if left_count > right_count else "right"
    return resolved


BALL_ACTIONS = {
    "serving": "serving",
    "setting": "setting",
    "digging": "digging",
    "spiking": "spiking",
    "blocking": "blocking",
    # A player who falls while touching the ball is digging it.
    "falling": "digging",
}
"""Actions that can touch the ball, and the hit type each one stands for."""


@dataclass(frozen=True, slots=True)
class PipelineConfig:
    """Geometry and association thresholds independent of a specific model backend."""

    court_confidence_threshold: float = 0.25
    association_search_seconds: float = 0.25
    hit_type_seconds: float = 0.1
    """The hitter's action counts this long before and after the contact."""


@dataclass(frozen=True, slots=True)
class _EventSpec:
    anchor: int
    key_point_id: str
    source_key_point_id: str | None
    anchor_origin: str
    marker_kind: str
    is_terminal: bool
    detection_confidence: float | None
    point: KeyPointInput | None
    detection: dict[str, str | float] | None
    kind: str | None = None
    """What the touch finder saw: serve, spike, block or other."""


@dataclass(frozen=True, slots=True)
class AnalysisProviderWorkResult:
    """AnalysisData and every immutable output required by Provider Work v2."""

    bundle: AnalysisDataBundle
    evidence: AnalysisEvidenceArtifacts


@dataclass(frozen=True, slots=True)
class _AnalysisExecution:
    bundle: AnalysisDataBundle
    evidence: AnalysisEvidenceArtifacts | None


# Where a serve or an attack is hit, and how well the floor under the players tells it.
HAND_HEIGHT_M = 2.75
HITTER_SIGMA = (0.6, 0.6, 0.35)
RECEIVER_SIGMA = (1.0, 1.0, 0.7)


def _hit_of(event: Mapping[str, Any]) -> tuple[str | None, tuple[float, float] | None]:
    """Return what a touch was and where on the court the player stood (along, across)."""
    actors = cast("list[dict[str, Any]]", event["actors"])
    if not actors:
        return None, None
    action = cast("dict[str, Any] | None", actors[0].get("action"))
    place = cast("dict[str, float] | None", actors[0].get("court_pos"))
    return (
        None if action is None else str(action["label"]),
        None if place is None else (place["x"], place["y"]),
    )


SERVE_APART_S = 0.25


def _only(
    players: dict[int, tuple[PlayerObservation, ...]], track: int
) -> dict[int, tuple[PlayerObservation, ...]]:
    """Leave one player on the court, who is known to have played the ball."""
    return {
        frame: tuple(item for item in items if item.track_id == track)
        for frame, items in players.items()
    }


def _at_hand(inferred: InferenceResult, frames: Iterable[int]) -> float:
    """Return how close the ball comes to a hand of anybody in these frames."""
    ratio = inferred.frame_width / inferred.frame_height
    reaches = [
        found[0]
        for frame in frames
        for pose in inferred.poses.get(frame, ())
        if (found := hand_distance(inferred.balls[frame], pose, ratio)) is not None
    ]
    return min(reaches, default=inf)


class AnalysisPipeline:
    """Produce one contract-valid AnalysisData artifact for an incoming job."""

    def __init__(
        self,
        provider: ObservationProvider,
        config: PipelineConfig | None = None,
        mono: MonoBall | None = None,
        numbers: JerseyNumberFinder | None = None,
    ) -> None:
        """Configure one reusable model-backed analysis pipeline."""
        self.provider = provider
        self.mono = mono
        self.numbers = numbers
        self.config = config or PipelineConfig()
        # Both models keep state while they work, so each takes one rally at a time.
        self._watching = Lock()
        self._lifting = Lock()
        self.model_name = str(getattr(provider, "source_name", "volleyball-multitask-v2"))
        self.analysis_version = f"{self.model_name}-contact-0.9.0"

    def prepare(self, report: ProgressReporter | None = None) -> None:
        """Load persistent model state before accepting a worker lease."""
        prepare = getattr(self.provider, "prepare", None)
        if callable(prepare):
            prepare(report or _noop_progress)
        if self.mono is not None:
            self.mono.prepare()

    def analyze(
        self,
        job: AIJobRequest,
        clip_path: Path,
        report: ProgressReporter | None = None,
        artifact_dir: Path | None = None,
    ) -> AnalysisDataBundle:
        """Run the offline AnalysisData-only entrypoint without identity matching."""
        return self._analyze(
            job,
            clip_path,
            report=report,
            artifact_dir=artifact_dir,
            include_evidence=False,
        ).bundle

    def analyze_provider_work(
        self,
        job: AIJobRequest,
        clip_path: Path,
        report: ProgressReporter | None = None,
        artifact_dir: Path | None = None,
        court: CourtMatch | None = None,
    ) -> AnalysisProviderWorkResult:
        """Run base analysis and emit independently reusable every-frame evidence."""
        execution = self._analyze(
            job,
            clip_path,
            report=report,
            artifact_dir=artifact_dir,
            include_evidence=True,
            court=court,
        )
        if execution.evidence is None:
            message = "provider analysis did not create required evidence"
            raise RuntimeError(message)
        return AnalysisProviderWorkResult(bundle=execution.bundle, evidence=execution.evidence)

    def _analyze(  # noqa: PLR0915
        self,
        job: AIJobRequest,
        clip_path: Path,
        *,
        report: ProgressReporter | None,
        artifact_dir: Path | None,
        include_evidence: bool,
        court: CourtMatch | None = None,
    ) -> _AnalysisExecution:
        """Analyze one canonical clip while preserving every immutable anchor."""
        reporter: ProgressReporter = report or _noop_progress
        queued = perf_counter()
        shares = getattr(self.provider, "shares_the_card", False)
        with nullcontext() if shares else self._watching:
            start = perf_counter()
            inferred = (
                self.provider.infer(clip_path, job, reporter)
                if court is None
                else self.provider.infer(clip_path, job, reporter, court=court)
            )
        model_end = perf_counter()
        start += float(inferred.metadata.get("timing", {}).get("queue_seconds", 0.0))
        source_last_frame = inferred.frame_count - 1
        inferred = self._with_match_ball(
            inferred,
            [
                self._map_frame(
                    int(point.clip_frame_index),
                    int(job.clip.video.total_frames) - 1,
                    inferred.frame_count,
                )
                for point in job.key_points
            ],
        )
        destination_frames = int(job.clip.video.total_frames)
        if destination_frames < 1:
            msg = "canonical clip must contain at least one frame"
            raise ValueError(msg)

        reporter(0.72, "court_projection")
        has_ground = inferred.metadata.get("ground_source") in {"perframe", "marked"}
        source_players, airborne = (
            (inferred.players, set[tuple[int, int]]())
            if has_ground
            else grounded_players(inferred.players, fps=inferred.fps)
        )
        frames, homographies = self._project_frames(
            source_players,
            inferred.courts,
            preserve_ground=has_ground and court is None,
            source_last_frame=source_last_frame,
            destination_frames=destination_frames,
            frame_width=inferred.frame_width,
            frame_height=inferred.frame_height,
        )
        if not has_ground:
            frames = settle_court_positions(
                frames,
                {
                    (self._map_frame(frame, source_last_frame, destination_frames), track_id)
                    for frame, track_id in airborne
                },
            )
        balls = self._map_balls(inferred.balls, source_last_frame, destination_frames)
        actions = self._map_actions(inferred.actions, source_last_frame, destination_frames)
        poses = self._map_poses(inferred.poses, source_last_frame, destination_frames)

        players_by_frame = {frame.frame_index: frame.players for frame in frames}

        reporter(0.82, "hit_association")
        events, contact_suggestions = self._build_events(
            job,
            balls,
            players_by_frame,
            homographies,
            actions=actions,
            poses=poses,
            phases={
                self._map_frame(frame, source_last_frame, destination_frames): phase
                for frame, phase in inferred.ball_phases.items()
            },
            groups={
                self._map_frame(frame, source_last_frame, destination_frames): activity.label
                for frame, activity in inferred.group_activities.items()
            },
            frame_width=inferred.frame_width,
            frame_height=inferred.frame_height,
        )
        reporter(0.84, "jersey_numbers")
        wait_for_lift = perf_counter()
        with self._lifting:
            read_start = perf_counter()
            numbers = self._read_numbers(clip_path, inferred)
            reporter(0.85, "ball_3d")
            lift_start = perf_counter()
            flight = self._lift_ball(clip_path, inferred, nearby_hits(events, players_by_frame))
        LOGGER.info(
            "analysis job=%s model=%s model_queue_s=%.3f perception_s=%.3f "
            "projection_contacts_s=%.3f lift_queue_s=%.3f jersey_s=%.3f mono_s=%.3f",
            job.ai_job_id,
            self.model_name,
            start - queued,
            model_end - start,
            wait_for_lift - model_end,
            read_start - wait_for_lift,
            lift_start - read_start,
            perf_counter() - lift_start,
        )

        def source_of(frame: int) -> int:
            return self._map_frame(frame, destination_frames - 1, inferred.frame_count)

        if not job.key_points:
            self._complete_opening(
                job,
                events,
                flight,
                players_by_frame,
                source_frame=source_of,
                clip_frame=lambda frame: self._map_frame(
                    frame, source_last_frame, destination_frames
                ),
            )
        corrected = (
            None if flight is None else self._correct_ball(events, flight, inferred, source_of)
        )
        if flight is not None and corrected is not None:
            flight = corrected.flight
            self._add_flight(events, corrected, source_of)
            self._add_launches(events, corrected, inferred, source_of)
            dead = self._dead_from(events, corrected, source_of)
            balls = self._followed_in_picture(
                balls,
                corrected,
                dead,
                source_of,
                size=(inferred.frame_width, inferred.frame_height),
            )
        tracks = self._build_tracks(frames)
        paths = self._build_paths(events)

        reporter(0.87, "building_wire_artifacts")
        analysis_id = str(uuid4())
        unresolved = sum(
            event["association_state"] in {"ambiguous", "unresolved"} for event in events
        )
        group_activity_by_frame = {
            self._map_frame(source_frame, source_last_frame, destination_frames): {
                "label": activity.label,
                "confidence": activity.confidence,
            }
            for source_frame, activity in sorted(inferred.group_activities.items())
        }
        extensions: dict[str, object] = {
            "inference_source": "canonical_clip",
            "court_detection": inferred.metadata.get("court_detector", "unknown"),
            "tracking": inferred.metadata.get("tracker", "unknown"),
            "action_source": inferred.metadata.get("action_source", "unknown"),
            "group_activity": {
                "status": "stored_not_interpreted",
                "taxonomy": inferred.metadata.get("group_activity_taxonomy"),
                "frames": [
                    {"frame_index": frame_index, **value}
                    for frame_index, value in sorted(group_activity_by_frame.items())
                ],
            },
            "provider_metadata": inferred.metadata,
            "contact_suggestions": contact_suggestions,
            "decoded_source_frame_count": source_last_frame + 1,
            "canonical_frame_count": destination_frames,
            "provider_work_boundary": "base-analysis-without-identity",
        }
        extensions["jersey_numbers"] = [asdict(item) for item in numbers]
        if flight is not None:
            extensions["ball_trajectory_3d"] = {
                **flight.metadata,
                "axes": ["frame_index", "along_court_m", "across_court_m", "height_m"],
                "frames": [
                    [
                        self._map_frame(frame, source_last_frame, destination_frames),
                        *(round(value, 2) for value in position),
                    ]
                    for frame, position in sorted(flight.positions.items())
                ],
                # First and last frame of every stretch that no picture shows.
                "calculated": [
                    [
                        self._map_frame(first, source_last_frame, destination_frames),
                        self._map_frame(last, source_last_frame, destination_frames),
                    ]
                    for first, last in stretches(corrected.calculated if corrected else ())
                ],
            }
        domain = AnalysisDomainData.model_validate(
            {
                "schema_version": "1.0.0",
                "analysis_id": analysis_id,
                "analysis_version": self.analysis_version,
                "ai_job_id": job.ai_job_id,
                "rally_submission_id": job.rally_submission_id,
                "rally_id": job.rally_id,
                "match_id": job.match_id,
                "annotation_revision": job.annotation_revision,
                "clip_asset_id": job.clip.clip_asset_id,
                "input_clip_sha256": job.clip.sha256,
                "producer": {
                    "name": "volleyball-analysis-engine",
                    "build_id": self.analysis_version,
                    "sdk_version": "0.5.0",
                },
                "tracks": tracks,
                "contact_events": events,
                "path_segments": paths,
                "summary": {
                    "track_count": len(tracks),
                    "contact_event_count": len(events),
                    "path_segment_count": len(paths),
                    "unresolved_event_count": unresolved,
                    "multiple_event_count": 0,
                    "warnings": [],
                },
                "extensions": extensions,
            }
        )
        validate_passthrough(job, domain)
        if artifact_dir is not None:
            reporter(0.91, "writing_visual_v5_artifacts")
            write_inference_artifacts(
                output_dir=artifact_dir,
                clip_path=clip_path,
                job=job,
                domain=domain,
                frames=frames,
                balls=balls,
                courts=inferred.courts,
                actions=actions,
                fps=inferred.fps,
                frame_width=inferred.frame_width,
                frame_height=inferred.frame_height,
            )
        analysis_data = build_analysis_data(
            job,
            domain=domain,
            frame_records=self._analysis_frame_records(frames, actions),
            ball_positions={
                frame_index: {
                    "x": ball.frame_pos[0],
                    "y": ball.frame_pos[1],
                    "confidence": ball.confidence,
                }
                for frame_index, ball in balls.items()
            },
            court_keypoints=self._analysis_court_keypoints(
                inferred.courts,
                source_last_frame=source_last_frame,
                destination_frames=destination_frames,
                frame_width=inferred.frame_width,
                frame_height=inferred.frame_height,
            ),
            action_taxonomy_id="volleyball-inference-sdk.actions",
            action_taxonomy_version="2.0",
        )
        evidence: AnalysisEvidenceArtifacts | None = None
        if include_evidence:
            raw_pose_recipe = inferred.metadata.get("person_pose_recipe")
            candidate_recipe = (
                cast("dict[object, object]", raw_pose_recipe)
                if isinstance(raw_pose_recipe, dict)
                else {}
            )
            if not candidate_recipe or not all(
                isinstance(key, str) and isinstance(value, str)
                for key, value in candidate_recipe.items()
            ):
                message = "Provider Work analysis requires an immutable person pose recipe"
                raise ValueError(message)
            pose_recipe = {
                key: value
                for key, value in candidate_recipe.items()
                if isinstance(key, str) and isinstance(value, str)
            }
            evidence = build_analysis_evidence_artifacts(
                job=job,
                analysis_run_id=analysis_id,
                analysis_data_bytes=analysis_data,
                poses=poses,
                pose_recipe=pose_recipe,
            )
        reporter(0.98, "analysis_data_ready")
        return _AnalysisExecution(
            bundle=AnalysisDataBundle(domain=domain, analysis_data_bytes=analysis_data),
            evidence=evidence,
        )

    def _project_frames(
        self,
        source_players: dict[int, tuple[PlayerObservation, ...]],
        source_courts: dict[int, Any],
        *,
        source_last_frame: int,
        destination_frames: int,
        frame_width: int,
        frame_height: int,
        preserve_ground: bool = False,
    ) -> tuple[list[FrameObservation], dict[int, NDArray[np.float64]]]:
        mapped: dict[int, FrameObservation] = {}
        homographies: dict[int, NDArray[np.float64]] = {}
        for source_frame in sorted(source_players):
            destination_frame = self._map_frame(
                source_frame,
                source_last_frame,
                destination_frames,
            )
            court_frame = source_courts.get(source_frame)
            homography = (
                None
                if court_frame is None
                else estimate_homography(
                    court_frame,
                    confidence_threshold=self.config.court_confidence_threshold,
                )
            )
            if homography is not None:
                homographies[destination_frame] = homography
            players = tuple(
                PlayerObservation(
                    frame_index=destination_frame,
                    source_track_id=player.source_track_id,
                    track_id=player.track_id,
                    frame_bbox=player.frame_bbox,
                    frame_foot_pos=player.frame_foot_pos,
                    court_pos=(
                        player.court_pos
                        if homography is None or (preserve_ground and player.court_pos is not None)
                        else project_normalized_frame_point(
                            player.frame_foot_pos,
                            homography,
                            frame_width=frame_width,
                            frame_height=frame_height,
                        )
                    ),
                    confidence=player.confidence,
                )
                for player in source_players[source_frame]
            )
            mapped[destination_frame] = FrameObservation(
                frame_index=destination_frame,
                players=players,
                homography_available=homography is not None,
            )
        return [mapped[index] for index in sorted(mapped)], homographies

    @classmethod
    def _map_balls(
        cls,
        source: dict[int, BallObservation],
        source_last_frame: int,
        destination_frames: int,
    ) -> dict[int, BallObservation]:
        mapped: dict[int, BallObservation] = {}
        for source_frame, ball in source.items():
            frame_index = cls._map_frame(source_frame, source_last_frame, destination_frames)
            mapped[frame_index] = BallObservation(
                frame_index=frame_index,
                frame_pos=ball.frame_pos,
                confidence=ball.confidence,
            )
        return mapped

    @classmethod
    def _map_actions(
        cls,
        source: dict[tuple[int, int], ActionObservation],
        source_last_frame: int,
        destination_frames: int,
    ) -> dict[tuple[int, int], ActionObservation]:
        """Map provider frames into the canonical clip frame domain."""
        mapped: dict[tuple[int, int], ActionObservation] = {}
        for (source_frame, track_id), action in source.items():
            frame_index = cls._map_frame(source_frame, source_last_frame, destination_frames)
            candidate = ActionObservation(
                frame_index=frame_index,
                track_id=track_id,
                label=action.label,
                confidence=action.confidence,
            )
            key = (frame_index, track_id)
            previous = mapped.get(key)
            if previous is None or (candidate.confidence or 0.0) > (previous.confidence or 0.0):
                mapped[key] = candidate
        return mapped

    @classmethod
    def _map_poses(
        cls,
        source: dict[int, tuple[PersonPoseObservation, ...]],
        source_last_frame: int,
        destination_frames: int,
    ) -> dict[int, tuple[PersonPoseObservation, ...]]:
        """Map evidence without interpolating or inventing a missing observation."""
        mapped: dict[int, tuple[PersonPoseObservation, ...]] = dict.fromkeys(
            range(destination_frames), ()
        )
        selected_distance: dict[int, float] = {}
        for source_frame, observations in sorted(source.items()):
            frame_index = cls._map_frame(
                source_frame,
                source_last_frame,
                destination_frames,
            )
            ideal_source = (
                0.0
                if destination_frames <= 1
                else frame_index * source_last_frame / (destination_frames - 1)
            )
            distance = abs(source_frame - ideal_source)
            if distance >= selected_distance.get(frame_index, float("inf")):
                continue
            selected_distance[frame_index] = distance
            mapped[frame_index] = tuple(
                replace(observation, frame_index=frame_index) for observation in observations
            )
        return mapped

    @staticmethod
    def _map_frame(frame: int, source_last_frame: int, destination_frames: int) -> int:
        if source_last_frame <= 0 or destination_frames <= 1:
            return 0
        return min(
            destination_frames - 1,
            max(0, round(frame * (destination_frames - 1) / source_last_frame)),
        )

    def _build_events(  # noqa: PLR0915
        self,
        job: AIJobRequest,
        balls: dict[int, BallObservation],
        players: dict[int, tuple[PlayerObservation, ...]],
        homographies: dict[int, NDArray[np.float64]],
        *,
        actions: dict[tuple[int, int], ActionObservation],
        poses: dict[int, tuple[PersonPoseObservation, ...]],
        phases: Mapping[int, str] | None = None,
        groups: Mapping[int, str] | None = None,
        frame_width: int,
        frame_height: int,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        events: list[dict[str, Any]] = []
        total_frames = int(job.clip.video.total_frames)
        fps = int(job.clip.video.fps.num) / int(job.clip.video.fps.den)
        action_search_radius = max(3, round(fps * self.config.association_search_seconds))
        hit_type_radius = max(2, round(fps * self.config.hit_type_seconds))

        motion_at = partial(
            self._ball_motion, balls, fps=fps, aspect_ratio=frame_width / frame_height
        )
        human_specs = [
            _EventSpec(
                anchor=int(point.clip_frame_index),
                key_point_id=point.key_point_id,
                source_key_point_id=point.key_point_id,
                anchor_origin="human_anchor",
                marker_kind=point.marker_kind,
                is_terminal=point.is_terminal,
                detection_confidence=None,
                point=point,
                detection=None,
            )
            for point in job.key_points
        ]
        first_anchor, last_anchor = self._rally_span(job)
        found = (
            find_touches(
                TouchSigns(
                    balls=balls,
                    players=players,
                    poses=poses,
                    actions=actions,
                    phases=phases,
                    groups=groups or {},
                    count=total_frames,
                    fps=fps,
                    aspect_ratio=frame_width / frame_height,
                ),
                first=first_anchor,
                last=last_anchor,
            )
            if phases and not human_specs
            else None
        )
        proposal_specs = (
            []
            if human_specs
            else self._proposed_contacts(
                job,
                balls,
                first_anchor,
                last_anchor,
                fps=fps,
                aspect_ratio=frame_width / frame_height,
                found=found,
            )
        )
        human_anchors = sorted(spec.anchor for spec in human_specs)
        contact_suggestions: list[dict[str, Any]] = []
        toucher: dict[str, int] = {}
        for spec in proposal_specs:
            previous_anchor = max(
                (anchor for anchor in human_anchors if anchor < spec.anchor),
                default=-1,
            )
            next_anchor = min(
                (anchor for anchor in human_anchors if anchor > spec.anchor),
                default=total_frames,
            )
            association = associate_hit(
                anchor_frame=spec.anchor,
                previous_anchor_frame=previous_anchor,
                next_anchor_frame=next_anchor,
                is_terminal=False,
                balls=balls,
                players=players,
                actions=actions,
                poses=poses,
                frame_width=frame_width,
                frame_height=frame_height,
                action_search_radius=action_search_radius,
            )
            actor = self._actor(
                association.player,
                association.observation_frame,
                association.confidence,
            )
            action = (
                None
                if association.player is None
                else self.contact_action(
                    actions,
                    frame_index=association.observation_frame,
                    track_id=association.player.source_track_id,
                    radius=action_search_radius,
                )
            )
            # The ball also turns when it hits the floor, the net or a bystander. Somebody next to
            # it only counts as the hitter when the model saw them play the ball.
            plays_ball = action is not None and action.label in BALL_ACTIONS
            validated = spec.kind is not None or (
                actor is not None
                and (plays_ball or not actions)
                and is_touch(motion_at(spec.anchor, association), association.hand_distance)
            )
            if validated and association.player is not None:
                toucher[spec.key_point_id] = association.player.track_id
            contact_suggestions.append(
                {
                    "frame_index": str(spec.anchor),
                    "confidence": spec.detection_confidence,
                    "marker_kind": spec.marker_kind,
                    "validation_state": (
                        "player_contact_supported" if validated else "trajectory_only"
                    ),
                    "resolved_frame_index": (
                        None
                        if association.observation_frame is None
                        else str(association.observation_frame)
                    ),
                    "association_mode": association.mode,
                    "association_confidence": association.confidence,
                    "association_evidence": association.evidence,
                    "actor": actor,
                    "detection": spec.detection,
                }
            )
        validated_proposals = [
            spec for spec in proposal_specs if spec.kind is not None or spec.key_point_id in toucher
        ]
        # An explicit contact list is an operator override. Boundary-only jobs
        # receive physics proposals; jobs carrying any preserved/manual contact
        # keep that exact sequence and do not silently add new AI contacts.
        specs = human_specs or validated_proposals
        specs.sort(key=lambda item: (item.anchor, item.anchor_origin != "human_anchor"))
        if not human_specs and found is None:
            touches = [(spec.anchor / fps, toucher[spec.key_point_id]) for spec in specs]
            specs = specs[first_touch_in_play(touches) :]
        reader = (
            AttackReader(
                balls=balls,
                players=players,
                poses=poses,
                actions=actions,
                phases=phases,
                groups=groups or {},
                fps=fps,
                aspect_ratio=frame_width / frame_height,
            )
            if phases
            else None
        )
        if reader is not None and found is not None:
            specs = self._with_serve(job, reader, specs, first_anchor, fps=fps)
        attacks = [] if reader is None else reader.read([spec.anchor for spec in specs])
        served_at: int | None = None
        expected_side: CourtSide = "unknown"
        current_label: str | None = None
        for index, spec in enumerate(specs):
            anchor = spec.anchor
            previous_anchor = specs[index - 1].anchor if index > 0 else -1
            next_anchor = specs[index + 1].anchor if index + 1 < len(specs) else total_frames
            opens_rally = index == 0 and bool(job.boundaries)
            attack = bool(attacks) and (
                index > 0 and attacks[index].chance > ATTACK_THRESHOLD
                if spec.kind is None
                else spec.kind == "spike"
            )
            server = reader.server(anchor) if reader is not None and opens_rally else None
            hitter = attacks[index].attacker if attack else server
            association = associate_hit(
                anchor_frame=anchor,
                previous_anchor_frame=previous_anchor,
                next_anchor_frame=next_anchor,
                is_terminal=spec.is_terminal,
                balls=balls,
                players=players if hitter is None else _only(players, hitter),
                actions=actions,
                poses=poses,
                frame_width=frame_width,
                frame_height=frame_height,
                action_search_radius=action_search_radius,
                expected_side=expected_side,
                after_attack=current_label in {"spiking", "blocking"},
            )
            if hitter is not None:
                association = with_known_hitter(
                    association,
                    track=hitter,
                    anchor_frame=anchor,
                    balls=balls,
                    players=players,
                    radius=hit_type_radius * 2,
                )
            played_from = expected_side
            expected_side, previous_label, current_label = "unknown", current_label, None
            actor = self._actor(
                association.player, association.observation_frame, association.confidence
            )
            representative = self._representative_position(
                association.player,
                association.ball,
                association.observation_frame,
                homographies,
                frame_width=frame_width,
                frame_height=frame_height,
            )
            if actor is not None and association.player is not None:
                action = self.contact_action(
                    actions,
                    frame_index=anchor,
                    track_id=association.player.source_track_id,
                    radius=hit_type_radius,
                    fallback_radius=action_search_radius,
                )
                if action is not None:
                    label = self._hit_label(
                        action.label,
                        motion_at(anchor, association),
                        association,
                        opens_rally=opens_rally,
                        serves=server is not None or (opens_rally and spec.kind == "serve"),
                        attack=attack if attacks else None,
                        blocks=None if spec.kind is None else spec.kind == "block",
                        receives_serve=served_at is not None
                        and index == 1
                        and anchor - served_at <= RECEPTION_SECONDS * fps,
                        follows_set=previous_label == "setting",
                        previous=previous_label,
                        same_side=played_from != "unknown"
                        and association.player.court_side == played_from,
                    )
                    if label == "serving":
                        served_at = anchor
                    expected_side = next_side(association.player.court_side, label)
                    current_label = label
                    actor["action"] = {
                        "label": label,
                        "taxonomy_id": "volleyball-inference-sdk.actions",
                        "taxonomy_version": "2.0",
                        "confidence": action.confidence,
                        "attributes": {"source": self.model_name, "model_label": action.label},
                    }
            event_extensions: dict[str, Any] = (
                {
                    "authoritative_clip_pts": spec.point.clip_pts,
                    "authoritative_clip_time_us": spec.point.clip_time_us,
                }
                if spec.point is not None
                else {"detection": spec.detection}
            )
            event_extensions["hitter_association"] = association.evidence
            events.append(
                {
                    "key_point_id": spec.key_point_id,
                    "source_key_point_id": spec.source_key_point_id,
                    "anchor_origin": spec.anchor_origin,
                    "detection_confidence": spec.detection_confidence,
                    "sequence_index": index,
                    "marker_kind": spec.marker_kind,
                    "is_terminal": spec.is_terminal,
                    # Human frames remain exact passthrough; detected frames stay canonical.
                    "anchor_frame_index": str(anchor),
                    "resolved_frame_index": (
                        None
                        if association.observation_frame is None
                        else str(association.observation_frame)
                    ),
                    "association_state": "resolved_single" if actor is not None else "no_player",
                    "actors": [] if actor is None else [actor],
                    "actor_candidates": [],
                    "ball": (
                        {"state": "missing"}
                        if association.ball is None
                        else {
                            "state": "observed",
                            "sample_frame_index": str(association.ball.frame_index),
                            "frame_pos": {
                                "x": association.ball.frame_pos[0],
                                "y": association.ball.frame_pos[1],
                            },
                            "confidence": association.ball.confidence,
                        }
                    ),
                    "representative_court_positions": (
                        [] if representative is None else [representative]
                    ),
                    "quality_flags": [
                        association.mode,
                        *(
                            ("trajectory_contact_proposal",)
                            if spec.anchor_origin == "ai_detected"
                            else ()
                        ),
                        *(
                            ("touch_in_doubt",)
                            if found is not None
                            and spec.kind is not None
                            and in_doubt(
                                spec.kind,
                                spec.detection_confidence,
                                self._said_about(spec.anchor, association, actions, phases, fps),
                            )
                            else ()
                        ),
                    ],
                    "extensions": event_extensions,
                }
            )
        return events, contact_suggestions

    @staticmethod
    def _said_about(
        anchor: int,
        association: HitAssociation,
        actions: Mapping[tuple[int, int], ActionObservation],
        phases: Mapping[int, str] | None,
        fps: float,
    ) -> set[str]:
        """Collect what the perception model calls the hitter and the ball around a touch."""
        said = {
            (phases or {}).get(frame, "")
            for frame in range(anchor - round(0.05 * fps), anchor + round(0.2 * fps) + 1)
        }
        if association.player is not None:
            track, reach = association.player.source_track_id, round(0.12 * fps)
            said.update(
                action.label
                for frame in range(anchor - reach, anchor + reach + 1)
                if (action := actions.get((frame, track)))
            )
        return said

    @staticmethod
    def _with_serve(
        job: AIJobRequest,
        reader: AttackReader,
        specs: Sequence[_EventSpec],
        start: int,
        *,
        fps: float,
    ) -> list[_EventSpec]:
        """Add the serve when the hands of the server were too far from the ball to be seen."""
        if not specs:
            return []
        if specs[0].kind == "serve":
            return list(specs)
        frame = reader.serve_before(start, specs[0].anchor - round(SERVE_APART_S * fps))
        if frame is None:
            return list(specs)
        name = f"volleyball-contact:{job.rally_submission_id}:{frame}:serve:v1"
        serve = replace(
            specs[0],
            anchor=frame,
            key_point_id=str(uuid5(NAMESPACE_URL, name)),
            detection={"method": "ball_state_serve_v1"},
            kind="serve",
        )
        return [serve, *specs]

    @staticmethod
    def _rally_span(job: AIJobRequest) -> tuple[int, int]:
        """First and last frame of the rally, from its marks or else from its contacts."""
        marks = job.boundaries or job.key_points
        frames = [int(mark.clip_frame_index) for mark in marks]
        if job.boundaries:
            return frames[0], frames[-1]
        return min(frames), max(frames)

    @staticmethod
    def _proposed_contacts(
        job: AIJobRequest,
        balls: dict[int, BallObservation],
        first_anchor: int,
        last_anchor: int,
        *,
        fps: float,
        aspect_ratio: float,
        found: Sequence[FoundTouch] | None = None,
    ) -> list[_EventSpec]:
        """Take the touches that were found, or else every break of the ball's flight."""

        def spec(
            frame: int, confidence: float, detection: dict[str, str | float], kind: str | None
        ) -> _EventSpec:
            name = f"volleyball-contact:{job.rally_submission_id}:{frame}:v2"
            return _EventSpec(
                anchor=frame,
                key_point_id=str(uuid5(NAMESPACE_URL, name)),
                source_key_point_id=None,
                anchor_origin="ai_detected",
                marker_kind="contact",
                is_terminal=False,
                detection_confidence=confidence,
                point=None,
                detection=detection,
                kind=kind,
            )

        if found is not None:
            return [
                spec(
                    touch.frame_index,
                    touch.confidence,
                    {"method": "touch_sequence_v1", "kind": touch.kind},
                    touch.kind,
                )
                for touch in found
            ]
        proposals = detect_flight_contacts(
            balls,
            start_frame=first_anchor,
            end_frame=last_anchor,
            fps=fps,
            aspect_ratio=aspect_ratio,
        )
        return [
            spec(
                proposal.frame_index,
                proposal.confidence,
                {
                    "method": "piecewise_ball_flight_v3",
                    "direction_change": proposal.direction_change,
                    "acceleration": proposal.acceleration,
                    "speed_ratio": proposal.speed_ratio,
                    "model_improvement": proposal.model_improvement,
                    "prediction_error": proposal.prediction_error,
                },
                None,
            )
            for proposal in proposals
        ]

    @staticmethod
    def _ball_motion(
        balls: dict[int, BallObservation],
        anchor: int,
        association: HitAssociation,
        *,
        fps: float,
        aspect_ratio: float,
    ) -> BallMotion | None:
        if association.player is None or association.ball is None:
            return None
        return measure_ball_motion(
            balls,
            association.player,
            anchor_frame=anchor,
            contact_ball=association.ball,
            fps=fps,
            aspect_ratio=aspect_ratio,
        )

    @staticmethod
    def _hit_label(
        model_label: str,
        motion: BallMotion | None,
        association: HitAssociation,
        *,
        opens_rally: bool,
        receives_serve: bool,
        follows_set: bool,
        previous: str | None = None,
        same_side: bool = False,
        serves: bool = False,
        attack: bool | None = None,
        blocks: bool | None = None,
    ) -> str:
        """Combine the hitter's action with the ball and the place in the rally."""
        if serves:
            return "serving"
        if attack:
            return "spiking"
        if blocks:
            return "blocking"
        court = None if association.player is None else association.player.court_pos
        if opens_rally and is_serve(motion, None if court is None else court[0]):
            return "serving"
        label = refine_hit_type(
            model_label
            if model_label in BALL_ACTIONS
            else likely_touch(previous, same_side=same_side),
            motion,
            receives_serve=receives_serve
            # A rally that opens inside the court opens with the reception of an unseen serve.
            or (opens_rally and model_label not in {"spiking", "blocking"}),
            follows_set=follows_set,
            hand_distance=association.hand_distance,
        )
        if label == "serving" and not opens_rally:
            # A rally has one serve. Later the same arm is a set or a save, by where the ball goes.
            label = no_attack("spiking", motion, previous=previous)
        if attack is None:
            return label
        # After an attack a touch that looks like a block is one, unless the whole rally says no.
        return no_attack(label, motion, previous=None if blocks is False else previous)

    @staticmethod
    def contact_action(
        actions: dict[tuple[int, int], ActionObservation],
        *,
        frame_index: int | None,
        track_id: int,
        radius: int = 3,
        fallback_radius: int | None = None,
    ) -> ActionObservation | None:
        """Return the hit type of one player around a contact, or their nearest action.

        The wider fallback only counts when no frame close to the contact shows a ball action.
        """
        if frame_index is None:
            return None
        if fallback_radius is not None and not any(
            (action := actions.get((frame, track_id))) is not None and action.label in BALL_ACTIONS
            for frame in range(frame_index - radius, frame_index + radius + 1)
        ):
            radius = max(radius, fallback_radius)
        candidates = [
            action
            for frame in range(frame_index - radius, frame_index + radius + 1)
            if (action := actions.get((frame, track_id))) is not None
        ]
        if not candidates:
            return None
        # One frame is noisy, and the hitter often reads as moving or standing at the exact
        # contact. Let every frame around it vote among the actions that can touch the ball.
        votes: dict[str, float] = defaultdict(float)
        for action in candidates:
            if action.label in BALL_ACTIONS:
                votes[BALL_ACTIONS[action.label]] += action.confidence or 0.0
        if votes:
            label = max(votes, key=votes.__getitem__)
            candidates = [
                replace(action, label=label)
                for action in candidates
                if BALL_ACTIONS.get(action.label) == label
            ]
        return min(candidates, key=lambda action: abs(action.frame_index - frame_index))

    @staticmethod
    def _actor(
        player: PlayerObservation | None,
        observation_frame: int | None,
        confidence: float | None,
    ) -> dict[str, Any] | None:
        if player is None or observation_frame is None:
            return None
        return {
            "track_id": player.track_id,
            "observation_frame_index": str(observation_frame),
            "association_confidence": confidence,
            "frame_bbox": {
                "x1": player.frame_bbox[0],
                "y1": player.frame_bbox[1],
                "x2": player.frame_bbox[2],
                "y2": player.frame_bbox[3],
            },
            "frame_foot_pos": {"x": player.frame_foot_pos[0], "y": player.frame_foot_pos[1]},
            "court_pos": (
                None
                if player.court_pos is None
                else {"x": player.court_pos[0], "y": player.court_pos[1]}
            ),
        }

    @staticmethod
    def _representative_position(
        player: PlayerObservation | None,
        ball: BallObservation | None,
        observation_frame: int | None,
        homographies: dict[int, NDArray[np.float64]],
        *,
        frame_width: int,
        frame_height: int,
    ) -> dict[str, Any] | None:
        if player is not None and player.court_pos is not None:
            return {
                "track_id": player.track_id,
                "basis": "player_footprint_proxy",
                "court_pos": {"x": player.court_pos[0], "y": player.court_pos[1]},
                "confidence": 0.85,
            }
        if ball is None:
            return None
        projection_frame = observation_frame if observation_frame is not None else ball.frame_index
        homography = homographies.get(projection_frame)
        if homography is None and homographies:
            nearest_frame = min(homographies, key=lambda frame: abs(frame - projection_frame))
            homography = homographies[nearest_frame]
        if homography is None:
            return None
        court_pos = project_normalized_frame_point(
            ball.frame_pos,
            homography,
            frame_width=frame_width,
            frame_height=frame_height,
        )
        return {
            "track_id": None,
            "basis": "terminal_projection",
            "court_pos": {"x": court_pos[0], "y": court_pos[1]},
            "confidence": 0.65,
        }

    def _read_numbers(self, clip_path: Path, inferred: InferenceResult) -> tuple[JerseyNumber, ...]:
        """Names are a bonus: whatever goes wrong here must not cost the analysis."""
        if self.numbers is None:
            return ()
        try:
            return self.numbers.find(
                clip_path,
                inferred.poses,
                width=inferred.frame_width,
                height=inferred.frame_height,
            )
        except Exception:
            LOGGER.exception("shirt numbers could not be read")
            return ()

    @staticmethod
    def _with_match_ball(inferred: InferenceResult, marked: Sequence[int] = ()) -> InferenceResult:
        """Forget the other balls of the hall before anything is concluded from them.

        Where a person marked a touch the ball at a hand at that moment is the ball of the match.
        """
        width, height = inferred.frame_width, inferred.frame_height
        places = {
            frame: (ball.frame_pos[0] * width, ball.frame_pos[1] * height)
            for frame, ball in inferred.balls.items()
            if ball.confidence is None or ball.confidence >= MIN_BALL_CONFIDENCE
        }
        weights = {frame: ball.confidence or 0.5 for frame, ball in inferred.balls.items()}
        cuts = [start for start in inferred.metadata.get("shot_starts", ()) if start > 0]
        kept = set(match_ball(places, weights, size=width, cuts=cuts))
        for anchor in marked:
            beside = [frame for frame in range(anchor - 3, anchor + 4) if frame in places]
            touched = min(beside, key=lambda frame: abs(frame - anchor), default=None)
            if touched is None or touched in kept:
                continue
            here = places[touched]
            others = kept.intersection(beside)
            same = {frame for frame in beside if dist(places[frame], here) <= SAME_BALL * width}
            # Two balls are seen: the one that is touched is at a hand.
            if _at_hand(inferred, same) < _at_hand(inferred, others):
                kept = kept - others | same
        return replace(inferred, balls={frame: inferred.balls[frame] for frame in sorted(kept)})

    def _lift_ball(
        self, clip_path: Path, inferred: InferenceResult, hits: list[Hit]
    ) -> BallFlight | None:
        """Add the third dimension, a fixed step of every analysis.

        It mostly fails when the graphics card is short of memory for a moment, so it is tried once
        more. After that the rally is kept without it instead of being lost.
        """
        if self.mono is None:
            return None
        for attempt in range(LIFT_ATTEMPTS):
            try:
                return self.mono.lift(clip_path, inferred, hits)
            except Exception:
                LOGGER.exception(
                    "ball lifting failed (attempt %d of %d)", attempt + 1, LIFT_ATTEMPTS
                )
                self.mono.release_memory()
        return None

    def _complete_opening(
        self,
        job: AIJobRequest,
        events: list[dict[str, Any]],
        flight: BallFlight | None,
        players: Mapping[int, tuple[PlayerObservation, ...]],
        *,
        source_frame: Callable[[int], int],
        clip_frame: Callable[[int], int],
    ) -> None:
        """Put a serve that nobody saw in the picture in front, and call no other touch so."""
        if not events or not events[0]["actors"]:
            return
        first = events[0]
        action = first["actors"][0].get("action")
        court = first["actors"][0]["court_pos"]
        if action is None:
            return
        touch = source_frame(int(first["anchor_frame_index"]))
        ball = None if flight is None else flight.near(touch, seconds=0.1)
        if flight is None or ball is None:
            # Nobody but the server plays the ball behind the line and over the net.
            behind = court is not None and not -SERVER_MARGIN < court["x"] < 1 + SERVER_MARGIN
            answer = (
                events[1]["actors"][0]["court_pos"]
                if len(events) > 1 and events[1]["actors"]
                else None
            )
            if (
                behind
                and court is not None
                and answer is not None
                and (answer["x"] < 0.5) != (court["x"] < 0.5)  # noqa: PLR2004
            ):
                action["label"] = "serving"
            return
        missed = ball_from_other_end(
            flight.positions, touch_frame=touch, touch_along=ball[0], fps=flight.fps
        )
        if missed is None:
            if is_at_end_line(ball[0]):
                action["label"] = "serving"
            return
        if action["label"] in {"serving", "setting"}:
            action["label"] = "digging"
        if missed.frame is None:
            detection = cast("dict[str, Any]", first["extensions"].get("detection") or {})
            first["extensions"]["detection"] = {**detection, "serve": "not_seen"}
            return
        events.insert(
            0, self._serve_event(job, clip_frame(missed.frame), missed.frame, flight, players)
        )
        for index, event in enumerate(events):
            event["sequence_index"] = index

    def _serve_event(
        self,
        job: AIJobRequest,
        frame: int,
        source: int,
        flight: BallFlight,
        players: Mapping[int, tuple[PlayerObservation, ...]],
    ) -> dict[str, Any]:
        along, across, _height = flight.positions[source]
        near = [
            (hypot(player.court_pos[0] * 18 - along, player.court_pos[1] * 9 - across), player)
            for player in players.get(frame, ())
            if player.court_pos is not None
        ]
        distance, server = min(near, key=lambda item: item[0], default=(inf, None))
        actor = self._actor(server, frame, None) if distance <= SERVER_DISTANCE_M else None
        if actor is not None:
            actor["action"] = {
                "label": "serving",
                "taxonomy_id": "volleyball-inference-sdk.actions",
                "taxonomy_version": "2.0",
                "confidence": None,
                "attributes": {"source": "ball_3d"},
            }
        name = f"volleyball-contact:{job.rally_submission_id}:{frame}:serve"
        return {
            "key_point_id": str(uuid5(NAMESPACE_URL, name)),
            "source_key_point_id": None,
            "anchor_origin": "ai_detected",
            "detection_confidence": None,
            "sequence_index": 0,
            "marker_kind": "contact",
            "is_terminal": False,
            "anchor_frame_index": str(frame),
            "resolved_frame_index": str(frame),
            "association_state": "resolved_single" if actor is not None else "no_player",
            "actors": [] if actor is None else [actor],
            "actor_candidates": [],
            "ball": {"state": "missing"},
            "representative_court_positions": [],
            "quality_flags": ["serve_from_ball_3d"],
            "extensions": {"detection": {"method": "ball_3d_serve"}},
        }

    @staticmethod
    def _followed_in_picture(
        balls: dict[int, BallObservation],
        corrected: CorrectedBall,
        dead: int | None,
        source_frame: Callable[[int], int],
        *,
        size: tuple[int, int],
    ) -> dict[int, BallObservation]:
        """Show the ball also where nobody saw it, by its way in space.

        Such a place has the confidence 0: it is drawn, but it is no observation. What rolls through
        the picture after the ball is dead may be any ball, so there the way in space counts alone.
        """
        kept = {
            frame: ball
            for frame, ball in balls.items()
            if dead is None or source_frame(frame) <= dead
        }
        unseen = corrected.unseen_in_picture(after=dead)
        for frame, (x, y) in unseen.items():
            across, down = x / size[0], y / size[1]
            if frame not in kept and 0 <= across <= 1 and 0 <= down <= 1:
                kept[frame] = BallObservation(frame, (across, down), confidence=0.0)
        return dict(sorted(kept.items()))

    @staticmethod
    def _dead_from(
        events: list[dict[str, Any]], corrected: CorrectedBall, source_frame: Callable[[int], int]
    ) -> int | None:
        """Return the frame at which the ball lies on the floor after the last touch."""
        if not events:
            return None
        return corrected.lands_after(source_frame(int(events[-1]["anchor_frame_index"])))

    @staticmethod
    def _correct_ball(
        events: list[dict[str, Any]],
        flight: BallFlight,
        inferred: InferenceResult,
        source_frame: Callable[[int], int],
    ) -> CorrectedBall:
        """Let the 3D ball meet the ball in the pictures; uncorrected is better than none."""
        touches = [
            (source_frame(int(event["anchor_frame_index"])), *_hit_of(event)) for event in events
        ]
        try:
            return correct_ball(
                flight,
                inferred.balls,
                touches,
                frames=inferred.frame_count,
                size=(inferred.frame_width, inferred.frame_height),
            )
        except Exception:
            LOGGER.exception("the 3D ball could not be corrected")
            return CorrectedBall(flight, (), np.arange(inferred.frame_count + 2) / flight.fps, {})

    @staticmethod
    def _add_launches(
        events: list[dict[str, Any]],
        corrected: CorrectedBall,
        inferred: InferenceResult,
        source_frame: Callable[[int], int],
    ) -> None:
        """Measure serves and attacks on the film: the smooth 3D path is too slow for them."""
        flight = corrected.flight
        for index, event in enumerate(events):
            label, place = _hit_of(event)
            if label not in {"serving", "spiking"}:
                continue
            extensions = cast("dict[str, Any]", event["extensions"])
            detection = cast("dict[str, Any]", extensions.get("detection") or {})
            measured = cast("dict[str, Any] | None", detection.get("ball_3d"))
            anchor = source_frame(int(event["anchor_frame_index"]))
            shot = flight.camera_at(anchor)
            if measured is None or place is None or shot is None:
                continue
            after = events[index + 1] if index + 1 < len(events) else None
            stop, end = shot[1] - 1, None
            if after is not None:
                touched = source_frame(int(after["anchor_frame_index"]))
                stop = min(stop, touched - 1)
                following, there = _hit_of(after)
                if there is not None and touched < shot[1] and following != "blocking":
                    height = 0.9 if following == "digging" else 2.0
                    end = (touched, Place((there[1] * 9, there[0] * 18, height), RECEIVER_SIGMA))
            launch = launch_speed(
                shot[2],
                corrected.balls,
                anchor,
                fps=inferred.fps,
                start=Place((place[1] * 9, place[0] * 18, HAND_HEIGHT_M), HITTER_SIGMA),
                end=end,
                until=stop,
                clock=corrected.clock,
            )
            way = None
            if end is not None and end[0] > anchor:
                there_m = np.subtract(end[1].point, (place[1] * 9, place[0] * 18, HAND_HEIGHT_M))
                way = float(np.linalg.norm(there_m)), (end[0] - anchor) / inferred.fps
            following_touch = stop + 1 if after is not None else None
            speed = corrected.speed(
                anchor, launch and launch.speed_mps, way, before=following_touch
            )
            measured["speed_method"] = "sight_lines_v1"
            if speed is not None:
                measured["speed_after_mps"] = round(speed, 1)
                # Drawn from the path that is shown, so the measured stretch lies on it.
                measured["speed_path"] = [
                    [round(after, 3), *(round(value, 2) for value in place_m)]
                    for after, *place_m in corrected.path(anchor, following_touch)
                ]
            if speed is None and label == "spiking":
                # Too short before the block: no figure is better than the smoothed one.
                measured["speed_after_mps"] = None

    @staticmethod
    def _add_flight(
        events: list[dict[str, Any]],
        corrected: CorrectedBall,
        source_frame: Callable[[int], int],
    ) -> None:
        """Describe every contact by the 3D ball: place, height and the speed it leaves with."""
        flight = corrected.flight
        for event in events:
            anchor = source_frame(int(event["anchor_frame_index"]))
            position = flight.near(anchor)
            if position is None:
                continue
            along, across, height = position
            speed = flight.speed_after(anchor)
            extensions = cast("dict[str, Any]", event["extensions"])
            extensions["detection"] = {
                **(extensions.get("detection") or {}),
                "ball_3d": {
                    "court_pos": {"x": round(along / 18, 4), "y": round(across / 9, 4)},
                    "height_m": round(max(height, 0.0), 2),
                    "speed_after_mps": None if speed is None else round(speed, 1),
                    "model": flight.metadata.get("model"),
                },
            }
            places = cast("list[dict[str, Any]]", event["representative_court_positions"])
            if not places or places[0]["basis"] == "terminal_projection":
                # Projecting a flying ball onto the floor puts it far behind its real place.
                event["representative_court_positions"] = [
                    {
                        "track_id": None,
                        "basis": "provider_defined",
                        "court_pos": {"x": along / 18, "y": across / 9},
                        "confidence": 0.8,
                    }
                ]
        if not events:
            return
        last = source_frame(int(events[-1]["anchor_frame_index"]))
        extensions = cast("dict[str, Any]", events[-1]["extensions"])
        detection = cast("dict[str, Any]", extensions.get("detection") or {})
        floor = corrected.lands_after(last)
        if floor is not None and "ball_3d" in detection:
            along, across, _ = flight.positions[floor]
            detection["ball_3d"]["lands"] = {
                "after_s": round((floor - last) / flight.fps, 2),
                "court_pos": {"x": round(along / 18, 4), "y": round(across / 9, 4)},
                # The picture shows it jump up there; a place that was worked out decides nothing.
                "seen": floor == corrected.bounce,
                "calculated": floor in corrected.calculated,
            }

    @staticmethod
    def _build_tracks(frames: list[FrameObservation]) -> list[dict[str, Any]]:
        court_sides = resolve_track_court_sides(frames)
        observations: dict[int, list[PlayerObservation]] = defaultdict(list)
        for frame in frames:
            for player in frame.players:
                observations[player.track_id].append(player)
        tracks: list[dict[str, Any]] = []
        for track_id, players in sorted(observations.items()):
            frames_seen = [player.frame_index for player in players]
            confidence_values = [
                player.confidence for player in players if player.confidence is not None
            ]
            tracks.append(
                {
                    "track_id": track_id,
                    "court_side": court_sides[track_id],
                    "first_frame_index": str(min(frames_seen)),
                    "last_frame_index": str(max(frames_seen)),
                    "mean_confidence": (
                        None
                        if not confidence_values
                        else sum(confidence_values) / len(confidence_values)
                    ),
                    "metadata": {
                        "identity_basis": "run_local_tracker_id",
                        "source_track_ids": sorted({player.source_track_id for player in players}),
                    },
                }
            )
        return tracks

    @staticmethod
    def _build_paths(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
        paths: list[dict[str, Any]] = []
        for index, (start, end) in enumerate(pairwise(events)):
            start_positions = cast("list[dict[str, Any]]", start["representative_court_positions"])
            end_positions = cast("list[dict[str, Any]]", end["representative_court_positions"])
            paths.append(
                {
                    "sequence_index": index,
                    "start_key_point_id": start["key_point_id"],
                    "end_key_point_id": end["key_point_id"],
                    "start_frame_index": start["anchor_frame_index"],
                    "end_frame_index": end["anchor_frame_index"],
                    "start_court_positions": start_positions,
                    "end_court_positions": end_positions,
                    "render_state": (
                        "complete" if start_positions and end_positions else "unavailable"
                    ),
                    "is_terminal_segment": bool(end["is_terminal"]),
                    "quality_flags": ["canonical_anchor_frames"],
                }
            )
        return paths

    @staticmethod
    def _analysis_frame_records(
        frames: list[FrameObservation],
        actions: dict[tuple[int, int], ActionObservation],
    ) -> list[dict[str, Any]]:
        return [
            {
                "frame_index": frame.frame_index,
                "players": [
                    {
                        "track_id": player.track_id,
                        "confidence": player.confidence,
                        "frame_bbox": {
                            "x1": player.frame_bbox[0],
                            "y1": player.frame_bbox[1],
                            "x2": player.frame_bbox[2],
                            "y2": player.frame_bbox[3],
                        },
                        "frame_foot_pos": {
                            "x": player.frame_foot_pos[0],
                            "y": player.frame_foot_pos[1],
                        },
                        "court_pos": (
                            None
                            if player.court_pos is None
                            else {"x": player.court_pos[0], "y": player.court_pos[1]}
                        ),
                        "action_label": (
                            actions[(frame.frame_index, player.source_track_id)].label
                            if (frame.frame_index, player.source_track_id) in actions
                            else None
                        ),
                        "action_confidence": (
                            actions[(frame.frame_index, player.source_track_id)].confidence
                            if (frame.frame_index, player.source_track_id) in actions
                            else None
                        ),
                    }
                    for player in frame.players
                ],
            }
            for frame in frames
        ]

    @classmethod
    def _analysis_court_keypoints(
        cls,
        courts: dict[int, CourtFrame],
        *,
        source_last_frame: int,
        destination_frames: int,
        frame_width: int,
        frame_height: int,
    ) -> dict[int, list[dict[str, Any]]]:
        """Map only court poses that belong to the exact canonical frame."""
        mapped: dict[int, list[dict[str, Any]]] = {}
        for source_frame, court in sorted(courts.items()):
            if not court.available:
                continue
            frame_index = cls._map_frame(
                source_frame,
                source_last_frame,
                destination_frames,
            )
            mapped[frame_index] = [
                {
                    "keypoint_id": keypoint.index,
                    "frame_pos": {
                        "x": keypoint.frame_pos_px[0] / frame_width,
                        "y": keypoint.frame_pos_px[1] / frame_height,
                    },
                    "confidence": keypoint.confidence,
                }
                for keypoint in court.keypoints
                if keypoint.frame_pos_px is not None
            ]

        return mapped
