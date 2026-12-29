"""The analysis of one rally, step by step."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from threading import Lock
from time import perf_counter

from volleyball_monitoring_ai import AIJobRequest, AnalysisDataBundle

from .artifacts import write_inference_artifacts
from .ball.describe import ball_to_show, describe_by_ball
from .ball.lifting import bring_together, lift_ball
from .ball.match_ball import keep_match_ball
from .ball.mono import MonoBall, nearby_hits
from .court.fixed_court import CourtMatch
from .court.ground import court_homographies, place_players
from .evidence_artifacts import (
    AnalysisEvidenceArtifacts,
    build_analysis_evidence_artifacts,
    read_pose_recipe,
)
from .output import analysis_bundle, analysis_domain
from .perception.result import InferenceResult, ObservationProvider
from .players.jersey_numbers import JerseyNumber, JerseyNumberFinder
from .touches.events import build_events
from .touches.opening import complete_opening

ProgressReporter = Callable[[float, str], None]
LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class AnalysisProviderWorkResult:
    """AnalysisData and every immutable output required by Provider Work v2."""

    bundle: AnalysisDataBundle
    evidence: AnalysisEvidenceArtifacts


def _noop_progress(_progress: float, _stage: str) -> None:
    """Accept progress updates when no reporter was supplied."""


class AnalysisPipeline:
    """Produce one contract-valid AnalysisData artifact for an incoming job."""

    def __init__(
        self,
        provider: ObservationProvider,
        mono: MonoBall | None = None,
        numbers: JerseyNumberFinder | None = None,
    ) -> None:
        """Configure one reusable model-backed analysis pipeline."""
        self.provider = provider
        self.mono = mono
        self.numbers = numbers
        # The ball model keeps state while it works, so it takes one rally at a time.
        self._lifting = Lock()
        self.model_name = provider.source_name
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
        report = report or _noop_progress
        bundle, _ = self._analyze(job, clip_path, report, artifact_dir)
        report(0.98, "analysis_data_ready")
        return bundle

    def analyze_provider_work(
        self,
        job: AIJobRequest,
        clip_path: Path,
        report: ProgressReporter | None = None,
        artifact_dir: Path | None = None,
        court: CourtMatch | None = None,
    ) -> AnalysisProviderWorkResult:
        """Run base analysis and emit independently reusable every-frame evidence."""
        report = report or _noop_progress
        bundle, seen = self._analyze(job, clip_path, report, artifact_dir, court)
        evidence = build_analysis_evidence_artifacts(
            job=job,
            analysis_run_id=bundle.domain.analysis_id,
            analysis_data_bytes=bundle.analysis_data_bytes,
            poses=seen.poses,
            pose_recipe=read_pose_recipe(seen.metadata),
        )
        report(0.98, "analysis_data_ready")
        return AnalysisProviderWorkResult(bundle=bundle, evidence=evidence)

    def _analyze(
        self,
        job: AIJobRequest,
        clip_path: Path,
        report: ProgressReporter,
        artifact_dir: Path | None,
        court: CourtMatch | None = None,
    ) -> tuple[AnalysisDataBundle, InferenceResult]:
        """Return the analysis and what it was made from."""
        begun = perf_counter()
        # The provider itself lets the next clip in, as soon as the card has seen this one.
        seen = self.provider.infer(clip_path, job, report, court=court)
        watched = perf_counter()
        _check_every_frame_was_seen(job, seen)
        seen = keep_match_ball(seen, [int(point.clip_frame_index) for point in job.key_points])

        report(0.72, "court_projection")
        size = seen.frame_width, seen.frame_height
        homographies = court_homographies(seen.courts)
        seen = replace(
            seen,
            players=place_players(seen.players, homographies, size=size, keep_known=court is None),
            poses={frame: seen.poses.get(frame, ()) for frame in range(seen.frame_count)},
        )

        report(0.82, "hit_association")
        events = build_events(
            job,
            seen,
            homographies,
            source=self.model_name,
        )

        report(0.84, "jersey_numbers")
        described = perf_counter()
        with self._lifting:
            admitted = perf_counter()
            numbers = self._read_numbers(clip_path, seen)
            report(0.85, "ball_3d")
            numbered = perf_counter()
            hits = nearby_hits(events, seen.players)
            flight = None if self.mono is None else lift_ball(self.mono, clip_path, seen, hits)
        model_queue = float(seen.metadata.get("timing", {}).get("queue_seconds", 0.0))
        LOGGER.info(
            "analysis job=%s model=%s model_queue_s=%.3f perception_s=%.3f "
            "projection_contacts_s=%.3f lift_queue_s=%.3f jersey_s=%.3f mono_s=%.3f",
            job.ai_job_id,
            self.model_name,
            model_queue,
            watched - begun - model_queue,
            described - watched,
            admitted - described,
            numbered - admitted,
            perf_counter() - numbered,
        )

        if not job.key_points:
            complete_opening(job, events, flight, seen.players)
        corrected = None if flight is None else bring_together(flight, seen, events)
        if corrected is not None:
            describe_by_ball(events, corrected)
            seen = replace(seen, balls=ball_to_show(seen.balls, corrected, events, size=size))

        report(0.87, "building_wire_artifacts")
        domain = analysis_domain(
            job,
            seen,
            events,
            version=self.analysis_version,
            numbers=numbers,
            corrected=corrected,
        )
        if artifact_dir is not None:
            report(0.91, "writing_debug_artifacts")
            write_inference_artifacts(output_dir=artifact_dir, clip_path=clip_path, seen=seen)
        return analysis_bundle(job, domain, seen), seen

    def _read_numbers(self, clip_path: Path, seen: InferenceResult) -> tuple[JerseyNumber, ...]:
        """Names are a bonus: whatever goes wrong here must not cost the analysis."""
        if self.numbers is None:
            return ()
        try:
            return self.numbers.find(
                clip_path, seen.poses, width=seen.frame_width, height=seen.frame_height
            )
        except Exception:
            LOGGER.exception("shirt numbers could not be read")
            return ()


def _check_every_frame_was_seen(job: AIJobRequest, seen: InferenceResult) -> None:
    """Refuse a clip that was not seen frame by frame, as frame numbers would mean nothing."""
    frames = int(job.clip.video.total_frames)
    if frames < 1 or seen.frame_count != frames:
        message = f"the model saw {seen.frame_count} frames of a clip that has {frames}"
        raise ValueError(message)
