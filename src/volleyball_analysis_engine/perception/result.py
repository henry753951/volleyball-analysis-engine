"""What a perception model hands to the analysis."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from volleyball_monitoring_ai import AIJobRequest

from volleyball_analysis_engine.court.fixed_court import CourtMatch
from volleyball_analysis_engine.records import (
    ActionObservation,
    BallObservation,
    CourtFrame,
    GroupActivityObservation,
    PersonPoseObservation,
    PlayerObservation,
)

ProgressReporter = Callable[[float, str], None]


def _unit_interval(value: float) -> float:
    """Clamp a model-space frame coordinate to the public video-coordinate domain."""
    return min(1.0, max(0.0, value))


def normalize_frame_bbox(
    bbox: tuple[float, float, float, float],
    *,
    width: int,
    height: int,
) -> tuple[float, float, float, float]:
    """Normalize a detector box and absorb harmless post-processing overshoot."""
    x1, y1, x2, y2 = bbox
    left, right = sorted((_unit_interval(x1 / width), _unit_interval(x2 / width)))
    top, bottom = sorted((_unit_interval(y1 / height), _unit_interval(y2 / height)))
    return left, top, right, bottom


def _no_chances() -> dict[int, float]:
    return {}


def _empty_metadata() -> dict[str, Any]:
    return {}


def _empty_poses() -> dict[int, tuple[PersonPoseObservation, ...]]:
    return {}


def _empty_group_activities() -> dict[int, GroupActivityObservation]:
    return {}


@dataclass(frozen=True, slots=True)
class InferenceResult:
    """All model-owned observations for one canonical clip."""

    players: dict[int, tuple[PlayerObservation, ...]]
    courts: dict[int, CourtFrame]
    balls: dict[int, BallObservation]
    actions: dict[tuple[int, int], ActionObservation]
    frame_count: int
    frame_width: int
    frame_height: int
    fps: float
    poses: dict[int, tuple[PersonPoseObservation, ...]] = field(default_factory=_empty_poses)
    group_activities: dict[int, GroupActivityObservation] = field(
        default_factory=_empty_group_activities
    )
    metadata: dict[str, Any] = field(default_factory=_empty_metadata)
    touch_chances: dict[int, float] = field(default_factory=_no_chances)
    """How surely the model sees a hand on the ball."""


class ObservationProvider(Protocol):
    """Replaceable source of real model observations."""

    source_name: str
    """Names the model in the analysis version."""

    def infer(
        self,
        clip_path: Path,
        job: AIJobRequest,
        report: ProgressReporter,
        court: CourtMatch | None = None,
    ) -> InferenceResult:
        """Infer observations from the actual clip bytes; a locked court stands above the model."""
        ...
