"""Strongly typed provider-owned observations used by the pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

CourtSide = Literal["left", "right", "unknown"]
PersonPoseStatus = Literal["AVAILABLE", "NO_USABLE_BBOX", "INFERENCE_FAILED", "LOW_QUALITY"]
BboxObservationSource = Literal["DETECTOR", "TRACKER_PROPAGATED"]
COURT_MIDLINE_X = 0.5


MIN_BALL_CONFIDENCE = 0.2
"""Below this the model does not say that it sees a ball."""


@dataclass(frozen=True, slots=True)
class CourtKeypoint:
    """One detected court landmark with optional canonical metre coordinate."""

    index: int
    frame_pos_px: tuple[float, float] | None
    confidence: float | None
    world_pos_m: tuple[float, float] | None


@dataclass(frozen=True, slots=True)
class CourtFrame:
    """Court detector output for one source frame."""

    frame_index: int
    available: bool
    keypoints: tuple[CourtKeypoint, ...]


@dataclass(frozen=True, slots=True)
class PlayerObservation:
    """Normalized player observation owned by the AI subsystem."""

    frame_index: int
    source_track_id: int
    track_id: int
    frame_bbox: tuple[float, float, float, float]
    frame_foot_pos: tuple[float, float]
    court_pos: tuple[float, float] | None
    confidence: float | None = None

    @property
    def court_side(self) -> CourtSide:
        """Return the detected side without changing the projected coordinate."""
        if self.court_pos is None:
            return "unknown"
        return "left" if self.court_pos[0] < COURT_MIDLINE_X else "right"

    def wire_place(self) -> dict[str, Any]:
        """Write down where the player is, in the picture and on the court."""
        left, top, right, bottom = self.frame_bbox
        court = self.court_pos
        return {
            "frame_bbox": {"x1": left, "y1": top, "x2": right, "y2": bottom},
            "frame_foot_pos": {"x": self.frame_foot_pos[0], "y": self.frame_foot_pos[1]},
            "court_pos": None if court is None else {"x": court[0], "y": court[1]},
        }


@dataclass(frozen=True, slots=True)
class PersonPoseObservation:
    """Immutable COCO-17 evidence for one canonical frame/player observation."""

    frame_index: int
    track_id: int
    bbox_source: BboxObservationSource
    frame_bbox: tuple[float, float, float, float]
    crop_transform: tuple[float, float, float, float]
    status: PersonPoseStatus
    keypoints: tuple[tuple[float, float, float], ...] | None


@dataclass(frozen=True, slots=True)
class BallObservation:
    """Normalized ball position inferred from the canonical clip."""

    frame_index: int
    frame_pos: tuple[float, float]
    confidence: float | None = None


@dataclass(frozen=True, slots=True)
class ActionObservation:
    """Provider-owned action prediction attached to an analysis-local track."""

    frame_index: int
    track_id: int
    label: str
    confidence: float | None


@dataclass(frozen=True, slots=True)
class GroupActivityObservation:
    """Provider-owned scene activity retained as evidence but not interpreted."""

    frame_index: int
    label: str
    confidence: float | None
