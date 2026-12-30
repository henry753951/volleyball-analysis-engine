"""The moments at which the ball is touched: marked by a person, or else found in the film."""

from __future__ import annotations

from dataclasses import dataclass
from uuid import NAMESPACE_URL, uuid5

from volleyball_monitoring_ai import AIJobRequest
from volleyball_monitoring_ai.models import KeyPointInput

from volleyball_analysis_engine.perception.result import InferenceResult

from .finder import find_touches
from .play_end import play_ends
from .signs import TouchSigns


@dataclass(frozen=True, slots=True)
class TouchMark:
    """One moment at which the ball is touched; who does it, and how, comes later."""

    frame: int
    key_point_id: str
    point: KeyPointInput | None = None
    """The mark of a person; without one the engine found the touch."""
    confidence: float | None = None
    detection: dict[str, str | float] | None = None
    kind: str | None = None
    """What the touch finder saw: serve, spike, block or other."""


def touch_id(job: AIJobRequest, frame: int, version: str) -> str:
    """Name a found touch, the same every time the rally is analysed."""
    return str(
        uuid5(NAMESPACE_URL, f"volleyball-contact:{job.rally_submission_id}:{frame}:{version}")
    )


def marked_touches(job: AIJobRequest) -> list[TouchMark]:
    """Take the touches that a person marked, exactly as they are."""
    return [
        TouchMark(int(point.clip_frame_index), point.key_point_id, point)
        for point in job.key_points
    ]


def touches_in_film(job: AIJobRequest, seen: InferenceResult) -> list[TouchMark]:
    """Find the touches of a rally that nobody marked."""
    first, last = (int(mark.clip_frame_index) for mark in job.boundaries)
    over = play_ends(seen.group_activities, seen.fps)
    if over is not None and over > first:
        last = min(last, over)
    signs = TouchSigns(
        balls=seen.balls,
        players=seen.players,
        poses=seen.poses,
        actions=seen.actions,
        chances=seen.touch_chances,
        count=seen.frame_count,
        fps=seen.fps,
        aspect_ratio=seen.frame_width / seen.frame_height,
    )
    return [
        TouchMark(
            touch.frame_index,
            touch_id(job, touch.frame_index, "v2"),
            confidence=touch.confidence,
            detection={"method": "touch_sequence_v2", "kind": touch.kind},
            kind=touch.kind,
        )
        for touch in find_touches(signs, first=first, last=last)
    ]
