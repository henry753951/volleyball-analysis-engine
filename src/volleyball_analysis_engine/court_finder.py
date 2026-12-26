"""Look for the court in one moment of the stored media.

A person who locks the court of a match starts from what the model sees at the moment on screen.
The job is a rally scan with another recipe: the same media, the same model, another question.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, cast

import cv2
import numpy as np
from numpy.typing import NDArray
from volleyball_monitoring_ai import RallyScanJobRequest
from volleyball_monitoring_ai.provider_callback import ProviderResultArtifact

from .fixed_court import CourtMatch, FixedCourtLibrary
from .multitask_provider import COURT60_WORLD_XY
from .rally_scan import SourceSegment
from .unified_perception import INPUT_HEIGHT, INPUT_WIDTH, ClipState, UnifiedPerception
from .unified_provider import COURT60_FROM_17

RECIPE = "court-find/single-view-v1"
LOOKS = 5
"""Frames that are asked, so that a player on a line in one of them does not decide."""
SPACING_SECONDS = 0.4
MOTION_STEP_SECONDS = 1 / 30
MINIMUM_VOTES = 2

Matrix = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class FoundCourt:
    """The court in the picture, or nothing when neither the model nor the library knows it."""

    court_to_image: Matrix | None
    score: float
    source: str


def fit_court(points: NDArray[np.float64]) -> Matrix | None:
    """Fit the court plane to 60 normalized court points."""
    world = np.asarray(COURT60_WORLD_XY, np.float64)
    size = np.asarray([1920.0, 1080.0])
    matrix, _ = cast(
        "tuple[Matrix | None, Any]", cv2.findHomography(world, points * size, cv2.RANSAC, 6.0)
    )
    if matrix is None:
        return None
    return np.diag([1 / size[0], 1 / size[1], 1.0]) @ matrix


def settle(looks: Sequence[tuple[NDArray[np.float64], float, bool]]) -> FoundCourt | None:
    """Join the 17 points of several looks at the same still view."""
    sure = [(points, score) for points, score, valid in looks if valid]
    if len(sure) < min(MINIMUM_VOTES, len(looks)):
        return None
    points = np.median(np.stack([item[0] for item in sure]), axis=0)
    matrix = fit_court(COURT60_FROM_17 @ points)
    if matrix is None:
        return None
    return FoundCourt(matrix, float(np.median([item[1] for item in sure])), "model")


class CourtFinder:
    """Ask the scan model, and then the measured cameras, for the court of one view."""

    def __init__(self, perception: UnifiedPerception | None, library: FixedCourtLibrary) -> None:
        """Share the model with the rally scan of the same process."""
        self.perception = perception
        self.library = library

    def find(self, segments: Sequence[SourceSegment], at_us: int) -> FoundCourt:
        """Return the court around ``at_us``."""
        segment = next((item for item in segments if item.end_us > at_us), segments[-1])
        frames = _frames(segment, at_us)
        found = None
        if self.perception is not None and frames:
            looks: list[tuple[NDArray[np.float64], float, bool]] = []
            for start in range(0, len(frames), self.perception.batch_size):
                batch = frames[start : start + self.perception.batch_size]
                seen = self.perception.infer(
                    [item[1] for item in batch], [13.0] * len(batch), [], ClipState()
                )
                looks.extend(
                    (np.asarray(item.court_points, np.float64), item.court_score, item.court_valid)
                    for item in seen
                )
            found = settle(looks)
        if found is None and frames:
            view = self.library.match_frame(frames[len(frames) // 2][0])
            if view is not None:
                match = CourtMatch(view[0].name, view[1] @ view[0].court_to_image, view[2])
                found = FoundCourt(match.court_to_image, 1.0, "measured")
        return found or FoundCourt(None, 0.0, "none")


def _frames(
    segment: SourceSegment, at_us: int
) -> list[tuple[NDArray[np.uint8], tuple[NDArray[np.uint8], NDArray[np.uint8], NDArray[np.uint8]]]]:
    """Read some moments around ``at_us``: the picture, and the triplet that the model takes."""
    capture = cv2.VideoCapture(str(segment.path))
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS)) or 30.0
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        middle = round((at_us - segment.start_us) * fps / 1e6)
        step = max(1, round(SPACING_SECONDS * fps))
        stride = max(1, round(MOTION_STEP_SECONDS * fps))
        first = 2 * stride
        wanted = {
            min(max(middle + offset * step, first), max(first, count - 1))
            for offset in range(-(LOOKS // 2), LOOKS // 2 + 1)
        }
        needed = {index - back * stride for index in wanted for back in range(3)}
        kept: dict[int, NDArray[np.uint8]] = {}
        # A stored piece starts at a key frame, so reading on is exact where seeking is not.
        for index in range(max(needed) + 1):
            if not capture.grab():
                break
            if index in needed:
                success, frame = capture.retrieve()
                if success:
                    kept[index] = np.asarray(frame, np.uint8)
    finally:
        capture.release()

    def small(frame: NDArray[np.uint8]) -> NDArray[np.uint8]:
        image = cv2.resize(frame, (INPUT_WIDTH, INPUT_HEIGHT), interpolation=cv2.INTER_AREA)
        return np.asarray(image[:, :, ::-1], np.uint8)

    if not kept:
        return []
    whole = [
        index for index in sorted(wanted) if {index, index - stride, index - 2 * stride} <= {*kept}
    ]
    if not whole:
        last = kept[max(kept)]
        still = small(last)
        return [(last, (still, still, still))]
    return [
        (
            kept[index],
            (small(kept[index]), small(kept[index - stride]), small(kept[index - 2 * stride])),
        )
        for index in whole
    ]


def build_court_artifact(request: RallyScanJobRequest, found: FoundCourt) -> ProviderResultArtifact:
    """Report the court in the form in which a match stores it."""
    body: dict[str, Any] = {
        "schema_version": "1.0.0",
        "provider_job_id": request.provider_job_id,
        "recipe_namespace": RECIPE,
        "court_to_image": (
            None
            if found.court_to_image is None
            else [
                float(item) for item in (found.court_to_image / found.court_to_image[2, 2]).ravel()
            ]
        ),
        "score": found.score,
        "source": found.source,
    }
    canonical = json.dumps(body, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    body["content_sha256"] = hashlib.sha256(canonical.encode()).hexdigest()
    return ProviderResultArtifact(
        part_name="court_find_result",
        kind="RALLY_SCAN_RESULT",
        schema_version="1.0.0",
        content_type="application/json",
        data=json.dumps(body, separators=(",", ":")).encode(),
        filename="court-find-result.json",
    )
