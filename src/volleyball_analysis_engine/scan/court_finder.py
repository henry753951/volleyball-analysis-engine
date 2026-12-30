"""Look for the court in stored media.

A person who locks the court of a match starts from what the model sees at the moment on screen.
Without a person the court of a still camera comes from some minutes of film, see `empty_hall`.
Both jobs are a rally scan with another recipe: the same media and model, another question.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

import cv2
import numpy as np
from numpy.typing import NDArray
from volleyball_monitoring_ai import RallyScanJobRequest
from volleyball_monitoring_ai.provider_callback import ProviderResultArtifact

from volleyball_analysis_engine.court.empty_hall import empty_hall, find_court
from volleyball_analysis_engine.court.fixed_court import FixedCourtLibrary, project
from volleyball_analysis_engine.perception.provider import LANDMARKS, court_matrix

from .scanner import SAMPLE_SIZE, SampleRunner, SourceSegment

RECIPE = "court-find/single-view-v1"
HALL_RECIPE = "court-find/empty-hall-v1"
LOOKS = 5
"""Frames that are asked, so that a player on a line in one of them does not decide."""
SPACING_SECONDS = 0.4
MAXIMUM_SHIFT = 0.04
MINIMUM_VOTES = 2

STANDING = frozenset({"stand", "ready", "walk"})
FEET_IN_VIEW = 0.99
"""Share of the height of the picture. Below it the feet may be cut off."""

Matrix = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class FoundCourt:
    """The court in the picture, or nothing when neither the model nor the library knows it."""

    court_to_image: Matrix | None
    score: float
    source: str


def settle(looks: Sequence[Matrix | None], *, target: int) -> FoundCourt | None:
    """Use a consensus of projected court lines, anchored to the requested camera view."""
    samples: list[tuple[int, Matrix]] = []
    for index, matrix in enumerate(looks):
        if matrix is None:
            continue
        points = project(matrix, LANDMARKS)
        if np.isfinite(points).all():
            samples.append((index, points))
    if not samples:
        return None
    # A nearby cut must not replace the selected view with the more frequent one.
    _, reference = min(samples, key=lambda item: abs(item[0] - target))
    agreed = [
        points
        for _, points in samples
        if np.median(np.linalg.norm(points - reference, axis=1)) <= MAXIMUM_SHIFT
    ]
    if len(agreed) < min(MINIMUM_VOTES, len(looks)):
        return None
    typical = np.median(np.stack(agreed), axis=0)
    matrix, _ = cast("tuple[Matrix | None, Any]", cv2.findHomography(LANDMARKS, typical))
    if matrix is None or not np.isfinite(matrix).all() or not matrix[2, 2]:
        return None
    return FoundCourt(matrix, len(agreed) / len(looks), "model")


class CourtFinder:
    """Ask the shared runner, then match a measured view if no reliable court is found."""

    def __init__(self, runner: SampleRunner | None, library: FixedCourtLibrary) -> None:
        """Share the runner and its loaded weights with rally scanning."""
        self.runner = runner
        self.library = library

    def find(self, segments: Sequence[SourceSegment], at_us: int) -> FoundCourt:
        """Return the court around the requested presentation time."""
        segment = next((item for item in segments if item.start_us <= at_us < item.end_us), None)
        if segment is None:
            return FoundCourt(None, 0.0, "none")
        frames, target = _frames(segment, at_us)
        if frames and self.runner is not None:
            rows = self.runner.sample_frames(frames, fps=1 / SPACING_SECONDS)
            if len(rows) != len(frames):
                message = "court finder expected one observation per image"
                raise ValueError(message)
            shot = rows[target].get("shot")
            looks = [court_matrix(row) if row.get("shot") == shot else None for row in rows]
            found = settle(looks, target=target)
            if found:
                return found
        if frames:
            view = self.library.match_frame(frames[target])
            if view is not None:
                return FoundCourt(view[1] @ view[0].court_to_image, 1.0, "measured")
        return FoundCourt(None, 0.0, "none")

    def find_in_hall(self, segments: Sequence[SourceSegment]) -> FoundCourt:
        """Return the court of a camera that stands still; one picture of every segment counts."""
        looks = [image for item in segments if (image := _first_frame(item)) is not None]
        hall = empty_hall(looks)
        if hall is None or self.runner is None:
            return FoundCourt(None, 0.0, "none")
        rows = self.runner.sample_frames(looks, fps=1 / SPACING_SECONDS)
        found = find_court(hall, _standing(rows))
        if found is None:
            return FoundCourt(None, 0.0, "none")
        return FoundCourt(found.court_to_image, found.worth, "hall")


def _standing(rows: Sequence[Mapping[str, Any]]) -> Matrix:
    """Middle of the feet, their height and that of the head of everybody who stands upright."""
    boxes = [
        person["box"]
        for row in rows
        for person in row["people"]
        if person.get("role") == "player"
        and person.get("detail") in STANDING
        and person["box"][1][1] < FEET_IN_VIEW * SAMPLE_SIZE[1]
    ]
    people = [((left + right) / 2, bottom, top) for (left, top), (right, bottom) in boxes]
    return np.asarray(people, np.float64).reshape(-1, 3)


def _first_frame(segment: SourceSegment) -> NDArray[np.uint8] | None:
    capture = cv2.VideoCapture(str(segment.path))
    try:
        success, image = capture.read()
    finally:
        capture.release()
    if not success:
        return None
    return np.asarray(cv2.resize(image, SAMPLE_SIZE, interpolation=cv2.INTER_AREA), np.uint8)


def _frames(segment: SourceSegment, at_us: int) -> tuple[list[NDArray[np.uint8]], int]:
    """Read up to five BGR frames and keep the selected index, even at a segment edge."""
    if segment.path is None:
        return [], 0
    capture = cv2.VideoCapture(str(segment.path))
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if not np.isfinite(fps) or fps <= 0:
            return [], 0
        count = max(1, round((segment.end_us - segment.start_us) * fps / 1e6))
        middle = min(round((at_us - segment.start_us) * fps / 1e6), count - 1)
        step = max(1, round(SPACING_SECONDS * fps))
        wanted = {
            middle + offset * step
            for offset in range(-(LOOKS // 2), LOOKS // 2 + 1)
            if 0 <= middle + offset * step < count
        }
        kept: dict[int, NDArray[np.uint8]] = {}
        # Reading forward from the key frame avoids imprecise seeking.
        for index in range(max(wanted) + 1):
            if not capture.grab():
                break
            if index in wanted:
                success, frame = capture.retrieve()
                if success:
                    kept[index] = np.asarray(frame, np.uint8)
    finally:
        capture.release()
    if not kept:
        return [], 0
    positions = list(kept)
    target = min(range(len(positions)), key=lambda i: abs(positions[i] - middle))
    return list(kept.values()), target


def build_court_artifact(request: RallyScanJobRequest, found: FoundCourt) -> ProviderResultArtifact:
    """Report the court in the form in which a match stores it."""
    body: dict[str, Any] = {
        "schema_version": "1.0.0",
        "provider_job_id": request.provider_job_id,
        "recipe_namespace": request.recipe_namespace,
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
