"""The court that a person locks, and the single look that it starts from."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import cv2
import numpy as np
import pytest
from volleyball_monitoring_ai import RallyScanJobRequest

from volleyball_analysis_engine.court_finder import (
    RECIPE,
    CourtFinder,
    FoundCourt,
    build_court_artifact,
    settle,
)
from volleyball_analysis_engine.fixed_court import FixedCourtLibrary, marked_court, project
from volleyball_analysis_engine.multitask_provider import COURT60_WORLD_XY
from volleyball_analysis_engine.rally_scan import SourceSegment
from volleyball_analysis_engine.unified_perception import UnifiedPerception
from volleyball_analysis_engine.unified_provider import COURT60_FROM_17

COURT = np.asarray([[0.035, -0.02, 0.2], [0.0, 0.03, 0.4], [0.0, -0.03, 1.0]])
EDGES = np.asarray([[0, 0], [6, 0], [12, 0], [18, 0], [18, 9], [12, 9], [6, 9], [0, 9]], float)


def seventeen() -> Any:  # noqa: ANN401
    """Invert the published 60-point layout, so that the test does not repeat it."""
    world = np.linalg.lstsq(COURT60_FROM_17, np.asarray(COURT60_WORLD_XY, float), rcond=None)[0]
    return project(COURT, world)


def test_a_locked_court_is_read_as_the_library_writes_it() -> None:
    match = marked_court({"court_to_image": COURT.ravel().tolist()})
    assert match is not None
    np.testing.assert_allclose(match.court_to_image, COURT)
    assert marked_court(None) is None
    for wrong in ({}, {"court_to_image": [1.0] * 8}, {"court_to_image": [float("nan")] * 9}):
        with pytest.raises(ValueError, match="nine numbers"):
            marked_court(wrong)


def test_several_looks_are_joined_and_one_alone_is_not_enough() -> None:
    points = seventeen()
    moved = points + 0.2
    found = settle(
        [(points, 0.9, True), (points, 0.8, True), (points, 0.7, True), (moved, 0, False)]
    )
    assert found is not None
    assert found.court_to_image is not None
    np.testing.assert_allclose(
        project(found.court_to_image, EDGES), project(COURT, EDGES), atol=2e-3
    )
    assert settle([(points, 0.9, True), (moved, 0.1, False), (moved, 0.1, False)]) is None


def test_the_moment_on_screen_is_looked_at(tmp_path: Path) -> None:
    path = tmp_path / "piece.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"mp4v"), 30, (320, 180))
    for index in range(90):
        writer.write(np.full((180, 320, 3), index * 2, np.uint8))
    writer.release()
    levels: list[float] = []

    def infer(frames: Any, *_: Any) -> list[Any]:  # noqa: ANN401
        levels.extend(float(item[0].mean()) for item in frames)
        return [
            SimpleNamespace(court_points=seventeen(), court_score=0.9, court_valid=True)
            for _ in frames
        ]

    perception = cast("UnifiedPerception", SimpleNamespace(batch_size=2, infer=infer))
    finder = CourtFinder(perception, FixedCourtLibrary(()))
    found = finder.find([SourceSegment(path, 1_000_000, 4_000_000)], 3_000_000)
    assert found.source == "model"
    assert len(levels) == 5
    assert abs(np.median(levels) - 120) < 6
    # At the very end there is nothing after the moment.
    assert finder.find([SourceSegment(path, 0, 3_000_000)], 2_999_000).source == "model"


def answer(request: RallyScanJobRequest, found: FoundCourt) -> Any:  # noqa: ANN401
    data = build_court_artifact(request, found).data
    assert isinstance(data, bytes)
    return json.loads(data)


def test_the_answer_is_what_a_match_stores() -> None:
    request = cast(
        "RallyScanJobRequest", SimpleNamespace(provider_job_id="job", recipe_namespace=RECIPE)
    )
    body = answer(request, FoundCourt(COURT * 2, 0.8, "model"))
    np.testing.assert_allclose(body["court_to_image"], COURT.ravel())
    empty = answer(request, FoundCourt(None, 0.0, "none"))
    assert empty["court_to_image"] is None
