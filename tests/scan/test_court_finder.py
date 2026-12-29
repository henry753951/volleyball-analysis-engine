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

from volleyball_analysis_engine.court.fixed_court import FixedCourtLibrary, marked_court, project
from volleyball_analysis_engine.scan.court_finder import (
    RECIPE,
    CourtFinder,
    FoundCourt,
    build_court_artifact,
    settle,
)
from volleyball_analysis_engine.scan.scanner import SampleRunner, SourceSegment

COURT = np.asarray([[0.035, -0.02, 0.2], [0.0, 0.03, 0.4], [0.0, -0.03, 1.0]])
EDGES = np.asarray([[0, 0], [6, 0], [12, 0], [18, 0], [18, 9], [12, 9], [6, 9], [0, 9]], float)


# In the per-frame output, court metres are centred and y points to the far sideline.
HOMOGRAPHY = np.diag([1280, 720, 1]) @ COURT @ np.array([[1, 0, 9], [0, -1, 4.5], [0, 0, 1]])


def test_a_locked_court_is_read_as_the_library_writes_it() -> None:
    match = marked_court({"court_to_image": COURT.ravel().tolist()})
    assert match is not None
    np.testing.assert_allclose(match.court_to_image, COURT)
    assert marked_court(None) is None
    for wrong in ({}, {"court_to_image": [1.0] * 8}, {"court_to_image": [float("nan")] * 9}):
        with pytest.raises(ValueError, match="nine numbers"):
            marked_court(wrong)


def test_several_looks_are_joined_and_one_alone_is_not_enough() -> None:
    moved = COURT.copy()
    moved[0, 2] += 0.25
    found = settle([COURT, COURT, COURT, moved, None], target=2)
    assert found is not None
    assert found.score == pytest.approx(0.6)
    assert found.court_to_image is not None
    np.testing.assert_allclose(
        project(found.court_to_image, EDGES), project(COURT, EDGES), atol=2e-3
    )
    assert settle([COURT, None, None], target=0) is None
    assert settle([COURT, COURT, moved, None, None], target=2) is None
    assert settle([None, None], target=1) is None


def test_the_moment_on_screen_is_looked_at(tmp_path: Path) -> None:
    path = tmp_path / "piece.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"mp4v"), 30, (320, 180))
    for index in range(90):
        writer.write(np.full((180, 320, 3), index * 2, np.uint8))
    writer.release()
    levels: list[float] = []

    def infer(frames: list[Any], fps: float) -> list[dict[str, object]]:
        assert fps == 2.5
        levels.extend(float(item.mean()) for item in frames)
        return [{"court_homography": HOMOGRAPHY.tolist()} for _ in frames]

    runner = cast("SampleRunner", SimpleNamespace(sample_frames=infer))
    finder = CourtFinder(runner, FixedCourtLibrary(()))
    found = finder.find([SourceSegment(path, 1_000_000, 4_000_000)], 3_000_000)
    assert found.source == "model"
    assert found.court_to_image is not None
    np.testing.assert_allclose(
        project(found.court_to_image, EDGES), project(COURT, EDGES), atol=1e-6
    )
    assert len(levels) == 5
    assert abs(np.median(levels) - 120) < 6
    assert finder.find([SourceSegment(path, 0, 3_000_000)], 2_999_000).source == "model"
    assert finder.find([SourceSegment(path, 0, 3_000_000)], 3_000_000).source == "none"

    # An unrecognized frame cannot inherit a court from the other side of a camera cut.
    def cut(frames: list[Any], fps: float) -> list[dict[str, object]]:
        assert fps == 2.5
        return [
            {
                "shot": 0 if index < 2 else 1,
                "court_homography": HOMOGRAPHY.tolist() if index < 2 else None,
            }
            for index in range(len(frames))
        ]

    other = CourtFinder(
        cast("SampleRunner", SimpleNamespace(sample_frames=cut)), FixedCourtLibrary(())
    )
    assert other.find([SourceSegment(path, 0, 3_000_000)], 1_000_000).source == "none"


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
