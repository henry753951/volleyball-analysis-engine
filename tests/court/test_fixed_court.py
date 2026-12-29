"""Recognition of measured fixed cameras."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from numpy.typing import NDArray

from volleyball_analysis_engine.court.fixed_court import (
    COURT60_WORLD_XY,
    CourtMatch,
    CourtView,
    FixedCourtLibrary,
    background_features,
    canonical_court_to_image,
    fixed_court_frame,
    project,
)

COURT = np.asarray([[0.03, 0.02, 0.2], [0.0, 0.06, 0.3], [0.0, 0.03, 1.0]])


def scene(seed: int) -> NDArray[np.uint8]:
    generator = np.random.default_rng(seed)
    image = np.full((360, 640, 3), 90, np.uint8)
    for _ in range(420):
        x, y = generator.integers(0, [640, 360])
        size = generator.integers(4, 22, 2)
        color = tuple(int(value) for value in generator.integers(0, 255, 3))
        cv2.rectangle(image, (int(x), int(y)), (int(x + size[0]), int(y + size[1])), color, -1)
    return image


def clip(path: Path, frames: list[NDArray[np.uint8]]) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"mp4v"), 30, (640, 360))
    for frame in frames:
        writer.write(frame)
    writer.release()
    return path


def library(image: NDArray[np.uint8]) -> FixedCourtLibrary:
    return FixedCourtLibrary([CourtView("corner", *background_features(image), COURT)])


def test_same_still_camera_takes_over_the_measured_court(tmp_path: Path) -> None:
    image = scene(1)
    frames = [image.copy() for _ in range(12)]
    for index, frame in enumerate(frames):
        cv2.rectangle(frame, (40 * index, 120), (40 * index + 60, 300), (0, 0, 255), -1)

    match = library(image).match_clip(clip(tmp_path / "a.mp4", frames))

    assert match is not None
    assert match.name == "corner"
    points = np.asarray([[2.0, 2.0], [9.0, 4.5]])
    np.testing.assert_allclose(
        project(match.court_to_image, points), project(COURT, points), atol=0.004
    )


def test_unknown_background_is_not_matched(tmp_path: Path) -> None:
    path = clip(tmp_path / "b.mp4", [scene(2)] * 8)

    assert library(scene(1)).match_clip(path) is None


def test_moving_or_displaced_camera_is_not_matched(tmp_path: Path) -> None:
    image = scene(1)
    panning = [np.roll(image, 2 * index, axis=1) for index in range(12)]
    displaced = [np.roll(image, 60, axis=1)] * 8

    assert library(image).match_clip(clip(tmp_path / "pan.mp4", panning)) is None
    assert library(image).match_clip(clip(tmp_path / "moved.mp4", displaced)) is None


def test_empty_library_never_reads_the_clip(tmp_path: Path) -> None:
    empty = FixedCourtLibrary.load(tmp_path / "missing")

    assert empty.match_clip(tmp_path / "missing.mp4") is None


@pytest.mark.parametrize("turned", [False, True])
@pytest.mark.parametrize("mirrored", [False, True])
def test_court_ends_read_left_to_right_and_far_side_first(*, turned: bool, mirrored: bool) -> None:
    measured = COURT.copy()
    if turned:
        measured = measured @ np.asarray([[-1.0, 0, 18], [0, -1, 9], [0, 0, 1]])
    if mirrored:
        measured = measured @ np.asarray([[1.0, 0, 0], [0, -1, 9], [0, 0, 1]])

    matrix = canonical_court_to_image(measured, 16 / 9)

    left_far, right_far, left_near = project(matrix, np.asarray([[6.0, 3], [12, 3], [6, 6]]))
    assert left_far[0] < right_far[0]
    assert left_near[1] > left_far[1]


def test_points_outside_the_picture_are_reported_without_a_position() -> None:
    shifted = np.asarray([[1.0, 0, 0.4], [0, 1, 0], [0, 0, 1]]) @ COURT

    court = fixed_court_frame(CourtMatch("corner", shifted, 100), 5, width=1920, height=1080)

    assert len(court.keypoints) == 60
    positions = [item.frame_pos_px for item in court.keypoints]
    assert None in positions
    assert all(0 <= x <= 1920 and 0 <= y <= 1080 for x, y in filter(None, positions))
    assert all((item.confidence == 0) == (item.frame_pos_px is None) for item in court.keypoints)


def test_court60_world_points_preserve_base_anchors_and_dense_edge_order() -> None:
    assert len(COURT60_WORLD_XY) == 60
    assert COURT60_WORLD_XY[:10] == (
        (0.0, 0.0),
        (6.0, 0.0),
        (9.0, 0.0),
        (12.0, 0.0),
        (18.0, 0.0),
        (18.0, 9.0),
        (12.0, 9.0),
        (9.0, 9.0),
        (6.0, 9.0),
        (0.0, 9.0),
    )
    assert COURT60_WORLD_XY[10:15] == (
        (1.0, 0.0),
        (2.0, 0.0),
        (3.0, 0.0),
        (4.0, 0.0),
        (5.0, 0.0),
    )
