"""Adapter behaviour of the host-provided unified perception model."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from numpy.typing import NDArray

from volleyball_analysis_engine.config import Settings
from volleyball_analysis_engine.multitask_provider import COURT60_WORLD_XY
from volleyball_analysis_engine.unified_perception import ClipState, FramePerception
from volleyball_analysis_engine.unified_provider import (
    COURT60_FROM_17,
    SCORE_CALIBRATION,
    UnifiedObservationProvider,
    distinct_people,
    motion_lag,
    read_batches,
    to_raw_evidence,
)
from volleyball_analysis_engine.worker import build_pipeline

GROUPS = ("right_set", "right_spike", "right_pass", "right_winpoint", "left_winpoint", "left_pass")


def frame(group: NDArray[np.float32] | None = None) -> FramePerception:
    return FramePerception(
        boxes=np.asarray([[0.1, 0.2, 0.3, 0.8], [0.5, 0.5, 0.6, 0.9]], np.float32),
        scores=np.asarray([0.9, 0.01], np.float32),
        keypoints=np.full((2, 17, 2), 0.5, np.float32),
        keypoint_scores=np.ones((2, 17), np.float32),
        actions=np.eye(9, dtype=np.float32)[[4, 0]] * np.float32(0.7),
        identities=np.eye(128, dtype=np.float32)[:2],
        ball_candidates=np.asarray([[0.5, 0.25], [0.9, 0.9]], np.float32),
        ball_scores=np.asarray([0.8, 0.2], np.float32),
        ball_plain_scores=np.asarray([0.8, 0.2], np.float32),
        court_points=np.zeros((17, 2), np.float32),
        court_inside=np.ones(62, np.float32),
        court_score=0.6,
        court_valid=True,
        group=group,
    )


def test_court_points_follow_the_shared_sixty_point_layout() -> None:
    base = np.asarray(COURT60_WORLD_XY[:10])
    pairs = [(0, 1), (0, 9), (9, 8), (4, 3), (4, 5), (5, 6), (2, 7)]
    seventeen = np.concatenate([base, [(base[a] + base[b]) / 2 for a, b in pairs]])

    np.testing.assert_allclose(COURT60_FROM_17 @ seventeen, COURT60_WORLD_XY, atol=1e-9)


def test_evidence_uses_source_pixels_and_drops_empty_queries() -> None:
    raw = to_raw_evidence(frame(), width=1920, height=1080)

    assert raw["labels"].tolist() == [0, 1, 1]
    np.testing.assert_allclose(raw["boxes"][0], [192, 216, 576, 864], rtol=1e-5)
    ball = raw["boxes"][1]
    np.testing.assert_allclose([ball[[0, 2]].mean(), ball[[1, 3]].mean()], [960, 270], rtol=1e-5)
    assert raw["action_labels"].tolist() == [4]
    assert raw["human_keypoints"].shape == (1, 17, 2)
    assert "group_label" not in raw


def test_repeated_boxes_of_one_player_are_reported_once() -> None:
    boxes = np.asarray(
        [[0, 0, 10, 20], [0, 0, 10, 19], [6, 0, 16, 20], [50, 0, 60, 20]], np.float32
    )
    scores = np.asarray([0.5, 0.6, 0.4, 0.02], np.float32)

    assert distinct_people(boxes, scores).tolist() == [1, 2]


def test_weak_players_continue_tracks_but_do_not_start_them() -> None:
    known, calibrated = SCORE_CALIBRATION

    assert np.all(np.diff(calibrated) > 0)
    assert np.interp(0.10, known, calibrated) < Settings().detector_threshold
    assert 0.6 < np.interp(0.15, known, calibrated) < 0.7
    assert np.interp(0.60, known, calibrated) >= 0.7


def test_group_activity_is_mapped_by_name_not_by_previous_order() -> None:
    raw = to_raw_evidence(
        frame(group=np.asarray([0, 0, 0, 0, 0.9, 0.1], np.float32)), width=10, height=10
    )

    assert GROUPS[raw["group_label"]] == "left_winpoint"


@pytest.mark.parametrize(("fps", "expected"), [(25.0, 1), (29.97, 1), (59.94, 2), (119.88, 4)])
def test_motion_spacing_matches_training_rate(fps: float, expected: int) -> None:
    assert motion_lag(fps) == expected


def write_clip(path: Path, frames: int) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"mp4v"), 60, (64, 36))
    for index in range(frames):
        writer.write(np.full((36, 64, 3), index * 8, np.uint8))
    writer.release()


def test_batches_keep_every_frame_once_and_repeat_the_first(tmp_path: Path) -> None:
    clip = tmp_path / "clip.mp4"
    write_clip(clip, 11)

    batches = list(read_batches(clip, size=4, lag=2))

    assert [len(batch) for batch in batches] == [4, 4, 3]
    packets = [item for batch in batches for item in batch]
    assert [item[0] for item in packets] == list(range(11))
    images = [item[2][0] for item in packets]
    for index, (_, _, triplet) in enumerate(packets):
        assert np.array_equal(triplet[1], images[max(0, index - 2)])
        assert np.array_equal(triplet[2], images[max(0, index - 4)])


def test_unreadable_clip_fails_instead_of_returning_no_frames(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="unable to open"):
        list(read_batches(tmp_path / "missing.mp4", size=4, lag=1))


def test_unified_model_is_selected_by_configuration() -> None:
    pipeline = build_pipeline(Settings(analysis_model="unified", mono_enabled=False))

    assert isinstance(pipeline.provider, UnifiedObservationProvider)
    assert pipeline.provider.local_tracker == "model"
    assert pipeline.mono is None
    assert pipeline.analysis_version.startswith("volleyball-unified-v1")
    previous = build_pipeline(Settings(analysis_model="multitask", mono_enabled=False))
    assert previous.analysis_version.startswith("volleyball-multitask-v2")


def test_missing_ball_model_stops_the_worker_before_it_registers(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="missing Mono asset"):
        build_pipeline(Settings(mono_root=tmp_path))


class _Lift:
    def __init__(self, failures: int) -> None:
        self.failures = failures
        self.released = 0

    def lift(self, *_: object) -> str:
        if self.failures:
            self.failures -= 1
            message = "out of memory"
            raise RuntimeError(message)
        return "flight"

    def release_memory(self) -> None:
        self.released += 1


@pytest.mark.parametrize(("failures", "flight"), [(0, "flight"), (1, "flight"), (2, None)])
def test_the_ball_is_lifted_again_after_a_failure(failures: int, flight: str | None) -> None:
    pipeline = build_pipeline(Settings(mono_enabled=False))
    pipeline.mono = _Lift(failures)  # type: ignore[assignment]

    assert pipeline._lift_ball(Path("clip.mp4"), None, []) == flight  # type: ignore[arg-type]  # noqa: SLF001
    assert pipeline.mono.released == failures  # type: ignore[union-attr]


def test_clip_state_is_not_shared_between_clips() -> None:
    first, second = ClipState(), ClipState()
    first.track.append(1)

    assert second.track == []
