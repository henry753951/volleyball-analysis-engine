"""Synthetic host rows exercise the adapter, shot calibration and Provider Work evidence."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from volleyball_monitoring_ai import AIJobRequest

from tests.test_pipeline import job
from volleyball_analysis_engine import cli
from volleyball_analysis_engine.config import Settings
from volleyball_analysis_engine.fixed_court import CourtMatch
from volleyball_analysis_engine.geometry import estimate_homography, project_normalized_frame_point
from volleyball_analysis_engine.inference import InferenceResult, normalize_frame_bbox
from volleyball_analysis_engine.perframe_provider import (
    DETAIL_SCORE,
    PerframeObservationProvider,
    court_matrix,
    rows_to_inference,
)
from volleyball_analysis_engine.pipeline import AnalysisPipeline
from volleyball_analysis_engine.shot_camera import solve_shot_camera
from volleyball_analysis_engine.worker import build_pipeline

# A level plan centred in a 1280 x 720 reference image.
PLAN = [[50.0, 0, 640], [0, -50.0, 360], [0, 0, 1]]


def player(identity: int = 0) -> dict[str, Any]:
    """Everybody stands at a place of their own."""
    aside = 5 * identity
    return {
        "role": "player",
        "id": identity,
        "score": 0.85,
        "box": [[20 + aside, 10], [60 + aside, 60]],
        "joints2d": [[42 + aside, 20]] * 17,
        "action": "spiking",
        "detail": "spike",
        "action_prob": 0.8,
        "court_xy_m": [-3, -2],
    }


def frame(i: int, shot: int = 0) -> dict[str, Any]:
    return {
        "frame": i,
        "shot": shot,
        "people": [player()],
        "ball": {"center": [42, 20], "score": 0.9, "court_xyz_m": [0, 0, 99]},
        "court_homography": PLAN,
        "group": "left spike",
        "group_prob": 0.83,
    }


def test_reference_court_and_original_pixel_origins_are_distinct() -> None:
    row = frame(1)
    row["people"][0]["court_xy_m"] = [-10, 3]
    result = rows_to_inference([row], width=1920, height=1080, fps=60)
    assert result.balls[0].frame_pos == pytest.approx((42 / 1920, 20 / 1080))
    assert result.balls[0].confidence == 0.9
    assert result.group_activities[0].label == "left spike"
    assert result.group_activities[0].confidence == 0.83
    observed = result.players[0][0]
    assert observed.frame_bbox == pytest.approx((20 / 1920, 10 / 1080, 60 / 1920, 60 / 1080))
    assert observed.court_pos == pytest.approx((-1 / 18, 1.5 / 9))
    assert observed.frame_foot_pos == pytest.approx((140 / 1280, 210 / 720))
    court = result.courts[0]
    assert len(court.keypoints) == 60
    assert court.keypoints[0].world_pos_m == (0, 0)
    assert court.keypoints[0].frame_pos_px == pytest.approx((285, 202.5))
    assert court.keypoints[5].world_pos_m == (18, 9)
    assert court.keypoints[5].frame_pos_px == pytest.approx((1635, 877.5))
    homography = estimate_homography(court)
    assert homography is not None
    projected = project_normalized_frame_point(
        observed.frame_foot_pos,
        homography,
        frame_width=1920,
        frame_height=1080,
    )
    assert projected == pytest.approx(observed.court_pos)


def test_camera_round_trip_from_centred_metres_to_mono_across_along_height() -> None:
    center = np.array([30.0, 9.0, 6.0])
    forward = np.array([4.5, 9, 0]) - center
    forward /= np.linalg.norm(forward)
    right = np.array([0.0, 1, 0])
    rotation = np.stack([right, np.cross(forward, right), forward])
    intrinsic = np.array([[1600, 0, 640], [0, 1600, 360], [0, 0, 1]])
    # In the host's native frame the long axis is +Y and the far side is -X.
    basis = np.column_stack([right, [-1, 0, 0], np.array([4.5, 9, 0]) - center])
    matrix = intrinsic @ rotation @ basis
    rows = ({"court_homography": matrix.tolist()} for _ in range(30))
    result = rows_to_inference(rows, width=1920, height=1080, fps=60)
    camera = solve_shot_camera(result.courts, width=1920, height=1080, fps=60)
    assert camera is not None
    np.testing.assert_allclose(camera.center, center, atol=0.001)
    np.testing.assert_allclose(camera.floor(0, (960, 540)), [4.5, 9], atol=0.001)
    assert camera.at(0)[0][0, 0] == pytest.approx(2400, abs=0.1)


def test_reset_ids_and_keep_poses_and_action_keys_in_step() -> None:
    rows = [frame(1), frame(2), frame(3, 2), frame(4, 0)]
    rows[0]["people"] += [{**player(3), "role": "coach"}, player(7)]
    rows[1]["people"] = [player(7), player(0)]
    rows[1]["people"][0]["anchor"] = [0.45, 0.72]
    rows[1]["people"][0]["joints2d"][9] = [-12, 20]
    result = rows_to_inference(iter(rows), width=100, height=100, fps=60)
    assert result.metadata["shot_starts"] == [0, 2, 3]
    assert result.metadata["shot_track_ids"] == [{"1": 1, "2": 2}, {"3": 3}, {"4": 4}]
    first, second = result.players[1]
    assert second.frame_foot_pos == (0.45, 0.72)
    assert first.track_id == result.players[0][0].track_id
    for i, players in result.players.items():
        for p, pose in zip(players, result.poses[i], strict=True):
            assert p.track_id == p.source_track_id == pose.track_id
            assert result.actions[i, p.track_id].track_id == p.track_id
            assert pose.status == "AVAILABLE"
    points = result.poses[1][1].keypoints
    assert points is not None
    assert points[9] == (-1, -1, -1)
    assert points[10] == (0.77, 0.2, 0.85)


def test_unavailable_observations_stay_absent() -> None:
    row = frame(1)
    row["court_homography"] = None
    row["ball"] = None
    row["people"][0].update(box=[[-10, 20], [30, 120]], court_xy_m=None, joints2d=None)
    row["people"].append({**player(3), "box": [[110, 20], [130, 80]]})
    other = {"court_homography": [[0] * 3] * 3, "ball": {"center": [101, 13]}}
    result = rows_to_inference([row, other], width=100, height=100, fps=60)
    assert result.courts == result.balls == {}
    assert len(result.players[0]) == 1
    assert result.players[0][0].court_pos is None
    assert result.players[0][0].frame_bbox == (0, 0.2, 0.3, 1)
    assert result.poses[0][0].keypoints is None
    assert result.poses[0][0].status == "INFERENCE_FAILED"
    assert result.players[1] == result.poses[1] == ()
    assert court_matrix({"court_homography": [[1, 2]]}) is None


@pytest.mark.parametrize(
    ("detail", "label"),
    [
        ("serve", "serving"),
        ("jump set", "setting"),
        ("block", "blocking"),
        ("serve reception", "digging"),
        ("dig", "digging"),
        ("spike", "spiking"),
    ],
)
def test_specific_contact_types_count_without_the_confidence_of_another_class(
    detail: str, label: str
) -> None:
    row = frame(1)
    row["people"][0]["detail"] = detail
    result = rows_to_inference([row], width=100, height=100, fps=60)
    action = result.actions[0, 1]
    assert action.label == label
    assert action.confidence == (
        row["people"][0]["action_prob"] if label == "spiking" else DETAIL_SCORE
    )


def test_invalid_frames_are_rejected_and_a_person_seen_twice_counts_once() -> None:
    with pytest.raises(ValueError, match="source frame"):
        rows_to_inference([frame(1), frame(3)], width=100, height=100, fps=60)
    with pytest.raises(ValueError, match="empty clip"):
        rows_to_inference([], width=100, height=100, fps=60)
    twice = rows_to_inference([{"people": [player(), player()]}], width=100, height=100, fps=60)
    assert len(twice.players[0]) == 1


class Runner:
    """Record how the persistent hosting interface is used."""

    def __init__(self, directory: Path) -> None:
        """Set up a dummy checkpoint in a temporary directory."""
        self.checkpoint = directory / "fixture.bin"
        self.checkpoint.write_bytes(b"test")
        self.prepared = 0
        self.frames = 3

    def validate_assets(self) -> None:
        """Validate stand-in assets."""

    def prepare(self) -> None:
        """Record model initialization."""
        self.prepared += 1

    def iter_frames(self, path: Path) -> Iterator[dict[str, Any]]:
        """Provide the same observations for any clip."""
        del path
        for i in range(self.frames):
            yield frame(i + 1)


def test_worker_preserves_anchors_and_emits_pose_artifacts(tmp_path: Path) -> None:
    runner = Runner(tmp_path)
    provider = PerframeObservationProvider(runner)
    pipeline = AnalysisPipeline(provider)
    pipeline.prepare()
    clip = tmp_path / "clip.mp4"
    result = pipeline.analyze_provider_work(job(), clip)
    domain = result.bundle.domain
    assert [event.anchor_frame_index for event in domain.contact_events] == ["0", "2"]
    assert [
        event.actors[0].action.label
        for event in domain.contact_events
        if event.actors and event.actors[0].action
    ] == ["spiking", "spiking"]
    assert result.evidence.manifest is not None
    assert domain.extensions["tracking"] == "perframe-repaired"
    assert runner.prepared == 1
    locked = CourtMatch("marked", np.diag([1 / 18, 1 / 9, 1]), 0)
    result2 = provider.infer(clip, job(), lambda _progress, _stage: None, court=locked)
    assert result2.metadata["court_detector"] == "fixed-camera:marked"
    assert result2.courts[0].keypoints[0].frame_pos_px == (0, 0)
    assert runner.prepared == 1
    runner.frames = 2
    with pytest.raises(ValueError, match="frame count mismatch"):
        provider.infer(clip, job(), lambda _progress, _stage: None)


def test_default_pipeline_never_falls_back_to_legacy_weights(tmp_path: Path) -> None:
    pipeline = build_pipeline(Settings(mono_enabled=False, perframe_root=tmp_path))
    assert isinstance(pipeline.provider, PerframeObservationProvider)
    with pytest.raises(FileNotFoundError, match="per-frame asset"):
        pipeline.prepare()


def test_doctor_loads_the_perframe_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    runner = Runner(tmp_path)
    pipeline = AnalysisPipeline(PerframeObservationProvider(runner))
    monkeypatch.setattr(cli, "build_pipeline", lambda _settings: pipeline)  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
    monkeypatch.setattr("shutil.which", lambda name: name)  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
    monkeypatch.setenv("VOLLYAI_DEVICE", "cpu")
    cli.main(["doctor", "--load-models"])
    assert json.loads(capsys.readouterr().out)["streaming_backend"] == "perframe-causal"
    assert runner.prepared == 1


def test_settings_of_removed_models_are_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VOLLYAI_ANALYSIS_MODEL", "perframe")
    monkeypatch.setenv("VOLLYAI_MULTITASK_CHECKPOINT", "/models/volleyball_multitask/best.pth")
    monkeypatch.setenv("VOLLYAI_LOCAL_TRACKER", "deep_eiou")
    assert not any("multitask" in name for name in Settings().model_dump())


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


def test_detector_bbox_overshoot_is_clamped_to_video_coordinates() -> None:
    assert normalize_frame_bbox(
        (-4.75, 20.0, 1924.5, 1083.0),
        width=1920,
        height=1080,
    ) == (0.0, 20.0 / 1080.0, 1.0, 1.0)


def test_single_pass_recorder_only_finishes_valid_jobs(tmp_path: Path) -> None:
    runner = Runner(tmp_path)
    calls: list[str] = []

    class Capture:
        def iter_for_job(self, path: Path, job: AIJobRequest) -> Iterator[dict[str, Any]]:
            assert job.ai_job_id
            calls.append("iter")
            yield from runner.iter_frames(path)

        def finish(self, job: AIJobRequest, result: InferenceResult) -> None:
            assert result.metadata["shot_track_ids"]
            assert job.ai_job_id
            calls.append("finish")

        def discard(self, job: AIJobRequest) -> None:
            assert job.ai_job_id
            calls.append("discard")

    provider = PerframeObservationProvider(runner, Capture())
    provider.infer(tmp_path / "clip.mp4", job(), lambda _progress, _stage: None)
    assert calls == ["iter", "finish", "discard"]
    runner.frames = 1
    with pytest.raises(ValueError, match="frame count mismatch"):
        provider.infer(tmp_path / "clip.mp4", job(), lambda _progress, _stage: None)
    assert calls[-2:] == ["iter", "discard"]
