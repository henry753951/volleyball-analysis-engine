"""Rally scan decoding, features and result ownership."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from volleyball_monitoring_ai import RallyScanJobRequest

from volleyball_analysis_engine import rally_scan
from volleyball_analysis_engine.rally_scan import (
    FEATURE_COUNT,
    RATE_HZ,
    RECIPE,
    Observation,
    RallyCandidate,
    RallyClassifier,
    SourceSegment,
    build_rally_scan_artifact,
    decode_segments,
    find_rallies,
    grid_features,
    sample_frames,
    temporal_context,
)


def _observation(second: float, *, players: int = 12, shift: float = 0.0) -> Observation:
    x = np.arange(players, dtype=np.float32) * 60 + 100 + shift
    boxes = np.stack([x, np.full(players, 300), x + 30, np.full(players, 380)], axis=1)
    return Observation(
        time_us=round(second * 1e6),
        boxes=boxes.astype(np.float32),
        actions=np.zeros((players, 9), np.float32),
        ball=np.asarray([400, 200], np.float32),
        ball_score=0.8,
    )


def _classifier(path: Path, *, recipe: str = RECIPE) -> RallyClassifier:
    """One stump: mean player speed (feature 1) above 0.05 body heights is a rally."""
    np.savez(
        path,
        recipe=np.asarray(recipe),
        feature=np.asarray([1, 0, 0]),
        threshold=np.asarray([0.05, 0.0, 0.0]),
        left=np.asarray([1, 0, 0]),
        right=np.asarray([2, 0, 0]),
        value=np.asarray([0.0, -3.0, 3.0]),
        leaf=np.asarray([False, True, True]),
        roots=np.asarray([0]),
        ensemble=np.asarray([0]),
        baselines=np.asarray([0.0]),
        offsets=np.asarray([-1.0, 0.5]),
    )
    return RallyClassifier(path)


def _request(**override: object) -> RallyScanJobRequest:
    return RallyScanJobRequest.model_validate(
        {
            "schema_version": "1.0.0",
            "provider_job_id": "job",
            "scan_run_id": "run",
            "match_id": "match",
            "capture_session_id": "capture",
            "dvr_program_id": "program",
            "recipe_namespace": RECIPE,
            "core_start_us": "60000000",
            "core_end_us": "120000000",
            "segments": [
                {
                    "ordinal": 0,
                    "media_artifact_id": "media",
                    "init_artifact_id": None,
                    "capture_start_us": "0",
                    "capture_end_us": "180000000",
                }
            ],
            **override,
        }
    )


def test_decoder_ignores_flicker_and_short_bursts() -> None:
    """A brief dip stays inside the rally and a one-second burst is not one."""
    probability = np.full(40 * RATE_HZ, 0.05)
    probability[10 * RATE_HZ : 25 * RATE_HZ] = 0.95
    probability[17 * RATE_HZ] = 0.1
    probability[35 * RATE_HZ : 36 * RATE_HZ] = 0.95
    assert decode_segments(probability) == [(10 * RATE_HZ, 25 * RATE_HZ)]
    assert decode_segments(np.zeros(0)) == []


def test_find_rallies_in_capture_time(tmp_path: Path) -> None:
    """Moving players between two idle periods become one padded rally."""
    observations = [
        _observation(100 + index / RATE_HZ, shift=20.0 * (index % 2) * (50 <= index < 120))
        for index in range(200)
    ]
    rallies = find_rallies(
        observations, _classifier(tmp_path / "c.npz"), start_us=100_000_000, end_us=140_000_000
    )
    assert len(rallies) == 1
    assert rallies[0].start_us == pytest.approx(109_000_000, abs=400_000)
    assert rallies[0].end_us == pytest.approx(124_500_000, abs=400_000)
    assert rallies[0].confidence > 0.9


def test_features_tolerate_empty_frames_and_missing_media() -> None:
    """No players and dropped media never produce NaN."""
    grid = grid_features(
        [_observation(0, players=0), _observation(3)], start_us=0, end_us=4_000_000
    )
    assert grid.shape == (4 * RATE_HZ, FEATURE_COUNT)
    assert np.isfinite(temporal_context(grid)).all()
    assert (grid[1:15] == grid[0]).all()


def test_rejects_a_classifier_for_another_recipe(tmp_path: Path) -> None:
    """Weights and feature definition are versioned together."""
    with pytest.raises(ValueError, match="does not match"):
        _classifier(tmp_path / "c.npz", recipe="other")


def test_result_reports_only_rallies_owned_by_the_core() -> None:
    """The neighbouring job owns a rally centred on its side of the boundary."""
    artifact = build_rally_scan_artifact(
        _request(),
        [
            RallyCandidate(50_000_000, 62_000_000, 0.9),
            RallyCandidate(112_000_000, 126_000_000, 0.8764),
            RallyCandidate(130_000_000, 140_000_000, 0.9),
        ],
    )
    assert isinstance(artifact.data, bytes)
    payload = json.loads(artifact.data)
    assert payload["proposals"] == [
        {
            "start_capture_time_us": "112000000",
            "end_capture_time_us": "126000000",
            "confidence_permille": 876,
        }
    ]


@pytest.mark.parametrize("fps", [30, 60, 120])
def test_sampling_keeps_five_triplets_per_second_across_files(tmp_path: Path, fps: int) -> None:
    """Triplets are 1/30 s apart whatever the source rate, and files join in capture time."""
    paths: list[Path] = []
    for part in range(2):
        path = tmp_path / f"{part}.mp4"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"mp4v"), fps, (64, 36))
        for index in range(fps * 2):
            level = round(255 * index / (fps * 2))
            writer.write(np.full((36, 64, 3), level, np.uint8))
        writer.release()
        paths.append(path)
    frames = list(
        sample_frames(
            [
                SourceSegment(paths[0], 10_000_000, 12_000_000),
                SourceSegment(paths[1], 12_000_000, 14_000_000),
            ]
        )
    )
    times = [item.time_us for item in frames]
    assert times == pytest.approx([10_000_000 + 200_000 * i for i in range(20)], abs=10_000)
    middle = frames[5]
    step = float(middle.image.mean()) - float(middle.previous.mean())
    assert step == pytest.approx(255 / 60, abs=1.5)


def test_unreadable_media_fails_the_job(tmp_path: Path) -> None:
    """A broken segment is an error, not an empty result."""
    broken = tmp_path / "broken.mp4"
    broken.write_bytes(b"not a video")
    with pytest.raises(ValueError, match="cannot open"):
        list(sample_frames([SourceSegment(broken, 0, 1_000_000)]))


def test_media_is_looked_at_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A second scan of the same content needs neither its file nor the model."""
    scanner = rally_scan.RallyScanner(tmp_path, device="cpu")
    classifier = _classifier(tmp_path / "c.npz")

    def load(_: Path) -> RallyClassifier:
        return classifier

    monkeypatch.setattr(rally_scan, "RallyClassifier", load)
    seen: list[int] = []

    def sample(segments: list[SourceSegment]) -> list[int]:
        return [segments[0].start_us]

    def observe(_: object, frames: list[int]) -> list[Observation]:
        seen.extend(frames)
        return [_observation(item / 1e6) for item in frames]

    monkeypatch.setattr(rally_scan, "sample_frames", sample)
    monkeypatch.setattr(rally_scan.RallyScanner, "observe", observe)
    scanner.scan([SourceSegment(tmp_path / "a", 0, 10_000_000, "a")])
    assert scanner.has_seen("a", 0)
    scanner.scan(
        [
            SourceSegment(None, 0, 10_000_000, "a"),
            SourceSegment(tmp_path / "b", 10_000_000, 20_000_000, "b"),
        ]
    )
    assert seen == [0, 10_000_000]
