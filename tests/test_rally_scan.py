"""Rally scan decoding, features and result ownership."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from numpy.typing import NDArray
from volleyball_monitoring_ai import RallyScanJobRequest

from volleyball_analysis_engine import rally_scan
from volleyball_analysis_engine.rally_scan import (
    RATE_HZ,
    RECIPE,
    Observation,
    RallyCandidate,
    SourceSegment,
    build_rally_scan_artifact,
    find_rallies,
    observation,
    sample_frames,
)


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


def _frame(index: int, phase: str = "receive", *, strike: bool = False) -> Observation:
    return Observation(index * 200_000, strike, phase, 0.9, 0.4 + 0.1 * (index % 2), 0.3)


def test_find_rallies_in_capture_time() -> None:
    """Brief ball loss does not split a rally, but idle gaps separate two rallies."""
    observations = [
        _frame(i) if (50 <= i < 120 and i != 70) or 145 <= i < 156 else Observation(i * 200_000)
        for i in range(200)
    ]
    rallies = find_rallies(observations, start_us=0, end_us=40_000_000)
    assert [(r.start_us, r.end_us) for r in rallies] == [
        (8_600_000, 25_000_000),
        (27_600_000, 32_200_000),
    ]
    assert rallies[0].confidence == pytest.approx(0.9)


def test_missing_media_and_cuts_stop_play_and_padding() -> None:
    first = [_frame(i) for i in range(10)]
    second = [_frame(i) for i in range(30, 40)]
    third = [Observation(8_000_000, cut=True), *[_frame(i) for i in range(41, 51)]]
    rallies = find_rallies([*first, *second, *third], start_us=0, end_us=10_100_000)
    assert [(r.start_us, r.end_us) for r in rallies] == [
        (0, 2_000_000),
        (6_000_000, 8_000_000),
        (8_000_000, 10_100_000),
    ]


def test_serve_only_cues_require_corresponding_play() -> None:
    """The model calls some between-point balls serves. Preserve a real short service error."""
    flight = [_frame(i, "serve") for i in range(3, 7)]
    assert not find_rallies(flight, start_us=0, end_us=6_000_000)
    frames = [Observation(400_000, strike=True), *flight]
    assert len(find_rallies(frames, start_us=0, end_us=6_000_000)) == 1
    assert not find_rallies(frames[:3], start_us=0, end_us=6_000_000)
    still = [Observation(i * 200_000, True, "serve", 0.9, 0.3, 0.4) for i in range(20)]
    assert not find_rallies(still, start_us=0, end_us=6_000_000)


def test_frame_uses_player_roles_and_live_ball_signals() -> None:
    players = [{"role": "player", "skill": "none", "detail": "walk"}] * 8
    referee = {"role": "first referee", "skill": "spiking", "detail": "serve"}
    ball = {"phase": "serve", "center": [640, 180], "score": 0.8}
    frame = {"people": [*players, referee], "ball": ball, "group": "right serve"}
    assert observation(42, frame) == Observation(42, False, "serve", 0.8, 0.5, 0.25)
    for change in ({"phase": "dead"}, {"score": 0.1}, {"center": [-2, 20]}):
        assert observation(42, {**frame, "ball": {**ball, **change}}) == Observation(42)
    assert observation(42, {**frame, "people": [referee]}) == Observation(42)
    assert observation(42, {**frame, "ball": None}) == Observation(42)
    run_up = {"role": "player", "detail": "serve run-up"}
    assert observation(42, {"people": [*players, run_up], "ball": None}).strike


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
def test_sampling_keeps_five_images_per_second_across_files(tmp_path: Path, fps: int) -> None:
    """The runner receives BGR images and the files join on the capture clock."""
    paths: list[Path] = []
    for part in range(2):
        path = tmp_path / f"{part}.mp4"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"mp4v"), fps, (64, 36))
        for index in range(fps * 2):
            level = round(255 * index / (fps * 2))
            writer.write(np.full((36, 64, 3), (level, 64, 8), np.uint8))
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
    assert middle.image.shape == (720, 1280, 3)
    assert middle.image.mean(axis=(0, 1)) == pytest.approx([128, 64, 8], abs=5)


def test_unreadable_media_fails_the_job(tmp_path: Path) -> None:
    """A broken segment is an error, not an empty result."""
    broken = tmp_path / "broken.mp4"
    broken.write_bytes(b"not a video")
    with pytest.raises(ValueError, match="cannot open"):
        list(sample_frames([SourceSegment(broken, 0, 1_000_000)]))


class _Runner:
    def __init__(self) -> None:
        self.batches: list[int] = []

    def sample_frames(self, images: list[NDArray[np.uint8]], fps: float) -> list[dict[str, object]]:
        assert fps == RATE_HZ
        self.batches.append(len(images))
        return [{"people": [], "ball": None} for _ in images]


def test_media_is_looked_at_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A second scan of cached media needs neither its file nor more inference."""
    runner = _Runner()
    scanner = rally_scan.RallyScanner(runner, batch_size=2)
    image = np.zeros((2, 3, 3), np.uint8)

    def sample(segments: list[SourceSegment]) -> list[rally_scan.Sample]:
        assert segments[0].path
        return [rally_scan.Sample(segments[0].start_us + i * 200_000, image) for i in range(3)]

    monkeypatch.setattr(rally_scan, "sample_frames", sample)
    assert scanner.scan([SourceSegment(tmp_path / "a", 0, 10_000_000, "a")]) == []
    assert scanner.has_seen("a", 0)
    assert not scanner.has_seen("a", 10_000_000)
    scanner.scan(
        [
            SourceSegment(None, 0, 10_000_000, "a"),
            SourceSegment(tmp_path / "b", 10_000_000, 20_000_000, "b"),
        ]
    )
    assert runner.batches == [2, 1, 2, 1]


def test_skip_close_replay_and_join_an_interrupted_exchange() -> None:
    """A new serve or a cut prevents joining two bursts. A camera without a court still works."""

    def scan(*, cut: bool = False, serve: bool = False, wide: bool = True) -> list[RallyCandidate]:
        items: list[Observation] = []
        for i in range(60):
            if i in range(5, 10) or i in range(28, 34) or i in range(50, 56):
                phase = "serve" if i == 28 and serve else "receive"
                items.append(
                    Observation(
                        i * 200_000,
                        True,
                        phase,
                        0.8,
                        0.2 + 0.1 * (i % 2),
                        0.3,
                        cut and i == 28,
                        wide and i < 50,
                    )
                )
            else:
                items.append(Observation(i * 200_000))
        return find_rallies(items, start_us=0, end_us=12_000_000)

    assert len(scan()) == 1
    assert len(scan(cut=True)) == 2
    assert len(scan(serve=True)) == 2
    assert len(scan(wide=False)) == 3
