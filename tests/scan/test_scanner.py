"""Rally scan decoding, features and result ownership."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from numpy.typing import NDArray
from volleyball_monitoring_ai import RallyScanJobRequest

from volleyball_analysis_engine.scan import scanner as rally_scan
from volleyball_analysis_engine.scan.rally_signs import NAMES, ball_place, sample_signs
from volleyball_analysis_engine.scan.scanner import (
    RATE_HZ,
    RECIPE,
    Observation,
    RallyCandidate,
    SourceSegment,
    build_rally_scan_artifact,
    find_rallies,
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


PLAYERS = [
    {
        "role": "player",
        "skill": "none",
        "detail": "stand",
        "box": [[100 + 80 * i, 300], [140 + 80 * i, 480]],
        "court_xy_m": [-6 + 1.1 * i, 0.5],
        "height_m": 0.0,
    }
    for i in range(12)
]


def _row(phase: str | None, group: str, *, x: float = 640.0) -> dict[str, object]:
    ball = None if phase is None else {"phase": phase, "center": [x, 200], "score": 0.9}
    return {"people": PLAYERS, "ball": ball, "group": group, "court_homography": [[1.0]]}


def _film(rallies: list[tuple[int, int]], samples: int) -> list[Observation]:
    """Between the rallies the ball is dead; every rally begins with a serve from the left."""
    order = ["receive", "set", "spike", "receive", "set", "spike"]
    teams = ["pass", "set", "spike", "pass", "set", "spike"]
    found: list[Observation] = []
    for index in range(samples):
        row = _row("dead", "left winpoint")
        for first, last in rallies:
            if first - 5 <= index < first + 4:
                row = _row("serve", "left serve", x=150 + 60 * (index - first + 5))
            elif first + 4 <= index <= last:
                step = (index - first - 4) // 6 % 6
                side = "right" if (index - first - 4) // 18 % 2 == 0 else "left"
                row = _row(order[step], f"{side} {teams[step]}", x=400 + 90 * (index % 6))
        found.append(Observation(index * 200_000, tuple(sample_signs(row)), ball_place(row)))
    return found


def test_find_rallies_in_capture_time() -> None:
    """Two rallies with a pause between them, each with some room around it."""
    film = _film([(60, 100), (170, 200)], 260)
    rallies = find_rallies(film, start_us=0, end_us=52_000_000)
    assert len(rallies) == 2
    for rally, (first, last) in zip(rallies, [(60, 100), (170, 200)], strict=True):
        assert rally.start_us < first * 200_000 < rally.start_us + 4_000_000
        assert abs(rally.end_us - last * 200_000) < 3_000_000
        assert 0 < rally.confidence <= 1


def test_nothing_is_found_in_a_pause() -> None:
    assert find_rallies(_film([], 200), start_us=0, end_us=40_000_000) == []
    assert find_rallies([], start_us=0, end_us=40_000_000) == []


def test_missing_media_stops_play_and_padding() -> None:
    film = [item for item in _film([(60, 130)], 200) if not 95 <= item.time_us // 200_000 < 110]
    for rally in find_rallies(film, start_us=0, end_us=40_000_000):
        assert rally.end_us <= 95 * 200_000 or rally.start_us >= 110 * 200_000


def test_sample_signs_name_every_column_and_ignore_the_officials() -> None:
    row = _row("spike", "right_spike")
    signs = dict(zip(NAMES, sample_signs(row), strict=True))
    assert (signs["ball spike"], signs["team spike"], signs["team one-sided"]) == (0.9, 1.0, 0.0)
    assert ball_place(row) == (0.5, pytest.approx(200 / 720))
    referee = {**PLAYERS[0], "role": "first referee", "skill": "spiking", "detail": "serve"}
    crowd = dict(zip(NAMES, sample_signs({**row, "people": [*PLAYERS, referee]}), strict=True))
    assert crowd == signs
    empty = sample_signs({"people": [], "ball": None, "group": None})
    assert len(empty) == len(NAMES)
    assert np.isfinite(empty).all()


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
    scanner = rally_scan.RallyScanner(runner)
    monkeypatch.setattr(rally_scan, "CONTEXT_SAMPLES", 2)
    image = np.zeros((2, 3, 3), np.uint8)

    def sample(segments: list[SourceSegment]) -> list[rally_scan.Sample]:
        assert segments[0].path
        return [rally_scan.Sample(segments[0].start_us + i * 200_000, image) for i in range(3)]

    monkeypatch.setattr(rally_scan, "sample_frames", sample)
    assert scanner.scan([SourceSegment(tmp_path / "a", 0, 600_000, "a")]) == []
    assert scanner.has_seen("a", 0)
    assert not scanner.has_seen("a", 600_000)
    scanner.scan(
        [
            SourceSegment(None, 0, 600_000, "a"),
            SourceSegment(tmp_path / "b", 600_000, 1_200_000, "b"),
        ]
    )
    assert runner.batches == [2, 1, 2, 1]
    # Half a second of a piece of ten could be read: the next look opens it again.
    scanner.scan([SourceSegment(tmp_path / "c", 0, 10_000_000, "c")])
    assert not scanner.has_seen("c", 0)
