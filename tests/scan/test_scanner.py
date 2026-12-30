"""Rally scan decoding, features and result ownership."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from numpy.typing import NDArray
from volleyball_monitoring_ai import RallyScanJobRequest

from volleyball_analysis_engine.court.fixed_court import CourtMatch
from volleyball_analysis_engine.scan import scanner as rally_scan
from volleyball_analysis_engine.scan.rally_signs import (
    NAMES,
    SIDE_NAMES,
    at_the_end_lines,
    ball_place,
    on_marked_court,
    sample_signs,
    side_signs,
)
from volleyball_analysis_engine.scan.scanner import (
    RATE_HZ,
    RECIPE,
    Observation,
    RallyCandidate,
    SourceSegment,
    build_rally_scan_artifact,
    find_rallies,
    sample_frames,
    serving_side,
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


Row = dict[str, Any]


def _row(ball: tuple[float, float] | None, *, away: float = 0.0, detail: str = "stand") -> Row:
    """Six on each side; `away` is how far everybody has gone, in metres."""
    people = [
        {
            "id": i,
            "role": "player",
            "skill": "none",
            "detail": detail,
            "box": [[100 + 80 * i, 300], [140 + 80 * i, 480]],
            "court_xy_m": [(-7 + 2.2 * (i % 6)) / 2 + (5 if i > 5 else -4), i % 6 - 2.5 + away],
            "height_m": 0.0,
        }
        for i in range(12)
    ]
    seen = None if ball is None else {"center": ball, "score": 0.9}
    return {"people": people, "ball": seen, "shot": 0, "court_homography": [[1.0]]}


def _film(rallies: list[tuple[int, int]], samples: int) -> list[Observation]:
    """Between the rallies everybody stands; in a rally they run and the ball is in the air."""
    rows: list[Row] = []
    for index in range(samples):
        row = _row(None)
        if any(first <= index <= last for first, last in rallies):
            away = 0.4 * abs(index % 6 - 3)
            row = _row((400 + 90 * (index % 6), 200), away=away, detail="side-step")
        rows.append(row)
    signs = sample_signs(rows, 1 / RATE_HZ)
    return [
        Observation(index * 200_000, tuple(shown), ball_place(row), sides=side_signs(row))
        for index, (row, shown) in enumerate(zip(rows, signs, strict=True))
    ]


def test_find_rallies_in_capture_time() -> None:
    """Two rallies with a pause between them, each with some room around it."""
    film = _film([(60, 100), (170, 200)], 260)
    rallies = find_rallies(film, start_us=0, end_us=52_000_000)
    assert len(rallies) == 2
    for rally, (first, last) in zip(rallies, [(60, 100), (170, 200)], strict=True):
        assert rally.start_us < first * 200_000 < rally.start_us + 4_000_000
        assert abs(rally.end_us - last * 200_000) < 3_000_000
        assert 0 < rally.confidence <= 1


def test_the_side_of_the_server_has_to_be_clear() -> None:
    assert [serving_side(odds) for odds in (2.0, -2.0, 0.1)] == ["left", "right", None]


def test_a_mirrored_film_has_mirrored_sides() -> None:
    """Who stands how is told for the left side first, with the server behind the end line."""
    server: dict[str, Any] = {"role": "player", "court_xy_m": [9.4, 1.0], "detail": "serve"}
    others: list[dict[str, Any]] = [
        {"role": "player", "court_xy_m": [-8.0, 1.0], "detail": "ready"},
        {"role": "player", "court_xy_m": [-1.0, -2.0], "detail": "stand"},
        {"role": "coach", "court_xy_m": [-9.5, 1.0], "detail": "stand"},
        {"role": "player", "court_xy_m": None, "detail": "stand"},
    ]
    people = [server, *others]
    assert at_the_end_lines({"people": people}) == (0.0, 2.0)
    signs = side_signs({"people": people})
    left, right = signs[: len(SIDE_NAMES)], signs[len(SIDE_NAMES) :]
    assert left == pytest.approx((2 / 6, 1 / 3, 1 / 3, 0.5, 0.5, 0.5, 0.5, 0.0))
    assert right[SIDE_NAMES.index("server")] == 1.0
    turned = [
        {**person, "court_xy_m": place and [-place[0], place[1]]}
        for person in people
        for place in [person["court_xy_m"]]
    ]
    assert side_signs({"people": turned}) == pytest.approx((*right, *left))


def test_nothing_is_found_in_a_pause() -> None:
    assert find_rallies(_film([], 200), start_us=0, end_us=40_000_000) == []
    assert find_rallies([], start_us=0, end_us=40_000_000) == []


def test_missing_media_stops_play_and_padding() -> None:
    film = [item for item in _film([(60, 130)], 200) if not 95 <= item.time_us // 200_000 < 110]
    for rally in find_rallies(film, start_us=0, end_us=40_000_000):
        assert rally.end_us <= 95 * 200_000 or rally.start_us >= 110 * 200_000


def _named(rows: list[Row]) -> dict[str, float]:
    return dict(zip(NAMES, sample_signs(rows, 0.2)[-1], strict=True))


def test_sample_signs_name_every_column_and_ignore_the_officials() -> None:
    rows = [_row((640, 200)), _row((640, 200), away=0.6, detail="side-step")]
    signs = _named(rows)
    assert (signs["both sides"], signs["sidesteps"], signs["ball above all"]) == (1.0, 1.0, 1.0)
    assert signs["mean speed"] == pytest.approx(1.0)
    assert ball_place(rows[0]) == (0.5, pytest.approx(200 / 720))
    referee = {**rows[1]["people"][0], "role": "first referee", "detail": "serve"}
    assert _named([rows[0], {**rows[1], "people": [*rows[1]["people"], referee]}]) == signs
    empty = sample_signs([{"people": [], "ball": None, "shot": 0}], 0.2)[0]
    assert len(empty) == len(NAMES)
    assert np.isfinite(empty).all()


def test_nobody_runs_across_a_cut() -> None:
    before, after = _row(None), _row(None, away=3.0) | {"shot": 1}
    assert _named([before, after])["top speed"] == 0.0


def test_result_reports_only_rallies_owned_by_the_core() -> None:
    """The neighbouring job owns a rally centred on its side of the boundary."""
    artifact = build_rally_scan_artifact(
        _request(),
        [
            RallyCandidate(50_000_000, 62_000_000, 0.9),
            RallyCandidate(112_000_000, 126_000_000, 0.8764, "left"),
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
            "serving_side": "left",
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


def test_a_locked_court_tells_who_stands_behind_the_end_line() -> None:
    """The model saw no court; the person who locked it knows where everybody is."""
    # 18 by 9 metres in the lower half of the picture, seen from above.
    court = CourtMatch("marked", np.asarray([[0.04, 0, 0.14], [0, 0.05, 0.5], [0, 0, 1]]), 0)
    row = _row(None)
    row["court_homography"] = None
    row["people"] = [{**row["people"][0], "court_xy_m": None, "box": [[80, 300], [120, 504]]}]
    placed = on_marked_court([row], court)[0]
    assert placed["people"][0]["court_xy_m"] == pytest.approx([-10.547, -0.5], abs=0.01)
    assert row["people"][0]["court_xy_m"] is None
    assert at_the_end_lines(placed) == (1.0, 0.0)
    signs = sample_signs([placed], 1 / RATE_HZ)[0]
    assert signs[NAMES.index("server behind")] == signs[NAMES.index("court")] == 1.0


class _Runner:
    def __init__(self) -> None:
        self.batches: list[int] = []

    def sample_frames(self, images: list[NDArray[np.uint8]], fps: float) -> list[dict[str, object]]:
        assert fps == RATE_HZ
        self.batches.append(len(images))
        return [{"people": [], "ball": None, "shot": 0} for _ in images]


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
    locked = CourtMatch("marked", np.diag([0.05, 0.1, 1.0]), 0)
    assert not scanner.has_seen("a", 0, locked)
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
