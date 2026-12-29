"""The host predictor is optional. Exercise the adapter with a tiny CPU-only stream."""

from __future__ import annotations

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from volleyball_analysis_engine import perframe_runner
from volleyball_analysis_engine.background_reader import BackgroundReader
from volleyball_analysis_engine.perframe_runner import Image, Masks, PerframeRunner, Row, once


def test_validation_does_not_load_weights(tmp_path: Path) -> None:
    runner = PerframeRunner(tmp_path, device="cpu")
    assert runner.checkpoint == tmp_path / "model/weights/e30.pt"
    with pytest.raises(FileNotFoundError, match=r"infer\.py"):
        runner.validate_assets()
    with pytest.raises(ValueError, match="Batch size"):
        PerframeRunner(tmp_path, device="cpu", batch_size=0)
    assert runner.sample_frames([], 5.0) == []
    with pytest.raises(OSError, match="Cannot open video"):
        list(runner.iter_frames(tmp_path / "missing.mp4"))


@pytest.fixture
def runner(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> PerframeRunner:
    torch: Any = pytest.importorskip("torch")
    pytest.importorskip("PIL.Image")
    source = tmp_path / "model"
    for name in (
        "infer.py",
        "predict.py",
        "perframe.yml",
        "models/model.py",
        "models/streaming.py",
        "vendor/engine/core/__init__.py",
        "weights/e30.pt",
    ):
        file = source / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.touch()

    class Stream:
        def __init__(self, network: object, *, bf16: bool, graph: bool) -> None:
            assert network is net
            assert not bf16
            assert not graph
            self.seen = 0

        def reset(self) -> None:
            self.seen = 0

        def step(self, video: Any) -> Row:  # noqa: ANN401
            assert torch.is_inference_mode_enabled()
            count = video.shape[1]
            assert 1 <= count <= 4
            stamps = torch.arange(self.seen, self.seen + count)[None]
            self.seen += count
            return {
                "person_valid": torch.ones(1, count, 1, dtype=torch.bool),
                "anchor": torch.ones(1, count, 1, 2),
                "rgb": video,
                "stamp": stamps,
                "mask_fields": torch.zeros(1, count, 1, 18, 2, 2),
                "role": torch.ones(1, count, 1, 5),
                "amodal_box": torch.ones(1, count, 1, 4),
                "roi": torch.ones(1, count, 1, 4),
                "scene_logits": torch.ones(1, count, 3, 2, 2),
            }

    def prepare(image: Any) -> tuple[Any, tuple[int, int]]:  # noqa: ANN401
        return torch.tensor(image.getpixel((0, 0))), image.size

    def record(data: Row, number: int, size: tuple[int, int]) -> Row:
        return {
            "frame": number,
            "size": size,
            "rgb": data["rgb"].tolist(),
            "people": [{"id": int(data["stamp"])}],
        }

    net = object()
    loads: list[Path] = []

    def load(
        root: Path, checkpoint: Path, device: str, accelerator: Path | None
    ) -> tuple[Any, Any, Any]:
        assert accelerator is None
        assert root == source
        assert device == "cpu"
        assert checkpoint == source / "weights/e30.pt"
        assert not loads
        loads.append(checkpoint)
        return (
            SimpleNamespace(
                ChunkStream=Stream, USED=("person_valid", "rgb", "stamp"), record=record
            ),
            net,
            prepare,
        )

    monkeypatch.setattr(perframe_runner, "_load", load)
    return PerframeRunner(tmp_path, device="cpu", batch_size=4)


def test_sparse_bgr_sampling_resets_at_cuts_without_inventing_frames(
    runner: PerframeRunner,
) -> None:
    image = np.full((24, 48, 3), [10, 20, 30], np.uint8)
    other = np.full_like(image, 255)
    rows = runner.sample_frames([image] * 5 + [other] * 2, fps=5)
    assert [row["frame"] for row in rows] == list(range(1, 8))
    assert [row["shot"] for row in rows] == [0] * 5 + [1, 1]
    assert [row["people"][0]["id"] for row in rows] == [0, 1, 2, 3, 4, 0, 1]
    assert rows[0]["rgb"] == [30, 20, 10]
    assert rows[0]["people"][0]["anchor"] == [1, 1]
    assert rows[0]["size"] == (48, 24)
    assert not any("mask_fields" in row for row in rows)


def test_new_stream_per_concurrent_call(runner: PerframeRunner) -> None:
    images = [np.zeros((24, 48, 3), np.uint8)] * 9

    def predict(_: int) -> list[int]:
        rows = runner.sample_frames(images, 5.0)
        return [row["people"][0]["id"] for row in rows]

    with ThreadPoolExecutor(max_workers=3) as pool:
        assert list(pool.map(predict, range(6))) == [list(range(9))] * 6


def test_half_rate_video_and_optional_local_masks(runner: PerframeRunner, tmp_path: Path) -> None:
    path = tmp_path / "sample.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"mp4v"), 30, (64, 36))
    assert writer.isOpened()
    try:
        for color in (0, 0, 0, 255, 255):
            writer.write(np.full((36, 64, 3), color, np.uint8))
    finally:
        writer.release()
    batches: list[tuple[int, int]] = []

    def collect(first: int, masks: Masks) -> None:
        assert set(masks) == {"valid", "box", "roles", "roi", "v", "scene", "part"}
        batches.append((first, len(masks["valid"])))

    rows = list(runner.iter_frames(path, on_masks=collect))
    assert batches == [(1, 2), (3, 1), (4, 2)]
    assert [row["people"][0]["id"] for row in rows] == [0, 2, 4, 0, 2]
    assert rows == list(runner.iter_frames(path))


def test_invalid_frames_and_time_base(runner: PerframeRunner) -> None:
    gray: Image = np.zeros((20, 20), np.uint8)
    with pytest.raises(ValueError, match="BGR"):
        runner.sample_frames([gray], 5)
    with pytest.raises(ValueError, match="Frame rate"):
        runner.sample_frames([gray], float("nan"))


def test_a_broken_film_is_reported_and_a_reader_that_is_left_early_stops() -> None:
    def film() -> Iterator[int]:
        yield 1
        message = "broken"
        raise OSError(message)

    reader = BackgroundReader(film())
    seen: list[int] = []
    with pytest.raises(OSError, match="broken"):
        seen.extend(reader)
    reader.close()

    endless = BackgroundReader(iter(int, 1))
    assert next(iter(endless)) == 0
    endless.close()
    assert not endless.running


def test_only_full_batches_run_compiled() -> None:
    """Another size would be compiled anew in the middle of a match."""

    def plain(_: object) -> str:
        return "plain"

    def compiled(_: object) -> str:
        return "compiled"

    torch = SimpleNamespace(compile=Mock(return_value=compiled))
    forward = perframe_runner.for_full_batches(plain, torch)
    full = np.zeros(perframe_runner.FULL_BATCH)
    assert forward(full) == "compiled"
    assert forward([full, np.zeros(1)]) == "compiled"
    assert forward(np.zeros(3)) == "plain"
    torch.compile.assert_called_once_with(plain, dynamic=False)


def test_a_repeated_picture_is_looked_at_once() -> None:
    """The copies are only counted; a still film is looked at again now and then."""
    pictures = [np.zeros((360, 640, 3), np.uint8) for _ in range(3)]
    pictures[1][100:200, 100:200] = 200
    pictures[2][100:200, 300:400] = 200
    shown: list[int] = []
    film = [pictures[0], pictures[1], pictures[1], pictures[2]]
    assert len(list(once(film, shown))) == 3
    assert shown == [1, 2, 1]
    shown.clear()
    assert len(list(once([pictures[0]] * 7, shown))) == 3
    assert shown == [3, 3, 1]


def test_a_ball_alone_in_a_still_hall_moves_the_picture() -> None:
    """Noise all over is a repeated picture, one small spot that changes is not."""
    noise = np.random.default_rng(0)
    still = np.full((360, 640, 3), 90, np.uint8)
    film = [still.copy() for _ in range(3)]
    for y, x in zip(noise.integers(0, 360, 150), noise.integers(0, 640, 150), strict=True):
        film[1][y, x] = 130
    cv2.circle(film[2], (300, 200), 6, (240, 240, 240), -1)
    shown: list[int] = []
    assert len(list(once(film, shown))) == 2
    assert shown == [2, 1]
