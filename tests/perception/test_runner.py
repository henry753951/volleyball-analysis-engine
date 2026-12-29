"""The host predictor is optional. Exercise the adapter with a tiny CPU-only stream."""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from volleyball_analysis_engine.perception import runner as runner_module
from volleyball_analysis_engine.perception.film import Image
from volleyball_analysis_engine.perception.model import HostModel
from volleyball_analysis_engine.perception.rows import Row
from volleyball_analysis_engine.perception.runner import Masks, PerframeRunner


def test_validation_does_not_load_weights(tmp_path: Path) -> None:
    runner = PerframeRunner(tmp_path, device="cpu")
    assert runner.checkpoint == tmp_path / "model/weights/missing.pt"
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
        "perframe.yml",
        "models/model.py",
        "models/streaming.py",
        "vendor/engine/core/__init__.py",
        "weights/e14.pt",
    ):
        file = source / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.touch()

    class Stream:
        def __init__(self, network: object, *, bf16: bool, graph: bool, half_rate: bool) -> None:
            assert network is net
            assert not bf16
            assert not graph
            assert half_rate
            self.seen = 0

        def reset(self) -> None:
            self.seen = 0

        def step(self, video: Any) -> Row:  # noqa: ANN401
            assert torch.is_inference_mode_enabled()
            count = video.shape[1]
            assert count == 4, "every batch is full"
            stamps = torch.arange(self.seen, self.seen + count)[None]
            self.seen += count
            return {
                "person_valid": torch.ones(1, count, 1, dtype=torch.bool),
                "anchor": torch.ones(1, count, 1, 2),
                "rgb": video,
                "stamp": stamps,
                "ball_hit": stamps / 100,
                "mask_fields": torch.zeros(1, count, 1, 18, 2, 2),
                "role": torch.ones(1, count, 1, 5),
                "amodal_box": torch.ones(1, count, 1, 4),
                "roi": torch.ones(1, count, 1, 4),
                "scene_logits": torch.ones(1, count, 3, 2, 2),
            }

    def record(data: Row, number: int, shot: int, size: tuple[int, int], least: float) -> Row:
        assert least < 0.3
        place = [float(number)]
        person = {"box": place, "joints2d": place, "joints3d_m": place, "court_xy_m": place}
        return {
            "frame": number,
            "shot": shot,
            "size": size,
            "rgb": data["rgb"][:, 0, 0].tolist(),
            "ball": None,
            "people": [{"id": int(data["stamp"]), "slot": 0, "height_m": 0.0, **person}],
        }

    net = SimpleNamespace(kinematics=SimpleNamespace(tempo=0.0))

    def load(folder: Path, device: str, batch: int, accelerator: Path | None) -> HostModel:
        assert (folder, device, batch, accelerator) == (source, "cpu", 4, None)
        used = ("person_valid", "rgb", "stamp")
        return HostModel(SimpleNamespace(ChunkStream=Stream, USED=used, record=record), net)

    monkeypatch.setattr(runner_module, "load_model", Mock(side_effect=load))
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
    assert rows[3]["hit"] == 0.03
    assert not any("mask_fields" in row for row in rows)


def test_new_stream_per_concurrent_call(runner: PerframeRunner) -> None:
    images = [np.zeros((24, 48, 3), np.uint8)] * 9

    def predict(_: int) -> list[int]:
        rows = runner.sample_frames(images, 5.0)
        return [row["people"][0]["id"] for row in rows]

    with ThreadPoolExecutor(max_workers=3) as pool:
        assert list(pool.map(predict, range(6))) == [list(range(9))] * 6


def moving(step: int) -> Image:
    """Show something that is somewhere else in every picture, without looking like a cut."""
    image = np.zeros((36, 64, 3), np.uint8)
    image[10:20, 4 * step : 4 * step + 10] = 255
    return image


def write_film(path: Path, fps: int, pictures: Sequence[Image]) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"mp4v"), fps, (64, 36))
    assert writer.isOpened()
    try:
        for picture in pictures:
            writer.write(picture)
    finally:
        writer.release()
    return path


def test_every_picture_of_a_slow_film_is_looked_at(runner: PerframeRunner, tmp_path: Path) -> None:
    path = write_film(
        tmp_path / "sample.mp4",
        30,
        [np.full((36, 64, 3), color, np.uint8) for color in (0, 0, 0, 255, 255)],
    )
    parts: list[tuple[int, int]] = []

    def collect(first: int, masks: Masks) -> None:
        assert set(masks) == {"valid", "box", "roles", "roi", "v", "scene", "part"}
        parts.append((first, len(masks["valid"])))

    rows = list(runner.iter_frames(path, on_masks=collect))
    assert parts == [(1, 3), (4, 2)]
    assert [row["people"][0]["id"] for row in rows] == [0, 1, 2, 0, 1]
    assert rows == list(runner.iter_frames(path))


def test_a_fast_film_gets_a_row_for_every_frame_from_half_of_them(
    runner: PerframeRunner, tmp_path: Path
) -> None:
    parts: list[tuple[int, int]] = []
    rows = list(
        runner.iter_frames(
            write_film(tmp_path / "fast.mp4", 60, [moving(step) for step in range(11)]),
            on_masks=lambda first, masks: parts.append((first, len(masks["valid"]))),
        )
    )
    assert [row["frame"] for row in rows] == list(range(1, 12))
    assert [row["people"][0]["id"] for row in rows] == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5]
    assert parts == [(1, 8), (9, 3)]


def test_invalid_frames_and_time_base(runner: PerframeRunner) -> None:
    gray: Image = np.zeros((20, 20), np.uint8)
    with pytest.raises(ValueError, match="BGR"):
        runner.sample_frames([gray], 5)
    with pytest.raises(ValueError, match="Frame rate"):
        runner.sample_frames([gray], float("nan"))
