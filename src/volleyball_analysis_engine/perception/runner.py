"""Look at films with the per-frame model: one network, an independent memory for every film."""

from __future__ import annotations

import importlib
import math
from collections.abc import Callable, Generator, Iterable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from threading import Lock
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from .background_reader import BackgroundReader
from .film import Image, batches, decode, every_second, once
from .model import HostModel, check_model, checkpoint_of, load_model, model_folder
from .rows import SHOWN, Row, spread

Masks = dict[str, NDArray[Any]]
MaskCallback = Callable[[int, Masks], None]
type _Sent = tuple[tuple[dict[str, Any], dict[str, Any] | None], Any]

# The network is never changed after loading, and no film keeps its memory in here.
_MODEL_LOCK = Lock()
_MODEL_THREAD = ThreadPoolExecutor(1, "perframe-model")
"""The network always runs in this thread. The card's libraries prepare themselves for every thread
that ever runs it and never give that memory back: a live match grew by ten gigabytes."""
_COPY_THREAD = ThreadPoolExecutor(1, "perframe-copy")
"""Waits for what the card sends back, while the card is already at the next pictures."""
_PICTURE = (1024, 576)
_RESIZERS = 3
_FULL_RATE, _HALF_RATE, _HALVES_FROM = 60.0, 30.0, 42.5
"""The model knows films with 60 and with 30 pictures a second; from here on it is a fast one."""
_LEAST_BALL = 0.15
"""Weaker balls are left to `ball.match_ball`, which sees the whole film."""
FULL_BATCH = 14
"""Pictures at a time, which an accelerator is made for."""


def _planes(output: dict[str, Any], count: int) -> dict[str, Any]:
    """Pick only the planes the optional local segmentation exporter needs."""
    fields = output["mask_fields"][0][:count]
    return {
        "valid": output["person_valid"][0][:count],
        "box": output["amodal_box"][0][:count],
        "roles": output["role"][0][:count].argmax(-1),
        "roi": output["roi"][0][:count],
        "v": fields[:, :, 0],
        "scene": output["scene_logits"][0][:count],
        "part": fields[:, :, 2:18].argmax(2).byte(),
    }


def _sent(tensors: dict[str, Any]) -> tuple[dict[str, Any], Any]:
    """Start to copy tensors from the card; the event tells when everything has arrived."""
    torch: Any = importlib.import_module("torch")
    host: dict[str, Any] = {}
    for key, tensor in tensors.items():
        value = tensor.float() if tensor.is_floating_point() else tensor
        if not value.is_cuda:
            host[key] = value
            continue
        host[key] = torch.empty(value.shape, dtype=value.dtype, pin_memory=True)
        host[key].copy_(value, non_blocking=True)
    if not any(tensor.is_cuda for tensor in tensors.values()):
        return host, None
    event = torch.cuda.Event()
    event.record()
    return host, event


def _arrived(step: Future[_Sent]) -> tuple[dict[str, Any], Masks | None]:
    """Wait for a batch and take it out of the memory that is kept for the card."""
    (values, planes), event = step.result()
    if event is not None:
        event.synchronize()
    return (
        {key: value.clone() for key, value in values.items()},
        None if planes is None else {key: value.numpy().copy() for key, value in planes.items()},
    )


def _tempo(rate: float) -> float:
    """How fast the film is beside the one that the model knows. 29.97 and 30 are the same to it."""
    if not math.isfinite(rate) or rate <= 0:
        message = "Frame rate must be finite and positive"
        raise ValueError(message)
    usual = _HALF_RATE if rate < _HALVES_FROM else _FULL_RATE
    return round(min(max(rate / usual, 0.5), 1.2) * 50) / 50


@dataclass(frozen=True, slots=True)
class _Seen:
    """A batch that the card works on, and which frames it stands for."""

    answer: Future[tuple[dict[str, Any], Masks | None]]
    sizes: list[tuple[int, int]]
    times: list[tuple[int, int]]
    shot: int
    number: int


@dataclass(slots=True)
class _Film:
    """What the network remembers of one film."""

    stream: Any
    tempo: float


class PerframeRunner:
    """Turns films and samples into rows, one for every frame."""

    def __init__(
        self,
        root: Path,
        *,
        device: str,
        batch_size: int = FULL_BATCH,
        accelerator: Path | None = None,
    ) -> None:
        """Remember where the model lies; it is loaded when it is needed."""
        if batch_size < 1:
            message = "Batch size must be positive"
            raise ValueError(message)
        self.root, self.device, self.batch_size = root, device, batch_size
        self.accelerator = accelerator
        self.folder = model_folder(root)
        self._loaded: HostModel | None = None

    @property
    def checkpoint(self) -> Path:
        """Weights of the model."""
        return checkpoint_of(self.folder)

    def validate_assets(self) -> None:
        """Check the installation without allocating any device resources."""
        check_model(self.folder)

    def prepare(self) -> None:
        """Load the model once and keep it for all films."""
        with _MODEL_LOCK:
            if self._loaded is None:
                self.validate_assets()
                self._loaded = _MODEL_THREAD.submit(
                    load_model, self.folder, self.device, self.batch_size, self.accelerator
                ).result()

    def iter_frames(self, path: Path, *, on_masks: MaskCallback | None = None) -> Iterator[Row]:
        """Yield one row per source frame. Optional mask batches start at a one-based frame."""
        capture = cv2.VideoCapture(str(path))
        try:
            if not capture.isOpened():
                message = f"Cannot open video: {path}"
                raise OSError(message)
            fps = capture.get(cv2.CAP_PROP_FPS)
            pictures: Iterable[Image] = decode(capture, path)
            if fps < _HALVES_FROM:
                yield from self._rows(pictures, fps, None, on_masks)
                return
            # Half of the pictures say as much and cost half: on two marked matches the touches were
            # as good as with all of them. What a film shows twice is looked at once anyway.
            shown: list[int] = []
            pairs: list[tuple[int, int]] = []
            pictures = every_second(once(pictures, shown), shown, pairs)
            yield from self._rows(pictures, fps / 2, pairs, on_masks)
        finally:
            capture.release()

    def sample_frames(self, images: list[Image], fps: float) -> list[Row]:
        """Read consecutive BGR samples at their actual cadence, without filling skipped frames."""
        return list(self._rows(images, fps, None, None)) if images else []

    def rest(self) -> None:
        """Give back the working memory of the card until the next pictures come."""
        if self._loaded is not None and self.device.startswith("cuda"):
            _MODEL_THREAD.submit(importlib.import_module("torch").cuda.empty_cache).result()

    def _model(self) -> HostModel:
        if self._loaded is None:
            message = "The per-frame model is not loaded"
            raise RuntimeError(message)
        return self._loaded

    def _rows(
        self,
        pictures: Iterable[Image],
        rate: float,
        shown: list[tuple[int, int]] | None,
        on_masks: MaskCallback | None,
    ) -> Iterator[Row]:
        """Say what every picture shows; `shown` grows while the pictures are read."""
        self.prepare()
        on_card = self.device.startswith("cuda")
        tempo = _tempo(rate)
        film = _Film(self._model().stream(half_rate=rate < _HALVES_FROM, on_card=on_card), tempo)
        number, passed, prior_shot = 1, 0, None
        with (
            ThreadPoolExecutor(_RESIZERS, "perframe-resize") as pool,
            closing(BackgroundReader(self._ready(pool, pictures, rate))) as ready,
        ):
            before: _Seen | None = None
            last: Row | None = None
            for shot, waiting in ready:
                prepared = [item.result() for item in waiting]
                times = [(1, 0)] * len(prepared)
                if shown is not None:
                    times = shown[passed : passed + len(prepared)]
                passed += len(prepared)
                step = _MODEL_THREAD.submit(
                    self._step,
                    [picture for picture, _ in prepared],
                    film,
                    new_shot=prior_shot != shot,
                    wants_masks=on_masks is not None,
                )
                # The card goes on with these pictures while the ones before are written down.
                if before is not None:
                    last = yield from self._rows_of(before, on_masks, last)
                answer = _COPY_THREAD.submit(_arrived, step)
                before = _Seen(answer, [size for _, size in prepared], times, shot, number)
                prior_shot = shot
                number += sum(map(sum, times))
            if before is not None:
                last = yield from self._rows_of(before, on_masks, last)
            if last is not None:
                yield from spread(last, None)

    def _ready(
        self, pool: ThreadPoolExecutor, pictures: Iterable[Image], rate: float
    ) -> Iterator[tuple[int, list[Future[tuple[Any, tuple[int, int]]]]]]:
        """Bring the pictures into the size of the model, beside the reading of the next ones."""
        pil: Any = importlib.import_module("PIL.Image")

        def prepare(image: Image) -> tuple[Any, tuple[int, int]]:
            picture = pil.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            return np.asarray(picture.resize(_PICTURE, pil.Resampling.BILINEAR)), picture.size

        for shot, batch in batches(pictures, rate, self.batch_size):
            yield shot, [pool.submit(prepare, image) for image in batch]

    def _step(
        self, pictures: list[Any], film: _Film, *, new_shot: bool, wants_masks: bool
    ) -> _Sent:
        """Run the network over one batch and start to bring back what is used.

        Only the last pictures of a shot do not fill a batch, and the network looks back only. So
        the last one is repeated and what is said about the copies is dropped: one size takes one
        amount of memory, and all go the fast way.
        """
        count = len(pictures)
        pictures = pictures + [pictures[-1]] * (self.batch_size - count)
        model = self._model()
        torch: Any = importlib.import_module("torch")
        if new_shot:
            film.stream.reset()
        # Films of different rates take turns on the one network.
        model.net.kinematics.tempo = film.tempo
        with torch.inference_mode():
            rgb = torch.from_numpy(np.stack(pictures)).to(self.device).permute(0, 3, 1, 2)
            output = film.stream.step(rgb[None])
            values = {
                key: output[key][0][:count].float()
                for key in (*model.code.USED, "anchor", "ball_hit")
            }
            planes = _planes(output, count) if wants_masks else {}
            host, event = _sent({**values, **{f"mask {key}": v for key, v in planes.items()}})
            return (
                {key: host[key] for key in values},
                {key: host[f"mask {key}"] for key in planes} if wants_masks else None,
            ), event

    def _rows_of(
        self, seen: _Seen, on_masks: MaskCallback | None, last: Row | None
    ) -> Generator[Row, None, Row]:
        """Yield a row for every frame in which the pictures of one batch are shown.

        What lies after the last picture is known with the next batch only, so that row is returned.
        """
        values, masks = seen.answer.result()
        rows: list[Row] = []
        number = seen.number
        for index, times in enumerate(seen.times):
            data = {key: value[index] for key, value in values.items()}
            rows.append(self._row(data, number, seen.shot, seen.sizes[index]) | {SHOWN: times})
            number += sum(times)
        if last is not None:
            yield from spread(last, rows[0])
        if masks is not None and on_masks is not None:
            repeats = [sum(times) for times in seen.times]
            on_masks(
                seen.number,
                {key: np.repeat(value, repeats, axis=0) for key, value in masks.items()},
            )
        for row, after in pairwise(rows):
            yield from spread(row, after)
        return rows[-1]

    def _row(self, data: dict[str, Any], number: int, shot: int, size: tuple[int, int]) -> Row:
        row = self._model().code.record(data, number, shot, size, _LEAST_BALL)
        row["hit"] = round(float(data["ball_hit"]), 3)
        anchors = data["anchor"][data["person_valid"].bool()]
        for person, anchor in zip(row["people"], anchors, strict=True):
            del person["slot"]
            person["anchor"] = anchor.tolist()
        return row
