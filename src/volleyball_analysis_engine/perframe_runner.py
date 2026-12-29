"""Stream a host-installed per-frame predictor without distributing its code or weights."""

from __future__ import annotations

import importlib
import importlib.util
import logging
import math
import sys
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import closing
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Any, cast

import cv2
import numpy as np
from numpy.typing import NDArray

from .background_reader import BackgroundReader

LOGGER = logging.getLogger(__name__)
Image = NDArray[np.uint8]
Row = dict[str, Any]
Masks = dict[str, NDArray[Any]]
MaskCallback = Callable[[int, Masks], None]
type _Sent = tuple[tuple[dict[str, Any], dict[str, Any] | None], Any]

# The host predictor imports its own top-level packages and lazily registers CUDA operators.
# Never mutate the network or keep an active tracking stream on the shared runner.
_MODEL_LOCK = Lock()
_MODEL_THREAD = ThreadPoolExecutor(1, "perframe-model")
"""The network always runs in this thread. The card's libraries prepare themselves for every thread
that ever runs it and never give that memory back: a live match grew by ten gigabytes."""
_COPY_THREAD = ThreadPoolExecutor(1, "perframe-copy")
"""Waits for what the card sends back, while the card is already at the next pictures."""
FULL_BATCH = 14
_CHANNELS = 3
_SCAN_SIZE = (96, 54)
_CUT_DEBOUNCE_SECONDS = 5 / 60
_STRONG_CHANGE, _MODERATE_CHANGE = 26, 18
_COLOR_SHIFT, _LARGE_COLOR_SHIFT = 0.30, 0.50
_REPEAT_SIZE, _NOISE, _REPEATED_SHARE, _MOST_SHOWN = (640, 360), 12, 0.0015, 3
"""In 1,700 pictures of a broadcast a repeated one changed at most 165 of these pixels, any other at
least 1,192. A still picture is looked at again after this many frames."""
_SPOT, _MOST_IN_A_SPOT = 20, 40
_LEAST_RATE_FOR_REPEATS = 45.0
_LOW_CORRELATION = 0.30
_HALF_RATE = 30.0
_RESIZERS = 3


def _load(
    source: Path, checkpoint: Path, device: str, accelerator: Path | None = None
) -> tuple[Any, Any, Any]:
    """Load the installed predictor and its own preprocessing under the model lock."""
    for name, folder in (
        ("models", source),
        ("predict", source),
        ("causal_multitask", source / "vendor"),
        ("engine", source / "vendor"),
    ):
        module = sys.modules.get(name)
        if module is not None and not Path(module.__file__ or "").resolve().is_relative_to(folder):
            message = (
                f"Conflicting {name} package already loaded. Use a dedicated per-frame worker."
            )
            raise ImportError(message)
    spec = importlib.util.spec_from_file_location("_volley_perframe", source / "infer.py")
    if not spec or not spec.loader:
        message = f"Cannot load the predictor in {source}"
        raise ImportError(message)
    predictor = importlib.util.module_from_spec(spec)
    # Host imports are absolute. Remove just the two search paths introduced while importing.
    vendor = str(source / "vendor")
    old_count = sys.path.count(vendor)
    sys.path.insert(0, str(source))
    try:
        spec.loader.exec_module(predictor)
        net, _ = predictor.build_predictor(checkpoint)
        prepare_image = importlib.import_module("predict")._prepare  # noqa: SLF001
        net = net.to(device)
        if device.startswith("cuda"):
            _speed_up(net, predictor, accelerator)
        return predictor, net, prepare_image
    finally:
        sys.path.remove(str(source))
        if sys.path.count(vendor) > old_count:
            sys.path.remove(vendor)


def _speed_up(net: Any, predictor: Any, accelerator: Path | None) -> None:  # noqa: ANN401
    """Merge the training branches of the encoder and run the layers that cost most faster.

    A host can keep an accelerator made for its card and its weights; its `apply(net, predictor)`
    replaces layers in place. Without one the two layers that repeat most are compiled. Measured on
    an RTX 3090: 28 frames a second as delivered, 32 merged, 35 compiled. Boxes move by about a
    tenth of a pixel. Fast layers only take full batches: every other size would be compiled anew
    while a match is waiting.
    """
    torch: Any = importlib.import_module("torch")
    with torch.no_grad():
        for module in list(net.base.encoder.modules()):
            if hasattr(module, "convert_to_deploy"):
                module.convert_to_deploy()
        net.base.encoder.to(memory_format=torch.channels_last)
    if accelerator is not None:
        try:
            _module_at(accelerator).apply(net, predictor)
        except Exception:
            LOGGER.exception("The accelerator does not run; the layers are compiled instead")
        else:
            LOGGER.info("The per-frame model runs with %s", accelerator)
            return
    layers = (net.base.backbone, net.base.encoder)
    plain = [layer.forward for layer in layers]
    try:
        for layer in layers:
            layer.forward = for_full_batches(layer.forward, torch)
        clip = torch.zeros((1, FULL_BATCH, 3, 576, 1024), dtype=torch.uint8, device="cuda")
        predictor.ChunkStream(net, bf16=True, graph=False).step(clip)
    except Exception:
        LOGGER.exception("The model could not be compiled and runs slower")
        for layer, forward in zip(layers, plain, strict=True):
            layer.forward = forward


def _module_at(path: Path) -> Any:  # noqa: ANN401
    spec = importlib.util.spec_from_file_location("_volley_accelerator", path)
    if not spec or not spec.loader:
        message = f"Cannot load {path}"
        raise ImportError(message)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def for_full_batches(plain: Callable[..., Any], torch: Any) -> Callable[..., Any]:  # noqa: ANN401
    """Compile a layer for the one batch size that nearly all work has."""
    compiled = torch.compile(plain, dynamic=False)

    def forward(first: Any, *rest: Any) -> Any:  # noqa: ANN401
        images: Any = cast("list[Any]", first)[0] if isinstance(first, list) else first
        return (compiled if len(images) == FULL_BATCH else plain)(first, *rest)

    return forward


def _is_cut(previous: Image, current: Image) -> bool:
    change = float(cv2.absdiff(previous, current).mean())
    if change <= _MODERATE_CHANGE:
        return False

    def histogram(image: Image) -> NDArray[np.float32]:
        return cast(
            "NDArray[np.float32]", cv2.calcHist([image], [0, 1, 2], None, [8] * 3, [0, 256] * 3)
        )

    distance = cv2.compareHist(histogram(previous), histogram(current), cv2.HISTCMP_BHATTACHARYYA)
    if distance > _LARGE_COLOR_SHIFT:
        return True
    if change <= _STRONG_CHANGE:
        return False
    gray = cv2.cvtColor(previous, cv2.COLOR_BGR2GRAY)
    other = cv2.cvtColor(current, cv2.COLOR_BGR2GRAY)
    correlation = cv2.matchTemplate(gray, other, cv2.TM_CCOEFF_NORMED)[0, 0]
    return distance > _COLOR_SHIFT or float(correlation) < _LOW_CORRELATION


def _repeats(picture: Image, before: Image) -> bool:
    changed = cv2.absdiff(picture, before) > _NOISE
    if int(np.count_nonzero(changed)) > _REPEATED_SHARE * changed.size:
        return False
    # Noise lies anywhere. Something small that moves, such as the ball, changes one spot.
    spots = cv2.boxFilter(changed.astype(np.float32), -1, (_SPOT, _SPOT), normalize=False)
    return not np.any(spots > _MOST_IN_A_SPOT)


def once(images: Iterable[Image], shown: list[int]) -> Iterator[Image]:
    """Yield every picture once and write down for how many frames it is shown.

    A film that was brought from 50 to 60 pictures a second shows every sixth frame twice. The
    second says nothing new, but costs as much as any other.
    """
    waiting: Image | None = None
    small: Image | None = None
    count = 0
    for image in images:
        now = cast(
            "Image",
            cv2.cvtColor(
                cv2.resize(image, _REPEAT_SIZE, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY
            ),
        )
        if small is not None and count < _MOST_SHOWN and _repeats(now, small):
            count += 1
            continue
        if waiting is not None:
            shown.append(count)
            yield waiting
        waiting, small, count = image, now, 1
    if waiting is not None:
        shown.append(count)
        yield waiting


def _batches(images: Iterable[Image], fps: float, size: int) -> Iterator[tuple[int, list[Image]]]:
    """Do not put frames from opposite sides of a cut into one temporal batch."""
    if not math.isfinite(fps) or fps <= 0:
        message = "Frame rate must be finite and positive"
        raise ValueError(message)
    previous = None
    last_cut = None
    shot = 0
    batch: list[Image] = []
    for number, image in enumerate(images):
        if (
            image.ndim != _CHANNELS
            or image.shape[2] != _CHANNELS
            or not image.size
            or image.dtype != np.uint8
        ):
            message = "Expected a nonempty uint8 BGR image"
            raise ValueError(message)
        small = cast(
            "Image", cv2.resize(image, _SCAN_SIZE, interpolation=cv2.INTER_AREA)[3:-3, 4:-4]
        )
        if (
            previous is not None
            and (last_cut is None or number - last_cut > fps * _CUT_DEBOUNCE_SECONDS)
            and _is_cut(previous, small)
        ):
            if batch:
                yield shot, batch
                batch = []
            shot += 1
            last_cut = number
        previous = small
        batch.append(image)
        if len(batch) == size:
            yield shot, batch
            batch = []
    if batch:
        yield shot, batch


def _decode(capture: cv2.VideoCapture, path: Path) -> Iterator[Image]:
    expected = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    count = 0
    while True:
        ok, image = capture.read()
        if not ok:
            if not count or count < expected:
                message = f"Failed to decode frame {count + 1} of {path}"
                raise OSError(message)
            return
        count += 1
        yield cast("Image", image)


def _planes(output: dict[str, Any], stride: int) -> dict[str, Any]:
    """Pick only the planes the optional local segmentation exporter needs."""
    fields = output["mask_fields"][0, ::stride]
    return {
        "valid": output["person_valid"][0, ::stride],
        "box": output["amodal_box"][0, ::stride],
        "roles": output["role"][0, ::stride].argmax(-1),
        "roi": output["roi"][0, ::stride],
        "v": fields[:, :, 0],
        "scene": output["scene_logits"][0, ::stride],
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


@dataclass(frozen=True, slots=True)
class _Seen:
    """A batch that the card works on, and which frames it stands for."""

    answer: Future[tuple[dict[str, Any], Masks | None]]
    sizes: list[Any]
    times: list[int]
    shot: int
    number: int


class PerframeRunner:
    """One eval network, with independent causal history per clip or sample sequence."""

    def __init__(
        self,
        root: Path,
        *,
        device: str,
        batch_size: int = FULL_BATCH,
        accelerator: Path | None = None,
    ) -> None:
        """Accept the mounted model bundle, or the model subdirectory itself."""
        if batch_size < 1:
            message = "Batch size must be positive"
            raise ValueError(message)
        self.root = root
        self.device = device
        self.batch_size = batch_size
        self.accelerator = accelerator
        self._source = (root if (root / "infer.py").is_file() else root / "model").resolve()
        self._loaded: tuple[Any, Any, Any] | None = None

    @property
    def checkpoint(self) -> Path:
        """Checkpoint used by the host-provided model."""
        return self._source / "weights" / "e30.pt"

    def validate_assets(self) -> None:
        """Check the installation without allocating any device resources."""
        for name in (
            "infer.py",
            "predict.py",
            "perframe.yml",
            "models/model.py",
            "models/streaming.py",
            "vendor/engine/core/__init__.py",
            "weights/e30.pt",
        ):
            path = self._source / name
            if not path.is_file():
                message = f"Missing per-frame asset: {path}"
                raise FileNotFoundError(message)

    def prepare(self) -> None:
        """Load the checkpoint once and reuse the network across independent requests."""
        with _MODEL_LOCK:
            if self._loaded is None:
                self.validate_assets()
                self._loaded = _MODEL_THREAD.submit(
                    _load, self._source, self.checkpoint, self.device, self.accelerator
                ).result()

    def iter_frames(self, path: Path, *, on_masks: MaskCallback | None = None) -> Iterator[Row]:
        """Yield one row per source frame. Optional mask batches start at a one-based frame."""
        capture = cv2.VideoCapture(str(path))
        try:
            if not capture.isOpened():
                message = f"Cannot open video: {path}"
                raise OSError(message)
            fps = capture.get(cv2.CAP_PROP_FPS)
            yield from self._rows(_decode(capture, path), fps, on_masks)
        finally:
            capture.release()

    def sample_frames(self, images: list[Image], fps: float) -> list[Row]:
        """Read consecutive BGR samples at their actual cadence, without filling skipped frames."""
        return list(self._rows(images, fps, None)) if images else []

    def rest(self) -> None:
        """Give back the working memory of the card until the next pictures come."""
        if self._loaded is not None and self.device.startswith("cuda"):
            _MODEL_THREAD.submit(importlib.import_module("torch").cuda.empty_cache).result()

    def _module(self) -> tuple[Any, Any, Any]:
        if self._loaded is None:
            message = "Per-frame predictor did not load"
            raise RuntimeError(message)
        return self._loaded

    def _rows(
        self, images: Iterable[Image], fps: float, on_masks: MaskCallback | None
    ) -> Iterator[Row]:
        self.prepare()
        predictor, net, prepare_image = self._module()
        pil: Any = importlib.import_module("PIL.Image")
        torch: Any = importlib.import_module("torch")
        stream = predictor.ChunkStream(net, bf16=self.device.startswith("cuda"), graph=False)
        # Match the established 30 -> 60 Hz evaluation. Never inflate a sparse 5 Hz scan.
        stride = 2 if math.isclose(fps, _HALF_RATE, abs_tol=1.0) else 1
        number = 1
        prior_shot = None
        shown: list[int] = []
        passed = 0
        if fps >= _LEAST_RATE_FOR_REPEATS:
            images = once(images, shown)

        def prepare(image: Image) -> Any:  # noqa: ANN401
            return prepare_image(pil.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)))

        def ready(pool: ThreadPoolExecutor) -> Iterator[tuple[int, list[Future[Any]]]]:
            for shot, batch in _batches(images, fps, max(1, self.batch_size // stride)):
                yield shot, [pool.submit(prepare, image) for image in batch]

        with (
            ThreadPoolExecutor(_RESIZERS, "perframe-resize") as pool,
            closing(BackgroundReader(ready(pool))) as batches,
        ):
            before: _Seen | None = None
            for shot, waiting in batches:
                prepared = [item.result() for item in waiting]
                times = shown[passed : passed + len(prepared)] or [1] * len(prepared)
                passed += len(prepared)
                step = _MODEL_THREAD.submit(
                    self._step,
                    torch.stack([picture for picture, _ in prepared]),
                    stride=stride,
                    stream=stream,
                    new_shot=prior_shot != shot,
                    wants_masks=on_masks is not None,
                )
                # The card goes on with these pictures while the ones before are written down.
                if before is not None:
                    yield from self._rows_of(before, on_masks)
                answer = _COPY_THREAD.submit(_arrived, step)
                before = _Seen(answer, [size for _, size in prepared], times, shot, number)
                prior_shot = shot
                number += sum(times)
            if before is not None:
                yield from self._rows_of(before, on_masks)

    def _step(
        self,
        pictures: Any,  # noqa: ANN401
        *,
        stride: int,
        stream: Any,  # noqa: ANN401
        new_shot: bool,
        wants_masks: bool,
    ) -> _Sent:
        """Run the network over one batch and start to bring back what is used."""
        predictor = self._module()[0]
        torch: Any = importlib.import_module("torch")
        if new_shot:
            stream.reset()
        with torch.inference_mode():
            rgb = pictures.to(self.device)
            if stride > 1:
                rgb = rgb.repeat_interleave(stride, 0)
            output = stream.step(rgb[None])
            values = {key: output[key][0, ::stride].float() for key in (*predictor.USED, "anchor")}
            planes = _planes(output, stride) if wants_masks else {}
            host, event = _sent({**values, **{f"mask {key}": v for key, v in planes.items()}})
            return (
                {key: host[key] for key in values},
                {key: host[f"mask {key}"] for key in planes} if wants_masks else None,
            ), event

    def _rows_of(self, seen: _Seen, on_masks: MaskCallback | None) -> Iterator[Row]:
        """Yield a row for every frame in which the pictures of one batch are shown."""
        predictor = self._module()[0]
        values, masks = seen.answer.result()
        number = seen.number
        if masks is not None and on_masks is not None:
            on_masks(
                number,
                {key: np.repeat(value, seen.times, axis=0) for key, value in masks.items()},
            )
        for index, size in enumerate(seen.sizes):
            data = {key: value[index] for key, value in values.items()}
            row = predictor.record(data, number, size)
            for person, anchor in zip(
                row["people"], data["anchor"][data["person_valid"].bool()], strict=True
            ):
                person["anchor"] = anchor.tolist()
            row["shot"] = seen.shot
            yield row
            number += 1
            for _ in range(seen.times[index] - 1):
                yield {**deepcopy(row), "frame": number}
                number += 1
