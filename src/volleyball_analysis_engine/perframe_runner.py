"""Stream a host-installed per-frame predictor without distributing its code or weights."""

from __future__ import annotations

import importlib
import importlib.util
import math
import sys
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from queue import Full, Queue
from threading import Event, Lock, Thread
from typing import Any, cast

import cv2
import numpy as np
from numpy.typing import NDArray

Image = NDArray[np.uint8]
Row = dict[str, Any]
Masks = dict[str, NDArray[Any]]
MaskCallback = Callable[[int, Masks], None]

# The host predictor imports its own top-level packages and lazily registers CUDA operators.
# Never mutate the network or keep an active tracking stream on the shared runner.
_MODEL_LOCK = Lock()
_CHANNELS = 3
_SCAN_SIZE = (96, 54)
_CUT_DEBOUNCE_SECONDS = 5 / 60
_STRONG_CHANGE, _MODERATE_CHANGE = 26, 18
_COLOR_SHIFT, _LARGE_COLOR_SHIFT = 0.30, 0.50
_LOW_CORRELATION = 0.30
_HALF_RATE = 30.0
_AHEAD = 2
_RESIZERS = 3


def _load(source: Path, checkpoint: Path, device: str) -> tuple[Any, Any, Any]:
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
        return predictor, net.to(device), prepare_image
    finally:
        sys.path.remove(str(source))
        if sys.path.count(vendor) > old_count:
            sys.path.remove(vendor)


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


class BackgroundReader[T]:
    """Produces the next items in another thread while the card works on this one."""

    def __init__(self, items: Iterable[T], depth: int = _AHEAD) -> None:
        """Start reading at once."""
        self._items = items
        self._queue: Queue[tuple[bool, Any]] = Queue(depth)
        self._stopped = Event()
        self._thread = Thread(target=self._work, name="perframe-reader", daemon=True)
        self._thread.start()

    def _put(self, entry: tuple[bool, Any]) -> bool:
        while not self._stopped.is_set():
            try:
                self._queue.put(entry, timeout=0.2)
            except Full:
                continue
            return True
        return False

    def _work(self) -> None:
        try:
            for item in self._items:
                if not self._put((True, item)):
                    return
            self._put((False, None))
        except BaseException as error:  # noqa: BLE001
            self._put((False, error))

    def __iter__(self) -> Iterator[T]:
        """Yield the items in order; what went wrong over there is raised here."""
        while True:
            more, item = self._queue.get()
            if more:
                yield item
            elif item is None:
                return
            else:
                raise item

    @property
    def running(self) -> bool:
        """Whether the other thread still reads."""
        return self._thread.is_alive()

    def close(self) -> None:
        """Wait until nothing reads the film any more."""
        self._stopped.set()
        self._thread.join()


def _masks(output: dict[str, Any], stride: int) -> Masks:
    """Copy only the planes the optional local segmentation exporter needs."""
    fields = output["mask_fields"][0, ::stride]
    tensors = {
        "valid": output["person_valid"][0, ::stride],
        "box": output["amodal_box"][0, ::stride],
        "roles": output["role"][0, ::stride].argmax(-1),
        "roi": output["roi"][0, ::stride],
        "v": fields[:, :, 0],
        "scene": output["scene_logits"][0, ::stride],
        "part": fields[:, :, 2:18].argmax(2).byte(),
    }
    return {
        key: (value.float() if value.is_floating_point() else value).cpu().numpy()
        for key, value in tensors.items()
    }


class PerframeRunner:
    """One eval network, with independent causal history per clip or sample sequence."""

    def __init__(self, root: Path, *, device: str, batch_size: int = 14) -> None:
        """Accept the mounted model bundle, or the model subdirectory itself."""
        if batch_size < 1:
            message = "Batch size must be positive"
            raise ValueError(message)
        self.root = root
        self.device = device
        self.batch_size = batch_size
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
                self._loaded = _load(self._source, self.checkpoint, self.device)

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
        stream = predictor.ChunkStream(net, bf16=self.device.startswith("cuda"), graph=False)
        # Match the established 30 -> 60 Hz evaluation. Never inflate a sparse 5 Hz scan.
        stride = 2 if math.isclose(fps, _HALF_RATE, abs_tol=1.0) else 1
        number = 1
        prior_shot = None

        def prepare(image: Image) -> Any:  # noqa: ANN401
            return prepare_image(pil.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)))

        def ready(pool: ThreadPoolExecutor) -> Iterator[tuple[int, list[Future[Any]]]]:
            for shot, batch in _batches(images, fps, max(1, self.batch_size // stride)):
                yield shot, [pool.submit(prepare, image) for image in batch]

        with (
            ThreadPoolExecutor(_RESIZERS, "perframe-resize") as pool,
            closing(BackgroundReader(ready(pool))) as batches,
        ):
            for shot, waiting in batches:
                if prior_shot != shot:
                    stream.reset()
                    prior_shot = shot
                prepared = [item.result() for item in waiting]
                yield from self._infer(
                    prepared,
                    shot=shot,
                    number=number,
                    stride=stride,
                    stream=stream,
                    on_masks=on_masks,
                )
                number += len(prepared)

    def _infer(
        self,
        prepared: list[Any],
        *,
        shot: int,
        number: int,
        stride: int,
        stream: Any,  # noqa: ANN401
        on_masks: MaskCallback | None,
    ) -> Iterator[Row]:
        """Run one batch and yield its rows, numbered from `number`."""
        predictor = self._module()[0]
        torch: Any = importlib.import_module("torch")
        with _MODEL_LOCK, torch.inference_mode():
            rgb = torch.stack([entry[0] for entry in prepared]).to(self.device)
            if stride > 1:
                rgb = rgb.repeat_interleave(stride, 0)
            output = stream.step(rgb[None])
            values = {
                key: output[key][0, ::stride].float().cpu() for key in (*predictor.USED, "anchor")
            }
            masks = _masks(output, stride) if on_masks is not None else None
            del output, rgb
        if on_masks is not None and masks is not None:
            on_masks(number, masks)
        for index, (_, size) in enumerate(prepared):
            data = {key: value[index] for key, value in values.items()}
            row = predictor.record(data, number, size)
            for person, anchor in zip(
                row["people"], data["anchor"][data["person_valid"].bool()], strict=True
            ):
                person["anchor"] = anchor.tolist()
            row["shot"] = shot
            yield row
            number += 1
