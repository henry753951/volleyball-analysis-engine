"""Load the per-frame model that the host provides. Neither its code nor its weights are in here."""

from __future__ import annotations

import importlib
import importlib.util
import logging
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

LOGGER = logging.getLogger(__name__)
FULL_BATCH = 14
_NEEDED = (
    "infer.py",
    "perframe.yml",
    "models/model.py",
    "models/streaming.py",
    "vendor/engine/core/__init__.py",
)


@dataclass(frozen=True, slots=True)
class HostModel:
    """The model and the module it came with; a stream of it remembers one film."""

    code: Any
    net: Any

    def stream(self, *, half_rate: bool, on_card: bool) -> Any:  # noqa: ANN401
        """Begin a film. `half_rate` means about 30 pictures a second instead of 60."""
        return self.code.ChunkStream(self.net, bf16=on_card, graph=False, half_rate=half_rate)


def model_folder(root: Path) -> Path:
    """Accept the mounted bundle, or the folder of the model in it."""
    return (root if (root / "infer.py").is_file() else root / "model").resolve()


def checkpoint_of(folder: Path) -> Path:
    """Find the one file of weights."""
    return next(iter(sorted((folder / "weights").glob("*.pt"))), folder / "weights" / "missing.pt")


def check_model(folder: Path) -> None:
    """Check the installation without allocating any device resources."""
    for path in (*(folder / name for name in _NEEDED), checkpoint_of(folder)):
        if not path.is_file():
            message = f"Missing per-frame asset: {path}"
            raise FileNotFoundError(message)


def load_model(folder: Path, device: str, accelerator: Path | None = None) -> HostModel:
    """Import the installed model, load its weights and make it fast."""
    for name, place in (
        ("models", folder),
        ("causal_multitask", folder / "vendor"),
        ("engine", folder / "vendor"),
    ):
        module = sys.modules.get(name)
        if module is not None and not Path(module.__file__ or "").resolve().is_relative_to(place):
            message = f"Another {name} package is loaded; the model needs a process of its own"
            raise ImportError(message)
    # Host imports are absolute. Only the two search paths of the import are removed again.
    vendor = str(folder / "vendor")
    old_count = sys.path.count(vendor)
    sys.path.insert(0, str(folder))
    try:
        code = _module_at(folder / "infer.py", "_volley_perframe")
        model = HostModel(code, code.load(checkpoint_of(folder)).to(device))
        if device.startswith("cuda"):
            _speed_up(model, accelerator)
        return model
    finally:
        sys.path.remove(str(folder))
        if sys.path.count(vendor) > old_count:
            sys.path.remove(vendor)


def _module_at(path: Path, name: str) -> Any:  # noqa: ANN401
    spec = importlib.util.spec_from_file_location(name, path)
    if not spec or not spec.loader:
        message = f"Cannot load {path}"
        raise ImportError(message)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _speed_up(model: HostModel, accelerator: Path | None) -> None:
    """Merge the training branches of the encoder and run the layers that cost most faster.

    A host can keep an accelerator made for its card and its weights; its `apply(net, predictor)`
    replaces layers in place. Without one the two layers that repeat most are compiled. Fast layers
    only take full batches: every other size would be compiled anew while a match is waiting.
    """
    torch: Any = importlib.import_module("torch")
    net = model.net
    with torch.no_grad():
        for module in list(net.base.encoder.modules()):
            if hasattr(module, "convert_to_deploy"):
                module.convert_to_deploy()
        net.base.encoder.to(memory_format=torch.channels_last)
    if accelerator is not None:
        try:
            _module_at(accelerator, "_volley_accelerator").apply(net, model.code)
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
        model.stream(half_rate=True, on_card=True).step(clip)
    except Exception:
        LOGGER.exception("The model could not be compiled and runs slower")
        for layer, forward in zip(layers, plain, strict=True):
            layer.forward = forward


def for_full_batches(plain: Callable[..., Any], torch: Any) -> Callable[..., Any]:  # noqa: ANN401
    """Compile a layer for the one batch size that nearly all work has."""
    compiled = torch.compile(plain, dynamic=False)

    def forward(first: Any, *rest: Any) -> Any:  # noqa: ANN401
        images: Any = cast("list[Any]", first)[0] if isinstance(first, list) else first
        return (compiled if len(images) == FULL_BATCH else plain)(first, *rest)

    return forward
