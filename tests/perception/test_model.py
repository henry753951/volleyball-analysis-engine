"""The model of the host is made fast, but only where that pays."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from volleyball_analysis_engine.perception import model


def test_only_full_batches_run_compiled() -> None:
    """Another size would be compiled anew in the middle of a match."""

    def plain(_: object) -> str:
        return "plain"

    def compiled(_: object) -> str:
        return "compiled"

    torch = SimpleNamespace(compile=Mock(return_value=compiled))
    forward = model.for_full_batches(plain, torch)
    full = np.zeros(model.FULL_BATCH)
    assert forward(full) == "compiled"
    assert forward([full, np.zeros(1)]) == "compiled"
    assert forward(np.zeros(3)) == "plain"
    torch.compile.assert_called_once_with(plain, dynamic=False)
