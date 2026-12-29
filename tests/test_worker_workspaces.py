"""Files of a job do not stay behind."""

from __future__ import annotations

import asyncio
import os
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast
from uuid import uuid4

import pytest

from volleyball_analysis_engine.give_back import give_back_memory
from volleyball_analysis_engine.worker import (
    FORGOTTEN_SECONDS,
    remove_forgotten,
    tidied,
)

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize("fails", [False, True])
def test_a_job_leaves_nothing_behind(tmp_path: Path, *, fails: bool) -> None:
    """Also when it fails: a retry loads its files anew."""
    folder = tmp_path / str(uuid4())
    (folder / "inputs").mkdir(parents=True)

    async def handler(context: Any) -> None:  # noqa: ANN401
        (context.workspace / "inputs" / "clip.mp4").write_bytes(b"clip")
        if fails:
            message = "no memory"
            raise RuntimeError(message)

    run = tidied(cast("Any", handler))(cast("Any", SimpleNamespace(workspace=folder)))
    if fails:
        with pytest.raises(RuntimeError, match="no memory"):
            asyncio.run(cast("Any", run))
    else:
        asyncio.run(cast("Any", run))
    assert not folder.exists()
    assert tmp_path.exists()


def test_only_old_job_folders_are_forgotten(tmp_path: Path) -> None:
    """Fresh jobs of the second process and other folders stay."""
    old, fresh, other = tmp_path / str(uuid4()), tmp_path / str(uuid4()), tmp_path / "models"
    for path in (old, fresh, other):
        path.mkdir()
    now = fresh.stat().st_mtime
    before = now - FORGOTTEN_SECONDS - 1
    for path in (old, other):
        os.utime(path, (before, before))
    assert remove_forgotten(tmp_path, now) == 1
    assert not old.exists()
    assert fresh.exists()
    assert other.exists()
    assert remove_forgotten(tmp_path / "missing", now) == 0


def test_memory_is_given_back_now_and_then() -> None:
    """Many small jobs end every second; asking the system each time would only cost."""
    give_back_memory()
    assert not give_back_memory()
