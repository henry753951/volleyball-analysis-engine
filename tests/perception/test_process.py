"""The model works in another process, and nobody notices."""

# pyright: reportPrivateUsage=false

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from queue import Queue
from threading import Thread
from types import SimpleNamespace
from typing import Any

import pytest

from volleyball_analysis_engine.perception import process as separate_runner
from volleyball_analysis_engine.perception.process import SeparateRunner


class _Files:
    """Thirty rows for a film, and a film that breaks off."""

    checkpoint = Path("weights.pt")

    def __init__(self, **_options: object) -> None:
        self.prepared = False

    def prepare(self) -> None:
        self.prepared = True

    def iter_frames(self, path: Path) -> Iterator[dict[str, Any]]:
        assert self.prepared
        for number in range(1, 31):
            if path.name == "broken" and number == 20:
                message = "no more pictures"
                raise OSError(message)
            yield {"frame": number}


class _Recorder:
    """Notes what each side is asked to do."""

    def __init__(self, runner: Any, _spool: object) -> None:  # noqa: ANN401
        self.runner = runner
        self.taken: list[tuple[str, list[dict[str, Any]]]] = []

    def iter_for_job(self, path: Path, _job: object) -> Iterator[dict[str, Any]]:
        yield from self.runner.iter_frames(path)

    def hand_over(self, job: str) -> str:
        return f"outlines of {job}"

    def take_over(self, state: str, rows: list[dict[str, Any]]) -> None:
        self.taken.append((state, rows))


@pytest.fixture
def runner(monkeypatch: pytest.MonkeyPatch) -> SeparateRunner:
    """Let a thread play the other process."""
    monkeypatch.setattr(separate_runner, "PerframeRunner", _Files)
    monkeypatch.setattr(separate_runner, "motion_recorder", _Recorder)

    def process(*, target: Any, args: Any, name: str, daemon: bool) -> Thread:  # noqa: ANN401
        return Thread(target=target, args=args, name=name, daemon=daemon)

    def context(_kind: str) -> SimpleNamespace:
        return SimpleNamespace(SimpleQueue=Queue, Queue=Queue, Process=process)

    monkeypatch.setattr(separate_runner.multiprocessing, "get_context", context)
    return SeparateRunner(Path("spool"), root=Path())


def test_rows_come_back_and_the_recording_goes_on_here(runner: SeparateRunner) -> None:
    job: Any = "job"
    rows = list(runner.iter_for_job(Path("film"), job))
    assert [row["frame"] for row in rows] == list(range(1, 31))
    recorder: Any = runner._recorder  # noqa: SLF001
    state, kept = recorder.taken[0]
    assert state == "outlines of job"
    # The players are written into the rows later, so these must be the same ones.
    assert all(one is other for one, other in zip(rows, kept, strict=True))


def test_a_broken_or_abandoned_film_does_not_spoil_the_next(runner: SeparateRunner) -> None:
    with pytest.raises(RuntimeError, match="no more pictures"):
        list(runner.iter_frames(Path("broken")))
    left = runner.iter_frames(Path("film"))
    next(left)
    left.close()  # type: ignore[attr-defined]
    assert len(list(runner.iter_frames(Path("film")))) == 30


def test_a_process_that_ended_is_reported(
    runner: SeparateRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner.prepare()
    monkeypatch.setattr(separate_runner, "LOOK_AFTER_S", 0.01)
    runner._process = SimpleNamespace(is_alive=lambda: False)  # type: ignore[assignment]  # noqa: SLF001
    runner._questions = Queue()  # noqa: SLF001
    with pytest.raises(RuntimeError, match="ended"):
        list(runner._ask(Path("film"), None))  # noqa: SLF001
