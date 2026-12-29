"""Run the per-frame model in a process of its own.

Python lets one thread of a process work at a time. Beside the 3D ball, the shirt numbers and the
notes of other rallies the model waited for its turn between any two layers, and the card stood idle
for half of a busy match. Here only the pictures go through, and the rows come back as they are.
"""

from __future__ import annotations

import logging
import multiprocessing
from collections.abc import Iterator
from itertools import batched, count
from pathlib import Path
from queue import Empty
from typing import TYPE_CHECKING, Any, NoReturn, cast

from volleyball_analysis_engine.memory import give_back_memory

from .provider import Row, motion_recorder
from .runner import FULL_BATCH, PerframeRunner

if TYPE_CHECKING:
    from multiprocessing.context import SpawnProcess

    from volleyball_monitoring_ai import AIJobRequest

    from .result import InferenceResult

LOGGER = logging.getLogger(__name__)
LOOK_AFTER_S = 5.0


def _serve(questions: Any, answers: Any, options: dict[str, Any], spool: Path | None) -> None:  # noqa: ANN401
    """Answer one clip after the other until the engine ends."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    runner = PerframeRunner(**options)
    recorder = motion_recorder(runner, spool)
    while True:
        number, path, job = cast("tuple[int, Any, Any]", questions.get())
        try:
            if path is None:
                runner.prepare()
                answers.put((number, "done", None))
                continue
            wanted = cast("AIJobRequest", job)
            recorded = None if job is None else recorder
            rows = (
                runner.iter_frames(path)
                if recorded is None
                else recorded.iter_for_job(path, wanted)
            )
            for some in batched(rows, FULL_BATCH):
                answers.put((number, "rows", some))
            answers.put((number, "done", recorded and recorded.hand_over(wanted)))
        except Exception as error:
            LOGGER.exception("The per-frame model failed")
            answers.put((number, "failed", f"{type(error).__name__}: {error}"))
        give_back_memory()


class SeparateRunner:
    """Stands for the runner and the motion recorder of a `PerframeObservationProvider`."""

    def __init__(self, spool: Path | None = None, **options: Any) -> None:  # noqa: ANN401
        """Take what `PerframeRunner` takes; nothing is started yet."""
        self._options, self._spool = options, spool
        # Never loaded here: it knows the files, and the recorder finishes a rally on this side.
        self._files = PerframeRunner(**options)
        self._recorder = motion_recorder(self._files, spool)
        self._numbers = count()
        self._process: SpawnProcess | None = None
        self._questions: Any = None
        self._answers: Any = None

    @property
    def checkpoint(self) -> Path:
        """Return the weights used by the model."""
        return self._files.checkpoint

    def validate_assets(self) -> None:
        """Check files without starting anything."""
        self._files.validate_assets()

    def prepare(self) -> None:
        """Start the process and wait until its model is loaded."""
        if self._process is None or not self._process.is_alive():
            context = multiprocessing.get_context("spawn")
            self._questions, self._answers = context.SimpleQueue(), context.Queue()
            self._process = context.Process(
                target=_serve,
                args=(self._questions, self._answers, self._options, self._spool),
                name="perframe-model",
                daemon=True,
            )
            self._process.start()
            for _ in self._ask(None, None):
                pass

    def _ask(self, path: Path | None, job: AIJobRequest | None) -> Iterator[Row]:
        """Yield the rows of a clip; what the recorder left is returned."""
        number = next(self._numbers)
        self._questions.put((number, path, job))
        while True:
            try:
                about, kind, value = self._answers.get(timeout=LOOK_AFTER_S)
            except Empty:
                if self._process is None or not self._process.is_alive():
                    self._ended()
                continue
            # A clip that was given up is still read to its end over there.
            if about != number:
                continue
            if kind == "rows":
                yield from value
            elif kind == "done":
                return value
            else:
                raise RuntimeError(value)

    def _ended(self) -> NoReturn:
        self._process = None
        message = "The process of the per-frame model ended"
        raise RuntimeError(message)

    def iter_frames(self, path: Path) -> Iterator[Row]:
        """Yield one row per source frame, in decoding order."""
        self.prepare()
        yield from self._ask(path, None)

    def iter_for_job(self, path: Path, job: AIJobRequest) -> Iterator[Row]:
        """Yield the rows of a rally while its outlines are recorded over there."""
        self.prepare()
        rows: list[Row] = []
        asked = self._ask(path, job)
        while True:
            try:
                row = next(asked)
            except StopIteration as end:
                if self._recorder is not None and end.value is not None:
                    self._recorder.take_over(end.value, rows)
                return
            rows.append(row)
            yield row

    def finish(self, job: AIJobRequest, result: InferenceResult) -> None:
        """Complete the recording with the players that were found."""
        if self._recorder is not None:
            self._recorder.finish(job, result)

    def discard(self, job: AIJobRequest) -> None:
        """Forget what was recorded and not finished."""
        if self._recorder is not None:
            self._recorder.discard(job)
