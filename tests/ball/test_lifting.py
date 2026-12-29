"""A failure costs the 3D ball at most, never the analysis."""

from __future__ import annotations

from pathlib import Path

import pytest

from volleyball_analysis_engine.ball.lifting import lift_ball


class _Mono:
    def __init__(self, failures: int) -> None:
        self.failures = failures
        self.released = 0

    def lift(self, *_: object) -> str:
        if self.failures:
            self.failures -= 1
            message = "out of memory"
            raise RuntimeError(message)
        return "flight"

    def release_memory(self) -> None:
        self.released += 1


@pytest.mark.parametrize(("failures", "flight"), [(0, "flight"), (1, "flight"), (2, None)])
def test_the_ball_is_lifted_again_after_a_failure(failures: int, flight: str | None) -> None:
    mono = _Mono(failures)

    assert lift_ball(mono, Path("clip.mp4"), None, []) == flight  # type: ignore[arg-type]
    assert mono.released == failures
