"""Reading goes on beside the card, and stops with it."""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from volleyball_analysis_engine.perception.background_reader import BackgroundReader


def test_a_broken_film_is_reported_and_a_reader_that_is_left_early_stops() -> None:
    def film() -> Iterator[int]:
        yield 1
        message = "broken"
        raise OSError(message)

    reader = BackgroundReader(film())
    seen: list[int] = []
    with pytest.raises(OSError, match="broken"):
        seen.extend(reader)
    reader.close()

    endless = BackgroundReader(iter(int, 1))
    assert next(iter(endless)) == 0
    endless.close()
    assert not endless.running
