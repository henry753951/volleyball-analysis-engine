"""Read ahead in another thread, so that the disk and the card work at the same time."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from queue import Full, Queue
from threading import Event, Thread
from typing import Any

_AHEAD = 2


class BackgroundReader[T]:
    """Produces the next items in another thread while this one is worked on."""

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
