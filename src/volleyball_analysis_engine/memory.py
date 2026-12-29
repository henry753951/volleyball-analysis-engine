"""Give memory that finished work has freed back to the system."""

from __future__ import annotations

import ctypes
import gc
import time
from threading import Lock

_GIVE_BACK_EVERY_S = 10.0
_gave_back = Lock()
_last_given = [-_GIVE_BACK_EVERY_S]


def give_back_memory() -> bool:
    """Return what finished jobs freed to the system.

    The C library keeps it for every thread that ever decoded a picture. After a quarter of an hour
    of a live match that was more than ten gigabytes, on a computer that also runs the site.
    """
    with _gave_back:
        if time.monotonic() - _last_given[0] < _GIVE_BACK_EVERY_S:
            return False
        _last_given[0] = time.monotonic()
    gc.collect()
    trim = getattr(ctypes.CDLL(None), "malloc_trim", None)
    if trim is None:
        return False
    trim(0)
    return True
