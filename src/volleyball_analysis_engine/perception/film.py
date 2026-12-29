"""Read the pictures of a film: where it is cut, which ones repeat, and which may be left out."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from typing import cast

import cv2
import numpy as np
from numpy.typing import NDArray

Image = NDArray[np.uint8]

_CHANNELS = 3
_SCAN_SIZE = (96, 54)
_CUT_DEBOUNCE_SECONDS = 5 / 60
_STRONG_CHANGE, _MODERATE_CHANGE = 26, 18
_COLOR_SHIFT, _LARGE_COLOR_SHIFT = 0.30, 0.50
_LOW_CORRELATION = 0.30
_REPEAT_SIZE, _NOISE, _REPEATED_SHARE, _MOST_SHOWN = (640, 360), 12, 0.0015, 3
"""In 1,700 pictures of a broadcast a repeated one changed at most 165 of these pixels, any other at
least 1,192. A still picture is looked at again after this many frames."""
_SPOT, _MOST_IN_A_SPOT = 20, 40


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


def _repeats(picture: Image, before: Image) -> bool:
    changed = cv2.absdiff(picture, before) > _NOISE
    if int(np.count_nonzero(changed)) > _REPEATED_SHARE * changed.size:
        return False
    # Noise lies anywhere. Something small that moves, such as the ball, changes one spot.
    spots = cv2.boxFilter(changed.astype(np.float32), -1, (_SPOT, _SPOT), normalize=False)
    return not np.any(spots > _MOST_IN_A_SPOT)


def once(images: Iterable[Image], shown: list[int]) -> Iterator[Image]:
    """Yield every picture once and write down for how many frames it is shown.

    A film that was brought from 50 to 60 pictures a second shows every sixth frame twice. The
    second says nothing new, but costs as much as any other.
    """
    waiting: Image | None = None
    small: Image | None = None
    count = 0
    for image in images:
        now = cast(
            "Image",
            cv2.cvtColor(
                cv2.resize(image, _REPEAT_SIZE, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY
            ),
        )
        if small is not None and count < _MOST_SHOWN and _repeats(now, small):
            count += 1
            continue
        if waiting is not None:
            shown.append(count)
            yield waiting
        waiting, small, count = image, now, 1
    if waiting is not None:
        shown.append(count)
        yield waiting


def every_second(
    images: Iterable[Image], shown: Sequence[int], pairs: list[tuple[int, int]]
) -> Iterator[Image]:
    """Leave out every other picture; `pairs` tells for how many frames both of them are shown."""
    kept: Image | None = None
    for index, image in enumerate(images):
        if index % 2 == 0:
            kept = image
        elif kept is not None:
            pairs.append((shown[index - 1], shown[index]))
            yield kept
            kept = None
    if kept is not None:
        pairs.append((shown[len(pairs) * 2], 0))
        yield kept


def batches(images: Iterable[Image], fps: float, size: int) -> Iterator[tuple[int, list[Image]]]:
    """Give the pictures in batches, each from one shot, with the number of the shot."""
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


def decode(capture: cv2.VideoCapture, path: Path) -> Iterator[Image]:
    """Give every picture of the file; one that ends before its time is an error."""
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
