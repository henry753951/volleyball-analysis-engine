"""Shirt numbers of the tracked players of one clip."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from volleyball_analysis_engine.records import PersonPoseObservation

from .number_reader import HEIGHT, WIDTH, NumberReader

SHOULDERS_AND_HIPS = (5, 6, 11, 12)
MINIMUM_CONFIDENCE = 0.35
MINIMUM_TORSO_PX = 14
MINIMUM_SHOULDERS = 0.35
"""Shoulder width over torso height; a player seen from the side shows no number."""
LOOKS_PER_PLAYER = 40
CUTS = ((-0.02, 0.62), (0.12, 0.8))
"""Parts of the torso height that may hold the number."""
SIDE_MARGIN = 0.12
MINIMUM_CHANCE = 0.6
TEN = 10
SURE = 5.0
"""Sum of chances from which every number was right on hand-checked players of a U17 match."""
HALF_HIDDEN = 0.2
"""Share of the looks from which a two-digit number explains its own single digits."""
CLEARLY = 2.0
"""How much stronger the best number must be than the next one."""


@dataclass(frozen=True, slots=True)
class JerseyNumber:
    """One number that was read many times on one track."""

    track_id: int
    number: int
    score: float


@dataclass(frozen=True, slots=True)
class _Torso:
    track_id: int
    left: float
    right: float
    top: float
    height: float


def _with_hidden_digits(numbers: Counter[int]) -> Counter[int]:
    """Count 5 for 55 when both were read: an arm hides a digit, but nothing adds one."""
    result = Counter(numbers)
    for single in [number for number in numbers if number < TEN]:
        longer = [
            number
            for number in numbers
            if number >= TEN
            and str(single) in str(number)
            and numbers[number] >= HALF_HIDDEN * numbers[single]
        ]
        if longer:
            result[max(longer, key=lambda number: numbers[number])] += result.pop(single)  # pyright: ignore[reportArgumentType]
    return result


def decide(votes: Mapping[int, Counter[int]]) -> tuple[JerseyNumber, ...]:
    """Keep only numbers that are certain; a wrong name is worse than none."""
    sure: list[JerseyNumber] = []
    for track_id, numbers in sorted(votes.items()):
        ranked = _with_hidden_digits(numbers).most_common(2)
        if not ranked or ranked[0][1] < SURE:
            continue
        if len(ranked) > 1 and ranked[0][1] < CLEARLY * ranked[1][1]:
            continue
        sure.append(JerseyNumber(track_id, ranked[0][0], round(float(ranked[0][1]), 2)))
    return tuple(sure)


def _torso(pose: PersonPoseObservation, width: int, height: int) -> _Torso | None:
    if pose.keypoints is None:
        return None
    points = np.asarray([pose.keypoints[index] for index in SHOULDERS_AND_HIPS], np.float64)
    if points[:, 2].min() < MINIMUM_CONFIDENCE:
        return None
    tall = float(points[2:, 1].mean() - points[:2, 1].mean()) * height
    wide = float(abs(points[0, 0] - points[1, 0])) * width
    if tall < MINIMUM_TORSO_PX or wide < tall * MINIMUM_SHOULDERS:
        return None
    margin = SIDE_MARGIN * wide
    return _Torso(
        pose.track_id,
        float(points[:, 0].min()) * width - margin,
        float(points[:, 0].max()) * width + margin,
        float(points[:2, 1].mean()) * height,
        tall,
    )


def _looks(
    poses: Mapping[int, Sequence[PersonPoseObservation]], width: int, height: int
) -> dict[int, list[_Torso]]:
    """Choose the frames in which each player is looked at, spread over the whole clip."""
    seen: dict[int, list[tuple[int, _Torso]]] = defaultdict(list)
    for frame, people in sorted(poses.items()):
        for pose in people:
            torso = _torso(pose, width, height)
            if torso is not None:
                seen[pose.track_id].append((frame, torso))
    wanted: dict[int, list[_Torso]] = defaultdict(list)
    for looks in seen.values():
        step = max(1, len(looks) // LOOKS_PER_PLAYER)
        for frame, torso in looks[::step][:LOOKS_PER_PLAYER]:
            wanted[frame].append(torso)
    return wanted


def _cut(image: NDArray[np.uint8], torso: _Torso) -> Iterator[NDArray[np.uint8]]:
    left, right = max(0, int(torso.left)), int(torso.right)
    for start, end in CUTS:
        top = max(0, int(torso.top + torso.height * start))
        part = image[top : int(torso.top + torso.height * end), left:right]
        if part.size:
            small = cv2.resize(part, (WIDTH, HEIGHT), interpolation=cv2.INTER_CUBIC)
            yield np.asarray(small[:, :, ::-1], np.uint8)


def _pictures(
    clip_path: Path, wanted: Mapping[int, Sequence[_Torso]]
) -> tuple[list[NDArray[np.uint8]], list[int]]:
    """Cut the chosen torsos out of the clip; the second list names their tracks."""
    pictures: list[NDArray[np.uint8]] = []
    owners: list[int] = []
    capture = cv2.VideoCapture(str(clip_path))
    try:
        for frame in range(max(wanted, default=-1) + 1):
            if not capture.grab():
                break
            if frame not in wanted:
                continue
            success, read = capture.retrieve()
            if not success:
                break
            for torso in wanted[frame]:
                for picture in _cut(np.asarray(read, np.uint8), torso):
                    pictures.append(picture)
                    owners.append(torso.track_id)
    finally:
        capture.release()
    return pictures, owners


class JerseyNumberFinder:
    """Look at every player a few dozen times and add up what was read."""

    def __init__(self, weights: Path, *, device: str) -> None:
        """Keep the path; the model is loaded with the first clip."""
        self._weights = weights
        self._device = device
        self._reader: NumberReader | None = None

    def find(
        self,
        clip_path: Path,
        poses: Mapping[int, Sequence[PersonPoseObservation]],
        *,
        width: int,
        height: int,
    ) -> tuple[JerseyNumber, ...]:
        """Return the certain numbers of a clip."""
        wanted = _looks(poses, width, height)
        pictures, owners = _pictures(clip_path, wanted)
        if not pictures:
            return ()
        if self._reader is None:
            self._reader = NumberReader(self._weights, device=self._device)
        numbers, chances = self._reader.read(np.stack(pictures))
        votes: dict[int, Counter[int]] = defaultdict(Counter)
        for owner, number, chance in zip(owners, numbers, chances, strict=True):
            best = int(chance.argmax())
            if chance[best] > MINIMUM_CHANCE:
                votes[owner][int(number[best])] += float(chance[best])  # pyright: ignore[reportArgumentType]
        return decide(votes)
