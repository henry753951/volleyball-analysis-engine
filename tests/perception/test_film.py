"""What a film shows twice, and what may be left out."""

from __future__ import annotations

import cv2
import numpy as np

from volleyball_analysis_engine.perception.film import every_second, once


def test_a_repeated_picture_is_looked_at_once() -> None:
    """The copies are only counted; a still film is looked at again now and then."""
    pictures = [np.zeros((360, 640, 3), np.uint8) for _ in range(3)]
    pictures[1][100:200, 100:200] = 200
    pictures[2][100:200, 300:400] = 200
    shown: list[int] = []
    film = [pictures[0], pictures[1], pictures[1], pictures[2]]
    assert len(list(once(film, shown))) == 3
    assert shown == [1, 2, 1]
    shown.clear()
    assert len(list(once([pictures[0]] * 7, shown))) == 3
    assert shown == [3, 3, 1]


def test_a_ball_alone_in_a_still_hall_moves_the_picture() -> None:
    """Noise all over is a repeated picture, one small spot that changes is not."""
    noise = np.random.default_rng(0)
    still = np.full((360, 640, 3), 90, np.uint8)
    film = [still.copy() for _ in range(3)]
    for y, x in zip(noise.integers(0, 360, 150), noise.integers(0, 640, 150), strict=True):
        film[1][y, x] = 130
    cv2.circle(film[2], (300, 200), 6, (240, 240, 240), -1)
    shown: list[int] = []
    assert len(list(once(film, shown))) == 2
    assert shown == [2, 1]


def test_every_second_picture_stands_for_the_one_after_it() -> None:
    """A picture that was shown twice counts for two frames, also when it is the one left out."""
    pictures = [np.full((2, 2, 3), value, np.uint8) for value in range(5)]
    pairs: list[tuple[int, int]] = []
    kept = list(every_second(pictures, [1, 2, 1, 1, 3], pairs))
    assert [int(image[0, 0, 0]) for image in kept] == [0, 2, 4]
    assert pairs == [(1, 2), (1, 1), (3, 0)]
