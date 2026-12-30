"""The court of a still camera, found in drawn halls."""

from __future__ import annotations

import cv2
import numpy as np
import pytest
from numpy.typing import NDArray

from volleyball_analysis_engine.court.empty_hall import (
    COURT_LINES,
    HEIGHT,
    WIDTH,
    Image,
    empty_hall,
    find_court,
)

Array = NDArray[np.float64]
BASKETBALL: list[list[tuple[float, float]]] = [
    [(-5, -3), (23, -3)],
    [(-5, 12), (23, 12)],
    [(-5, -3), (-5, 12)],
    [(23, -3), (23, 12)],
    [(9, -3), (9, 12)],
    [(-5, 2), (0.8, 2)],
    [(-5, 7), (0.8, 7)],
    [(0.8, 2), (0.8, 7)],
    [(17.2, 2), (23, 2)],
    [(17.2, 7), (23, 7)],
    [(17.2, 2), (17.2, 7)],
]
"""Court, middle and lanes of the floor below, in metres of the volleyball court."""


def _camera(place: tuple[float, float, float], at: tuple[float, float], focal: float) -> Array:
    """[3, 4]: metres along, across and up to pixels, for a camera that looks at a floor point."""
    here = np.asarray(place, np.float64)
    ahead = np.asarray([*at, 0.0]) - here
    ahead /= np.linalg.norm(ahead)
    down = np.asarray([0.0, 0.0, -1.0])
    # Along, across towards the camera and up are left-handed.
    right = np.cross(ahead, down)
    right /= np.linalg.norm(right)
    below = down - ahead * (down @ ahead)
    below /= np.linalg.norm(below)
    turned = np.stack([right, below, ahead])
    inner = np.asarray([[focal, 0, WIDTH / 2], [0, focal, HEIGHT / 2], [0, 0, 1.0]])
    return inner @ np.column_stack([turned, -turned @ here])


def _seen(camera: Array, points: Array) -> Array:
    seen = np.column_stack([points, np.ones(len(points))]) @ camera.T
    return seen[:, :2] / seen[:, 2:]


def _hall(camera: Array, others: list[list[tuple[float, float]]]) -> Image:
    picture = np.full((HEIGHT, WIDTH, 3), (120, 170, 205), np.uint8)
    for lines, colour in ((others, (235, 235, 235)), (COURT_LINES.tolist(), (150, 60, 40))):
        for first, last in lines:
            points = np.column_stack([np.linspace(first, last, 40), np.zeros(40)])
            seen = _seen(camera, points).round().astype(np.int32)
            cv2.polylines(picture, [seen], isClosed=False, color=colour, thickness=3)
    return picture


def _team(camera: Array) -> Array:
    """Many people of about 1.80 m, six on each side."""
    chance = np.random.default_rng(3)
    along = np.concatenate([chance.uniform(0.5, 8, 150), chance.uniform(10, 17.5, 150)])
    across, tall = chance.uniform(0.5, 8.5, 300), chance.normal(1.8, 0.07, 300)
    feet = _seen(camera, np.column_stack([along, across, np.zeros(300)]))
    heads = _seen(camera, np.column_stack([along, across, tall]))
    people = np.column_stack([feet, heads[:, 1]])
    return people[(people[:, 1] < HEIGHT - 5) & (people[:, 0] > 0) & (people[:, 0] < WIDTH)]


STAND = (9.0, 27.0, 7.0), (9.0, 5.0), 1300.0
BEHIND_THE_END = (-9.0, 4.5, 5.0), (7.0, 4.5), 1000.0


@pytest.mark.parametrize(("place", "at", "focal"), [STAND, BEHIND_THE_END])
def test_the_court_is_found_among_the_lines_of_basketball(
    place: tuple[float, float, float], at: tuple[float, float], focal: float
) -> None:
    camera = _camera(place, at, focal)
    found = find_court(_hall(camera, BASKETBALL), _team(camera))
    assert found is not None
    corners = np.asarray([[0, 0], [18, 0], [18, 9], [0, 9]], np.float64)
    seen = np.column_stack([corners, np.ones(4)]) @ found.court_to_image.T
    pixels = seen[:, :2] / seen[:, 2:] * (WIDTH, HEIGHT)
    wanted = _seen(camera, np.column_stack([corners, np.zeros(4)]))
    np.testing.assert_allclose(pixels, wanted, atol=6)


def test_a_floor_without_a_volleyball_court_gives_none() -> None:
    camera = _camera(*STAND)
    picture = np.full((HEIGHT, WIDTH, 3), (120, 170, 205), np.uint8)
    for first, last in BASKETBALL:
        points = np.column_stack([np.linspace(first, last, 40), np.zeros(40)])
        seen = _seen(camera, points).round().astype(np.int32)
        cv2.polylines(picture, [seen], isClosed=False, color=(235, 235, 235), thickness=3)
    assert find_court(picture, _team(camera)) is None
    assert find_court(_hall(camera, []), _team(camera)[:20]) is None


def test_people_vanish_from_a_still_picture_only() -> None:
    camera = _camera(*STAND)
    hall = _hall(camera, BASKETBALL)
    looks: list[Image] = []
    for index in range(24):
        look = hall.copy()
        cv2.rectangle(look, (40 * index, 300), (40 * index + 60, 480), (30, 30, 30), -1)
        looks.append(look)
    empty = empty_hall(looks)
    assert empty is not None
    assert np.abs(empty.astype(int) - hall.astype(int)).max() == 0
    assert empty_hall(looks[:5]) is None
    turning = [
        np.roll(look, (5 * index, 9 * index), axis=(0, 1)) for index, look in enumerate(looks)
    ]
    assert empty_hall(turning) is None
