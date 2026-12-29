"""The view of the film from people whose place is known."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from volleyball_analysis_engine.court.floor_camera import floor_camera

CENTER = np.array([9.0, 30.0, 6.5])


def look(point: NDArray[np.float64], pan: float) -> NDArray[np.float64]:
    """Pixels of a plain camera behind the near side line that turns by `pan`."""
    ahead = np.array([np.sin(pan), -np.cos(pan), -0.22])
    ahead /= np.linalg.norm(ahead)
    # Along the court is right for somebody who looks from the near side.
    right = np.array([np.cos(pan), np.sin(pan), 0.0])
    down = -np.cross(ahead, right)
    down = down if down[2] < 0 else -down
    way = point - CENTER
    return np.array(
        [960 + 2500 * way @ right / (way @ ahead), 540 + 2500 * way @ down / (way @ ahead)]
    )


def shot(count: int, wrong: tuple[int, ...] = ()) -> list[dict[str, Any]]:
    """Twelve people on the floor while the camera turns; some courts are mistaken."""
    random = np.random.default_rng(1)
    places = random.uniform((1, 0.5), (17, 8.5), (12, 2))
    frames: list[dict[str, Any]] = []
    for index in range(count):
        people: list[dict[str, Any]] = []
        for x, y in places:
            foot = look(np.array([x, y, 0.0]), index * 0.001).tolist()
            told = [x, 0.6 * y, 0.0] if index in wrong else [x, y, 0.0]
            people.append({"ground": told, "foot": foot})
        frames.append({"people": people})
    return frames


def test_the_camera_shows_points_above_the_floor_where_the_film_does() -> None:
    camera = floor_camera(shot(40), 1920, 1080, 60)
    assert camera is not None
    assert np.linalg.norm(camera.center - CENTER) < 0.5
    hand = np.array([6.0, 4.0, 2.8])
    pixels, _ = camera.look(hand[None, None], np.array([20]))
    assert np.linalg.norm(pixels[0, 0] - look(hand, 0.02)) < 3
    ray = camera.rays(pixels, np.array([20]))[0, 0]
    away = hand - camera.center
    assert abs(ray @ away - np.linalg.norm(away)) < 1e-3


def test_a_court_that_took_one_line_for_another_is_not_believed() -> None:
    frames = shot(60, wrong=tuple(range(20, 30)))
    camera = floor_camera(frames, 1920, 1080, 60)
    assert camera is not None
    assert not camera.known[20:30].any()
    assert camera.known[:20].all()
    person, before = frames[25]["people"][0], frames[10]["people"][0]
    assert np.linalg.norm(camera.floor(np.array(person["foot"]), 25) - before["ground"][:2]) < 0.1


def test_too_few_people_give_no_camera() -> None:
    frames = [{"people": frame["people"][:3]} for frame in shot(40)]
    assert floor_camera(frames, 1920, 1080, 60) is None
