"""The camera of a shot recovered from the court."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from volleyball_analysis_engine.court.fixed_court import COURT60_WORLD_XY
from volleyball_analysis_engine.court.shot_camera import solve_shot_camera
from volleyball_analysis_engine.records import CourtFrame, CourtKeypoint

CENTER = np.asarray([30.8, 9.0, 6.5])


def view(frame: int) -> tuple[float, np.ndarray]:
    """Return focal length and rotation of a side camera that pans and zooms."""
    toward = np.asarray([4.5, 9.0 + 2.0 * np.sin(frame / 40), 0.5]) - CENTER
    forward = toward / np.linalg.norm(toward)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    level = np.stack([right, np.cross(forward, right), forward])
    roll = Rotation.from_euler("z", 0.5, degrees=True).as_matrix()
    return 2200.0 + 3.0 * frame, roll @ level


def court(frame: int, noise: np.random.Generator) -> CourtFrame:
    focal, rotation = view(frame)
    points: list[CourtKeypoint] = []
    for index, (along, across) in enumerate(COURT60_WORLD_XY):
        ray = rotation @ (np.asarray([across, along, 0.0]) - CENTER)
        x, y = focal * ray[:2] / ray[2] + [960, 540] + noise.normal(0, 3, 2)
        points.append(CourtKeypoint(index, (float(x), float(y)), 0.9, (along, across)))
    return CourtFrame(frame, True, tuple(points))


def test_a_panning_and_zooming_camera_is_recovered() -> None:
    noise = np.random.default_rng(3)
    courts = {frame: court(frame, noise) for frame in range(180)}

    camera = solve_shot_camera(courts, width=1920, height=1080, fps=60.0)

    assert camera is not None
    np.testing.assert_allclose(camera.center, CENTER, atol=0.25)
    intrinsic, rotation = camera.at(90)
    focal, expected = view(90)
    assert abs(intrinsic[0, 0] / focal - 1) < 0.01
    assert np.degrees(np.arccos((np.trace(rotation @ expected.T) - 1) / 2)) < 0.2
    ray = expected @ (np.asarray([3.0, 12.0, 0.0]) - CENTER)
    x, y = focal * ray[:2] / ray[2] + [960, 540]
    np.testing.assert_allclose(camera.floor(90, (float(x), float(y))), [3.0, 12.0], atol=0.1)


def test_no_camera_without_a_court() -> None:
    assert solve_shot_camera({}, width=1920, height=1080, fps=60.0) is None
    nothing = {frame: CourtFrame(frame, False, ()) for frame in range(60)}
    assert solve_shot_camera(nothing, width=1920, height=1080, fps=60.0) is None
