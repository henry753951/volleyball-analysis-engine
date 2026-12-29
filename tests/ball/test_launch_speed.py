"""The speed of a hit is read from lines of sight, however the ball flies through the picture."""

from __future__ import annotations

import numpy as np
import pytest

from volleyball_analysis_engine.ball.launch_speed import Place, launch_speed
from volleyball_analysis_engine.court.shot_camera import ShotCamera

FPS = 60.0


def camera() -> ShotCamera:
    """Beside the court, high up, looking at the net."""
    center = np.asarray([-16.0, 9.0, 8.0])
    ahead = np.asarray([4.5, 9.0, 1.0]) - center
    ahead /= np.linalg.norm(ahead)
    right = np.cross(ahead, np.asarray([0.0, 0.0, 1.0]))
    right /= np.linalg.norm(right)
    rotation = np.stack([right, np.cross(ahead, right), ahead])
    frames = np.arange(200)
    return ShotCamera(
        center,
        frames,
        np.full(200, 1500.0),
        np.repeat(rotation[None], 200, 0),
        np.asarray([960.0, 540.0]),
        0.5,
    )


def film(speed: np.ndarray, hit: int, noise: float) -> dict[int, tuple[float, float]]:
    """Film a set that comes down slowly and is hit in one frame."""
    shot, chance = camera(), np.random.default_rng(4)
    place, now, seen = np.asarray([3.0, 7.6, 2.8]), speed.copy(), dict[int, tuple[float, float]]()
    for frame in range(hit - 20, hit + 22):
        at = np.asarray([3.0, 7.6, 2.8 + (hit - frame) * 0.04]) if frame < hit else place
        intrinsic, rotation = shot.at(frame)
        pixel = intrinsic @ rotation @ (at - shot.center)
        spot = pixel[:2] / pixel[2] + chance.normal(0, noise, 2)
        seen[frame] = (float(spot[0]), float(spot[1]))
        if frame >= hit:
            pull = np.asarray([0, 0, -9.81]) - 0.028 * np.linalg.norm(now) * now
            place, now = place + now / FPS, now + pull / FPS
    return seen


@pytest.mark.parametrize("velocity", [(2.0, 21.0, -5.0), (-3.0, 27.0, -7.0), (0.5, 13.0, 1.0)])
def test_reads_the_speed_that_the_ball_really_had(velocity: tuple[float, float, float]) -> None:
    speed = np.asarray(velocity)
    found = launch_speed(
        camera(),
        film(speed, 60, 1.5),
        58,
        fps=FPS,
        start=Place((3.2, 7.4, 2.75), (0.6, 0.6, 0.35)),
        end=None,
    )
    assert found is not None
    assert found.speed_mps == pytest.approx(np.linalg.norm(speed), rel=0.13)
    assert 57 <= found.frames[0] <= 66
    assert len(found.path) == len(found.frames)


def test_says_nothing_when_the_ball_was_blocked_at_once() -> None:
    seen = film(np.asarray([2.0, 21.0, -5.0]), 60, 1.5)
    start = Place((3.0, 7.6, 2.75), (0.6, 0.6, 0.35))
    late = {frame: ball for frame, ball in seen.items() if frame >= 60}
    assert launch_speed(camera(), late, 60, fps=FPS, start=start, end=None, until=62) is None


def test_a_tip_stays_slow_even_when_the_ball_jitters_in_the_picture() -> None:
    speed = np.asarray([0.4, 6.0, 2.0])
    end = (60 + 48, Place((3.4, 11.6, 0.9), (1.0, 1.0, 0.7)))
    found = launch_speed(
        camera(),
        film(speed, 60, 4.0),
        60,
        fps=FPS,
        start=Place((3.0, 7.6, 2.75), (0.6, 0.6, 0.35)),
        end=end,
    )
    assert found is not None
    assert found.speed_mps * 3.6 < 36


@pytest.mark.parametrize("hit", [64, 66])
def test_the_ball_that_falls_towards_the_hand_is_not_the_launch(hit: int) -> None:
    # The touch was marked a little early, and the ball is lost soon after the hit.
    speed = np.asarray([-1.0, 22.0, -4.0])
    seen = {frame: ball for frame, ball in film(speed, hit, 1.5).items() if frame < hit + 5}
    found = launch_speed(
        camera(),
        seen,
        60,
        fps=FPS,
        start=Place((3.0, 7.6, 2.8), (0.6, 0.6, 0.35)),
        end=(hit + 18, Place((2.7, 14.2, 0.9), (1.0, 1.0, 0.7))),
    )
    assert found is not None
    assert found.speed_mps == pytest.approx(np.linalg.norm(speed), rel=0.13)


def test_a_few_frames_count_only_with_the_next_touch_to_confirm_them() -> None:
    speed = np.asarray([2.0, 21.0, -5.0])
    seen = {frame: ball for frame, ball in film(speed, 60, 1.5).items() if 60 <= frame < 64}
    start = Place((3.0, 7.6, 2.8), (0.6, 0.6, 0.35))
    assert launch_speed(camera(), seen, 60, fps=FPS, start=start, end=None) is None
    end = (78, Place((3.6, 13.4, 0.9), (1.0, 1.0, 0.7)))
    found = launch_speed(camera(), seen, 60, fps=FPS, start=start, end=end)
    assert found is not None
    assert found.speed_mps == pytest.approx(np.linalg.norm(speed), rel=0.15)
