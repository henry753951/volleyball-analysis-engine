"""Contacts found by splitting the ball track into flights."""

from __future__ import annotations

import itertools

import numpy as np

from volleyball_analysis_engine.records import BallObservation
from volleyball_analysis_engine.touches.flights import detect_flight_contacts

FPS = 60.0


def track(
    contacts: list[float], *, hidden: float = 0.0, noise: float = 0.001
) -> dict[int, BallObservation]:
    """Bounce a ball between contacts under gravity; ``hidden`` drops samples around each one."""
    generator = np.random.default_rng(3)
    edges = [0.0, *contacts, contacts[-1] + 0.8]
    balls: dict[int, BallObservation] = {}
    x, y, direction = 0.3, 0.6, 1.0
    for start, stop in itertools.pairwise(edges):
        speed = direction * 0.25
        rise = -0.9 * (stop - start)
        for frame in range(round(start * FPS), round(stop * FPS)):
            time = frame / FPS
            if any(abs(time - contact) < hidden for contact in contacts):
                continue
            delta = time - start
            point = np.asarray([x + speed * delta, y + rise * delta + 0.9 * delta**2])
            point += generator.normal(0, noise, 2)
            balls[frame] = BallObservation(frame, (float(point[0]), float(point[1])), 0.9)
        x += speed * (stop - start)
        direction = -direction
    return balls


def detected(balls: dict[int, BallObservation]) -> list[float]:
    found = detect_flight_contacts(balls, start_frame=0, end_frame=max(balls), fps=FPS)
    return [item.frame_index / FPS for item in found]


def test_finds_every_contact_once() -> None:
    contacts = [0.7, 1.5, 2.2]

    np.testing.assert_allclose(detected(track(contacts)), contacts, atol=0.035)


def test_bridges_the_moment_the_hands_hide_the_ball() -> None:
    contacts = [0.7, 1.5]

    np.testing.assert_allclose(detected(track(contacts, hidden=0.09)), contacts, atol=0.05)


def test_one_smooth_flight_has_no_contact() -> None:
    balls = {
        frame: BallObservation(frame, (0.2 + frame / 200, 0.2 + (frame - 24) ** 2 / 9000), 0.9)
        for frame in range(60)
    }

    assert detected(balls) == []


def test_single_stray_detections_are_not_contacts() -> None:
    balls = track([0.8])
    for frame in (20, 65):
        balls[frame] = BallObservation(frame, (0.9, 0.9), 0.9)

    np.testing.assert_allclose(detected(balls), [0.8], atol=0.035)


def test_long_gaps_do_not_invent_a_contact() -> None:
    balls = {frame: ball for frame, ball in track([0.8]).items() if not 30 < frame < 66}

    assert detected(balls) == []


def test_too_few_samples_are_ignored() -> None:
    assert detect_flight_contacts({}, start_frame=0, end_frame=10, fps=FPS) == []
