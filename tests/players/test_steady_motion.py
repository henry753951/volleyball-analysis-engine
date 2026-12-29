"""Bodies that stand, step and jump."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from volleyball_analysis_engine.players.steady_motion import GRAVITY, LIMBS, steady_shot

FPS = 60.0
# A plain standing body, feet at the height of the ankle: x to the side, y ahead, z up.
SIDE = {5: 0.2, 7: 0.25, 9: 0.27, 11: 0.12, 13: 0.13, 15: 0.14}
UP = {5: 1.5, 7: 1.2, 9: 0.95, 11: 0.98, 13: 0.53, 15: 0.09}


def body() -> NDArray[np.float64]:
    joints = np.zeros((17, 3))
    joints[:5] = [0, 0.05, 1.7]
    for joint, side in SIDE.items():
        joints[joint] = [-side, 0.02 if joint == 13 else 0, UP[joint]]
        joints[joint + 1] = [side, 0.02 if joint == 13 else 0, UP[joint]]
    return joints


def shot(
    places: NDArray[np.float64], heights: NDArray[np.float64], noise: float
) -> list[dict[str, Any]]:
    """One player with independent errors in every frame."""
    random = np.random.default_rng(3)
    frames: list[dict[str, Any]] = []
    for place, height in zip(places, heights, strict=True):
        ground = place + random.normal(0, noise, 2)
        joints = body() + random.normal(0, noise / 3, (17, 3))
        joints[:, :2] += ground
        joints[:, 2] += height
        frames.append(
            {
                "people": [
                    {
                        "id": 1,
                        "ground": [*ground.tolist(), 0.0],
                        "xyz": joints.tolist(),
                        "height": float(height),
                    }
                ]
            }
        )
    return frames


def joints(frames: list[dict[str, Any]]) -> NDArray[np.float64]:
    return np.array([frame["people"][0]["xyz"] for frame in frames])


def test_somebody_who_stands_stands_still_on_both_feet() -> None:
    frames = shot(np.tile([4.0, 3.0], (180, 1)), np.zeros(180), 0.06)
    steady_shot(frames, FPS)
    after = joints(frames)
    drift = np.linalg.norm(np.diff(after[20:-20, [15, 16]], axis=0), axis=-1) * FPS
    assert np.median(drift) < 0.01
    assert np.abs(after[:, 15:, 2].min(axis=1) - 0.09).max() < 0.02
    assert abs(after[:, 11:13, 0].mean() - 4) < 0.05
    assert frames[0]["people"][0]["steady"]


def test_bones_keep_their_length() -> None:
    way = np.stack([np.linspace(1, 6, 150), np.full(150, 4.0)], 1)
    frames = shot(way, np.zeros(150), 0.05)
    steady_shot(frames, FPS)
    after = joints(frames)
    for first, second in LIMBS:
        length = np.linalg.norm(after[:, first] - after[:, second], axis=1)
        assert length.std() < 0.003
    # Somebody who runs still gets where they ran.
    assert abs(after[-15, 11:13, 0].mean() - way[-15, 0]) < 0.12


def test_a_jump_follows_gravity_and_keeps_its_height() -> None:
    time = np.arange(120) / FPS
    flight = np.maximum(0, 0.6 - GRAVITY / 2 * (time - 1) ** 2)
    noisy = np.maximum(0, flight + np.random.default_rng(5).normal(0, 0.03, 120) * (flight > 0))
    frames = shot(np.tile([4.0, 3.0], (120, 1)), noisy, 0.02)
    steady_shot(frames, FPS)
    height = np.array([frame["people"][0]["height"] for frame in frames])
    assert np.abs(height - flight).max() < 0.06
    assert abs(height.max() - 0.6) < 0.05


def test_a_short_hole_in_3d_is_closed_and_a_long_one_is_memory() -> None:
    frames = shot(np.tile([4.0, 3.0], (120, 1)), np.zeros(120), 0.02)
    for index in (*range(30, 36), *range(70, 100)):
        frames[index]["people"][0].update(xyz=None, height=None)
    steady_shot(frames, FPS)
    assert all(frames[index]["people"][0]["xyz"] is not None for index in range(30, 36))
    assert "held" not in frames[33]["people"][0]
    assert frames[80]["people"][0]["xyz"] is not None
    assert frames[80]["people"][0]["held"]
    steady_shot([{"people": [{"id": 1, "ground": None, "xyz": None, "height": None}]}], FPS)
