"""Bodies that people can have."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from volleyball_analysis_engine.players.body_solver import (
    LIMBS,
    Sight,
    bone_lengths,
    follow,
    possible,
    solve_body,
    trunk_axes,
)

FPS = 60.0
# Forward is right cross up in the coordinates of the court: right is +x, so forward is -y.
SIDE = {5: 0.2, 7: 0.25, 9: 0.27, 11: 0.12, 13: 0.13, 15: 0.14}
UP = {5: 1.5, 7: 1.2, 9: 0.95, 11: 0.98, 13: 0.53, 15: 0.09}


def bodies(count: int = 1) -> NDArray[np.float64]:
    """Somebody who stands, with knees that bend a little."""
    joints = np.zeros((17, 3))
    joints[:5] = [0, -0.05, 1.7]
    for joint, side in SIDE.items():
        ahead = -0.04 if joint == 13 else 0.0
        joints[joint] = [-side, ahead, UP[joint]]
        joints[joint + 1] = [side, ahead, UP[joint]]
    return np.tile(joints, (count, 1, 1))


def test_forward_is_where_the_nose_is() -> None:
    assert trunk_axes(bodies(), 5).ahead[0] @ [0, -1, 0] > 0.99


def test_a_path_keeps_a_line_and_calms_noise() -> None:
    line = np.linspace(0, 3, 80)[:, None]
    noisy = line + np.random.default_rng(2).normal(0, 0.02, (80, 1))
    price = np.full(78, 1e4)
    assert np.allclose(follow(line, np.ones(80), price), line)
    assert np.abs(follow(noisy, np.ones(80), price) - line).max() < 0.02


def test_a_knee_does_not_bend_backwards() -> None:
    body = bodies(20)
    lengths = bone_lengths(body)
    body[:, 13, 1] = 0.25
    after = possible(body, lengths, FPS)
    middle = (after[:, 11] + after[:, 15]) / 2
    assert ((after[:, 13] - middle)[:, 1] < 0.01).all()
    for limb in LIMBS:
        size = np.linalg.norm(after[:, limb[0]] - after[:, limb[1]], axis=1)
        assert np.allclose(size, lengths[limb], atol=1e-3)


def test_an_arm_does_not_go_behind_the_back() -> None:
    body = bodies(20)
    lengths = bone_lengths(body)
    body[:, 8] = [0.1, 0.25, 1.35]
    body[:, 10] = [-0.1, 0.35, 1.15]
    after = possible(body, lengths, FPS)
    assert (after[:, 10, 1] < 0.2).all()


def test_the_body_goes_where_the_film_shows_it() -> None:
    """The depth of the model is off; what is seen across the line of sight counts."""
    random = np.random.default_rng(4)
    truth = bodies(120)
    truth[:, 10, 0] += 0.2 * np.sin(np.arange(120) / 12)
    model = truth + random.normal(0, 0.06, truth.shape)
    seen = truth + random.normal(0, 0.01, truth.shape)
    away = np.array([0.0, -1.0, 0.0])
    solved, bones = solve_body(model, Sight(seen, away, np.ones((120, 17))), FPS)
    error = np.linalg.norm((solved - truth)[..., [0, 2]], axis=-1)
    assert np.median(error) < 0.025
    for limb in LIMBS:
        size = np.linalg.norm(solved[:, limb[0]] - solved[:, limb[1]], axis=1)
        assert np.allclose(size, bones[limb], atol=2e-3)
