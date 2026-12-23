"""Court positions of players whose feet are off the floor."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from numpy.typing import NDArray

from volleyball_analysis_engine.ground_position import grounded_players, settle_court_positions
from volleyball_analysis_engine.records import FrameObservation, PlayerObservation

FPS = 60.0


def player(frame: int, x: float, foot: float) -> PlayerObservation:
    return PlayerObservation(
        frame_index=frame,
        source_track_id=1,
        track_id=1,
        frame_bbox=(x - 0.05, foot - 0.3, x + 0.05, foot),
        frame_foot_pos=(x, foot),
        court_pos=None,
        confidence=0.9,
    )


def walk(
    *, jump: tuple[int, int] | None = None, missing: tuple[int, ...] = (), slope: float = 0.0
) -> dict[int, tuple[PlayerObservation, ...]]:
    frames: dict[int, tuple[PlayerObservation, ...]] = {}
    for frame in range(150):
        lift = 0.0
        if jump is not None and jump[0] < frame < jump[1]:
            phase = (frame - jump[0]) / (jump[1] - jump[0])
            lift = 0.4 * phase * (1 - phase)
        if frame not in missing:
            frames[frame] = (player(frame, 0.3 + frame / 1000, 0.7 + slope * frame - lift),)
    return frames


def feet(frames: dict[int, tuple[PlayerObservation, ...]]) -> NDArray[np.float64]:
    return np.asarray([items[0].frame_foot_pos[1] for items in frames.values()])


def test_a_jump_keeps_the_floor_position() -> None:
    grounded, airborne = grounded_players(walk(jump=(60, 96)), fps=FPS)

    np.testing.assert_allclose(feet(grounded), 0.7, atol=0.008)
    frames = {frame for frame, _ in airborne}
    assert {70, 78, 86} <= frames
    assert min(frames) >= 58
    assert max(frames) <= 98


def test_a_jump_with_missing_frames_is_still_recognized() -> None:
    grounded, _ = grounded_players(walk(jump=(60, 96), missing=(70, 71, 80)), fps=FPS)

    np.testing.assert_allclose(feet(grounded), 0.7, atol=0.008)


def test_walking_away_from_the_camera_is_not_a_jump() -> None:
    original = walk(slope=-0.001)

    grounded, airborne = grounded_players(original, fps=FPS)

    assert airborne == set()
    assert grounded == original


def test_a_jump_that_leaves_the_track_is_not_guessed() -> None:
    frames = {frame: items for frame, items in walk(jump=(60, 96)).items() if frame < 80}

    grounded, airborne = grounded_players(frames, fps=FPS)

    assert airborne == set()
    assert grounded == frames


def test_court_positions_follow_the_line_from_take_off_to_landing() -> None:
    positions = {0: (0.2, 0.5), 1: (0.6, 0.1), 2: (0.7, 0.0), 3: (0.26, 0.56)}
    frames = [
        FrameObservation(
            frame_index=frame,
            players=(
                PlayerObservation(frame, 1, 1, (0.1, 0.1, 0.2, 0.4), (0.15, 0.4), position, 0.9),
            ),
            homography_available=True,
        )
        for frame, position in positions.items()
    ]

    settled = settle_court_positions(frames, {(1, 1), (2, 1)})

    found = [frame.players[0].court_pos or (np.nan, np.nan) for frame in settled]
    np.testing.assert_allclose(found, [(0.2, 0.5), (0.22, 0.52), (0.24, 0.54), (0.26, 0.56)])


def test_an_airborne_player_without_any_foothold_keeps_the_projection() -> None:
    observation = PlayerObservation(0, 1, 1, (0.1, 0.1, 0.2, 0.4), (0.15, 0.4), (0.4, 0.4), 0.9)
    frames = [FrameObservation(frame_index=0, players=(observation,), homography_available=True)]

    assert settle_court_positions(frames, {(0, 1)}) == frames


def test_hidden_feet_are_not_a_jump() -> None:
    original = walk()
    for frame in range(60, 90):
        item = original[frame][0]
        left, top, right, bottom = item.frame_bbox
        covered = bottom - 0.08
        original[frame] = (
            replace(item, frame_bbox=(left, top, right, covered), frame_foot_pos=(0.3, covered)),
        )

    grounded, airborne = grounded_players(original, fps=FPS)

    assert airborne == set()
    assert grounded == original


def test_a_box_that_switches_to_another_player_is_not_a_jump() -> None:
    original = walk()
    for frame in range(60, 90):
        original[frame] = (player(frame, 0.5, 0.55),)

    _, airborne = grounded_players(original, fps=FPS)

    assert airborne == set()
