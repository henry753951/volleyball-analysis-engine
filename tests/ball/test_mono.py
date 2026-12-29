"""Geometry around the host-provided 3D ball model."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from volleyball_analysis_engine.ball import mono as mono_ball
from volleyball_analysis_engine.ball.mono import (
    EMBEDDING,
    BallFlight,
    CameraEvidence,
    Hit,
    MonoBall,
    combine_scale,
    contact_ratios,
    fill_frames,
    find_profile,
    gravity_ratio,
    load_camera_profiles,
)
from volleyball_analysis_engine.perception.result import InferenceResult

CENTER = np.asarray([30.0, 9.0, 6.0])


def test_gravity_measures_how_far_a_flying_ball_is() -> None:
    times = np.arange(24) / 30
    start, speed = np.asarray([4.0, 6.0, 2.5]), np.asarray([0.5, 5.0, 6.0])
    path = start + speed * times[:, None] - np.asarray([0, 0, 4.905]) * times[:, None] ** 2
    away = path - CENTER
    distance = np.linalg.norm(away, axis=1)

    ratio, error = gravity_ratio(times, CENTER, away / distance[:, None], distance / 0.9, drag=1e-6)

    assert ratio == pytest.approx(0.9, abs=0.01)
    assert error < 0.05


def test_a_hitter_on_the_floor_fixes_the_distance_of_the_ball() -> None:
    ball = np.asarray([3.0, 12.0, 2.4])
    raw = np.stack([CENTER + (ball - CENTER) / 0.9] * 3)
    times = np.arange(3) / 30
    seen = np.ones(3, np.bool_)
    near, aside = Hit(2, (12 / 18, 3 / 9)), Hit(2, (3 / 18, 3 / 9))

    ratios = contact_ratios([near, aside], times, raw, seen=seen, center=CENTER, fps=60.0)

    assert ratios == [pytest.approx(0.9, abs=0.01)]


def test_one_doubtful_contact_hardly_moves_the_usual_scale() -> None:
    assert combine_scale([], []) == pytest.approx(0.93)
    assert 0.93 < combine_scale([1.1], []) < 0.95
    assert combine_scale([0.88] * 400, []) == pytest.approx(0.88, abs=0.005)
    assert combine_scale([], [(0.05, 0.3)]) == pytest.approx(0.93)


def test_positions_are_bridged_only_across_short_breaks() -> None:
    times = np.arange(20) / 30
    points = np.column_stack([np.full(20, 3.0), np.arange(20.0), np.full(20, 2.0)])
    shown = np.ones(20, np.bool_)
    shown[8:14] = False

    filled = fill_frames(times, points, shown, 60.0, 40)

    assert filled[1] == pytest.approx((0.5, 3.0, 2.0))
    assert 14 in filled
    assert 20 not in filled
    assert 39 not in filled


def test_speed_and_place_at_a_contact() -> None:
    positions = {frame: (frame * 0.25, 4.0, 2.0) for frame in range(10, 40)}
    flight = BallFlight(positions, 60.0)

    assert flight.near(9) == (2.5, 4.0, 2.0)
    assert flight.near(2) is None
    assert flight.speed_after(12) == pytest.approx(15.0)
    assert flight.speed_after(39) is None


def test_a_camera_is_recognized_from_either_side_of_the_court(tmp_path: Path) -> None:
    (tmp_path / "cameras").mkdir()
    content = {"center": [30.0, 9.5, 6.0], "shift": [0.0] * EMBEDDING, "scale": 0.91}
    (tmp_path / "cameras" / "hall.json").write_text(json.dumps(content))
    profiles = load_camera_profiles(tmp_path)

    for center in ([30.2, 9.4, 6.1], [-21.2, 8.6, 6.1]):
        found = find_profile(profiles, np.asarray(center))
        assert found is not None
        assert found.scale == pytest.approx(0.91)
    assert find_profile(profiles, np.asarray([25.0, 9.5, 6.0])) is None
    assert load_camera_profiles(tmp_path / "none") == ()


def test_a_standing_camera_is_known_after_a_few_clips() -> None:
    """A live match has no stored profile; its own rallies make one."""
    mono: Any = MonoBall(Path("unused"), device="cpu")
    for index in range(mono_ball.CLIPS_TO_KNOW_A_CAMERA):
        assert mono._profiles == ()  # noqa: SLF001
        center = np.asarray([4.5 + index * 0.01, -9.0, 5.0])
        mono._learn(CameraEvidence(center, np.ones(mono_ball.EMBEDDING) * 2, 2, [1.0], []))  # noqa: SLF001
    (profile,) = mono._profiles  # noqa: SLF001
    assert np.allclose(profile.shift, -1)
    assert mono_ball.find_profile(mono._profiles, np.asarray([4.5, -9.0, 5.0])) is profile  # noqa: SLF001
    assert mono._unknown == []  # noqa: SLF001


def test_cuts_reset_camera_and_preserve_absolute_frame_numbers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:

    model = MonoBall(Path("/unused"), device="cpu")
    calls: list[tuple[int, int, list[int]]] = []

    def shot(
        _path: Path, _obs: InferenceResult, hits: list[Hit], start: int, stop: int
    ) -> BallFlight | None:
        calls.append((start, stop, [item.frame for item in hits]))
        if not start:
            return None
        return BallFlight({0: (3.0, 4.0, 2.0), 1: (3.1, 4.1, 2.0)}, 60.0)

    monkeypatch.setattr(model, "_lift_shot", shot)
    obs = InferenceResult(
        players={},
        courts={},
        balls={},
        actions={},
        frame_width=1920,
        frame_height=1080,
        frame_count=20,
        fps=60.0,
        metadata={"shot_starts": [0, 10]},
    )
    flight = model.lift(Path("clip.mp4"), obs, [Hit(11, (0.5, 0.3))])
    assert calls == [(0, 10, []), (10, 20, [1])]
    assert flight is not None
    assert set(flight.positions) == {10, 11}
    assert flight.near(9) is None
    assert flight.near(10) == (3.0, 4.0, 2.0)
    assert flight.speed_after(9) is None


def test_tells_where_the_ball_comes_down() -> None:
    def height(frame: int) -> float:
        fall = 0.5 + 2.4 * (1 - (frame / 40) ** 2)
        return fall if frame <= 40 else 0.5 + 0.05 * (frame - 40)

    path = {frame: (12.0 + 0.1 * frame, 4.0, height(frame)) for frame in range(70)}
    assert BallFlight(path, 60.0).lands_after(0) == 40
    # It disappears before it is down.
    assert BallFlight({at: path[at] for at in range(35)}, 60.0).lands_after(0) is None
    # The film cuts to another camera on the way.
    assert BallFlight(path, 60.0, {"shot_starts": [20]}).lands_after(0) is None


def test_a_film_of_any_rate_is_looked_at_thirty_times_a_second() -> None:
    assert mono_ball.frames_between_looks(29.97) == 1
    assert mono_ball.frames_between_looks(59.94) == 2
    assert mono_ball.frames_between_looks(25.0) == pytest.approx(25 / 30)
    assert mono_ball.frames_between_looks(50.0) == pytest.approx(50 / 30)
