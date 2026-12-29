"""The ball goes on where nobody sees it."""

from __future__ import annotations

import numpy as np
import pytest

from volleyball_analysis_engine.ball.flight_fit import Touch, flight_places
from volleyball_analysis_engine.ball.physics import go_on, keep_moving, stretches, throw
from volleyball_analysis_engine.court.shot_camera import ShotCamera

FPS = 60.0


def still_camera(frames: int) -> ShotCamera:
    """Stand beside the court, 25 m away, and look across it."""
    turn = np.asarray([[0.0, 1.0, 0.0], [0.0, 0.0, -1.0], [-1.0, 0.0, 0.0]])
    return ShotCamera(
        center=np.asarray([30.0, 9.0, 5.0]),
        frames=np.arange(frames),
        focal=np.full(frames, 1500.0),
        rotation=np.repeat(turn[None], frames, axis=0),
        principal=np.asarray([960.0, 540.0]),
        error_px=0.5,
    )


def way(first: int, last: int) -> dict[int, tuple[float, float, float]]:
    """Throw a ball over the net."""
    places = flight_places(
        np.asarray([4.0, 3.0, 2.0]),
        np.asarray([0.5, 9.0, 6.0]),
        np.zeros(3),
        np.arange(last - first + 1) / FPS,
    )
    return {first + i: (float(y), float(x), float(z)) for i, (x, y, z) in enumerate(places)}


def test_a_hidden_piece_of_a_flight_is_found_again() -> None:
    """Only one throw leads from the one place to the other in that time."""
    whole = way(10, 70)
    seen = {frame: place for frame, place in whole.items() if not 25 <= frame <= 55}
    ball = keep_moving(
        seen,
        [(0, 100, still_camera(100))],
        {},
        [Touch(10, "set", (4.0, 3.0)), Touch(70, "dig", (4.5, 11.5))],
        flights=[],
        frames=100,
        fps=FPS,
    )
    assert set(range(10, 100)) <= set(ball.positions)
    assert set(range(25, 56)) <= ball.calculated
    for frame in range(25, 56):
        assert ball.positions[frame] == pytest.approx(whole[frame], abs=0.12)


def test_the_ball_falls_jumps_and_lies_still() -> None:
    """After the last touch it obeys the floor and does not vanish in the air."""
    places = go_on(np.asarray([4.0, 12.0, 3.0]), np.asarray([0.0, 5.0, 0.0]), 600, FPS)
    lands = int(np.argmax(places[:, 2] < 0.12))
    assert 0.6 < lands / FPS < 0.95
    assert places[lands:, 2].max() < 2.0
    assert places[lands + 5 : lands + 40, 2].max() > 0.8
    assert places[:, 2].min() > 0.1
    assert np.allclose(places[-1], places[-2], atol=1e-4)


def test_the_net_stops_the_ball_and_lets_it_pass_above() -> None:
    """Into the net it falls down on its own side."""
    low = go_on(np.asarray([4.0, 6.0, 2.2]), np.asarray([0.0, 12.0, 0.5]), 120, FPS)
    assert low[:, 1].max() < 9.0
    high = go_on(np.asarray([4.0, 6.0, 3.2]), np.asarray([0.0, 12.0, 1.0]), 120, FPS)
    assert high[:, 1].max() > 12.0


def test_no_throw_leads_there() -> None:
    """Too far for the time, or under the floor: then it was no single flight."""
    times = np.arange(1, 13) / FPS
    assert throw(np.asarray([4.0, 0.0, 2.0]), np.asarray([4.0, 18.0, 2.0]), times) is None
    long = np.arange(1, 200) / FPS
    assert throw(np.asarray([4.0, 0.0, 2.0]), np.asarray([4.0, 9.0, 2.0]), long) is None


def test_before_the_serve_the_ball_is_with_the_server() -> None:
    """A place far away and below the floor gives way to what the picture and the server say."""
    camera = still_camera(100)
    serve = way(40, 80)
    wrong = dict.fromkeys(range(20, 40), (-5.0, -2.0, -4.0))
    # The server holds the ball at 1.4 m, three metres along and four across.
    held = (960.0 + 1500 * (3.0 - 9.0) / 26.0, 540.0 + 1500 * (5.0 - 1.4) / 26.0)
    ball = keep_moving(
        {**serve, **wrong},
        [(0, 100, camera)],
        dict.fromkeys(range(5, 30), held),
        [Touch(40, "serve", (4.0, 3.0)), Touch(80, "dig", None)],
        flights=[],
        frames=100,
        fps=FPS,
    )
    assert ball.positions[10] == pytest.approx((3.0, 4.0, 1.4), abs=0.1)
    assert all(place[2] > 0 for place in ball.positions.values())
    assert set(range(5, 100)) <= set(ball.positions)


def test_two_flights_that_miss_each_other_are_joined() -> None:
    """At the touch the ball does not leap."""
    places = {frame: (frame / 10, 4.0, 2.0) for frame in range(30)}
    places.update({frame: (2.9 + (30 - frame) / 10, 4.8, 2.4) for frame in range(30, 60)})
    ball = keep_moving(
        places,
        [(0, 60, still_camera(60))],
        {},
        [Touch(0, "set", None), Touch(29, "set", None), Touch(59, "dig", None)],
        flights=[],
        frames=60,
        fps=FPS,
    )
    steps = [np.subtract(ball.positions[f + 1], ball.positions[f]) for f in range(20, 40)]
    assert max(float(np.linalg.norm(step)) for step in steps) < 0.4


def test_stretches() -> None:
    """Neighbouring frames are told as one stretch."""
    assert stretches([5, 1, 2, 3]) == [(1, 3), (5, 5)]
    assert stretches([]) == []


def test_a_serve_at_the_very_start_of_a_film() -> None:
    """Nobody saw the ball before it, and the rest of the path is there all the same."""
    ball = keep_moving(
        way(0, 60),
        [(0, 100, still_camera(100))],
        {},
        [Touch(0, "serve", (4.0, 3.0))],
        flights=[],
        frames=100,
        fps=FPS,
    )
    assert set(range(61)) <= set(ball.positions)


def test_what_comes_after_a_cut_is_another_ball() -> None:
    """After the last touch the replay begins; no throw leads over to it."""
    before = way(10, 40)
    replay = dict.fromkeys(range(80, 90), (3.0, 2.0, 4.0))
    ball = keep_moving(
        {**before, **replay},
        [(0, 70, still_camera(70)), (70, 100, still_camera(100))],
        {},
        [Touch(10, "spike", (4.0, 3.0))],
        flights=[],
        frames=100,
        fps=FPS,
    )
    assert not any(70 <= frame < 80 for frame in ball.positions)
