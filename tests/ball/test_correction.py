"""A made-up match ball: the correction has to find its way back to it."""

from __future__ import annotations

import numpy as np
import pytest
from numpy.typing import NDArray

from volleyball_analysis_engine.ball.correction import CorrectedBall, correct_ball
from volleyball_analysis_engine.ball.film_clock import FilmClock, repeated_pictures
from volleyball_analysis_engine.ball.flight_fit import Flight, flight_places
from volleyball_analysis_engine.ball.match_ball import match_ball
from volleyball_analysis_engine.ball.mono import BallFlight
from volleyball_analysis_engine.court.shot_camera import ShotCamera
from volleyball_analysis_engine.records import BallObservation

FPS, WIDTH, HEIGHT = 60.0, 1920, 1080
Array = NDArray[np.float64]


def _camera(frames: int) -> ShotCamera:
    """Stand beside the court like the main camera of a match."""
    center = np.asarray([30.0, 9.0, 6.5])
    ahead = np.asarray([4.5, 9.0, 1.5]) - center
    ahead /= np.linalg.norm(ahead)
    right = np.cross(ahead, np.asarray([0.0, 0.0, 1.0]))
    right /= np.linalg.norm(right)
    rotation = np.stack([right, np.cross(ahead, right), ahead])
    return ShotCamera(
        center=center,
        frames=np.arange(frames),
        focal=np.full(frames, 2300.0),
        rotation=np.repeat(rotation[None], frames, axis=0),
        principal=np.asarray([WIDTH / 2, HEIGHT / 2]),
        error_px=1.0,
    )


def _picture(camera: ShotCamera, place: Array) -> tuple[float, float]:
    intrinsic, rotation = camera.at(0)
    seen = intrinsic @ rotation @ (place - camera.center)
    return float(seen[0] / seen[2]), float(seen[1] / seen[2])


def _rally(times: Array) -> Array:
    """Make a set of one second, then an attack of 25 metres per second."""
    still = np.zeros(3)
    hand = np.asarray([3.0, 7.0, 2.2])
    lift = np.asarray([3.0, 1.0, 5.6])
    first = flight_places(hand, lift, still, np.linspace(0, 1, 61))
    out = np.asarray([2.0, 24.0, -6.0])
    second = flight_places(first[-1], out, still, np.linspace(0, 0.4, 41))
    way = np.concatenate([first, second[1:]])
    at = np.concatenate([np.linspace(0, 1, 61), 1 + np.linspace(0, 0.4, 41)[1:]])
    return np.column_stack([np.interp(times, at, way[:, axis]) for axis in range(3)])


def _seen(camera: ShotCamera, places: Array) -> dict[int, BallObservation]:
    noise = np.random.default_rng(1).normal(0, 1.5, (len(places), 2))
    found: dict[int, BallObservation] = {}
    for frame, (place, (x, y)) in enumerate(zip(places, noise.tolist(), strict=True)):
        at = _picture(camera, place)
        found[frame] = BallObservation(frame, ((at[0] + x) / WIDTH, (at[1] + y) / HEIGHT), 0.95)
    return found


def test_a_hidden_and_lagging_ball_is_put_right() -> None:
    frames = 84
    times = np.arange(frames) / FPS
    truth, camera = _rally(times), _camera(frames)
    balls = _seen(camera, truth)
    for frame in (*range(30, 40), *range(66, 69)):
        del balls[frame]
    # A ball beside the court is not the match ball.
    for frame in (44, 45, 46):
        balls[frame] = BallObservation(frame, (0.05, 0.8), 0.9)
    lagging = {
        frame: (float(place[1]), float(place[0]) + 0.3, float(place[2]))
        for frame, place in enumerate(_rally(np.maximum(0, times - np.where(times > 1, 0.05, 0))))
        if frame < 72
    }
    corrected = correct_ball(
        BallFlight(lagging, FPS, cameras=((0, frames, camera),)),
        balls,
        [(1, "setting", (7 / 18, 3 / 9)), (61, "spiking", (10.6 / 18, 5.6 / 9))],
        frames=frames,
        size=(WIDTH, HEIGHT),
    )
    found = corrected.flight.positions
    assert set(range(2, frames)) <= set(found)
    for frame in range(2, frames):
        along, across, height = found[frame]
        assert along == pytest.approx(truth[frame][1], abs=0.35)
        assert height == pytest.approx(truth[frame][2], abs=0.2)
        assert across == pytest.approx(truth[frame][0], abs=0.8)
    speed = corrected.speed(60, None, (10.0, 0.42))
    assert speed is not None
    assert speed == pytest.approx(float(np.linalg.norm([2, 24, -6])), rel=0.12)
    assert corrected.path(60)
    # What contradicts the film is not mixed in.
    assert corrected.speed(60, 9.0, None) == pytest.approx(9.0)


def test_repeated_pictures_get_their_true_time() -> None:
    """Every sixth picture is shown twice, and one or two are left out before it."""
    shown, now = [0], 0
    left_out = iter([1, 2, 0, 1, 1, 2, 0, 1, 1, 1, 2, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1])
    for frame in range(1, 120):
        if frame % 6 == 5:
            pass
        elif frame % 6 == 4:
            now += 1 + next(left_out)
        else:
            now += 1
        shown.append(now)
    balls = {frame: (100 + 25.0 * at % 9000, 300.0) for frame, at in enumerate(shown)}
    assert repeated_pictures(balls, size=WIDTH) == (6, 5)
    clock = FilmClock.read(balls, frames=120, fps=FPS, size=WIDTH)
    steps = np.diff(clock.times) * FPS
    assert np.allclose(steps[8:100], np.diff(shown)[8:100], atol=0.01)


def test_an_even_film_keeps_its_time() -> None:
    balls = {frame: (10.0 * frame, 300.0) for frame in range(100)}
    clock = FilmClock.read(balls, frames=100, fps=FPS, size=WIDTH)
    assert np.allclose(clock.times, np.arange(100) / FPS)
    assert clock.corrected({3: 1.0}) is clock


def test_only_the_ball_that_never_has_to_jump_is_kept() -> None:
    balls = {frame: (400.0 + 10 * frame, 300.0) for frame in range(30)}
    other = dict.fromkeys(range(12, 16), (1800.0, 900.0))
    late = dict.fromkeys(range(33, 38), (60.0, 900.0))
    kept = match_ball({**balls, **other, **late}, size=WIDTH)
    assert set(kept) == set(range(30)) - set(range(12, 16))
    assert match_ball({}, size=WIDTH) == {}
    # Pictures were left out while the ball was hit: it is far away in the next one, and still it.
    held = dict.fromkeys(range(30), (420.0, 505.0))
    flown = {frame: (720.0 + 20 * (frame - 30), 480.0) for frame in range(30, 60)}
    assert set(match_ball({**held, **flown}, size=WIDTH)) == set(range(60))
    # After a cut of the film the ball may be anywhere.
    cut = dict.fromkeys(range(30, 50), (1700.0, 800.0))
    assert set(match_ball({**balls, **cut}, size=WIDTH, cuts=[30])) == set(range(50))


def test_the_picture_decides_where_the_ball_lands() -> None:
    """Mono has it two metres too near and inside; the ball jumps up just beyond the side line."""
    frames, camera = 110, _camera(110)
    times = np.arange(frames) / FPS
    still = np.zeros(3)
    hand, hit = np.asarray([8.6, 10.2, 2.9]), 30
    down = np.linspace(0, 1, 201)
    fall = flight_places(hand, np.asarray([1.2, -20.0, -3.0]), still, down)
    lands = int(np.argmax(fall[:, 2] < 0.105))
    floor, moment = fall[lands], float(down[lands])
    rise = flight_places(floor, np.asarray([0.9, -15.0, 4.5]), still, np.linspace(0, 1.5, 301))
    after, _up = times - hit / FPS, np.linspace(0, 1.5, 301)
    truth = np.where(
        (after < moment)[:, None],
        np.column_stack([np.interp(after, down, fall[:, axis]) for axis in range(3)]),
        np.column_stack(
            [
                np.interp(after - moment, np.linspace(0, 1.5, 301), rise[:, axis])
                for axis in range(3)
            ]
        ),
    )
    truth[:hit] = hand
    toward = camera.center - truth
    toward /= np.linalg.norm(toward, axis=1)[:, None]
    mono = truth - toward * 2.0
    flight = BallFlight(
        {f: (float(y), float(x), float(max(z, 0.0))) for f, (x, y, z) in enumerate(mono)},
        FPS,
        cameras=((0, frames, camera),),
    )
    hitter = (float(hand[1]) / 18, float(hand[0]) / 9)
    ball = correct_ball(
        flight,
        _seen(camera, truth),
        [(hit, "spiking", hitter)],
        frames=frames,
        size=(WIDTH, HEIGHT),
    )
    landed = ball.lands_after(hit)
    assert landed is not None
    assert landed == pytest.approx(hit + moment * FPS, abs=2)
    along, across, height = ball.flight.positions[landed]
    assert (along, across) == pytest.approx((floor[1], floor[0]), abs=0.3)
    assert height == pytest.approx(0.105, abs=0.01)
    # The stretch whose speed is shown lies on the way that is drawn.
    for since, *place in ball.path(hit):
        assert tuple(place) == ball.flight.positions[hit + round(since * FPS)]


def test_the_speed_of_a_block_is_not_that_of_the_attack() -> None:
    """The rebound begins three frames after the attack and is the only flight that is known."""
    places = dict.fromkeys(range(140), (9.0, 4.0, 2.5))
    rebound = Flight(
        103,
        130,
        speed=np.asarray([0.0, 20.0, 0.0]),
        rms_px=1.0,
        share=1.0,
        seen=tuple(range(103, 131)),
        fits=tuple(range(103, 131)),
        possible=True,
    )
    ball = CorrectedBall(BallFlight(places, FPS), (rebound,), np.arange(140) / FPS, {})
    assert ball.leaving(100) is rebound
    assert ball.leaving(100, before=103) is None
    assert ball.speed(100, None, None, before=103) is None
    assert ball.path(100, before=103)[-1][0] == pytest.approx(3 / FPS)


def test_a_landing_that_nobody_saw_is_called_calculated() -> None:
    """The flight is drawn on to the floor, but no picture shows the ball there."""
    frames = 120
    camera = _camera(frames)
    times = np.arange(frames) / FPS
    start, speed = np.asarray([3.0, 5.0, 3.0]), np.asarray([1.0, 14.0, 0.0])
    fall = flight_places(start, speed, np.zeros(3), times)
    lands = int(np.argmax(fall[:, 2] < 0.1))
    sightings = {f: ball for f, ball in _seen(camera, fall).items() if f < lands - 12}
    raw = {f: (float(y), float(x), float(z)) for f, (x, y, z) in enumerate(fall[: lands - 12])}
    ball = correct_ball(
        BallFlight(raw, FPS, cameras=((0, frames, camera),)),
        sightings,
        [(0, "spiking", (5.0 / 18, 3.0 / 9))],
        frames=frames,
        size=(WIDTH, HEIGHT),
    )
    floor = ball.lands_after(0)
    assert floor is not None
    assert abs(floor - lands) <= 2
    assert ball.bounce is None
    assert floor in ball.calculated
    assert 5 not in ball.calculated
