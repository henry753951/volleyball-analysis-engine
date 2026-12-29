"""A rally opens with its serve, also when the picture missed the contact."""

from typing import Any

from tests.test_pipeline import job
from volleyball_analysis_engine.ball.mono import BallFlight
from volleyball_analysis_engine.records import PlayerObservation
from volleyball_analysis_engine.touches.opening import (
    MissedServe,
    ball_from_other_end,
    complete_opening,
    is_at_end_line,
)

FPS = 30.0


def _served(first: int, serve: int, touch: int) -> dict[int, tuple[float, float, float]]:
    """Toss at the left end line, then a serve that is received at 13 metres."""
    path: dict[int, tuple[float, float, float]] = {}
    for frame in range(first, touch + 1):
        along = -0.5 if frame <= serve else -0.5 + 13.5 * (frame - serve) / (touch - serve)
        path[frame] = (along, 4.5, 3.0)
    return path


def test_the_serve_is_where_the_ball_starts_to_fly() -> None:
    """The toss is slow; the serve begins at the end line."""
    found = ball_from_other_end(_served(60, 100, 130), touch_frame=130, touch_along=13.0, fps=FPS)
    assert found is not None
    assert found.frame is not None
    assert abs(found.frame - 100) <= 2


def test_a_serve_seen_too_late_is_only_reported() -> None:
    """The ball is first seen in full flight over the court."""
    path = {frame: at for frame, at in _served(60, 100, 130).items() if frame >= 112}
    assert ball_from_other_end(path, touch_frame=130, touch_along=13.0, fps=FPS) == MissedServe(
        None
    )


def test_a_toss_is_not_a_missed_serve() -> None:
    """The server's own ball never comes from the other end."""
    path = {frame: (18.4, 4.5, 2.0 + (frame - 60) / 20) for frame in range(60, 101)}
    assert ball_from_other_end(path, touch_frame=100, touch_along=18.4, fps=FPS) is None
    assert is_at_end_line(18.4)
    assert not is_at_end_line(13.0)


def _event(frame: int, label: str, along: float) -> dict[str, Any]:
    return {
        "anchor_frame_index": str(frame),
        "sequence_index": 0,
        "actors": [{"court_pos": {"x": along, "y": 0.5}, "action": {"label": label}}],
        "extensions": {"detection": {"method": "touch_sequence_v1"}},
    }


def test_a_serve_that_only_the_3d_ball_shows_comes_first() -> None:
    path = _served(60, 100, 130)
    server, other = (
        PlayerObservation(0, track, track, (0.1, 0.2, 0.2, 0.6), (0.15, 0.6), (along, 0.5))
        for track, along in ((4, -0.05), (5, 0.4))
    )
    events = [_event(130, "setting", 0.72)]
    complete_opening(job(), events, BallFlight(path, FPS), dict.fromkeys(path, (other, server)))

    assert [event["actors"][0]["action"]["label"] for event in events] == ["serving", "digging"]
    assert [event["sequence_index"] for event in events] == [0, 1]
    assert events[0]["actors"][0]["track_id"] == 4
    assert events[0]["quality_flags"] == ["serve_from_ball_3d"]


def test_a_serve_from_outside_the_picture_is_told_at_the_reception() -> None:
    path = {frame: at for frame, at in _served(60, 100, 130).items() if frame >= 112}
    events = [_event(130, "digging", 0.72)]
    complete_opening(job(), events, BallFlight(path, FPS), {})

    assert len(events) == 1
    assert events[0]["extensions"]["detection"]["serve"] == "not_seen"


def test_without_a_3d_ball_only_a_player_behind_the_line_serves() -> None:
    behind = [_event(10, "digging", 1.05), _event(60, "digging", 0.3)]
    inside = [_event(10, "digging", 0.9), _event(60, "digging", 0.3)]
    for events in (behind, inside):
        complete_opening(job(), events, None, {})

    assert behind[0]["actors"][0]["action"]["label"] == "serving"
    assert inside[0]["actors"][0]["action"]["label"] == "digging"
