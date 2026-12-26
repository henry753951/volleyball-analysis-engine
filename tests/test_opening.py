"""A rally opens with its serve, also when the picture missed the contact."""

from volleyball_analysis_engine.opening import MissedServe, ball_from_other_end, is_at_end_line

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
