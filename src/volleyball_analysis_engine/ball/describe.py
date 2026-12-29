"""Tell of every touch what the 3D ball shows: its place and height, and how fast it leaves."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from volleyball_analysis_engine.records import BallObservation

from .correction import CorrectedBall
from .launch_speed import Place, launch_speed

LENGTH_M, WIDTH_M = 18, 9
# Where a serve or an attack is hit, and how well the floor under the players tells it.
HAND_HEIGHT_M = 2.75
HITTER_SIGMA = (0.6, 0.6, 0.35)
RECEIVER_SIGMA = (1.0, 1.0, 0.7)
DIG_HEIGHT_M, TOUCH_HEIGHT_M = 0.9, 2.0


def played_at(event: Mapping[str, Any]) -> tuple[str | None, tuple[float, float] | None]:
    """Return what a touch was and where on the court the player stood (along, across)."""
    if not event["actors"]:
        return None, None
    actor = event["actors"][0]
    action, place = actor.get("action"), actor.get("court_pos")
    return (
        None if action is None else str(action["label"]),
        None if place is None else (place["x"], place["y"]),
    )


def describe_by_ball(events: Sequence[dict[str, Any]], corrected: CorrectedBall) -> None:
    """Add to every touch what the 3D ball shows there."""
    for event in events:
        _add_place(event, corrected)
    if events:
        _add_landing(events[-1], corrected)
    for index, event in enumerate(events):
        following = events[index + 1] if index + 1 < len(events) else None
        if played_at(event)[0] in {"serving", "spiking"}:
            _add_launch(event, following, corrected)


def ball_to_show(
    balls: Mapping[int, BallObservation],
    corrected: CorrectedBall,
    events: Sequence[Mapping[str, Any]],
    *,
    size: tuple[int, int],
) -> dict[int, BallObservation]:
    """Show the ball also where nobody saw it, by its way in space.

    Such a place has the confidence 0: it is drawn, but it is no observation. What rolls through
    the picture after the ball is dead may be any ball, so there the way in space counts alone.
    """
    dead = corrected.lands_after(_frame(events[-1])) if events else None
    kept = {frame: ball for frame, ball in balls.items() if dead is None or frame <= dead}
    for frame, (x, y) in corrected.unseen_in_picture(after=dead).items():
        across, down = x / size[0], y / size[1]
        if frame not in kept and 0 <= across <= 1 and 0 <= down <= 1:
            kept[frame] = BallObservation(frame, (across, down), confidence=0.0)
    return dict(sorted(kept.items()))


def _frame(event: Mapping[str, Any]) -> int:
    return int(event["anchor_frame_index"])


def _ball_3d(event: Mapping[str, Any]) -> dict[str, Any] | None:
    detection: dict[str, Any] = event["extensions"].get("detection") or {}
    return detection.get("ball_3d")


def _on_court(along: float, across: float) -> dict[str, float]:
    return {"x": round(along / LENGTH_M, 4), "y": round(across / WIDTH_M, 4)}


def _add_place(event: dict[str, Any], corrected: CorrectedBall) -> None:
    flight, frame = corrected.flight, _frame(event)
    position = flight.near(frame)
    if position is None:
        return
    along, across, height = position
    speed = flight.speed_after(frame)
    event["extensions"]["detection"] = {
        **(event["extensions"].get("detection") or {}),
        "ball_3d": {
            "court_pos": _on_court(along, across),
            "height_m": round(max(height, 0.0), 2),
            "speed_after_mps": None if speed is None else round(speed, 1),
            "model": flight.metadata.get("model"),
        },
    }
    places = event["representative_court_positions"]
    if not places or places[0]["basis"] == "terminal_projection":
        # Projecting a flying ball onto the floor puts it far behind its real place.
        event["representative_court_positions"] = [
            {
                "track_id": None,
                "basis": "provider_defined",
                "court_pos": {"x": along / LENGTH_M, "y": across / WIDTH_M},
                "confidence": 0.8,
            }
        ]


def _add_landing(last: Mapping[str, Any], corrected: CorrectedBall) -> None:
    described, touched = _ball_3d(last), _frame(last)
    floor = corrected.lands_after(touched)
    if floor is None or described is None:
        return
    along, across, _ = corrected.flight.positions[floor]
    described["lands"] = {
        "after_s": round((floor - touched) / corrected.flight.fps, 2),
        "court_pos": _on_court(along, across),
        # The picture shows it jump up there; a place that was worked out decides nothing.
        "seen": floor == corrected.bounce,
        "calculated": floor in corrected.calculated,
    }


def _add_launch(
    event: Mapping[str, Any], following: Mapping[str, Any] | None, corrected: CorrectedBall
) -> None:
    """Measure a serve or an attack on the film: the smooth 3D path is too slow for them."""
    flight, frame = corrected.flight, _frame(event)
    label, place = played_at(event)
    described, shot = _ball_3d(event), flight.camera_at(frame)
    if described is None or place is None or shot is None:
        return
    _, shot_end, camera = shot
    hand = (place[1] * WIDTH_M, place[0] * LENGTH_M, HAND_HEIGHT_M)
    touched = None if following is None else _frame(following)
    stop = shot_end - 1 if touched is None else min(shot_end, touched) - 1
    end = None if following is None else _next_place(following, shot_end)
    launch = launch_speed(
        camera,
        corrected.balls,
        frame,
        fps=flight.fps,
        start=Place(hand, HITTER_SIGMA),
        end=end,
        until=stop,
        clock=corrected.clock,
    )
    way = None
    if end is not None and end[0] > frame:
        metres = float(np.linalg.norm(np.subtract(end[1].point, hand)))
        way = metres, (end[0] - frame) / flight.fps
    before = None if touched is None else stop + 1
    speed = corrected.speed(frame, launch and launch.speed_mps, way, before=before)
    described["speed_method"] = "sight_lines_v1"
    if speed is not None:
        described["speed_after_mps"] = round(speed, 1)
        # Drawn from the path that is shown, so the measured stretch lies on it.
        described["speed_path"] = [
            [round(after, 3), *(round(value, 2) for value in place_m)]
            for after, *place_m in corrected.path(frame, before)
        ]
    elif label == "spiking":
        # Too short before the block: no figure is better than the smoothed one.
        described["speed_after_mps"] = None


def _next_place(following: Mapping[str, Any], shot_end: int) -> tuple[int, Place] | None:
    """Tell when and where the next player had the ball; a block is too close to say anything."""
    touched = _frame(following)
    label, place = played_at(following)
    if place is None or touched >= shot_end or label == "blocking":
        return None
    height = DIG_HEIGHT_M if label == "digging" else TOUCH_HEIGHT_M
    return touched, Place((place[1] * WIDTH_M, place[0] * LENGTH_M, height), RECEIVER_SIGMA)
