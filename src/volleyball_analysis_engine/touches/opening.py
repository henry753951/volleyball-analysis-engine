"""Make sure that a rally opens with its serve.

The serve is the fastest and farthest touch, so its contact is the one that is missed most often in
the picture. The 3D ball still shows it: a ball that reaches the first touch from the other end of
the court was served there.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from math import hypot, inf
from typing import Any, Protocol

from volleyball_monitoring_ai import AIJobRequest

from volleyball_analysis_engine.records import COURT_MIDLINE_X, PlayerObservation

from .events import ACTION_TAXONOMY, contact_event
from .hitter import HitAssociation
from .marks import TouchMark, touch_id

COURT_M, COURT_WIDTH_M = 18.0, 9.0
LOOK_BACK_SECONDS = 2.5
STEP_SECONDS = 0.1
SERVE_SPEED_MPS = 7.0
"""Along the court. A tossed or bounced ball is slower, every serve is faster."""
FAR_SIDE_M = 8.0
BEHIND_LINE_M = 3.5
INSIDE_LINE_M = 3.0
"""Where a serve is hit, from behind the end line to the landing side of a jump."""
END_ZONE_M = 1.5
BEHIND_LINE = 0.02
"""Share of the court length a player must stand behind the end line to be the server."""
SERVER_DISTANCE_M = 3.0
AT_TOUCH_SECONDS = 0.1


class BallPath(Protocol):
    """The ball in space: metres along the court, across it and above it."""

    @property
    def positions(self) -> Mapping[int, tuple[float, float, float]]:
        """Return the place in every frame that has one."""
        ...

    @property
    def fps(self) -> float:
        """Return the frames per second."""
        ...

    def near(self, frame: int, *, seconds: float) -> tuple[float, float, float] | None:
        """Return the place at a frame, or at the closest one within a short time."""
        ...


@dataclass(frozen=True, slots=True)
class MissedServe:
    """The ball came from the other end; ``frame`` is missing when its start was not seen."""

    frame: int | None


def ball_from_other_end(
    positions: Mapping[int, tuple[float, float, float]],
    *,
    touch_frame: int,
    touch_along: float,
    fps: float,
) -> MissedServe | None:
    """Look for a serve that flies to this touch, given as metres along the court."""
    to_far_end = touch_along > COURT_M / 2
    first = max(0, touch_frame - round(LOOK_BACK_SECONDS * fps))
    # Distance from the end line the serve would come from; it grows during the flight.
    gone = {
        frame: positions[frame][0] if to_far_end else COURT_M - positions[frame][0]
        for frame in range(first, touch_frame + 1)
        if frame in positions
    }
    before_net = [frame for frame, distance in gone.items() if distance < FAR_SIDE_M]
    if not before_net:
        return None
    step = max(2, round(STEP_SECONDS * fps))

    def speed(frame: int) -> float:
        ahead = [item for item in range(frame + 1, frame + step + 1) if item in gone]
        return (gone[ahead[-1]] - gone[frame]) * fps / (ahead[-1] - frame) if ahead else 0.0

    frame = before_net[-1]
    if speed(frame) <= SERVE_SPEED_MPS:
        return None
    while frame - 1 in gone and speed(frame - 1) > SERVE_SPEED_MPS:
        frame -= 1
    seen = -BEHIND_LINE_M < gone[frame] < INSIDE_LINE_M
    return MissedServe(frame if seen else None)


def is_at_end_line(along: float) -> bool:
    """Tell whether the ball is where only a server plays it."""
    return along < END_ZONE_M or along > COURT_M - END_ZONE_M


def complete_opening(
    job: AIJobRequest,
    events: list[dict[str, Any]],
    path: BallPath | None,
    players: Mapping[int, tuple[PlayerObservation, ...]],
) -> None:
    """Put a serve that nobody saw in the picture in front, and call no other touch so."""
    if not events or not events[0]["actors"] or "action" not in events[0]["actors"][0]:
        return
    first = events[0]
    action = first["actors"][0]["action"]
    touch = int(first["anchor_frame_index"])
    ball = None if path is None else path.near(touch, seconds=AT_TOUCH_SECONDS)
    if path is None or ball is None:
        if _served_from_behind(events):
            action["label"] = "serving"
        return
    missed = ball_from_other_end(
        path.positions, touch_frame=touch, touch_along=ball[0], fps=path.fps
    )
    if missed is None:
        if is_at_end_line(ball[0]):
            action["label"] = "serving"
        return
    if action["label"] in {"serving", "setting"}:
        action["label"] = "digging"
    if missed.frame is None:
        detection: dict[str, Any] = first["extensions"].get("detection") or {}
        first["extensions"]["detection"] = {**detection, "serve": "not_seen"}
        return
    events.insert(0, _serve_event(job, missed.frame, path, players))
    for index, event in enumerate(events):
        event["sequence_index"] = index


def _served_from_behind(events: list[dict[str, Any]]) -> bool:
    """Nobody but the server plays the ball behind the line and over the net."""
    if len(events) == 1 or not events[1]["actors"]:
        return False
    server, answer = (event["actors"][0]["court_pos"] for event in events[:2])
    if server is None or answer is None or -BEHIND_LINE < server["x"] < 1 + BEHIND_LINE:
        return False
    return (answer["x"] < COURT_MIDLINE_X) != (server["x"] < COURT_MIDLINE_X)


def _serve_event(
    job: AIJobRequest,
    frame: int,
    path: BallPath,
    players: Mapping[int, tuple[PlayerObservation, ...]],
) -> dict[str, Any]:
    along, across, _height = path.positions[frame]
    near = [
        (
            hypot(
                player.court_pos[0] * COURT_M - along,
                player.court_pos[1] * COURT_WIDTH_M - across,
            ),
            player,
        )
        for player in players.get(frame, ())
        if player.court_pos is not None
    ]
    distance, closest = min(near, key=lambda item: item[0], default=(inf, None))
    server = closest if distance <= SERVER_DISTANCE_M else None
    return contact_event(
        TouchMark(frame, touch_id(job, frame, "serve"), detection={"method": "ball_3d_serve"}),
        HitAssociation(None, server, frame, "serve_from_ball_3d", None),
        index=0,
        action={
            "label": "serving",
            **ACTION_TAXONOMY,
            "confidence": None,
            "attributes": {"source": "ball_3d"},
        },
        place=None,
        flags=["serve_from_ball_3d"],
    )
