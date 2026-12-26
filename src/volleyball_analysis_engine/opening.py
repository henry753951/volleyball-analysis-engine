"""Make sure that a rally opens with its serve.

The serve is the fastest and farthest touch, so its contact is the one that is missed most often in
the picture. The 3D ball still shows it: a ball that reaches the first touch from the other end of
the court was served there.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

COURT_M = 18.0
LOOK_BACK_SECONDS = 2.5
STEP_SECONDS = 0.1
SERVE_SPEED_MPS = 7.0
"""Along the court. A tossed or bounced ball is slower, every serve is faster."""
FAR_SIDE_M = 8.0
BEHIND_LINE_M = 3.5
INSIDE_LINE_M = 3.0
"""Where a serve is hit, from behind the end line to the landing side of a jump."""
END_ZONE_M = 1.5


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
