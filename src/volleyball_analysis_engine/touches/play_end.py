"""Tell when a rally is over, because the film goes on.

After the point somebody catches the ball, kicks it away or throws it to the next server. Such a
touch looks like any other, but it changes how the rally ended, who had how many touches and where
the ball came down. The two teams show the moment: from playing they change to cheering and walking.
"""

from __future__ import annotations

from collections.abc import Mapping

from volleyball_analysis_engine.records import GroupActivityObservation

AFTER = "winpoint"
"""How the perception model calls a team while no ball is in play any more."""
UNSURE = 0.7
LAST_TOUCH_SECONDS = 0.6
"""The teams may know it before the last hands reach the ball. With this 733 of 734 touches that
people marked in 124 rallies stayed."""


def play_ends(activities: Mapping[int, GroupActivityObservation], fps: float) -> int | None:
    """Return the last frame that can hold a touch, or None when play goes on to the end.

    One picture says little. The moment is the one that parts all of them best: playing before it,
    cheering after it.
    """
    best, total = 0.0, 0.0
    over: int | None = None
    for frame in sorted(activities, reverse=True):
        seen = activities[frame]
        weight = UNSURE if seen.confidence is None else seen.confidence
        total += weight if seen.label.endswith(AFTER) else -weight
        if total > best:
            best, over = total, frame
    return None if over is None else over + round(LAST_TOUCH_SECONDS * fps)
