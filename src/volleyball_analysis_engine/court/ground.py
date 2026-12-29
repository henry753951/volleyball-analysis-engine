"""Where everybody stands on the court, and which side of the net is theirs."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import replace

import numpy as np
from numpy.typing import NDArray

from volleyball_analysis_engine.records import (
    COURT_MIDLINE_X,
    BallObservation,
    CourtFrame,
    CourtSide,
    PlayerObservation,
)

from .geometry import estimate_homography, project_normalized_frame_point

Homographies = Mapping[int, NDArray[np.float64]]
NET_MARGIN = 0.04
"""Share of the court length. Closer to the net a place tells no side."""
LEAST_SEEN = 5
LEAST_SHARE = 0.65


def court_homographies(courts: Mapping[int, CourtFrame]) -> dict[int, NDArray[np.float64]]:
    """Solve the way from the picture to the floor in every frame that shows enough of the court."""
    solved = {frame: estimate_homography(court) for frame, court in sorted(courts.items())}
    return {frame: homography for frame, homography in solved.items() if homography is not None}


def place_players(
    players: Mapping[int, tuple[PlayerObservation, ...]],
    homographies: Homographies,
    *,
    size: tuple[int, int],
    keep_known: bool,
) -> dict[int, tuple[PlayerObservation, ...]]:
    """Put everybody on the court by the feet; a place that is known already may stay."""

    def placed(player: PlayerObservation, homography: NDArray[np.float64]) -> PlayerObservation:
        if keep_known and player.court_pos is not None:
            return player
        place = project_normalized_frame_point(
            player.frame_foot_pos, homography, frame_width=size[0], frame_height=size[1]
        )
        return replace(player, court_pos=place)

    return {
        frame: tuple(placed(player, homographies[frame]) for player in people)
        if frame in homographies
        else people
        for frame, people in sorted(players.items())
    }


def ball_on_floor(
    ball: BallObservation,
    frame: int,
    homographies: Homographies,
    *,
    size: tuple[int, int],
) -> tuple[float, float] | None:
    """Project the ball onto the floor with the court of this frame or of the nearest one."""
    if not homographies:
        return None
    nearest = min(homographies, key=lambda candidate: abs(candidate - frame))
    return project_normalized_frame_point(
        ball.frame_pos, homographies[nearest], frame_width=size[0], frame_height=size[1]
    )


def _side(player: PlayerObservation) -> CourtSide:
    near_net = COURT_MIDLINE_X - NET_MARGIN, COURT_MIDLINE_X + NET_MARGIN
    if player.court_pos is None or near_net[0] <= player.court_pos[0] <= near_net[1]:
        return "unknown"
    return player.court_side


def court_sides(players: Mapping[int, tuple[PlayerObservation, ...]]) -> dict[int, CourtSide]:
    """Give every track the side it is mostly seen on, or none when that is not clear."""
    seen: dict[int, Counter[CourtSide]] = defaultdict(Counter)
    for people in players.values():
        for player in people:
            seen[player.track_id][_side(player)] += 1
    sides: dict[int, CourtSide] = {}
    for track, counts in seen.items():
        side: CourtSide = "left" if counts["left"] > counts["right"] else "right"
        usable = counts["left"] + counts["right"]
        clear = usable >= LEAST_SEEN and counts[side] / usable >= LEAST_SHARE
        sides[track] = side if clear else "unknown"
    return sides
