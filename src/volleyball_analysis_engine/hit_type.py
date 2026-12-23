"""Correct the hit type of a contact with what the ball does next.

The perception model reads the hitter's body and has no service class. The ball adds two facts it
cannot see in one frame: an attack leaves fast and flat or downwards, and every other touch sends
the ball up. Speeds are image speeds scaled by the hitter's height, so they are lower bounds.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import hypot

import numpy as np

from .records import BallObservation, PlayerObservation

PLAYER_HEIGHT_M = 1.85
VELOCITY_WINDOW_SECONDS = (0.03, 0.17)
MINIMUM_SAMPLES = 4
ATTACK_SPEED = 11.0
ATTACK_MAXIMUM_RISE = 0.35
"""Upward share of the speed above which a fast ball is a hard dig, not an attack."""
ATTACK_REACH = 0.35
"""Lowest contact of an attack, as a fraction of the hitter's box below its top."""
OVERHEAD_REACH = 0.02
SET_INCOMING_SPEED = 8.0


@dataclass(frozen=True, slots=True)
class BallMotion:
    """Ball motion around one contact in approximate metres per second; positive y is down."""

    incoming: tuple[float, float] | None
    outgoing: tuple[float, float] | None
    reach: float


def measure_ball_motion(
    balls: dict[int, BallObservation],
    player: PlayerObservation,
    *,
    anchor_frame: int,
    contact_ball: BallObservation,
    fps: float,
    aspect_ratio: float,
) -> BallMotion | None:
    """Measure velocities on both sides of a contact relative to the hitter's size."""
    top, bottom = player.frame_bbox[1], player.frame_bbox[3]
    height = bottom - top
    if height <= 0:
        return None
    near, far = (max(1, round(seconds * fps)) for seconds in VELOCITY_WINDOW_SECONDS)

    def velocity(first: int, last: int) -> tuple[float, float] | None:
        frames = [frame for frame in range(first, last + 1) if frame in balls]
        if len(frames) < min(MINIMUM_SAMPLES, far - near):
            return None
        times = np.asarray(frames, dtype=np.float64) / fps
        points = np.asarray([balls[frame].frame_pos for frame in frames], dtype=np.float64)
        centred = times - times.mean()
        slope = centred @ (points * [aspect_ratio, 1.0]) / (centred @ centred)
        scaled = slope / height * PLAYER_HEIGHT_M
        return float(scaled[0]), float(scaled[1])

    return BallMotion(
        incoming=velocity(anchor_frame - far, anchor_frame - near),
        outgoing=velocity(anchor_frame + near, anchor_frame + far),
        reach=(contact_ball.frame_pos[1] - top) / height,
    )


def refine_hit_type(label: str, motion: BallMotion | None, *, receives_serve: bool) -> str:
    """Return the hit type supported by both the body and the ball."""
    if motion is None or motion.outgoing is None:
        return label
    speed = hypot(*motion.outgoing)
    rise = -motion.outgoing[1]
    if (
        label != "blocking"
        and speed >= ATTACK_SPEED
        and rise <= ATTACK_MAXIMUM_RISE * speed
        and motion.reach <= ATTACK_REACH
    ):
        return "spiking"
    if receives_serve:
        # The first touch after the serve is a reception, also when it is played overhead.
        return "digging" if label == "setting" else label
    # An overhead touch that sends a slow ball up again is a set.
    if (
        label == "digging"
        and rise > 0
        and motion.reach <= OVERHEAD_REACH
        and motion.incoming is not None
        and hypot(*motion.incoming) <= SET_INCOMING_SPEED
    ):
        return "setting"
    return label
