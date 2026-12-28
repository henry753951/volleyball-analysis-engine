"""Correct the hit type of a contact with what the ball does next.

The perception model reads the hitter's body and has no service class. The ball adds two facts it
cannot see in one frame: an attack leaves fast and flat or downwards, and every other touch sends
the ball up. Speeds are image speeds scaled by the hitter's height, so they are lower bounds.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import hypot

import numpy as np

from .records import BallObservation, CourtSide, PlayerObservation

PLAYER_HEIGHT_M = 1.85
VELOCITY_WINDOW_SECONDS = (0.03, 0.17)
MINIMUM_SAMPLES = 4
ATTACK_SPEED = 11.0
ATTACK_MAXIMUM_RISE = 0.35
"""Upward share of the speed above which a fast ball is a hard dig, not an attack."""
ATTACK_REACH = 0.35
"""Lowest contact of an attack, as a fraction of the hitter's box below its top."""
OVERHEAD_REACH = 0.02
THIRD_TOUCH_REACH = 0.05
THIRD_TOUCH_MAXIMUM_RISE = 3.0
"""After a set, an overhead touch that does not send the ball up is an attack, even if blocked."""
SET_INCOMING_SPEED = 8.0
FINGER_DISTANCE = 0.13
"""A set ball lies on the fingers; a bumped ball is on the forearm, farther from the hand."""
FINGER_REACH = 0.15
OUT_OF_REACH = 0.4
SLOWEST_TOUCH_SPEED = 5.5
"""A ball beyond everybody's hands that comes off slower than this hit the floor or the net."""
RECEPTION_SECONDS = 2.0
LONGEST_FLIGHT_SECONDS = 4.0
"""No ball in play stays in the air longer; what happens before such a gap precedes the serve."""
LONGEST_TOSS_SECONDS = 2.0
END_LINE_MARGIN = 0.15
"""Share of the court length; a jump server takes off behind the line and lands inside."""
SERVICE_REACH = 0.15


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


def first_touch_in_play(touches: Sequence[tuple[float, int]]) -> int:
    """Index of the first of these (second, player) touches that belongs to the rally.

    Before it the server bounces and tosses the ball. No ball in play flies as long as the pause
    after bouncing it, and nobody may play it twice in a row, so a first touch by the same player
    is the toss.
    """
    start = 0
    while start + 1 < len(touches):
        (first, tosser), (second, hitter) = touches[start], touches[start + 1]
        tossed = tosser == hitter and second - first <= LONGEST_TOSS_SECONDS
        if not tossed and second - first <= LONGEST_FLIGHT_SECONDS:
            break
        start += 1
    return start


def is_touch(motion: BallMotion | None, hand_distance: float | None) -> bool:
    """Tell a touch from a ball that bounced off the floor or the net near somebody."""
    if motion is None or motion.outgoing is None or hand_distance is None:
        return True
    return hand_distance <= OUT_OF_REACH or hypot(*motion.outgoing) >= SLOWEST_TOUCH_SPEED


def is_serve(motion: BallMotion | None, court_x: float | None) -> bool:
    """Tell whether the first touch of a rally is the serve.

    The model has no service class and calls serves anything. A serve is played overhead near the
    end line; receivers stand deeper in the court or play the ball low.
    """
    near_end_line = court_x is None or not END_LINE_MARGIN < court_x < 1.0 - END_LINE_MARGIN
    return near_end_line and (motion is None or motion.reach <= SERVICE_REACH)


def next_side(side: CourtSide, label: str) -> CourtSide:
    """Side of the net that plays the ball after this touch, unless something unusual happens."""
    if side == "unknown" or label not in {"serving", "digging", "setting", "spiking"}:
        return "unknown"
    if label in {"digging", "setting"}:
        return side
    return "right" if side == "left" else "left"


def likely_touch(previous: str | None, *, same_side: bool) -> str:
    """Name a touch of somebody who only seems to walk or stand by its place in the rally."""
    if previous == "setting" and same_side:
        return "spiking"
    if previous == "digging" and same_side:
        return "setting"
    return "digging"


def refine_hit_type(
    label: str,
    motion: BallMotion | None,
    *,
    receives_serve: bool,
    follows_set: bool = False,
    hand_distance: float | None = None,
) -> str:
    """Return the hit type supported by both the body and the ball."""
    if receives_serve:
        # A serve may be neither blocked nor attacked, and the first touch after it is a reception,
        # also when it is played overhead.
        return "digging"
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
    if (
        follows_set
        and label != "blocking"
        and motion.reach <= THIRD_TOUCH_REACH
        and rise <= THIRD_TOUCH_MAXIMUM_RISE
    ):
        return "spiking"
    # An overhead touch that sends a slow ball up again is a set.
    on_fingers = hand_distance is not None and hand_distance <= FINGER_DISTANCE
    if (
        label == "digging"
        and rise > 0
        and motion.reach <= (FINGER_REACH if on_fingers else OVERHEAD_REACH)
        and motion.incoming is not None
        and hypot(*motion.incoming) <= SET_INCOMING_SPEED
    ):
        return "setting"
    return label


def no_attack(label: str, motion: BallMotion | None, *, previous: str | None) -> str:
    """Name a touch that the whole rally says is no attack, although it looks like one."""
    if label == "blocking" and previous in {"spiking", "blocking"}:
        return label
    if label not in {"spiking", "blocking"}:
        return label
    overhead = motion is not None and motion.reach <= FINGER_REACH
    return "setting" if overhead and previous != "serving" else "digging"
