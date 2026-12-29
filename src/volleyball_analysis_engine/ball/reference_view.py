"""See every picture of a shot with one camera that stands still, however the real one turned."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from volleyball_analysis_engine.court.shot_camera import ShotCamera
    from volleyball_analysis_engine.records import BallObservation

Array = NDArray[np.float64]
Image = NDArray[np.uint8]
PATCH = 640
"""Side of the piece around the ball that is drawn."""
SAME_MOMENT = 1e-6


def _turn(shot: ShotCamera, frame: int, reference: Any) -> Array:  # noqa: ANN401
    """Bring the picture of a frame into the view of the reference camera."""
    intrinsic, rotation = shot.at(frame)
    turned = reference.K @ reference.R @ rotation.T @ np.linalg.inv(intrinsic)
    return np.asarray(turned / turned[2, 2], np.float64)


def _place(
    ball: BallObservation,
    frame: int,
    shot: ShotCamera,
    reference: Any,  # noqa: ANN401
    *,
    size: tuple[int, int],
) -> Array:
    """Where the ball of a frame lies in the reference picture."""
    seen = np.asarray([ball.frame_pos[0] * size[0], ball.frame_pos[1] * size[1], 1.0])
    moved = _turn(shot, frame, reference) @ seen
    return np.asarray(moved[:2] / moved[2], np.float64)


def place_at(
    moment: float,
    balls: Mapping[int, BallObservation],
    shot: ShotCamera,
    reference: Any,  # noqa: ANN401
    *,
    size: tuple[int, int],
) -> Array | None:
    """Where the ball is at a moment, which may lie between two frames."""
    before = math.floor(moment + SAME_MOMENT)
    share = max(0.0, moment - before)
    first = balls.get(before)
    if share <= SAME_MOMENT:
        return None if first is None else _place(first, before, shot, reference, size=size)
    second = balls.get(before + 1)
    if first is None or second is None:
        return None
    start = _place(first, before, shot, reference, size=size)
    end = _place(second, before + 1, shot, reference, size=size)
    return (1 - share) * start + share * end


def redraw(
    image: Image,
    previous: Image | None,
    ball: BallObservation,
    *,
    frame: int,
    shot: ShotCamera,
    reference: Any,  # noqa: ANN401
) -> tuple[Image, Image | None, Array]:
    """Return the picture around the ball, now and before, and the ball in it."""
    place = _place(ball, frame, shot, reference, size=(image.shape[1], image.shape[0]))
    corner = np.round(place) - PATCH / 2
    window = np.asarray([[1, 0, -corner[0]], [0, 1, -corner[1]], [0, 0, 1]], np.float64)

    def draw(source: Image, index: int) -> Image:
        turned = window @ _turn(shot, index, reference)
        return np.asarray(cv2.warpPerspective(source, turned, (PATCH, PATCH)), np.uint8)

    before = None if previous is None else draw(previous, frame - 1)
    return draw(image, frame), before, place - corner
