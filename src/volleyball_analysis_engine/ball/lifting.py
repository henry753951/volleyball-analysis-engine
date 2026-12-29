"""Add the third dimension to the ball of a rally.

Nothing here may cost the analysis: a rally without a 3D ball is better than none.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from volleyball_analysis_engine.perception.result import InferenceResult

from .correction import CorrectedBall, correct_ball
from .describe import played_at
from .mono import BallFlight, Hit, MonoBall

LOGGER = logging.getLogger(__name__)
ATTEMPTS = 2
"""Lifting mostly fails when the graphics card is short of memory for a moment."""


def lift_ball(
    mono: MonoBall, clip_path: Path, seen: InferenceResult, hits: Sequence[Hit]
) -> BallFlight | None:
    """Lift the ball off the picture, and try it once more when it fails."""
    for attempt in range(ATTEMPTS):
        try:
            return mono.lift(clip_path, seen, hits)
        except Exception:
            LOGGER.exception("ball lifting failed (attempt %d of %d)", attempt + 1, ATTEMPTS)
            mono.release_memory()
    return None


def bring_together(
    flight: BallFlight, seen: InferenceResult, events: Sequence[Mapping[str, Any]]
) -> CorrectedBall:
    """Let the 3D ball meet the ball in the pictures; uncorrected is better than none."""
    try:
        return correct_ball(
            flight,
            seen.balls,
            [(int(event["anchor_frame_index"]), *played_at(event)) for event in events],
            frames=seen.frame_count,
            size=(seen.frame_width, seen.frame_height),
        )
    except Exception:
        LOGGER.exception("the 3D ball could not be corrected")
        return CorrectedBall(flight, (), np.arange(seen.frame_count + 2) / flight.fps, {})
