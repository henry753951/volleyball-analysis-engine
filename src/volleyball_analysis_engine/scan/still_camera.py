"""Keep the court in view while the camera stands still.

On a floor with the lines of several sports the perception model finds a court in one picture of
four. A camera that does not move sees the same court in all of them.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import groupby
from typing import Any, cast

import cv2
import numpy as np
from numpy.typing import NDArray

from volleyball_analysis_engine.court.fixed_court import CourtMatch, project
from volleyball_analysis_engine.perception.provider import LANDMARKS, court_matrix

from .rally_signs import on_marked_court

Row = Mapping[str, Any]
Matrix = NDArray[np.float64]
SEEN = "seen"
LEAST_LOOKS = 2
STILL = 0.02
"""Share of the picture by which the lines of a still camera shift from one look to another."""


def still_court(looks: Sequence[Matrix]) -> CourtMatch | None:
    """Return the court that all looks agree on, or None when the camera moved between them."""
    if len(looks) < LEAST_LOOKS:
        return None
    points = np.stack([project(matrix, LANDMARKS) for matrix in looks])
    if not np.isfinite(points).all():
        return None
    typical = np.median(points, axis=0)
    shifts = np.median(np.linalg.norm(points - typical, axis=2), axis=1)
    if np.median(shifts) > STILL:
        return None
    agreed = np.median(points[shifts <= STILL], axis=0)
    matrix = cast("Matrix | None", cv2.findHomography(LANDMARKS, agreed)[0])
    return None if matrix is None else CourtMatch(SEEN, matrix, 0)


def keep_court(rows: Sequence[Row]) -> list[Row]:
    """Give every picture of a still shot the court that some of its pictures show."""
    kept: list[Row] = []
    for _, shot in groupby(rows, key=lambda row: row.get("shot")):
        pictures = list(shot)
        looks = [matrix for row in pictures if (matrix := court_matrix(row)) is not None]
        court = None if len(looks) == len(pictures) else still_court(looks)
        kept.extend(pictures if court is None else on_marked_court(pictures, court))
    return kept
