"""What the model says about a picture, as plain values, and what lies between two pictures."""

from __future__ import annotations

from collections.abc import Iterator
from copy import deepcopy
from typing import Any

import numpy as np

Row = dict[str, Any]
SHOWN = "times"
"""For how many frames a picture is shown, and the one after it that was left out."""
_PERSON = {
    "box": 1,
    "joints2d": 1,
    "joints3d_m": 3,
    "court_xy_m": 2,
    "height_m": 3,
    "anchor": 5,
}
"""What moves on evenly between two pictures, and how many digits it has."""
_BALL = {"center": 1, "box": 1, "court_xyz_m": 2}


def _middle(first: Any, second: Any, digits: int) -> Any:  # noqa: ANN401
    if first is None or second is None:
        return None
    return ((np.asarray(first, float) + np.asarray(second, float)) / 2).round(digits).tolist()


def halfway(before: Row, after: Row) -> Row:
    """Say what the picture between two others shows, from both of them.

    Who is seen in both moves on evenly; the names of what they do stay those of the picture before.
    """
    row = deepcopy(before)
    if before["shot"] != after["shot"]:
        return row
    later = {person["id"]: person for person in after["people"] if person["id"] >= 0}
    for person in row["people"]:
        if (other := later.get(person["id"])) is not None:
            person.update({k: _middle(person[k], other[k], n) for k, n in _PERSON.items()})
    ball, next_ball = row["ball"], after["ball"]
    if ball and next_ball:
        ball.update({k: _middle(ball[k], next_ball[k], n) for k, n in _BALL.items()})
        ball["score"] = min(ball["score"], next_ball["score"])
    else:
        row["ball"] = None
    row["hit"] = _middle(row["hit"], after["hit"], 3)
    return row


def spread(row: Row, after: Row | None) -> Iterator[Row]:
    """Give every frame its row: the picture as long as it is shown, then the one left out."""
    own, left_out = row.pop(SHOWN)
    number = row["frame"]
    yield row
    for step in range(1, own):
        yield {**deepcopy(row), "frame": number + step}
    if left_out:
        between = deepcopy(row) if after is None else halfway(row, after)
        for step in range(own, own + left_out):
            yield {**deepcopy(between), "frame": number + step}
