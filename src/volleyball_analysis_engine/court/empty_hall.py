"""The court of a camera that stands still, from the empty hall and from the people in it.

The middle value of every pixel over some minutes shows the hall without anybody. All ways to lay a
volleyball court on the lines of its floor are tried. A floor carries the lines of other sports too,
so the right one has to be complete: both side lines, both ends and both attack lines are there, a
real camera sees them like that, and the people on it are as tall as people are.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations
from typing import cast

import cv2
import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]
Image = NDArray[np.uint8]
SIZE = (1280, 720)
WIDTH, HEIGHT = SIZE
LENGTH_M, ACROSS_M, NET_M = 18.0, 9.0, 9.0
CROSS_LINES_M = (0.0, 6.0, 9.0, 12.0, 18.0)
COURT_LINES = np.asarray(
    [
        [(0, 0), (18, 0)],
        [(0, 9), (18, 9)],
        [(0, 0), (0, 9)],
        [(18, 0), (18, 9)],
        [(6, 0), (6, 9)],
        [(12, 0), (12, 9)],
    ],
    np.float64,
)
BEYOND = np.asarray(
    [
        [(x + 0.4 * dx, y + 0.4 * dy), (x + 1.4 * dx, y + 1.4 * dy)]
        for x, away in ((0, -1), (18, 1))
        for y, aside in ((0, -1), (9, 1))
        for dx, dy in ((away, 0), (0, aside))
    ],
    np.float64,
)
"""Where the lines would go on behind the corners. Those of a court end there."""
FEWEST_LOOKS, FEWEST_PEOPLE = 20, 120
SHORTEST_PIECE, SHORTEST_LINE, SAME_LINE = 18.0, 70.0, 5.0
"""Pixels: a piece of a line, all pieces of one line together, and how far they lie beside it."""
MOST_LINES = 24
ABOVE_THE_FEET = 25.0
FOCAL_RANGE = (0.35 * WIDTH, 4.0 * WIDTH)
CAMERA_HEIGHT_M = (1.0, 25.0)
MOST_BENT = 0.06
"""How far the picture of a court may be from what a camera with square pixels can see."""
TALL_M, TALL_WITHIN_M = 1.80, 0.08
"""Middle height of the players of a match, women and men."""
ENOUGH, CLEAR = 3.3, 0.25
"""What the best court has to be worth, and by how much more than any other one."""
ANOTHER_COURT = 25.0
STEADY_EDGE, STEADY_SHARE = 0.5, 0.6
BATCH = 4000


@dataclass(frozen=True, slots=True)
class HallCourt:
    """The court of a still camera."""

    court_to_image: Array
    """Court metres to shares of the picture: the far side line first, the left end first."""
    worth: float


def empty_hall(looks: Sequence[Image]) -> Image | None:
    """Take everybody out of the picture; nothing when the camera did not stand still."""
    if len(looks) < FEWEST_LOOKS:
        return None
    hall = np.median(np.stack(looks), axis=0).astype(np.uint8)
    edges = _edges(hall)
    strong = edges > np.quantile(edges, 0.95)
    typical = edges[strong].mean()
    kept = [float((_edges(look)[strong] > STEADY_EDGE * typical).mean()) for look in looks]
    # A film with cuts shows other views in between, and they have no court of their own here.
    return hall if np.quantile(kept, 0.1) > STEADY_SHARE else None


def _edges(image: Image) -> Array:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    across, down = (cv2.Sobel(gray, cv2.CV_32F, *order) for order in ((1, 0), (0, 1)))
    return np.asarray(np.hypot(across, down), np.float64)


def floor_lines(hall: Image, top: float) -> tuple[Array, NDArray[np.bool_]]:
    """Return lines (a, b, c with ax + by + c = 0, longest first) and where they are drawn."""
    lab = cv2.cvtColor(hall, cv2.COLOR_BGR2LAB)
    finder = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    # A coloured line is not always brighter than the floor.
    # The stubs do not say that a floor without any line gives none.
    found = [cast("Array | None", finder.detect(lab[:, :, channel])[0]) for channel in range(3)]
    pieces = np.concatenate([np.zeros((0, 1, 4)), *(item for item in found if item is not None)])
    pieces = np.asarray(pieces[:, 0], np.float64)
    length = np.hypot(pieces[:, 2] - pieces[:, 0], pieces[:, 3] - pieces[:, 1])
    usable = (length > SHORTEST_PIECE) & (np.maximum(pieces[:, 1], pieces[:, 3]) > top)
    pieces, length = pieces[usable], length[usable]
    drawn = np.zeros((HEIGHT, WIDTH), np.uint8)
    for x1, y1, x2, y2 in pieces.round().astype(int).tolist():
        cv2.line(drawn, (x1, y1), (x2, y2), 255, 1)
    beside = cv2.dilate(drawn, np.ones((5, 5), np.uint8)) > 0
    left = np.ones(len(pieces), bool)
    lines: list[tuple[float, float, float, float]] = []
    for index in np.argsort(-length):
        if not left[index]:
            continue
        first, last = pieces[index, :2], pieces[index, 2:]
        normal = np.asarray([last[1] - first[1], first[0] - last[0]]) / length[index]
        offset = float(normal @ first)
        near = np.zeros(len(pieces), bool)
        for _ in range(3):
            ends = pieces.reshape(-1, 2, 2) @ normal - offset
            near = (np.abs(ends) < SAME_LINE).all(axis=1)
            points = pieces[near].reshape(-1, 2)
            weight = np.repeat(length[near], 2)[:, None]
            middle = (points * weight).sum(0) / weight.sum()
            normal = np.linalg.eigh(((points - middle) * weight).T @ (points - middle))[1][:, 0]
            offset = float(normal @ middle)
        near &= left
        left &= ~near
        left[index] = False
        if (total := float(length[near].sum())) >= SHORTEST_LINE:
            lines.append((float(normal[0]), float(normal[1]), -offset, total))
    lines.sort(key=lambda line: -line[3])
    return np.asarray([line[:3] for line in lines[:MOST_LINES]]).reshape(-1, 3), beside


def _square_to(corners: Array) -> Array:
    """Map the unit square to many quadrilaterals at once: (0,0), (1,0), (1,1), (0,1)."""
    x, y = corners[..., 0], corners[..., 1]
    x1, x2, x3 = x[:, 1] - x[:, 2], x[:, 3] - x[:, 2], x[:, 0] - x[:, 1] + x[:, 2] - x[:, 3]
    y1, y2, y3 = y[:, 1] - y[:, 2], y[:, 3] - y[:, 2], y[:, 0] - y[:, 1] + y[:, 2] - y[:, 3]
    area = x1 * y2 - x2 * y1
    g, h = (x3 * y2 - x2 * y3) / area, (x1 * y3 - x3 * y1) / area
    rows = [
        x[:, 1] - x[:, 0] + g * x[:, 1],
        x[:, 3] - x[:, 0] + h * x[:, 3],
        x[:, 0],
        y[:, 1] - y[:, 0] + g * y[:, 1],
        y[:, 3] - y[:, 0] + h * y[:, 3],
        y[:, 0],
        g,
        h,
        np.ones(len(x)),
    ]
    return np.stack(rows, axis=1).reshape(-1, 3, 3)


def possible_courts(lines: Array) -> Array:
    """Lay a court on every four lines: two are the side lines, two lie across at known places."""
    with np.errstate(divide="ignore", invalid="ignore"):
        meets = np.cross(lines[:, None], lines[None, :])
        meets = meets[..., :2] / meets[..., 2:]
    pairs = np.asarray(list(combinations(range(len(lines)), 2))).reshape(-1, 2)
    places = [
        np.asarray([[1 / (b - a), 0, -a / (b - a)], [0, 1 / ACROSS_M, 0], [0, 0, 1]])
        for near, far in combinations(CROSS_LINES_M, 2)
        for a, b in ((near, far), (far, near))
    ]
    courts: list[Array] = []
    for first, second in pairs:
        across = pairs[~np.isin(pairs, (first, second)).any(axis=1)]
        one, two = across[:, 0], across[:, 1]
        corners = np.stack(
            [meets[first, one], meets[first, two], meets[second, two], meets[second, one]], axis=1
        )
        corners = corners[(np.abs(np.nan_to_num(corners, nan=np.inf)) < 5 * WIDTH).all((1, 2))]
        edges = np.roll(corners, -1, axis=1) - corners
        after = np.roll(edges, -1, axis=1)
        turn = edges[..., 0] * after[..., 1] - edges[..., 1] * after[..., 0]
        # Not folded, and larger than a mark on the floor.
        whole = (np.sign(turn) == np.sign(turn[:, :1])).all(1) & (np.abs(turn) > 2000).all(1)  # noqa: PLR2004
        if whole.any():
            squares = _square_to(corners[whole])
            courts += [squares @ place for place in places]
    if not courts:
        return np.zeros((0, 3, 3))
    every = np.concatenate(courts)
    depth = every[:, 2] @ np.asarray([LENGTH_M / 2, ACROSS_M / 2, 1])
    every = every / depth[:, None, None]
    return every[np.linalg.det(every) > 0]


@dataclass(frozen=True, slots=True)
class _Cameras:
    """How a camera would have to stand to see each court like that."""

    focal: Array
    height: Array
    bent: Array
    floor: Array
    """[courts, 3, 3]: court metres on the floor to a point before the camera, in metres."""
    up: Array

    @classmethod
    def of(cls, courts: Array) -> _Cameras:
        middle = np.asarray([[1, 0, -WIDTH / 2], [0, 1, -HEIGHT / 2], [0, 0, 1]])
        plane = middle @ courts
        plane = plane / np.linalg.norm(plane, axis=(1, 2), keepdims=True)
        along, across = plane[:, :, 0], plane[:, :, 1]
        # Along and across are square to each other and equally long: two equations for one focal.
        square = (along[:, :2] * across[:, :2]).sum(1), along[:, 2] * across[:, 2]
        equal = (
            (along[:, :2] ** 2 - across[:, :2] ** 2).sum(1),
            along[:, 2] ** 2 - across[:, 2] ** 2,
        )
        wanted = -(square[0] * square[1] + equal[0] * equal[1])
        focal2 = wanted / np.maximum(square[1] ** 2 + equal[1] ** 2, 1e-30)
        size = (along[:, :2] ** 2 + across[:, :2] ** 2).sum(1)
        bent = np.hypot(square[0] + square[1] * focal2, equal[0] + equal[1] * focal2) / size
        focal = np.sqrt(np.where(focal2 > 0, focal2, np.nan))
        turned = plane * np.stack([1 / focal, 1 / focal, np.ones(len(focal))], axis=1)[:, :, None]
        metre = np.linalg.norm(turned[:, :, :2], axis=1).mean(1)
        turned = turned / metre[:, None, None]
        turned = turned * np.sign(turned[:, 2] @ np.asarray([9, 4.5, 1]))[:, None, None]
        up = np.cross(turned[:, :, 0], turned[:, :, 1])
        height = -(up * turned[:, :, 2]).sum(1)
        up = up * np.sign(height)[:, None]
        return cls(focal, np.abs(height), bent, turned, up)

    def possible(self) -> NDArray[np.bool_]:
        low, high = FOCAL_RANGE
        return (
            (np.nan_to_num(self.focal) > low)
            & (np.nan_to_num(self.focal) < high)
            & (self.height > CAMERA_HEIGHT_M[0])
            & (self.height < CAMERA_HEIGHT_M[1])
            & (self.bent < MOST_BENT)
        )

    def only(self, chosen: NDArray[np.bool_] | slice) -> _Cameras:
        return _Cameras(
            self.focal[chosen],
            self.height[chosen],
            self.bent[chosen],
            self.floor[chosen],
            self.up[chosen],
        )


def _drawn(courts: Array, beside: NDArray[np.bool_], wanted: Array) -> Array:
    """Return the share of the wanted lines that lies on lines of the floor."""
    share, weight = np.zeros(len(courts)), np.zeros(len(courts))
    for first, last in wanted:
        points: Array = np.linspace(first, last, 60, dtype=np.float64)
        seen = np.einsum("nij,kj->nki", courts, np.column_stack([points, np.ones(60)]))
        x, y = (np.nan_to_num(seen[..., axis] / seen[..., 2], nan=-1.0) for axis in (0, 1))
        inside = (x > 4) & (x < WIDTH - 5) & (y > 4) & (y < HEIGHT - 5) & (seen[..., 2] > 0)  # noqa: PLR2004
        column = np.clip(x, 0, WIDTH - 1).astype(int)
        row = np.clip(y, 0, HEIGHT - 1).astype(int)
        # A line that is mostly outside the picture says less.
        counts = 2 * np.minimum(inside.mean(1), 0.5)
        share += counts * (beside[row, column] & inside).sum(1) / np.maximum(1, inside.sum(1))
        weight += counts
    return share / np.maximum(weight, len(wanted) / 4)


def _people(courts: Array, cameras: _Cameras, people: Array) -> Array:
    """Tell what the people say about each court: less than nothing when they do not fit."""
    feet = np.column_stack([people[:, :2], np.ones(len(people))])
    place = np.einsum("nij,kj->nki", np.linalg.inv(courts), feet)
    along, across = (place[..., axis] / place[..., 2] for axis in (0, 1))
    ground = np.einsum(
        "nij,nkj->nki", cameras.floor, np.stack([along, across, np.ones(along.shape)], axis=2)
    )
    head = (people[:, 2] - HEIGHT / 2)[None] / cameras.focal[:, None]
    up = cameras.up[:, None]
    tall = (ground[..., 1] - head * ground[..., 2]) / (head * up[..., 2] - up[..., 1])
    middle = np.nanmedian(tall, axis=1)
    spread = np.nanmedian(np.abs(tall - middle[:, None]), axis=1)
    here = (along > -4) & (along < LENGTH_M + 4) & (across > -3) & (across < ACROSS_M + 3)  # noqa: PLR2004
    count = np.maximum(1, here.sum(1))
    left = ((along < NET_M) & here).sum(1) / count
    beside = (((across < -0.3) | (across > ACROSS_M + 0.3)) & here).sum(1) / count  # noqa: PLR2004
    around = np.maximum(1, ((np.abs(along - NET_M) < 3) & here).sum(1))  # noqa: PLR2004
    under = ((np.abs(along - NET_M) < 0.45) & here).sum(1) / around  # noqa: PLR2004
    wrong_height = np.maximum(0, np.abs(middle - TALL_M) - TALL_WITHIN_M) / 0.12
    return -(
        np.minimum(1, wrong_height**2)
        + np.minimum(1, spread / 0.25)
        + np.maximum(0, 0.93 - here.mean(1))
        + 2 * np.maximum(0, np.abs(left - 0.5) - 0.08)
        + 1.5 * np.minimum(0.3, under)
        + beside
    )


def _laid(court: Array) -> Array:
    """Turn a court so that its left end is left in the picture, or near when it lies ahead."""
    ends = np.asarray([[7, 4.5, 1], [11, 4.5, 1]]) @ court.T
    (x1, y1), (x2, y2) = ends[:, :2] / ends[:, 2:]
    turned = x1 > x2 if abs(x1 - x2) > 0.3 * abs(y1 - y2) else y1 < y2
    half_turn = np.asarray([[-1, 0, LENGTH_M], [0, -1, ACROSS_M], [0, 0, 1]])
    return court @ half_turn if turned else court


def _corners(courts: Array) -> Array:
    corners = np.asarray([[0, 0, 1], [18, 0, 1], [18, 9, 1], [0, 9, 1]], np.float64)
    seen = np.einsum("nij,kj->nki", courts, corners)
    return seen[..., :2] / seen[..., 2:]


def find_court(hall: Image, people: Array) -> HallCourt | None:
    """Find the court; `people` are rows of (x of the feet, y of the feet, y of the head)."""
    if len(people) < FEWEST_PEOPLE:
        return None
    lines, beside = floor_lines(hall, float(np.quantile(people[:, 1], 0.01)) - ABOVE_THE_FEET)
    courts = possible_courts(lines)
    cameras = _Cameras.of(courts)
    possible = cameras.possible()
    courts, cameras = courts[possible], cameras.only(possible)
    if not len(courts):
        return None
    parts: list[Array] = []
    for first in range(0, len(courts), BATCH):
        part = slice(first, first + BATCH)
        some = cameras.only(part)
        fits = _people(courts[part], some, people)
        parts.append(
            5 * _drawn(courts[part], beside, COURT_LINES)
            - _drawn(courts[part], beside, BEYOND)
            + fits
            - 6 * some.bent
        )
    worth = np.nan_to_num(np.concatenate(parts), nan=-np.inf)
    best = int(worth.argmax())
    chosen = _laid(courts[best])
    corners = _corners(np.stack([courts[best], _laid(courts[best])]))
    every = _corners(courts)
    # The same court turned by half is no other court.
    away = [np.abs(every - np.roll(corners[0], turn, axis=0)).max((1, 2)) for turn in (0, 2)]
    other = np.minimum(*away) > ANOTHER_COURT
    second = float(worth[other].max()) if other.any() else -np.inf
    if worth[best] < ENOUGH or worth[best] - second < CLEAR:
        return None
    shares = np.diag([1 / WIDTH, 1 / HEIGHT, 1.0]) @ chosen
    return HallCourt(cast("Array", shares / shares[2, 2]), float(worth[best]))
