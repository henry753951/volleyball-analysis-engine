"""Recover how the film sees the court from people whose place is known in both.

Every person has a point on the floor in the picture and in metres. A frame with some of them gives
the floor plane. The camera stands still while it turns and zooms, so all frames of a shot together
give its place, and with it the height of things above the floor.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import (  # pyright: ignore[reportMissingTypeStubs]
    gaussian_filter1d,  # pyright: ignore[reportUnknownVariableType]
)

type Array = NDArray[np.float64]
type Frames = NDArray[np.int64]

FEWEST_PEOPLE = 5
FLOOR_ERROR_PX = 3.0
FEWEST_FRAMES = 5
FOCAL_RANGE = (0.2, 12.0)
"""Focal length in widths of the picture."""
STEADY_S = 0.05
STRETCH, BENT = 0.1, 0.3
FLIP = np.array([1.0, -1.0, 1.0])
"""Along, across towards the camera and up are left-handed; this turns them right-handed."""


@dataclass(frozen=True, slots=True)
class FloorCamera:
    """One place of the camera, and for every frame how it turns and zooms."""

    center: Array
    """Metres: along the court, across it and up."""
    turn: Array
    """[frames, 3, 3]; takes a point relative to the camera to pixels times depth."""
    known: NDArray[np.bool_]
    """Whether the court of a frame was right; otherwise the view comes from its neighbours."""

    def look(self, points: Array, frames: Frames) -> tuple[Array, Array]:
        """Return the pixels of [n, joints, 3] points and their depth in metres."""
        seen = np.einsum("nij,nkj->nki", self.turn[frames], points - self.center)
        depth = np.maximum(seen[..., 2:], 0.1)
        return seen[..., :2] / depth, depth[..., 0]

    def rays(self, pixels: Array, frames: Frames) -> Array:
        """Return the unit directions from the camera through [n, joints, 2] pixels."""
        flat = np.concatenate([pixels, np.ones((*pixels.shape[:-1], 1))], -1)
        back: Array = np.asarray(np.linalg.inv(self.turn[frames]), np.float64)
        rays: Array = np.einsum("nij,nkj->nki", back, flat)
        return np.asarray(rays / np.linalg.norm(rays, axis=-1, keepdims=True), np.float64)

    def floor(self, pixel: Array, frame: int) -> Array:
        """Return the place on the floor, along and across, that a pixel shows."""
        ray = self.rays(np.asarray(pixel, float)[None, None], np.array([frame]))[0, 0]
        return self.center[:2] - self.center[2] / min(ray[2], -1e-3) * ray[:2]


def _plane(ground: Array, pixels: Array, middle: Array, scale: float) -> Array | None:
    """Fit the way from the floor to the picture; None when the people do not decide it."""
    world: Array = (ground - np.array([9.0, 4.5])) / 9.0
    seen: Array = (pixels - middle) / scale
    keep: NDArray[np.bool_] = np.ones(len(world), bool)
    matrix = np.eye(3)
    for _ in range(3):
        if np.count_nonzero(keep) < FEWEST_PEOPLE:
            return None
        (x, y), (u, v) = world[keep].T, seen[keep].T
        one, zero = np.ones_like(x), np.zeros_like(x)
        rows = np.concatenate(
            [
                np.stack([x, y, one, zero, zero, zero, -u * x, -u * y, -u], 1),
                np.stack([zero, zero, zero, x, y, one, -v * x, -v * y, -v], 1),
            ]
        )
        _, size, axes = np.linalg.svd(rows)
        if size[7] < 1e-4 * size[0]:
            return None
        matrix = axes[8].reshape(3, 3)
        ahead = np.column_stack([world, np.ones(len(world))]) @ matrix.T
        away = np.hypot(*(ahead[:, :2] / ahead[:, 2:] - seen).T) * scale
        good = np.asarray(away < FLOOR_ERROR_PX, np.bool_)
        if np.array_equal(good, keep):
            break
        keep = good
    shift = np.array([[1 / 9, 0, -1], [0, 1 / 9, -0.5], [0, 0, 1]])
    matrix = matrix @ shift
    # The middle of the court lies in front of the camera.
    return matrix * np.sign(matrix[2] @ (9.0, 4.5, 1.0))


def _center(plane: Array) -> Array | None:
    """Place of the camera from the floor of one frame, pixels relative to the middle."""
    a, b = plane[:, 0], -plane[:, 1]
    left = np.array([a[2] * b[2], a[2] ** 2 - b[2] ** 2])
    right = -np.array([a[:2] @ b[:2], a[:2] @ a[:2] - b[:2] @ b[:2]])
    square = float(left @ right) / max(float(left @ left), 1e-18)
    if not FOCAL_RANGE[0] ** 2 < square < FOCAL_RANGE[1] ** 2:
        return None
    lens = np.array([1 / np.sqrt(square)] * 2 + [1.0])
    a, b, c = lens * a, lens * b, lens * plane[:, 2]
    size = np.sqrt(np.linalg.norm(a) * np.linalg.norm(b))
    u, _, v = np.linalg.svd(np.column_stack([a, b, np.cross(a, b) / size]) / size)
    center = -(u @ v).T @ (c / size)
    return center * FLIP if center[2] > 0.5 else None  # noqa: PLR2004


def _turns(planes: Array, center: Array) -> tuple[Array, NDArray[np.bool_]]:
    """Turn and zoom of every plane, now that the place of the camera is known, and which are right.

    What is left of the lens stays in here as well, so the floor fits the film exactly.
    """
    x, y, z = center
    lift = np.array([[1, 0, -x], [0, 1, -y], [0, 0, -z]])
    free = planes @ np.linalg.inv(lift)
    free /= np.linalg.norm(free[:, 2:], axis=2, keepdims=True)
    # A camera does not stretch the picture. A court that took one line for another does.
    along, down, ahead = free[:, 0], free[:, 1], free[:, 2]
    wide, high = np.linalg.norm(along, axis=1), np.linalg.norm(down, axis=1)
    bent = np.abs((down * ahead).sum(1)) / high
    return free, (np.abs(wide / high - 1) < STRETCH) & (bent < BENT)


def floor_camera(
    frames: Sequence[Mapping[str, Any]], width: float, height: float, fps: float
) -> FloorCamera | None:
    """Solve the camera of one uninterrupted shot, or None when too little is known.

    A frame holds `people` with `ground` (metres) and `foot`, the same point in pixels.
    """
    middle = np.array([width, height]) / 2
    at: list[int] = []
    planes: list[Array] = []
    for index, frame in enumerate(frames):
        known = [p for p in frame["people"] if p["ground"] is not None and p.get("foot")]
        if len(known) < FEWEST_PEOPLE:
            continue
        ground = np.array([p["ground"][:2] for p in known], float)
        plane = _plane(ground, np.array([p["foot"] for p in known], float), middle, width)
        if plane is not None:
            at.append(index)
            planes.append(plane / np.linalg.norm(plane))
    centers = [c for c in map(_center, planes) if c is not None]
    if len(centers) < max(FEWEST_FRAMES, len(planes) // 4):
        return None
    center = np.median(centers, axis=0)
    free, right = _turns(np.array(planes), center)
    if right.sum() < max(FEWEST_FRAMES, len(planes) // 2):
        return None
    every, seen = np.arange(len(frames)), np.array(at)[right]
    flat = free[right].reshape(-1, 9)
    full = np.stack([np.interp(every, seen, column) for column in flat.T], 1).reshape(-1, 3, 3)
    sigma = max(0.5, STEADY_S * fps)
    turn = cast("Array", gaussian_filter1d(full, sigma, axis=0, mode="nearest"))
    lens = np.array([[width, 0, middle[0]], [0, width, middle[1]], [0, 0, 1]])
    wrong = np.array(at)[~right]
    known = np.ones(len(frames), bool)
    known[wrong] = False
    return FloorCamera(center, lens @ turn, known)
