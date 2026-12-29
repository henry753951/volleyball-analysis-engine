"""Recover the camera of a shot from the court found in every frame.

A broadcast camera stands on a tripod: it turns and zooms, but its position is the same in every
frame. Solving all frames together for one position is far steadier than solving each alone.

World coordinates here are metres with x across the court (0-9), y along it (0-18) and z up. This
order keeps the axes right-handed; the wire format uses (along, across).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, cast

import cv2
import numpy as np
from numpy.typing import NDArray
from scipy.optimize import (  # pyright: ignore[reportMissingTypeStubs]
    least_squares,  # pyright: ignore[reportUnknownVariableType]
)
from scipy.sparse import lil_matrix  # pyright: ignore[reportMissingTypeStubs]
from scipy.spatial.transform import Rotation  # pyright: ignore[reportMissingTypeStubs]

if TYPE_CHECKING:
    from volleyball_analysis_engine.records import CourtFrame

Array = NDArray[np.float64]
rotation_type: Any = Rotation
solver = cast("Any", least_squares)
FOCAL_RANGE = (400.0, 12000.0)
MINIMUM_POINTS = 6
MINIMUM_FRAMES = 3
KEYFRAME_SECONDS = 0.1
POINT_SIGMA_PX = 4.0
MAXIMUM_ERROR_PX = 8.0
OUTSIDE_PX = 200.0


@dataclass(frozen=True, slots=True)
class ShotCamera:
    """One position with a focal length and an orientation for every solved frame."""

    center: Array
    frames: NDArray[np.int64]
    focal: Array
    rotation: Array
    principal: Array
    error_px: float
    keys: NDArray[np.int64] | None = None
    poses: Array | None = None
    """The frames that were solved, and focal length and turning there; between them it glides."""

    def at(self, frame: int) -> tuple[Array, Array]:
        """Return the intrinsic matrix and the world-to-camera rotation nearest to a frame."""
        index = int(np.argmin(np.abs(self.frames - frame)))
        intrinsic = np.asarray(
            [
                [self.focal[index], 0.0, self.principal[0]],
                [0.0, self.focal[index], self.principal[1]],
                [0.0, 0.0, 1.0],
            ],
            np.float64,
        )
        return intrinsic, self.rotation[index]

    def at_times(self, clock: Array) -> ShotCamera:
        """Glide between the solved frames by the time at which pictures were taken."""
        if self.keys is None or self.poses is None:
            return self
        taken, known = clock[self.frames], clock[self.keys]
        glide = [np.interp(taken, known, self.poses[:, axis]) for axis in range(4)]
        dense = np.asarray(np.column_stack(glide), np.float64)
        return replace(
            self,
            focal=np.exp(dense[:, 0]),
            rotation=cast("Array", rotation_type.from_rotvec(dense[:, 1:]).as_matrix()),
        )

    def floor(self, frame: int, point: tuple[float, float]) -> Array:
        """Project a picture point onto the floor in world metres."""
        intrinsic, rotation = self.at(frame)
        ray = rotation.T @ np.linalg.inv(intrinsic) @ np.asarray([point[0], point[1], 1.0])
        return self.center[:2] - self.center[2] / ray[2] * ray[:2]


def _pose(homography: Array, principal: Array) -> tuple[float, Array, Array] | None:
    """Split a floor homography into focal length, rotation and position."""
    shift = np.asarray([[1, 0, -principal[0]], [0, 1, -principal[1]], [0, 0, 1]], np.float64)
    moved = shift @ homography
    first, second = moved[:, 0], moved[:, 1]
    left = np.asarray([first[2] * second[2], first[2] ** 2 - second[2] ** 2])
    right = np.asarray([-(first[:2] @ second[:2]), second[:2] @ second[:2] - first[:2] @ first[:2]])
    scale = float(left @ left)
    squared = float(left @ right) / scale if scale > 0 else -1.0
    if not FOCAL_RANGE[0] ** 2 < squared < FOCAL_RANGE[1] ** 2:
        return None
    focal = float(np.sqrt(squared))
    base = np.diag([1 / focal, 1 / focal, 1.0]) @ moved
    base /= np.sqrt(np.linalg.norm(base[:, 0]) * np.linalg.norm(base[:, 1]))
    for sign in (1.0, -1.0):
        columns = sign * base
        square = np.column_stack(
            [columns[:, 0], columns[:, 1], np.cross(columns[:, 0], columns[:, 1])]
        )
        u, _, v = np.linalg.svd(square)
        rotation = np.asarray(u @ v, np.float64)
        center = -rotation.T @ columns[:, 2]
        in_front = (rotation @ (np.asarray([4.5, 9.0, 0.0]) - center))[2] > 0
        if center[2] > 0 and in_front:
            return focal, rotation, center
    return None


def _observations(
    courts: Mapping[int, CourtFrame], width: int, height: int
) -> tuple[NDArray[np.int64], list[Array], list[Array]]:
    frames: list[int] = []
    worlds: list[Array] = []
    pictures: list[Array] = []
    for frame, court in sorted(courts.items()):
        pairs = [
            ((item.world_pos_m[1], item.world_pos_m[0], 0.0), item.frame_pos_px)
            for item in court.keypoints
            if item.world_pos_m is not None
            and item.frame_pos_px is not None
            and -OUTSIDE_PX < item.frame_pos_px[0] < width + OUTSIDE_PX
            and -OUTSIDE_PX < item.frame_pos_px[1] < height + OUTSIDE_PX
        ]
        if court.available and len(pairs) >= MINIMUM_POINTS:
            frames.append(frame)
            worlds.append(np.asarray([pair[0] for pair in pairs], np.float64))
            pictures.append(np.asarray([pair[1] for pair in pairs], np.float64))
    return np.asarray(frames, np.int64), worlds, pictures


def _starting_poses(
    frames: NDArray[np.int64],
    worlds: list[Array],
    pictures: list[Array],
    principal: Array,
    spacing: float,
) -> list[tuple[int, tuple[float, Array, Array]]]:
    starts: list[tuple[int, tuple[float, Array, Array]]] = []
    last = -np.inf
    for index, frame in enumerate(frames.tolist()):
        if frame - last < spacing:
            continue
        found: Any = cv2.findHomography(worlds[index][:, :2], pictures[index], cv2.RANSAC, 6.0)[0]
        pose = None if found is None else _pose(np.asarray(found, np.float64), principal)
        if pose is not None:
            starts.append((index, pose))
            last = frame
    return starts


def _sparsity(sizes: list[int]) -> Any:  # noqa: ANN401
    """Which residual depends on which unknown: every frame only on the position and itself."""
    count = len(sizes)
    pattern: Any = lil_matrix((sum(sizes) + 4 * (count - 2), 3 + 4 * count), dtype=int)
    row = 0
    for place, size in enumerate(sizes):
        pattern[row : row + size, :3] = 1
        pattern[row : row + size, 3 + 4 * place : 7 + 4 * place] = 1
        row += size
    for place in range(count - 2):
        for axis in range(4):
            pattern[row, [3 + 4 * (place + step) + axis for step in range(3)]] = 1
            row += 1
    return pattern


def solve_shot_camera(
    courts: Mapping[int, CourtFrame],
    *,
    width: int,
    height: int,
    fps: float,
    clock: Array | None = None,
) -> ShotCamera | None:
    """Fit one camera position and smooth turning and zooming to the court points.

    `clock` says when each frame was taken: a camera does not turn while a picture is repeated.
    """
    principal = np.asarray([width / 2, height / 2], np.float64)
    frames, worlds, pictures = _observations(courts, width, height)
    starts = _starting_poses(frames, worlds, pictures, principal, KEYFRAME_SECONDS * fps)
    if len(starts) < MINIMUM_FRAMES:
        return None
    count = len(starts)
    keys = [index for index, _ in starts]
    center = np.median([pose[2] for _, pose in starts], axis=0)
    initial = np.concatenate(
        [
            center,
            *(
                np.r_[np.log(pose[0]), rotation_type.from_matrix(pose[1]).as_rotvec()]
                for _, pose in starts
            ),
        ]
    )
    bend = np.asarray([200.0, 600.0, 600.0, 600.0]) / 3.0

    def project(origin: Array, row: Array, world: Array) -> Array:
        turned = (world - origin) @ rotation_type.from_rotvec(row[1:]).as_matrix().T
        return np.exp(row[0]) * turned[:, :2] / turned[:, 2:3] + principal

    def residuals(values: Array) -> Array:
        rows = values[3:].reshape(count, 4)
        parts = [
            (project(values[:3], rows[place], worlds[index]) - pictures[index]).ravel()
            / POINT_SIGMA_PX
            for place, index in enumerate(keys)
        ]
        parts.append(((rows[2:] - 2 * rows[1:-1] + rows[:-2]) * bend).ravel())
        return np.concatenate(parts)

    pattern = _sparsity([2 * len(worlds[index]) for index in keys])
    fitted: Any = solver(
        residuals, initial, jac_sparsity=pattern, loss="soft_l1", x_scale="jac", max_nfev=60
    )
    solution = np.asarray(fitted.x, np.float64)
    rows = solution[3:].reshape(count, 4)
    taken = np.asarray(frames, np.float64) if clock is None else clock[frames]
    dense = np.column_stack([np.interp(taken, taken[keys], rows[:, axis]) for axis in range(4)])
    errors = [
        float(np.median(np.linalg.norm(project(solution[:3], item, world) - picture, axis=1)))
        for item, world, picture in zip(dense, worlds, pictures, strict=True)
    ]
    error = float(np.median(errors))
    if error > MAXIMUM_ERROR_PX:
        return None
    return ShotCamera(
        center=solution[:3],
        frames=frames,
        focal=np.exp(dense[:, 0]),
        rotation=cast("Array", rotation_type.from_rotvec(dense[:, 1:]).as_matrix()),
        principal=principal,
        error_px=error,
        keys=frames[keys],
        poses=rows,
    )
