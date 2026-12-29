"""Court geometry of known fixed cameras.

The perception model only learned broadcast-like views and finds no court from a corner camera.
Such a camera does not move, so a court that was measured by hand once stays valid. A library
entry stores the static background of one camera together with its court. A clip that shows the
same background, unchanged from its first to its last frame, takes over that court.

Entries are host-provided files; they contain image features and court points, never pictures.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import cv2
import numpy as np
from numpy.typing import NDArray

from volleyball_analysis_engine.records import CourtFrame, CourtKeypoint

Gray = NDArray[np.uint8]
FEATURE_WIDTH = 1280
MAXIMUM_FEATURES = 4000
MATCH_RATIO = 0.75
MINIMUM_INLIERS = 60
MINIMUM_INLIER_SHARE = 0.4
REPROJECTION_PIXELS = 3.0
MAXIMUM_SHIFT = 0.04
"""Largest corner shift, as a share of the frame width, that still counts as the same camera.

The match is made on the background, not on the floor. It carries the court over only while the
camera stands where it was measured, and then it is close to the identity."""
MAXIMUM_DRIFT = 0.004
"""Largest corner shift between two moments of one clip; a panning camera moves far more."""
PROBE_FRAMES = 5
MINIMUM_POINTS = 4
FEATURE_COLUMNS = 128
COURT_CONFIDENCE = 0.95
COURT_ANCHORS = (
    (0.0, 0.0),
    (6.0, 0.0),
    (9.0, 0.0),
    (12.0, 0.0),
    (18.0, 0.0),
    (18.0, 9.0),
    (12.0, 9.0),
    (9.0, 9.0),
    (6.0, 9.0),
    (0.0, 9.0),
)


def _court_points() -> tuple[tuple[float, float], ...]:
    """Return the ten anchors around the court, then five points between each two of them."""
    points = list(COURT_ANCHORS)
    for first, second in zip(COURT_ANCHORS, COURT_ANCHORS[1:] + COURT_ANCHORS[:1], strict=True):
        start, end = np.asarray(first, np.float64), np.asarray(second, np.float64)
        for step in range(1, 6):
            x, y = start + (end - start) * (step / 6.0)
            points.append((float(x), float(y)))
    return tuple(points)


COURT60_WORLD_XY = _court_points()


@dataclass(frozen=True, slots=True)
class CourtView:
    """One measured camera: background features and the image-to-court mapping."""

    name: str
    points: NDArray[np.float32]
    descriptors: NDArray[np.float32]
    court_to_image: NDArray[np.float64]
    """Maps canonical court metres to image coordinates normalized by width and height."""


@dataclass(frozen=True, slots=True)
class CourtMatch:
    """A recognized camera and its court in the coordinates of the given clip."""

    name: str
    court_to_image: NDArray[np.float64]
    inliers: int


MARKED = "marked"
MATRIX_SIZE = 9


def marked_court(value: object) -> CourtMatch | None:
    """Read the court that a person locked for a match; ``None`` leaves it to the model.

    The mapping is the one of the library: court metres, ends left and right in the picture and
    the far sideline first, to coordinates normalized by width and height.
    """
    if value is None:
        return None
    numbers = cast("dict[str, Any]", value).get("court_to_image") if isinstance(value, dict) else ()
    matrix = np.asarray(numbers, np.float64).reshape(-1)
    if matrix.size != MATRIX_SIZE or not np.isfinite(matrix).all():
        message = "a marked court needs nine numbers"
        raise ValueError(message)
    matrix = matrix.reshape(3, 3)
    corners = np.asarray([[0, 0], [18, 0], [18, 9], [0, 9]], np.float64)
    if np.isnan(project(matrix, corners)).any():
        message = "the marked court lies behind the camera"
        raise ValueError(message)
    return CourtMatch(MARKED, matrix, 0)


def project(matrix: NDArray[np.float64], points: NDArray[np.float64]) -> NDArray[np.float64]:
    """Map planar points; points behind the camera become NaN."""
    mapped = np.column_stack([points, np.ones(len(points))]) @ matrix.T
    depth = mapped[:, 2:]
    return np.where(depth > 1e-9, mapped[:, :2] / np.where(depth > 1e-9, depth, 1.0), np.nan)  # noqa: PLR2004


def fixed_court_frame(
    match: CourtMatch, frame_index: int, *, width: int, height: int
) -> CourtFrame:
    """Report the measured court of a recognized camera; points outside the picture stay empty."""
    positions = project(match.court_to_image, np.asarray(COURT60_WORLD_XY, dtype=np.float64))
    return CourtFrame(
        frame_index=frame_index,
        available=True,
        keypoints=tuple(
            CourtKeypoint(
                index=index,
                frame_pos_px=(float(x) * width, float(y) * height) if visible else None,
                confidence=COURT_CONFIDENCE if visible else 0.0,
                world_pos_m=COURT60_WORLD_XY[index],
            )
            for index, (x, y) in enumerate(positions)
            for visible in [0.0 <= x <= 1.0 and 0.0 <= y <= 1.0]
        ),
    )


def background_features(
    image: NDArray[np.uint8],
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Return normalized feature positions and descriptors of one BGR or gray image."""
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)  # noqa: PLR2004
    height = round(FEATURE_WIDTH * gray.shape[0] / gray.shape[1])
    small = cv2.resize(gray, (FEATURE_WIDTH, height), interpolation=cv2.INTER_AREA)
    detector = cast("Any", cv2).SIFT_create(nfeatures=MAXIMUM_FEATURES)
    keypoints: Any
    descriptors: Any
    keypoints, descriptors = detector.detectAndCompute(small, None)
    if descriptors is None:
        return np.empty((0, 2), np.float32), np.empty((0, FEATURE_COLUMNS), np.float32)
    points = np.asarray([item.pt for item in keypoints], np.float32)
    return points / np.asarray([FEATURE_WIDTH, height], np.float32), descriptors


class FixedCourtLibrary:
    """Recognize measured fixed cameras."""

    def __init__(self, views: Sequence[CourtView]) -> None:
        """Hold the measured views in memory."""
        self.views = tuple(views)

    @classmethod
    def load(cls, root: Path) -> FixedCourtLibrary:
        """Read every entry below a directory; a missing directory is an empty library."""
        views: list[CourtView] = []
        for path in sorted(root.glob("*.npz")):
            with np.load(path, allow_pickle=False) as data:
                views.append(
                    CourtView(
                        name=path.stem,
                        points=np.asarray(data["points"], np.float32),
                        descriptors=np.asarray(data["descriptors"], np.float32),
                        court_to_image=np.asarray(data["court_to_image"], np.float64),
                    )
                )
        return cls(views)

    def match_clip(self, path: Path) -> CourtMatch | None:
        """Return the measured court when the whole clip comes from one known, still camera."""
        if not self.views:
            return None
        frames = _probe(path)
        if len(frames) < 2:  # noqa: PLR2004
            return None
        aspect = frames[0].shape[1] / frames[0].shape[0]
        first = self.match_frame(frames[0])
        if first is None:
            return None
        view, matrix, inliers = first
        for frame in frames[1:]:
            other = _register(view, *background_features(frame), aspect)
            if other is None or _corner_shift(other[0], matrix, aspect) > MAXIMUM_DRIFT:
                return None
            inliers = min(inliers, other[1])
        return CourtMatch(view.name, matrix @ view.court_to_image, inliers)

    def match_frame(
        self, image: NDArray[np.uint8]
    ) -> tuple[CourtView, NDArray[np.float64], int] | None:
        """Return the best measured view for one frame."""
        aspect = image.shape[1] / image.shape[0]
        points, descriptors = background_features(image)
        found = [
            (view, *result)
            for view in self.views
            if (result := _register(view, points, descriptors, aspect)) is not None
        ]
        return max(found, key=lambda item: item[2], default=None)


def _register(
    view: CourtView,
    points: NDArray[np.float32],
    descriptors: NDArray[np.float32],
    aspect: float,
) -> tuple[NDArray[np.float64], int] | None:
    """Map a measured view onto a frame; reject anything but the same camera position."""
    if min(len(points), len(view.points)) < MINIMUM_INLIERS:
        return None
    pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(view.descriptors, descriptors, k=2)
    good = [
        pair[0]
        for pair in pairs
        if len(pair) == 2 and pair[0].distance < MATCH_RATIO * pair[1].distance  # noqa: PLR2004
    ]
    if len(good) < MINIMUM_INLIERS:
        return None
    size = np.asarray([FEATURE_WIDTH, FEATURE_WIDTH / aspect])
    source = view.points[[item.queryIdx for item in good]] * size
    target = points[[item.trainIdx for item in good]] * size
    matrix, mask = cast(
        "tuple[NDArray[np.float64] | None, NDArray[np.uint8]]",
        cv2.findHomography(source, target, cv2.RANSAC, REPROJECTION_PIXELS),
    )
    if matrix is None:
        return None
    inliers = int(mask.sum())
    if inliers < MINIMUM_INLIERS or inliers < MINIMUM_INLIER_SHARE * len(good):
        return None
    scale = np.diag([*size, 1.0])
    normalized = np.linalg.inv(scale) @ matrix @ scale
    if _corner_shift(normalized, np.eye(3), aspect) > MAXIMUM_SHIFT:
        return None
    return normalized, inliers


def _corner_shift(first: NDArray[np.float64], second: NDArray[np.float64], aspect: float) -> float:
    corners = np.asarray([[0, 0], [1, 0], [1, 1], [0, 1]], np.float64)
    delta = (project(first, corners) - project(second, corners)) * [1.0, 1.0 / aspect]
    distance = np.linalg.norm(delta, axis=1)
    return float(np.nan_to_num(distance, nan=np.inf).max())


def _probe(path: Path) -> list[NDArray[np.uint8]]:
    """Read a few frames spread over the clip."""
    capture = cv2.VideoCapture(str(path))
    try:
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        frames: list[NDArray[np.uint8]] = []
        for index in np.linspace(0, max(0, count - 2), PROBE_FRAMES).astype(int):
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            success, frame = capture.read()
            if success:
                frames.append(np.asarray(frame, np.uint8))
        return frames
    finally:
        capture.release()


def canonical_court_to_image(measured: NDArray[np.float64], aspect: float) -> NDArray[np.float64]:
    """Turn a measured court plane so that its ends read left to right in the image.

    ``measured`` maps an 18 x 9 m court with either orientation. The system names the ends after
    their side in the picture and counts the far sideline first.
    """
    centre = np.asarray([[7.0, 3.0], [11.0, 3.0], [11.0, 6.0], [7.0, 6.0]])
    turns = [
        np.diag([1.0, 1.0, 1.0]),
        np.asarray([[-1.0, 0, 18], [0, -1, 9], [0, 0, 1]]),
        np.asarray([[-1.0, 0, 18], [0, 1, 0], [0, 0, 1]]),
        np.asarray([[1.0, 0, 0], [0, -1, 9], [0, 0, 1]]),
    ]
    for turn in turns:
        matrix = measured @ turn
        x, y = (project(matrix, centre) * [aspect, 1.0]).T
        area = float(x @ np.roll(y, -1) - y @ np.roll(x, -1))
        if area > 0 and x[[0, 3]].mean() < x[[1, 2]].mean():
            return matrix
    message = "the measured court is not visible in this view"
    raise ValueError(message)
