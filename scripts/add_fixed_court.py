"""Add one measured fixed camera to the court library.

The calibration file holds ``cameras.<view>`` with ``intrinsic`` and a 3 x 4 ``extrinsic``. World
coordinates are metres with the short court side on X (0-9), the long side on Y (0-18) and the
floor at Z = 0. Only image features and court points are stored, never a picture.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from volleyball_analysis_engine.court.fixed_court import (
    background_features,
    canonical_court_to_image,
)

BACKGROUND_FRAMES = 15
MAXIMUM_PLANE_ERROR = 6.0


def fit_distorted_plane(
    intrinsic: np.ndarray, extrinsic: np.ndarray, distortion: np.ndarray, size: tuple[int, int]
) -> tuple[np.ndarray, float]:
    """Fit the best plane mapping to the visible court as the lens really shows it."""
    long, short = np.meshgrid(np.linspace(0, 18, 37), np.linspace(0, 9, 19))
    court = np.column_stack([long.ravel(), short.ravel()])
    world = np.column_stack([court[:, 1], court[:, 0], np.zeros(len(court))])
    depth = world @ extrinsic[2, :3] + extrinsic[2, 3]
    rotation, _ = cv2.Rodrigues(extrinsic[:, :3])
    pixels, _ = cv2.projectPoints(world, rotation, extrinsic[:, 3], intrinsic, distortion)
    pixels = pixels.reshape(-1, 2)
    visible = (depth > 0) & np.all((pixels >= 0) & (pixels <= size), axis=1)
    plane, _ = cv2.findHomography(court[visible], pixels[visible])
    mapped = cv2.perspectiveTransform(court[visible][None], plane)[0]
    return plane, float(np.linalg.norm(mapped - pixels[visible], axis=1).max())


def main() -> None:
    """Write ``<library>/<name>.npz`` from one clip and one calibration view."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--view", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--library", type=Path, required=True)
    arguments = parser.parse_args()

    capture = cv2.VideoCapture(str(arguments.clip))
    count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    frames: list[np.ndarray] = []
    for index in np.linspace(0, count - 2, BACKGROUND_FRAMES).astype(int):
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        success, frame = capture.read()
        if success:
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    capture.release()
    # The median over the clip removes everybody who moves.
    background = np.median(np.stack(frames), axis=0).astype(np.uint8)
    height, width = background.shape

    camera = json.loads(arguments.calibration.read_text())["cameras"][arguments.view]
    intrinsic = np.asarray(camera["intrinsic"], float)
    extrinsic = np.asarray(camera["extrinsic"], float)
    plane = intrinsic @ extrinsic[:, [1, 0, 3]]
    distortion = np.asarray(camera["distortion"], float).ravel()
    if np.any(distortion):
        plane, error = fit_distorted_plane(intrinsic, extrinsic, distortion, (width, height))
        print(f"lens distortion absorbed by the court plane, largest error {error:.1f} px")
        if error > MAXIMUM_PLANE_ERROR:
            parser.error("lens distortion is too strong for a planar court mapping")
    measured = np.diag([1 / width, 1 / height, 1.0]) @ plane
    points, descriptors = background_features(background)
    arguments.library.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        arguments.library / f"{arguments.name}.npz",
        points=points,
        descriptors=descriptors.astype(np.uint8),
        court_to_image=canonical_court_to_image(measured, width / height),
    )
    print(arguments.name, "features", len(points))


if __name__ == "__main__":
    main()
