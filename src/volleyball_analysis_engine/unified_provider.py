"""Every-frame analysis provider backed by the host-provided unified perception model."""

from __future__ import annotations

from collections.abc import Generator, Iterator
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path
from time import perf_counter
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from .inference import ProgressReporter
from .model_tracking import ModelTracker
from .multitask_provider import (
    COURT60_KEYPOINT_COUNT,
    COURT_DENSE_EDGE_BASE_PAIRS,
    FrameEvidence,
    VolleyballMultitaskObservationProvider,
)
from .unified_perception import (
    GROUP_SPACING,
    INPUT_HEIGHT,
    INPUT_WIDTH,
    MODEL_RATE_HZ,
    ClipState,
    FramePerception,
    UnifiedPerception,
)

Image = NDArray[np.uint8]
PERSON, BALL = 0, 1
MINIMUM_SCORE = 0.1
DUPLICATE_OVERLAP = 0.75
"""Two person boxes overlapping more than this describe the same player."""
SCORE_CALIBRATION = ((0.0, 0.10, 0.12, 0.60, 0.70, 1.0), (0.0, 0.12, 0.61, 0.71, 0.90, 1.0))
"""The model is right about players at far lower scores than the tracker expects. Every usable
detection may therefore continue a track (0.6), but only a confident one starts a track (0.7).
Measured on fixed-camera footage by counting players on the calibrated court."""
COURT_MIDPOINTS = {(0, 1): 10, (9, 0): 11, (8, 9): 12, (3, 4): 13, (4, 5): 14, (5, 6): 15}
"""Predicted midpoint of each court edge that has one."""


def _court60_matrix() -> NDArray[np.float64]:
    """Express the 60 reported court points through the 17 predicted ones."""
    matrix = np.zeros((COURT60_KEYPOINT_COUNT, 17))
    matrix[:10, :10] = np.eye(10)
    for edge, (first, second) in enumerate(COURT_DENSE_EDGE_BASE_PAIRS):
        middle = COURT_MIDPOINTS.get((first, second))
        for step in range(1, 6):
            row, fraction = 10 + 5 * edge + step - 1, step / 6
            if middle is None:
                matrix[row, first], matrix[row, second] = 1 - fraction, fraction
            elif step <= 3:  # noqa: PLR2004
                matrix[row, first], matrix[row, middle] = 1 - 2 * fraction, 2 * fraction
            else:
                matrix[row, middle], matrix[row, second] = 2 - 2 * fraction, 2 * fraction - 1
    return matrix


COURT60_FROM_17 = _court60_matrix()


def distinct_people(boxes: NDArray[np.float32], scores: NDArray[np.float32]) -> NDArray[np.int64]:
    """Order usable people by score and drop repeated boxes of the same player."""
    kept: list[int] = []
    area = np.prod(np.maximum(boxes[:, 2:] - boxes[:, :2], 0), axis=1)
    for index in np.argsort(-scores, kind="stable"):
        if scores[index] < MINIMUM_SCORE:
            break
        others = boxes[kept]
        low = np.maximum(others[:, :2], boxes[index, :2])
        high = np.minimum(others[:, 2:], boxes[index, 2:])
        shared = np.prod(np.maximum(high - low, 0), axis=1)
        union = np.maximum(area[kept] + area[index] - shared, 1e-12)
        if not np.any(shared / union > DUPLICATE_OVERLAP):
            kept.append(int(index))
    return np.asarray(kept, np.int64)


def to_raw_evidence(item: FramePerception, *, width: int, height: int) -> dict[str, Any]:
    """Translate one frame into the evidence schema shared with the previous model."""
    scale = np.asarray([width, height], np.float32)
    keep = distinct_people(item.boxes, item.scores)
    people = len(keep)
    slots = item.ball_candidates
    box = np.asarray([9 / 1280, 9 / 720], np.float32)
    raw: dict[str, Any] = {
        "labels": np.concatenate([np.full(people, PERSON), np.full(len(slots), BALL)]),
        "scores": np.concatenate(
            [np.interp(item.scores[keep], *SCORE_CALIBRATION), item.ball_scores]
        ),
        "boxes": np.concatenate(
            [
                item.boxes[keep] * np.tile(scale, 2),
                np.concatenate([slots - box, slots + box], 1) * np.tile(scale, 2),
            ]
        ),
        "human_keypoints": item.keypoints[keep] * scale,
        "human_visibility": item.keypoint_scores[keep],
        "action_labels": item.actions[keep].argmax(1),
        "action_scores": item.actions[keep].max(1),
        "person_identities": item.identities[keep],
        "court_valid": item.court_valid,
        "court_keypoints_raw": COURT60_FROM_17 @ item.court_points * scale,
        "court_visibility": np.full(COURT60_KEYPOINT_COUNT, item.court_score),
        "court_combined_score": item.court_score,
    }
    if item.group is not None:
        raw["group_label"] = int(item.group.argmax())
        raw["group_score"] = float(item.group.max())
    return raw


class UnifiedObservationProvider(VolleyballMultitaskObservationProvider):
    """Keep tracking and wire mapping, but take all evidence from the unified model."""

    source_name = "volleyball-unified-v1"
    preprocess_version = "causal-triplet-30hz-v1"
    progress_stage = "volleyball_unified_tracking"

    def __init__(self, perception: UnifiedPerception, **options: Any) -> None:  # noqa: ANN401
        """Share one perception model with the other jobs of this worker."""
        super().__init__(
            sdk_root=perception.root,
            checkpoint=perception.checkpoint,
            batch_size=perception.batch_size,
            **options,
        )
        self.perception = perception

    @property
    def effective_backend(self) -> str:
        """Describe the inference backend for doctor output."""
        return f"volleyball-unified-perception+{self.local_tracker}"

    def validate_assets(self) -> None:
        """Fail before worker registration when model code or weights are absent."""
        self.perception.validate_assets()
        self._validate_tracker()

    def prepare(self, report: ProgressReporter | None = None) -> None:
        """Load the unified model and the run-local tracking encoder once."""
        if self._predictor is not None:
            return
        self.validate_assets()
        if report is not None:
            report(0.01, "loading_volleyball_unified_model")
        model = self.perception.load()
        self._schema_names = ("person", "ball", "court")
        self._action_names = self.perception.action_names
        # Keep the side prefix that stored results already use.
        self._group_names = tuple(
            name.replace("left_", "l_").replace("right_", "r_")
            for name in self.perception.group_names
        )
        self._sdk_version = "2.0"
        if self.warmup:
            blank = np.zeros((INPUT_HEIGHT, INPUT_WIDTH, 3), np.uint8)
            self.perception.infer([(blank, blank, blank)], [0.0], [0], ClipState())
        if self.local_tracker != "model":
            if report is not None:
                report(0.055, "loading_tracking_osnet")
            self._osnet.prepare()
        self._predictor = model
        if report is not None:
            report(0.07, "volleyball_unified_ready")

    def _build_tracker(self, *, fps: float, width: int, height: int) -> Any:  # noqa: ANN401
        """Follow players with what the model itself remembers them by."""
        if self.local_tracker == "model":
            return ModelTracker(fps=fps)
        return super()._build_tracker(fps=fps, width=width, height=height)

    def _identities(
        self, raw: dict[str, Any], people: NDArray[np.int64]
    ) -> NDArray[np.float32] | None:
        return np.asarray(raw["person_identities"], np.float32)[people]

    def _temporal_metadata(self, fps: float) -> dict[str, object]:
        return {
            "temporal_frame_count": 3,
            "temporal_jump_frame": motion_lag(fps),
            "temporal_sampling_mode": "causal",
        }

    def _evidence(
        self, clip_path: Path, fps: float, timing: dict[str, float]
    ) -> Iterator[FrameEvidence]:
        state = ClipState()
        rate = MODEL_RATE_HZ / fps
        cadence = max(1, round(GROUP_SPACING / rate))
        for batch in read_batches(clip_path, size=self.batch_size, lag=motion_lag(fps)):
            started = perf_counter()
            results = self.perception.infer(
                [item[2] for item in batch],
                [item[0] * rate for item in batch],
                [row for row, item in enumerate(batch) if item[0] % cadence == 0],
                state,
            )
            timing["model_seconds"] += perf_counter() - started
            for (index, frame, _triplet), result in zip(batch, results, strict=True):
                height, width = frame.shape[:2]
                raw = to_raw_evidence(result, width=width, height=height)
                yield FrameEvidence(index, frame, width, height, raw)


def motion_lag(fps: float) -> int:
    """Source frames between two motion inputs, matching the training frame rate."""
    return max(1, round(fps / MODEL_RATE_HZ))


Packet = tuple[int, Image, tuple[Image, Image, Image]]


def _read_packets(path: Path, lag: int) -> Generator[Packet]:
    """Decode sequentially; frames before the clip start repeat the first frame."""
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        message = f"unable to open canonical clip {path.name}"
        raise RuntimeError(message)
    history: list[Image] = []
    index = 0
    try:
        while True:
            success, frame = capture.read()
            if not success:
                return
            small = cv2.resize(frame, (INPUT_WIDTH, INPUT_HEIGHT), interpolation=cv2.INTER_AREA)
            history = [*history, np.ascontiguousarray(small[:, :, ::-1], np.uint8)][-2 * lag - 1 :]
            last = len(history) - 1
            triplet = (history[last], history[max(0, last - lag)], history[max(0, last - 2 * lag)])
            yield index, np.asarray(frame, np.uint8), triplet
            index += 1
    finally:
        capture.release()


def read_batches(path: Path, *, size: int, lag: int) -> Iterator[list[Packet]]:
    """Decode the next batches on a thread while the GPU works on the current one."""
    packets = _read_packets(path, lag)

    def following() -> list[Packet]:
        return list(islice(packets, size))

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="unified-decode") as pool:
        pending = [pool.submit(following), pool.submit(following)]
        try:
            while batch := pending.pop(0).result():
                pending.append(pool.submit(following))
                yield batch
        finally:
            for task in pending:
                task.cancel()
            pool.submit(packets.close).result()
