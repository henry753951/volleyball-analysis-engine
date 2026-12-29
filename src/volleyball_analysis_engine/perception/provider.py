"""Adapt a host's per-frame observations to the analysis and Mono pipelines.

The host owns decoding, inference and tracker resets. A row is one source frame, with
one-based frame numbers and a shot identifier that changes at each camera cut.
"""

from __future__ import annotations

import hashlib
import importlib.util
import logging
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import replace
from itertools import groupby
from math import isfinite
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray
from volleyball_monitoring_ai import AIJobRequest

from volleyball_analysis_engine.court.fixed_court import (
    COURT60_WORLD_XY,
    CourtMatch,
    fixed_court_frame,
    project,
)
from volleyball_analysis_engine.court.geometry import COURT_HEIGHT_M, COURT_WIDTH_M
from volleyball_analysis_engine.players.court_roster import settle_shot
from volleyball_analysis_engine.players.track_repair import repair_shot
from volleyball_analysis_engine.records import (
    ActionObservation,
    BallObservation,
    CourtFrame,
    CourtKeypoint,
    GroupActivityObservation,
    PersonPoseObservation,
    PlayerObservation,
)

from .result import InferenceResult, ProgressReporter, normalize_frame_bbox

type Row = Mapping[str, Any]
type Point = tuple[float, float]
type Box = tuple[float, float, float, float]
type Matrix = NDArray[np.float64]
SOURCE = "perframe-v4"
MAX_TRACK = 65_534
MISSING = (-1.0, -1.0, -1.0)
COCO17_KEYPOINT_COUNT = 17
MIN_JOINTS = 4
JOINT_THRESHOLD = 0.3
DETAIL_SCORE = 0.8
# Only playing details qualify. A toss, a run-up and a fake jump are not hits.
CONTACT_LABELS = {
    "serve": "serving",
    "serve reception": "digging",
    "dig": "digging",
    "dive": "digging",
    "free ball": "digging",
    "set": "setting",
    "jump set": "setting",
    "spike": "spiking",
    "block": "blocking",
}
# Only the homography uses a fixed reference image. Boxes, joints and ball centres
# already use the decoded film dimensions. The canonical far sideline has across=0.
REFERENCE = np.diag([1 / 1280, 1 / 720, 1.0])
TO_CENTRED = np.array([[1, 0, -COURT_WIDTH_M / 2], [0, -1, COURT_HEIGHT_M / 2], [0, 0, 1]])
LANDMARKS = np.asarray(COURT60_WORLD_XY, np.float64)


class _Runner(Protocol):
    """Host adapter; its implementation and weights remain outside this distribution."""

    @property
    def checkpoint(self) -> Path:
        """Return the weights used by this runner."""
        ...

    def validate_assets(self) -> None:
        """Check dependencies and files without starting inference."""
        ...

    def prepare(self) -> None:
        """Load the model."""
        ...

    def iter_frames(self, path: Path) -> Iterable[Row]:
        """Yield one row per source frame, in decoding order."""
        ...


def _probability(value: float | None) -> float | None:
    return float(value) if value is not None and isfinite(value) and 0 <= value <= 1 else None


def court_matrix(row: Row) -> Matrix | None:
    """Return the transform from canonical court metres to normalized video coordinates."""
    raw = row.get("court_homography")
    if raw is None:
        return None
    matrix = np.asarray(raw, np.float64)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        return None
    # H and -H represent the same image. Give the centre positive projective depth.
    if not matrix[2, 2] or not np.linalg.det(matrix):
        return None
    return REFERENCE @ (matrix / matrix[2, 2]) @ TO_CENTRED


def _court(matrix: Matrix, frame: int, width: int, height: int) -> CourtFrame | None:
    pixels = project(matrix, LANDMARKS) * (width, height)
    if not np.isfinite(pixels).all():
        return None
    # These are samples of one valid transform, not 60 independent detections.
    return CourtFrame(
        frame_index=frame,
        available=True,
        keypoints=tuple(
            CourtKeypoint(index, (float(u), float(v)), 1.0, COURT60_WORLD_XY[index])
            for index, (u, v) in enumerate(pixels)
        ),
    )


def _ball(row: Row, frame: int, width: int, height: int) -> BallObservation | None:
    ball = row.get("ball")
    if not ball or ball.get("center") is None:
        return None
    x, y = ball["center"]
    if not (0 <= x <= width and 0 <= y <= height):
        return None
    return BallObservation(frame, (x / width, y / height), _probability(ball.get("score")))


def _box(person: Row, width: int, height: int) -> Box | None:
    (left, top), (right, bottom) = person["box"]
    coords = (float(left), float(top), float(right), float(bottom))
    if not all(map(isfinite, coords)):
        return None
    box = normalize_frame_bbox(coords, width=width, height=height)
    return box if box[0] < box[2] and box[1] < box[3] else None


def _foot(person: Row, box: Box, matrix: Matrix | None) -> tuple[Point, Point | None]:
    # The anchor is the ground projection even when the ankles are off the floor.
    ground: Point | None = None
    xy = person.get("court_xy_m")
    anchor = person.get("anchor")
    if xy is not None and all(map(isfinite, xy)):
        ground = (0.5 + xy[0] / COURT_WIDTH_M, 0.5 - xy[1] / COURT_HEIGHT_M)
        if anchor is None and matrix is not None:
            depth = matrix @ (ground[0] * COURT_WIDTH_M, ground[1] * COURT_HEIGHT_M, 1)
            if depth[2] > 0:
                anchor = (float(depth[0] / depth[2]), float(depth[1] / depth[2]))
    if anchor is not None and all(map(isfinite, anchor)):
        return (min(1.0, max(0.0, anchor[0])), min(1.0, max(0.0, anchor[1]))), ground
    return ((box[0] + box[2]) / 2, box[3]), ground


def _pose(person: Row, player: PlayerObservation, width: int, height: int) -> PersonPoseObservation:
    points = person.get("joints2d")
    box = player.frame_bbox
    joints = None
    if points is not None and len(points) == COCO17_KEYPOINT_COUNT:
        # The host row has no joint-level visibility. Use detection confidence for
        # in-frame joints only; never put an off-screen wrist at the picture edge.
        score = player.confidence if player.confidence is not None else 0.0
        joints = tuple(
            (x / width, y / height, score) if 0 <= x <= width and 0 <= y <= height else MISSING
            for x, y in points
        )
    usable = sum(p[2] >= JOINT_THRESHOLD for p in joints or ())
    return PersonPoseObservation(
        player.frame_index,
        player.track_id,
        "DETECTOR",
        box,
        (1.0 / width, 1.0 / height, box[0], box[1]),
        "INFERENCE_FAILED"
        if joints is None
        else "AVAILABLE"
        if usable >= MIN_JOINTS
        else "LOW_QUALITY",
        joints,
    )


def _people(
    result: InferenceResult,
    row: Row,
    frame: int,
    matrix: Matrix | None,
) -> None:
    players: list[PlayerObservation] = []
    poses: list[PersonPoseObservation] = []
    width, height = result.frame_width, result.frame_height
    for person in row["players"]:
        box = _box(person, width, height)
        if box is None:
            continue
        track = int(person["track"])
        if track > MAX_TRACK:
            message = f"too many tracks at frame {frame}"
            raise ValueError(message)
        foot, ground = _foot(person, box, matrix)
        player = PlayerObservation(
            frame,
            track,
            track,
            box,
            foot,
            ground,
            _probability(person.get("score")),
        )
        players.append(player)
        poses.append(_pose(person, player, width, height))
        coarse = person.get("action")
        label = CONTACT_LABELS.get(person.get("detail", ""), coarse)
        if label and not person.get("filled"):
            # The reported probability belongs to the coarse classification. The finer one is
            # surer of the moment of a touch, while the coarse one still says that somebody moves.
            score = _probability(person.get("action_prob")) if label == coarse else DETAIL_SCORE
            result.actions[frame, track] = ActionObservation(frame, track, label, score)
    result.players[frame] = tuple(players)
    result.poses[frame] = tuple(poses)


def _repaired(rows: list[Row], fps: float) -> list[dict[str, int]]:
    """Give every player one track for the whole shot; return the tracks of each shot."""
    tracks: list[dict[str, int]] = []
    following = 1
    for _shot, group in groupby(rows, key=lambda row: row.get("shot")):
        first, shot = following, list(group)
        repair_shot(shot, fps, first)
        following = settle_shot(shot, fps, first)
        tracks.append({str(track): track for track in range(first, following)})
    return tracks


def _add_ball(result: InferenceResult, row: Row, index: int) -> None:
    ball = _ball(row, index, result.frame_width, result.frame_height)
    if ball is not None:
        result.balls[index] = ball


def rows_to_inference(
    rows: Iterable[Row],
    *,
    width: int,
    height: int,
    fps: float,
    court: CourtMatch | None = None,
) -> InferenceResult:
    """Convert the whole clip without loading any model or altering its frame count."""
    if width <= 0 or height <= 0 or not isfinite(fps) or fps <= 0:
        message = "per-frame observations need positive dimensions and a valid frame rate"
        raise ValueError(message)
    starts: list[int] = []
    rows = list(rows)
    identities = _repaired(rows, fps)
    groups: set[str] = set()
    previous_shot = None
    result = InferenceResult({}, {}, {}, {}, 0, width, height, fps)
    for index, row in enumerate(rows):
        if row.get("frame", index + 1) != index + 1:
            message = f"expected one-based source frame {index + 1}"
            raise ValueError(message)
        if not starts or row.get("shot") != previous_shot:
            previous_shot = row.get("shot")
            starts.append(index)
        matrix = court_matrix(row)
        if court is not None:
            result.courts[index] = fixed_court_frame(court, index, width=width, height=height)
        elif matrix is not None and (seen := _court(matrix, index, width, height)):
            result.courts[index] = seen
        _people(result, row, index, matrix)
        _add_ball(result, row, index)
        result.touch_chances[index] = float(row.get("hit", 0.0))
        if group := row.get("group"):
            groups.add(group)
            result.group_activities[index] = GroupActivityObservation(
                index,
                group,
                _probability(row.get("group_prob")),
            )
    if not starts:
        message = "per-frame inference returned an empty clip"
        raise ValueError(message)
    result.metadata.update(
        detector=SOURCE,
        tracker="perframe-repaired",
        ground_source="perframe" if court is None else "marked",
        court_detector=f"{SOURCE}-court60" if court is None else f"fixed-camera:{court.name}",
        action_source=SOURCE,
        group_activity_source=SOURCE,
        detector_stride=1,
        pose_confidence_source="person_detection",
        shot_starts=starts,
        shot_track_ids=identities,
        source="canonical_clip_inference",
        group_activity_taxonomy={
            "namespace": SOURCE,
            "version": "2",
            "labels": sorted(groups),
            "consumer_status": "stored_not_interpreted",
        },
    )
    return replace(result, frame_count=len(result.players))


class MotionRecorder(Protocol):
    """Optional host-side recording of the exact same forward pass."""

    def iter_for_job(self, path: Path, job: AIJobRequest) -> Iterable[Row]:
        """Yield the analysis rows while collecting their masks."""
        ...

    def finish(self, job: AIJobRequest, result: InferenceResult) -> None:
        """Commit the matching sidecar once all frames validate."""
        ...

    def discard(self, job: AIJobRequest) -> None:
        """Release per-job temporary state."""
        ...


class MovableRecorder(MotionRecorder, Protocol):
    """A recording that begins in one process and ends in another."""

    def hand_over(self, job: AIJobRequest) -> Any:  # noqa: ANN401
        """Give up a recording that another process will finish; return what it needs for that."""
        ...

    def take_over(self, state: Any, rows: list[Row]) -> None:  # noqa: ANN401
        """Go on with a recording from another process; `rows` are those of this one."""
        ...


def motion_recorder(runner: _Runner, spool: Path | None) -> MovableRecorder | None:
    """Load an operator-mounted adapter only on an explicitly configured host."""
    if spool is None:
        return None
    spec = importlib.util.spec_from_file_location(
        "volley_motion_adapter", "/opt/volley-motion/adapter.py"
    )
    if spec is None or spec.loader is None:
        message = "Missing motion recorder module"
        raise ImportError(message)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.wrap(runner, spool)


class PerframeObservationProvider:
    """Produce job-aligned observations through a persistent injected runner."""

    source_name = SOURCE
    effective_backend = "perframe-causal"

    def __init__(self, runner: _Runner, recorder: MotionRecorder | None = None) -> None:
        """Store the host adapter without loading it."""
        self.runner = runner
        self.recorder = recorder
        self.checkpoint = runner.checkpoint
        self._digest: str | None = None
        self._card = Lock()

    def validate_assets(self) -> None:
        """Verify the host dependencies and checkpoint before taking a lease."""
        self.runner.validate_assets()
        if not self.checkpoint.is_file():
            message = f"missing per-frame checkpoint: {self.checkpoint}"
            raise FileNotFoundError(message)

    def prepare(self, report: ProgressReporter | None = None) -> None:
        """Prepare the host once and fingerprint the pose recipe."""
        if self._digest is None:
            self.validate_assets()
            if report:
                report(0.01, "loading_perframe")
            self.runner.prepare()
            with self.checkpoint.open("rb") as stream:
                self._digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if report:
                report(0.07, "perframe_ready")

    def infer(
        self,
        clip_path: Path,
        job: AIJobRequest,
        report: ProgressReporter,
        court: CourtMatch | None = None,
    ) -> InferenceResult:
        """Consume exactly one observation per canonical frame.

        One clip at a time has the card. What follows needs no card, so the next clip starts then.
        """
        started = perf_counter()
        self.prepare(report)
        ready = perf_counter()
        video = job.clip.video
        fps = video.fps.num / video.fps.den
        count = int(video.total_frames)
        if count < 1:
            message = "a canonical clip must contain at least one frame"
            raise ValueError(message)

        recorder = self.recorder

        def observe() -> Iterator[Row]:
            rows = (
                recorder.iter_for_job(clip_path, job)
                if recorder
                else self.runner.iter_frames(clip_path)
            )
            for number, row in enumerate(rows, 1):
                if number % max(1, round(fps)) == 0 or number == count:
                    report(0.08 + 0.62 * min(1.0, number / count), "perframe_tracking")
                yield row

        try:
            with self._card:
                begun = perf_counter()
                rows = list(observe())
            watched = perf_counter()
            result = rows_to_inference(
                rows, width=video.width, height=video.height, fps=fps, court=court
            )
            if result.frame_count != count:
                message = f"decoded frame count mismatch: job={count}, decoded={result.frame_count}"
                raise ValueError(message)
            if recorder:
                try:
                    recorder.finish(job, result)
                except (OSError, ValueError, RuntimeError):
                    logging.getLogger(__name__).exception(
                        "Motion export failed for job %s", job.ai_job_id
                    )
        finally:
            if recorder:
                recorder.discard(job)
        result.metadata.update(
            checkpoint_sha256=self._digest,
            person_pose_recipe={
                "namespace": f"{SOURCE}:{self._digest}:coco17",
                "model_name": SOURCE,
                "checkpoint_sha256": self._digest,
                "preprocess_version": "perframe-ground-anchor-v1",
                "keypoint_layout": "COCO_17",
                "coordinate_space": "NORMALIZED_VIDEO",
            },
            timing={
                "model_load_seconds": ready - started,
                "queue_seconds": begun - ready,
                "clip_inference_seconds": watched - begun,
                "finish_seconds": perf_counter() - watched,
                "frames": count,
                "source_fps": fps,
            },
        )
        return result
