"""Find rally START/END candidates in continuous footage.

A frozen perception network reports players, individual actions and the ball five times per
second. A small tree ensemble trained on operator-marked rallies turns that motion into a rally
probability, and a two-state decoder turns the probability into disjoint segments.

The perception code and weights are host-provided (``VOLLYAI_RALLY_SCAN_ROOT``); they are never
part of this repository or its image.
"""

from __future__ import annotations

import hashlib
import importlib
import json
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray
from volleyball_monitoring_ai import RallyScanJobRequest, RallyScanResult
from volleyball_monitoring_ai.provider_callback import ProviderResultArtifact

from .unified_perception import INPUT_HEIGHT, INPUT_WIDTH, UnifiedPerception

RECIPE = "rally-scan/player-ball-temporal-v1"
RATE_HZ = 5
MOTION_STEP_SECONDS = 1 / 30
PERSON_THRESHOLD = 0.15
CONTEXT_WINDOWS = ((-3, -1), (-1, 0), (0, 1), (1, 3), (3, 6), (-6, -3), (-2, 2))
SWITCH_COST = 6.0
MINIMUM_RALLY_SECONDS = 3.0
FEATURE_COUNT = 31
REMEMBERED_SEGMENTS = 600

FloatArray = NDArray[np.float32]
Progress = Callable[[float, str], None]


@dataclass(frozen=True, slots=True)
class SourceSegment:
    """One playable media file and the capture range it covers."""

    path: Path | None
    start_us: int
    end_us: int
    key: str | None = None
    """Names the content. Its frames are looked at once; ``path`` may be missing after that."""


@dataclass(frozen=True, slots=True)
class FrameTriplet:
    """A sampled frame with the two source frames that precede it by 1/30 s each."""

    time_us: int
    image: NDArray[np.uint8]
    previous: NDArray[np.uint8]
    before: NDArray[np.uint8]


@dataclass(frozen=True, slots=True)
class Observation:
    """Perception of one sampled frame in 1024x576 pixels."""

    time_us: int
    boxes: FloatArray
    actions: FloatArray
    ball: FloatArray
    ball_score: float


@dataclass(frozen=True, slots=True)
class RallyCandidate:
    """One detected rally in capture time."""

    start_us: int
    end_us: int
    confidence: float


class RallyClassifier:
    """Numpy evaluation of the exported gradient-boosted trees (no pickle, no scikit-learn)."""

    def __init__(self, path: Path) -> None:
        """Load trees and the boundary offsets fitted with them."""
        with np.load(path, allow_pickle=False) as data:
            self.recipe = str(data["recipe"])
            if self.recipe != RECIPE:
                message = f"rally classifier recipe {self.recipe!r} does not match {RECIPE!r}"
                raise ValueError(message)
            self.nodes = {
                name: data[name]
                for name in ("feature", "threshold", "left", "right", "value", "leaf")
            }
            self.roots = data["roots"]
            self.ensemble = data["ensemble"]
            self.baselines = data["baselines"]
            self.start_offset, self.end_offset = (float(item) for item in data["offsets"])

    def probability(self, features: FloatArray) -> NDArray[np.float64]:
        """Average the rally probability of every ensemble member."""
        rows = np.arange(len(features))
        raw = np.repeat(self.baselines[:, None], len(features), axis=1).astype(np.float64)
        for root, member in zip(self.roots, self.ensemble, strict=True):
            node = np.full(len(features), root)
            while not self.nodes["leaf"][node].all():
                active = ~self.nodes["leaf"][node]
                current = node[active]
                go_left = (
                    features[rows[active], self.nodes["feature"][current]]
                    <= self.nodes["threshold"][current]
                )
                node[active] = np.where(
                    go_left, self.nodes["left"][current], self.nodes["right"][current]
                )
            raw[member] += self.nodes["value"][node]
        return (1.0 / (1.0 + np.exp(-raw))).mean(axis=0)


def frame_features(observations: Sequence[Observation]) -> FloatArray:
    """Describe player motion, actions and the ball relative to player height."""
    rows: list[NDArray[np.float64]] = []
    previous: Observation | None = None
    for item in observations:
        boxes = item.boxes.astype(np.float64)
        count = len(boxes)
        centers = (boxes[:, :2] + boxes[:, 2:]) / 2
        height = float(np.median(boxes[:, 3] - boxes[:, 1])) if count else 40.0
        speed = np.zeros(1)
        rise = np.zeros(1)
        if previous is not None and count and len(previous.boxes):
            old = (previous.boxes[:, :2] + previous.boxes[:, 2:]).astype(np.float64) / 2
            distance = np.linalg.norm(centers[:, None] - old[None], axis=-1)
            nearest = distance.argmin(axis=1)
            moved = distance.min(axis=1)
            matched = moved < height * 0.9
            if matched.any():
                speed = moved[matched] / height
                rise = (old[nearest, 1] - centers[:, 1])[matched] / height
        actions = item.actions.astype(np.float64) if count else np.zeros((1, 9))
        spread = centers.std(axis=0) / height if count else np.zeros(2)
        gap = 0.0
        if count > 1:
            pairs = np.linalg.norm(centers[:, None] - centers[None], axis=-1)
            pairs += np.eye(count) * 1e6
            gap = float(np.median(pairs.min(axis=1))) / height
        ball = item.ball.astype(np.float64)
        ball_speed = (
            0.0
            if previous is None
            else float(np.linalg.norm(ball - previous.ball.astype(np.float64))) / height
        )
        above = (float(np.median(boxes[:, 1])) - ball[1]) / height if count else 0.0
        inside = float(
            count > 0 and centers[:, 0].min() - height < ball[0] < centers[:, 0].max() + height
        )
        rows.append(
            np.concatenate(
                [
                    [count, speed.mean(), np.sort(speed)[-3:].mean(), rise.max()],
                    actions.max(axis=0),
                    actions.sum(axis=0),
                    spread,
                    [
                        gap,
                        min(ball_speed, 8.0),
                        item.ball_score,
                        above,
                        inside,
                        min(ball_speed, 3.0) * item.ball_score * inside,
                    ],
                    [0.0],
                ]
            )
        )
        previous = item
    if not rows:
        return np.zeros((0, FEATURE_COUNT), np.float32)
    return np.asarray(rows, np.float32)


def grid_features(observations: Sequence[Observation], *, start_us: int, end_us: int) -> FloatArray:
    """Place frame features on a fixed 5 Hz grid; missing media repeats the last value."""
    step_us = 1_000_000 // RATE_HZ
    size = max(1, -(-(end_us - start_us) // step_us))
    frames = frame_features(observations)
    grid = np.zeros((size, FEATURE_COUNT), np.float32)
    cells = np.asarray([(item.time_us - start_us) // step_us for item in observations], np.int64)
    for cell in range(size):
        inside = cells == cell
        if inside.any():
            grid[cell] = frames[inside].mean(axis=0)
        elif cell:
            grid[cell] = grid[cell - 1]
    return grid


def temporal_context(grid: FloatArray) -> FloatArray:
    """Append mean features over windows up to six seconds before and after each cell."""
    size = len(grid)
    total = np.vstack([np.zeros((1, grid.shape[1])), np.cumsum(grid, axis=0, dtype=np.float64)])
    index = np.arange(size)
    parts: list[NDArray[Any]] = [grid]
    for first, last in CONTEXT_WINDOWS:
        low = np.clip(index + first * RATE_HZ, 0, size - 1)
        high = np.maximum(np.clip(index + last * RATE_HZ + 1, 1, size), low + 1)
        parts.append((total[high] - total[low]) / (high - low)[:, None])
    return np.hstack(parts).astype(np.float32)


def decode_segments(probability: NDArray[np.float64]) -> list[tuple[int, int]]:
    """Best two-state path with a fixed cost per switch, as half-open grid ranges."""
    clipped = np.clip(probability, 0.02, 0.98)
    evidence = np.log(clipped / (1 - clipped))
    score = np.zeros(2)
    back = np.zeros((len(evidence), 2), np.int64)
    for index, value in enumerate(evidence):
        options = score[None, :] - SWITCH_COST * (1 - np.eye(2))
        back[index] = options.argmax(axis=1)
        score = options.max(axis=1) + np.asarray([0.0, value])
    state = np.zeros(len(evidence), np.int64)
    if len(state):
        state[-1] = int(score.argmax())
    for index in range(len(evidence) - 1, 0, -1):
        state[index - 1] = back[index, state[index]]
    edges = np.diff(np.concatenate([[0], state, [0]]))
    ranges = zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True)
    minimum = MINIMUM_RALLY_SECONDS * RATE_HZ
    return [(int(start), int(end)) for start, end in ranges if end - start >= minimum]


def find_rallies(
    observations: Sequence[Observation],
    classifier: RallyClassifier,
    *,
    start_us: int,
    end_us: int,
) -> list[RallyCandidate]:
    """Turn observations into ordered, disjoint rallies in capture time."""
    if not observations:
        return []
    grid = grid_features(observations, start_us=start_us, end_us=end_us)
    probability = classifier.probability(temporal_context(grid))
    step_us = 1_000_000 // RATE_HZ
    rallies: list[RallyCandidate] = []
    previous_end = start_us
    for first, last in decode_segments(probability):
        begin = start_us + first * step_us + round(classifier.start_offset * 1e6)
        finish = start_us + last * step_us + round(classifier.end_offset * 1e6)
        begin, finish = max(begin, previous_end), min(finish, end_us)
        if finish - begin < MINIMUM_RALLY_SECONDS * 1e6:
            continue
        rallies.append(RallyCandidate(begin, finish, float(probability[first:last].mean())))
        previous_end = finish
    return rallies


def sample_frames(segments: Iterable[SourceSegment]) -> Iterator[FrameTriplet]:
    """Decode each file once and keep five triplets per second."""
    next_us = -1
    step_us = 1_000_000 // RATE_HZ
    for segment in segments:
        if segment.path is None:
            message = "rally scan media was not downloaded"
            raise ValueError(message)
        capture = cv2.VideoCapture(str(segment.path))
        if not capture.isOpened():
            message = f"cannot open rally scan media {segment.path.name}"
            raise ValueError(message)
        try:
            fps = float(capture.get(cv2.CAP_PROP_FPS))
            if not 10 <= fps <= 240:  # noqa: PLR2004
                message = f"unsupported frame rate {fps:.3f} in {segment.path.name}"
                raise ValueError(message)
            stride = max(1, round(MOTION_STEP_SECONDS * fps))
            history: list[NDArray[np.uint8]] = []
            index = -1
            decoded = 0
            next_us = max(next_us, segment.start_us)
            while capture.grab():
                index += 1
                time_us = segment.start_us + round(index * 1e6 / fps)
                # Only frames that belong to an upcoming triplet are converted and resized.
                lead = round((next_us - segment.start_us) * fps / 1e6) - index
                target = max(lead, 0)
                if target % stride or target // stride > 2:  # noqa: PLR2004
                    continue
                success, frame = capture.retrieve()
                if not success:
                    continue
                decoded += 1
                image = cv2.resize(frame, (INPUT_WIDTH, INPUT_HEIGHT), interpolation=cv2.INTER_AREA)
                history = [*history[-2:], np.asarray(image[:, :, ::-1], np.uint8)]
                if target:
                    continue
                padded = [history[0]] * (3 - len(history)) + history
                yield FrameTriplet(time_us, padded[2], padded[1], padded[0])
                history = []
                next_us += step_us
            if decoded == 0:
                message = f"no decodable frame in {segment.path.name}"
                raise ValueError(message)
        finally:
            capture.release()


class RallyScanner:
    """Own the perception model and run whole scan jobs."""

    def __init__(
        self,
        root: Path,
        *,
        device: str,
        batch_size: int = 8,
        perception: UnifiedPerception | None = None,
    ) -> None:
        """Keep paths only; weights are loaded by the first job and may be shared."""
        self.root = root
        self.device = device
        self.batch_size = batch_size
        self.perception = perception or UnifiedPerception(root, device=device)
        self._classifier: RallyClassifier | None = None
        self._seen: OrderedDict[tuple[str, int], list[Observation]] = OrderedDict()

    @property
    def classifier(self) -> RallyClassifier:
        """Load the trained rally classifier once."""
        if self._classifier is None:
            self._classifier = RallyClassifier(self.root / "rally_classifier.npz")
        return self._classifier

    def _load(self) -> Any:  # noqa: ANN401
        return self.perception.load()

    def observe(self, frames: Sequence[FrameTriplet]) -> list[Observation]:
        """Run perception on independent frames; no temporal state crosses a batch."""
        import torch

        model: Any = self._load()
        inference: Any = importlib.import_module("causal_multitask.inference")

        def stack(arrays: list[NDArray[np.uint8]]) -> Any:  # noqa: ANN401
            batch: Any = torch.from_numpy(np.stack(arrays)).to(self.device)  # pyright: ignore[reportUnknownMemberType]
            return batch.permute(0, 3, 1, 2).contiguous()

        size = len(frames)
        image = stack([item.image for item in frames])
        motion = torch.stack(
            (stack([item.previous for item in frames]), stack([item.before for item in frames])),
            dim=1,
        )
        times = torch.full((size, 1), 13.0, device=self.device)
        with (
            torch.inference_mode(),
            torch.autocast(torch.device(self.device).type, dtype=torch.bfloat16),
        ):
            output, states, level, _, _, _ = model._perceive(image, motion, times, size)
            model._decode_balls(level, output, times, size, 1, (INPUT_HEIGHT, INPUT_WIDTH))
            output = model._frame_heads(output, states, None)
            result: dict[str, Any] = inference.postprocess_frame(
                output, (INPUT_WIDTH, INPUT_HEIGHT), person_threshold=PERSON_THRESHOLD
            )
            rows = torch.arange(size, device=image.device)[:, None]
            query = result["query_indices"]
            prior = torch.log(torch.tensor(inference.ACTION_COUNTS, device=image.device).float())
            actions = (output["pred_actions"].float()[rows, query] + prior).softmax(-1)
            actions = actions * output["pred_actionness"].float()[rows, query].sigmoid().reshape(
                size, -1, 1
            )
        valid = result["person_valid"].cpu().numpy()
        boxes = result["person_boxes"].float().cpu().numpy()
        actions = actions.cpu().numpy()
        ball = result["ball_xy"].float().cpu().numpy()
        score = result["ball_score"].float().reshape(size).cpu().numpy()
        return [
            Observation(
                time_us=item.time_us,
                boxes=boxes[index][valid[index]],
                actions=actions[index][valid[index]],
                ball=ball[index],
                ball_score=float(score[index]),
            )
            for index, item in enumerate(frames)
        ]

    def has_seen(self, key: str, start_us: int) -> bool:
        """Tell whether this media can be scanned again without its file."""
        return (key, start_us) in self._seen

    def _observations(self, segment: SourceSegment) -> list[Observation]:
        """Look at a media file once. A match that is followed live asks for it several times."""
        key = None if segment.key is None else (segment.key, segment.start_us)
        if key is not None and key in self._seen:
            self._seen.move_to_end(key)
            return self._seen[key]
        observations: list[Observation] = []
        batch: list[FrameTriplet] = []
        for frame in sample_frames([segment]):
            batch.append(frame)
            if len(batch) == self.batch_size:
                observations.extend(self.observe(batch))
                batch.clear()
        if batch:
            observations.extend(self.observe(batch))
        if key is not None:
            self._seen[key] = observations
            while len(self._seen) > REMEMBERED_SEGMENTS:
                self._seen.popitem(last=False)
        return observations

    def scan(
        self, segments: Sequence[SourceSegment], report: Progress | None = None
    ) -> list[RallyCandidate]:
        """Scan continuous coverage and return every rally found in it."""
        start_us, end_us = segments[0].start_us, segments[-1].end_us
        observations: list[Observation] = []
        for segment in segments:
            observations.extend(self._observations(segment))
            if report is not None:
                done = (segment.end_us - start_us) / (end_us - start_us)
                report(min(0.95, 0.05 + 0.9 * done), "scanning_rallies")
        return find_rallies(observations, self.classifier, start_us=start_us, end_us=end_us)


def build_rally_scan_artifact(
    request: RallyScanJobRequest, rallies: Sequence[RallyCandidate]
) -> ProviderResultArtifact:
    """Report only rallies centred inside the core range owned by this job."""
    core_start, core_end = int(request.core_start_us), int(request.core_end_us)
    body: dict[str, Any] = {
        "schema_version": "1.0.0",
        "provider_job_id": request.provider_job_id,
        "scan_run_id": request.scan_run_id,
        "recipe_namespace": request.recipe_namespace,
        "core_start_us": request.core_start_us,
        "core_end_us": request.core_end_us,
        "proposals": [
            {
                "start_capture_time_us": str(item.start_us),
                "end_capture_time_us": str(item.end_us),
                "confidence_permille": round(item.confidence * 1000),
            }
            for item in rallies
            if core_start <= (item.start_us + item.end_us) // 2 < core_end
        ],
    }
    canonical = json.dumps(body, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    digest = hashlib.sha256(canonical.encode()).hexdigest()
    result = RallyScanResult.model_validate({**body, "content_sha256": digest})
    return ProviderResultArtifact(
        part_name="rally_scan_result",
        kind="RALLY_SCAN_RESULT",
        schema_version="1.0.0",
        content_type="application/json",
        data=json.dumps(result.model_dump(mode="json"), separators=(",", ":")).encode(),
        filename="rally-scan-result.json",
    )
