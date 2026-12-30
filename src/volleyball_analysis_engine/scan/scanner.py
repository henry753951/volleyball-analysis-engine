"""Look at continuous media a few times a second and find the rallies in it."""

from __future__ import annotations

import hashlib
import json
import logging
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import closing
from dataclasses import dataclass
from itertools import batched, pairwise
from pathlib import Path
from typing import Any, Literal, Protocol

import cv2
import numpy as np
from numpy.typing import NDArray
from volleyball_monitoring_ai import RallyScanJobRequest, RallyScanResult
from volleyball_monitoring_ai.provider_callback import ProviderResultArtifact

from volleyball_analysis_engine.court.fixed_court import CourtMatch
from volleyball_analysis_engine.perception.background_reader import BackgroundReader

from .rally_finder import find_play
from .rally_signs import (
    SIDE_NAMES,
    ball_place,
    on_marked_court,
    rally_inputs,
    sample_signs,
    side_signs,
)
from .still_camera import keep_court

LOGGER = logging.getLogger(__name__)

# Existing server namespace for player/ball proposals, independent of model weights.
RECIPE = "rally-scan/player-ball-temporal-v1"
RATE_HZ = 5
STEP_US = 1_000_000 // RATE_HZ
SAMPLE_SIZE = (1280, 720)
REMEMBERED_SEGMENTS = 600
LOST_END_US = 1_000_000
CONTEXT_SAMPLES = 42
"""Samples that the model sees together, full batches of it."""
LEAD_US = 1_200_000
TAIL_US = 900_000
CLEAR = 1.0
"""Log odds. On films the model never saw, 97 of 100 servers so clear were the right ones."""
Side = Literal["left", "right"]
Progress = Callable[[float, str], None]


class SampleRunner(Protocol):
    """Shared host runner for sparse, chronologically ordered BGR samples."""

    def sample_frames(self, images: list[NDArray[np.uint8]], fps: float) -> list[dict[str, Any]]:
        """Produce exactly one row per image at the supplied sampling rate."""
        ...


@dataclass(frozen=True, slots=True)
class SourceSegment:
    """One playable media file and the capture range it covers."""

    path: Path | None
    start_us: int
    end_us: int
    key: str | None = None
    """Names the content. Its frames are looked at once; ``path`` may be missing after that."""


@dataclass(frozen=True, slots=True)
class Sample:
    """One BGR image on the source capture timeline."""

    time_us: int
    image: NDArray[np.uint8]


@dataclass(frozen=True, slots=True)
class Observation:
    """The signs of play of one sample. Neither the image nor who the players are is kept."""

    time_us: int
    signs: tuple[float, ...]
    ball: tuple[float, float] | None = None
    cut: bool = False
    """The film shows something else than in the sample before."""
    sides: tuple[float, ...] = (0.0,) * (2 * len(SIDE_NAMES))
    """How the left and the right side stand."""


@dataclass(frozen=True, slots=True)
class RallyCandidate:
    """One detected rally in capture time."""

    start_us: int
    end_us: int
    confidence: float
    serving_side: Side | None = None
    """Who serves, told as soon as the rally begins: it decides the point before."""


def serving_side(left_serves: float) -> Side | None:
    """Tell the side of the server, or nothing when it is not clear."""
    if abs(left_serves) < CLEAR:
        return None
    return "left" if left_serves > 0 else "right"


def find_rallies(
    observations: Sequence[Observation], *, start_us: int, end_us: int
) -> list[RallyCandidate]:
    """Read every unbroken stretch at once; play is never carried through unobserved media."""
    inside = [item for item in observations if start_us <= item.time_us < end_us]
    found: list[RallyCandidate] = []
    begin = 0
    for index in range(1, len(inside) + 1):
        if index < len(inside) and inside[index].time_us - inside[index - 1].time_us <= 2 * STEP_US:
            continue
        stretch, begin = inside[begin:index], index
        lower = max(stretch[0].time_us, found[-1].end_us if found else start_us)
        upper = min(end_us, stretch[-1].time_us + STEP_US)
        times = np.asarray([item.time_us / 1e6 for item in stretch])
        inputs = rally_inputs(
            times,
            np.asarray([item.signs for item in stretch]),
            [item.ball for item in stretch],
            [item.cut for item in stretch],
            np.asarray([item.sides for item in stretch]),
        )
        for rally in find_play(times, inputs):
            first = max(lower, stretch[rally.first].time_us - LEAD_US)
            last = min(upper, stretch[rally.last].time_us + TAIL_US)
            side = serving_side(rally.left_serves)
            found.append(RallyCandidate(first, last, rally.confidence, side))
            lower = last
    return found


def sample_frames(segments: Iterable[SourceSegment]) -> Iterator[Sample]:
    """Decode forward once, converting only the five sampled BGR images per second."""
    for segment in segments:
        if segment.path is None:
            message = "rally scan media was not downloaded"
            raise ValueError(message)
        capture = cv2.VideoCapture(str(segment.path))
        try:
            if not capture.isOpened():
                message = f"cannot open rally scan media {segment.path.name}"
                raise ValueError(message)
            fps = float(capture.get(cv2.CAP_PROP_FPS))
            if not RATE_HZ <= fps <= 240:  # noqa: PLR2004
                message = f"unsupported frame rate {fps:.3f} in {segment.path.name}"
                raise ValueError(message)
            index = 0
            sample = 0
            while capture.grab():
                if index >= round(sample * fps / RATE_HZ):
                    t = segment.start_us + round(index * 1e6 / fps)
                    if t >= segment.end_us:
                        break
                    success, image = capture.retrieve()
                    if not success:
                        message = f"cannot decode rally scan frame in {segment.path.name}"
                        raise ValueError(message)
                    scaled = cv2.resize(image, SAMPLE_SIZE, interpolation=cv2.INTER_AREA)
                    yield Sample(t, np.asarray(scaled, np.uint8))
                    sample += 1
                index += 1
            if not sample:
                message = f"no decodable frame in {segment.path.name}"
                raise ValueError(message)
        finally:
            capture.release()


SeenKey = tuple[str, int, bytes]


def _seen_key(key: str, start_us: int, court: CourtMatch | None) -> SeenKey:
    """Media that was looked at with another court has to be looked at again."""
    return key, start_us, b"" if court is None else court.court_to_image.tobytes()


class RallyScanner:
    """Scan continuous media with the same host runner as the full analysis."""

    def __init__(self, runner: SampleRunner) -> None:
        """Share weights, keeping independent temporal state in each short sample sequence."""
        self.runner = runner
        self._seen: OrderedDict[SeenKey, list[Observation]] = OrderedDict()

    def observe(
        self, frames: Sequence[Sample], court: CourtMatch | None = None
    ) -> list[Observation]:
        """Keep sample times independent of the runner's batch-local frame and shot IDs."""
        rows = self.runner.sample_frames([item.image for item in frames], fps=RATE_HZ)
        rows = keep_court(rows) if court is None else on_marked_court(rows, court)
        signs = sample_signs(rows, 1 / RATE_HZ)
        shots = [row["shot"] for row in rows]
        cuts = [False, *(now != before for before, now in pairwise(shots))]
        return [
            Observation(frame.time_us, tuple(shown), ball_place(row), cut, side_signs(row))
            for frame, shown, row, cut in zip(frames, signs, rows, cuts, strict=True)
        ]

    def has_seen(self, key: str, start_us: int, court: CourtMatch | None = None) -> bool:
        """Tell whether this media can be scanned again without its file."""
        return _seen_key(key, start_us, court) in self._seen

    def _observations(self, segment: SourceSegment, court: CourtMatch | None) -> list[Observation]:
        """Look at a media file once. A match that is followed live asks for it several times."""
        key = None if segment.key is None else _seen_key(segment.key, segment.start_us, court)
        if key is not None and key in self._seen:
            self._seen.move_to_end(key)
            return self._seen[key]
        observations: list[Observation] = []
        batches = batched(sample_frames([segment]), CONTEXT_SAMPLES)
        with closing(BackgroundReader(batches)) as reader:
            for batch in reader:
                observations.extend(self.observe(batch, court))
        last_us = observations[-1].time_us if observations else segment.start_us
        if segment.end_us - last_us > LOST_END_US:
            LOGGER.warning("%s ends %.1f s early", segment.key, (segment.end_us - last_us) / 1e6)
        elif key is not None:
            # A file that could be read only in part is opened again the next time.
            self._seen[key] = observations
            while len(self._seen) > REMEMBERED_SEGMENTS:
                self._seen.popitem(last=False)
        return observations

    def scan(
        self,
        segments: Sequence[SourceSegment],
        report: Progress | None = None,
        court: CourtMatch | None = None,
    ) -> list[RallyCandidate]:
        """Scan continuous coverage and return every rally found in it."""
        if not segments:
            return []
        start_us, end_us = segments[0].start_us, segments[-1].end_us
        observations: list[Observation] = []
        for segment in segments:
            observations.extend(self._observations(segment, court))
            if report is not None:
                done = (segment.end_us - start_us) / (end_us - start_us)
                report(min(0.95, 0.05 + 0.9 * done), "scanning_rallies")
        return find_rallies(observations, start_us=start_us, end_us=end_us)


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
                "serving_side": item.serving_side,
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
