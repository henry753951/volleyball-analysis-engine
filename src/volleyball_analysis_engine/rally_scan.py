"""Find provisional rally boundaries from sparse per-frame ball and player observations."""

from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import closing
from dataclasses import dataclass
from itertools import batched
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np
from numpy.typing import NDArray
from volleyball_monitoring_ai import RallyScanJobRequest, RallyScanResult
from volleyball_monitoring_ai.provider_callback import ProviderResultArtifact

from .background_reader import BackgroundReader

# Existing server namespace for player/ball proposals, independent of model weights.
RECIPE = "rally-scan/player-ball-temporal-v1"
RATE_HZ = 5
STEP_US = 1_000_000 // RATE_HZ
SAMPLE_SIZE = (1280, 720)
REMEMBERED_SEGMENTS = 600
MIN_PLAYERS = 4
MIN_SCORE = 0.5
MIN_FLIGHT_SAMPLES = 3
MIN_RETURN_SAMPLES = 2
MIN_TRAVEL = 0.04
MAX_OCCLUSION_US = 1_800_000
REPLAY_WINDOW_US = 12_000_000
JOIN_GAP_US = 2_000_000
LEAD_US = 1_400_000
TAIL_US = 1_200_000
LIVE_PHASES = frozenset({"serve", "receive", "set", "spike", "block", "off the body"})
PLAY_SKILLS = frozenset({"receiving", "setting", "spiking", "blocking"})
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
    """Cache only the sparse play cues, never the image, player IDs or skeletons."""

    time_us: int
    strike: bool = False
    phase: str = ""
    score: float = 0.0
    x: float = 0.0
    y: float = 0.0
    cut: bool = False
    court: bool = False


@dataclass(frozen=True, slots=True)
class RallyCandidate:
    """One detected rally in capture time."""

    start_us: int
    end_us: int
    confidence: float


def observation(time_us: int, row: dict[str, Any], *, cut: bool = False) -> Observation:
    """Require a visible team and a live ball. A group serve label can persist during a break."""
    players = [p for p in row["people"] if p.get("role") == "player"]
    if len(players) < MIN_PLAYERS:
        return Observation(time_us, cut=cut)
    strike = any(
        p.get("detail") in {"serve", "serve run-up"} or p.get("skill") in PLAY_SKILLS
        for p in players
    )
    ball = row.get("ball")
    if ball and ball.get("phase") in LIVE_PHASES and MIN_SCORE <= ball["score"] <= 1:
        x, y = ball["center"]
        width, height = SAMPLE_SIZE
        if 0 <= x <= width and 0 <= y <= height:
            return Observation(
                time_us,
                strike,
                ball["phase"],
                ball["score"],
                x / width,
                y / height,
                cut,
                row.get("court_homography") is not None,
            )
    return Observation(time_us, strike, cut=cut)


def _candidate(
    flight: list[Observation], *, strike: bool, start_us: int, end_us: int
) -> RallyCandidate | None:
    """Reject stationary balls, isolated flashes and balls being returned between points."""
    if len(flight) < MIN_FLIGHT_SAMPLES:
        return None
    if not strike and sum(item.phase != "serve" for item in flight) < MIN_RETURN_SAMPLES:
        return None
    x, y = [item.x for item in flight], [item.y for item in flight]
    if max(max(x) - min(x), max(y) - min(y)) < MIN_TRAVEL:
        return None
    begin = max(start_us, flight[0].time_us - LEAD_US)
    finish = min(end_us, flight[-1].time_us + TAIL_US)
    if finish <= begin:
        return None
    # This is the mean observed ball confidence, not a calibrated boundary probability.
    return RallyCandidate(begin, finish, sum(item.score for item in flight) / len(flight))


@dataclass(frozen=True, slots=True)
class _Exchange:
    candidate: RallyCandidate
    wide: bool
    samples: int


def _append_exchange(
    accepted: list[_Exchange], found: RallyCandidate, flight: list[Observation], shot_start: int
) -> None:
    """Suppress close-up replays and bridge long ball loss within an uninterrupted wide shot."""
    count = len(flight)
    wide = sum(item.court for item in flight) * 2 >= count
    if accepted and accepted[-1].wide:
        prior = accepted[-1]
        gap = found.start_us - prior.candidate.end_us
        # A feed without court calibration must still be able to propose rallies.
        if not wide and gap < REPLAY_WINDOW_US:
            return
        if (
            wide
            and prior.candidate.start_us >= shot_start
            and gap <= JOIN_GAP_US
            and flight[0].phase != "serve"
        ):
            score = (prior.candidate.confidence * prior.samples + found.confidence * count) / (
                prior.samples + count
            )
            found = RallyCandidate(prior.candidate.start_us, found.end_us, score)
            accepted.pop()
            count += prior.samples
    accepted.append(_Exchange(found, wide, count))


def find_rallies(
    observations: Sequence[Observation], *, start_us: int, end_us: int
) -> list[RallyCandidate]:
    """Bridge brief occlusions, but never carry play through a cut or unobserved media."""
    accepted: list[_Exchange] = []
    flight: list[Observation] = []
    recent_strike: int | None = None
    strike = False
    previous: int | None = None
    shot_start = start_us

    def flush(upper: int) -> None:
        nonlocal strike
        lower = max(shot_start, accepted[-1].candidate.end_us) if accepted else shot_start
        found = _candidate(flight, strike=strike, start_us=lower, end_us=upper)
        if found:
            _append_exchange(accepted, found, flight, shot_start)
        flight.clear()
        strike = False

    for item in observations:
        t = item.time_us
        if not start_us <= t < end_us:
            continue
        if previous is not None and (item.cut or t - previous > 2 * STEP_US):
            flush(min(t, previous + STEP_US))
            recent_strike, shot_start = None, t
        elif flight and t - flight[-1].time_us > MAX_OCCLUSION_US:
            flush(t)
        previous = t
        if item.strike:
            recent_strike = t
        if item.phase:
            flight.append(item)
            if recent_strike is not None and t - recent_strike <= LEAD_US:
                strike = True
    flush(end_us)
    return [entry.candidate for entry in accepted]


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


class RallyScanner:
    """Scan continuous media with the same host runner as the full analysis."""

    def __init__(self, runner: SampleRunner, *, batch_size: int = 8) -> None:
        """Share weights, keeping independent temporal state in each short sample sequence."""
        if batch_size < 1:
            message = "rally scan batch size must be positive"
            raise ValueError(message)
        self.runner = runner
        self.batch_size = batch_size
        self._seen: OrderedDict[tuple[str, int], list[Observation]] = OrderedDict()

    def observe(self, frames: Sequence[Sample]) -> list[Observation]:
        """Keep sample times independent of the runner's batch-local frame and shot IDs."""
        rows = self.runner.sample_frames([item.image for item in frames], fps=RATE_HZ)
        return [
            observation(
                frame.time_us,
                row,
                cut=index > 0 and rows[index - 1].get("shot") != row.get("shot"),
            )
            for index, (frame, row) in enumerate(zip(frames, rows, strict=True))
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
        batches = batched(sample_frames([segment]), self.batch_size)
        with closing(BackgroundReader(batches)) as reader:
            for batch in reader:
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
        if not segments:
            return []
        start_us, end_us = segments[0].start_us, segments[-1].end_us
        observations: list[Observation] = []
        for segment in segments:
            observations.extend(self._observations(segment))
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
