"""Lift the 2D ball of one camera to 3D with the host-provided Mono model.

The perception model supplies the 2D ball and the court. The court gives the camera of the shot, and
every frame is drawn as one fixed reference camera would have seen it, which is what Mono expects.
Mono code and weights live on the host and are never part of this repository.

A camera that Mono was not trained on sees the ball too far away by a constant factor. Two things
that need no labels measure that factor: a ball in free flight falls with gravity, and at a contact
the ball is where the hitter stands.
"""

from __future__ import annotations

import importlib
import json
import os
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import cv2
import numpy as np
from numpy.typing import NDArray

from volleyball_analysis_engine.court.shot_camera import ShotCamera, solve_shot_camera

if TYPE_CHECKING:
    from volleyball_analysis_engine.perception.result import InferenceResult
    from volleyball_analysis_engine.records import BallObservation, PlayerObservation

Array = NDArray[np.float64]
Image = NDArray[np.uint8]

PROFILE = "v12e"
STAGE1 = "v12dr150"
MODEL_RATE_HZ = 30.0
CANDIDATES = 3
CROP = 48
EMBEDDING = 64
LOG_DISTANCE = 64
BALL_BOX_M = 0.29
"""Side of the boxes Mono was trained with, about 1.4 ball diameters."""
PATCH = 640
ENCODER_BATCH = 64
VIEWS_AT_ONCE = 64
"""Two pictures of 1.2 MB for every ball: a long rally kept two gigabytes of them."""
CLIPS_TO_KNOW_A_CAMERA = 8
REMEMBERED_CLIPS = 40
SAME_CAMERA_M = 0.75
MAXIMUM_GAP_SECONDS = 0.12
SAME_TIME = 1e-6
PACE_TOLERANCE = 0.02
SHOWN = 0.5
GRAVITY = np.asarray([0.0, 0.0, -9.81])
SCALE_PRIOR = 0.93
SCALE_PRIOR_SPREAD = 0.035
CONTACT_SPREAD = 0.12
FLIGHT_SPREAD = 0.08
"""Measured on seven calibrated cameras: how much each kind of evidence scatters."""
WELL_POSED = 0.05
CONTACT_SIDEWAYS_M = 1.0
SCALE_RANGE = (0.7, 1.3)
LEAVES_HAND_SECONDS = 0.07
LONGEST_FALL_SECONDS = 3.5
BOUNCE_SECONDS = 0.12
BOUNCE_M = 0.12
FLOOR_M = 0.35
NEAR_FLOOR_M = 0.9
SPEED_SECONDS = 0.12


@dataclass(frozen=True, slots=True)
class Hit:
    """A contact whose hitter's place on the floor is known, in wire order (along, across) 0-1."""

    frame: int
    court_pos: tuple[float, float]


@dataclass(frozen=True, slots=True)
class BallFlight:
    """The 3D ball in metres: along the court (0-18), across it (0-9) and height."""

    positions: dict[int, tuple[float, float, float]]
    fps: float
    metadata: dict[str, Any] = field(default_factory=dict[str, Any])
    cameras: tuple[tuple[int, int, ShotCamera], ...] = ()
    """First frame, end and camera of every shot; its frames count from the start of the clip."""

    def camera_at(self, frame: int) -> tuple[int, int, ShotCamera] | None:
        """Return the shot a frame belongs to."""
        return next((shot for shot in self.cameras if shot[0] <= frame < shot[1]), None)

    def _same_shot(self, frame: int, candidate: int) -> bool:
        return not any(
            min(frame, candidate) < cut <= max(frame, candidate)
            for cut in self.metadata.get("shot_starts", ())
        )

    def near(self, frame: int, *, seconds: float = 0.05) -> tuple[float, float, float] | None:
        """Position at a frame, or at the closest one within a short time."""
        reach = max(1, round(seconds * self.fps))
        for step in range(reach + 1):
            for candidate in (frame - step, frame + step):
                if candidate in self.positions and self._same_shot(frame, candidate):
                    return self.positions[candidate]
        return None

    def lands_after(self, frame: int) -> int | None:
        """Find the frame at which the ball comes down for good after its last touch."""
        beside = max(1, round(BOUNCE_SECONDS * self.fps))
        first = frame + max(2, round(LEAVES_HAND_SECONDS * self.fps))
        for at in range(first, frame + round(LONGEST_FALL_SECONDS * self.fps)):
            place, later = self.positions.get(at), self.positions.get(at + beside)
            if place is None:
                continue
            if not self._same_shot(frame, at):
                return None
            if not self._same_shot(at, at + beside):
                later = None
            around = [
                self.positions[near][2]
                for near in range(at - beside, at + beside + 1)
                if near in self.positions and self._same_shot(at, near)
            ]
            lowest = place[2] <= min(around)
            bounces = later is not None and later[2] > place[2] + BOUNCE_M
            if lowest and (place[2] <= FLOOR_M or (place[2] <= NEAR_FLOOR_M and bounces)):
                return at
        return None

    def speed_after(self, frame: int) -> float | None:
        """Speed in metres per second just after a contact."""
        last = frame + max(2, round(SPEED_SECONDS * self.fps))
        frames = [
            item
            for item in range(frame + 1, last + 1)
            if item in self.positions and self._same_shot(frame, item)
        ]
        if len(frames) < max(2, (last - frame) // 2):
            return None
        points = np.asarray([self.positions[item] for item in frames], np.float64)
        times = np.asarray(frames, np.float64) / self.fps
        centred = times - times.mean()
        return float(np.linalg.norm(centred @ points / (centred @ centred)))


@dataclass(frozen=True, slots=True)
class CameraProfile:
    """What was learned about one camera from a whole match."""

    name: str
    center: Array
    shift: Array
    scale: float


@dataclass(frozen=True, slots=True)
class CameraEvidence:
    """What one clip says about its camera."""

    center: Array
    identity_sum: Array
    balls: int
    contacts: list[float]
    flights: list[tuple[float, float]]


@dataclass(frozen=True, slots=True)
class _Clip:
    shot: ShotCamera
    reference: Any
    tokens: list[dict[str, Any]]
    times: Array
    pace: float


def load_camera_profiles(root: Path) -> tuple[CameraProfile, ...]:
    """Read the adapted cameras next to the model; none is a valid answer."""
    profiles: list[CameraProfile] = []
    for path in sorted((root / "cameras").glob("*.json")):
        item = json.loads(path.read_text())
        profiles.append(
            CameraProfile(
                path.stem,
                np.asarray(item["center"], np.float64),
                np.asarray(item["shift"], np.float32).astype(np.float64),
                float(item["scale"]),
            )
        )
    return tuple(profiles)


def find_profile(profiles: Sequence[CameraProfile], center: Array) -> CameraProfile | None:
    """Return the profile of the camera standing at this place, also seen from the other side."""
    turned = np.asarray([9.0 - center[0], 18.0 - center[1], center[2]])
    best: tuple[float, CameraProfile] | None = None
    for profile in profiles:
        distance = min(float(np.linalg.norm(profile.center - item)) for item in (center, turned))
        if distance <= SAME_CAMERA_M and (best is None or distance < best[0]):
            best = (distance, profile)
    return None if best is None else best[1]


def contact_ratios(
    hits: Sequence[Hit],
    times: Array,
    raw: Array,
    *,
    seen: NDArray[np.bool_],
    center: Array,
    fps: float,
) -> list[float]:
    """Distance of the hitter over the predicted distance of the ball, for every usable contact."""
    ratios: list[float] = []
    for hit in hits:
        index = int(np.argmin(np.abs(times - hit.frame / fps)))
        if not seen[index] or abs(times[index] - hit.frame / fps) > 1.5 / MODEL_RATE_HZ:
            continue
        place = np.asarray([hit.court_pos[1] * 9.0, hit.court_pos[0] * 18.0])
        ray = raw[index] - center
        flat = np.asarray(ray[:2], np.float64)
        ratio = float((place - center[:2]) @ flat / max(flat @ flat, 1e-9))
        sideways = float(np.linalg.norm(center[:2] + ratio * flat - place))
        if sideways <= CONTACT_SIDEWAYS_M and SCALE_RANGE[0] < ratio < SCALE_RANGE[1]:
            ratios.append(ratio)
    return ratios


def combine_scale(contacts: Sequence[float], gravity: Sequence[tuple[float, float]]) -> float:
    """Weigh contacts and free flights against what is usual for a new camera."""
    weight = 1 / SCALE_PRIOR_SPREAD**2
    total, value = weight, weight * SCALE_PRIOR
    if contacts:
        share = len(contacts) / CONTACT_SPREAD**2
        total, value = total + share, value + share * float(np.median(np.asarray(contacts)))
    good = [ratio for ratio, error in gravity if error < WELL_POSED]
    if good:
        share = len(good) / FLIGHT_SPREAD**2
        total, value = total + share, value + share * float(np.median(good))
    return float(np.clip(value / total, *SCALE_RANGE))


def fill_frames(
    times: Array, points: Array, shown: NDArray[np.bool_], fps: float, frame_count: int
) -> dict[int, tuple[float, float, float]]:
    """Interpolate the 30 Hz result to every clip frame, but not across gaps."""
    known = np.flatnonzero(shown)
    result: dict[int, tuple[float, float, float]] = {}
    if not len(known):
        return result
    at = times[known]
    for frame in range(frame_count):
        now = frame / fps
        after = int(np.searchsorted(at, now - 1e-9))
        if after < len(at) and abs(at[after] - now) < SAME_TIME:
            place = points[known[after]]
        elif 0 < after < len(at) and at[after] - at[after - 1] <= MAXIMUM_GAP_SECONDS:
            share = (now - at[after - 1]) / (at[after] - at[after - 1])
            place = (1 - share) * points[known[after - 1]] + share * points[known[after]]
        else:
            continue
        result[frame] = (float(place[1]), float(place[0]), float(place[2]))
    return result


class MonoBall:
    """Own one copy of the Mono model."""

    def __init__(self, root: Path, *, device: str) -> None:
        """Keep paths only; weights are loaded on first use."""
        self.root = root
        self.device = device
        self._parts: dict[str, Any] = {}
        self._profiles: tuple[CameraProfile, ...] = ()
        self._train_mean = np.zeros(EMBEDDING)
        self._unknown: list[CameraEvidence] = []
        """What the last clips said about cameras without a profile."""

    def validate_assets(self) -> None:
        """Fail before worker registration when the model is missing."""
        results = "datasets/mono-v2/results"
        for name in (
            "experiments/mono_v2/v6_profile.py",
            f"{results}/v6-profiles/{PROFILE}.json",
            f"{results}/stage1/{STAGE1}.pt",
            "embedding_mean.json",
        ):
            if not (self.root / name).is_file():
                message = f"missing Mono asset: {self.root / name}"
                raise FileNotFoundError(message)

    def prepare(self) -> None:
        """Load the model once; its own loader checks the weights against their checksums."""
        if self._parts:
            return
        self.validate_assets()
        os.environ["MONO_V2_STAGE1"] = STAGE1
        root = str(self.root.resolve())
        if root not in sys.path:
            sys.path.append(root)

        def module(name: str) -> Any:  # noqa: ANN401
            return importlib.import_module(f"experiments.mono_v2.{name}")

        profile = module("v6_profile").load_profile(PROFILE)
        streaming = module("streaming")
        self._train_mean = np.asarray(
            json.loads((self.root / "embedding_mean.json").read_text()), np.float64
        )
        self._profiles = load_camera_profiles(self.root)
        self._parts = {
            "config": streaming.StreamConfig(**profile["default_streaming"]),
            "models": streaming.load_models(self.device, members=profile["members"]),
            "encoder": module("stream_video").FeatureEncoder(self.device, head=STAGE1),
            "camera": streaming.Camera,
            "stage1": module("stage1"),
            "context": module("context"),
            "crop": vars(module("build"))["_crop"],
            "context_crop": module("stream_video").context_crop,
            "geometry": module("common").geometry_features,
            "run": module("stream_run").run_one,
            "drag": module("flight_decoder").K_DRAG,
        }

    def release_memory(self) -> None:
        """Hand back what a failed clip left on the graphics card."""
        if not self.device.startswith("cuda"):
            return
        import torch  # noqa: PLC0415

        torch.cuda.empty_cache()

    def lift(
        self, clip_path: Path, inferred: InferenceResult, hits: Sequence[Hit]
    ) -> BallFlight | None:
        """Return the 3D ball of a clip, or nothing when the camera is not known well enough."""
        starts = inferred.metadata.get("shot_starts", [0])
        if len(starts) == 1:
            return self._lift_shot(clip_path, inferred, hits, 0, inferred.frame_count)
        # Refit the camera and restart temporal features on each side of a broadcast cut.
        positions: dict[int, tuple[float, float, float]] = {}
        shots: list[dict[str, Any]] = []
        cameras: list[tuple[int, int, ShotCamera]] = []
        for start, stop in pairwise([*starts, inferred.frame_count]):
            local = [
                Hit(hit.frame - start, hit.court_pos) for hit in hits if start <= hit.frame < stop
            ]
            flight = self._lift_shot(clip_path, inferred, local, start, stop)
            if flight is not None:
                positions.update({start + i: point for i, point in flight.positions.items()})
                cameras.extend(flight.cameras)
                shots.append({"start": start, "stop": stop, **flight.metadata})
        if not positions:
            return None
        return BallFlight(
            positions,
            inferred.fps,
            {"model": f"mono-{PROFILE}", "shot_starts": starts, "shots": shots},
            tuple(cameras),
        )

    def _lift_shot(
        self, clip_path: Path, inferred: InferenceResult, hits: Sequence[Hit], start: int, stop: int
    ) -> BallFlight | None:
        clip = self._read(clip_path, inferred, start=start, stop=stop)
        if clip is None:
            return None
        profile = find_profile(self._profiles, clip.shot.center)
        evidence = CameraEvidence(clip.shot.center, np.zeros(EMBEDDING), 0, [], [])
        if profile is None:
            evidence = self._measure(clip, inferred.fps, hits)
            shift = self._train_mean - evidence.identity_sum / evidence.balls
            scale = combine_scale(evidence.contacts, evidence.flights)
            self._learn(evidence)
        else:
            shift, scale = profile.shift, profile.scale
        final = self._run(clip.tokens, clip.times, clip.reference, shift, scale)
        return BallFlight(
            fill_frames(
                clip.times * clip.pace,
                np.asarray(final["xyz"], np.float64),
                np.asarray(final["exists"]) > SHOWN,
                inferred.fps,
                stop - start,
            ),
            inferred.fps,
            {
                "model": f"mono-{PROFILE}",
                "camera_center_m": [round(float(value), 2) for value in clip.shot.center],
                "camera_error_px": round(clip.shot.error_px, 2),
                "camera_profile": None if profile is None else profile.name,
                "distance_scale": round(scale, 4),
                "scale_contacts": len(evidence.contacts),
                "scale_flights": len(evidence.flights),
            },
            ((start, stop, clip.shot),),
        )

    def _learn(self, evidence: CameraEvidence) -> None:
        """Get to know a camera that stays where it is, as in a live match.

        After a few clips its profile is known: later clips need no measuring pass and get the
        steadier values of all of them.
        """
        self._unknown = [*self._unknown, evidence][-REMEMBERED_CLIPS:]
        same = [
            item
            for item in self._unknown
            if float(np.linalg.norm(item.center - evidence.center)) <= SAME_CAMERA_M
        ]
        if len(same) < CLIPS_TO_KNOW_A_CAMERA:
            return
        pooled = self.pool(same)
        self._profiles = (
            *self._profiles,
            CameraProfile(
                f"learned-{len(self._profiles) + 1}",
                np.asarray(pooled["center"], np.float64),
                np.asarray(pooled["shift"], np.float64),
                float(pooled["scale"]),
            ),
        )
        known = {id(item) for item in same}
        self._unknown = [item for item in self._unknown if id(item) not in known]

    def measure(
        self, clip_path: Path, inferred: InferenceResult, hits: Sequence[Hit]
    ) -> CameraEvidence | None:
        """Return what one clip says about its camera, to be pooled over a match."""
        clip = self._read(clip_path, inferred)
        return None if clip is None else self._measure(clip, inferred.fps, hits)

    def pool(self, evidence: Sequence[CameraEvidence]) -> dict[str, Any]:
        """Turn the evidence of many clips into the content of a camera profile."""
        balls = sum(item.balls for item in evidence)
        mean = np.sum([item.identity_sum for item in evidence], axis=0) / balls
        contacts = [ratio for item in evidence for ratio in item.contacts]
        flights = [ratio for item in evidence for ratio in item.flights]
        return {
            "center": np.median([item.center for item in evidence], axis=0).round(3).tolist(),
            "shift": (self._train_mean - mean).round(5).tolist(),
            "scale": round(combine_scale(contacts, flights), 4),
            "clips": len(evidence),
            "contacts": len(contacts),
            "flights": len(flights),
        }

    def _read(
        self, clip_path: Path, inferred: InferenceResult, *, start: int = 0, stop: int | None = None
    ) -> _Clip | None:
        stop = inferred.frame_count if stop is None else stop
        step = max(1, round(inferred.fps / MODEL_RATE_HZ))
        pace = MODEL_RATE_HZ * step / inferred.fps
        if abs(pace - 1) > PACE_TOLERANCE:
            # Mono reads speed from evenly spaced frames; 25 or 50 fps footage would look slow.
            return None
        shot = solve_shot_camera(
            {i: court for i, court in inferred.courts.items() if start <= i < stop},
            width=inferred.frame_width,
            height=inferred.frame_height,
            fps=inferred.fps,
        )
        if shot is None:
            return None
        self.prepare()
        solved = set(shot.frames.tolist())
        balls = {frame: ball for frame, ball in inferred.balls.items() if frame in solved}
        frames = list(range(start, stop, step))
        reference = self._reference(shot, inferred.frame_width, inferred.frame_height)
        tokens = self._tokens(clip_path, frames, balls, shot, reference)
        if not any(item["valid"][0] for item in tokens):
            return None
        return _Clip(shot, reference, tokens, np.arange(len(frames)) / MODEL_RATE_HZ, pace)

    def _measure(self, clip: _Clip, fps: float, hits: Sequence[Hit]) -> CameraEvidence:
        vectors = [item["tok"][0, :EMBEDDING] for item in clip.tokens if item["valid"][0]]
        total = np.sum(vectors, axis=0, dtype=np.float64)
        shift = self._train_mean - total / len(vectors)
        first = self._run(clip.tokens, clip.times, clip.reference, shift, 1.0)
        contacts = contact_ratios(
            hits,
            clip.times * clip.pace,
            np.asarray(first["xyz_raw"], np.float64),
            seen=np.asarray(first["exists"]) > SHOWN,
            center=clip.shot.center,
            fps=fps,
        )
        return CameraEvidence(
            clip.shot.center,
            total,
            len(vectors),
            contacts,
            self.gravity_ratios(first, clip.shot.center),
        )

    def _reference(self, shot: ShotCamera, width: int, height: int) -> Any:  # noqa: ANN401
        middle = int(shot.frames[int(np.argsort(shot.focal)[len(shot.focal) // 2])])
        intrinsic, rotation = shot.at(middle)
        return self._parts["camera"](
            K=intrinsic, R=rotation, center=shot.center, size=np.asarray([width, height])
        )

    def _tokens(
        self,
        clip_path: Path,
        frames: Sequence[int],
        balls: Mapping[int, BallObservation],
        shot: ShotCamera,
        reference: Any,  # noqa: ANN401
    ) -> list[dict[str, Any]]:
        """Cut the ball out of every frame as the reference camera would have seen it."""
        parts = self._parts
        size = parts["context"].SIZE
        rows: list[dict[str, Any]] = []
        views: list[tuple[int, Image, Image | None, Array]] = []
        capture = cv2.VideoCapture(str(clip_path))
        wanted = set(frames)
        previous: Image | None = None
        try:
            # Use decoder frame numbers, not an approximate timestamp seek.
            for _ in range(frames[0]):
                if not capture.grab():
                    return []
            for frame in range(frames[0], frames[-1] + 1):
                success, read = capture.read()
                if not success:
                    break
                image = np.asarray(read, np.uint8)
                if frame in wanted:
                    row: dict[str, Any] = {
                        "uv": np.full((CANDIDATES, 2), np.nan, np.float32),
                        "wh": np.zeros((CANDIDATES, 2), np.float32),
                        "conf": np.zeros(CANDIDATES, np.float32),
                        "crops": np.zeros((CANDIDATES, CROP, CROP, 3), np.uint8),
                        "ctx": np.zeros((CANDIDATES, size, size, 4), np.uint8),
                    }
                    ball = balls.get(frame)
                    if ball is not None:
                        place, view, before, at = _redraw(
                            image, previous, ball, frame=frame, shot=shot, reference=reference
                        )
                        row["uv"][0], row["conf"][0] = place, ball.confidence or 0.5
                        row["crops"][0] = parts["crop"](view, at)[0]
                        views.append((len(rows), view, before, at))
                    rows.append(row)
                    if len(views) == VIEWS_AT_ONCE:
                        self._measure_boxes(rows, views, reference)
                        views.clear()
                previous = image
        finally:
            capture.release()
        while len(rows) < len(frames):
            rows.append({key: np.zeros_like(value) for key, value in rows[-1].items()})
            rows[-1]["uv"][:] = np.nan
        self._measure_boxes(rows, views, reference)
        encoded: list[dict[str, Any]] = []
        for start in range(0, len(rows), ENCODER_BATCH):
            encoded += parts["encoder"].encode(reference, rows[start : start + ENCODER_BATCH])
        return encoded

    def _measure_boxes(
        self,
        rows: list[dict[str, Any]],
        views: Sequence[tuple[int, Image, Image | None, Array]],
        reference: Any,  # noqa: ANN401
    ) -> None:
        """Size every box from the distance its crop shows; the 2D model only gives the centre."""
        if not views:
            return
        parts = self._parts
        places = np.stack([rows[index]["uv"][0] for index, *_ in views])
        count = len(views)
        geometry = parts["geometry"](
            reference.K,
            reference.R,
            reference.center,
            places,
            np.zeros((count, 2)),
            np.ones(count),
        )[0]
        logs = parts["stage1"].predict(
            parts["encoder"].distance_net,
            np.stack([rows[index]["crops"][0] for index, *_ in views]),
            geometry[:, parts["stage1"].AUX],
            self.device,
        )[0]
        for (index, view, before, at), log in zip(views, logs, strict=True):
            box = BALL_BOX_M * reference.K[0, 0] / float(np.exp(log))
            rows[index]["wh"][0] = box
            rows[index]["ctx"][0] = parts["context_crop"](view, before, at, box)

    def _run(
        self,
        tokens: Sequence[dict[str, Any]],
        times: Array,
        reference: Any,  # noqa: ANN401
        shift: Array,
        scale: float,
    ) -> dict[str, Any]:
        source = _TokenSource(tokens, times, reference, shift.astype(np.float32), scale)
        arrays, _ = self._parts["run"](
            source, self._parts["config"], self._parts["models"], self.device, v6_profile=PROFILE
        )
        return cast("dict[str, Any]", arrays)

    def gravity_ratios(self, result: Mapping[str, Any], center: Array) -> list[tuple[float, float]]:
        """Distance that gravity asks for over the predicted one, with its error, per flight."""
        times = np.asarray(result["times"], np.float64)
        raw = np.asarray(result["xyz_raw"], np.float64)
        free = np.asarray(result["exists"]) > SHOWN
        for moment in np.asarray(result["events"], np.float64).reshape(-1, 2)[:, 0]:
            free &= np.abs(times - moment) > FLIGHT_GUARD_SECONDS
        edges = np.flatnonzero(np.diff(np.concatenate([[False], free, [False]]).astype(np.int8)))
        ratios: list[tuple[float, float]] = []
        for start, stop in edges.reshape(-1, 2).tolist():
            if stop - start < FLIGHT_FRAMES:
                continue
            ray = raw[start:stop] - center
            distance = np.linalg.norm(ray, axis=1)
            ratio, error = gravity_ratio(
                times[start:stop] - times[start],
                center,
                ray / distance[:, None],
                distance,
                drag=float(self._parts["drag"]),
            )
            if np.isfinite(ratio) and np.isfinite(error) and ratio > 0:
                ratios.append((ratio, error))
        return ratios


FLIGHT_GUARD_SECONDS = 0.1
FLIGHT_FRAMES = 11
RAY_SIGMA = 0.002
"""Radians; about five pixels at the usual focal length."""


def gravity_ratio(
    times: Array, center: Array, rays: Array, distance: Array, *, drag: float
) -> tuple[float, float]:
    """Fit a ballistic path to viewing rays; gravity alone fixes how far away it is."""
    count = len(times)
    slow = 1e-4
    solved = distance
    weighted = np.zeros((0, 0))
    for _ in range(3):
        travel = -np.expm1(-slow * times) / slow
        fall = (times - travel) / slow
        matrix = np.zeros((3 * count, count + 6))
        target = np.zeros(3 * count)
        weight = np.zeros(3 * count)
        for axis in range(3):
            rows = np.arange(axis, 3 * count, 3)
            matrix[rows, np.arange(count)] = rays[:, axis]
            matrix[rows, count + axis] = -1
            matrix[rows, count + 3 + axis] = -travel
            target[rows] = GRAVITY[axis] * fall - center[axis]
            weight[rows] = 1.0 / (RAY_SIGMA * distance)
        weighted = matrix * weight[:, None]
        solved = np.asarray(np.linalg.lstsq(weighted, target * weight, rcond=None)[0], np.float64)[
            :count
        ]
        path = center + solved[:, None] * rays
        speed = float(np.median(np.linalg.norm(np.diff(path, axis=0), axis=1) / np.diff(times)))
        slow = max(drag * float(np.clip(speed, 0.0, 40.0)), 1e-4)
    ratio = float(np.median(solved / distance))
    try:
        covariance = np.linalg.inv(weighted.T @ weighted)[:count, :count]
    except np.linalg.LinAlgError:
        return ratio, float("inf")
    mean = 1.0 / (count * distance)
    return ratio, float(np.sqrt(max(float(mean @ covariance @ mean), 0.0)))


class _TokenSource:
    """Hand prepared features to Mono's runner."""

    def __init__(
        self,
        tokens: Sequence[dict[str, Any]],
        times: Array,
        camera: Any,  # noqa: ANN401
        shift: NDArray[np.float32],
        scale: float,
    ) -> None:
        self.tokens, self.times, self.camera = tokens, times, camera
        self.shift, self.log_scale = shift, float(np.log(scale))

    def __iter__(self) -> Any:  # noqa: ANN401
        for time, item in zip(self.times, self.tokens, strict=True):
            token = item["tok"].copy()
            token[item["valid"], :EMBEDDING] += self.shift
            token[item["valid"], LOG_DISTANCE] += self.log_scale
            yield {"t": float(time), "tok": token, "valid": item["valid"], "conf": item["conf"]}

    def metadata(self) -> dict[str, Any]:
        """Return what the runner records about its input."""
        return {}


def _redraw(
    image: Image,
    previous: Image | None,
    ball: BallObservation,
    *,
    frame: int,
    shot: ShotCamera,
    reference: Any,  # noqa: ANN401
) -> tuple[Array, Image, Image | None, Array]:
    """Return the ball in the reference picture and the picture around it, now and before."""
    height, width = image.shape[:2]

    def turn(index: int) -> Array:
        intrinsic, rotation = shot.at(index)
        turned = reference.K @ reference.R @ rotation.T @ np.linalg.inv(intrinsic)
        return np.asarray(turned / turned[2, 2], np.float64)

    now = turn(frame)
    moved = now @ np.asarray([ball.frame_pos[0] * width, ball.frame_pos[1] * height, 1.0])
    place = np.asarray(moved[:2] / moved[2], np.float64)
    corner = np.round(place) - PATCH / 2
    window = np.asarray([[1, 0, -corner[0]], [0, 1, -corner[1]], [0, 0, 1]], np.float64)

    def draw(source: Image, index: int) -> Image:
        return np.asarray(
            cv2.warpPerspective(source, window @ turn(index), (PATCH, PATCH)), np.uint8
        )

    before = None if previous is None else draw(previous, frame - 1)
    return place, draw(image, frame), before, place - corner


def nearby_hits(
    events: Sequence[Mapping[str, Any]], players: Mapping[int, tuple[PlayerObservation, ...]]
) -> list[Hit]:
    """Collect contacts whose hitter was found by a hand at the ball and stands on a known place."""
    hits: list[Hit] = []
    for event in events:
        actors = cast("list[dict[str, Any]]", event["actors"])
        flags = cast("list[str]", event["quality_flags"])
        if not actors or "pose_hand_nearest" not in flags:
            continue
        frame = int(actors[0]["observation_frame_index"])
        hits.extend(
            Hit(int(event["anchor_frame_index"]), player.court_pos)
            for player in players.get(frame, ())
            if player.track_id == actors[0]["track_id"] and player.court_pos is not None
        )
    return hits
