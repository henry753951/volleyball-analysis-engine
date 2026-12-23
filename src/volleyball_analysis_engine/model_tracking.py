"""Follow players through a clip with the identity vectors of the perception model.

The model was trained to match people between neighbouring frames by an identity vector and by how
much their boxes overlap. Its own associator forgets a person after two missing frames, which in a
match gives a new number to everyone who is hidden for a moment. Here a player who disappears is
remembered, and is taken back when the identity agrees and the place can be reached in that time.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, replace
from itertools import pairwise
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import (  # pyright: ignore[reportMissingTypeStubs]
    linear_sum_assignment,  # pyright: ignore[reportUnknownVariableType]
)

from .local_tracking import TrackedDetection
from .records import ActionObservation, PersonPoseObservation, PlayerObservation

Array = NDArray[np.float64]
ASSIGN = cast("Any", linear_sum_assignment)


@dataclass(frozen=True, slots=True)
class TrackingConfig:
    """The first three values are the model's own trained parameters."""

    temperature: float = 0.14
    new_logit: float = 0.557
    overlap_weight: float = 1.9
    clear_score: float = 0.668
    start_score: float = 0.69
    minimum_seconds: float = 0.25
    memory_seconds: float = 3.0
    short_seconds: float = 0.1
    reach_per_second: float = 2.5
    """Box heights a player can move per second while hidden."""
    reach_margin: float = 0.4
    similarity_floor: float = 0.25
    similarity_fresh: float = 0.6
    similarity_fades_seconds: float = 0.4
    """The vectors describe the moment: 0.88 alike after 0.2 s, 0.6 after 1 s, 0.4 after 3 s."""
    blend: float = 0.3
    link_seconds: float = 4.0
    distance_weight: float = 0.5
    link_reach_per_second: float = 2.0
    link_overlap_seconds: float = 0.1
    fill_seconds: float = 0.6

    def alike(self, gap: Array | float) -> Array:
        """Smallest similarity that still counts as the same player after a gap in seconds."""
        fade = np.exp(-np.maximum(gap, 0.0) / self.similarity_fades_seconds)
        return np.asarray(
            self.similarity_floor + (self.similarity_fresh - self.similarity_floor) * fade
        )


@dataclass(slots=True)
class _Piece:
    """One unbroken stretch of a player."""

    first: int
    last: int
    start_box: Array
    end_box: Array
    start_identity: Array
    end_identity: Array


@dataclass(slots=True)
class _Track:
    number: int
    identity: Array
    box: Array
    velocity: Array
    seen: int


def _unit(value: Array) -> Array:
    return value / max(float(np.linalg.norm(value)), 1e-9)


def _overlap(first: Array, second: Array) -> Array:
    low = np.maximum(first[:, None, :2], second[None, :, :2])
    high = np.minimum(first[:, None, 2:], second[None, :, 2:])
    shared = np.prod(np.maximum(high - low, 0), axis=2)
    area = [np.prod(item[:, 2:] - item[:, :2], axis=1) for item in (first, second)]
    return shared / np.maximum(area[0][:, None] + area[1][None] - shared, 1e-9)


class ModelTracker:
    """One clip's players, matched with the model's own identity vectors."""

    def __init__(self, *, fps: float, config: TrackingConfig | None = None) -> None:
        """Start without any player."""
        self.fps = fps
        self.config = config or TrackingConfig()
        self._tracks: list[_Track] = []
        self._pieces: dict[int, _Piece] = {}
        self._next = 0

    def update(
        self,
        frame_index: int,
        boxes: NDArray[np.float32],
        scores: NDArray[np.float32],
        embeddings: NDArray[np.float32] | None,
    ) -> tuple[TrackedDetection, ...]:
        """Assign the people of the next frame to known players or to new ones."""
        if not len(boxes) or embeddings is None:
            return ()
        options = self.config
        places = boxes.astype(np.float64)
        known = embeddings.astype(np.float64)
        limit = options.memory_seconds * self.fps
        self._tracks = [item for item in self._tracks if frame_index - item.seen <= limit]
        assigned: dict[int, _Track] = {}
        short = options.short_seconds * self.fps
        recent = [item for item in self._tracks if frame_index - item.seen <= short]
        hidden = [item for item in self._tracks if frame_index - item.seen > short]
        everybody = list(range(len(places)))
        clear = [index for index in everybody if scores[index] >= options.clear_score]
        faint = [index for index in everybody if scores[index] < options.clear_score]
        self._match(
            frame_index,
            places,
            known,
            wanted=clear,
            tracks=recent,
            assigned=assigned,
            returning=False,
        )
        # A half-hidden person may keep a number, but not bring one back or start one.
        left = [item for item in recent if all(item is not taken for taken in assigned.values())]
        self._match(
            frame_index,
            places,
            known,
            wanted=faint,
            tracks=left,
            assigned=assigned,
            returning=False,
        )
        self._match(
            frame_index,
            places,
            known,
            wanted=clear,
            tracks=hidden,
            assigned=assigned,
            returning=True,
        )
        for index in range(len(places)):
            if index in assigned:
                self._advance(
                    assigned[index],
                    frame_index,
                    places[index],
                    known[index] if scores[index] >= options.clear_score else None,
                )
            elif scores[index] >= options.start_score:
                identity = _unit(known[index])
                track = _Track(self._next, identity, places[index], np.zeros(4), frame_index)
                self._next += 1
                self._tracks.append(track)
                assigned[index] = track
        for index, track in assigned.items():
            self._remember(track, frame_index, places[index])
        return tuple(
            TrackedDetection(track.number, index, boxes[index], float(scores[index]))
            for index, track in sorted(assigned.items())
        )

    def _match(
        self,
        frame_index: int,
        places: Array,
        known: Array,
        *,
        wanted: list[int],
        tracks: list[_Track],
        assigned: dict[int, _Track],
        returning: bool,
    ) -> None:
        free = [index for index in wanted if index not in assigned]
        if not free or not tracks:
            return
        options = self.config
        gap = np.asarray([frame_index - item.seen for item in tracks], np.float64)
        expected = np.stack(
            [
                item.box + item.velocity * min(step, 3.0)
                for item, step in zip(tracks, gap, strict=True)
            ]
        )
        people = places[free]
        identity = np.stack([item.identity for item in tracks])
        similarity = known[free] @ identity.T
        height = np.maximum(expected[:, 3] - expected[:, 1], 1.0)
        middle = (people[:, None, [0, 3]] + people[:, None, [2, 3]]) / 2
        target = (expected[None][:, :, [0, 3]] + expected[None][:, :, [2, 3]]) / 2
        distance = np.linalg.norm(middle - target, axis=2) / height
        size = np.abs(np.log(np.maximum(people[:, 3] - people[:, 1], 1.0)[:, None] / height))
        reach = options.reach_margin + options.reach_per_second * gap / self.fps
        value = (
            similarity / options.temperature
            + options.overlap_weight * _overlap(people, expected)
            - options.new_logit
        )
        allowed = (distance <= reach) & (size <= SIZE_CHANGE)
        if returning:
            allowed &= similarity >= options.alike(gap / self.fps)
            value -= options.distance_weight / options.temperature * distance / reach
            value = np.maximum(value, 1e-3)
        value = np.where(allowed, value, -1e3)
        rows, columns = cast("tuple[Array, Array]", ASSIGN(-value))
        for row, column in zip(
            rows.astype(int).tolist(), columns.astype(int).tolist(), strict=True
        ):
            if value[row, column] > 0:
                assigned[free[row]] = tracks[column]

    def _remember(self, track: _Track, frame_index: int, box: Array) -> None:
        piece = self._pieces.get(track.number)
        if piece is None:
            self._pieces[track.number] = _Piece(
                frame_index, frame_index, box, box, track.identity, track.identity
            )
            return
        piece.last, piece.end_box, piece.end_identity = frame_index, box, track.identity

    def links(self) -> dict[int, int]:
        """Join broken tracks after the clip: map every number to the one it continues.

        The best pair is joined first, so a certain link can rule out a doubtful one.
        """
        options = self.config
        pieces = {number: replace(item) for number, item in self._pieces.items()}
        owner = {number: number for number in pieces}
        while True:
            best: tuple[float, int, int] | None = None
            for early, before in pieces.items():
                for late, after in pieces.items():
                    value = _link_value(before, after, self.fps, options) if early != late else None
                    if value is not None and (best is None or value > best[0]):
                        best = (value, early, late)
            if best is None:
                return owner
            _, early, late = best
            joined, after = pieces[early], pieces.pop(late)
            joined.last, joined.end_box = after.last, after.end_box
            joined.end_identity = after.end_identity
            owner = {number: early if kept == late else kept for number, kept in owner.items()}

    def _advance(self, track: _Track, frame_index: int, box: Array, identity: Array | None) -> None:
        blend = self.config.blend
        step = max(frame_index - track.seen, 1)
        track.velocity = 0.7 * track.velocity + 0.3 * (box - track.box) / step
        if identity is not None:
            track.identity = _unit((1 - blend) * track.identity + blend * identity)
        track.box, track.seen = box, frame_index


SIZE_CHANGE = 0.8
"""Largest change of height, as a logarithm; a crouch or a jump fits, another depth does not."""


def _link_value(before: _Piece, after: _Piece, fps: float, options: TrackingConfig) -> float | None:
    """How well one stretch continues another; nothing when it cannot be the same player."""
    gap = (after.first - before.last) / fps
    if (
        not -options.link_overlap_seconds <= gap <= options.link_seconds
        or after.last <= before.last
    ):
        return None
    similarity = float(before.end_identity @ after.start_identity)
    if similarity < float(options.alike(gap)):
        return None
    heights = [float(max(box[3] - box[1], 1.0)) for box in (before.end_box, after.start_box)]
    height = float(np.sqrt(heights[0] * heights[1]))
    if abs(float(np.log(heights[1] / heights[0]))) > SIZE_CHANGE:
        return None
    feet = [
        np.asarray([(box[0] + box[2]) / 2, box[3]]) for box in (before.end_box, after.start_box)
    ]
    distance = float(np.linalg.norm(feet[1] - feet[0])) / height
    reach = options.reach_margin + options.link_reach_per_second * max(gap, 0.0)
    if distance > reach:
        return None
    return similarity - options.distance_weight * distance / reach - 0.1 * max(gap, 0.0)


def fill_gaps(
    seen: dict[int, NDArray[np.float32]], *, longest: int
) -> dict[int, NDArray[np.float32]]:
    """Boxes of one player in the short breaks between two sightings."""
    frames = sorted(seen)
    added: dict[int, NDArray[np.float32]] = {}
    for start, stop in pairwise(frames):
        if 1 < stop - start <= longest:
            for frame in range(start + 1, stop):
                share = (frame - start) / (stop - start)
                added[frame] = ((1 - share) * seen[start] + share * seen[stop]).astype(np.float32)
    return added


@dataclass(frozen=True, slots=True)
class PeopleEvidence:
    """Everything of a clip that carries a player's number."""

    players: dict[int, tuple[PlayerObservation, ...]]
    poses: dict[int, tuple[PersonPoseObservation, ...]]
    actions: dict[tuple[int, int], ActionObservation]


def finish_tracks(
    evidence: PeopleEvidence,
    links: Mapping[int, int],
    *,
    fps: float,
    config: TrackingConfig | None = None,
) -> PeopleEvidence:
    """Renumber linked players, drop flickers and bridge short breaks with a straight line."""
    options = config or TrackingConfig()
    seen: dict[int, dict[int, PlayerObservation]] = defaultdict(dict)
    for frame, players in sorted(evidence.players.items()):
        for player in players:
            seen[links.get(player.track_id, player.track_id)].setdefault(frame, player)
    seen = {
        number: frames
        for number, frames in seen.items()
        if len(frames) >= options.minimum_seconds * fps
    }
    poses = {
        (frame, pose.track_id): pose for frame, items in evidence.poses.items() for pose in items
    }
    new_players: dict[int, list[PlayerObservation]] = {frame: [] for frame in evidence.players}
    new_poses: dict[int, list[PersonPoseObservation]] = {frame: [] for frame in evidence.players}
    new_actions: dict[tuple[int, int], ActionObservation] = {}
    for number, frames in sorted(seen.items()):
        for frame, player in frames.items():
            old = (frame, player.track_id)
            new_players[frame].append(replace(player, source_track_id=number, track_id=number))
            if old in poses:
                new_poses[frame].append(replace(poses[old], track_id=number))
            if old in evidence.actions:
                new_actions[frame, number] = replace(evidence.actions[old], track_id=number)
        boxes = {
            frame: np.asarray(player.frame_bbox, np.float32) for frame, player in frames.items()
        }
        for frame, box in fill_gaps(boxes, longest=round(options.fill_seconds * fps)).items():
            x1, y1, x2, y2 = (float(value) for value in box)
            new_players[frame].append(
                PlayerObservation(
                    frame, number, number, (x1, y1, x2, y2), ((x1 + x2) / 2, y2), None, None
                )
            )
            new_poses[frame].append(
                PersonPoseObservation(
                    frame,
                    number,
                    "TRACKER_PROPAGATED",
                    (x1, y1, x2, y2),
                    (1.0, 1.0, x1, y1),
                    "INFERENCE_FAILED",
                    None,
                )
            )
    return PeopleEvidence(
        {frame: tuple(items) for frame, items in new_players.items()},
        {frame: tuple(items) for frame, items in new_poses.items()},
        new_actions,
    )
