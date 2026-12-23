"""Where a player stands, also while the feet are off the floor.

A picture point is turned into a court position by assuming that it lies on the floor. The feet of
a jumping player do not, so the position moves away from the camera and comes back on landing. In
the picture this is a short upward dip of the feet. Those frames take the straight line between
take-off and landing instead.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, replace
from itertools import pairwise
from typing import cast

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import (  # pyright: ignore[reportMissingTypeStubs]
    grey_closing,  # pyright: ignore[reportUnknownVariableType]
    median_filter,  # pyright: ignore[reportUnknownVariableType]
)

from .records import FrameObservation, PlayerObservation

Array = NDArray[np.float64]
PEAK_QUANTILE = 0.8


@dataclass(frozen=True, slots=True)
class GroundConfig:
    """Heights are shares of the player's own box height."""

    longest_jump_seconds: float = 1.0
    minimum_rise: float = 0.06
    maximum_rise: float = 0.75
    edge_rise: float = 0.02
    head_share: float = 0.5
    """The head must rise with the feet; when only the feet rise, somebody hides them."""
    onset_seconds: float = 0.035
    """Shortest time to half of the height. A box that switches to somebody else needs none."""
    smoothing_seconds: float = 0.08
    longest_gap_seconds: float = 0.35
    """The tracker often misses a few frames of a jump; longer gaps start a new history."""


def _rise(edge: Array, heights: Array, fps: float, config: GroundConfig) -> Array:
    """Height of a box edge above its own level just before and after, growing upwards."""
    window = max(3, round(config.longest_jump_seconds * fps)) | 1
    size = max(1, round(config.smoothing_seconds * fps)) | 1
    smooth = cast("Array", median_filter(edge, size=size))
    # Closing fills upward dips that are shorter than the window; walking is slower and stays.
    level = cast("Array", grey_closing(smooth, size=window, mode="nearest"))
    return (level - smooth) / np.maximum(heights, 1e-6)


def airborne_frames(
    tops: Array, feet: Array, fps: float, config: GroundConfig
) -> NDArray[np.bool_]:
    """Mark jumps in consecutive frames of one player's box; picture heights grow downwards."""
    count = len(feet)
    marked = np.zeros(count, np.bool_)
    if count < 3:  # noqa: PLR2004
        return marked
    heights = np.full(count, float(np.median(feet - tops)))
    rise = _rise(feet, heights, fps, config)
    head = _rise(tops, heights, fps, config)
    edges = np.flatnonzero(np.diff(np.concatenate([[0], rise > config.edge_rise, [0]])))
    for start, stop in edges.reshape(-1, 2).tolist():
        # The box may flicker for a few frames; the height of a jump is what most of it shows.
        peak = float(np.quantile(rise[start:stop], PEAK_QUANTILE))
        # A jump that is cut off by the end of the track has no second foothold.
        complete = start > 0 and stop < count
        plausible = config.minimum_rise < peak < config.maximum_rise
        whole_body = float(np.quantile(head[start:stop], PEAK_QUANTILE)) >= config.head_share * peak
        # The box may flicker at one end of a real jump, but it does not step at both ends.
        high = np.flatnonzero(rise[start:stop] >= peak / 2)
        onset = max(int(high[0]), stop - start - 1 - int(high[-1])) / fps
        gradual = onset >= config.onset_seconds
        marked[start:stop] = complete and plausible and whole_body and gradual
    return marked


def _runs(frames: Sequence[int], longest_gap: int) -> list[tuple[int, int]]:
    breaks = np.flatnonzero(np.diff(frames) > longest_gap) + 1
    bounds = [0, *breaks.tolist(), len(frames)]
    return list(pairwise(bounds))


def grounded_players(
    players: Mapping[int, tuple[PlayerObservation, ...]],
    *,
    fps: float,
    config: GroundConfig | None = None,
) -> tuple[dict[int, tuple[PlayerObservation, ...]], set[tuple[int, int]]]:
    """Replace the foot position of airborne players; also return the (frame, track) keys."""
    options = config or GroundConfig()
    tracks: dict[int, list[PlayerObservation]] = defaultdict(list)
    for frame in sorted(players):
        for player in players[frame]:
            tracks[player.track_id].append(player)
    moved: dict[tuple[int, int], tuple[float, float]] = {}
    airborne: set[tuple[int, int]] = set()
    for track_id, observations in tracks.items():
        gap = max(1, round(options.longest_gap_seconds * fps))
        for first, last in _runs([item.frame_index for item in observations], gap):
            run = observations[first:last]
            points: Array = np.asarray([item.frame_foot_pos for item in run], np.float64)
            tops: Array = np.asarray([item.frame_bbox[1] for item in run], np.float64)
            seen: NDArray[np.int64] = np.asarray([item.frame_index for item in run], np.int64)
            # Work on every frame of the run so that the jump window keeps its length in time.
            every: NDArray[np.int64] = np.arange(int(seen[0]), int(seen[-1]) + 1, dtype=np.int64)
            top: Array = np.interp(every, seen, tops)
            foot: Array = np.interp(every, seen, points[:, 1])
            flying = airborne_frames(top, foot, fps, options)[seen - seen[0]]
            for axis in range(2):
                points[:, axis] = np.interp(seen, seen[~flying], points[~flying, axis])
            for position, item in enumerate(run):
                key = (item.frame_index, track_id)
                moved[key] = (float(points[position, 0]), float(points[position, 1]))
                if flying[position]:
                    airborne.add(key)
    return (
        {
            frame: tuple(
                replace(item, frame_foot_pos=moved[frame, item.track_id]) for item in items
            )
            for frame, items in players.items()
        },
        airborne,
    )


def settle_court_positions(
    frames: Sequence[FrameObservation], airborne: AbstractSet[tuple[int, int]]
) -> list[FrameObservation]:
    """Move airborne players along the straight court line between take-off and landing.

    Court metres, unlike picture coordinates, also stay valid while the camera moves.
    """
    history: dict[int, list[tuple[int, tuple[float, float]]]] = defaultdict(list)
    for frame in frames:
        for player in frame.players:
            if (
                player.court_pos is not None
                and (frame.frame_index, player.track_id) not in airborne
            ):
                history[player.track_id].append((frame.frame_index, player.court_pos))
    known = {
        track_id: (
            np.asarray([index for index, _ in items]),
            np.asarray([position for _, position in items]),
        )
        for track_id, items in history.items()
    }

    def settle(player: PlayerObservation) -> PlayerObservation:
        key = (player.frame_index, player.track_id)
        if key not in airborne or player.track_id not in known:
            return player
        times, positions = known[player.track_id]
        x, y = (float(np.interp(player.frame_index, times, positions[:, axis])) for axis in (0, 1))
        return replace(player, court_pos=(x, y))

    return [
        replace(frame, players=tuple(settle(player) for player in frame.players))
        for frame in frames
    ]
