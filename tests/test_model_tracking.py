"""Players followed by the identity vectors of the perception model."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from volleyball_analysis_engine.model_tracking import (
    ModelTracker,
    PeopleEvidence,
    TrackingConfig,
    finish_tracks,
)
from volleyball_analysis_engine.records import (
    ActionObservation,
    PersonPoseObservation,
    PlayerObservation,
)

FPS = 60.0


def person(x: float, *, y: float = 300.0) -> list[float]:
    return [x, y, x + 60, y + 180]


def follow(tracker: ModelTracker, frame: int, people: dict[int, list[float]]) -> dict[int, int]:
    """Show people by their true number; return the number the tracker gives each of them."""
    names = list(people)
    vectors: NDArray[np.float32] = np.eye(8, dtype=np.float32)[names]
    boxes = np.asarray([people[name] for name in names], np.float32).reshape(-1, 4)
    found = tracker.update(frame, boxes, np.full(len(names), 0.9, np.float32), vectors)
    return {names[item.detection_index]: item.track_id for item in found}


def test_players_keep_their_numbers_when_they_cross() -> None:
    tracker = ModelTracker(fps=FPS)
    first = follow(tracker, 0, {1: person(100), 2: person(400)})
    last = first
    for frame in range(1, 61):
        last = follow(tracker, frame, {1: person(100 + 5 * frame), 2: person(400 - 5 * frame)})

    assert last == first
    assert first[1] != first[2]


def test_a_hidden_player_comes_back_with_the_same_number() -> None:
    tracker = ModelTracker(fps=FPS)
    first = follow(tracker, 0, {1: person(100), 2: person(400)})
    for frame in range(1, 60):
        follow(tracker, frame, {2: person(400)})

    assert follow(tracker, 60, {1: person(160), 2: person(400)}) == first


def test_somebody_else_at_the_same_place_gets_a_new_number() -> None:
    tracker = ModelTracker(fps=FPS)
    first = follow(tracker, 0, {1: person(100)})
    for frame in range(1, 60):
        follow(tracker, frame, {2: person(900)})

    returned = follow(tracker, 60, {3: person(100), 2: person(900)})
    assert returned[3] not in {first[1], returned[2]}


def test_a_look_alike_too_far_away_is_not_the_hidden_player() -> None:
    tracker = ModelTracker(fps=FPS)
    first = follow(tracker, 0, {1: person(100)})
    for frame in range(1, 30):
        follow(tracker, frame, {2: person(900)})

    assert follow(tracker, 30, {1: person(1500), 2: person(900)})[1] != first[1]


def test_an_empty_frame_is_no_problem() -> None:
    tracker = ModelTracker(fps=FPS)

    assert tracker.update(0, np.zeros((0, 4), np.float32), np.zeros(0, np.float32), None) == ()


def test_a_track_that_was_forgotten_is_joined_after_the_clip() -> None:
    tracker = ModelTracker(fps=FPS, config=TrackingConfig(memory_seconds=0.5))
    first = follow(tracker, 0, {1: person(100), 2: person(600)})
    for frame in range(1, 60):
        follow(tracker, frame, {2: person(600)})
    second = follow(tracker, 60, {1: person(140), 2: person(600)})
    follow(tracker, 61, {1: person(140), 2: person(600)})

    assert second[1] != first[1]
    links = tracker.links()
    assert links[second[1]] == first[1]
    assert links[first[2]] == first[2]


def test_finished_tracks_are_renumbered_bridged_and_free_of_flickers() -> None:
    def seen(frame: int, track: int) -> PlayerObservation:
        box = (0.1 + frame / 1000, 0.2, 0.2 + frame / 1000, 0.6)
        return PlayerObservation(frame, track, track, box, (0.15, 0.6), None, 0.9)

    frames = {frame: 4 if frame < 20 else 7 for frame in range(50) if not 20 <= frame < 30}
    players: dict[int, tuple[PlayerObservation, ...]] = {
        frame: (seen(frame, frames[frame]),) if frame in frames else () for frame in range(50)
    }
    players[5] = (*players[5], seen(5, 9))
    poses = {
        frame: tuple(
            PersonPoseObservation(
                frame, item.track_id, "DETECTOR", item.frame_bbox, (1, 1, 0, 0), "LOW_QUALITY", None
            )
            for item in items
        )
        for frame, items in players.items()
    }
    actions = {(40, 7): ActionObservation(40, 7, "setting", 0.8)}

    done = finish_tracks(PeopleEvidence(players, poses, actions), {7: 4}, fps=FPS)

    assert all([item.track_id for item in items] == [4] for items in done.players.values())
    bridged = done.players[25][0]
    np.testing.assert_allclose(bridged.frame_bbox[0], 0.125, atol=1e-4)
    assert done.poses[25][0].bbox_source == "TRACKER_PROPAGATED"
    assert done.actions == {(40, 4): ActionObservation(40, 4, "setting", 0.8)}
    assert done.players[40][0].source_track_id == 4
