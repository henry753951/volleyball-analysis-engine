"""Hit types corrected by ball motion."""

from __future__ import annotations

import pytest

from volleyball_analysis_engine.records import (
    ActionObservation,
    BallObservation,
    PlayerObservation,
)
from volleyball_analysis_engine.touches.hit_type import (
    BallMotion,
    contact_action,
    hit_label,
    is_serve,
    measure_ball_motion,
    next_side,
    refine_hit_type,
)
from volleyball_analysis_engine.touches.hitter import HitAssociation


@pytest.mark.parametrize(
    ("label", "incoming", "outgoing", "reach", "expected"),
    [
        ("setting", (1, 3), (14, 8), -0.01, "spiking"),
        ("digging", (1, 6), (15.8, 1), -0.02, "spiking"),
        ("blocking", (1, 6), (15.8, 1), -0.02, "blocking"),
        ("digging", (20, 9), (6, -12), 0.17, "digging"),
        ("digging", (1, 3), (1, -4), -0.02, "setting"),
        ("digging", (1, 3), (1, -4), 0.2, "digging"),
        ("setting", (1, 4), (1, -4), 0.04, "setting"),
        ("digging", (1, 3), (14, 8), 0.8, "digging"),
    ],
)
def test_ball_motion_decides_between_attack_set_and_dig(
    label: str,
    incoming: tuple[float, float],
    outgoing: tuple[float, float],
    reach: float,
    expected: str,
) -> None:
    motion = BallMotion(incoming, outgoing, reach)

    assert refine_hit_type(label, motion, receives_serve=False) == expected


@pytest.mark.parametrize("label", ["digging", "setting"])
def test_first_touch_after_the_serve_is_a_reception(label: str) -> None:
    motion = BallMotion((1, 3), (1, -4), -0.02)

    assert refine_hit_type(label, motion, receives_serve=True) == "digging"


def test_unknown_motion_keeps_the_label() -> None:
    assert refine_hit_type("setting", None, receives_serve=False) == "setting"
    hidden = BallMotion(None, None, 0.0)
    assert refine_hit_type("digging", hidden, receives_serve=False) == "digging"


def test_speed_is_scaled_by_the_height_of_the_hitter() -> None:
    player = PlayerObservation(
        frame_index=30,
        source_track_id=1,
        track_id=1,
        frame_bbox=(0.4, 0.4, 0.5, 0.6),
        frame_foot_pos=(0.45, 0.6),
        court_pos=None,
        confidence=0.9,
    )
    # One box height (1.85 m) every 0.1 s after the contact, straight down.
    balls = {
        frame: BallObservation(frame, (0.45, 0.4 + max(0, frame - 30) * 0.2 / 6), 0.9)
        for frame in range(61)
    }

    motion = measure_ball_motion(
        balls, player, anchor_frame=30, contact_ball=balls[30], fps=60, aspect_ratio=16 / 9
    )

    assert motion is not None
    assert motion.outgoing == pytest.approx((0, 18.5), abs=1e-6)
    assert motion.incoming == pytest.approx((0, 0), abs=1e-6)
    assert motion.reach == pytest.approx(0)


@pytest.mark.parametrize(
    ("hand_distance", "expected"), [(0.05, "setting"), (0.2, "digging"), (None, "digging")]
)
def test_a_ball_on_the_fingers_is_set_and_on_the_forearm_is_dug(
    hand_distance: float | None, expected: str
) -> None:
    motion = BallMotion((1, 5), (1, -5), 0.05)

    label = refine_hit_type("digging", motion, receives_serve=False, hand_distance=hand_distance)

    assert label == expected


@pytest.mark.parametrize(
    ("court_x", "reach", "expected"),
    [
        (-0.1, 0.0, True),
        (1.05, -0.1, True),
        (0.88, -0.1, True),
        (0.3, -0.04, False),
        (0.01, 0.12, True),
        (0.05, 0.3, False),
        (None, 0.0, True),
        (None, 0.3, False),
    ],
)
def test_a_serve_is_played_overhead_near_the_end_line(
    court_x: float | None, reach: float, *, expected: bool
) -> None:
    assert is_serve(BallMotion((1, 1), (12, -2), reach), court_x) is expected


@pytest.mark.parametrize(
    ("follows_set", "outgoing", "expected"),
    [(True, (4, -1), "spiking"), (True, (2, -6), "setting"), (False, (4, -1), "setting")],
)
def test_a_blocked_attack_after_a_set_stays_an_attack(
    outgoing: tuple[float, float], expected: str, *, follows_set: bool
) -> None:
    motion = BallMotion((1, 4), outgoing, 0.0)

    label = refine_hit_type("setting", motion, receives_serve=False, follows_set=follows_set)

    assert label == expected


def test_the_ball_stays_with_a_team_until_it_is_served_or_attacked() -> None:
    assert next_side("left", "setting") == "left"
    assert next_side("right", "digging") == "right"
    assert next_side("left", "serving") == "right"
    assert next_side("right", "spiking") == "left"
    assert next_side("left", "blocking") == "unknown"
    assert next_side("unknown", "setting") == "unknown"


def _action(frame: int, label: str, confidence: float) -> tuple[tuple[int, int], ActionObservation]:
    return (frame, 7), ActionObservation(frame, 7, label, confidence)


def test_hit_type_is_the_ball_action_seen_most_around_the_contact() -> None:
    actions = dict(
        [
            _action(8, "spiking", 0.4),
            _action(9, "spiking", 0.4),
            _action(10, "standing", 0.9),
            _action(11, "setting", 0.6),
        ]
    )

    found = contact_action(actions, frame=10, track=7, radius=3)

    assert found is not None
    assert (found.label, found.frame_index) == ("spiking", 9)


def test_a_falling_player_who_touches_the_ball_is_digging() -> None:
    actions = dict([_action(9, "falling", 0.8), _action(10, "moving", 0.9)])

    found = contact_action(actions, frame=10, track=7, radius=3)

    assert found is not None
    assert found.label == "digging"


def test_without_a_ball_action_the_nearest_frame_is_reported() -> None:
    actions = dict([_action(5, "moving", 0.9), _action(10, "standing", 0.5)])

    found = contact_action(actions, frame=10, track=7, radius=6)

    assert found is not None
    assert found.label == "standing"


def test_a_found_block_keeps_its_name() -> None:
    """The order of the rally decides about blocks, not the hands of one player."""
    nobody = HitAssociation(None, None, None, "no_player", None)

    def label(*, blocks: bool | None) -> str:
        return hit_label("blocking", None, nobody, previous="spiking", attack=False, blocks=blocks)

    assert label(blocks=True) == "blocking"
    assert label(blocks=None) == "blocking"
    assert label(blocks=False) == "digging"
