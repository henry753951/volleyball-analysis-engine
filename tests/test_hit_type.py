"""Hit types corrected by ball motion."""

from __future__ import annotations

import pytest

from volleyball_analysis_engine.hit_type import BallMotion, measure_ball_motion, refine_hit_type
from volleyball_analysis_engine.records import BallObservation, PlayerObservation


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
