"""The whole rally tells an attack from what only looks like one."""

from __future__ import annotations

from volleyball_analysis_engine.attack_reader import THRESHOLD, AttackReader
from volleyball_analysis_engine.hit_type import BallMotion, no_attack
from volleyball_analysis_engine.records import (
    ActionObservation,
    BallObservation,
    PersonPoseObservation,
    PlayerObservation,
)

FPS = 60.0
FRAMES = range(200)


def clip(phases: dict[int, str], groups: dict[int, str], *, court_x: float = 0.3) -> AttackReader:
    """Somebody who jumps with an arm at the ball, whatever that is."""
    joints = tuple([(0.5, 0.3, 0.9)] * 17)
    return AttackReader(
        balls={f: BallObservation(f, (0.5, 0.3), 0.9) for f in FRAMES},
        players={
            f: (
                PlayerObservation(
                    f, 7, 7, (0.45, 0.28, 0.55, 0.68), (0.5, 0.68), (court_x, 0.5), 0.9
                ),
            )
            for f in FRAMES
        },
        poses={
            f: (
                PersonPoseObservation(
                    f, 7, "DETECTOR", (0.45, 0.28, 0.55, 0.68), (1, 1, 0, 0), "AVAILABLE", joints
                ),
            )
            for f in FRAMES
        },
        actions={(f, 7): ActionObservation(f, 7, "spiking", 0.9) for f in FRAMES},
        phases=phases,
        groups=groups,
        fps=FPS,
        aspect_ratio=16 / 9,
    )


def test_the_same_jump_is_an_attack_or_a_set_by_what_the_ball_does() -> None:
    before = dict.fromkeys(range(100), "set")
    attack = clip(
        before | dict.fromkeys(range(100, 200), "spike"), dict.fromkeys(FRAMES, "left spike")
    )
    pass_on = clip(
        dict.fromkeys(range(100), "receive") | dict.fromkeys(range(100, 200), "set"),
        dict.fromkeys(FRAMES, "left set"),
    )
    touches = [10, 50, 100, 120]
    assert attack.read(touches)[2].chance > THRESHOLD
    assert attack.read(touches)[2].attacker == 7
    assert pass_on.read(touches)[2].chance < THRESHOLD
    assert attack.read([]) == []


def test_a_serve_is_seen_from_the_state_of_the_ball_and_the_end_line() -> None:
    phases = dict.fromkeys(range(60), "dead") | dict.fromkeys(range(60, 120), "serve")
    assert clip(phases, {}, court_x=0.01).serve_before(0, 110) == 60
    assert clip(phases, {}, court_x=0.4).serve_before(0, 110) is None
    assert clip(dict.fromkeys(FRAMES, "dead"), {}, court_x=0.01).serve_before(0, 110) is None


def test_what_is_no_attack_gets_the_name_of_the_touch_it_was() -> None:
    high, low = BallMotion(None, None, 0.0), BallMotion(None, None, 0.5)
    assert no_attack("spiking", high, previous="digging") == "setting"
    assert no_attack("spiking", low, previous="spiking") == "digging"
    assert no_attack("blocking", high, previous="spiking") == "blocking"
    assert no_attack("blocking", high, previous="serving") == "digging"
    assert no_attack("setting", low, previous=None) == "setting"
