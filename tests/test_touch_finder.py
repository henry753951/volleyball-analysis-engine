"""Touches from the signs around every frame and the order of a rally."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from numpy.typing import NDArray

from volleyball_analysis_engine.association import HitAssociation
from volleyball_analysis_engine.pipeline import AnalysisPipeline
from volleyball_analysis_engine.records import (
    ActionObservation,
    BallObservation,
    PersonPoseObservation,
    PlayerObservation,
)
from volleyball_analysis_engine.touch_finder import (
    KINDS,
    best_sequence,
    find_touches,
    in_doubt,
    touch_model,
)
from volleyball_analysis_engine.touch_signs import TouchSigns

FPS = 60.0
Array = NDArray[np.float64]


def chances(*touches: tuple[int, str], count: int = 400) -> Array:
    """Give every moment a sure bump of its kind."""
    result = np.zeros((count, len(KINDS)))
    for frame, kind in touches:
        away = (np.arange(count) - frame) / FPS / 0.03
        result[:, KINDS.index(kind)] += 0.9 * np.exp(-0.5 * away**2)
    result[:, 0] = np.maximum(0.0, 1 - result.sum(axis=1))
    return result


def kinds(table: Array) -> list[tuple[int, str]]:
    """Read a rally with the order that ships with the engine."""
    model = touch_model()
    found = best_sequence(
        table, FPS, order=model.order, bias=model.bias, order_weight=model.order_weight
    )
    return [(touch.frame_index, touch.kind) for touch in found]


def test_a_block_may_follow_an_attack_within_a_few_frames() -> None:
    """Two touches of another kind that close are one."""
    rally = (60, "serve"), (120, "other"), (180, "other"), (240, "spike"), (245, "block")
    assert kinds(chances(*rally)) == list(rally)
    twice = kinds(chances((60, "serve"), (120, "other"), (126, "other")))
    assert [kind for _, kind in twice] == ["serve", "other"]


def test_the_ball_on_the_floor_is_no_touch_and_ends_the_rally() -> None:
    """Somebody who picks the ball up afterwards does not play it."""
    table = chances((60, "serve"), (120, "other"), (160, "floor"), (220, "other"))
    table[200:, 1:] *= 0.4
    table[:, 0] = np.maximum(0.0, 1 - table[:, 1:].sum(axis=1))
    assert kinds(table) == [(60, "serve"), (120, "other")]


def test_nothing_comes_before_the_serve() -> None:
    """The server bounces the ball first."""
    table = chances((60, "other"), (150, "serve"), (210, "other"), (270, "other"))
    assert kinds(table) == [(150, "serve"), (210, "other"), (270, "other")]


def signs(*, shift: float = 0.0, zoom: float = 1.0, ball: bool = True) -> TouchSigns:
    """Show an attack at frame 60 by one of six players, seen by a camera that may move."""
    count = 120

    def seen(frame: int, x: float, y: float) -> tuple[float, float]:
        return 0.5 + (x - 0.5) * zoom + shift * frame, 0.5 + (y - 0.5) * zoom

    balls = {
        f: BallObservation(
            f,
            seen(
                f,
                0.4 + (0.001 * (f - 60) if f < 60 else 0.01 * (f - 60)),
                0.3 + (0 if f < 60 else 0.004 * (f - 60)),
            ),
            0.9,
        )
        for f in range(count if ball else 0)
    }
    players: dict[int, tuple[PlayerObservation, ...]] = {}
    poses: dict[int, tuple[PersonPoseObservation, ...]] = {}
    for f in range(count):
        people: list[PlayerObservation] = []
        bodies: list[PersonPoseObservation] = []
        for track in range(6):
            x = 0.4 + 0.1 * track
            box = (*seen(f, x - 0.02, 0.3), *seen(f, x + 0.02, 0.5))
            hand = (*seen(f, x, 0.31), 0.9)
            people.append(
                PlayerObservation(f, track, track, box, seen(f, x, 0.5), (0.4 + 0.1 * track, 0.5))
            )
            bodies.append(
                PersonPoseObservation(
                    f, track, "DETECTOR", box, (1.0, 1.0, 0.0, 0.0), "AVAILABLE", (hand,) * 17
                )
            )
        players[f], poses[f] = tuple(people), tuple(bodies)
    return TouchSigns(
        balls=balls,
        players=players,
        poses=poses,
        actions={(f, 0): ActionObservation(f, 0, "spiking", 0.9) for f in range(50, 70)},
        phases=dict.fromkeys(range(62), "set") | dict.fromkeys(range(62, count), "spike"),
        groups=dict.fromkeys(range(62), "left set") | dict.fromkeys(range(62, count), "left spike"),
        count=count,
        fps=FPS,
        aspect_ratio=16 / 9,
    )


def test_an_attack_is_found_with_the_weights_that_ship() -> None:
    """The weights fit the signs, and the moment is the one at which the ball turns."""
    found = find_touches(signs())
    assert [touch.kind for touch in found] == ["spike"]
    assert abs(found[0].frame_index - 60) <= 4
    later = find_touches(signs(), first=80)
    assert all(touch.frame_index >= 80 for touch in later)


def test_signs_do_not_depend_on_the_camera() -> None:
    """Moving or zooming the picture leaves the speed and the hands as they are."""
    plain = signs()
    table = plain.table()
    names = [
        "near speed after",
        "near turn",
        "nearest hand from -0.05",
        "spiking at the ball from -0.05",
    ]
    columns = [plain.names.index(name) for name in names]
    for other in (signs(shift=0.001), signs(zoom=0.8)):
        np.testing.assert_allclose(
            other.table()[20:100, columns], table[20:100, columns], atol=0.05
        )


def test_no_ball_gives_no_touch_and_other_signs_are_refused() -> None:
    """Weights for other columns would give nonsense without an error."""
    assert find_touches(signs(ball=False)) == []
    model = touch_model()
    with pytest.raises(ValueError, match="other signs"):
        find_touches(signs(), model=replace(model, names=model.names[1:]))


def test_a_found_block_keeps_its_name() -> None:
    """The order of the rally decides about blocks, not the hands of one player."""
    nobody = HitAssociation(None, None, None, "no_player", None)

    def label(*, blocks: bool | None) -> str:
        return AnalysisPipeline._hit_label(  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]
            "blocking",
            None,
            nobody,
            opens_rally=False,
            receives_serve=False,
            follows_set=False,
            previous="spiking",
            attack=False,
            blocks=blocks,
        )

    assert label(blocks=True) == "blocking"
    assert label(blocks=None) == "blocking"
    assert label(blocks=False) == "digging"


def test_a_touch_that_only_one_model_believes_in_is_in_doubt() -> None:
    """Sure and confirmed is no doubt; unsure, or called something else, is one."""
    assert not in_doubt("spike", 0.8, {"spiking", "waiting"})
    assert in_doubt("spike", 0.3, {"spiking"})
    assert in_doubt("spike", 0.9, {"setting"})
    assert not in_doubt("other", 0.5, {"receive"})
