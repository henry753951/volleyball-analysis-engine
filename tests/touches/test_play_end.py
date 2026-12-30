"""Nothing that happens after the point is a touch of the rally."""

from volleyball_analysis_engine.records import GroupActivityObservation
from volleyball_analysis_engine.touches.play_end import LAST_TOUCH_SECONDS, play_ends


def _film(*parts: tuple[str, int]) -> dict[int, GroupActivityObservation]:
    labels = [label for label, count in parts for _ in range(count)]
    return {
        frame: GroupActivityObservation(frame, label, 0.9) for frame, label in enumerate(labels)
    }


def test_play_ends_when_the_teams_begin_to_cheer() -> None:
    for fps in (25.0, 50.0, 60.0):
        play = round(8 * fps)
        film = _film(("left winpoint", 20), ("right serve", play - 20), ("left winpoint", play))
        assert play_ends(film, fps) == play + round(LAST_TOUCH_SECONDS * fps)


def test_a_short_mistake_does_not_end_a_rally() -> None:
    film = _film(
        ("left serve", 60),
        ("right winpoint", 40),
        ("right pass", 90),
        ("right winpoint", 80),
        ("left set", 5),
        ("right winpoint", 60),
    )
    assert play_ends(film, 30) == 190 + 18


def test_a_film_that_is_cut_at_the_point_has_no_end_of_its_own() -> None:
    assert play_ends(_film(("left serve", 60), ("right spike", 90)), 30) is None
    assert play_ends({}, 30) is None
