"""Which side of the net a track belongs to."""

from volleyball_analysis_engine.court.ground import court_sides
from volleyball_analysis_engine.records import PlayerObservation


def test_no_side_for_somebody_at_the_net_or_seen_too_shortly() -> None:
    def player(frame: int, track: int, along: float) -> PlayerObservation:
        return PlayerObservation(
            frame_index=frame,
            source_track_id=track,
            track_id=track,
            frame_bbox=(0.4, 0.2, 0.6, 0.8),
            frame_foot_pos=(0.5, 0.8),
            court_pos=(along, 0.5),
        )

    players = {
        frame: (
            player(frame, 1, along),
            player(frame, 2, 0.8),
            *((player(frame, 3, 0.2),) if frame > 1 else ()),
        )
        for frame, along in enumerate((0.48, 0.51, 0.47, 0.52, 0.49, 0.5))
    }

    assert court_sides(players) == {1: "unknown", 2: "right", 3: "unknown"}
