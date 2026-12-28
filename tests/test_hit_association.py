"""Action-aware hitter association regression tests."""

from dataclasses import replace

import pytest

from volleyball_analysis_engine.association import HitAssociation, associate_hit
from volleyball_analysis_engine.records import (
    ActionObservation,
    BallObservation,
    CourtSide,
    PersonPoseObservation,
    PlayerObservation,
)


def player(frame: int, source_track_id: int) -> PlayerObservation:
    return PlayerObservation(
        frame_index=frame,
        source_track_id=source_track_id,
        track_id=source_track_id,
        frame_bbox=(0.40, 0.25, 0.60, 0.80),
        frame_foot_pos=(0.50, 0.80),
        court_pos=(0.25 if source_track_id % 2 else 0.75, 0.50),
        confidence=0.90,
    )


def associate(
    *,
    anchor: int,
    players: dict[int, tuple[PlayerObservation, ...]],
    actions: dict[tuple[int, int], ActionObservation],
    poses: dict[int, tuple[PersonPoseObservation, ...]] | None = None,
    ball_position: tuple[float, float] = (0.50, 0.45),
    expected_side: CourtSide = "unknown",
) -> HitAssociation:
    return associate_hit(
        anchor_frame=anchor,
        previous_anchor_frame=0,
        next_anchor_frame=30,
        is_terminal=False,
        balls={frame: BallObservation(frame, ball_position, 0.95) for frame in range(1, 30)},
        players=players,
        actions=actions,
        poses=poses,
        frame_width=1920,
        frame_height=1080,
        action_search_radius=6,
        expected_side=expected_side,
    )


def pose(
    frame: int,
    track_id: int,
    *,
    wrist: tuple[float, float],
) -> PersonPoseObservation:
    keypoints = [(-1.0, -1.0, -1.0)] * 17
    keypoints[7] = (wrist[0], wrist[1] + 0.06, 0.90)
    keypoints[9] = (wrist[0], wrist[1], 0.95)
    return PersonPoseObservation(
        frame_index=frame,
        track_id=track_id,
        bbox_source="DETECTOR",
        frame_bbox=(0.40, 0.25, 0.60, 0.80),
        crop_transform=(1 / 1920, 1 / 1080, 0.40, 0.25),
        status="AVAILABLE",
        keypoints=tuple(keypoints),
    )


def test_nearby_spiking_actor_wins_before_spatial_only_fallback() -> None:
    result = associate(
        anchor=10,
        players={10: (player(10, 1),), 12: (player(12, 2),)},
        actions={(12, 2): ActionObservation(12, 2, "spiking", 0.92)},
    )

    assert result.player is not None
    assert result.player.source_track_id == 2
    assert result.observation_frame == 12
    assert result.mode == "action_spiking_ball_iou"


def test_setting_actor_is_found_before_the_manual_anchor() -> None:
    result = associate(
        anchor=10,
        players={8: (player(8, 3),)},
        actions={(8, 3): ActionObservation(8, 3, "setting", 0.87)},
    )

    assert result.player is not None
    assert result.player.source_track_id == 3
    assert result.observation_frame == 8
    assert result.mode == "action_setting_ball_iou"


def test_spatial_fallback_searches_symmetrically_before_anchor() -> None:
    result = associate(
        anchor=10,
        players={7: (player(7, 4),)},
        actions={},
    )

    assert result.player is not None
    assert result.player.source_track_id == 4
    assert result.observation_frame == 7
    assert result.mode == "nearby_player_frames_at_fixed_hit_ball"


def test_setting_action_does_not_validate_a_ball_near_the_players_feet() -> None:
    result = associate(
        anchor=10,
        players={10: (player(10, 5),)},
        actions={(10, 5): ActionObservation(10, 5, "setting", 0.95)},
        ball_position=(0.50, 0.82),
    )

    assert result.player is not None
    assert result.mode == "direct_hit_ball_iou"


def test_reliable_hand_pose_wins_before_action_and_bbox_fallbacks() -> None:
    result = associate(
        anchor=10,
        players={10: (player(10, 1), player(10, 2))},
        actions={(10, 2): ActionObservation(10, 2, "spiking", 0.99)},
        poses={
            10: (
                pose(10, 1, wrist=(0.505, 0.45)),
                pose(10, 2, wrist=(0.70, 0.45)),
            )
        },
    )

    assert result.player is not None
    assert result.player.track_id == 1
    assert result.mode == "pose_hand_nearest"
    assert result.evidence["best"]["geometry"] == "left_hand"
    assert result.hand_distance is not None


def test_of_two_equally_near_hands_the_one_playing_the_ball_wins() -> None:
    result = associate(
        anchor=10,
        players={10: (player(10, 1), player(10, 2))},
        actions={
            (10, 1): ActionObservation(10, 1, "standing", 0.99),
            (10, 2): ActionObservation(10, 2, "spiking", 0.99),
        },
        poses={
            10: (
                pose(10, 1, wrist=(0.49, 0.45)),
                pose(10, 2, wrist=(0.51, 0.45)),
            )
        },
    )

    assert result.player is not None
    assert result.player.track_id == 2
    assert result.mode == "pose_hand_nearest"


def test_hand_distance_is_the_same_in_both_picture_directions() -> None:
    # 192 pixels to the side against 162 pixels above: the hand above is nearer.
    result = associate(
        anchor=10,
        players={10: (player(10, 1), player(10, 2))},
        actions={},
        poses={
            10: (
                pose(10, 1, wrist=(0.60, 0.45)),
                pose(10, 2, wrist=(0.50, 0.60)),
            )
        },
    )

    assert result.player is not None
    assert result.player.track_id == 2


def test_hands_are_compared_with_the_ball_of_the_same_frame() -> None:
    frames = range(7, 14)
    result = associate_hit(
        anchor_frame=10,
        previous_anchor_frame=0,
        next_anchor_frame=30,
        is_terminal=False,
        balls={frame: BallObservation(frame, (0.05 * frame, 0.45), 0.95) for frame in frames},
        players={frame: (player(frame, 1), player(frame, 2)) for frame in frames},
        actions={},
        # The second player only reaches where the ball is three frames later.
        poses={
            frame: (pose(frame, 1, wrist=(0.52, 0.45)), pose(frame, 2, wrist=(0.65, 0.45)))
            for frame in frames
        },
        frame_width=1920,
        frame_height=1080,
        action_search_radius=6,
    )

    assert result.player is not None
    assert result.player.track_id == 1


def test_a_ball_far_from_every_hand_falls_back_to_the_box() -> None:
    result = associate(
        anchor=10,
        players={10: (player(10, 1),)},
        actions={},
        poses={10: (pose(10, 1, wrist=(0.95, 0.10)),)},
    )

    assert result.mode == "direct_hit_ball_iou"
    assert result.evidence["pose_fallback_reason"] == "outside_distance_gate"


@pytest.mark.parametrize(("side", "hitter"), [("left", 1), ("right", 2)])
def test_at_the_net_the_team_that_has_the_ball_decides(side: CourtSide, hitter: int) -> None:
    result = associate(
        anchor=10,
        players={10: (player(10, 1), player(10, 2))},
        actions={},
        poses={10: (pose(10, 1, wrist=(0.49, 0.45)), pose(10, 2, wrist=(0.51, 0.45)))},
        expected_side=side,
    )

    assert result.player is not None
    assert result.player.track_id == hitter


def test_the_block_waits_for_the_attack() -> None:
    """Its hands are nearer to the ball, but only an attack can be blocked."""
    blocker, hitter = player(10, 1), player(10, 2)
    actions = {
        (frame, track): ActionObservation(frame, track, label, 0.9)
        for frame in range(1, 30)
        for track, label in ((1, "blocking"), (2, "spiking"))
    }
    poses = {10: (pose(10, 1, wrist=(0.50, 0.44)), pose(10, 2, wrist=(0.40, 0.44)))}

    def hit(*, after_attack: bool) -> int | None:
        found = associate_hit(
            anchor_frame=10,
            previous_anchor_frame=0,
            next_anchor_frame=30,
            is_terminal=False,
            balls={frame: BallObservation(frame, (0.50, 0.45), 0.95) for frame in range(1, 30)},
            players={
                10: (replace(blocker, court_side="left"), replace(hitter, court_side="right"))
            },
            actions=actions,
            poses=poses,
            frame_width=1920,
            frame_height=1080,
            action_search_radius=6,
            after_attack=after_attack,
        )
        return None if found.player is None else found.player.track_id

    assert hit(after_attack=False) == 2
    assert hit(after_attack=True) == 1
