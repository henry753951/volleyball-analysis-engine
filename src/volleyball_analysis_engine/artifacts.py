"""Developer-facing data written from real inference."""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from .records import ActionObservation, BallObservation, CourtFrame, FrameObservation


def write_inference_artifacts(
    *,
    output_dir: Path,
    clip_path: Path,
    frames: list[FrameObservation],
    balls: dict[int, BallObservation],
    courts: dict[int, CourtFrame],
    actions: dict[tuple[int, int], ActionObservation],
    fps: float,
) -> None:
    """Write the raw observations and a manifest that names them."""
    output_dir.mkdir(parents=True, exist_ok=True)
    tracks_path = output_dir / "tracks.jsonl"
    ball_path = output_dir / "ball.jsonl"
    court_path = output_dir / "court.jsonl"
    action_path = output_dir / "actions.jsonl"
    _write_jsonl(
        tracks_path,
        (
            {
                "frame_index": frame.frame_index,
                "players": [
                    {
                        "track_id": player.track_id,
                        "source_track_id": player.source_track_id,
                        "frame_bbox": player.frame_bbox,
                        "frame_foot_pos": player.frame_foot_pos,
                        "court_pos": player.court_pos,
                        "confidence": player.confidence,
                    }
                    for player in frame.players
                ],
            }
            for frame in frames
        ),
    )
    _write_jsonl(
        ball_path,
        (
            {
                "frame_index": ball.frame_index,
                "frame_pos": ball.frame_pos,
                "confidence": ball.confidence,
            }
            for ball in balls.values()
        ),
    )
    _write_jsonl(
        court_path,
        (
            {
                "frame_index": court.frame_index,
                "available": court.available,
                "keypoints": [
                    {
                        "index": point.index,
                        "frame_pos_px": point.frame_pos_px,
                        "confidence": point.confidence,
                        "world_pos_m": point.world_pos_m,
                    }
                    for point in court.keypoints
                ],
            }
            for court in courts.values()
        ),
    )
    _write_jsonl(
        action_path,
        (
            {
                "frame_index": action.frame_index,
                "track_id": action.track_id,
                "label": action.label,
                "confidence": action.confidence,
            }
            for action in actions.values()
        ),
    )
    manifest_path = output_dir / "inference-manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": "1.0.0",
                "source": "real_clip_inference",
                "clip": str(clip_path.resolve()),
                "frame_count": len(frames),
                "fps": fps,
                "files": {
                    "tracks": tracks_path.name,
                    "ball": ball_path.name,
                    "court": court_path.name,
                    "actions": action_path.name,
                },
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def _write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")))
            stream.write("\n")
    temporary.replace(path)
