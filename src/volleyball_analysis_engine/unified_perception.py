"""Per-frame inference for the host-provided unified volleyball perception model.

The model code and weights are supplied by the host and are not part of this repository. Every
source frame is perceived independently, so a clip can be batched; only the ball trajectory prior
and the group-activity window carry state from one frame to the next.
"""

from __future__ import annotations

import importlib
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

INPUT_WIDTH, INPUT_HEIGHT = 1024, 576
MODEL_RATE_HZ = 30.0
"""Frame rate of the footage the model was trained on; its time codes count these frames."""
GROUP_SPACING = 2
"""Group activity reads observations two training frames apart."""
GROUP_WINDOW = 7
MAX_PEOPLE = 60


@dataclass(slots=True)
class ClipState:
    """State carried between consecutive batches of one clip."""

    track: list[Any] = field(default_factory=list[Any])
    fusion: Any = None
    tokens: list[Any] = field(default_factory=list[Any])
    stamps: list[Any] = field(default_factory=list[Any])


@dataclass(frozen=True, slots=True)
class FramePerception:
    """Raw evidence of one frame in normalized image coordinates."""

    boxes: NDArray[np.float32]
    scores: NDArray[np.float32]
    keypoints: NDArray[np.float32]
    keypoint_scores: NDArray[np.float32]
    actions: NDArray[np.float32]
    identities: NDArray[np.float32]
    """What the model remembers a person by, one unit vector each."""
    ball_candidates: NDArray[np.float32]
    ball_scores: NDArray[np.float32]
    ball_plain_scores: NDArray[np.float32]
    court_points: NDArray[np.float32]
    court_inside: NDArray[np.float32]
    court_score: float
    court_valid: bool
    group: NDArray[np.float32] | None


class UnifiedPerception:
    """Own one copy of the model and run it on batches of frames."""

    def __init__(self, root: Path, *, device: str, batch_size: int = 8) -> None:
        """Keep paths only; weights are loaded on first use."""
        self.batch_size = batch_size
        self.root = root
        self.device = device
        self._model: Any = None
        self.action_names: tuple[str, ...] = ()
        self.group_names: tuple[str, ...] = ()

    @property
    def checkpoint(self) -> Path:
        """Location of the perception weights."""
        return self.root / "perception.pth"

    def validate_assets(self) -> None:
        """Fail before worker registration when model code or weights are absent."""
        for name in ("config.yml", "perception.pth", "source/causal_multitask/unified_model.py"):
            if not (self.root / name).is_file():
                message = f"missing unified perception asset: {self.root / name}"
                raise FileNotFoundError(message)

    def load(self) -> Any:  # noqa: ANN401
        """Load the model once."""
        if self._model is not None:
            return self._model
        import torch

        self.validate_assets()
        source = str((self.root / "source").resolve())
        if source not in sys.path:
            sys.path.append(source)
        importlib.import_module("causal_multitask.registry")
        core: Any = importlib.import_module("engine.core")
        metadata: Any = importlib.import_module("engine.volleyball_metadata")
        self.action_names = tuple(metadata.ACTION_NAMES)
        self.group_names = tuple(metadata.GROUP_ACTIVITY_NAMES)
        config: Any = core.YAMLConfig(str(self.root / "config.yml"))
        config.yaml_cfg["UnifiedModel"]["pretrained"] = None
        model: Any = config.model
        payload: Any = torch.load(self.checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(payload["model"], strict=True)
        self._model = model.to(self.device).deploy()
        return self._model

    def infer(
        self,
        frames: Sequence[tuple[NDArray[np.uint8], NDArray[np.uint8], NDArray[np.uint8]]],
        times: Sequence[float],
        group_rows: Sequence[int],
        state: ClipState,
    ) -> list[FramePerception]:
        """Perceive ordered (image, previous, before) RGB triplets of one clip.

        ``times`` are positions in training frames. ``group_rows`` selects the rows that belong to
        the group-activity cadence.
        """
        import torch

        model = self.load()
        inference: Any = importlib.import_module("causal_multitask.inference")
        count = len(frames)
        size = max(count, self.batch_size)
        # A constant batch shape lets one compiled graph serve every clip, including its tail.
        frames = [*frames, *([frames[-1]] * (size - count))]
        times = [*times, *([times[-1]] * (size - count))]
        device = self.device

        def stack(slot: int) -> Any:  # noqa: ANN401
            batch: Any = torch.from_numpy(np.stack([item[slot] for item in frames]))  # pyright: ignore[reportUnknownMemberType]
            return batch.to(device, non_blocking=True).permute(0, 3, 1, 2).contiguous()

        image = stack(0)
        motion = torch.stack((stack(1), stack(2)), dim=1)
        clock = torch.tensor(list(times), device=device, dtype=torch.float32)
        groups: dict[int, NDArray[np.float32]] = {}
        with (
            torch.inference_mode(),
            torch.autocast(torch.device(device).type, dtype=torch.bfloat16),
        ):
            out, states, level, context, _, _ = model._perceive(image, motion, clock[:, None], size)
            state.track = self._decode_ball(model, level, out, clock, state.track, count)
            out = model._frame_heads(out, states, None)
            for row in group_rows:
                view = {
                    key: value[row : row + 1]
                    for key, value in out.items()
                    if torch.is_tensor(value) and value.ndim and value.shape[0] == size
                }
                now = clock[row : row + 1]
                summary, state.fusion, _ = model.fusion.step(view, state.fusion, now)
                if model.group_context is not None:
                    scene = model.group_context(context[row : row + 1]).to(summary.dtype)
                    summary = torch.cat((scene, summary), 1)
                state.tokens = [*state.tokens, summary][-GROUP_WINDOW:]
                state.stamps = [*state.stamps, now][-GROUP_WINDOW:]
                logits = model.group_head(state.tokens, torch.stack(state.stamps, 1)).float()
                prior = torch.log(torch.tensor(inference.GROUP_COUNTS, device=device).float())
                groups[row] = (logits + prior).softmax(-1)[0].cpu().numpy()
            result: dict[str, Any] = inference.postprocess_frame(out, (1.0, 1.0))
            rows = torch.arange(size, device=device)[:, None]
            query = result["query_indices"]
            prior = torch.log(torch.tensor(inference.ACTION_COUNTS, device=device).float())
            actions = (out["pred_actions"].float()[rows, query] + prior).softmax(-1)
            actionness = out["pred_actionness"].float()[rows, query].sigmoid()
            actions = actions * actionness.reshape(size, -1, 1)
            identities = out["pred_track_embed"].float()[rows, query]
            slots = out["ball_slot_logit"].float().sigmoid()
            slots = slots * out["ball_slot_quality"].float().sigmoid()
            inside = out["pred_court_visibility"].float()

        def cpu(value: Any) -> Any:  # noqa: ANN401
            return value.float().cpu().numpy()

        boxes = cpu(result["person_boxes"])[:, :MAX_PEOPLE]
        scores = cpu(result["person_scores"])[:, :MAX_PEOPLE]
        points = cpu(result["human_keypoints"])[:, :MAX_PEOPLE]
        visible = cpu(result["human_confidence"])[:, :MAX_PEOPLE]
        labels = cpu(actions)[:, :MAX_PEOPLE]
        known = cpu(identities)[:, :MAX_PEOPLE]
        candidates = cpu(out["pred_ball_candidates"])
        ranked = cpu(out["pred_ball_candidate_scores"])
        plain = cpu(slots)
        court = cpu(out["pred_court_points"])
        court_inside = cpu(inside)
        court_score = cpu(out["pred_court_evidence_score"])
        court_valid = result["court_valid"].cpu().numpy()
        return [
            FramePerception(
                boxes=boxes[row],
                scores=scores[row],
                keypoints=points[row],
                keypoint_scores=visible[row],
                actions=labels[row],
                identities=known[row],
                ball_candidates=candidates[row],
                ball_scores=ranked[row],
                ball_plain_scores=plain[row],
                court_points=court[row],
                court_inside=court_inside[row],
                court_score=float(court_score[row]),
                court_valid=bool(court_valid[row]),
                group=groups.get(row),
            )
            for row in range(count)
        ]

    @staticmethod
    def _decode_ball(
        model: Any,  # noqa: ANN401
        level: Any,  # noqa: ANN401
        out: dict[str, Any],
        clock: Any,  # noqa: ANN401
        track: list[Any],
        count: int,
    ) -> list[Any]:
        """Decode the ball frame by frame; padding rows never enter the trajectory."""
        size = len(clock)
        hw = (INPUT_HEIGHT, INPUT_WIDTH)
        if count == size:
            return model._decode_balls(level, out, clock[None], 1, size, hw, track)
        padded = dict(out)
        model._decode_balls(level, padded, clock[None], 1, size, hw, track)
        out.update({key: item for key, item in padded.items() if key.startswith("pred_ball")})
        real = {key: item[:count] for key, item in out.items() if key.startswith("ball_slot")}
        return model._decode_balls(level[:count], real, clock[None, :count], 1, count, hw, track)
