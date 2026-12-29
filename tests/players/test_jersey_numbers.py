"""Shirt numbers become names only when they are certain."""

from collections import Counter

import numpy as np
import torch

from volleyball_analysis_engine.players import number_reader
from volleyball_analysis_engine.players.jersey_numbers import JerseyNumber, decide


def test_only_certain_numbers_are_kept() -> None:
    """Few looks or two similar candidates give no number."""
    votes: dict[int, Counter[int]] = {
        1: Counter({8: 31.3, 1: 0.7}),
        2: Counter({7: 3.4}),
        3: Counter({5: 5.2, 7: 3.0}),
        4: Counter(),
    }
    assert decide(votes) == (JerseyNumber(1, 8, 31.3),)


def test_a_half_hidden_number_is_the_longer_one() -> None:
    """A turned player shows 5 of 55; a few misread looks do not turn 8 into 81."""
    votes: dict[int, Counter[int]] = {1: Counter({5: 9.0, 55: 4.0}), 2: Counter({8: 82.0, 81: 0.8})}
    assert decide(votes) == (JerseyNumber(1, 55, 13.0), JerseyNumber(2, 8, 82.0))


def test_reader_loads_the_published_layout(tmp_path: object) -> None:
    """The weights are the published ones, so names and shapes must stay as they are."""
    model = number_reader._Reader()  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]
    names = set(model.state_dict())
    assert {
        "encoder.patch_embed.proj.weight",
        "encoder.blocks.11.attn.qkv.bias",
        "decoder.layers.0.cross_attn.in_proj_weight",
        "text_embed.embedding.weight",
        "pos_queries",
    } <= names
    path = f"{tmp_path}/weights.pt"
    torch.save(model.state_dict(), path)
    reader = number_reader.NumberReader(path, device="cpu")  # type: ignore[arg-type]
    numbers, chances = reader.read(np.zeros((3, 32, 128, 3), np.uint8), batch_size=2)
    assert numbers.shape == chances.shape == (3, 2)
    assert ((numbers >= 0) & (numbers < 100)).all()
