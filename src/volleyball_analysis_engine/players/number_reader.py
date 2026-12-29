"""Reads one- and two-digit numbers in small pictures.

A digits-only decoder for PARSeq (Bautista & Atienza, 2022, Apache-2.0): the same layers as the
published model, so its public weights load unchanged, without the packages it was trained with.
"""

# pyright: reportUnknownMemberType=false
from __future__ import annotations

import math
from collections import OrderedDict
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor, nn
from torch.nn import functional

HEIGHT, WIDTH = 32, 128
_DIM, _HEADS, _DEPTH = 384, 6, 12
_END, _BEGIN, _TOKENS = 0, 95, 97
"""Token 0 ends a text and tokens 1 to 10 are the digits."""


class _Attention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.qkv = nn.Linear(_DIM, 3 * _DIM)
        self.proj = nn.Linear(_DIM, _DIM)

    def forward(self, x: Tensor) -> Tensor:
        batch, length, _ = x.shape
        q, k, v = self.qkv(x).view(batch, length, 3, _HEADS, -1).permute(2, 0, 3, 1, 4)
        x = functional.scaled_dot_product_attention(q, k, v)
        return self.proj(x.transpose(1, 2).reshape(batch, length, _DIM))


class _Block(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(_DIM, eps=1e-6)
        self.attn = _Attention()
        self.norm2 = nn.LayerNorm(_DIM, eps=1e-6)
        self.mlp = nn.Sequential(
            OrderedDict(fc1=nn.Linear(_DIM, 4 * _DIM), act=nn.GELU(), fc2=nn.Linear(4 * _DIM, _DIM))
        )

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class _Encoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.patch_embed = nn.ModuleDict({"proj": nn.Conv2d(3, _DIM, (4, 8), (4, 8))})
        self.pos_embed = nn.Parameter(torch.zeros(1, HEIGHT // 4 * (WIDTH // 8), _DIM))
        self.blocks = nn.Sequential(*[_Block() for _ in range(_DEPTH)])
        self.norm = nn.LayerNorm(_DIM, eps=1e-6)

    def forward(self, x: Tensor) -> Tensor:
        patches = self.patch_embed["proj"](x).flatten(2).transpose(1, 2)
        return self.norm(self.blocks(patches + self.pos_embed))


class _DecoderLayer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.self_attn = nn.MultiheadAttention(_DIM, 2 * _HEADS, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(_DIM, 2 * _HEADS, batch_first=True)
        self.linear1, self.linear2 = nn.Linear(_DIM, 4 * _DIM), nn.Linear(4 * _DIM, _DIM)
        self.norm1, self.norm2 = nn.LayerNorm(_DIM), nn.LayerNorm(_DIM)
        self.norm_q, self.norm_c = nn.LayerNorm(_DIM), nn.LayerNorm(_DIM)

    def forward(self, query: Tensor, content: Tensor, memory: Tensor) -> Tensor:
        text = self.norm_c(content)
        x = query + self.self_attn(self.norm_q(query), text, text, need_weights=False)[0]
        x = x + self.cross_attn(self.norm1(x), memory, memory, need_weights=False)[0]
        return x + self.linear2(functional.gelu(self.linear1(self.norm2(x))))


class _Reader(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = _Encoder()
        self.decoder = nn.ModuleDict(
            {"layers": nn.ModuleList([_DecoderLayer()]), "norm": nn.LayerNorm(_DIM)}
        )
        self.head = nn.Linear(_DIM, _TOKENS - 2)
        self.text_embed = nn.ModuleDict({"embedding": nn.Embedding(_TOKENS, _DIM)})
        self.pos_queries = nn.Parameter(torch.zeros(1, 26, _DIM))

    def _next(self, memory: Tensor, tokens: Tensor) -> Tensor:
        """Probability of the token after ``tokens``."""
        length = tokens.shape[1]
        content = math.sqrt(_DIM) * self.text_embed["embedding"](tokens)
        # The first token stands for "no text yet" and has no place of its own.
        content[:, 1:] += self.pos_queries[:, : length - 1]
        query = self.pos_queries[:, length - 1 : length].expand(len(tokens), -1, -1)
        layers = cast("nn.ModuleList", self.decoder["layers"])
        x = cast("Tensor", layers[0](query, content, memory))
        return self.head(self.decoder["norm"](x)).squeeze(1).float().softmax(-1)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        memory = self.encoder(x)
        begin = torch.full((len(x), 1), _BEGIN, device=x.device)
        first = self._next(memory, begin)
        p1, a = first[:, 1:11].max(1, keepdim=True)
        tokens = torch.cat((begin, a + 1), 1)
        second = self._next(memory, tokens)
        p2, b = second[:, 1:11].max(1, keepdim=True)
        third = self._next(memory, torch.cat((tokens, b + 1), 1))
        numbers = torch.cat((a, 10 * a + b), 1)
        return numbers, torch.cat((p1 * second[:, :1], p1 * p2 * third[:, :1]), 1)


class NumberReader:
    """Own the model and read batches of RGB pictures."""

    def __init__(self, weights: Path, *, device: str) -> None:
        """Load the public weights."""
        payload: Any = torch.load(weights, map_location="cpu", weights_only=True)
        model = _Reader()
        model.load_state_dict({key.removeprefix("model."): item for key, item in payload.items()})
        self._model = model.to(device).eval()
        self._device = device

    def read(
        self, pictures: NDArray[np.uint8], batch_size: int = 256
    ) -> tuple[NDArray[np.int64], NDArray[np.float32]]:
        """Return the best one-digit and two-digit number of each picture and how likely each is.

        Everything that is not a number counts against both.
        """
        numbers: list[NDArray[np.int64]] = []
        chances: list[NDArray[np.float32]] = []
        with (
            torch.inference_mode(),
            torch.autocast(torch.device(self._device).type, dtype=torch.bfloat16),
        ):
            for start in range(0, len(pictures), batch_size):
                x = torch.from_numpy(pictures[start : start + batch_size]).to(self._device)
                number, chance = self._model(x.permute(0, 3, 1, 2).float() / 127.5 - 1)
                numbers.append(number.cpu().numpy())
                chances.append(chance.float().cpu().numpy())
        if not numbers:
            return np.zeros((0, 2), np.int64), np.zeros((0, 2), np.float32)
        return np.concatenate(numbers), np.concatenate(chances)
