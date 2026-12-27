"""Readers for pretokenized binary shards.

Shard layout: a header of 256 little-endian int32 values followed by the token
ids.  ``header[0]`` is the magic number 20240520, ``header[1]`` the version
(1: uint16 tokens, 2: uint32 tokens) and ``header[2]`` the number of tokens.
"""

from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import torch

MAGIC = 20240520
HEADER_INTS = 256
TOKEN_DTYPES = {1: np.uint16, 2: np.uint32}


def write_shard(path: str | Path, tokens: np.ndarray) -> None:
    """Write one shard; token ids above 65535 require the uint32 layout."""
    tokens = np.asarray(tokens)
    version = 1 if tokens.max(initial=0) < 2**16 else 2
    header = np.zeros(HEADER_INTS, dtype=np.int32)
    header[0], header[1], header[2] = MAGIC, version, len(tokens)
    with open(path, "wb") as handle:
        handle.write(header.tobytes())
        handle.write(tokens.astype(TOKEN_DTYPES[version]).tobytes())


class ShardData:
    """Sequential reader; each rank reads a disjoint stride of every shard."""

    def __init__(
        self,
        pattern: str,
        batch_size: int,
        ctx_len: int,
        device: torch.device,
        rank: int = 0,
        world_size: int = 1,
    ) -> None:
        self.files = [Path(path) for path in sorted(glob.glob(pattern))]
        if not self.files:
            raise FileNotFoundError(f"no shards match: {pattern}")
        self.batch_size = batch_size
        self.ctx_len = ctx_len
        self.device = device
        self.rank = rank
        self.world_size = world_size
        self.file_idx = -1
        self._load_next_shard()

    def _load_next_shard(self) -> None:
        self.file_idx = (self.file_idx + 1) % len(self.files)
        path = self.files[self.file_idx]
        header = np.fromfile(path, dtype=np.int32, count=HEADER_INTS)
        if len(header) != HEADER_INTS or int(header[0]) != MAGIC or int(header[1]) not in TOKEN_DTYPES:
            raise ValueError(f"{path}: not a token shard")
        self.token_dtype = np.dtype(TOKEN_DTYPES[int(header[1])])
        self.tokens = np.memmap(
            path, dtype=self.token_dtype, mode="r", offset=HEADER_INTS * 4, shape=(int(header[2]),)
        )
        self.pos = self.rank * self.batch_size * self.ctx_len

    def next_batch_array(self) -> np.ndarray:
        needed = self.batch_size * (self.ctx_len + 1)
        if needed >= len(self.tokens):
            raise ValueError(f"a batch needs {needed} tokens, shard has {len(self.tokens)}")
        if self.pos + needed > len(self.tokens):
            self._load_next_shard()
        chunk = np.asarray(self.tokens[self.pos : self.pos + needed], dtype=self.token_dtype)
        self.pos += self.world_size * self.batch_size * self.ctx_len
        return chunk.reshape(self.batch_size, self.ctx_len + 1)

    def next_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        seq = torch.from_numpy(self.next_batch_array().astype(np.int64, copy=False)).to(self.device)
        return seq[:, :-1], seq[:, 1:]


class ContiguousEvalData(ShardData):
    """Batches of contiguous windows for evaluation.

    Adjacent rows overlap by one token, so the targets of consecutive rows and
    batches form one uninterrupted token stream.
    """

    def next_batch_array(self) -> np.ndarray:
        needed = self.batch_size * self.ctx_len + 1
        if needed > len(self.tokens):
            raise ValueError(f"a batch needs {needed} tokens, shard has {len(self.tokens)}")
        if self.pos + needed > len(self.tokens):
            self._load_next_shard()
        chunk = np.asarray(self.tokens[self.pos : self.pos + needed], dtype=self.token_dtype)
        self.pos += self.batch_size * self.ctx_len
        return np.stack(
            [chunk[row * self.ctx_len : (row + 1) * self.ctx_len + 1] for row in range(self.batch_size)]
        )


class ShuffleBufferData:
    """Sequence-level shuffle buffer over a sequential shard reader."""

    def __init__(
        self,
        pattern: str,
        batch_size: int,
        ctx_len: int,
        device: torch.device,
        buffer_size: int = 10_000,
        seed: int = 42,
        rank: int = 0,
        world_size: int = 1,
    ) -> None:
        if buffer_size < batch_size:
            raise ValueError("shuffle buffer must hold at least one batch")
        self.batch_size = batch_size
        self.ctx_len = ctx_len
        self.device = device
        self.buffer_size = buffer_size
        self.rng = np.random.default_rng(seed)
        self.source = ShardData(pattern, batch_size, ctx_len, torch.device("cpu"), rank, world_size)
        self.buffer = np.empty((buffer_size, ctx_len + 1), dtype=self.source.token_dtype)
        self._pending: np.ndarray | None = None
        self._pending_idx = 0
        filled = 0
        while filled < buffer_size:
            rows = self.source.next_batch_array()
            take = min(len(rows), buffer_size - filled)
            self.buffer[filled : filled + take] = rows[:take]
            filled += take
            if take < len(rows):
                self._pending, self._pending_idx = rows, take

    def _next_sequence(self) -> np.ndarray:
        if self._pending is None or self._pending_idx >= len(self._pending):
            self._pending, self._pending_idx = self.source.next_batch_array(), 0
        row = self._pending[self._pending_idx]
        self._pending_idx += 1
        return row

    def next_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        out = np.empty((self.batch_size, self.ctx_len + 1), dtype=self.buffer.dtype)
        for row_idx in range(self.batch_size):
            buffer_idx = int(self.rng.integers(0, self.buffer_size))
            out[row_idx] = self.buffer[buffer_idx]
            self.buffer[buffer_idx] = self._next_sequence()
        seq = torch.from_numpy(out.astype(np.int64, copy=False)).to(self.device)
        return seq[:, :-1], seq[:, 1:]


def make_data_source(
    source: str,
    vocab_size: int,
    batch_size: int,
    ctx_len: int,
    device: torch.device,
    files: str | None = None,
    rank: int = 0,
    world_size: int = 1,
    shuffle_buffer_size: int = 10_000,
    shuffle_seed: int = 42,
):
    if not files:
        raise ValueError(f"data source {source!r} requires a shard pattern")
    if source == "shards":
        return ShardData(files, batch_size, ctx_len, device, rank, world_size)
    if source == "shuffle_buffer":
        return ShuffleBufferData(
            files, batch_size, ctx_len, device, shuffle_buffer_size, shuffle_seed, rank, world_size
        )
    raise ValueError(f"unknown data source: {source}")
