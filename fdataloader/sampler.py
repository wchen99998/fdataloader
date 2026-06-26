from __future__ import annotations

import math
import os
from collections.abc import Iterator
from typing import Any


def _torch():
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is required for DataLoader sampling") from exc
    return torch


def _distributed_defaults(
    world_size: int | None,
    rank: int | None,
) -> tuple[int, int]:
    if world_size is not None and rank is not None:
        return int(world_size), int(rank)
    torch = _torch()
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return int(torch.distributed.get_world_size()), int(torch.distributed.get_rank())
    env_world_size, env_rank = _distributed_from_environment()
    resolved_world_size = world_size if world_size is not None else env_world_size
    resolved_rank = rank if rank is not None else env_rank
    return int(resolved_world_size or 1), int(resolved_rank or 0)


def _distributed_from_environment() -> tuple[int | None, int | None]:
    for world_name, rank_name in (
        ("WORLD_SIZE", "RANK"),
        ("SLURM_NTASKS", "SLURM_PROCID"),
        ("OMPI_COMM_WORLD_SIZE", "OMPI_COMM_WORLD_RANK"),
        ("MV2_COMM_WORLD_SIZE", "MV2_COMM_WORLD_RANK"),
        ("PMI_SIZE", "PMI_RANK"),
    ):
        world_raw = os.environ.get(world_name)
        rank_raw = os.environ.get(rank_name)
        if world_raw is None or rank_raw is None:
            continue
        return int(world_raw), int(rank_raw)
    return None, None


def _validate_distributed(world_size: int, rank: int) -> None:
    if world_size <= 0:
        raise ValueError("world_size must be positive")
    if not 0 <= rank < world_size:
        raise ValueError("rank must satisfy 0 <= rank < world_size")


class ChunkShuffleBatchSampler:
    """Batch sampler that keeps reads local to HDF5 row chunks.

    Blocks are shuffled globally, then partitioned by distributed rank. Rows inside
    each block can also be shuffled. This preserves most stochasticity while
    avoiding one compressed HDF5 chunk read per random sample.
    """

    def __init__(
        self,
        length: int,
        *,
        batch_size: int,
        chunk_rows: int,
        rows_per_block: int | None = None,
        shuffle: bool = True,
        seed: int = 0,
        drop_last: bool = False,
        world_size: int | None = None,
        rank: int | None = None,
    ) -> None:
        torch = _torch()
        self._torch = torch
        self.length = int(length)
        self.batch_size = int(batch_size)
        self.chunk_rows = max(1, int(chunk_rows))
        self.rows_per_block = max(
            self.chunk_rows,
            int(rows_per_block or math.ceil(batch_size / self.chunk_rows) * self.chunk_rows),
        )
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.drop_last = bool(drop_last)
        self.world_size, self.rank = _distributed_defaults(world_size, rank)
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        _validate_distributed(self.world_size, self.rank)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self) -> Iterator[list[int]]:
        torch = self._torch
        starts = list(range(0, self.length, self.rows_per_block))
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch)
        if self.shuffle:
            order = torch.randperm(len(starts), generator=generator).tolist()
            starts = [starts[i] for i in order]
        starts = starts[self.rank :: self.world_size]

        for block_start in starts:
            block_end = min(block_start + self.rows_per_block, self.length)
            rows = list(range(block_start, block_end))
            if self.shuffle:
                row_order = torch.randperm(len(rows), generator=generator).tolist()
                rows = [rows[i] for i in row_order]
            for offset in range(0, len(rows), self.batch_size):
                batch = rows[offset : offset + self.batch_size]
                if len(batch) < self.batch_size and self.drop_last:
                    continue
                yield batch

    def __len__(self) -> int:
        starts = list(range(0, self.length, self.rows_per_block))
        starts = starts[self.rank :: self.world_size]
        batches = 0
        for block_start in starts:
            block_len = min(self.rows_per_block, self.length - block_start)
            if self.drop_last:
                batches += block_len // self.batch_size
            else:
                batches += math.ceil(block_len / self.batch_size)
        return batches


class ShardedChunkShuffleBatchSampler:
    """Chunk-local batch sampler for one logical dataset split across HDF5 shards.

    Each shard contributes its own row blocks so a block never crosses an HDF5
    file boundary. Blocks are shuffled globally and partitioned by distributed
    rank, which works for multi-host launches as long as every rank sees the
    same ordered shard list.
    """

    def __init__(
        self,
        segments: list[tuple[int, int, int]] | list[dict[str, int]],
        *,
        batch_size: int,
        rows_per_block: int | None = None,
        shuffle: bool = True,
        seed: int = 0,
        drop_last: bool = False,
        world_size: int | None = None,
        rank: int | None = None,
    ) -> None:
        torch = _torch()
        self._torch = torch
        self.batch_size = int(batch_size)
        self.rows_per_block = None if rows_per_block is None else int(rows_per_block)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.drop_last = bool(drop_last)
        self.world_size, self.rank = _distributed_defaults(world_size, rank)
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        _validate_distributed(self.world_size, self.rank)
        self.blocks = self._build_blocks(segments)
        self.epoch = 0

    def _build_blocks(
        self,
        segments: list[tuple[int, int, int]] | list[dict[str, int]],
    ) -> list[tuple[int, int]]:
        blocks: list[tuple[int, int]] = []
        for segment in segments:
            if isinstance(segment, dict):
                start = int(segment["start"])
                length = int(segment["length"])
                chunk_rows = int(segment["chunk_rows"])
            else:
                start, length, chunk_rows = (int(value) for value in segment)
            if length < 0:
                raise ValueError("segment length must be non-negative")
            chunk_rows = max(1, chunk_rows)
            block_rows = self.rows_per_block
            if block_rows is None:
                block_rows = math.ceil(self.batch_size / chunk_rows) * chunk_rows
            block_rows = max(chunk_rows, int(block_rows))
            stop = start + length
            for block_start in range(start, stop, block_rows):
                blocks.append((block_start, min(block_start + block_rows, stop)))
        return blocks

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self) -> Iterator[list[int]]:
        torch = self._torch
        blocks = list(self.blocks)
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch)
        if self.shuffle:
            order = torch.randperm(len(blocks), generator=generator).tolist()
            blocks = [blocks[i] for i in order]
        blocks = blocks[self.rank :: self.world_size]

        for block_start, block_stop in blocks:
            rows = list(range(block_start, block_stop))
            if self.shuffle:
                row_order = torch.randperm(len(rows), generator=generator).tolist()
                rows = [rows[i] for i in row_order]
            for offset in range(0, len(rows), self.batch_size):
                batch = rows[offset : offset + self.batch_size]
                if len(batch) < self.batch_size and self.drop_last:
                    continue
                yield batch

    def __len__(self) -> int:
        blocks = self.blocks[self.rank :: self.world_size]
        batches = 0
        for block_start, block_stop in blocks:
            block_len = block_stop - block_start
            if self.drop_last:
                batches += block_len // self.batch_size
            else:
                batches += math.ceil(block_len / self.batch_size)
        return batches


def dataloader_kwargs_for_sampler(batch_sampler: Any) -> dict[str, Any]:
    return {
        "batch_sampler": batch_sampler,
        "batch_size": None,
        "shuffle": None,
        "sampler": None,
        "drop_last": False,
    }
