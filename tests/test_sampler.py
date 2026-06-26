from __future__ import annotations

from fdataloader.sampler import ChunkShuffleBatchSampler, ShardedChunkShuffleBatchSampler


def test_chunk_sampler_partitions_ranks_without_overlap() -> None:
    samplers = [
        ChunkShuffleBatchSampler(
            10_000,
            batch_size=128,
            chunk_rows=224,
            rows_per_block=448,
            shuffle=True,
            seed=17,
            world_size=2,
            rank=rank,
            drop_last=True,
        )
        for rank in range(2)
    ]
    rank_rows = [set(row for batch in sampler for row in batch) for sampler in samplers]

    assert rank_rows[0]
    assert rank_rows[1]
    assert rank_rows[0].isdisjoint(rank_rows[1])


def test_sampler_reads_distributed_environment(monkeypatch) -> None:
    monkeypatch.setenv("WORLD_SIZE", "4")
    monkeypatch.setenv("RANK", "2")

    sampler = ChunkShuffleBatchSampler(
        100,
        batch_size=8,
        chunk_rows=4,
        shuffle=False,
    )

    assert sampler.world_size == 4
    assert sampler.rank == 2


def test_explicit_zero_rank_overrides_distributed_environment(monkeypatch) -> None:
    monkeypatch.setenv("WORLD_SIZE", "4")
    monkeypatch.setenv("RANK", "2")

    sampler = ChunkShuffleBatchSampler(
        100,
        batch_size=8,
        chunk_rows=4,
        shuffle=False,
        world_size=4,
        rank=0,
    )

    assert sampler.world_size == 4
    assert sampler.rank == 0


def test_sharded_sampler_partitions_without_crossing_shards() -> None:
    segments = [(0, 10, 4), (10, 7, 4)]
    samplers = [
        ShardedChunkShuffleBatchSampler(
            segments,
            batch_size=5,
            rows_per_block=8,
            shuffle=False,
            world_size=2,
            rank=rank,
        )
        for rank in range(2)
    ]

    rank_rows = [set(row for batch in sampler for row in batch) for sampler in samplers]

    assert rank_rows[0]
    assert rank_rows[1]
    assert rank_rows[0].isdisjoint(rank_rows[1])
    assert rank_rows[0] | rank_rows[1] == set(range(17))
