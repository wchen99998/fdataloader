from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .dataset import MassiveHdf5ShardDataset
from .sampler import (
    ChunkShuffleBatchSampler,
    ShardedChunkShuffleBatchSampler,
    _distributed_defaults,
)


def _torch():
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is required for spectra-learning integration") from exc
    return torch


def build_spectra_learning_dataloader(
    config: Any,
    hdf5_path: str | Path | Sequence[str | Path],
    *,
    augment: bool,
    shuffle: bool,
    seed: int | None = None,
    epoch: int = 0,
    spectrum_dataset: str = "spectrum",
    precursor_dataset: str = "precursor_mz",
    local_cache_dir: str | Path | None = None,
    service_account_json: str | Path | None = None,
    distributed_world_size: int | None = None,
    distributed_rank: int | None = None,
    rows_per_block: int | None = None,
    use_rayon: bool = True,
) -> Any:
    """Build a DataLoader compatible with `spectra_learning` GeMS training batches.

    This uses the current `spectra_learning.data.gems.collate.GemsBatchCollator`
    for preprocessing/masking and swaps only the storage backend from native
    `.npy` shards to the Rust-backed HDF5 reader.
    """

    try:
        from spectra_learning.data.gems.collate import GemsBatchCollator
        from spectra_learning.data.gems.settings import GemsDataConfig
    except ImportError as exc:
        raise RuntimeError(
            "spectra_learning must be importable to use build_spectra_learning_dataloader"
        ) from exc

    torch = _torch()
    data_config = GemsDataConfig.from_config(config)
    world_size, rank = _distributed_defaults(distributed_world_size, distributed_rank)
    denominator = world_size * data_config.gradient_accumulation_steps
    if data_config.batch_size % denominator != 0:
        raise ValueError(
            "config.batch_size must be divisible by "
            "distributed_world_size * gradient_accumulation_steps"
        )
    batch_size = data_config.batch_size // denominator
    num_workers = data_config.dataloader_num_workers
    if world_size > 1 and num_workers > 0:
        num_workers = max(1, num_workers // world_size)

    dataset = MassiveHdf5ShardDataset(
        hdf5_path,
        spectrum_dataset=spectrum_dataset,
        precursor_dataset=precursor_dataset,
        local_cache_dir=local_cache_dir,
        service_account_json=service_account_json,
        batched_output=False,
        use_rayon=use_rayon,
    )
    if num_workers > 0:
        dataset.close()

    sampler_seed = int(seed if seed is not None else getattr(config, "seed", 0))
    segments = dataset.sampler_segments()
    if len(segments) == 1:
        sampler = ChunkShuffleBatchSampler(
            len(dataset),
            batch_size=batch_size,
            chunk_rows=dataset.chunk_rows,
            rows_per_block=rows_per_block,
            shuffle=shuffle,
            seed=sampler_seed,
            drop_last=data_config.drop_remainder,
            world_size=world_size,
            rank=rank,
        )
    else:
        sampler = ShardedChunkShuffleBatchSampler(
            segments,
            batch_size=batch_size,
            rows_per_block=rows_per_block,
            shuffle=shuffle,
            seed=sampler_seed,
            drop_last=data_config.drop_remainder,
            world_size=world_size,
            rank=rank,
        )
    sampler.set_epoch(epoch)

    collator = GemsBatchCollator(
        augment=augment,
        num_target_blocks=data_config.jepa_num_target_blocks,
        context_fraction=data_config.jepa_context_fraction,
        target_fraction=data_config.jepa_target_fraction,
        block_min_len=data_config.jepa_block_min_len,
        mask_strategy=data_config.jepa_mask_strategy,
        mask_lengths=data_config.jepa_mask_lengths,
        mask_round_from=data_config.jepa_mask_round_from,
        intensity_aware_mask_config=data_config.jepa_intensity_aware_mask_config,
        allow_target_overlap=data_config.jepa_allow_target_overlap,
        num_peaks=data_config.num_peaks,
        max_precursor_mz=data_config.max_precursor_mz,
        min_peak_intensity=data_config.min_peak_intensity,
        peak_drop_min_intensity=data_config.peak_drop_min_intensity,
        peak_ordering=data_config.peak_ordering,
        precursor_peak_exclusion_window_da=(
            data_config.precursor_peak_exclusion_window_da
        ),
        peak_filtering=data_config.peak_filtering,
        grouped_peak_shoulder_da=data_config.grouped_peak_shoulder_da,
        grouped_peak_isotope_charges=data_config.grouped_peak_isotope_charges,
        output_format="numpy",
    )

    loader_kwargs: dict[str, Any] = {
        "dataset": dataset,
        "batch_sampler": sampler,
        "num_workers": num_workers,
        "pin_memory": data_config.dataloader_pin_memory,
        "collate_fn": collator,
    }
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = data_config.dataloader_persistent_workers
        loader_kwargs["prefetch_factor"] = data_config.dataloader_prefetch_factor
    return torch.utils.data.DataLoader(**loader_kwargs)
