from __future__ import annotations

import json
import os
from bisect import bisect_right
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Callable

from . import _native
from .preprocess import RawSpectraBatch, SpectraPreprocessor
from .sampler import ChunkShuffleBatchSampler, ShardedChunkShuffleBatchSampler
from .storage import materialize_gcs


def _torch():
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is required for fdataloader datasets") from exc
    return torch


def _is_gcs_path(path: str | os.PathLike[str]) -> bool:
    return str(path).startswith("gs://")


def _samples_from_batch(
    batch: RawSpectraBatch,
    indices: Sequence[int],
) -> list[dict[str, Any]]:
    return [
        {
            "spectra": batch.spectra[pos],
            "precursor_mz_raw": batch.precursor_mz_raw[pos],
            "index": int(index),
        }
        for pos, index in enumerate(indices)
    ]


def _raw_collate(samples: Any) -> dict[str, Any]:
    if isinstance(samples, RawSpectraBatch):
        return samples.as_dict()
    torch = _torch()
    return {
        "spectra": torch.stack([sample["spectra"] for sample in samples], dim=0),
        "precursor_mz_raw": torch.stack(
            [sample["precursor_mz_raw"] for sample in samples],
            dim=0,
        ),
        "indices": [int(sample["index"]) for sample in samples],
    }


def _copy_transform_config(source: "MassiveHdf5Dataset") -> dict[str, Any]:
    return {
        "sample_transform": source.sample_transform,
        "batch_transform": source.batch_transform,
        "batched_output": source.batched_output,
        "use_rayon": source.use_rayon,
    }


class MassiveHdf5Dataset:
    """Map-style PyTorch dataset backed by one HDF5 file.

    The native reader is opened lazily in each process, which makes the dataset
    safe to use with `torch.utils.data.DataLoader(num_workers > 0)`.
    """

    def __init__(
        self,
        path: str | os.PathLike[str],
        *,
        spectrum_dataset: str = "spectrum",
        precursor_dataset: str = "precursor_mz",
        local_cache_dir: str | os.PathLike[str] | None = None,
        service_account_json: str | os.PathLike[str] | None = None,
        sample_transform: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        batch_transform: Callable[[RawSpectraBatch], Any] | None = None,
        batched_output: bool = True,
        use_rayon: bool = True,
    ) -> None:
        self.original_path = str(path)
        self.spectrum_dataset = spectrum_dataset
        self.precursor_dataset = precursor_dataset
        self.local_cache_dir = None if local_cache_dir is None else str(local_cache_dir)
        self.service_account_json = (
            None if service_account_json is None else str(service_account_json)
        )
        self.sample_transform = sample_transform
        self.batch_transform = batch_transform
        self.batched_output = bool(batched_output)
        self.use_rayon = bool(use_rayon)
        self.path = self._resolve_path(self.original_path)
        self.info = dict(
            _native.inspect_file(self.path, self.spectrum_dataset, self.precursor_dataset)
        )
        self.length = int(self.info["length"])
        self.channels = int(self.info["channels"])
        self.peaks = int(self.info["peaks"])
        self.chunk_rows = int(self.info["spectrum_chunk"][0] or 1)
        self._reader = None

    def _resolve_path(self, path: str) -> str:
        if not _is_gcs_path(path):
            return path
        if self.local_cache_dir is None:
            raise ValueError(
                "Direct libhdf5 reads from gs:// are not supported by this reader. "
                "Pass local_cache_dir to materialize the unchanged HDF5 file, or "
                "mount the bucket and pass the mounted local path."
            )
        return str(
            materialize_gcs(
                path,
                self.local_cache_dir,
                service_account_json=self.service_account_json,
            )
        )

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_reader"] = None
        return state

    def _ensure_reader(self) -> Any:
        if self._reader is None:
            self._reader = _native.Hdf5SpectraReader(
                self.path,
                self.spectrum_dataset,
                self.precursor_dataset,
            )
        return self._reader

    def close(self) -> None:
        self._reader = None

    def __len__(self) -> int:
        return self.length

    def sampler_segments(self) -> list[tuple[int, int, int]]:
        return [(0, self.length, self.chunk_rows)]

    def read_raw_batch(self, indices: list[int]) -> RawSpectraBatch:
        reader = self._ensure_reader()
        spectra_np, precursor_np = reader.read_batch(
            [int(index) for index in indices],
            True,
            self.use_rayon,
        )
        torch = _torch()
        batch = RawSpectraBatch(
            spectra=torch.from_numpy(spectra_np),
            precursor_mz_raw=torch.from_numpy(precursor_np),
            indices=[int(index) for index in indices],
        )
        return batch

    def __getitems__(self, indices: list[int]) -> Any:
        batch = self.read_raw_batch(indices)
        if self.batch_transform is not None:
            return self.batch_transform(batch)
        if self.batched_output:
            return batch
        samples = _samples_from_batch(batch, indices)
        if self.sample_transform is not None:
            samples = [self.sample_transform(sample) for sample in samples]
        return samples

    def __getitem__(self, index: int) -> dict[str, Any]:
        batch = self.read_raw_batch([int(index)])
        sample = _samples_from_batch(batch, [int(index)])[0]
        if self.sample_transform is not None:
            sample = self.sample_transform(sample)
        return sample

    def raw_collate(self, samples: Any) -> dict[str, Any]:
        return _raw_collate(samples)


class MassiveHdf5ShardDataset:
    """Map-style PyTorch dataset backed by an ordered set of HDF5 shard files."""

    def __init__(
        self,
        paths: str | os.PathLike[str] | Sequence[str | os.PathLike[str]],
        *,
        spectrum_dataset: str = "spectrum",
        precursor_dataset: str = "precursor_mz",
        local_cache_dir: str | os.PathLike[str] | None = None,
        service_account_json: str | os.PathLike[str] | None = None,
        sample_transform: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        batch_transform: Callable[[RawSpectraBatch], Any] | None = None,
        batched_output: bool = True,
        use_rayon: bool = True,
    ) -> None:
        self.original_paths = paths
        self.spectrum_dataset = spectrum_dataset
        self.precursor_dataset = precursor_dataset
        self.local_cache_dir = None if local_cache_dir is None else str(local_cache_dir)
        self.service_account_json = (
            None if service_account_json is None else str(service_account_json)
        )
        self.sample_transform = sample_transform
        self.batch_transform = batch_transform
        self.batched_output = bool(batched_output)
        self.use_rayon = bool(use_rayon)
        self.paths = self._resolve_paths(paths)
        if not self.paths:
            raise ValueError("at least one HDF5 shard path is required")

        self.infos: list[dict[str, Any]] = []
        starts: list[int] = []
        offset = 0
        channels: int | None = None
        peaks: int | None = None
        chunk_rows: list[int] = []
        for path in self.paths:
            info = dict(
                _native.inspect_file(path, self.spectrum_dataset, self.precursor_dataset)
            )
            length = int(info["length"])
            shard_channels = int(info["channels"])
            shard_peaks = int(info["peaks"])
            if channels is None:
                channels = shard_channels
                peaks = shard_peaks
            elif shard_channels != channels or shard_peaks != peaks:
                raise ValueError(
                    "all shards must have the same spectrum channel/peak shape; "
                    f"{path!r} has {(shard_channels, shard_peaks)}, expected "
                    f"{(channels, peaks)}"
                )
            starts.append(offset)
            offset += length
            self.infos.append(info)
            chunk_rows.append(int(info["spectrum_chunk"][0] or 1))

        self.length = offset
        self.channels = int(channels or 0)
        self.peaks = int(peaks or 0)
        self.starts = starts
        self.stops = [start + int(info["length"]) for start, info in zip(starts, self.infos)]
        self.chunk_rows = min(chunk_rows) if chunk_rows else 1
        self._readers: dict[int, Any] = {}

    @classmethod
    def from_single_file(
        cls,
        dataset: MassiveHdf5Dataset,
    ) -> "MassiveHdf5ShardDataset":
        return cls(
            [dataset.path],
            spectrum_dataset=dataset.spectrum_dataset,
            precursor_dataset=dataset.precursor_dataset,
            local_cache_dir=dataset.local_cache_dir,
            service_account_json=dataset.service_account_json,
            **_copy_transform_config(dataset),
        )

    def _resolve_paths(
        self,
        paths: str | os.PathLike[str] | Sequence[str | os.PathLike[str]],
    ) -> list[str]:
        raw_paths = self._expand_paths(paths)
        return [self._resolve_path(str(path)) for path in raw_paths]

    def _expand_paths(
        self,
        paths: str | os.PathLike[str] | Sequence[str | os.PathLike[str]],
    ) -> list[str | os.PathLike[str]]:
        if isinstance(paths, (str, os.PathLike)):
            text = str(paths)
            if _is_gcs_path(text):
                return [text]
            path = Path(text)
            if path.is_dir():
                manifest = path / "fdataloader_shards.json"
                if manifest.exists():
                    return self._read_manifest_paths(manifest)
                shard_paths = sorted(path.glob("*.hdf5")) + sorted(path.glob("*.h5"))
                return shard_paths
            if path.suffix == ".json":
                return self._read_manifest_paths(path)
            return [path]
        return list(paths)

    def _read_manifest_paths(self, manifest_path: Path) -> list[Path]:
        with manifest_path.open("r", encoding="utf-8") as handle:
            manifest = json.load(handle)
        shards = manifest.get("shards")
        if not isinstance(shards, list):
            raise ValueError(f"{manifest_path} does not contain a 'shards' list")
        out: list[Path] = []
        for shard in shards:
            shard_path = shard.get("path") if isinstance(shard, dict) else None
            if not isinstance(shard_path, str):
                raise ValueError(f"{manifest_path} has a shard entry without a path")
            path = Path(shard_path)
            if not path.is_absolute():
                path = manifest_path.parent / path
            out.append(path)
        return out

    def _resolve_path(self, path: str) -> str:
        if not _is_gcs_path(path):
            return path
        if self.local_cache_dir is None:
            raise ValueError(
                "Direct libhdf5 reads from gs:// are not supported by this reader. "
                "Pass local_cache_dir to materialize each HDF5 shard, or mount the "
                "bucket and pass mounted local paths."
            )
        return str(
            materialize_gcs(
                path,
                self.local_cache_dir,
                service_account_json=self.service_account_json,
            )
        )

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_readers"] = {}
        return state

    def _ensure_reader(self, shard_id: int) -> Any:
        reader = self._readers.get(shard_id)
        if reader is None:
            reader = _native.Hdf5SpectraReader(
                self.paths[shard_id],
                self.spectrum_dataset,
                self.precursor_dataset,
            )
            self._readers[shard_id] = reader
        return reader

    def close(self) -> None:
        self._readers = {}

    def __len__(self) -> int:
        return self.length

    def sampler_segments(self) -> list[tuple[int, int, int]]:
        return [
            (
                start,
                int(info["length"]),
                int(info["spectrum_chunk"][0] or 1),
            )
            for start, info in zip(self.starts, self.infos)
        ]

    def _locate(self, index: int) -> tuple[int, int]:
        if not 0 <= index < self.length:
            raise IndexError(f"index {index} out of range for length {self.length}")
        shard_id = bisect_right(self.starts, index) - 1
        return shard_id, index - self.starts[shard_id]

    def read_raw_batch(self, indices: list[int]) -> RawSpectraBatch:
        torch = _torch()
        groups: dict[int, list[tuple[int, int]]] = defaultdict(list)
        normalized = [int(index) for index in indices]
        for position, index in enumerate(normalized):
            shard_id, local_index = self._locate(index)
            groups[shard_id].append((position, local_index))

        spectra_out = torch.empty(
            (len(normalized), self.channels, self.peaks),
            dtype=torch.float32,
        )
        precursor_out = torch.empty((len(normalized),), dtype=torch.float32)
        for shard_id, positions_and_indices in groups.items():
            positions = [position for position, _ in positions_and_indices]
            local_indices = [local_index for _, local_index in positions_and_indices]
            reader = self._ensure_reader(shard_id)
            spectra_np, precursor_np = reader.read_batch(
                local_indices,
                True,
                self.use_rayon,
            )
            spectra_out[positions] = torch.from_numpy(spectra_np)
            precursor_out[positions] = torch.from_numpy(precursor_np)
        return RawSpectraBatch(
            spectra=spectra_out,
            precursor_mz_raw=precursor_out,
            indices=normalized,
        )

    def __getitems__(self, indices: list[int]) -> Any:
        batch = self.read_raw_batch(indices)
        if self.batch_transform is not None:
            return self.batch_transform(batch)
        if self.batched_output:
            return batch
        samples = _samples_from_batch(batch, indices)
        if self.sample_transform is not None:
            samples = [self.sample_transform(sample) for sample in samples]
        return samples

    def __getitem__(self, index: int) -> dict[str, Any]:
        batch = self.read_raw_batch([int(index)])
        sample = _samples_from_batch(batch, [int(index)])[0]
        if self.sample_transform is not None:
            sample = self.sample_transform(sample)
        return sample

    def raw_collate(self, samples: Any) -> dict[str, Any]:
        return _raw_collate(samples)


class MassiveHdf5IterableDataset:
    """Iterable variant for simple sequential scans.

    For training with shuffled batches, prefer `MassiveHdf5Dataset` plus
    `ChunkShuffleBatchSampler`.
    """

    def __init__(
        self,
        dataset: MassiveHdf5Dataset | MassiveHdf5ShardDataset,
        *,
        batch_size: int,
        start: int = 0,
        stop: int | None = None,
    ) -> None:
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.start = int(start)
        self.stop = len(dataset) if stop is None else int(stop)

    def __iter__(self):
        torch = _torch()
        worker = torch.utils.data.get_worker_info()
        start = self.start
        stop = self.stop
        step = 1
        if worker is not None:
            start += worker.id
            step = worker.num_workers
        batch: list[int] = []
        for index in range(start, stop, step):
            batch.append(index)
            if len(batch) == self.batch_size:
                yield self.dataset.read_raw_batch(batch)
                batch = []
        if batch:
            yield self.dataset.read_raw_batch(batch)


def build_dataloader(
    dataset: MassiveHdf5Dataset | MassiveHdf5ShardDataset,
    *,
    batch_size: int,
    num_workers: int = 0,
    shuffle: bool = True,
    seed: int = 0,
    drop_last: bool = False,
    pin_memory: bool = True,
    persistent_workers: bool | None = None,
    prefetch_factor: int | None = None,
    collate_fn: Callable[[Any], Any] | None = None,
    world_size: int | None = None,
    rank: int | None = None,
    rows_per_block: int | None = None,
) -> Any:
    torch = _torch()
    if num_workers > 0:
        dataset.close()
    segments = dataset.sampler_segments()
    if len(segments) == 1:
        sampler = ChunkShuffleBatchSampler(
            len(dataset),
            batch_size=batch_size,
            chunk_rows=dataset.chunk_rows,
            rows_per_block=rows_per_block,
            shuffle=shuffle,
            seed=seed,
            drop_last=drop_last,
            world_size=world_size,
            rank=rank,
        )
    else:
        sampler = ShardedChunkShuffleBatchSampler(
            segments,
            batch_size=batch_size,
            rows_per_block=rows_per_block,
            shuffle=shuffle,
            seed=seed,
            drop_last=drop_last,
            world_size=world_size,
            rank=rank,
        )
    if collate_fn is None:
        collate_fn = SpectraPreprocessor(num_peaks=dataset.peaks)

    kwargs: dict[str, Any] = {
        "dataset": dataset,
        "batch_sampler": sampler,
        "num_workers": int(num_workers),
        "collate_fn": collate_fn,
        "pin_memory": bool(pin_memory),
    }
    if num_workers > 0:
        kwargs["persistent_workers"] = (
            bool(persistent_workers) if persistent_workers is not None else True
        )
        if prefetch_factor is not None:
            kwargs["prefetch_factor"] = int(prefetch_factor)
    return torch.utils.data.DataLoader(**kwargs)
