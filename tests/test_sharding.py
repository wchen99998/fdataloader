from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np

from fdataloader import _native
from fdataloader import MassiveHdf5ShardDataset, build_dataloader, shard_hdf5_stratified


def _write_source(path: Path, rows: int = 120) -> tuple[np.ndarray, np.ndarray]:
    spectra = np.arange(rows * 2 * 8, dtype=np.float64).reshape(rows, 2, 8)
    precursor = np.linspace(50.0, 950.0, rows, dtype=np.float32)
    with h5py.File(path, "w") as h5:
        h5.create_dataset(
            "spectrum",
            data=spectra,
            chunks=(10, 1, 4),
            compression="gzip",
        )
        h5.create_dataset(
            "precursor_mz",
            data=precursor,
            chunks=(10,),
            compression="gzip",
        )
    return spectra, precursor


def test_stratified_sharder_writes_manifest_and_fixed_size_shards(tmp_path: Path) -> None:
    source_path = tmp_path / "source.hdf5"
    _write_source(source_path)

    manifest = shard_hdf5_stratified(
        source_path,
        tmp_path / "shards",
        total_samples=61,
        num_shards=3,
        stratum_upper_edges=[300.0, 600.0],
        block_rows=17,
        seed=123,
        compression="none",
    )

    assert manifest["selected_rows"] == 61
    assert manifest["total_samples"] == 61
    assert manifest["shard_rows"] == [21, 20, 20]
    assert len(manifest["shards"]) == 3
    for expected_rows, shard in zip([21, 20, 20], manifest["shards"]):
        shard_path = tmp_path / "shards" / shard["path"]
        with h5py.File(shard_path, "r") as h5:
            assert h5["spectrum"].shape == (expected_rows, 2, 8)
            assert h5["precursor_mz"].shape == (expected_rows,)
            strata = np.searchsorted(
                np.asarray([300.0, 600.0]),
                h5["precursor_mz"][:],
                side="left",
            )
            np.testing.assert_array_equal(
                np.bincount(strata, minlength=3),
                np.asarray(shard["stratum_counts"]),
            )


def test_sharded_dataset_reads_global_indices_across_files(tmp_path: Path) -> None:
    source_path = tmp_path / "source.hdf5"
    _write_source(source_path)
    shard_hdf5_stratified(
        source_path,
        tmp_path / "shards",
        samples_per_shard=15,
        num_shards=2,
        stratum_upper_edges=[300.0, 600.0],
        block_rows=23,
        seed=456,
        compression="none",
    )

    expected_spectra = []
    expected_precursor = []
    for shard_path in sorted((tmp_path / "shards").glob("shard_*.hdf5")):
        with h5py.File(shard_path, "r") as h5:
            expected_spectra.append(h5["spectrum"][:].astype(np.float32))
            expected_precursor.append(h5["precursor_mz"][:].astype(np.float32))
    expected_spectra = np.concatenate(expected_spectra, axis=0)
    expected_precursor = np.concatenate(expected_precursor, axis=0)

    dataset = MassiveHdf5ShardDataset(tmp_path / "shards" / "fdataloader_shards.json")
    indices = [0, 14, 15, 16, 29]
    batch = dataset.read_raw_batch(indices)

    assert len(dataset) == 30
    assert dataset.sampler_segments() == [(0, 15, 10), (15, 15, 10)]
    np.testing.assert_allclose(batch.spectra, expected_spectra[indices])
    np.testing.assert_allclose(batch.precursor_mz_raw, expected_precursor[indices])
    assert batch.indices == indices


def test_native_shard_reader_stitches_global_indices_in_rust(tmp_path: Path) -> None:
    source_path = tmp_path / "source.hdf5"
    _write_source(source_path)
    shard_hdf5_stratified(
        source_path,
        tmp_path / "shards",
        samples_per_shard=15,
        num_shards=2,
        stratum_upper_edges=[300.0, 600.0],
        block_rows=23,
        seed=456,
        compression="none",
    )

    shard_paths = sorted((tmp_path / "shards").glob("shard_*.hdf5"))
    expected_spectra = []
    expected_precursor = []
    for shard_path in shard_paths:
        with h5py.File(shard_path, "r") as h5:
            expected_spectra.append(h5["spectrum"][:].astype(np.float32))
            expected_precursor.append(h5["precursor_mz"][:].astype(np.float32))
    expected_spectra = np.concatenate(expected_spectra, axis=0)
    expected_precursor = np.concatenate(expected_precursor, axis=0)

    reader = _native.Hdf5SpectraShardReader([str(path) for path in shard_paths])
    indices = [29, 0, 15, 14, 16]
    spectra, precursor = reader.read_batch(indices)

    assert len(reader) == 30
    assert reader.sampler_segments() == [(0, 15, 10), (15, 15, 10)]
    np.testing.assert_allclose(spectra, expected_spectra[indices])
    np.testing.assert_allclose(precursor, expected_precursor[indices])


def test_build_dataloader_accepts_shard_manifest(tmp_path: Path) -> None:
    source_path = tmp_path / "source.hdf5"
    _write_source(source_path)
    shard_hdf5_stratified(
        source_path,
        tmp_path / "shards",
        total_samples=24,
        num_shards=2,
        stratum_upper_edges=[300.0, 600.0],
        block_rows=19,
        seed=789,
        compression="none",
    )

    dataset = MassiveHdf5ShardDataset(tmp_path / "shards")
    loader = build_dataloader(
        dataset,
        batch_size=6,
        num_workers=0,
        shuffle=True,
        seed=11,
        pin_memory=False,
        world_size=2,
        rank=0,
        drop_last=True,
    )
    batch = next(iter(loader))

    assert isinstance(batch["spectra"], np.ndarray)
    assert batch["spectra"].shape == (6, 2, 8)
    assert batch["precursor_mz_raw"].shape == (6,)
