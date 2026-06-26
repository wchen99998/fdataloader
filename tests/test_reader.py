from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np

from fdataloader import MassiveHdf5Dataset, SpectraPreprocessor
from fdataloader import _native


FIXTURE = Path(".cache/data/MSV000078556.hdf5")


def _write_source(path: Path, rows: int = 8) -> tuple[np.ndarray, np.ndarray]:
    spectra = np.arange(rows * 2 * 4, dtype=np.float64).reshape(rows, 2, 4)
    precursor = np.linspace(100.0, 900.0, rows, dtype=np.float32)
    with h5py.File(path, "w") as h5:
        h5.create_dataset("spectrum", data=spectra, chunks=(4, 1, 4))
        h5.create_dataset("precursor_mz", data=precursor, chunks=(4,))
    return spectra.astype(np.float32), precursor


def test_dataset_defaults_to_numpy_raw_batches(tmp_path: Path) -> None:
    source_path = tmp_path / "source.hdf5"
    spectra, precursor = _write_source(source_path)

    dataset = MassiveHdf5Dataset(source_path)
    batch = dataset.read_raw_batch([3, 1, 4])

    assert isinstance(batch.spectra, np.ndarray)
    assert isinstance(batch.precursor_mz_raw, np.ndarray)
    np.testing.assert_allclose(batch.spectra, spectra[[3, 1, 4]])
    np.testing.assert_allclose(batch.precursor_mz_raw, precursor[[3, 1, 4]])
    assert batch.indices == [3, 1, 4]


def test_native_reader_matches_h5py_for_indexed_batch() -> None:
    if not FIXTURE.exists():
        return
    indices = [10, 2, 3, 500, 224, 225]
    reader = _native.Hdf5SpectraReader(str(FIXTURE))
    spectra, precursor = reader.read_batch(indices)

    with h5py.File(FIXTURE, "r") as h5:
        expected_spectra = np.stack(
            [h5["spectrum"][index].astype(np.float32) for index in indices],
            axis=0,
        )
        expected_precursor = np.asarray(
            [h5["precursor_mz"][index] for index in indices],
            dtype=np.float32,
        )

    np.testing.assert_allclose(spectra, expected_spectra, rtol=0, atol=0)
    np.testing.assert_allclose(precursor, expected_precursor, rtol=0, atol=0)


def test_dataset_batch_preprocess_shapes() -> None:
    if not FIXTURE.exists():
        return
    dataset = MassiveHdf5Dataset(FIXTURE)
    raw = dataset.read_raw_batch([0, 1, 2, 3])
    batch = SpectraPreprocessor(num_peaks=128)(raw)

    assert raw.spectra.shape == (4, 2, 128)
    assert raw.precursor_mz_raw.shape == (4,)
    assert batch["peak_mz"].shape == (4, 128)
    assert batch["peak_intensity"].shape == (4, 128)
    assert batch["peak_valid_mask"].shape == (4, 128)
    assert batch["precursor_mz"].shape == (4,)


def test_dataset_batched_read_can_return_sample_list() -> None:
    if not FIXTURE.exists():
        return
    dataset = MassiveHdf5Dataset(FIXTURE, batched_output=False)
    samples = dataset.__getitems__([4, 5, 6])

    assert len(samples) == 3
    assert samples[0]["spectra"].shape == (2, 128)
    assert samples[0]["precursor_mz_raw"].shape == ()
    assert samples[0]["index"] == 4
