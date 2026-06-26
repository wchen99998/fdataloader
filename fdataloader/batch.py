from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class RawSpectraBatch:
    spectra: np.ndarray
    precursor_mz_raw: np.ndarray
    indices: list[int] | None = None

    def as_dict(self) -> dict[str, Any]:
        out = {
            "spectra": self.spectra,
            "precursor_mz_raw": self.precursor_mz_raw,
        }
        if self.indices is not None:
            out["indices"] = self.indices
        return out


def raw_samples_from_batch(
    batch: RawSpectraBatch,
    indices: list[int],
) -> list[dict[str, Any]]:
    return [
        {
            "spectra": batch.spectra[pos],
            "precursor_mz_raw": batch.precursor_mz_raw[pos],
            "index": int(index),
        }
        for pos, index in enumerate(indices)
    ]


def stack_raw_samples(samples: list[dict[str, Any]]) -> RawSpectraBatch:
    if not samples:
        raise ValueError("cannot collate an empty sample list")

    indices = [int(sample["index"]) for sample in samples if "index" in sample]
    batch_indices = indices if len(indices) == len(samples) else None
    return RawSpectraBatch(
        spectra=np.stack([sample["spectra"] for sample in samples], axis=0),
        precursor_mz_raw=np.asarray(
            [sample["precursor_mz_raw"] for sample in samples],
            dtype=np.float32,
        ),
        indices=batch_indices,
    )


def raw_collate(samples: Any) -> dict[str, Any]:
    if isinstance(samples, RawSpectraBatch):
        return samples.as_dict()
    return stack_raw_samples(list(samples)).as_dict()
