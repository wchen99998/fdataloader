from __future__ import annotations

from typing import Any

import numpy as np

from .batch import RawSpectraBatch


PEAK_MZ_MIN = 20.0
PEAK_MZ_MAX = 1000.0
DEFAULT_MIN_PEAK_INTENSITY = 1e-4
DEFAULT_MAX_PRECURSOR_MZ = 1000.0


def _torch():
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is required for preprocessing/collation") from exc
    return torch


def preprocess_spectra_batch(
    spectra: Any,
    precursor_mz: Any,
    *,
    num_peaks: int = 128,
    peak_drop_min_intensity: float = DEFAULT_MIN_PEAK_INTENSITY,
    peak_ordering: str = "mz",
    max_precursor_mz: float = DEFAULT_MAX_PRECURSOR_MZ,
    precursor_peak_exclusion_window_da: float = 0.0,
    min_peak_intensity: float = DEFAULT_MIN_PEAK_INTENSITY,
) -> dict[str, Any]:
    """Turn raw `[batch, 2, peaks]` spectra into model-ready PyTorch tensors."""

    torch = _torch()
    if not torch.is_tensor(spectra):
        spectra = torch.from_numpy(spectra)
    if not torch.is_tensor(precursor_mz):
        precursor_mz = torch.from_numpy(precursor_mz)

    spectra = spectra.to(dtype=torch.float32)
    precursor_mz = precursor_mz.to(dtype=torch.float32)
    mz = spectra[:, 0, :]
    intensity = spectra[:, 1, :]

    intensity_threshold = max(min_peak_intensity, peak_drop_min_intensity)
    window = precursor_peak_exclusion_window_da
    precursor_upper = precursor_mz[:, None] - window
    keep = (
        (mz >= PEAK_MZ_MIN)
        & (mz <= PEAK_MZ_MAX)
        & (intensity >= intensity_threshold)
        & ((window <= 0.0) | (mz <= precursor_upper))
    )
    mz = torch.where(keep, mz, torch.zeros_like(mz))
    intensity = torch.where(keep, intensity, torch.zeros_like(intensity))

    if mz.shape[1] > num_peaks:
        intensity, topk_idx = torch.topk(intensity, k=num_peaks, dim=1, sorted=True)
        mz = torch.gather(mz, 1, topk_idx)
    elif mz.shape[1] < num_peaks:
        import torch.nn.functional as F

        pad = num_peaks - mz.shape[1]
        mz = F.pad(mz, (0, pad))
        intensity = F.pad(intensity, (0, pad))

    max_intensity = torch.clamp(intensity.amax(dim=1, keepdim=True), min=1e-8)
    intensity = intensity / max_intensity
    valid = intensity > 0
    if peak_ordering == "mz":
        sort_key = torch.where(valid, mz, torch.full_like(mz, float("inf")))
        order = torch.argsort(sort_key, dim=1, stable=True)
    elif peak_ordering == "intensity":
        sort_key = torch.where(
            valid,
            intensity,
            torch.full_like(intensity, float("-inf")),
        )
        order = torch.argsort(sort_key, dim=1, descending=True, stable=True)
    else:
        raise ValueError("peak_ordering must be 'mz' or 'intensity'")

    mz = torch.gather(mz, 1, order)
    intensity = torch.gather(intensity, 1, order)
    valid = torch.gather(valid, 1, order)
    mz = torch.where(valid, mz, torch.zeros_like(mz))
    intensity = torch.where(valid, intensity, torch.zeros_like(intensity))
    precursor = torch.clamp(precursor_mz, 0.0, max_precursor_mz) / max_precursor_mz
    return {
        "peak_mz": mz / PEAK_MZ_MAX,
        "peak_intensity": intensity,
        "peak_valid_mask": valid,
        "precursor_mz": precursor,
    }


class SpectraPreprocessor:
    def __init__(
        self,
        *,
        num_peaks: int = 128,
        peak_drop_min_intensity: float = DEFAULT_MIN_PEAK_INTENSITY,
        peak_ordering: str = "mz",
        max_precursor_mz: float = DEFAULT_MAX_PRECURSOR_MZ,
        precursor_peak_exclusion_window_da: float = 0.0,
        min_peak_intensity: float = DEFAULT_MIN_PEAK_INTENSITY,
        extra_transform: Any | None = None,
    ) -> None:
        self.num_peaks = num_peaks
        self.peak_drop_min_intensity = peak_drop_min_intensity
        self.peak_ordering = peak_ordering
        self.max_precursor_mz = max_precursor_mz
        self.precursor_peak_exclusion_window_da = precursor_peak_exclusion_window_da
        self.min_peak_intensity = min_peak_intensity
        self.extra_transform = extra_transform

    def __call__(self, samples: Any) -> dict[str, Any]:
        torch = _torch()
        if isinstance(samples, RawSpectraBatch):
            spectra = samples.spectra
            precursor = samples.precursor_mz_raw
        elif isinstance(samples, dict):
            spectra = samples["spectra"]
            precursor = samples["precursor_mz_raw"]
        else:
            first_spectra = samples[0]["spectra"]
            if isinstance(first_spectra, np.ndarray):
                spectra = np.stack([sample["spectra"] for sample in samples], axis=0)
                precursor = np.asarray(
                    [sample["precursor_mz_raw"] for sample in samples],
                    dtype=np.float32,
                )
            else:
                spectra = torch.stack([sample["spectra"] for sample in samples], dim=0)
                precursor = torch.stack(
                    [sample["precursor_mz_raw"] for sample in samples],
                    dim=0,
                )

        batch = preprocess_spectra_batch(
            spectra,
            precursor,
            num_peaks=self.num_peaks,
            peak_drop_min_intensity=self.peak_drop_min_intensity,
            peak_ordering=self.peak_ordering,
            max_precursor_mz=self.max_precursor_mz,
            precursor_peak_exclusion_window_da=self.precursor_peak_exclusion_window_da,
            min_peak_intensity=self.min_peak_intensity,
        )
        if self.extra_transform is not None:
            batch = self.extra_transform(batch)
        return batch
