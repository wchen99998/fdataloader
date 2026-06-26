from __future__ import annotations

import sys
import importlib
from pathlib import Path

import numpy as np
import pytest

from fdataloader import build_spectra_learning_dataloader


FIXTURE = Path(".cache/data/MSV000078556.hdf5")
SPECTRA_LEARNING_ROOT = Path("/home/wuhao/spectra-learning")
CONFIG_MODULES = (
    "configs.medium_pairformer_100m_20m_mae",
    "configs.medium_pairmixer_100m_20m_mae_beta_isoflops",
)


def _load_config():
    for module_name in CONFIG_MODULES:
        try:
            return importlib.import_module(module_name).get_config()
        except ModuleNotFoundError:
            continue
    pytest.skip("no compatible spectra-learning config module is available")


@pytest.mark.skipif(not FIXTURE.exists(), reason="MassIVE HDF5 fixture is not cached")
@pytest.mark.skipif(
    not SPECTRA_LEARNING_ROOT.exists(),
    reason="spectra-learning checkout is not available",
)
def test_spectra_learning_gems_collator_accepts_hdf5_loader() -> None:
    sys.path.insert(0, str(SPECTRA_LEARNING_ROOT))

    config = _load_config()
    config.batch_size = 16
    config.gradient_accumulation_steps = 1
    config.dataloader_num_workers = 0
    config.dataloader_pin_memory = False
    config.drop_remainder = True

    loader = build_spectra_learning_dataloader(
        config,
        FIXTURE,
        augment=True,
        shuffle=False,
    )
    batch = next(iter(loader))

    assert isinstance(batch["peak_mz"], np.ndarray)
    assert batch["peak_mz"].shape == (16, config.num_peaks)
    assert batch["peak_intensity"].shape == (16, config.num_peaks)
    assert batch["peak_valid_mask"].shape == (16, config.num_peaks)
    assert batch["precursor_mz"].shape == (16,)
    assert batch["context_mask"].shape == (16, config.num_peaks)
    assert batch["target_masks"].shape == (16, 1, config.num_peaks)
