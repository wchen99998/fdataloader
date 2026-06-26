# fdataloader

Rust-backed HDF5 loading helpers for spectra training.

The package is built around a layered design:

- Rust reads raw HDF5 rows and batches without loading the full file.
- Rust owns raw HDF5 batch reads, including cross-shard stitching.
- Python owns path resolution, sampling, and PyTorch `DataLoader`-compatible
  integration. Raw data stays as NumPy; callers convert to framework tensors
  themselves.
- Optional local caching can materialize a `gs://` object as one unchanged HDF5 file; it does not shard or preprocess the data.
- A native Rust streaming sharder can build fixed-size stratified HDF5 shard
  sets from a larger MassIVE-style HDF5 without loading the source into memory.

## Build

```bash
maturin develop --release
```

In this checkout, the extension can also be built manually:

```bash
cargo build --release --features pyo3/extension-module
```

## Raw Usage

Raw batches are always NumPy arrays. Convert them to Torch, JAX, or another
array type in your training code.

```python
from fdataloader import MassiveHdf5Dataset

dataset = MassiveHdf5Dataset(
    "gs://metal-repeater-411410-spectra-checkpoints/test_data_massive/MSV000078556.hdf5",
    local_cache_dir="/local/scratch/fdataloader",
    service_account_json="/home/wuhao/spectra-learning/spectra-checkpoints-sa.json",
)

batch = dataset.read_raw_batch([10, 2, 3])
assert batch.spectra.shape == (3, 2, 128)
assert batch.precursor_mz_raw.shape == (3,)
```

Use `build_dataloader` for chunk-aware batched reads. Its default collator
returns raw data keys: `spectra`, `precursor_mz_raw`, and `indices`.

```python
from fdataloader import MassiveHdf5Dataset, build_dataloader

dataset = MassiveHdf5Dataset("/path/to/file.hdf5")
loader = build_dataloader(
    dataset,
    batch_size=256,
    num_workers=8,
    pin_memory=True,
)
batch = next(iter(loader))
```

For existing collators that expect a list of per-sample dictionaries, construct
the dataset with `batched_output=False`. The dataset still performs one batched
Rust HDF5 read for `__getitems__`, then returns sample views to the collator.

```python
dataset = MassiveHdf5Dataset("/path/to/file.hdf5", batched_output=False)
```

The optional `SpectraPreprocessor` remains available as a simple spectra collator
when you explicitly want fdataloader to produce normalized peak tensors:

```python
from fdataloader import SpectraPreprocessor

loader = build_dataloader(
    MassiveHdf5Dataset("/path/to/file.hdf5"),
    batch_size=256,
    collate_fn=SpectraPreprocessor(num_peaks=128),
)
```

## Stratified Sharding

Create a 100M-row total stratified sample from the MassIVE v1 handoff file after
materializing it on local storage. This example splits the one 100M-row sample
into 4 shard files:

```bash
python scripts/shard_hdf5_stratified.py \
  /mnt/tg-go-nvme/fdataloader/raw/MassIVE_v1_ms2.hdf5 \
  /mnt/tg-go-nvme/fdataloader/shards/massive_v1_ms2_100m_total_x4 \
  --total-samples 100m \
  --num-shards 4 \
  --block-rows 65536 \
  --compression gzip \
  --gzip-level 1 \
  --seed 17
```

By default the sharder stratifies on `precursor_mz` using 100 Da bins from 100 to
1000. It writes `fdataloader_shards.json` plus fixed-size HDF5 shard files. Use
`--total-samples` with `--num-shards` when the total sample budget should be
split across a few shards. Omit `--total-samples` and `--num-shards` to
repartition the full source into `--samples-per-shard` chunks. The sharding core
is Rust; Python only parses CLI arguments and materializes `gs://` inputs when
requested. The Rust sharder samples source HDF5 row chunks across precursor bins
so the payload pass reads only selected gzip chunks instead of touching nearly
every source chunk with row-level random sampling.

## Sharded Training Input

Use the manifest, the shard directory, or an explicit ordered list of shard paths
as one logical dataset:

```python
from fdataloader import MassiveHdf5ShardDataset, build_dataloader

dataset = MassiveHdf5ShardDataset(
    "/mnt/tg-go-nvme/fdataloader/shards/massive_v1_ms2_100m_total_x4/fdataloader_shards.json",
)

loader = build_dataloader(
    dataset,
    batch_size=256,
    num_workers=8,
    shuffle=True,
)
```

For multi-host training, pass `world_size` and `rank` explicitly or launch with
standard `WORLD_SIZE`/`RANK`, SLURM, OpenMPI, MVAPICH, or PMI environment
variables. Blocks are partitioned globally by rank while staying inside each
HDF5 shard boundary.

## `spectra-learning` Adapter

For the current `spectra_learning.data.gems.collate.GemsBatchCollator` path, use
the adapter. It reads the existing config values, computes the per-rank batch
size, uses the chunk-aware distributed sampler, and returns the same batch keys as
the native GeMS shard loader. The adapter returns NumPy GeMS batches; convert
them to Torch or JAX arrays in the training code.

```python
from fdataloader import build_spectra_learning_dataloader

train_loader = build_spectra_learning_dataloader(
    config,
    "/mnt/tg-go-nvme/fdataloader/shards/massive_v1_ms2_100m_total_x4/fdataloader_shards.json",
    augment=True,
    shuffle=True,
    distributed_world_size=world_size,
    distributed_rank=rank,
)
```

The adapter leaves masking and peak preprocessing in Python by reusing the
existing `GemsBatchCollator`; Rust only replaces the storage read path.

## Validation File

The MassIVE validation file has this schema:

- `spectrum`: shape `(3735475, 2, 128)`, dtype `float64`, gzip chunks `(224, 1, 16)`
- `precursor_mz`: shape `(3735475,)`, dtype `float32`, gzip chunks `(1792,)`

The default batch sampler shuffles row blocks instead of fully random individual
rows. This keeps reads local to compressed HDF5 chunks while preserving stochastic
training order at block level and inside blocks.

## Benchmark

Command:

```bash
/home/wuhao/spectra-learning/.venv/bin/python scripts/benchmark_loader.py \
  .cache/data/MSV000078556.hdf5 \
  --batch-size 256 --batches 50 --workers 0 1 2 4 8 --no-pin-memory
```

Observed on this machine, with preprocessing included:

| workers | rows/s |
| ---: | ---: |
| 0 | 30,585 |
| 1 | 32,655 |
| 2 | 53,471 |
| 4 | 69,404 |
| 8 | 77,231 |

Rayon is available for Rust-side float64-to-float32 packing. In this fixture, the
main scaling win came from PyTorch worker processes; Rayon made little difference
for 100-batch runs because HDF5 decompression and process-level parallelism dominate.
