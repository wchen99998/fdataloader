from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Iterable

from ._native import shard_hdf5_stratified as _native_shard_hdf5_stratified
from .storage import materialize_gcs


DEFAULT_STRATUM_UPPER_EDGES = tuple(float(value) for value in range(100, 1001, 100))
MANIFEST_NAME = "fdataloader_shards.json"


def _parse_count(value: str) -> int:
    text = value.strip().lower().replace("_", "")
    multiplier = 1
    if text.endswith("k"):
        multiplier = 1_000
        text = text[:-1]
    elif text.endswith("m"):
        multiplier = 1_000_000
        text = text[:-1]
    elif text.endswith("b"):
        multiplier = 1_000_000_000
        text = text[:-1]
    count = int(float(text) * multiplier)
    if count <= 0:
        raise argparse.ArgumentTypeError("count must be positive")
    return count


def parse_stratum_upper_edges(value: str | Iterable[float]) -> list[float]:
    if isinstance(value, str):
        edges = [float(part) for part in value.split(",") if part.strip()]
    else:
        edges = [float(part) for part in value]
    if not edges:
        raise ValueError("at least one stratum upper edge is required")
    if any(edge != edge or edge in {float("inf"), float("-inf")} for edge in edges):
        raise ValueError("stratum upper edges must be finite numbers")
    if any(right <= left for left, right in zip(edges, edges[1:])):
        raise ValueError("stratum upper edges must be strictly increasing")
    return edges


def _resolve_input_path(
    input_path: str | os.PathLike[str],
    *,
    local_cache_dir: str | os.PathLike[str] | None,
    service_account_json: str | os.PathLike[str] | None,
) -> str:
    text = os.fspath(input_path)
    if not text.startswith("gs://"):
        return text
    if local_cache_dir is None:
        raise ValueError("pass local_cache_dir when sharding a gs:// HDF5 object")
    return str(
        materialize_gcs(
            text,
            local_cache_dir,
            service_account_json=service_account_json,
        )
    )


def shard_hdf5_stratified(
    input_path: str | os.PathLike[str],
    output_dir: str | os.PathLike[str],
    *,
    samples_per_shard: int = 100_000_000,
    total_samples: int | None = None,
    num_shards: int | None = None,
    spectrum_dataset: str = "spectrum",
    precursor_dataset: str = "precursor_mz",
    stratify_dataset: str | None = None,
    stratum_upper_edges: str | Iterable[float] = DEFAULT_STRATUM_UPPER_EDGES,
    block_rows: int = 65_536,
    seed: int = 0,
    shard_prefix: str = "shard",
    compression: str = "gzip",
    gzip_level: int = 1,
    spectrum_dtype: str | None = None,
    overwrite: bool = False,
    local_cache_dir: str | os.PathLike[str] | None = None,
    service_account_json: str | os.PathLike[str] | None = None,
    progress_interval_seconds: float | None = None,
) -> dict[str, Any]:
    """Shard a large spectra HDF5 through the native Rust implementation."""

    if samples_per_shard <= 0:
        raise ValueError("samples_per_shard must be positive")
    if total_samples is not None and total_samples <= 0:
        raise ValueError("total_samples must be positive")
    if num_shards is not None and num_shards <= 0:
        raise ValueError("num_shards must be positive")
    if block_rows <= 0:
        raise ValueError("block_rows must be positive")
    if compression not in {"source", "none", "gzip"}:
        raise ValueError("compression must be one of: source, none, gzip")
    if gzip_level < 0 or gzip_level > 9:
        raise ValueError("gzip_level must be between 0 and 9")
    if spectrum_dtype is not None:
        raise ValueError("spectrum_dtype is not supported by the Rust sharder")

    resolved_input = _resolve_input_path(
        input_path,
        local_cache_dir=local_cache_dir,
        service_account_json=service_account_json,
    )
    manifest_json = _native_shard_hdf5_stratified(
        resolved_input,
        os.fspath(output_dir),
        int(samples_per_shard),
        None if total_samples is None else int(total_samples),
        None if num_shards is None else int(num_shards),
        spectrum_dataset,
        precursor_dataset,
        stratify_dataset,
        parse_stratum_upper_edges(stratum_upper_edges),
        int(block_rows),
        int(seed),
        shard_prefix,
        compression,
        int(gzip_level),
        bool(overwrite),
        progress_interval_seconds,
    )
    manifest = json.loads(manifest_json)
    if str(input_path).startswith("gs://"):
        manifest["source_path"] = str(input_path)
        manifest["resolved_source_path"] = resolved_input
        manifest_path = Path(output_dir) / MANIFEST_NAME
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Stream a stratified sample from a large HDF5 spectra file into shards."
    )
    parser.add_argument("input_path")
    parser.add_argument("output_dir")
    parser.add_argument("--samples-per-shard", type=_parse_count, default=100_000_000)
    parser.add_argument(
        "--total-samples",
        type=_parse_count,
        help="Total rows to sample across all shards; requires --num-shards.",
    )
    parser.add_argument("--num-shards", type=int)
    parser.add_argument("--spectrum-dataset", default="spectrum")
    parser.add_argument("--precursor-dataset", default="precursor_mz")
    parser.add_argument("--stratify-dataset")
    parser.add_argument(
        "--stratum-upper-edges",
        default=",".join(str(int(value)) for value in DEFAULT_STRATUM_UPPER_EDGES),
        help="Comma-separated upper edges for numeric stratification bins.",
    )
    parser.add_argument("--block-rows", type=_parse_count, default=65_536)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--shard-prefix", default="shard")
    parser.add_argument(
        "--compression",
        choices=["source", "none", "gzip"],
        default="gzip",
    )
    parser.add_argument("--gzip-level", type=int, default=1)
    parser.add_argument("--spectrum-dtype")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--local-cache-dir")
    parser.add_argument("--service-account-json")
    parser.add_argument(
        "--progress-interval-seconds",
        type=float,
        default=60.0,
        help="Write row progress to stderr at this interval; use 0 to disable.",
    )
    args = parser.parse_args(argv)
    progress_interval = (
        None
        if args.progress_interval_seconds <= 0
        else float(args.progress_interval_seconds)
    )

    manifest = shard_hdf5_stratified(
        args.input_path,
        args.output_dir,
        samples_per_shard=args.samples_per_shard,
        total_samples=args.total_samples,
        num_shards=args.num_shards,
        spectrum_dataset=args.spectrum_dataset,
        precursor_dataset=args.precursor_dataset,
        stratify_dataset=args.stratify_dataset,
        stratum_upper_edges=args.stratum_upper_edges,
        block_rows=args.block_rows,
        seed=args.seed,
        shard_prefix=args.shard_prefix,
        compression=args.compression,
        gzip_level=args.gzip_level,
        spectrum_dtype=args.spectrum_dtype,
        overwrite=args.overwrite,
        local_cache_dir=args.local_cache_dir,
        service_account_json=args.service_account_json,
        progress_interval_seconds=progress_interval,
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
