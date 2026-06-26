from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fdataloader import MassiveHdf5Dataset, SpectraPreprocessor, build_dataloader


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--batches", type=int, default=100)
    parser.add_argument("--workers", type=int, nargs="+", default=[0, 2, 4, 8])
    parser.add_argument("--rows-per-block", type=int, default=None)
    parser.add_argument("--no-pin-memory", action="store_true")
    parser.add_argument("--no-rayon", action="store_true")
    parser.add_argument("--single-run", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if len(args.workers) > 1 and not args.single_run:
        for workers in args.workers:
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                str(args.path),
                "--batch-size",
                str(args.batch_size),
                "--batches",
                str(args.batches),
                "--workers",
                str(workers),
                "--single-run",
            ]
            if args.rows_per_block is not None:
                cmd.extend(["--rows-per-block", str(args.rows_per_block)])
            if args.no_pin_memory:
                cmd.append("--no-pin-memory")
            if args.no_rayon:
                cmd.append("--no-rayon")
            subprocess.run(cmd, check=True)
        return

    dataset = MassiveHdf5Dataset(args.path, use_rayon=not args.no_rayon)
    print("dataset", dataset.info)
    for workers in args.workers:
        loader = build_dataloader(
            dataset,
            batch_size=args.batch_size,
            num_workers=workers,
            collate_fn=SpectraPreprocessor(num_peaks=dataset.peaks),
            pin_memory=not args.no_pin_memory,
            rows_per_block=args.rows_per_block,
            seed=123,
            drop_last=True,
        )
        start = time.perf_counter()
        rows = 0
        last = None
        for step, batch in enumerate(loader):
            rows += int(batch["peak_mz"].shape[0])
            last = batch
            if step + 1 >= args.batches:
                break
        elapsed = time.perf_counter() - start
        rows_per_second = rows / elapsed if elapsed else float("nan")
        print(
            f"workers={workers} batches={step + 1 if rows else 0} "
            f"rows={rows} seconds={elapsed:.3f} rows/s={rows_per_second:.1f} "
            f"valid_mean={last['peak_valid_mask'].sum(dim=1).float().mean().item():.2f}"
        )


if __name__ == "__main__":
    main()
