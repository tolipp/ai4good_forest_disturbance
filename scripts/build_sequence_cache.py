"""Build lossless 15x15 crop caches outside the read-only source dataset.

python -m scripts.build_sequence_cache --output "$FD_WORK/cache/sequence_15"
"""

import argparse
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import polars as pl
import zarr

from forest_disturbance.data.sequence_reader import (
    SequenceReader,
    validate_cache_output,
)


def build_one(task: tuple) -> Path:
    root, output, sample_id, rows = task
    for suffix in (".mmap.json", ".npz"):
        path = output / f"{sample_id}{suffix}"
        if path.exists():
            return path
    reader = SequenceReader(root, image_size=15)
    return reader.build_cache(sample_id, reader.metadata(sample_id, rows), output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=os.environ.get("DISFOR_DATA_ROOT"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample-ids", nargs="+", type=int)
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    if args.data_root is None:
        parser.error("Set DISFOR_DATA_ROOT or supply --data-root")
    output = validate_cache_output(args.output, args.data_root)
    zarr.config.set({"async.concurrency": 2, "threading.max_workers": 2})
    frames = pl.read_parquet(args.data_root / "zarr_frames.parquet")
    grouped = {
        int(key[0]): value for key, value in frames.partition_by("sample_id", as_dict=True).items()
    }
    ids = sorted(set(args.sample_ids)) if args.sample_ids else sorted(grouped)
    tasks = [(args.data_root, output, sample, grouped[sample]) for sample in ids]
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        for index, path in enumerate(pool.map(build_one, tasks), 1):
            print(f"{index}/{len(tasks)} {path}", flush=True)


if __name__ == "__main__":
    main()
