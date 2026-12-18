"""Download hourly archive values for the existing project weather grid cells.

Install the hourly-download extra. No GPU or dataset writes.
Values retain native units; no correction fitted on later years is applied.
"""

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from itertools import batched
from pathlib import Path

import numpy as np
import polars as pl

from forest_disturbance.data.hourly_weather import RAW_VARIABLES
from forest_disturbance.data.sequence_reader import validate_cache_output

FOLDERS = {"era5": "copernicus_era5", "ifs": "ecmwf_ifs"}


def hour(value: datetime) -> int:
    return int(value.timestamp()) // 3600


def segments(model: str, start: int, end: int) -> list[tuple[str, int, int, int]]:
    """Native year files through 2022; later IFS files use 504-hour epoch chunks."""
    years = range(2014, 2017) if model == "era5" else range(2017, 2023)
    result = []
    for year in years:
        first = hour(datetime(year, 1, 1, tzinfo=UTC))
        stop = hour(datetime(year + 1, 1, 1, tzinfo=UTC))
        result.append((f"year_{year}", first, max(first, start), min(stop, end)))
    if model == "ifs":
        first_chunk = hour(datetime(2023, 1, 1, tzinfo=UTC))
        for chunk in range(first_chunk // 504, (end - 1) // 504 + 1):
            first = chunk * 504
            result.append((f"chunk_{chunk}", first, max(first, first_chunk), min(first + 504, end)))
    return result


def cell_groups(cells: list[int], indices: list[int], model: str) -> list[list[int]]:
    """Bounded adjacent ranges amortize remote requests without reading whole grids."""
    groups = []
    for index in indices:
        cell = cells[index]
        if (
            not groups
            or cell - cells[groups[-1][-1]] > 8
            or cell - cells[groups[-1][0]] >= 32
            or (model == "era5" and cell // 1440 != cells[groups[-1][0]] // 1440)
        ):
            groups.append([])
        groups[-1].append(index)
    return groups


def fetch(args) -> None:
    from omfiles import OmFileReader
    from s3fs import S3FileSystem

    root = validate_cache_output(args.output, args.data_root)
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "manifest.json"
    if not manifest_path.exists():
        mapping = pl.read_parquet(args.cells)
        cells = {m: sorted(mapping[f"cell_{m}"].unique().to_list()) for m in FOLDERS}
        manifest = {
            "grid_mapping": str(args.cells.resolve()),
            "cells": cells,
            "start_hour": hour(datetime(2014, 10, 1, tzinfo=UTC)),
            "end_hour": hour(datetime(2025, 4, 1, tzinfo=UTC)),
            "switch_hour": hour(datetime(2017, 1, 1, tzinfo=UTC)),
        }
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    manifest = json.loads(manifest_path.read_text())
    cells = manifest["cells"]
    fs = S3FileSystem(
        anon=True,
        client_kwargs={
            "endpoint_url": "https://s3.us-west-2.amazonaws.com",
            "region_name": "us-west-2",
        },
        config_kwargs={
            "s3": {"addressing_style": "path"},
            "retries": {"max_attempts": 3},
            "max_pool_connections": max(10, args.workers),
        },
    )
    for model, folder in FOLDERS.items():
        for name, first, lo, hi in segments(model, manifest["start_hour"], manifest["end_hour"]):
            for variable in RAW_VARIABLES:
                relative = Path(model) / variable / name
                dest = root / relative
                dest.mkdir(parents=True, exist_ok=True)
                key = f"openmeteo/data/{folder}/{variable}/{name}.om"
                target = dest / "values.npy"
                if target.exists():
                    continue
                metadata = {"first_hour": lo, "hours": hi - lo}
                (dest / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
                values = np.empty((len(cells[model]), hi - lo), dtype=np.float32)
                reader = OmFileReader.from_fsspec(fs, key)

                def read(indices, model=model, reader=reader, lo=lo, hi=hi, first=first):
                    selected = np.array([cells[model][i] for i in indices])
                    a, b = int(selected[0]), int(selected[-1])
                    spatial = (
                        (a // 1440, slice(a % 1440, b % 1440 + 1))
                        if model == "era5"
                        else (0, slice(a, b + 1))
                    )
                    result = np.asarray(reader[*spatial, lo - first : hi - first])
                    result = result.reshape(b - a + 1, hi - lo)
                    return indices, result[selected - a]

                groups = cell_groups(cells[model], range(len(cells[model])), model)
                with ThreadPoolExecutor(args.workers) as pool:
                    for group_batch in batched(groups, args.workers):
                        for indices, result in pool.map(read, group_batch):
                            values[indices] = result
                temporary = dest / f"values.{os.getpid()}.tmp.npy"
                np.save(temporary, values, allow_pickle=False)
                temporary.replace(target)
                print(f"Downloaded {relative}: {values.shape}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    fetch(parser.parse_args())


if __name__ == "__main__":
    main()
