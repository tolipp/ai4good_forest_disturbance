"""Prepare hourly weather at satellite observation times for the one- or three-year model."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import polars as pl

from forest_disturbance.data.hourly_weather import (
    RAW_VARIABLES,
    SNAPSHOT_DIM,
    physical_values,
    summarize,
    summary_dim,
    tokenize,
)
from forest_disturbance.data.sequence_reader import SequenceReader, validate_cache_output


def native_segments(raw_root: Path, raw: dict) -> dict:
    files = {}
    for path in raw_root.glob("*/*/*/metadata.json"):
        model, variable, _ = path.parent.relative_to(raw_root).parts
        spec = json.loads(path.read_text())
        values = np.load(path.with_name("values.npy"), mmap_mode="r")
        files.setdefault((model, variable), []).append((spec["first_hour"], values))
        if values.shape != (len(raw["cells"][model]), spec["hours"]):
            raise ValueError(f"Unexpected weather shard shape at {path.parent}")
    for model, first, stop in (
        ("era5", raw["start_hour"], raw["switch_hour"]),
        ("ifs", raw["switch_hour"], raw["end_hour"]),
    ):
        for variable in RAW_VARIABLES:
            cursor = first
            for start, values in sorted(files.get((model, variable), []), key=lambda item: item[0]):
                if start != cursor:
                    raise ValueError(f"Gap or overlap in {model}/{variable} at hour {cursor}")
                cursor += values.shape[1]
            if cursor != stop:
                raise ValueError(f"Incomplete {model}/{variable} archive at hour {cursor}")
    return files


def prepare(
    raw_root: Path, data_root: Path, output: Path, history_years: int = 1, cells: Path | None = None
) -> None:
    output = validate_cache_output(output, data_root)
    width = summary_dim(history_years)
    queries = output / "queries"
    queries.mkdir(parents=True, exist_ok=True)
    raw = json.loads((raw_root / "manifest.json").read_text())
    mapping = pl.read_parquet(cells or raw["grid_mapping"])
    # Fold 0's train and validation splits together contain every location.
    ids = pl.read_parquet(data_root / "splits.parquet").filter(pl.col("fold_id") == 0)["sample_id"]
    mapping = mapping.filter(pl.col("sample_id").is_in(ids.implode()))
    locations = sorted(ids)
    if locations != sorted(mapping["sample_id"]):
        raise ValueError("Weather grid must contain one cell assignment per split location")
    # The two model variants use separate directories but the same query filenames.
    cached = next(queries.glob("[0-9]*.npz"), None)
    if cached is not None:
        with np.load(cached) as example:
            if example["summaries"].shape[1] != width:
                raise ValueError(f"Use a separate output for --history-years {history_years}")
    pending = [
        row
        for row in mapping.iter_rows(named=True)
        if not (queries / f"{row['sample_id']}.npz").exists()
    ]
    if not pending:
        print(f"Using {len(ids)} prepared locations: {output}")
        return
    frames = pl.read_parquet(data_root / "zarr_frames.parquet")
    groups = frames.partition_by("sample_id", as_dict=True)
    reader = SequenceReader(data_root, 15)
    times, paired = {}, {}
    for row in pending:
        sid = row["sample_id"]
        metadata = reader.metadata(sid, groups[(sid,)])
        times[sid] = np.unique(np.concatenate([metadata[s]["timestamps"] for s in ("s1", "s2")]))
        paired.setdefault((row["cell_era5"], row["cell_ifs"]), []).append(sid)

    files = native_segments(raw_root, raw)
    indices = {m: {c: i for i, c in enumerate(raw["cells"][m])} for m in ("era5", "ifs")}
    first, stop = raw["start_hour"], raw["end_hour"]
    for (era5, ifs), sample_ids in sorted(paired.items()):
        native = np.full((stop - first, len(RAW_VARIABLES)), np.nan, dtype=np.float32)
        for model, cell in (("era5", era5), ("ifs", ifs)):
            for column, variable in enumerate(RAW_VARIABLES):
                for start, shard in files[(model, variable)]:
                    offset = start - first
                    native[offset : offset + shard.shape[1], column] = shard[indices[model][cell]]
        values = physical_values(native)
        tokens = tokenize(values, first, raw["switch_hour"])
        joint = np.unique(np.concatenate([times[sid] for sid in sample_ids]))
        snapshots, summaries = summarize(values, tokens, first, joint, history_years)
        for sid in sample_ids:
            rows = np.searchsorted(joint, times[sid])
            temp = queries / f".{sid}.{os.getpid()}.tmp.npz"
            np.savez_compressed(
                temp,
                timestamps=times[sid],
                snapshot=snapshots[rows],
                summaries=summaries[rows],
            )
            temp.replace(queries / f"{sid}.npz")
    print(f"Prepared {len(ids)} locations, {SNAPSHOT_DIM + width} weather inputs each: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--history-years", type=int, choices=(1, 3), default=1)
    parser.add_argument("--cells", type=Path, help="Grid mapping if the raw archive has moved")
    args = parser.parse_args()
    prepare(args.raw, args.data_root, args.output, args.history_years, args.cells)
