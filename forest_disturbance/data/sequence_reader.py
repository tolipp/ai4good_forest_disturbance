"""Aligned integer crops, read from source images or an existing crop cache.

Source Zarr stores are always opened read-only. Lower-resolution measurements
are replicated on the original 10 m grid before cropping around source [126,126].
"""

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import polars as pl
import zarr

from forest_disturbance.data.cache_arrays import read_cached_arrays
from forest_disturbance.data.constants import PATCH_SIZE

EPOCH = datetime(2015, 1, 1, tzinfo=timezone.utc)


def validate_cache_output(output: str | Path, data_root: str | Path) -> Path:
    """Require an explicit destination outside source data, including symlinks."""
    path, source = Path(output).expanduser().resolve(), Path(data_root).expanduser().resolve()
    protected = Path("/zfs/ai4good/datasets/forest_disturbance").resolve()
    if path.is_relative_to(source) or path.is_relative_to(protected):
        raise ValueError(f"Sequence cache output must be outside source data: {path}")
    return path


def timestamp_us(value: str) -> int:
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    delta = dt.astimezone(timezone.utc) - EPOCH
    return (delta.days * 86400 + delta.seconds) * 1_000_000 + delta.microseconds


def read_aligned_array(array, ids: list[int], image_size: int, scale: int = 1) -> np.ndarray:
    """Read just the native footprint, equivalent to full-grid repeat then crop."""
    start = PATCH_SIZE // 2 - image_size // 2
    native = np.arange(start, start + image_size) // scale
    lo, hi = int(native[0]), int(native[-1]) + 1
    if not ids:
        return np.empty((0, *array.shape[1:-2], image_size, image_size), dtype=array.dtype)
    selection = (
        np.asarray(ids),
        *(slice(None) for _ in array.shape[1:-2]),
        slice(lo, hi),
        slice(lo, hi),
    )
    cropped = np.asarray(array[selection])
    return np.take(np.take(cropped, native - lo, axis=-2), native - lo, axis=-1)


class SequenceReader:
    def __init__(
        self, root: str | Path, image_size: int = 15, cache_dir=None, *, sensors=("s1", "s2")
    ) -> None:
        zarr.config.set({"async.concurrency": 2, "threading.max_workers": 2})
        self.root = Path(root)
        self.sensors = tuple(sensors)
        self.image_size = image_size
        self.cache_dir = None if cache_dir is None else Path(cache_dir)

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        # Spawned loader workers unpickle readers without calling __init__.
        zarr.config.set({"async.concurrency": 2, "threading.max_workers": 2})

    def metadata(self, sample_id: int, frames: pl.DataFrame) -> dict:
        store = self.root / "patches" / f"{sample_id}.zarr"
        result = {}
        for sensor, array_name in (("s1", "s1"), ("s2", "s2_scl")):
            metadata_path = store / array_name / "zarr.json"
            attrs = json.loads(metadata_path.read_text())["attributes"]
            rows = frames.filter(pl.col("sensor") == sensor).sort("zarr_id")
            ids = rows["zarr_id"].to_numpy().astype(np.int64)
            times = np.array([timestamp_us(attrs["datetimes"][i]) for i in ids], dtype=np.int64)
            order = np.lexsort((ids, times))
            ids, times = ids[order], times[order]
            item = {"zarr_ids": ids, "timestamps": times}
            if sensor == "s1":
                angles = attrs.get("incidence_angles", [None] * len(attrs["datetimes"]))
                directions = attrs.get("directions", [None] * len(attrs["datetimes"]))
                item["incidence"] = np.array(
                    [np.nan if angles[i] is None else angles[i] for i in ids], dtype=np.float32
                )
                item["direction"] = np.array(
                    [{"ASCENDING": 1, "DESCENDING": -1}.get(directions[i], 0) for i in ids],
                    dtype=np.int8,
                )
            result[sensor] = (
                item if sensor in self.sensors else {k: v[:0].copy() for k, v in item.items()}
            )
        return result

    def read_source(self, sample_id: int, metadata: dict) -> dict[str, np.ndarray]:
        store = zarr.open_group(self.root / "patches" / f"{sample_id}.zarr", mode="r")
        size = self.image_size
        s1_ids, s2_ids = (metadata[s]["zarr_ids"].tolist() for s in ("s1", "s2"))
        b10 = read_aligned_array(store["s2_10m"], s2_ids, size)
        b20 = read_aligned_array(store["s2_20m"], s2_ids, size, 2)
        b60 = read_aligned_array(store["s2_60m"], s2_ids, size, 6)
        return {
            "s1": read_aligned_array(store["s1"], s1_ids, size),
            "s2": np.concatenate(
                (
                    b60[:, :1],
                    b10[:, :3],
                    b20[:, :3],
                    b10[:, 3:],
                    b20[:, 3:4],
                    b60[:, 1:],
                    b20[:, 4:],
                ),
                axis=1,
            ),
            "scl": read_aligned_array(store["s2_scl"], s2_ids, size, 2),
        }

    def read(self, sample_id: int, metadata: dict) -> dict[str, np.ndarray]:
        if self.cache_dir is None:
            return self.read_source(sample_id, metadata)
        keys = ("s1", "s2", "scl") if "s1" in self.sensors else ("s2", "scl")
        arrays = read_cached_arrays(self.cache_dir, sample_id, keys)
        if "s1" not in self.sensors:
            arrays["s1"] = np.empty((0, 2, self.image_size, self.image_size), dtype=np.int16)
        return arrays

    def build_cache(self, sample_id: int, metadata: dict, output: str | Path) -> Path:
        output = validate_cache_output(output, self.root)
        output.mkdir(parents=True, exist_ok=True)
        destination = output / f"{sample_id}.npz"
        for path in (output / f"{sample_id}.mmap.json", destination):
            if path.exists():
                return path
        np.savez_compressed(destination, **self.read_source(sample_id, metadata))
        return destination
