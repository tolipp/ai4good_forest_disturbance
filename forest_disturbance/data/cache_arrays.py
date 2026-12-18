"""Read the crop-cache formats used in the experiments."""

import json
from pathlib import Path

import numpy as np
from numcodecs import Zstd


def read_cached_arrays(
    directory: Path, sample_id: int, keys: tuple[str, ...]
) -> dict[str, np.ndarray]:
    metadata_path = directory / f"{sample_id}.mmap.json"
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text())
        folder = directory / metadata["generation"]
        return {
            key: np.load(folder / f"{key}.npy", mmap_mode="c", allow_pickle=False) for key in keys
        }
    with np.load(directory / f"{sample_id}.npz", allow_pickle=False) as saved:
        if "storage_encoding" not in saved:
            return {key: saved[key] for key in keys}
        result = {}
        for key in keys:
            value = np.empty(tuple(saved[f"{key}_shape"]), dtype=str(saved[f"{key}_dtype"].item()))
            if value.size:
                Zstd().decode(saved[key], out=value)
            result[key] = value
        return result
