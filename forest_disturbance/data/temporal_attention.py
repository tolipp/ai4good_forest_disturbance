"""CPU interval/block metadata for exact-time attention; no token-pair masks.

Only timestamps and requested indices contribute to metadata. No labels are read.
"""

from dataclasses import dataclass
from datetime import timedelta

import numpy as np
import torch

from forest_disturbance.data.sequence_reader import EPOCH

DAY_US = 86_400_000_000


@dataclass(frozen=True)
class TemporalAttentionConfig:
    mode: str = "dense"
    recent_days: int = 90
    seasonal_half_window_days: int = 30
    seasonal_years: tuple[int, ...] = (1, 2, 3)
    block_size: int = 32

    @classmethod
    def parse(cls, value: dict | None):
        args = dict(value or {})
        if "seasonal_years" in args:
            args["seasonal_years"] = tuple(args["seasonal_years"])
        return cls(**args)


def attention_intervals(times: np.ndarray, config: TemporalAttentionConfig) -> np.ndarray:
    """Return [T,W,2] half-open key-index intervals with inclusive time boundaries."""
    times = np.asarray(times, dtype=np.int64)
    end = np.arange(1, len(times) + 1)
    if config.mode == "dense":
        return np.stack((np.zeros_like(end), end), -1)[:, None].astype(np.int32)
    ranges = [np.stack((np.searchsorted(times, times - config.recent_days * DAY_US), end), -1)]
    dates = [EPOCH + timedelta(microseconds=int(t)) for t in times]
    for years in config.seasonal_years:
        centres = []
        for date in dates:
            try:
                anniversary = date.replace(year=date.year - years)
            except ValueError:
                # February 29 -> February 28, preserving UTC time and microseconds.
                anniversary = date.replace(year=date.year - years, day=28)
            delta = anniversary - EPOCH
            centres.append((delta.days * 86400 + delta.seconds) * 1_000_000 + delta.microseconds)
        centres = np.asarray(centres, dtype=np.int64)
        lo = np.minimum(
            np.searchsorted(times, centres - config.seasonal_half_window_days * DAY_US), end
        )
        hi = np.minimum(
            np.searchsorted(
                times, centres + config.seasonal_half_window_days * DAY_US, side="right"
            ),
            end,
        )
        ranges.append(np.stack((lo, hi), -1))
    return np.stack(ranges, 1).astype(np.int32)


def block_metadata(bounds: np.ndarray, key_length: int, block_size: int) -> dict:
    """Union interval coverage at block granularity, including backward adjacency."""
    nq = len(bounds) // block_size
    nk = (key_length + block_size - 1) // block_size
    occupied = np.zeros((nq, nk), dtype=bool)
    for row in range(nq):
        intervals = bounds[row * block_size : (row + 1) * block_size].reshape(-1, 2)
        intervals = intervals[intervals[:, 1] > intervals[:, 0]]
        delta = np.zeros(nk + 1, dtype=np.int32)
        np.add.at(delta, intervals[:, 0] // block_size, 1)
        np.add.at(delta, (intervals[:, 1] - 1) // block_size + 1, -1)
        occupied[row] = np.cumsum(delta[:-1]) > 0

    def adjacency(matrix):
        counts = matrix.sum(-1).astype(np.int32)
        indices = np.zeros(matrix.shape, dtype=np.int32)
        for row in range(len(matrix)):
            indices[row, : counts[row]] = np.flatnonzero(matrix[row])
        return counts, indices

    kn, ki = adjacency(occupied)
    qn, qi = adjacency(occupied.T)
    return {"kv_num": kn, "kv_indices": ki, "q_num": qn, "q_indices": qi}


def collate_attention(examples: list[dict], config: TemporalAttentionConfig) -> dict:
    """Metadata for all queries and deduplicated requested queries; CPU only."""
    size = config.block_size
    times = [e["timestamps"].numpy() for e in examples]
    unique = [np.unique(e["target_time_index"].numpy(), return_inverse=True) for e in examples]
    length = ((max(map(len, times)) + size - 1) // size) * size
    requested_length = max(size, ((max(len(u[0]) for u in unique) + size - 1) // size) * size)
    intervals = [attention_intervals(t, config) for t in times]
    result = {}
    for name, query_length in (("all", length), ("requested", requested_length)):
        packed = []
        for i, ranges in enumerate(intervals):
            queries = np.arange(len(times[i])) if name == "all" else unique[i][0]
            bounds = np.zeros((query_length, ranges.shape[1], 2), dtype=np.int32)
            # Padded queries see key zero; they never contribute to requested outputs.
            bounds[:, 0, 1] = 1
            bounds[: len(queries)] = ranges[queries]
            indices = np.zeros(query_length, dtype=np.int64)
            indices[: len(queries)] = queries
            packed.append(
                {
                    "bounds": bounds,
                    "query_indices": indices,
                    **block_metadata(bounds, length, size),
                }
            )
        result[name] = {k: torch.from_numpy(np.stack([p[k] for p in packed])) for k in packed[0]}
    result["target_query_index"] = torch.from_numpy(np.concatenate([u[1] for u in unique]))
    return result
