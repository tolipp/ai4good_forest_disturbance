import json
import math
from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl
import pytest

from forest_disturbance.data.hourly_weather import (
    EPOCH_HOUR,
    HOUR_US,
    RAW_VARIABLES,
    YEAR_HOURS,
    physical_values,
    summarize,
    tokenize,
)
from scripts.prepare_hourly_weather import prepare


def test_extended_windows_retain_coverage_gust_cutoff_and_valid_time():
    n = 3 * YEAR_HOURS + 2
    native = np.tile([10, 4, 1, 5, 3, 4, 0.2, 0.3], (n, 1)).astype(np.float32)
    native[1, 2] = np.nan
    native[1, 3] = 20  # Falls just below 20 when the float32 token is inverted.
    native[-1, 3] = 101  # Must not contribute to a query one hour earlier.
    values = physical_values(native)
    tokens = tokenize(values, EPOCH_HOUR, EPOCH_HOUR + 100)
    q = np.array([-1, 0, 2, n - 2], dtype=np.int64)
    times = q * HOUR_US + HOUR_US // 3
    snapshot, base = summarize(values, tokens, EPOCH_HOUR, times)
    other, three = summarize(values, tokens, EPOCH_HOUR, times, 3)
    np.testing.assert_array_equal(other, snapshot)
    np.testing.assert_array_equal(three[:, :122], base)
    assert three.shape == (4, 164)
    for start, window in [(122, 2 * YEAR_HOURS), (142, 3 * YEAR_HOURS)]:
        # The three-year window begins at the missing rain hour, the two-year window later.
        valid_at_end = window - int(q[-1] - window < 1)
        count = np.array([0, 1, 2, valid_at_end])
        np.testing.assert_allclose(three[:, start + 14], np.log1p(count) / math.log(101))
        np.testing.assert_allclose(three[:, start + 15], count / window)
        np.testing.assert_allclose(three[2, start], math.log(21) / math.log(51))
        assert three[-1, start] < math.log(102) / math.log(51)
    np.testing.assert_array_equal(three[:, -1], [0, 0, 1, 1])
    np.testing.assert_allclose(
        three[2:, -2], np.log1p([1, q[-1] - 1]) / math.log(3 * YEAR_HOURS + 1)
    )


def test_preparation_from_native_shards_to_model_inputs(tmp_path):
    source, raw = tmp_path / "source", tmp_path / "raw"
    source.mkdir()
    raw.mkdir()
    cells = tmp_path / "cells.parquet"
    pl.DataFrame({"sample_id": [7], "cell_era5": [10], "cell_ifs": [20]}).write_parquet(cells)
    pl.DataFrame({"sample_id": [7], "fold_id": [0]}).write_parquet(source / "splits.parquet")
    pl.DataFrame({"sample_id": [7, 7], "sensor": ["s1", "s2"], "zarr_id": [0, 0]}).write_parquet(
        source / "zarr_frames.parquet"
    )
    first = datetime(2015, 1, 1, tzinfo=UTC)
    for array, minutes in [("s1", 90), ("s2_scl", 140)]:
        store = source / "patches/7.zarr" / array
        store.mkdir(parents=True)
        stamp = (first + timedelta(minutes=minutes)).isoformat()
        (store / "zarr.json").write_text(json.dumps({"attributes": {"datetimes": [stamp]}}))
    manifest = {
        "grid_mapping": "/old/grid.parquet",
        "cells": {"era5": [10], "ifs": [20]},
        "start_hour": EPOCH_HOUR,
        "switch_hour": EPOCH_HOUR + 2,
        "end_hour": EPOCH_HOUR + 4,
    }
    (raw / "manifest.json").write_text(json.dumps(manifest))
    for model, offset in (("era5", 0), ("ifs", 2)):
        for var in RAW_VARIABLES:
            shard = raw / model / var / "segment"
            shard.mkdir(parents=True)
            np.save(shard / "values.npy", np.full((1, 2), offset + 1, dtype=np.float32))
            (shard / "metadata.json").write_text(
                json.dumps({"first_hour": EPOCH_HOUR + offset, "hours": 2})
            )
    one, three = tmp_path / "one", tmp_path / "three"
    prepare(raw, source, one, cells=cells)
    prepare(raw, source, three, 3, cells)
    with np.load(one / "queries/7.npz") as a, np.load(three / "queries/7.npz") as b:
        np.testing.assert_array_equal(b["timestamps"], [90 * HOUR_US // 60, 140 * HOUR_US // 60])
        np.testing.assert_array_equal(b["snapshot"], a["snapshot"])
        np.testing.assert_array_equal(b["snapshot"][:, 20:22], [[1, 0], [0, 1]])
        np.testing.assert_array_equal(b["summaries"][:, :122], a["summaries"])
        assert b["snapshot"].shape == (2, 27)
        assert b["summaries"].shape == (2, 164)
    with pytest.raises(ValueError, match="separate output"):
        prepare(raw, source, one, 3, cells)
    (raw / "ifs" / RAW_VARIABLES[0] / "segment" / "metadata.json").unlink()
    with pytest.raises(ValueError, match="Incomplete ifs/temperature"):
        prepare(raw, source, tmp_path / "incomplete", 3, cells)
