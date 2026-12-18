from pathlib import Path

import numpy as np
import polars as pl
import torch
import zarr

from forest_disturbance.data.spectral_features import optical_components
from scripts.count_winter_wildfire import CLEAR_SCL, centre_quality


def test_quality_codes_agree_with_model_optical_mask():
    scl = torch.arange(12)
    raw = torch.full((12, 12), 3000.0)
    _, validity = optical_components(raw, scl)
    assert torch.equal(validity[:, :12].all(-1), torch.isin(scl, torch.tensor(CLEAR_SCL)))


def test_quality_uses_correct_source_centre_and_acquisition_ids(tmp_path: Path):
    store = zarr.open_group(tmp_path / "patches/7.zarr", mode="w")
    values = np.zeros((3, 126, 126), dtype=np.uint8)
    values[:, 62, 62] = 4
    values[:, 63, 63] = [3, 4, 9]
    store.create_array("s2_scl", data=values)
    observations = pl.DataFrame({"sample_id": [7, 7], "zarr_id": [2, 1]})
    quality = centre_quality(tmp_path, observations).sort("zarr_id")
    assert quality["zarr_id"].to_list() == [1, 2]
    assert quality["centre_scl"].to_list() == [4, 9]
    assert quality["valid_optical"].to_list() == [True, False]
