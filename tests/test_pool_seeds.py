from datetime import date

import polars as pl
import pytest

from scripts.pool_seeds import pool_predictions


def prediction(probability, sample_ids=(1, 2)):
    return pl.DataFrame(
        {
            "sample_id": list(sample_ids),
            "date": [date(2020, 1, 1), date(2020, 1, 2)],
            "sensor": ["s2", "s2"],
            "label": [0, 1],
            "days_since_event": [float("inf"), 2.0],
            "proba_clear_cut": [probability, probability],
            "proba_no_disturbance": [1 - probability, 1 - probability],
        }
    )


def test_seed_pool_is_arithmetic_mean_with_aligned_metadata():
    result = pool_predictions([prediction(0.1), prediction(0.5), prediction(0.9)])
    assert result["proba_clear_cut"].to_list() == [0.5, 0.5]
    assert result["proba_no_disturbance"].to_list() == [0.5, 0.5]
    assert result["sample_id"].to_list() == [1, 2]


def test_seed_pool_rejects_misaligned_samples_and_column_order():
    with pytest.raises(ValueError, match="metadata does not align"):
        pool_predictions([prediction(0.1), prediction(0.2, sample_ids=(2, 1))])
    reordered = prediction(0.2).select(
        "sample_id", "date", "sensor", "label", "days_since_event",
        "proba_no_disturbance", "proba_clear_cut"
    )
    with pytest.raises(ValueError, match="columns or class ordering"):
        pool_predictions([prediction(0.1), reordered])
