from datetime import date

import polars as pl
import pytest

from forest_disturbance.evaluation.operational import prepare_operational, score_horizon
from forest_disturbance.metrics.events import probability_column


def test_retain_keeps_pre_monitoring_event_and_scores_post_start_alert(mapping):
    predictions = pl.DataFrame(
        {
            "sample_id": [1] * 4,
            "date": [date(2018, 12, 30), date(2018, 12, 31), date(2019, 1, 1), date(2019, 1, 2)],
            "sensor": ["s2"] * 4,
        }
    ).with_columns(
        pl.Series(
            probability_column(class_name),
            [0.9, 0.9, 0.9, 0.9] if class_name == "Clear Cut" else [0.0] * 4,
        )
        for class_name in mapping.class_names.values()
    )
    timeline = pl.concat(
        [
            predictions.select("sample_id", "date", "sensor"),
            pl.DataFrame({"sample_id": [1], "date": [date(2018, 1, 1)], "sensor": ["s1"]}),
        ]
    )
    labels = pl.DataFrame(
        {
            "sample_id": [1],
            "period_idx": [1],
            "label": [211],
            "start": [date(2018, 12, 20)],
            "end_evidence": [date(2018, 12, 20)],
            "is_event": [True],
        }
    )
    settings = {
        "labels": labels,
        "timeline": timeline,
        "mapping": mapping,
        "alpha": dict.fromkeys(mapping.disturbance_names, 0.5),
        "threshold": dict.fromkeys(mapping.disturbance_names, 2),
        "sample_ids": [1],
    }
    with pytest.raises(AssertionError):
        prepare_operational(predictions, **settings)
    prepared = prepare_operational(predictions, pre_monitoring_events="retain", **settings)
    result = score_horizon(prepared, 14)
    assert len(prepared.events) == 1
    assert [(alert.date, alert.class_name) for alert in prepared.alerts] == [
        (date(2019, 1, 2), "Clear Cut")
    ]
    assert result["per_class"]["Clear Cut"]["tp"] == 1
    assert result["per_class"]["Clear Cut"]["fn"] == 0
