from datetime import date

import numpy as np
import polars as pl

from forest_disturbance.metrics.operational import Alert, Event, filter_alerts, match_alerts


def test_alert_filter_keeps_365_day_class_silence():
    predictions = pl.DataFrame(
        {
            "sample_id": [1, 1, 1],
            "date": [date(2020, 1, 1), date(2020, 12, 31), date(2021, 1, 1)],
        }
    )
    alerts = filter_alerts(
        predictions,
        probabilities=np.array([[0.9], [0.9], [0.9]]),
        classes=["Wind"],
        alpha={"Wind": 0.5},
        threshold={"Wind": 1},
        rest_period_days=365,
    )
    assert [alert.date for alert in alerts] == [date(2020, 1, 1), date(2021, 1, 1)]


def test_biotic_continuous_event_absorbs_extra_alerts():
    event = Event(
        event_id="1:2",
        sample_id=1,
        class_name="Biotic",
        start=date(2020, 1, 1),
        end_evidence=date(2020, 1, 10),
        window_start=date(2019, 12, 18),
        is_continuous=True,
    )
    alerts = [
        Alert(1, date(2020, 1, 2), "Biotic"),
        Alert(1, date(2020, 1, 3), "Biotic"),
    ]
    assert match_alerts(alerts, [event], t_after_days=30) == {0: "1:2", 1: "1:2"}


def test_noncontinuous_event_counts_further_window_alerts_as_unmatched():
    event = Event(
        event_id="1:2",
        sample_id=1,
        class_name="Wind",
        start=date(2020, 1, 1),
        end_evidence=date(2020, 1, 10),
        window_start=date(2019, 12, 18),
        is_continuous=False,
    )
    alerts = [
        Alert(1, date(2020, 1, 2), "Wind"),
        Alert(1, date(2020, 1, 3), "Wind"),
    ]
    assert match_alerts(alerts, [event], t_after_days=30) == {0: "1:2"}
