"""Score predictions with the benchmark rules and an explicit early-event policy."""

from datetime import date

import polars as pl

from forest_disturbance.evaluation.backend import evaluate_predictions
from forest_disturbance.evaluation.operational import prepare_operational, score_horizon
from forest_disturbance.metrics import operational as reference


def early_event_ids(labels, timeline, mapping, samples, evaluation) -> set[str]:
    settings = evaluation["operational"]
    first = dict(timeline.group_by("sample_id").agg(pl.col("date").min()).iter_rows())
    ignored = dict(
        labels.filter(
            pl.col("label").is_in(mapping.ignored_codes)
            & ~pl.col("label").is_in(mapping.filtered_codes)
        )
        .group_by("sample_id")
        .agg(pl.col("start").min())
        .iter_rows()
    )
    events = reference._make_events(labels, timeline, mapping, samples, settings["t_before_days"])
    return {
        event.event_id
        for event in events
        if event.start
        < reference._add_years(first[event.sample_id], settings["start_offset_years"])
        and event.start < ignored.get(event.sample_id, date.max)
    }


def score_predictions(predictions, *, policy="error", **kwargs):
    if policy == "error":
        return evaluate_predictions(predictions, **kwargs)
    evaluation = kwargs["evaluation"]
    conflicts = early_event_ids(
        kwargs["labels"], kwargs["timeline"], kwargs["mapping"], kwargs["sample_ids"], evaluation
    )
    if conflicts - {"398:1", "399:1", "400:1"}:
        raise ValueError("The correction applies only to the three known fold-4 events")
    prepared = prepare_operational(
        predictions,
        **{k: kwargs[k] for k in ("labels", "timeline", "mapping", "sample_ids")},
        **evaluation["operational"],
        pre_monitoring_events="retain",
    )
    result = {
        "operational": {f"{h}d": score_horizon(prepared, h) for h in evaluation["horizons_days"]},
    }
    return result
