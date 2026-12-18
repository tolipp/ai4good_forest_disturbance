"""Faster execution of metrics.operational, with the same numbered pipeline steps.

By default only preparation and counter execution are optimized. Matching, score
arithmetic, event construction, calendar anniversaries and result types come from
the reference. The opt-in ``pre_monitoring_events="retain"`` correction permits
events before monitoring starts without changing events, predictions or counters.
The strict default preserves the original assertion and all existing callers.
"""

from dataclasses import dataclass
from datetime import date, timedelta
from typing import Literal

import numpy as np
import polars as pl

from forest_disturbance.data.labels import LabelMapping
from forest_disturbance.metrics import operational as reference
from forest_disturbance.metrics.events import probability_column


def filter_alerts(
    predictions: pl.DataFrame,
    probabilities: np.ndarray,
    classes: list[str | None],
    alpha: dict,
    threshold: dict,
    rest_period_days: int,
) -> list[reference.Alert]:
    """The reference counter loop, with same-day sums computed once in NumPy.

    Rows must already be ordered as in the reference. Every increment is exactly +1
    or -1, so integer group reduction preserves the original float64 sums. The loop
    uses Python scalars, avoiding a NumPy slice/reduction for every counter update.
    """
    sample_ids = predictions["sample_id"].to_numpy()
    dates = predictions["date"].to_list()
    new_group = np.ones(len(dates), dtype=bool)
    new_group[1:] = (sample_ids[1:] != sample_ids[:-1]) | np.array(
        [dates[i] != dates[i - 1] for i in range(1, len(dates))], dtype=bool
    )
    starts = np.flatnonzero(new_group)
    if not starts.size and classes:
        # The reference's strict zip has one end and no starts on empty input.
        # Preserve its error rather than silently defining new scoring behavior.
        raise ValueError("zip() argument 2 is longer than argument 1")
    if not classes:
        return []
    increments = np.where(probabilities > np.array([alpha[c] for c in classes]), 1, -1)
    grouped = np.add.reduceat(increments, starts, axis=0)
    group_samples = sample_ids[starts].tolist()
    group_dates = [dates[i] for i in starts]
    alerts = []
    for k, class_name in enumerate(classes):
        accumulator, rest_until, current_sample = 0.0, date.min, None
        for sample_id, day, increment in zip(
            group_samples, group_dates, grouped[:, k].tolist(), strict=True
        ):
            if sample_id != current_sample:
                accumulator, rest_until, current_sample = 0.0, date.min, sample_id
            if day <= rest_until:
                continue
            accumulator = max(0.0, accumulator + increment)
            if accumulator >= threshold[class_name]:
                alerts.append(reference.Alert(sample_id, day, class_name))
                accumulator = 0.0
                rest_until = day + timedelta(days=rest_period_days)
    return sorted(alerts, key=lambda a: (a.sample_id, a.date, classes.index(a.class_name)))


@dataclass(frozen=True)
class PreparedOperational:
    """Horizon-independent results, scoped to one evaluation call (no epoch cache)."""

    events: list[reference.Event]
    censored_events: int
    classes: list[str]
    alerts: list[reference.Alert]
    binary_alerts: list[reference.Alert]


def prepare_operational(
    predictions: pl.DataFrame,
    *,
    labels: pl.DataFrame,
    timeline: pl.DataFrame,
    mapping: LabelMapping,
    alpha: dict[str, float],
    threshold: dict[str, float],
    rest_period_days: int = 365,
    binary_alpha: float = 0.38,
    binary_threshold: float = 9.0,
    t_before_days: int = 14,
    start_offset_years: int = 1,
    sample_ids: list[int] | None = None,
    pre_monitoring_events: Literal["error", "retain"] = "error",
) -> PreparedOperational:
    """Prepare the reference pipeline, optionally retaining pre-monitoring events.

    ``retain`` removes only the early-event rejection. Monitoring still starts
    after the configured history, with empty counter/cooldown states. All events
    remain eligible for the original matching windows; a missed event counts as a
    false negative even if its deadline precedes monitoring. This conservative
    extension must be reported as corrected scoring, not reference equivalence.
    """
    if pre_monitoring_events not in ("error", "retain"):
        raise ValueError(f"Unknown pre-monitoring event policy: {pre_monitoring_events!r}")
    predictions = predictions.with_columns(
        pl.col("sample_id").cast(pl.Int64), pl.col("date").cast(pl.Date)
    )
    timeline = timeline.select(
        pl.col("sample_id").cast(pl.Int64), pl.col("date").cast(pl.Date), "sensor"
    )
    if sample_ids is None:
        sample_ids = sorted(predictions["sample_id"].unique().to_list())
    labels = labels.filter(pl.col("sample_id").is_in(sample_ids))
    # Every event lookup uses its own sample_id. Unselected samples cannot affect
    # those lookups. Keep explicitly selected samples even if they have no predictions.
    timeline = timeline.filter(pl.col("sample_id").is_in(sample_ids))

    # Reference step 1: the monitoring interval and its original assertions.
    first_seen = dict(timeline.group_by("sample_id").agg(pl.col("date").min()).iter_rows())
    missing = set(sample_ids) - set(first_seen)
    assert not missing, f"No observations for samples {sorted(missing)[:5]}."
    monitoring_start = {
        s: reference._add_years(d, start_offset_years) for s, d in first_seen.items()
    }
    monitoring_end = dict(
        labels.filter(
            pl.col("label").is_in(mapping.ignored_codes)
            & ~pl.col("label").is_in(mapping.filtered_codes)
        )
        .group_by("sample_id")
        .agg(pl.col("start").min())
        .iter_rows()
    )

    # Reference step 2: use the reference constructor, on the selected timeline.
    all_events = reference._make_events(labels, timeline, mapping, sample_ids, t_before_days)
    events = [e for e in all_events if e.start < monitoring_end.get(e.sample_id, date.max)]
    early = [e for e in events if e.start < monitoring_start[e.sample_id]]
    if pre_monitoring_events == "error":
        assert not early, (
            f"Event before the monitoring start (increase history or check data): {early[0]}."
        )

    # Reference step 3: same join, bounds and stable sort.
    period = pl.DataFrame(
        {
            "sample_id": list(monitoring_start),
            "monitor_from": list(monitoring_start.values()),
            "monitor_until": [monitoring_end.get(s, date.max) for s in monitoring_start],
        },
        schema={"sample_id": pl.Int64, "monitor_from": pl.Date, "monitor_until": pl.Date},
    )
    predictions = (
        predictions.join(period, on="sample_id")
        .filter(
            (pl.col("date") >= pl.col("monitor_from")) & (pl.col("date") < pl.col("monitor_until"))
        )
        .sort("sample_id", "date", maintain_order=True)
    )
    classes = mapping.disturbance_names
    probabilities = (
        predictions.select([probability_column(c) for c in classes]).to_numpy().astype(np.float64)
    )
    assert np.isfinite(probabilities).all() and ((probabilities >= 0) & (probabilities <= 1)).all()
    no_disturbance = mapping.class_names[mapping.no_disturbance_id]
    any_disturbance = (
        1.0 - predictions[probability_column(no_disturbance)].to_numpy().astype(np.float64)[:, None]
    )

    # Reference steps 4/5: independent class and class-less counters share date
    # groups, but no counter state. Alerts do not depend on the matching horizon.
    all_alerts = filter_alerts(
        predictions,
        np.concatenate([probabilities, any_disturbance], axis=1),
        [*classes, None],
        {**alpha, None: binary_alpha},
        {**threshold, None: binary_threshold},
        rest_period_days,
    )
    return PreparedOperational(
        events,
        len(all_events) - len(events),
        classes,
        [a for a in all_alerts if a.class_name is not None],
        [a for a in all_alerts if a.class_name is None],
    )


def score_horizon(prepared: PreparedOperational, t_after_days: int) -> dict:
    """Reference result assembly: all matching and score helpers are shared."""
    alerts, events, classes = prepared.alerts, prepared.events, prepared.classes
    matches = reference.match_alerts(alerts, events, t_after_days)
    result = {
        "binary": reference._binary_counts(alerts, events, matches),
        "per_class": {},
        "lag": reference._lag(alerts, events, matches),
        "counts": {
            "events": len(events),
            "censored_events": prepared.censored_events,
            "alerts": len(alerts),
        },
    }
    for class_name in classes:
        class_alerts = [a for a in alerts if a.class_name == class_name]
        class_events = [e for e in events if e.class_name == class_name]
        class_matches = reference.match_alerts(class_alerts, class_events, t_after_days)
        tp = len(set(class_matches.values()))
        fp = sum(i not in class_matches for i in range(len(class_alerts)))
        result["per_class"][class_name] = reference._precision_recall_f1(
            tp, fp, len(class_events) - tp
        )
    result["macro"] = {
        m: float(np.mean([c[m] for c in result["per_class"].values()]))
        for m in ("precision", "recall", "f1")
    }
    binary_alerts = prepared.binary_alerts
    binary_matches = reference.match_alerts(binary_alerts, events, t_after_days)
    result["negative_binary"] = {
        "binary": reference._binary_counts(binary_alerts, events, binary_matches),
        "lag": reference._lag(binary_alerts, events, binary_matches),
    }
    id_to_event = {e.event_id: e for e in events}
    result["alerts"] = [
        {
            "sample_id": a.sample_id,
            "date": a.date.isoformat(),
            "predicted_class": a.class_name,
            "matched_event_id": matches.get(i),
            "true_class": id_to_event[matches[i]].class_name if i in matches else None,
            "lag_days": (a.date - id_to_event[matches[i]].start).days if i in matches else None,
        }
        for i, a in enumerate(alerts)
    ]
    return result


def evaluate_operational_horizons(
    predictions: pl.DataFrame,
    *,
    horizons: tuple[int, ...] = (14, 30, 60, 365),
    **kwargs,
) -> dict:
    if not horizons:
        return {}
    prepared = prepare_operational(predictions, **kwargs)
    result = {}
    for horizon in horizons:
        result[f"{horizon}d"] = score_horizon(prepared, horizon)
    return result
