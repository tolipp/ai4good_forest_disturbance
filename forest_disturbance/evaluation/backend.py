"""Evaluate predictions using the fast operational scorer."""

import warnings

import polars as pl

from forest_disturbance.data.labels import LabelMapping
from forest_disturbance.evaluation.operational import evaluate_operational_horizons
from forest_disturbance.metrics.operational import _precision_recall_f1, flatten


def evaluate_predictions(
    predictions: pl.DataFrame,
    *,
    labels: pl.DataFrame,
    timeline: pl.DataFrame,
    mapping: LabelMapping,
    evaluation: dict,
    sample_ids: list[int] | None = None,
    skip_invalid_operational: bool = False,
) -> dict:
    horizons = tuple(evaluation.get("horizons_days", (14, 30, 60, 365)))
    operational = {}
    if settings := evaluation.get("operational"):
        try:
            operational = evaluate_operational_horizons(
                predictions,
                labels=labels,
                timeline=timeline,
                mapping=mapping,
                sample_ids=sample_ids,
                horizons=horizons,
                **settings,
            )
        except AssertionError as error:
            if not skip_invalid_operational:
                raise
            warnings.warn(f"Operational metrics skipped: {error}", stacklevel=2)
    return {"operational": operational}


def flatten_metrics(result: dict) -> dict:
    metrics = {}
    for horizon, values in result["operational"].items():
        metrics.update(flatten(values, suffix=f"_{horizon}"))
    return metrics


def micro_scores(result: dict) -> dict:
    """Pool the existing per-class operational counts before computing F1."""
    counts = {
        name: sum(scores[name] for scores in result["per_class"].values())
        for name in ("tp", "fp", "fn")
    }
    return _precision_recall_f1(**counts)
