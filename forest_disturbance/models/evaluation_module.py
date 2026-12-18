"""Metric dispatch only; all validation hooks remain inherited from the reference."""

import polars as pl

from forest_disturbance.evaluation.backend import (
    evaluate_predictions,
    flatten_metrics,
)
from forest_disturbance.models.lit_module import DisturbanceModule


class EvaluationBackendModule(DisturbanceModule):
    def event_metrics(self, predictions: pl.DataFrame) -> dict:
        data = self.trainer.datamodule
        result = evaluate_predictions(
            predictions,
            labels=data.labels,
            timeline=data.frames,
            mapping=self.mapping,
            evaluation=self.evaluation,
            skip_invalid_operational=True,
        )
        return flatten_metrics(result)
