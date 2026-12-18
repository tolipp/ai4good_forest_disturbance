"""Build the opt-in fast baseline without changing the original factory."""

from pathlib import Path

from forest_disturbance.data.fast_datamodule import FastPixelDataModule
from forest_disturbance.data.labels import LabelMapping
from forest_disturbance.models.baseline_module import ScaledBaselineModule
from forest_disturbance.models.evaluation_module import EvaluationBackendModule
from forest_disturbance.models.loss import RecentDisturbanceLoss
from forest_disturbance.models.statistical_mlp import StatisticalMLP


def build_fast_datamodule(config: dict, mapping: LabelMapping) -> FastPixelDataModule:
    data = {key: value for key, value in config["data"].items() if key != "label_mapping"}
    return FastPixelDataModule(mapping=mapping, **data)


def build_fast_module(
    config: dict, mapping: LabelMapping, output_dir: Path | None = None
) -> EvaluationBackendModule:
    model_args = {key: value for key, value in config["model"].items() if key != "name"}
    module = ScaledBaselineModule if config.get("training") else EvaluationBackendModule
    return module(
        StatisticalMLP(num_classes=mapping.num_classes, **model_args),
        RecentDisturbanceLoss(no_disturbance_id=mapping.no_disturbance_id, **config["loss"]),
        mapping,
        **config["optimizer"],
        **config.get("training", {}),
        output_dir=output_dir,
        evaluation=config["evaluation"],
    )
