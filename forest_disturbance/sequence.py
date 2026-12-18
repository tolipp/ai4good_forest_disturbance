"""Construct the standalone sequence model without changing the original factory."""

from pathlib import Path

from forest_disturbance.data.labels import LabelMapping
from forest_disturbance.data.sequence_datamodule import SequenceDataModule
from forest_disturbance.models.causal_pixel_spatial import CausalPixelSpatialTransformer
from forest_disturbance.models.loss import RecentDisturbanceLoss
from forest_disturbance.models.sequence_module import SequenceDisturbanceModule


def build_datamodule(config: dict, mapping: LabelMapping) -> SequenceDataModule:
    data = {key: value for key, value in config["data"].items() if key != "label_mapping"}
    data.pop("mode", None)
    attention = config["model"].get("temporal_attention", {})
    if attention.get("mode", "dense") != "dense" or config["model"].get(
        "requested_temporal_outputs", False
    ):
        data["temporal_attention"] = attention
    return SequenceDataModule(mapping=mapping, **data)


def build_module(
    config: dict, mapping: LabelMapping, output_dir: Path | None = None
) -> SequenceDisturbanceModule:
    options = dict(config["model"])
    options.pop("name")
    for key in ("pool_size", "spatial_pooling", "activation_checkpointing"):
        options.pop(key, None)
    return SequenceDisturbanceModule(
        CausalPixelSpatialTransformer(mapping.num_classes, **options),
        RecentDisturbanceLoss(no_disturbance_id=mapping.no_disturbance_id, **config["loss"]),
        mapping,
        **config["optimizer"],
        **config.get("training", {}),
        output_dir=output_dir,
        evaluation=config["evaluation"],
    )
