"""Build the selected hourly-summary model without changing the satellite factory."""

from pathlib import Path

from forest_disturbance.build import build_mapping
from forest_disturbance.models.hourly_weather import HourlyWeatherTransformer
from forest_disturbance.models.loss import RecentDisturbanceLoss
from forest_disturbance.models.sequence_module import (
    SequenceDisturbanceModule,
    compile_sequence_forward,
)
from forest_disturbance.sequence import build_datamodule


def build_hourly_weather(config: dict, output: Path | None = None, *, compile_model=None):
    mapping = build_mapping(config)
    args = {k: v for k, v in config["model"].items() if k != "name"}
    for key in ("pool_size", "spatial_pooling", "activation_checkpointing"):
        args.pop(key, None)
    model = HourlyWeatherTransformer(mapping.num_classes, **args)
    training = dict(config["training"])
    default = training.pop("compile_model", False)
    enabled = default if compile_model is None else compile_model
    options = training.pop("compile_options", None)
    limit = training.pop("compile_recompile_limit", 32)
    module = SequenceDisturbanceModule(
        model,
        RecentDisturbanceLoss(no_disturbance_id=mapping.no_disturbance_id, **config["loss"]),
        mapping,
        **config["optimizer"],
        output_dir=output,
        evaluation=config["evaluation"],
        **training,
    )
    data = build_datamodule(config, mapping)
    if enabled:
        compile_sequence_forward(model, options or {"triton.cudagraphs": False}, limit)
    return module, data
