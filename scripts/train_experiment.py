"""Train any released experiment using its named configuration.

python -m scripts.train_experiment --config configs/hourly_weather.yaml data.fold=0
python -m scripts.train_experiment --config configs/sentinel2.yaml --ckpt-path RUN/checkpoints/last.ckpt
"""

import argparse
from datetime import datetime
from pathlib import Path

import lightning as L
import torch
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint

from forest_disturbance.build import build_experiment
from forest_disturbance.config import load_config, save_config
from forest_disturbance.data.sequence_reader import validate_cache_output
from scripts.train import make_logger


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--output", type=Path, help="Run directory; otherwise use output_root/run_name"
    )
    parser.add_argument(
        "--ckpt-path", type=Path, help="Resume model, optimizer and scheduler state"
    )
    parser.add_argument("overrides", nargs="*", help="key.subkey=value")
    args = parser.parse_args()
    config = load_config(args.config, args.overrides)
    output = args.output or (
        Path(config["output_root"]) / f"{config['run_name']}_{datetime.now():%Y%m%d-%H%M%S}"
    )
    output = validate_cache_output(output, config["data"]["root"])
    output.mkdir(parents=True, exist_ok=True)
    save_config(config, output / "config.yaml")
    print(f"Run folder: {output}", flush=True)

    if "runtime" in config:
        torch.set_num_threads(config["runtime"].get("cpu_threads", 2))
        torch.set_num_interop_threads(1)
    L.seed_everything(config["seed"], workers=True)
    module, data = build_experiment(config, output)
    settings = dict(config["trainer"])
    interval = settings.pop("checkpoint_every_n_epochs", 1)
    checkpoint = dict(dirpath=output / "checkpoints", save_last=True, save_top_k=0)
    if config.get("training"):
        # Save epoch metadata and optimizer/scheduler state together for resuming.
        checkpoint.update(save_top_k=1, every_n_epochs=interval, save_on_train_epoch_end=True)
    callbacks = [ModelCheckpoint(**checkpoint)]
    logger = make_logger(config, output)
    sequence_model = config["model"]["name"] != "statistical_mlp"
    original_baseline = not sequence_model and not config["data"].get("batch_preparation")
    if logger and not original_baseline:
        callbacks.append(LearningRateMonitor(logging_interval="step"))
    settings.setdefault("enable_progress_bar", original_baseline)
    settings.setdefault("gradient_clip_val", 1.0 if sequence_model else None)
    # Match the selected recipes' fit-time validation and standalone BF16 exports.
    settings.setdefault("inference_mode", not sequence_model)
    trainer = L.Trainer(**settings, default_root_dir=output, logger=logger, callbacks=callbacks)
    trainer.fit(module, datamodule=data, ckpt_path=args.ckpt_path)
    print(f"Checkpoint: {output / 'checkpoints/last.ckpt'}", flush=True)


if __name__ == "__main__":
    main()
