"""Export the checkpoint's held-out predictions with its saved experiment configuration."""

import argparse
from pathlib import Path

import lightning as L
import torch

from forest_disturbance.build import build_experiment
from forest_disturbance.config import load_config
from forest_disturbance.data.sequence_reader import validate_cache_output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()
    config = load_config(args.config, args.overrides)
    output = validate_cache_output(args.output, config["data"]["root"])
    output.mkdir(parents=True, exist_ok=False)
    L.seed_everything(config["seed"], workers=True)
    torch.set_num_threads(config.get("runtime", {}).get("cpu_threads", 2))
    module, data = build_experiment(config, output)
    settings = config["trainer"]
    trainer = L.Trainer(
        accelerator=settings["accelerator"],
        devices=settings["devices"],
        precision=settings["precision"],
        inference_mode=False,
        logger=False,
        enable_checkpointing=False,
        default_root_dir=output,
    )
    trainer.validate(module, datamodule=data, ckpt_path=args.checkpoint, verbose=False)
    print(output / "predictions/epoch_000.parquet")


if __name__ == "__main__":
    main()
