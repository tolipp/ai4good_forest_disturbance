"""Train the outer and inner models used to select fold-specific disturbance filters."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

from forest_disturbance.config import load_config

FOLDS = range(5)
SEEDS = range(3)
CONFIG = Path("configs/hourly_weather_multiyear.yaml")


def prediction_file(config: dict) -> Path:
    return Path("predictions") / f"epoch_{config['trainer']['max_epochs'] - 1:03d}.parquet"


def inner_run(root: Path, outer: int, validation: int, seed: int) -> Path:
    return root / f"outer_{outer}" / f"validation_{validation}" / f"seed_{seed}"


def validate_training_config(
    saved: dict, expected: dict, seed: int, validation: int, outer: int | None = None
) -> None:
    """Reject reuse of a different model, recipe or train/validation/test split."""
    data = saved["data"]
    excluded = set() if outer is None else {outer}
    training = set(FOLDS) - {validation} - excluded
    actual_training = data.get("training_folds")
    if actual_training is None:
        actual_training = set(FOLDS) - {data["fold"]}
    if (
        saved["seed"] != seed
        or data["fold"] != validation
        or (
            data.get("validation_fold") if data.get("validation_fold") is not None else data["fold"]
        )
        != validation
        or set(actual_training) != training
        or set(data.get("excluded_folds") or []) != excluded
    ):
        raise ValueError("Saved run has a different seed or training/validation/test split")
    if saved["model"] != expected["model"]:
        raise ValueError("Saved run has a different model; choose a separate run directory")
    fields = {
        "data": (
            "sensors",
            "target_sensors",
            "image_size",
            "days_before",
            "years_context",
            "days_context",
            "augment",
            "batch_size",
            "sampling_alpha",
        ),
        "optimizer": ("lr", "weight_decay"),
        "trainer": ("max_epochs", "precision", "gradient_clip_val", "accumulate_grad_batches"),
        "training": ("class_balance_alpha", "warmup_fraction", "min_lr"),
        "loss": ("forget_days", "transition_days"),
    }
    for section, keys in fields.items():
        for key in keys:
            if saved.get(section, {}).get(key) != expected.get(section, {}).get(key):
                raise ValueError(
                    f"Saved run differs at {section}.{key}; choose a separate run directory"
                )


def train_run(
    config: Path,
    directory: Path,
    prediction: Path,
    seed: int,
    validation: int,
    outer: int | None = None,
) -> None:
    checkpoint = directory / "checkpoints/last.ckpt"
    if (
        checkpoint.is_file()
        or (directory / prediction).is_file()
        or (directory / "config.yaml").is_file()
    ):
        validate_training_config(
            load_config(directory / "config.yaml"), load_config(config), seed, validation, outer
        )
    if (directory / prediction).is_file() and checkpoint.is_file():
        return
    command = [
        sys.executable,
        "-m",
        "scripts.train_experiment",
        "--config",
        str(config),
        "--output",
        str(directory),
    ]
    if checkpoint.is_file():
        command.extend(["--ckpt-path", str(checkpoint)])
    command.extend([f"seed={seed}", f"data.fold={validation}"])
    if outer is not None:
        # Only the three remaining folds can contribute training examples.
        training = [fold for fold in FOLDS if fold not in (outer, validation)]
        command.extend(
            [
                f"data.training_folds={training}",
                f"data.validation_fold={validation}",
                f"data.excluded_folds=[{outer}]",
            ]
        )
    subprocess.run(command, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--outer-root", type=Path, help="Separate outer runs by configuration")
    parser.add_argument("--inner-runs", type=Path, help="Directory for nested training runs")
    parser.add_argument("--inner-only", action="store_true", help="Use existing outer models")
    args = parser.parse_args()
    work = Path(os.environ["FD_WORK"])
    inner_root = args.inner_runs or work / "experiments/nested_filter_release_C/runs"
    outer_root = args.outer_root or work / "runs/outer"
    prediction = prediction_file(load_config(args.config))
    for outer in FOLDS:
        for seed in SEEDS:
            if not args.inner_only:
                run = outer_root / f"seed_{seed}" / f"fold_{outer}"
                train_run(args.config, run, prediction, seed, outer)
            for validation in FOLDS:
                if validation != outer:
                    run = inner_run(inner_root, outer, validation, seed)
                    train_run(args.config, run, prediction, seed, validation, outer)


if __name__ == "__main__":
    main()
