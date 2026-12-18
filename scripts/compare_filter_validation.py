"""Reproduce Appendix A.7: compare filter selection on identical three-fold predictions.

Reuses 15 cyclic members of the 60 nested inner models. No model is trained here.
"""

import argparse
import copy
import json
import os
import subprocess
import sys
from functools import partial
from pathlib import Path

import polars as pl

from forest_disturbance.build import build_mapping
from forest_disturbance.config import load_config, save_config
from forest_disturbance.data.labels import load_labels
from forest_disturbance.data.sequence_reader import validate_cache_output
from scripts import nested_filter_c as nested
from scripts.train_filter_folds import CONFIG, FOLDS, SEEDS, inner_run, prediction_file


def split_plan(test: int) -> dict:
    if test not in FOLDS:
        raise ValueError("Test fold must be 0-4")
    validation = (test + 1) % 5
    return {
        "test_fold": test,
        "validation_fold": validation,
        "training_folds": [f for f in FOLDS if f not in (test, validation)],
    }


def inference_config(config: dict, test: int, seed: int, reference: dict) -> dict:
    """Check the saved training split before exporting the unseen outer fold."""
    plan = split_plan(test)
    data = config["data"]
    if (
        config["seed"] != seed
        or set(data.get("training_folds", [])) != set(plan["training_folds"])
        or data.get("validation_fold") != plan["validation_fold"]
        or data.get("fold") != plan["validation_fold"]
        or set(data.get("excluded_folds", [])) != {test}
    ):
        raise ValueError("Checkpoint must train on three folds, validate next, exclude test")
    # A different configuration requires its own checkpoints and nested selections.
    if config["model"] != reference["model"] or any(
        data.get(key) != reference["data"].get(key)
        for key in ("sensors", "target_sensors", "image_size", "years_context", "days_context")
    ):
        raise ValueError("Checkpoint inputs or model differ from --config")
    result = copy.deepcopy(config)
    result["data"].update(fold=test, validation_fold=test, excluded_folds=[plan["validation_fold"]])
    # Saved checkpoints may have been moved to a machine with different input paths.
    for key in ("root", "cache_dir", "hourly_weather_cache", "label_mapping"):
        if key in reference["data"]:
            result["data"][key] = reference["data"][key]
    return result


def export_test_predictions(run: Path, output: Path, config: dict, predict: bool) -> Path:
    prediction = output / "predictions/epoch_000.parquet"
    config_path = output.parent / f"{output.name}_inference.yaml"
    if config_path.exists() and load_config(config_path) != config:
        raise ValueError(f"Inference settings changed; choose a fresh experiment: {output}")
    config_path.parent.mkdir(parents=True, exist_ok=True)
    save_config(config, config_path)
    if prediction.is_file():
        return prediction
    if not predict:
        raise FileNotFoundError(f"Missing test predictions: {prediction}. Run --stage full first.")
    if output.exists():
        raise FileExistsError(f"Incomplete inference output; inspect before retrying: {output}")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.predict",
            str(run / "checkpoints/last.ckpt"),
            "--config",
            str(config_path),
            "--output",
            str(output),
        ],
        check=True,
    )
    return prediction


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--inner-runs", type=Path)
    parser.add_argument("--nested-report", type=Path)
    parser.add_argument("--experiment-dir", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--stage", choices=("full", "score"), default="full")
    args = parser.parse_args()
    work = Path(os.environ["FD_WORK"])
    original = work / "experiments/nested_filter_release_C"
    inner_root = args.inner_runs or original / "runs"
    report_path = args.nested_report or original / "final_report.json"
    full = json.loads(report_path.read_text())
    config = load_config(args.config)
    root = Path(config["data"]["root"])
    experiment = validate_cache_output(
        args.experiment_dir or work / "experiments/next_fold_validation", root
    )
    experiment.mkdir(parents=True, exist_ok=True)
    mapping = build_mapping(config)
    labels = load_labels(root / "labels.parquet")
    timeline = pl.read_parquet(root / "zarr_frames.parquet")
    splits = pl.read_parquet(root / "splits.parquet").filter(pl.col("split") == "val")
    locations = {
        fold: splits.filter(pl.col("fold_id") == fold)["sample_id"].sort().to_list()
        for fold in FOLDS
    }
    score = partial(
        nested.score_settings, config=config, labels=labels, frames=timeline, mapping=mapping
    )
    folds = {}
    for test in FOLDS:
        validation = split_plan(test)["validation_fold"]
        runs = [inner_run(inner_root, test, validation, seed) for seed in SEEDS]
        predictions = []
        for seed, run in zip(SEEDS, runs, strict=True):
            exported_config = inference_config(load_config(run / "config.yaml"), test, seed, config)
            predictions.append(
                export_test_predictions(
                    run,
                    experiment / f"test_{test}_seed_{seed}",
                    exported_config,
                    predict=args.stage == "full",
                )
            )
        _, calibration = nested.read_fold(
            [run / prediction_file(config) for run in runs], locations[validation]
        )
        _, test_predictions = nested.read_fold(predictions, locations[test])
        calibration_path = experiment / f"validation_for_test_{test}.parquet"
        calibration.write_parquet(calibration_path)
        test_predictions.write_parquet(experiment / f"test_{test}_ensemble.parquet")
        selection_path = experiment / "filter_selections" / f"outer_{test}.json"
        if selection_path.is_file():
            selected = json.loads(selection_path.read_text())
        else:
            selected = nested.fit_filter(
                args.config,
                calibration_path,
                locations[validation],
                mapping.disturbance_names,
                score,
                config["evaluation"]["horizons_days"],
                args.workers,
            )
            nested.save_selection(selection_path, selected)
        settings = {
            "default_filter": config["evaluation"]["operational"],
            "single_validation": selected,
            "nested_validation_same_predictions": full["outer_folds"][str(test)],
        }
        folds[str(test)] = {
            name: score(
                test_predictions,
                locations[test],
                alpha=setting["alpha"],
                threshold=setting["threshold"],
            )
            for name, setting in settings.items()
        }
        nested.save_selection(experiment / f"fold_{test}_results.json", folds[str(test)])
    result = {
        "status": "complete",
        "protocol": "train three folds; validate next; test current; no refit",
        "nested_report": str(report_path),
        "folds": folds,
        "pooled": {},
    }
    for name in ("default_filter", "single_validation", "nested_validation_same_predictions"):
        metrics = nested.pool_metrics([fold[name] for fold in folds.values()])
        result["pooled"][name] = {"metrics": metrics, "f1_rows": nested.f1_rows(metrics)}
    nested.save_selection(experiment / "results.json", result)
    print(experiment / "results.json")


if __name__ == "__main__":
    main()
