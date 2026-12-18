"""Generate per-fold and pooled macro/micro/binary F1 and per-class results as CSV and JSON."""

import argparse
import csv
import json
import os
from pathlib import Path

import polars as pl
import yaml

from forest_disturbance.build import build_mapping
from forest_disturbance.config import load_config
from forest_disturbance.data.labels import load_labels
from forest_disturbance.data.sequence_reader import validate_cache_output
from forest_disturbance.evaluation.backend import micro_scores
from forest_disturbance.evaluation.scoring import score_predictions
from forest_disturbance.prediction.saved import predict_saved


def report_rows(name: str, scope: str, result: dict, policy: str) -> list[dict]:
    rows = []
    for horizon, scores in result["operational"].items():
        for metric in ("macro", "micro", "binary"):
            value = micro_scores(scores) if metric == "micro" else scores[metric]
            rows.append(
                {
                    "predictor": name,
                    "scoring": policy,
                    "scope": scope,
                    "horizon_days": int(horizon[:-1]),
                    "metric": metric,
                    "class_name": "",
                    "f1": value["f1"],
                    "tp": value.get("tp", ""),
                    "fp": value.get("fp", ""),
                    "fn": value.get("fn", ""),
                }
            )
        for label, value in scores["per_class"].items():
            rows.append(
                {
                    "predictor": name,
                    "scoring": policy,
                    "scope": scope,
                    "horizon_days": int(horizon[:-1]),
                    "metric": "per_class",
                    "class_name": label,
                    "f1": value["f1"],
                    "tp": value["tp"],
                    "fp": value["fp"],
                    "fn": value["fn"],
                }
            )
    return rows


def write_scores(rows: list[dict], output: Path) -> None:
    with (output / "metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--study", type=Path, default=Path("configs/results.yaml"))
    parser.add_argument("--data-root", type=Path, default=os.environ.get("DISFOR_DATA_ROOT"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--predictor", action="append")
    parser.add_argument("--pre-monitoring-events", choices=("error", "retain"), default="error")
    args = parser.parse_args()
    if args.data_root is None:
        parser.error("Set DISFOR_DATA_ROOT or supply --data-root")
    study = yaml.safe_load(args.study.read_text())
    config = load_config("configs/statistical_mlp.yaml", [f"data.root={args.data_root}"])
    mapping = build_mapping(config)
    splits = pl.read_parquet(args.data_root / "splits.parquet")
    folds = range(5)
    populations = {
        fold: splits.filter((pl.col("fold_id") == fold) & (pl.col("split") == "val"))["sample_id"]
        .sort()
        .to_list()
        for fold in folds
    }
    labels = load_labels(args.data_root / "labels.parquet")
    timeline = pl.read_parquet(args.data_root / "zarr_frames.parquet")
    output = validate_cache_output(args.output, args.data_root)
    output.mkdir(parents=True, exist_ok=True)
    names = args.predictor or study["default_comparisons"]
    rows = []
    for name in names:
        print(name, flush=True)
        folder = output / name
        folder.mkdir(exist_ok=True)
        predictions = {fold: predict_saved(args.runs, study, name, fold, mapping) for fold in folds}
        pooled = pl.concat(list(predictions.values())).sort(
            "sample_id", "date", maintain_order=True
        )
        scopes = [(f"fold_{f}", predictions[f], populations[f]) for f in folds]
        scopes.append(("pooled", pooled, sorted(s for ids in populations.values() for s in ids)))
        for scope, frame, ids in scopes:
            result = score_predictions(
                frame,
                policy=args.pre_monitoring_events,
                labels=labels,
                timeline=timeline,
                mapping=mapping,
                evaluation=config["evaluation"],
                sample_ids=ids,
            )
            (folder / f"{scope}.json").write_text(json.dumps(result, indent=2) + "\n")
            rows.extend(report_rows(name, scope, result, args.pre_monitoring_events))
        pooled.write_parquet(folder / "predictions.parquet")
    write_scores(rows, output)
    print(output / "metrics.csv")


if __name__ == "__main__":
    main()
