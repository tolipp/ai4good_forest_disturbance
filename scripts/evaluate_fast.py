"""Score saved predictions with the fast evaluator and the saved evaluation settings."""

import argparse
import json
import os
from pathlib import Path

import polars as pl

from forest_disturbance.build import build_mapping
from forest_disturbance.config import load_config
from forest_disturbance.data.labels import load_labels
from forest_disturbance.evaluation.backend import micro_scores
from forest_disturbance.evaluation.scoring import score_predictions
from forest_disturbance.metrics.events import load_split_sample_ids


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", type=Path, help="Optional separate output JSON")
    parser.add_argument("--pre-monitoring-events", choices=("error", "retain"), default="error")
    args = parser.parse_args()
    config = load_config(args.config or args.predictions.parent.parent / "config.yaml")
    output = args.output or args.predictions.with_name(args.predictions.stem + "_evaluation.json")
    root = Path(os.environ.get("DISFOR_DATA_ROOT") or config["data"]["root"])
    mapping = build_mapping(config)
    labels = load_labels(root / "labels.parquet")
    frames = pl.read_parquet(root / "zarr_frames.parquet")
    sample_ids = load_split_sample_ids(root, "val", config["data"]["fold"])
    predictions = pl.read_parquet(args.predictions)
    result = score_predictions(
        predictions,
        labels=labels,
        timeline=frames,
        mapping=mapping,
        evaluation=config["evaluation"],
        sample_ids=sample_ids,
        policy=args.pre_monitoring_events,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(
        "Corrected scoring (retain early events)"
        if args.pre_monitoring_events == "retain"
        else "Original strict scoring"
    )
    print("Operational scores (unchanged alert filters and matching)")
    print(f"{'horizon':>8} {'macro F1':>10} {'micro F1':>10} {'binary F1':>10}")
    for horizon, values in result["operational"].items():
        print(
            f"{horizon:>8} {values['macro']['f1']:>10.6f} "
            f"{micro_scores(values)['f1']:>10.6f} {values['binary']['f1']:>10.6f}"
        )
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
