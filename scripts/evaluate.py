"""Compute operational event metrics for a saved prediction file.

    python scripts/evaluate.py runs/statistical_mlp_20260101-120000/predictions/epoch_009.parquet
    python scripts/evaluate.py <file> --config configs/statistical_mlp.yaml

The data folder is $DISFOR_DATA_ROOT (or data.root of the config). Fold and metric settings come from the config (default: the run's
config.yaml next to the predictions folder). Every validation sample of the fold is
evaluated: samples missing from the file count as missed events.
Writes <file stem>_evaluation.json next to the predictions.
"""

import argparse
import json
import os
from pathlib import Path

import polars as pl

from forest_disturbance.build import build_mapping
from forest_disturbance.config import load_config
from forest_disturbance.data.labels import load_labels
from forest_disturbance.evaluation.backend import micro_scores
from forest_disturbance.metrics.events import load_split_sample_ids
from forest_disturbance.metrics.operational import evaluate_operational


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("predictions", type=Path)
    parser.add_argument(
        "--config", type=Path, default=None, help="Default: <run folder>/config.yaml"
    )
    parser.add_argument("overrides", nargs="*", help="key.subkey=value")
    args = parser.parse_args()
    config = load_config(
        args.config or args.predictions.parent.parent / "config.yaml", args.overrides
    )

    # Prefer the current DISFOR_DATA_ROOT: the saved config holds the path used at training time.
    root = Path(os.environ.get("DISFOR_DATA_ROOT") or config["data"]["root"])
    mapping = build_mapping(config)
    labels = load_labels(root / "labels.parquet")
    frames = pl.read_parquet(root / "zarr_frames.parquet")
    sample_ids = load_split_sample_ids(root, "val", config["data"]["fold"])
    predictions = pl.read_parquet(args.predictions)
    evaluation = config["evaluation"]

    operational = {
        f"{h}d": evaluate_operational(
            predictions,
            labels=labels,
            timeline=frames,
            mapping=mapping,
            sample_ids=sample_ids,
            t_after_days=h,
            **evaluation["operational"],
        )
        for h in evaluation["horizons_days"]
    }

    print("Operational scores (filtered alerts matched to events)")
    print(f"{'horizon':>8} {'macro F1':>10} {'micro F1':>10} {'binary F1':>10}")
    for horizon, result in operational.items():
        print(
            f"{horizon:>8} {result['macro']['f1']:>10.6f} "
            f"{micro_scores(result)['f1']:>10.6f} {result['binary']['f1']:>10.6f}"
        )

    output = args.predictions.with_name(args.predictions.stem + "_evaluation.json")
    output.write_text(json.dumps({"operational": operational}, indent=2))
    print(f"\nWrote {output}")


if __name__ == "__main__":
    main()
