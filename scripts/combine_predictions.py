"""Combine predictions from trained normal/weather models within one held-out fold."""

import argparse
from pathlib import Path

import yaml

from forest_disturbance.data.labels import LabelMapping
from forest_disturbance.prediction.saved import predict_saved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--study", type=Path, default=Path("configs/results.yaml"))
    parser.add_argument("--predictor", default="mixed_consensus")
    parser.add_argument("--fold", type=int, choices=range(5), default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study = yaml.safe_load(args.study.read_text())
    mapping = LabelMapping.from_yaml("configs/label_mapping.yaml")
    predictions = predict_saved(args.runs, study, args.predictor, args.fold, mapping)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    predictions.write_parquet(args.output)
    print(args.output)


if __name__ == "__main__":
    main()
