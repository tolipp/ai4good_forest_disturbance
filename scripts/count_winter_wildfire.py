"""Count unique winter optical training targets and the season of their source fires.

Uses raw benchmark metadata and the released target-selection and label-assignment
functions. No imagery, model predictions, GPU, or training is required.
"""

import argparse
import json
import os
from pathlib import Path

import polars as pl

from forest_disturbance.config import load_config
from forest_disturbance.data.frames import select_target_frames
from forest_disturbance.data.labels import LabelMapping, load_labels, targets_for_dates
from forest_disturbance.data.sequence_reader import validate_cache_output
from scripts.export_season_counts import sha256

WINTER = (12, 1, 2)


def count(data_root: Path, config_path: Path):
    config = load_config(config_path.resolve())
    mapping_path = Path(config["data"]["label_mapping"])
    mapping = LabelMapping.from_yaml(mapping_path)
    wildfire = next(k for k, name in mapping.class_names.items() if name == "Wildfire")
    codes = [code for code, cls in mapping.code_to_class.items() if cls == wildfire]
    labels = load_labels(data_root / "labels.parquet")
    frames = pl.read_parquet(data_root / "zarr_frames.parquet")
    folds = pl.read_parquet(data_root / "splits.parquet").filter(pl.col("split") == "val")
    folds = folds.select("sample_id", "fold_id")
    if folds["sample_id"].n_unique() != folds.height or set(folds["fold_id"]) != set(range(5)):
        raise ValueError("Expected one held-out assignment per site across all five folds")
    fires = labels.filter(pl.col("label").is_in(codes))
    # SequenceDataset determines eligibility using S2 alone for every input variant.
    optical = frames.filter(
        (pl.col("sensor") == "s2")
        & pl.col("sample_id").is_in(fires["sample_id"].unique().implode())
    )
    windows = {k: config["data"][k] for k in ("days_before", "years_context", "days_context")}
    targets = targets_for_dates(select_target_frames(optical, labels, **windows), labels, mapping)
    cutoff = config["loss"]["forget_days"] + 4 * config["loss"]["transition_days"]
    targets = targets.filter(
        (pl.col("label") == wildfire)
        & pl.col("date").dt.month().is_in(WINTER)
        & (pl.col("days_since_event") < cutoff)
    ).with_row_index("target_id")
    if targets.unique(["sample_id", "sensor", "zarr_id"]).height != targets.height:
        raise ValueError("Duplicate optical acquisition in the target population")
    # Recover the source interval by its exact target age. Fail on ambiguity rather
    # than assume that the latest start is necessarily the assigned disturbance.
    candidates = targets.join(
        fires.select(
            "sample_id",
            "period_idx",
            pl.col("start").alias("event_start"),
            pl.col("end_evidence").alias("event_end_evidence"),
        ),
        on="sample_id",
    ).filter(pl.col("event_start") <= pl.col("date"))
    candidates = candidates.with_columns(
        pl.when(pl.col("date") <= pl.col("event_end_evidence"))
        .then(0.0)
        .otherwise((pl.col("date") - pl.col("event_end_evidence")).dt.total_days())
        .alias("source_age")
    ).filter(pl.col("source_age") == pl.col("days_since_event"))
    if candidates.height != targets.height or candidates["target_id"].n_unique() != targets.height:
        raise ValueError("Could not identify exactly one source fire per target")
    observations = candidates.join(folds, on="sample_id", how="left")
    if observations["fold_id"].null_count():
        raise ValueError("A counted observation has no held-out fold assignment")
    observations = (
        observations.with_columns(
            pl.col("event_start").dt.month().is_in(WINTER).alias("winter_start")
        )
        .drop("target_id", "source_age")
        .sort("fold_id", "sample_id", "date", "zarr_id")
    )
    counts = (
        folds.select("fold_id")
        .unique()
        .join(
            observations.group_by("fold_id").agg(
                pl.len().alias("winter_observations"),
                pl.col("winter_start").sum().alias("winter_start"),
                (~pl.col("winter_start")).sum().alias("nonwinter_start"),
            ),
            on="fold_id",
            how="left",
        )
        .fill_null(0)
        .sort("fold_id")
    )
    paths = [data_root / n for n in ("labels.parquet", "zarr_frames.parquet", "splits.parquet")]
    paths.extend([config_path, mapping_path])
    provenance = {
        "definition": "Eligible DJF S2 targets with a wildfire label before hard forgetting",
        "winter_months": list(WINTER),
        "hard_forget_age_days_exclusive": cutoff,
        "age_basis": "Days since end_evidence; zero during the evidence interval",
        "target_selection": windows,
        "folds": list(range(5)),
        "unit": "Unique eligible optical acquisition; each counted once across held-out sites",
        "seeds": "Not applicable: counts depend on data and labels, not predictions",
        "monitoring_bounds": "Not applied: these are training targets, not alert-scoring dates",
        "totals": {c: int(counts[c].sum()) for c in counts.columns if c != "fold_id"},
        "source_sha256": {str(p): sha256(p) for p in paths},
    }
    return observations, counts, provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=os.environ.get("DISFOR_DATA_ROOT"))
    parser.add_argument(
        "--config", type=Path, default=Path("configs/hourly_weather_multiyear.yaml")
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.data_root is None:
        parser.error("Set --data-root or DISFOR_DATA_ROOT")
    output = validate_cache_output(args.output_dir, args.data_root)
    observations, counts, provenance = count(args.data_root, args.config)
    output.mkdir(parents=True, exist_ok=True)
    observations.write_csv(output / "observations.csv")
    counts.write_csv(output / "counts.csv")
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(counts)
    print(json.dumps(provenance["totals"]))


if __name__ == "__main__":
    main()
