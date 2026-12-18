"""Score the saved held-out predictions behind the paper's tables.

    python -m scripts.paper_tables --sources sources.json --output-dir DIR

`sources.json` lists one entry per Table 1 row. Each row names its held-out
prediction files, either one or more files per fold (several files are seeds and
are averaged) or pooled files that are split by the benchmark folds. The filter
is either the benchmark default from the config or per-fold settings read from an
archived nested-selection report. Every row is scored with the same operational
code and `pre_monitoring_events="retain"`, and counts are pooled over the five
folds before F1 is computed. No model is trained or run.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

from forest_disturbance.build import build_mapping
from forest_disturbance.config import load_config
from forest_disturbance.data.labels import load_labels
from forest_disturbance.evaluation.operational import prepare_operational
from forest_disturbance.metrics import operational as reference
from forest_disturbance.metrics.operational import _precision_recall_f1
from scripts.pool_seeds import METADATA
from scripts.train_filter_folds import FOLDS

HORIZONS = (14, 30, 60, 365)
FIRST_ALERT_HORIZON = 30


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def average_seeds(frames: list[pl.DataFrame]) -> pl.DataFrame:
    """Arithmetic mean of class probabilities over aligned seed predictions."""
    columns = [c for c in frames[0].columns if c.startswith("proba_")]
    ordered = [f.select([*METADATA, *columns]).sort(METADATA) for f in frames]
    reference_rows = ordered[0].select(METADATA)
    for frame in ordered[1:]:
        if frame.columns != ordered[0].columns or not frame.select(METADATA).equals(reference_rows):
            raise ValueError("Seed predictions are not aligned")
    if len(ordered) == 1:
        return ordered[0]
    mean = np.mean([f.select(columns).to_numpy().astype(np.float64) for f in ordered], axis=0)
    return reference_rows.with_columns(pl.Series(c, mean[:, i]) for i, c in enumerate(columns))


def fold_predictions(row: dict, populations: dict[int, list[int]]) -> dict[int, pl.DataFrame]:
    """Held-out predictions for each fold, restricted to that fold's locations."""
    result = {}
    for fold in FOLDS:
        if "per_fold" in row:
            frames = [pl.read_parquet(p) for p in row["per_fold"][str(fold)]]
        else:
            frames = [
                pl.read_parquet(p).filter(pl.col("sample_id").is_in(populations[fold]))
                for p in row["pooled"]
            ]
        frame = average_seeds(frames)
        if sorted(frame["sample_id"].unique().to_list()) != populations[fold]:
            raise ValueError(
                f"{row['id']}: fold {fold} predictions do not cover exactly its locations"
            )
        result[fold] = frame
    return result


def fold_filters(row: dict, config: dict, classes: list[str]) -> dict[int, tuple[dict, dict]]:
    if row["filter"] == "default":
        base = config["evaluation"]["operational"]
        return {f: (base["alpha"], base["threshold"]) for f in FOLDS}
    if "selection_dir" in row["filter"]:
        result = {}
        for f in FOLDS:
            saved = json.loads(
                (Path(row["filter"]["selection_dir"]) / f"outer_{f}.json").read_text()
            )
            result[f] = (saved["alpha"], {c: float(v) for c, v in saved["threshold"].items()})
        return result
    report = json.loads(Path(row["filter"]["report"]).read_text())
    selections = report[row["filter"].get("key", "selections_by_outer_fold")]
    return {
        f: (
            {c: selections[str(f)][c][0] for c in classes},
            {c: float(selections[str(f)][c][1]) for c in classes},
        )
        for f in FOLDS
    }


def first_alerts(alerts, events, matches) -> dict:
    """For each event, the cause of its earliest matched alert (any cause), or None."""
    first: dict[str, tuple] = {}
    for i, event_id in matches.items():
        key = (alerts[i].date, i)
        if event_id not in first or key < first[event_id]:
            first[event_id] = key
    table: dict[str, dict[str, int]] = {}
    for event in events:
        reported = (
            alerts[first[event.event_id][1]].class_name if event.event_id in first else "No alert"
        )
        column = table.setdefault(event.class_name, {})
        column[reported] = column.get(reported, 0) + 1
    return table


def score_fold(
    predictions, sample_ids, labels, frames, mapping, config, alpha, threshold, *, with_first_alert
):
    base = config["evaluation"]["operational"]
    prepared = prepare_operational(
        predictions,
        labels=labels,
        timeline=frames,
        mapping=mapping,
        sample_ids=sample_ids,
        alpha=alpha,
        threshold=threshold,
        rest_period_days=base["rest_period_days"],
        binary_alpha=base["binary_alpha"],
        binary_threshold=base["binary_threshold"],
        t_before_days=base["t_before_days"],
        start_offset_years=base["start_offset_years"],
        pre_monitoring_events="retain",
    )
    alerts, events = prepared.alerts, prepared.events
    result = {
        "events": len(events),
        "events_by_class": {c: sum(e.class_name == c for e in events) for c in prepared.classes},
        "alerts": len(alerts),
        "alerts_by_class": {c: sum(a.class_name == c for a in alerts) for c in prepared.classes},
        "horizons": {},
    }
    for horizon in HORIZONS:
        matches = reference.match_alerts(alerts, events, horizon)
        binary = reference._binary_counts(alerts, events, matches)
        per_class = {}
        for c in prepared.classes:
            class_alerts = [a for a in alerts if a.class_name == c]
            class_events = [e for e in events if e.class_name == c]
            class_matches = reference.match_alerts(class_alerts, class_events, horizon)
            tp = len(set(class_matches.values()))
            per_class[c] = {
                "tp": tp,
                "fp": len(class_alerts) - len(class_matches),
                "fn": len(class_events) - tp,
            }
        result["horizons"][f"{horizon}d"] = {
            "binary": {k: binary[k] for k in ("tp", "fp", "fn")},
            "per_class": per_class,
        }
        if with_first_alert and horizon == FIRST_ALERT_HORIZON:
            result["first_alert_30d"] = first_alerts(alerts, events, matches)
    return result


def pool(folds: dict[str, dict]) -> dict:
    """Sum counts over folds, then compute precision, recall and F1."""
    any_fold = next(iter(folds.values()))
    classes = list(any_fold["alerts_by_class"])
    pooled = {
        "events": sum(f["events"] for f in folds.values()),
        "events_by_class": {
            c: sum(f["events_by_class"][c] for f in folds.values()) for c in classes
        },
        "alerts": sum(f["alerts"] for f in folds.values()),
        "alerts_by_class": {
            c: sum(f["alerts_by_class"][c] for f in folds.values()) for c in classes
        },
        "horizons": {},
    }
    for horizon in any_fold["horizons"]:
        binary = {
            k: sum(f["horizons"][horizon]["binary"][k] for f in folds.values())
            for k in ("tp", "fp", "fn")
        }
        per_class = {
            c: _precision_recall_f1(
                **{
                    k: sum(f["horizons"][horizon]["per_class"][c][k] for f in folds.values())
                    for k in ("tp", "fp", "fn")
                }
            )
            for c in classes
        }
        pooled["horizons"][horizon] = {
            "binary": _precision_recall_f1(**binary),
            "per_class": per_class,
            "macro_f1": float(np.mean([v["f1"] for v in per_class.values()])),
        }
    if "first_alert_30d" in any_fold:
        table: dict[str, dict[str, int]] = {}
        for fold in folds.values():
            for cause, column in fold["first_alert_30d"].items():
                pooled_column = table.setdefault(cause, {})
                for reported, n in column.items():
                    pooled_column[reported] = pooled_column.get(reported, 0) + n
        pooled["first_alert_30d"] = table
    return pooled


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/hourly_weather_multiyear.yaml")
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--rows", nargs="*", help="score only these row ids")
    args = parser.parse_args()
    sources = json.loads(args.sources.read_text())
    config = load_config(args.config.resolve())
    root = Path(config["data"]["root"])
    splits = pl.read_parquet(root / "splits.parquet").filter(pl.col("split") == "val")
    populations = {
        f: splits.filter(pl.col("fold_id") == f)["sample_id"].sort().to_list() for f in FOLDS
    }
    mapping = build_mapping(config)
    labels = load_labels(root / "labels.parquet")
    frames = pl.read_parquet(root / "zarr_frames.parquet")
    classes = mapping.disturbance_names
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for row in sources["rows"]:
        if args.rows and row["id"] not in args.rows:
            continue
        predictions = fold_predictions(row, populations)
        filters = fold_filters(row, config, classes)
        folds = {
            str(f): score_fold(
                predictions[f],
                populations[f],
                labels,
                frames,
                mapping,
                config,
                *filters[f],
                with_first_alert=row.get("first_alert", False),
            )
            for f in FOLDS
        }
        files = row.get("pooled") or [p for f in FOLDS for p in row["per_fold"][str(f)]]
        rows.append(
            {
                **{k: v for k, v in row.items() if k not in ("per_fold", "pooled")},
                "prediction_sha256": {p: _sha(Path(p)) for p in files},
                "filters_by_fold": {
                    str(f): {"alpha": filters[f][0], "threshold": filters[f][1]} for f in FOLDS
                },
                "folds": folds,
                "pooled": pool(folds),
            }
        )
        b = rows[-1]["pooled"]["horizons"]
        print(
            row["id"],
            " ".join(
                f"{h} {100 * v['binary']['f1']:.2f}/{100 * v['macro_f1']:.2f}" for h, v in b.items()
            ),
            "alerts",
            rows[-1]["pooled"]["alerts"],
            flush=True,
        )
    report = {
        "scoring": "pre_monitoring_events=retain; counts pooled over the five held-out folds before F1",
        "config": str(args.config),
        "horizons_days": list(HORIZONS),
        "rows": rows,
    }
    (args.output_dir / "results.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
