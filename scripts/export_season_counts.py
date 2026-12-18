"""Export held-out event outcomes by season of the annotated start (Figure A4).

Needs the benchmark data and the outer-fold outputs of the nested filter run:
python -m scripts.export_season_counts --data-root DATA --nested-run RUN
It reuses the saved alerts and prediction dates; there is no inference or training.
The released result is in docs/results/season_detection_20261218.
"""

import argparse
import csv
import hashlib
import json
from bisect import bisect_left, bisect_right
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path

import polars as pl

from forest_disturbance.data.labels import LabelMapping, load_labels
from forest_disturbance.metrics import operational as reference

SEASONS = ("Winter", "Spring", "Summer", "Autumn")
DISPLAY = {
    "Clear Cut": "Clear-cutting",
    "Thinning": "Thinning",
    "Salvage": "Salvage logging",
    "Wildfire": "Wildfire",
    "Wind": "Wind damage",
    "Biotic": "Biotic damage",
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def season(day):
    return SEASONS[(day.month % 12) // 3]


def export(data_root, nested_run, mapping_path):
    mapping = LabelMapping.from_yaml(mapping_path)
    labels = load_labels(data_root / "labels.parquet")
    timeline = pl.read_parquet(data_root / "zarr_frames.parquet")
    splits = pl.read_parquet(data_root / "splits.parquet").filter(pl.col("split") == "val")
    folds = dict(splits.select("sample_id", "fold_id").iter_rows())
    ids = sorted(folds)
    start = {
        sid: reference._add_years(day, 1)
        for sid, day in timeline.group_by("sample_id").agg(pl.col("date").min()).iter_rows()
    }
    stop = dict(
        labels.filter(pl.col("label").is_in(mapping.ignored_codes))
        .group_by("sample_id")
        .agg(pl.col("start").min())
        .iter_rows()
    )
    # Identical reference event construction and censoring to the operational scorer.
    # Keep the pre-monitoring events, as in the paper's retain policy.
    events = [
        event
        for event in reference._make_events(labels, timeline, mapping, ids, 14)
        if event.start < stop.get(event.sample_id, date.max)
    ]
    paths = [
        data_root / name for name in ("labels.parquet", "splits.parquet", "zarr_frames.parquet")
    ]
    paths.append(mapping_path)
    alerts, dates = [], defaultdict(set)
    for fold in range(5):
        folder = nested_run / "outer_evaluation" / f"fold_{fold}"
        prediction_path = folder / "predictions_three_seed_ensemble.parquet"
        alert_path = folder / "alerts.parquet"
        paths.extend((prediction_path, alert_path))
        predictions = pl.read_parquet(prediction_path, columns=["sample_id", "date"])
        assert set(predictions["sample_id"].unique()) == {s for s in ids if folds[s] == fold}
        for sid, day in predictions.iter_rows():
            if start[sid] <= day < stop.get(sid, date.max):
                dates[sid].add(day)
        for sid, day, cause in (
            pl.read_parquet(alert_path).select("sample_id", "date", "class_name").iter_rows()
        ):
            assert folds[sid] == fold
            alerts.append(reference.Alert(sid, day, cause))
    order = mapping.disturbance_names
    alerts.sort(key=lambda a: (a.sample_id, a.date, order.index(a.class_name)))
    assert all(alert.date in dates[alert.sample_id] for alert in alerts)
    dates = {sid: sorted(values) for sid, values in dates.items()}
    matches = reference.match_alerts(alerts, events, 30)
    first = {}
    for index, event_id in matches.items():
        first.setdefault(event_id, alerts[index])
    event_rows = []
    counts = {
        (cls, s): {"events": 0, "detected": 0, "correct_first_cause": 0, "no_eligible_date": 0}
        for cls in order
        for s in SEASONS
    }
    for event in events:
        window_end = event.end_evidence + timedelta(days=30)
        eligible = dates.get(event.sample_id, [])
        n_eligible = bisect_right(eligible, window_end) - bisect_left(eligible, event.window_start)
        alert = first.get(event.event_id)
        detected = alert is not None
        correct = detected and alert.class_name == event.class_name
        assert not detected or n_eligible > 0
        group = counts[event.class_name, season(event.start)]
        group["events"] += 1
        group["detected"] += int(detected)
        group["correct_first_cause"] += int(correct)
        group["no_eligible_date"] += int(n_eligible == 0)
        event_rows.append(
            {
                "event_id": event.event_id,
                "sample_id": event.sample_id,
                "fold": folds[event.sample_id],
                "cause": DISPLAY[event.class_name],
                "annotated_start": event.start.isoformat(),
                "end_evidence": event.end_evidence.isoformat(),
                "window_start": event.window_start.isoformat(),
                "window_end": window_end.isoformat(),
                "season": season(event.start),
                "eligible_dates": n_eligible,
                "detected": int(detected),
                "correct_first_cause": int(correct),
                "first_alert_date": alert.date.isoformat() if alert else "",
                "first_alert_cause": DISPLAY[alert.class_name] if alert else "",
            }
        )
    summary = [
        {"cause": DISPLAY[cls], "season": s, **counts[cls, s]} for cls in order for s in SEASONS
    ]
    return {
        "events": event_rows,
        "summary": summary,
        "provenance": {
            "system": "S1+S2, three-year weather, mean of three seeds, per-fold nested filters",
            "horizon_days": 30,
            "season_basis": "annotated event start",
            "season_months": {
                "Winter": [12, 1, 2],
                "Spring": [3, 4, 5],
                "Summer": [6, 7, 8],
                "Autumn": [9, 10, 11],
            },
            "unit": "annotated site-period event; not an independent physical storm or fire",
            "no_eligible_date": "No eligible prediction date inside the benchmark matching window after applying monitoring bounds",
            "pre_monitoring_events": "retain",
            "events": len(events),
            "alerts": len(alerts),
            "detected": len(first),
            "correct_first_cause": sum(r["correct_first_cause"] for r in event_rows),
            "same_date_ties": "reference class order, as in Table A6",
            "source_sha256": {str(p): sha256(p) for p in paths},
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--nested-run", type=Path, required=True)
    parser.add_argument("--mapping", type=Path, default=Path("configs/label_mapping.yaml"))
    parser.add_argument(
        "--output-dir", type=Path, default=Path("docs/results/season_detection_20261218")
    )
    parser.add_argument("--stdout", action="store_true")
    args = parser.parse_args()
    data = export(args.data_root, args.nested_run, args.mapping)
    if args.stdout:
        print(json.dumps(data))
        return
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for key, name in (("events", "events"), ("summary", "counts")):
        with (args.output_dir / f"{name}.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(data[key][0]))
            writer.writeheader()
            writer.writerows(data[key])
    (args.output_dir / "provenance.json").write_text(
        json.dumps(data["provenance"], indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
