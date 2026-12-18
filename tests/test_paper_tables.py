"""Check the archived paper-table counts against the published numbers.

The archive in docs/results/paper_tables_20261217 holds per-fold TP/FP/FN counts for
every Table 1 row. These tests recompute pooled F1 from those counts, so they need
no dataset or GPU.
"""

import json
from pathlib import Path

import pytest

from forest_disturbance.metrics.operational import _precision_recall_f1

ARCHIVE = Path(__file__).resolve().parents[1] / "docs/results/paper_tables_20261217/results.json"
HORIZONS = ["14d", "30d", "60d", "365d"]
CLASSES = ["Clear Cut", "Thinning", "Salvage", "Wildfire", "Wind", "Biotic"]

# Table 1: binary F1 at 14/30/60/365 days, then macro F1 at the same horizons (%).
TABLE1 = {
    "original_mlp": ([13.60, 22.53, 35.84, 57.95], [15.96, 23.88, 32.36, 47.85]),
    "retrained_mlp": ([18.77, 28.05, 40.42, 62.43], [19.28, 27.06, 34.46, 50.71]),
    "transformer_s2_seed0": ([20.02, 30.49, 46.11, 69.26], [19.75, 29.19, 41.75, 62.32]),
    "transformer_s1s2_seed0": ([20.29, 31.78, 46.58, 70.85], [21.10, 31.79, 43.13, 62.04]),
    "transformer_s1s2_w3_seed0": ([22.15, 32.61, 47.51, 70.14], [24.27, 33.96, 44.46, 62.48]),
    "transformer_s2_w3_seed0": ([20.40, 30.37, 46.49, 70.39], [20.26, 29.09, 42.28, 63.53]),
    "transformer_s2_w3_ensemble_default": (
        [19.42, 30.76, 46.85, 69.90],
        [21.08, 31.94, 45.45, 64.51],
    ),
    "transformer_s1s2_w3_ensemble_default": (
        [17.02, 30.42, 45.18, 67.70],
        [18.93, 33.96, 44.69, 61.73],
    ),
    "transformer_s2_w3_ensemble_tuned": (
        [39.88, 49.35, 57.66, 70.55],
        [38.23, 46.76, 53.80, 64.18],
    ),
    "transformer_s1s2_w3_ensemble_tuned": (
        [41.75, 50.54, 57.30, 70.57],
        [40.17, 47.47, 52.77, 62.37],
    ),
}

# Table 2: cause-specific F1 at 30 days (%), in CLASSES order.
TABLE2 = {
    "original_mlp": [7.73, 1.21, 18.09, 52.63, 8.31, 55.33],
    "transformer_s2_seed0": [14.85, 2.61, 32.88, 46.23, 12.58, 65.95],
    "transformer_s2_w3_ensemble_default": [15.38, 2.34, 35.39, 53.11, 13.77, 71.65],
    "transformer_s1s2_w3_ensemble_default": [12.95, 1.74, 31.76, 72.56, 11.01, 73.72],
    "transformer_s2_w3_ensemble_tuned": [44.11, 24.14, 35.81, 66.34, 35.24, 74.95],
    "transformer_s1s2_w3_ensemble_tuned": [42.87, 24.89, 34.57, 72.67, 32.82, 76.98],
}
EVENTS = [575, 250, 559, 292, 422, 279]

# Table A6: annotated cause -> {first reported cause or "No alert": count}.
TABLE_A6 = {
    "Clear Cut": {
        "No alert": 322,
        "Clear Cut": 235,
        "Thinning": 6,
        "Salvage": 9,
        "Wildfire": 2,
        "Wind": 1,
    },
    "Thinning": {"No alert": 180, "Clear Cut": 6, "Thinning": 57, "Salvage": 2, "Wind": 5},
    "Salvage": {
        "No alert": 345,
        "Clear Cut": 19,
        "Thinning": 2,
        "Salvage": 176,
        "Wildfire": 1,
        "Wind": 14,
        "Biotic": 2,
    },
    "Wildfire": {"No alert": 55, "Clear Cut": 2, "Thinning": 1, "Wildfire": 234},
    "Wind": {"No alert": 264, "Clear Cut": 3, "Thinning": 4, "Salvage": 23, "Wind": 128},
    "Biotic": {
        "No alert": 51,
        "Clear Cut": 1,
        "Thinning": 2,
        "Salvage": 16,
        "Wildfire": 3,
        "Wind": 4,
        "Biotic": 202,
    },
}


@pytest.fixture(scope="module")
def rows():
    return {row["id"]: row for row in json.loads(ARCHIVE.read_text())["rows"]}


def pooled_counts(row, horizon, cls=None):
    """Sum fold counts, ignoring the archive's pooled values."""
    keys = ("tp", "fp", "fn")
    if cls is None:
        return {
            k: sum(f["horizons"][horizon]["binary"][k] for f in row["folds"].values()) for k in keys
        }
    return {
        k: sum(f["horizons"][horizon]["per_class"][cls][k] for f in row["folds"].values())
        for k in keys
    }


def f1(counts):
    return 100 * _precision_recall_f1(**counts)["f1"]


def macro(row, horizon):
    return sum(f1(pooled_counts(row, horizon, c)) for c in CLASSES) / len(CLASSES)


@pytest.mark.parametrize("row_id", TABLE1)
def test_table1(rows, row_id):
    binary, macro_f1 = TABLE1[row_id]
    row = rows[row_id]
    assert len(row["folds"]) == 5
    assert [round(f1(pooled_counts(row, h)), 2) for h in HORIZONS] == binary
    assert [round(macro(row, h), 2) for h in HORIZONS] == macro_f1


@pytest.mark.parametrize("row_id", TABLE2)
def test_table2(rows, row_id):
    assert [round(f1(pooled_counts(rows[row_id], "30d", c)), 2) for c in CLASSES] == TABLE2[row_id]


def test_every_row_scores_the_same_2377_events(rows):
    for row in rows.values():
        events = {c: sum(f["events_by_class"][c] for f in row["folds"].values()) for c in CLASSES}
        assert [events[c] for c in CLASSES] == EVENTS


def test_table_a6_first_alerts(rows):
    table = rows["transformer_s1s2_w3_ensemble_tuned"]["pooled"]["first_alert_30d"]
    assert table == TABLE_A6
    alerted = sum(n for column in table.values() for k, n in column.items() if k != "No alert")
    correct = sum(table[c].get(c, 0) for c in CLASSES)
    assert alerted == pooled_counts(rows["transformer_s1s2_w3_ensemble_tuned"], "30d")["tp"]
    assert round(100 * correct / alerted) == 89


def summary(row):
    counts = pooled_counts(row, "30d")
    scores = _precision_recall_f1(**counts)
    return (
        row["pooled"]["alerts"],
        round(100 * scores["precision"], 1),
        round(100 * scores["recall"], 1),
        counts,
    )


def test_text_section_6_1(rows):
    assert summary(rows["transformer_s2_seed0"])[:3] == (2825, 28.8, 32.4)
    assert summary(rows["original_mlp"])[:3] == (3569, 19.0, 27.6)


def alerts(row, classes):
    """Alerts issued for the given causes, pooled over the five test folds."""
    return sum(row["pooled"]["alerts_by_class"][c] for c in classes)


def test_text_section_6_2(rows):
    seed0, ensemble = (
        rows["transformer_s1s2_w3_seed0"],
        rows["transformer_s1s2_w3_ensemble_default"],
    )
    assert (ensemble["pooled"]["alerts"], seed0["pooled"]["alerts"]) == (2944, 2765)
    low, high = ["Clear Cut", "Thinning", "Wind"], ["Salvage", "Wildfire", "Biotic"]
    assert (alerts(seed0, low), alerts(ensemble, low)) == (1606, 1941)
    assert (alerts(seed0, high), alerts(ensemble, high)) == (1159, 1003)
    assert (pooled_counts(seed0, "30d")["fp"], pooled_counts(ensemble, "30d")["fp"]) == (1807, 2015)
    assert (pooled_counts(seed0, "30d")["tp"], pooled_counts(ensemble, "30d")["tp"]) == (815, 788)


def test_text_section_6_3(rows):
    default, tuned = (
        rows["transformer_s1s2_w3_ensemble_default"],
        rows["transformer_s1s2_w3_ensemble_tuned"],
    )
    assert summary(default)[:3] == (2944, 28.1, 33.2)
    assert summary(tuned)[:3] == (2331, 52.4, 48.8)
    seed0 = rows["transformer_s1s2_w3_seed0_tuned"]
    assert (summary(tuned)[3]["fp"], summary(seed0)[3]["fp"]) == (1053, 1541)
    assert (summary(tuned)[3]["tp"], summary(seed0)[3]["tp"]) == (1160, 1235)
    assert round(f1(pooled_counts(seed0, "30d")), 2) == 47.93
    assert round(macro(seed0, "30d"), 2) == 44.62


def test_tuned_rows_use_the_archived_selections(rows):
    nested = json.loads(
        (ARCHIVE.parents[1] / "nested_filter_release_C/final_report.json").read_text()
    )
    for fold, chosen in rows["transformer_s1s2_w3_ensemble_tuned"]["filters_by_fold"].items():
        expected = nested["selections_by_outer_fold"][fold]
        assert {c: [chosen["alpha"][c], chosen["threshold"][c]] for c in CLASSES} == expected
