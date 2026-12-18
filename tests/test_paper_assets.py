import copy
import csv
import json
import statistics
from pathlib import Path

import numpy as np
import pytest
import torch

from forest_disturbance.config import load_config
from forest_disturbance.models.loss import RecentDisturbanceLoss
from scripts.plot_paper_figures import CAUSES, SEASONS, figure_data, loss_curves, season_data

ROOT = Path(__file__).resolve().parents[1]


def test_static_map_outlines_are_bundled_and_readable():
    source = ROOT / "forest_disturbance/viz/assets/europe_outline.npz"
    assert source.read_bytes() == (ROOT / "docs/figures/europe_outline.npz").read_bytes()
    with np.load(source, allow_pickle=False) as outlines:
        assert outlines.files
        for name in outlines.files:
            polygon = outlines[name]
            assert polygon.ndim == 2 and polygon.shape[1] == 2
            assert len(polygon) >= 3 and np.isfinite(polygon).all()


def test_recommended_filter_is_the_fold_median_and_changes_no_training_settings():
    base = load_config(ROOT / "configs/hourly_weather_multiyear.yaml")
    recommended = load_config(ROOT / "configs/hourly_weather_multiyear_recommended.yaml")
    report = json.loads(
        (ROOT / "docs/results/nested_filter_release_C/final_report.json").read_text()
    )
    for cls in base["evaluation"]["operational"]["alpha"]:
        pairs = [
            (fold["alpha"][cls], fold["threshold"][cls]) for fold in report["outer_folds"].values()
        ]
        expected = tuple(statistics.median(p[i] for p in pairs) for i in (0, 1))
        settings = recommended["evaluation"]["operational"]
        assert (settings["alpha"][cls], settings["threshold"][cls]) == expected
        assert expected in pairs
    unchanged = copy.deepcopy(recommended)
    unchanged["run_name"] = base["run_name"]
    unchanged["evaluation"]["operational"]["alpha"] = base["evaluation"]["operational"]["alpha"]
    unchanged["evaluation"]["operational"]["threshold"] = base["evaluation"]["operational"][
        "threshold"
    ]
    assert unchanged == base


@pytest.mark.parametrize("p_true,p_none,index", [(0.9, 0.05, 0), (0.05, 0.9, 1)])
def test_figure_a1_matches_the_training_loss_on_both_sides_of_the_hard_switch(
    p_true, p_none, index
):
    days = np.array([0, 100, 215, 334.9, 335, 400])
    curve = loss_curves(days)[index]
    probabilities = torch.full((1, 7), 0.01, dtype=torch.float64)
    probabilities[0, 3], probabilities[0, 6] = p_true, p_none
    criterion = RecentDisturbanceLoss(no_disturbance_id=6)
    for age, plotted in zip(days, curve, strict=True):
        loss = criterion(
            probabilities.log(),
            {
                "label": torch.tensor([3]),
                "days_since_event": torch.tensor([age]),
            },
        )
        assert plotted == pytest.approx(loss.item(), abs=1e-12)
    assert curve[-1] == pytest.approx(-np.log(p_none))


def test_figures_keep_the_main_and_three_fold_comparisons_separate():
    tables = json.loads((ROOT / "docs/results/paper_tables_20261217/results.json").read_text())
    selection = json.loads(
        (ROOT / "docs/results/next_fold_validation_20261211/results.json").read_text()
    )
    data = figure_data(tables, selection)
    assert data["figure_a2"][1]["binary"][1] == pytest.approx(50.54466230936819)
    assert data["figure_a3"][1]["binary"][1] == pytest.approx(42.34192037470726)
    assert round(data["figure_a3"][2]["binary"][1], 2) == 46.40
    assert data["figure_a2"][1]["per_class"]["Wind"][1] == pytest.approx(32.82051282051282)


def test_figure_a4_events_reproduce_the_first_alerts_of_table_a6_in_every_fold():
    folder = ROOT / "docs/results/season_detection_20261218"
    tables = json.loads((ROOT / "docs/results/paper_tables_20261217/results.json").read_text())
    row = next(r for r in tables["rows"] if r["id"] == "transformer_s1s2_w3_ensemble_tuned")
    key = {title: name for name, title in CAUSES}
    with (folder / "events.csv").open(newline="") as f:
        events = list(csv.DictReader(f))
    with (folder / "counts.csv").open(newline="") as f:
        counts = season_data(list(csv.DictReader(f)))
    assert len(events) == 2377
    for fold in ["0", "1", "2", "3", "4", None]:
        table = {}
        for event in events:
            if fold is None or event["fold"] == fold:
                first = key.get(event["first_alert_cause"], "No alert")
                cell = table.setdefault(key[event["cause"]], {})
                cell[first] = cell.get(first, 0) + 1
        source = row["pooled"] if fold is None else row["folds"][fold]
        assert table == source["first_alert_30d"]
    for title, seasons in counts.items():
        mine = [e for e in events if e["cause"] == title]
        for season, cell in zip(SEASONS, seasons, strict=True):
            group = [e for e in mine if e["season"] == season]
            assert cell == {
                "events": len(group),
                "detected": sum(int(e["detected"]) for e in group),
                "correct_first_cause": sum(int(e["correct_first_cause"]) for e in group),
                "no_eligible_date": sum(e["eligible_dates"] == "0" for e in group),
            }
    winter = [e for e in events if e["season"] == "Winter"]
    assert round(100 * sum(e["detected"] == "0" for e in winter) / len(winter), 1) == 67.5


def test_cost_summary_includes_optical_inner_models_and_matches_paper_totals():
    with (ROOT / "docs/results/computational_cost.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 9 and all(None not in row for row in rows)
    assert sum(int(r["runs"]) for r in rows) == 195
    assert sum(float(r["total_minutes"]) for r in rows) / 60 == pytest.approx(196.576942743)
    inner = [r for r in rows if r["row"].startswith("inner_")]
    assert sum(int(r["runs"]) for r in inner) == 120
    assert sum(float(r["total_minutes"]) for r in inner) / 60 == pytest.approx(104.443609409)
