import copy
import json
from pathlib import Path

import numpy as np
import pytest

from forest_disturbance.config import load_config
from scripts import nested_filter_c as nested
from scripts.compare_filter_validation import inference_config, split_plan
from scripts.train_filter_folds import CONFIG

RESULTS = Path(__file__).resolve().parents[1] / "docs/results"


@pytest.mark.parametrize("test", range(5))
def test_a7_exports_test_without_training_on_either_held_out_fold(test):
    reference = load_config(CONFIG)
    saved = copy.deepcopy(reference)
    plan = split_plan(test)
    saved["seed"] = 2
    saved["data"].update(
        fold=plan["validation_fold"],
        validation_fold=plan["validation_fold"],
        training_folds=plan["training_folds"],
        excluded_folds=[test],
    )
    exported = inference_config(saved, test, 2, reference)
    assert exported["data"]["fold"] == exported["data"]["validation_fold"] == test
    assert exported["data"]["training_folds"] == plan["training_folds"]
    assert set(exported["data"]["training_folds"]).isdisjoint({test, (test + 1) % 5})
    assert saved["data"]["validation_fold"] == plan["validation_fold"]
    for key, value in [
        ("training_folds", [test]),
        ("validation_fold", test),
        ("excluded_folds", []),
    ]:
        wrong = copy.deepcopy(saved)
        wrong["data"][key] = value
        with pytest.raises(ValueError, match="three folds"):
            inference_config(wrong, test, 2, reference)
    wrong = copy.deepcopy(saved)
    wrong["data"]["sensors"] = ["s2"]
    with pytest.raises(ValueError, match="inputs or model"):
        inference_config(wrong, test, 2, reference)


@pytest.mark.parametrize("experiment", ["s2_full_nested_20261213", "next_fold_validation_20261211"])
def test_published_selections_reproduce_the_validation_grid_winners(experiment):
    classes = list(load_config(CONFIG)["evaluation"]["operational"]["alpha"])
    for fold in range(5):
        selection = json.loads(
            (RESULTS / experiment / f"filter_selections/outer_{fold}.json").read_text()
        )
        alpha, threshold = nested.choose_per_class(
            nested.grid_f1(selection["search"], classes), classes
        )
        assert alpha == selection["alpha"]
        assert threshold == selection["threshold"]


def test_published_pooled_results_match_fold_counts():
    s2 = json.loads((RESULTS / "s2_full_nested_20261213/results.json").read_text())
    metrics = nested.pool_metrics(list(s2["outer_folds"].values()))
    assert nested.f1_rows(metrics) == s2["pooled_three_seed_ensemble"]["f1_rows"]
    a7 = json.loads((RESULTS / "next_fold_validation_20261211/results.json").read_text())
    for procedure in ("default_filter", "single_validation", "nested_validation_same_predictions"):
        metrics = nested.pool_metrics([f[procedure] for f in a7["folds"].values()])
        assert nested.f1_rows(metrics) == a7["pooled"][procedure]["f1_rows"]


def test_s2_cost_records_cover_all_sixty_inner_models():
    records = json.loads(
        (RESULTS / "s2_full_nested_20261213/training_cost_records.json").read_text()
    )
    plans = {(r["outer_fold"], r["validation_fold"], r["seed"]) for r in records}
    assert plans == {(o, v, s) for o in range(5) for v in range(5) if o != v for s in range(3)}
    seconds = [r["config_to_checkpoint_seconds"] for r in records]
    assert np.median(seconds) / 60 == pytest.approx(41.677389127)
    assert sum(seconds) / 3600 == pytest.approx(41.076942743)


def test_s2_training_has_its_own_outer_root(tmp_path, monkeypatch):
    from scripts import train_filter_folds as training

    calls = []
    monkeypatch.setenv("FD_WORK", str(tmp_path))
    monkeypatch.setattr(
        "sys.argv",
        [
            "train_filter_folds",
            "--config",
            "configs/hourly_weather_multiyear_s2.yaml",
            "--outer-root",
            str(tmp_path / "s2_outer"),
            "--inner-runs",
            str(tmp_path / "s2_inner"),
        ],
    )
    monkeypatch.setattr(training, "train_run", lambda *args: calls.append(args))
    training.main()
    outer = [call for call in calls if len(call) == 5]
    inner = [call for call in calls if len(call) == 6]
    assert len(outer) == 15 and len(inner) == 60
    assert all(call[1].is_relative_to(tmp_path / "s2_outer") for call in outer)
    assert all(call[1].is_relative_to(tmp_path / "s2_inner") for call in inner)
