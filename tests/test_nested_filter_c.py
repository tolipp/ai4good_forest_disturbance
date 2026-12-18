import json
from argparse import Namespace
from pathlib import Path

import numpy as np
import polars as pl
import pytest

import scripts.nested_filter_c as nested
from forest_disturbance.config import load_config
from forest_disturbance.data.datamodule import DisforDataModule
from scripts.train_filter_folds import CONFIG, prediction_file, train_run


def _splits():
    return pl.DataFrame(
        [
            {"sample_id": sample, "fold_id": fold, "split": "val" if sample == fold else "train"}
            for fold in range(5)
            for sample in range(5)
        ]
    )


def test_default_fold_selection_matches_original_fold_filter():
    splits = _splits()
    data = DisforDataModule(root="/tmp", mapping=None, fold=2)
    assert data.select_splits(splits).equals(splits.filter(pl.col("fold_id") == 2))


def test_inner_training_command_excludes_both_held_out_folds(tmp_path, monkeypatch):
    commands = []
    monkeypatch.setattr("subprocess.run", lambda command, check: commands.append(command))
    export = prediction_file(load_config(CONFIG))
    train_run(CONFIG, tmp_path, export, seed=2, validation=1, outer=0)
    (command,) = commands
    overrides = command[command.index("--output") + 2 :]
    config = load_config(CONFIG, overrides)
    split = config["data"]
    assert config["seed"] == 2 and split["fold"] == split["validation_fold"] == 1
    data = DisforDataModule(
        root=tmp_path,
        mapping=None,
        fold=1,
        training_folds=split["training_folds"],
        validation_fold=1,
        excluded_folds=split["excluded_folds"],
    )
    selected = data.select_splits(_splits())
    assert set(selected.filter(pl.col("split") == "train")["sample_id"]) == {2, 3, 4}
    assert set(selected.filter(pl.col("split") == "val")["sample_id"]) == {1}
    assert 0 not in set(selected["sample_id"])


def _search(days=(14, 30, 60, 365)):
    best = {14: (0.2, 1), 30: (0.2, 1), 60: (0.8, 4), 180: (0.6, 6), 365: (0.95, 12)}
    return {
        f"alpha={a:g},threshold={t:g}": {
            "alpha": a,
            "threshold": t,
            "per_class": {
                "Wildfire": {"f1_by_horizon": {f"{d}d": float((a, t) == best[d]) for d in days}},
                "Wind": {"f1_by_horizon": {f"{d}d": 0.5 for d in days}},
            },
        }
        for a, t in reversed(nested.GRID)
    }


def test_objective_uses_its_windows_and_breaks_ties_in_grid_order():
    classes = ["Wildfire", "Wind"]
    search = _search()
    scores = nested.grid_f1(search, classes)
    assert nested.parse_objective("365, 60") == (60, 365)
    for bad in ("", "0,30", "30,30", "x"):
        with pytest.raises(ValueError):
            nested.parse_objective(bad)
    assert nested.choose_per_class(scores, classes) == (
        {"Wildfire": 0.2, "Wind": 0.05},
        {"Wildfire": 1, "Wind": 1},
    )
    for objective, winner in [((60,), (0.8, 4)), ((365,), (0.95, 12)), ((60, 365), (0.8, 4))]:
        alpha, threshold = nested.choose_per_class(scores, classes, objective)
        assert (alpha["Wildfire"], threshold["Wildfire"]) == winner
        assert (alpha["Wind"], threshold["Wind"]) == (0.05, 1)
    del search["alpha=0.5,threshold=3"]
    with pytest.raises(ValueError, match="Missing filter grid"):
        nested.grid_f1(search, classes)


def test_extend_or_rebuild_inner_search_without_using_outer_fold(tmp_path, monkeypatch):
    classes = ["Wildfire", "Wind"]
    locations = {fold: [fold] for fold in nested.FOLDS}
    saved = {"alpha": {"Wildfire": 0.2, "Wind": 0.05}, "threshold": {"Wildfire": 1, "Wind": 1}}
    outer = 2
    inner = tmp_path / "inner_predictions" / "outer_2" / "pooled_inner_oof.parquet"
    inner.parent.mkdir(parents=True)
    inner.touch()
    calls = []

    def grid_search(config, path, ids, windows, workers):
        assert path == inner and ids == [0, 1, 3, 4]
        calls.append(list(windows))
        return _search(windows)

    monkeypatch.setattr(nested, "grid_search", grid_search)
    args = Namespace(inner_runs=None, config=CONFIG, workers=1)
    days = [14, 30, 60, 365]

    def score(selected, windows, target):
        return nested.objective_scores(
            selected,
            outer,
            tmp_path,
            tmp_path / target,
            args,
            Path("epoch.parquet"),
            locations,
            classes,
            windows,
        )

    archive = {**saved, "search": _search()}
    original = score(archive, days, "output")
    assert calls == []
    extended = sorted([*days, 180])
    new = score(archive, extended, "output")
    assert calls == [extended]
    for day in days:
        np.testing.assert_array_equal(new[day], original[day])
    assert nested.choose_per_class(new, classes, (180,))[1]["Wildfire"] == 6
    score(saved, extended, "output")
    assert calls == [extended]
    score(saved, extended, "older_release")
    assert calls == [extended, extended]

    archive["search"]["alpha=0.2,threshold=1"]["per_class"]["Wind"]["f1_by_horizon"]["60d"] += 0.01
    with pytest.raises(ValueError, match="previously scored window"):
        score(archive, extended, "output")
    with pytest.raises(ValueError, match="different 14/30-day filter"):
        score({**saved, "alpha": {"Wildfire": 0.8, "Wind": 0.05}}, extended, "output")


def test_report_applies_each_inner_filter_to_its_own_outer_predictions(tmp_path):
    classes = ["Wildfire", "Wind"]
    locations = {fold: [fold] for fold in nested.FOLDS}
    for fold in nested.FOLDS:
        search = _search()
        for row in search.values():
            pair = row["alpha"], row["threshold"]
            row["per_class"]["Wildfire"]["f1_by_horizon"]["60d"] = float(pair == nested.GRID[fold])
        selected = {
            "alpha": {"Wildfire": 0.2, "Wind": 0.05},
            "threshold": {"Wildfire": 1, "Wind": 1},
            "search": search,
        }
        nested.save_selection(tmp_path / "filter_selections" / f"outer_{fold}.json", selected)
        directory = tmp_path / "outer_evaluation" / f"fold_{fold}"
        directory.mkdir(parents=True)
        pl.DataFrame({"sample_id": [fold]}).write_parquet(
            directory / "predictions_three_seed_ensemble.parquet"
        )

    applied = []

    def score(ensemble, ids, *, alpha, threshold, windows):
        assert ensemble["sample_id"].to_list() == ids
        applied.append((ids[0], (alpha["Wildfire"], threshold["Wildfire"])))
        counts = {"tp": 1, "fp": 1, "fn": 0}
        return {
            f"{day}d": {
                "per_class": dict.fromkeys(classes, counts),
                "binary": counts,
                "counts": {"events": 2, "alerts": 4},
            }
            for day in windows
        }

    config = {
        "data": {"root": tmp_path / "source"},
        "trainer": {"max_epochs": 20},
        "evaluation": {"horizons_days": [14, 30, 60, 365]},
    }
    args = Namespace(objective=[(60,)], output_dir=None)
    path = nested.score_objectives(args, tmp_path, config, locations, classes, score, None)
    report = json.loads(path.read_text())
    assert report["objectives"] == ["14d+30d", "60d"]
    assert applied == [(f, setting) for f in nested.FOLDS for setting in ((0.2, 1), nested.GRID[f])]
    pooled = report["results"]["60d"]["pooled_three_seed_ensemble"]["metrics"]
    assert pooled["60d"]["binary"]["tp"] == 5
