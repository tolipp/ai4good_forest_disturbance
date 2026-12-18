"""Select class-specific alert filters on inner folds and score saved outer-fold predictions."""

import argparse
import json
import multiprocessing as mp
import os
from functools import partial
from itertools import product
from pathlib import Path

import numpy as np
import polars as pl
import yaml

from forest_disturbance.build import build_mapping
from forest_disturbance.config import load_config
from forest_disturbance.data.labels import load_labels
from forest_disturbance.data.sequence_reader import validate_cache_output
from forest_disturbance.evaluation.operational import prepare_operational, score_horizon
from forest_disturbance.metrics.operational import _precision_recall_f1
from scripts.pool_seeds import METADATA, pool_predictions
from scripts.train_filter_folds import (
    CONFIG,
    FOLDS,
    SEEDS,
    inner_run,
    prediction_file,
    validate_training_config,
)

ALPHAS = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95)
THRESHOLDS = (1, 2, 3, 4, 6, 9, 12)
GRID = tuple(product(ALPHAS, map(float, THRESHOLDS)))
REFERENCE = (14, 30)
_score_context = {}


def outer_predictions(
    directory: Path, seed: int, prediction: Path, reference: dict | None = None
) -> dict[int, Path]:
    """Use the saved training config to identify the fold in each run directory."""
    paths = {}
    for config_path in sorted(directory.glob("*/config.yaml")):
        config = yaml.safe_load(config_path.read_text())
        data = config["data"]
        fold = data["fold"]
        if config["seed"] != seed or fold not in FOLDS or fold in paths:
            raise ValueError(f"Expected one outer run per fold for seed {seed} in {directory}")
        training = data.get("training_folds")
        if data.get("excluded_folds") or (
            training is not None
            and (set(training) != set(FOLDS) - {fold} or data.get("validation_fold") != fold)
        ):
            raise ValueError(f"{config_path} is not an outer run trained on the other four folds")
        if reference is not None:
            validate_training_config(config, reference, seed, fold)
        paths[fold] = config_path.parent / prediction
    if missing := sorted(set(FOLDS) - paths.keys()):
        raise FileNotFoundError(f"Missing seed {seed} outer folds {missing} in {directory}")
    return paths


def read_fold(paths, sample_ids: list[int]) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Average the three seeds for the held-out locations in this fold."""
    members = [pl.read_parquet(path) for path in paths]
    if set(members[0]["sample_id"].unique()) != set(sample_ids):
        raise ValueError("Prediction locations differ from the requested validation fold")
    return members[0], pool_predictions(members)


def _score_context_init(
    config_path: Path, prediction_path: Path, sample_ids: list[int], windows: list[int]
) -> None:
    config = load_config(config_path)
    root = Path(config["data"]["root"])
    mapping = build_mapping(config)
    _score_context.update(
        config=config,
        predictions=pl.read_parquet(prediction_path),
        labels=load_labels(root / "labels.parquet"),
        frames=pl.read_parquet(root / "zarr_frames.parquet"),
        mapping=mapping,
        sample_ids=sample_ids,
        windows=windows,
    )


def score_candidate(setting: tuple[float, float]) -> tuple[str, dict]:
    alpha, threshold = setting
    classes = _score_context["mapping"].disturbance_names
    metrics = score_settings(
        **_score_context,
        alpha=dict.fromkeys(classes, alpha),
        threshold=dict.fromkeys(classes, threshold),
    )
    return f"alpha={alpha:g},threshold={threshold:g}", {
        "alpha": alpha,
        "threshold": threshold,
        "per_class": {
            cls: {"f1_by_horizon": {h: m["per_class"][cls]["f1"] for h, m in metrics.items()}}
            for cls in classes
        },
    }


def compact_horizon(value: dict) -> dict:
    return {key: value[key] for key in ("binary", "per_class", "counts", "macro")}


def score_settings(
    predictions,
    sample_ids,
    config,
    labels,
    frames,
    mapping,
    alpha,
    threshold,
    *,
    keep_alerts=False,
    windows=None,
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
    if windows is None:
        windows = config["evaluation"]["horizons_days"]
    metrics = {f"{h}d": compact_horizon(score_horizon(prepared, h)) for h in windows}
    if keep_alerts:
        return metrics, prepared.alerts, prepared.binary_alerts
    return metrics


def pool_metrics(fold_metrics: list[dict]) -> dict:
    result = {}
    for horizon in fold_metrics[0]:
        folds = [fold[horizon] for fold in fold_metrics]
        per_class = {}
        for name in folds[0]["per_class"]:
            counts = {
                key: sum(f["per_class"][name][key] for f in folds) for key in ("tp", "fp", "fn")
            }
            per_class[name] = _precision_recall_f1(**counts)
        binary_counts = {key: sum(f["binary"][key] for f in folds) for key in ("tp", "fp", "fn")}
        binary = _precision_recall_f1(**binary_counts)
        micro_counts = {key: sum(x[key] for x in per_class.values()) for key in ("tp", "fp", "fn")}
        result[horizon] = {
            "per_class": per_class,
            "binary": binary,
            "macro": {
                m: float(np.mean([v[m] for v in per_class.values()]))
                for m in ("precision", "recall", "f1")
            },
            "micro": _precision_recall_f1(**micro_counts),
            "counts": {
                "events": sum(f["counts"]["events"] for f in folds),
                "alerts": sum(f["counts"]["alerts"] for f in folds),
            },
        }
    return result


def f1_rows(metrics: dict) -> list[dict]:
    rows = []
    for horizon, score in metrics.items():
        rows.append(
            {
                "horizon_days": int(horizon.removesuffix("d")),
                "macro_f1": score["macro"]["f1"],
                "binary_f1": score["binary"]["f1"],
                "micro_f1": score["micro"]["f1"],
                **{name: value["f1"] for name, value in score["per_class"].items()},
            }
        )
    return rows


def grid_search(
    config_path: Path, inner_path: Path, inner_ids: list[int], windows: list[int], workers: int
) -> dict:
    context = (config_path, inner_path, inner_ids, windows)
    with mp.get_context("spawn").Pool(workers, _score_context_init, context) as pool:
        return dict(pool.map(score_candidate, GRID))


def grid_f1(search: dict, classes: list[str]) -> dict[int, np.ndarray]:
    """Inner F1 at each horizon, with one row per grid setting and one column per class."""
    rows = []
    for alpha, threshold in GRID:
        key = f"alpha={alpha:g},threshold={threshold:g}"
        entry = search.get(key)
        if entry is None or (entry["alpha"], entry["threshold"]) != (alpha, threshold):
            raise ValueError(f"Missing filter grid setting {key}")
        rows.append(entry["per_class"])
    horizons = rows[0][classes[0]]["f1_by_horizon"]
    return {
        int(h.removesuffix("d")): np.array(
            [[row[cls]["f1_by_horizon"][h] for cls in classes] for row in rows]
        )
        for h in horizons
    }


def choose_per_class(
    scores: dict[int, np.ndarray], classes: list[str], objective: tuple[int, ...] = REFERENCE
) -> tuple[dict, dict]:
    """Select on the inner folds. The first maximum wins ties in ascending grid order."""
    mean_f1 = np.stack([scores[day] for day in objective], axis=-1).mean(axis=-1)
    alpha, threshold = {}, {}
    for cls, best in zip(classes, mean_f1.argmax(axis=0), strict=True):
        alpha[cls], threshold[cls] = GRID[best]
    return alpha, threshold


def inner_predictions(
    outer: int,
    experiment: Path,
    output: Path,
    inner_root: Path,
    prediction: Path,
    locations: dict[int, list[int]],
) -> tuple[Path, list[int]]:
    """Read or build this outer fold's inner ensemble from the four other folds."""
    inner_folds = [fold for fold in FOLDS if fold != outer]
    ids = sorted(sid for fold in inner_folds for sid in locations[fold])
    relative = Path("inner_predictions") / f"outer_{outer}" / "pooled_inner_oof.parquet"
    for path in (experiment / relative, output / relative):
        if path.is_file():
            return path, ids
    path = output / relative
    ensembles = []
    for fold in inner_folds:
        paths = [inner_run(inner_root, outer, fold, seed) / prediction for seed in SEEDS]
        _, ensemble = read_fold(paths, locations[fold])
        ensembles.append(ensemble)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    pl.concat(ensembles).sort(METADATA).write_parquet(temp)
    temp.replace(path)
    return path, ids


def fit_filter(config_path, inner_path, inner_ids, classes, score, windows, workers) -> dict:
    search = grid_search(config_path, inner_path, inner_ids, windows, workers)
    alpha, threshold = choose_per_class(grid_f1(search, classes), classes)
    metrics = score(pl.read_parquet(inner_path), inner_ids, alpha=alpha, threshold=threshold)
    objectives = {
        cls: float(np.mean([metrics[h]["per_class"][cls]["f1"] for h in ("14d", "30d")]))
        for cls in classes
    }
    return {
        "alpha": alpha,
        "threshold": threshold,
        "objectives_14_30": objectives,
        "search": search,
    }


def parse_objective(text: str) -> tuple[int, ...]:
    """An objective gives equal weight to each listed detection window in days."""
    days = tuple(sorted(int(part) for part in text.split(",")))
    if days[0] <= 0 or len(set(days)) != len(days):
        raise ValueError(f"Expected distinct positive day counts, got {text!r}")
    return days


def save_selection(path: Path, selection: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(selection, indent=2) + "\n")
    temp.replace(path)


def objective_scores(
    selected, outer, experiment, output, args, prediction, locations, classes, windows
) -> dict[int, np.ndarray]:
    """Reuse a fitted inner grid or score the same inner predictions at additional windows."""
    original = grid_f1(selected["search"], classes) if "search" in selected else {}
    scores = original
    cache = output / "inner_search" / f"outer_{outer}.json"
    if not set(windows) <= scores.keys() and cache.is_file():
        scores = grid_f1(json.loads(cache.read_text()), classes)
    new_search = None
    if not set(windows) <= scores.keys():
        inner_path, ids = inner_predictions(
            outer, experiment, output, args.inner_runs or experiment / "runs", prediction, locations
        )
        new_search = grid_search(args.config, inner_path, ids, windows, args.workers)
        scores = grid_f1(new_search, classes)
    if scores is not original and any(
        not np.allclose(scores[h], original[h], atol=1e-12, rtol=0)
        for h in original.keys() & scores.keys()
    ):
        raise ValueError(f"Outer fold {outer}: inner scores differ on a previously scored window")
    if choose_per_class(scores, classes) != (selected["alpha"], selected["threshold"]):
        raise ValueError(f"Outer fold {outer}: inner scores yield a different 14/30-day filter")
    if new_search is not None:
        save_selection(cache, new_search)
    return scores


def score_objectives(args, experiment, config, locations, classes, score, outer_runs) -> Path:
    reported = config["evaluation"]["horizons_days"]
    requested = args.objective or [(h,) for h in reported]
    objectives = list(dict.fromkeys([REFERENCE, *requested]))
    windows = sorted(set(reported).union(*objectives))
    output = validate_cache_output(
        args.output_dir or experiment / "objective_selection", config["data"]["root"]
    )
    results = {}
    for outer in FOLDS:
        selection = experiment / "filter_selections" / f"outer_{outer}.json"
        scores = objective_scores(
            json.loads(selection.read_text()),
            outer,
            experiment,
            output,
            args,
            prediction_file(config),
            locations,
            classes,
            windows,
        )
        if outer_runs is None:
            directory = experiment / "outer_evaluation" / f"fold_{outer}"
            ensemble = pl.read_parquet(directory / "predictions_three_seed_ensemble.parquet")
        else:
            _, ensemble = read_fold([runs[outer] for runs in outer_runs], locations[outer])
        for objective in objectives:
            name = "+".join(f"{h}d" for h in objective)
            result = results.setdefault(name, {"selections_by_outer_fold": {}, "outer_folds": {}})
            alpha, threshold = choose_per_class(scores, classes, objective)
            result["selections_by_outer_fold"][outer] = {
                c: [alpha[c], threshold[c]] for c in classes
            }
            result["outer_folds"][outer] = score(
                ensemble, locations[outer], alpha=alpha, threshold=threshold, windows=windows
            )
    for result in results.values():
        pooled = pool_metrics(list(result["outer_folds"].values()))
        result["pooled_three_seed_ensemble"] = {"metrics": pooled, "f1_rows": f1_rows(pooled)}
    report = {
        "status": "complete",
        "variant": "C_unrestricted_grid_alternative_objectives",
        "objectives": list(results),
        "scored_windows_days": windows,
        "outer_evaluation": "Three-seed ensemble with event counts pooled across five held-out folds.",
        "trainings": 0,
        "results": results,
        "scoring": "pre_monitoring_events=retain",
        "selection": "Highest mean class F1 on the four pooled inner folds for each outer fold.",
        "limitations": [
            "The additional objectives were proposed after the 14/30-day results were known."
        ],
    }
    output.mkdir(parents=True, exist_ok=True)
    path = output / "report.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument(
        "--outer-runs",
        type=Path,
        nargs=3,
        metavar=("SEED0", "SEED1", "SEED2"),
        help="One directory containing five outer runs for each seed",
    )
    parser.add_argument(
        "--inner-runs", type=Path, help="Directory containing the nested training runs"
    )
    parser.add_argument(
        "--experiment-dir", type=Path, help="Directory for fitted filters and results"
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--stage",
        choices=("full", "objectives"),
        help="Fit the primary filter (default) or compare objectives",
    )
    parser.add_argument(
        "--objective",
        action="append",
        type=parse_objective,
        metavar="DAYS",
        help="Select filters for these windows in days, e.g. 60,365. Repeat for more objectives.",
    )
    parser.add_argument(
        "--output-dir", type=Path, help="Directory for alternative-objective results"
    )
    args = parser.parse_args()
    alternatives = args.stage == "objectives" or bool(args.objective)
    if args.stage == "full" and args.objective:
        parser.error(
            "--stage full uses the 14/30-day objective. Omit --stage to select other windows."
        )
    if args.output_dir and not alternatives:
        parser.error(
            "--output-dir is for alternative objectives. Use --experiment-dir for the primary run."
        )

    work = Path(os.environ["FD_WORK"])
    config = load_config(args.config)
    root = Path(config["data"]["root"])
    mapping = build_mapping(config)
    labels = load_labels(root / "labels.parquet")
    timeline = pl.read_parquet(root / "zarr_frames.parquet")
    splits = pl.read_parquet(root / "splits.parquet").filter(pl.col("split") == "val")
    locations = {
        f: splits.filter(pl.col("fold_id") == f)["sample_id"].sort().to_list() for f in FOLDS
    }
    experiment = validate_cache_output(
        args.experiment_dir or work / "experiments/nested_filter_release_C", root
    )
    inner_root = args.inner_runs or experiment / "runs"
    directories = args.outer_runs or [work / "runs/outer" / f"seed_{s}" for s in SEEDS]
    prediction = prediction_file(config)
    score = partial(score_settings, config=config, labels=labels, frames=timeline, mapping=mapping)
    outer_runs = None
    if not alternatives or args.outer_runs:
        outer_runs = [
            outer_predictions(d, s, prediction, config)
            for s, d in zip(SEEDS, directories, strict=True)
        ]
    if alternatives:
        print(
            score_objectives(
                args, experiment, config, locations, mapping.disturbance_names, score, outer_runs
            )
        )
        return
    folds, selections = {}, {}
    for outer in FOLDS:
        selection = experiment / "filter_selections" / f"outer_{outer}.json"
        if selection.is_file():
            selected = json.loads(selection.read_text())
        else:
            inner_path, ids = inner_predictions(
                outer, experiment, experiment, inner_root, prediction, locations
            )
            selected = fit_filter(
                args.config,
                inner_path,
                ids,
                mapping.disturbance_names,
                score,
                config["evaluation"]["horizons_days"],
                args.workers,
            )
            save_selection(selection, selected)
        alpha, threshold = selected["alpha"], selected["threshold"]
        seed0, ensemble = read_fold([runs[outer] for runs in outer_runs], locations[outer])
        score_outer = partial(score, sample_ids=locations[outer], alpha=alpha, threshold=threshold)
        metrics, alerts, _ = score_outer(ensemble, keep_alerts=True)
        folds[outer] = {
            "three_seed_ensemble": metrics,
            "seed0_only": score_outer(seed0),
            "alpha": alpha,
            "threshold": threshold,
            "inner_objectives_14_30": selected["objectives_14_30"],
        }
        selections[outer] = {cls: [alpha[cls], threshold[cls]] for cls in mapping.disturbance_names}
        out = experiment / "outer_evaluation" / f"fold_{outer}"
        out.mkdir(parents=True, exist_ok=True)
        ensemble.write_parquet(out / "predictions_three_seed_ensemble.parquet")
        seed0.write_parquet(out / "predictions_seed0.parquet")
        pl.DataFrame(
            [(a.sample_id, a.date, a.class_name) for a in alerts],
            orient="row",
            schema={"sample_id": pl.Int64, "date": pl.Date, "class_name": pl.String},
        ).write_parquet(out / "alerts.parquet")

    report = {
        "scoring": "pre_monitoring_events=retain",
        "outer_folds": folds,
        "selections_by_outer_fold": selections,
    }
    for name in ("three_seed_ensemble", "seed0_only"):
        metrics = pool_metrics([fold[name] for fold in folds.values()])
        report[f"pooled_{name}"] = {"metrics": metrics, "f1_rows": f1_rows(metrics)}
    output = experiment / "final_report.json"
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(output)


if __name__ == "__main__":
    main()
