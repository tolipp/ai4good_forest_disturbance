# Selecting forest disturbance alert thresholds

A model supplies seven probabilities per observation. For each disturbance class,
the alert filter counts evidence when its probability exceeds a cutoff and issues
an alert when its counter reaches a threshold. This experiment learns those two
settings for each class using the three-year hourly-weather model.

## Folds and threshold selection

For each outer fold, the three outer models train on the other four folds.
The threshold search uses a second set of models. For example, with fold 0 held
out, one inner model trains on folds 2, 3 and 4 and predicts fold 1. Repeating this
for inner folds 1–4 gives predictions from locations unseen by their inner model.
At each observation the three seeds' probabilities are averaged. Across all five outer
folds, this uses 15 outer models and 60 inner models.

For each class the search picks the cutoff and counter threshold that maximize the
mean of its 14-day and 30-day event F1 on the pooled inner predictions. It tries
cutoffs `0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95` and
counter thresholds `1, 2, 3, 4, 6, 9, 12`. Ties use the lowest cutoff, then the lowest
threshold. The resulting six pairs apply to that outer fold at all four horizons.
The choice to report this search grid followed earlier exploratory comparisons,
including work on fold 0.

## Reproduce the results

Prepare the satellite patches and the three-year hourly inputs first.
[Data preparation](data_pipeline.md#weather-preparation)

```bash
uv run python -m scripts.train_filter_folds
uv run python -m scripts.nested_filter_c
```

Run the training command on an allocated GPU. It uses the standard trainer and the
shared three-year configuration. It skips runs with a checkpoint and final predictions,
and resumes an interrupted fit from its last checkpoint. Before reuse or resumption,
it checks the saved model, input settings, fold assignment, seed and training recipe.
Use a fresh run directory when these differ. The scoring command also checks the
outer models against `--config` before averaging their predictions.
Outer models go in `$FD_WORK/runs/outer/seed_N/fold_K`.
Inner models go in `$FD_WORK/experiments/nested_filter_release_C/runs/outer_K/validation_J/seed_N`.

The filter command runs on CPU using the final-epoch prediction tables.
For outer models trained elsewhere, pass `--outer-runs SEED0_DIR SEED1_DIR SEED2_DIR`.
Each seed directory contains five run directories with their saved training configs.
Use `train_filter_folds --inner-only` to train just the inner models. Both commands
accept `--inner-runs DIR` for a separate directory of inner runs.

The filter command writes the six fitted settings for each outer fold to
`filter_selections/outer_K.json` under the experiment directory. A rerun reuses
those settings. When changing inputs or refitting the filters, choose a fresh
`--experiment-dir` and point `--inner-runs` at the corresponding inner predictions.
The output includes the outer predictions, alerts and `final_report.json`.

## Select for other detection windows

The primary filter favors alerts close to the annotated event. A different use case
may allow more time. For example, to choose thresholds by their mean 60- and 365-day
F1, then repeat the analysis using 180 and 365 days, run the following after the
primary filter.

```bash
uv run python -m scripts.nested_filter_c --objective 60,365 --objective 180,365
```

Each `--objective` produces a separate set of filters. For each outer fold, only
the other four folds supply the scores used to choose its six pairs of thresholds.
The command then scores the saved three-seed outer predictions at every reported and
requested window. `--stage objectives` on its own tries each reported window
individually. The original 14- and 30-day objective appears in every comparison.

The command reuses the class F1 saved for each candidate. With an older run that
saved only the winning thresholds, or with a newly requested window, it computes
the scores from the saved inner predictions. It can also rebuild the inner average
from the three seeds with `--inner-runs`. The results go to
`objective_selection/report.json`. Use `--output-dir` to write them elsewhere.
Choose a fresh output directory when switching to another experiment.

These alternatives were proposed after the primary held-out results were known.
The table below reports the original 14- and 30-day objective.

## Reported results

These are pooled held-out scores for the three-seed ensemble. Corrected scoring
retains the three annotated events that preceded the start of monitoring in fold 4.
Scores use the summed true positives, false positives and false negatives across
folds. The per-fold counts and single-seed results are in the
[reported results file](results/nested_filter_release_C/final_report.json).

| Metric | 14 days | 30 days | 60 days | 365 days |
|---|---:|---:|---:|---:|
| Macro F1 | 0.4017 | 0.4747 | 0.5277 | 0.6237 |
| Binary F1 | 0.4175 | 0.5054 | 0.5730 | 0.7057 |
| Micro F1 | 0.3805 | 0.4549 | 0.5114 | 0.6166 |

### F1 by class

| Class | 14 days | 30 days | 60 days | 365 days |
|---|---:|---:|---:|---:|
| Clear Cut | 0.3742 | 0.4287 | 0.4796 | 0.5940 |
| Thinning | 0.2017 | 0.2489 | 0.3004 | 0.4120 |
| Salvage | 0.2606 | 0.3457 | 0.3993 | 0.5545 |
| Wildfire | 0.5497 | 0.7267 | 0.7453 | 0.7547 |
| Wind | 0.2667 | 0.3282 | 0.4641 | 0.6154 |
| Biotic | 0.7571 | 0.7698 | 0.7774 | 0.8118 |

### Selected probability cutoff and evidence threshold by outer fold

| Outer fold | Clear Cut | Thinning | Salvage | Wildfire | Wind | Biotic |
|---:|---|---|---|---|---|---|
| 0 | (0.80, 1) | (0.75, 1) | (0.60, 1) | (0.20, 1) | (0.50, 1) | (0.95, 3) |
| 1 | (0.85, 1) | (0.80, 1) | (0.40, 1) | (0.40, 1) | (0.60, 1) | (0.95, 3) |
| 2 | (0.85, 1) | (0.60, 1) | (0.60, 1) | (0.30, 1) | (0.60, 1) | (0.90, 3) |
| 3 | (0.85, 1) | (0.70, 1) | (0.40, 1) | (0.20, 1) | (0.60, 1) | (0.95, 2) |
| 4 | (0.85, 1) | (0.70, 1) | (0.40, 1) | (0.60, 1) | (0.60, 1) | (0.95, 2) |

On the same predictions at 60 days, the original filter gave macro F1 of 0.4469 and
binary F1 of 0.4518. This comparison measures the effect of selecting the alert
thresholds for a fixed weather model.
