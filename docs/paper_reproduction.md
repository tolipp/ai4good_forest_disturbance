# Paper reproduction

This page covers the scores in Tables 1, 2 and A6, the optical-only model with three
years of weather (Tables 1, 2 and A5), and the selection-procedure comparison in
Appendix A.7. They use the
existing [nested filter procedure](nested_alert_filter_selection.md). The later
weather/filter/ensemble ablation grid is not part of this paper release.

Prepare the benchmark inputs and three-year weather cache as described in
[data preparation](data_pipeline.md#weather-preparation). Set `DISFOR_DATA_ROOT` and
`FD_WORK`, and run commands from the repository root with the locked Python 3.12
environment (`uv sync --locked`). Inputs and model weights are not bundled in Git.
Reproduction requires access to the benchmark data; the commands below train the
required checkpoints if they are not already available.

## Optical-only nested filter selection

The optical model retains three-year weather and the same architecture and training
recipe as the radar model, but receives only Sentinel-2 values and acquisition times.
There are 15 outer models (five folds, three seeds) and 60 inner models (five test
folds, four inner validation folds, three seeds). Outer models train on four folds;
inner models train on three. Select the filter separately for each outer fold using
the pooled inner ensemble predictions and the mean cause-specific F1 at 14/30 days.

Use separate directories for the two input configurations. Do not use the default
radar outer-model directory for optical models: completed runs are reused.

```bash
uv run python -m scripts.train_filter_folds \
  --config configs/hourly_weather_multiyear_s2.yaml \
  --outer-root "$FD_WORK/runs/s2_weather3" \
  --inner-runs "$FD_WORK/experiments/s2_nested/runs"

uv run python -m scripts.nested_filter_c \
  --config configs/hourly_weather_multiyear_s2.yaml \
  --outer-runs "$FD_WORK/runs/s2_weather3/seed_0" \
    "$FD_WORK/runs/s2_weather3/seed_1" "$FD_WORK/runs/s2_weather3/seed_2" \
  --inner-runs "$FD_WORK/experiments/s2_nested/runs" \
  --experiment-dir "$FD_WORK/experiments/s2_nested"
```

Training requires an allocated GPU; filter selection and scoring run on CPU. To reuse
existing outer models, arrange their run directories under one directory per seed and
pass those directories to `--outer-runs`. Their saved configs identify the test fold.
Use `train_filter_folds --inner-only` to omit outer training when those models exist.
`--inner-runs` accepts the original inner-run layout without copying weights.

Published pooled F1, in percent:

| Horizon | Optical binary | Optical+radar binary | Optical macro | Optical+radar macro |
|---|---:|---:|---:|---:|
| 14 days | 39.88 | 41.75 | 38.23 | 40.17 |
| 30 days | 49.35 | 50.54 | 46.76 | 47.47 |
| 60 days | 57.66 | 57.30 | 53.80 | 52.77 |
| 365 days | 70.55 | 70.57 | 64.18 | 62.37 |

The [optical archive](results/s2_full_nested_20261213/results.json) contains per-fold
counts, pooled metrics and the default-filter comparison. Its
[filter selections](results/s2_full_nested_20261213/filter_selections) include complete
candidate grids and selected settings. The manifest records input hashes and the
post-development choice of this candidate. The radar reference is
[the original report](results/nested_filter_release_C/final_report.json).
Earlier experiments, including fold 0, informed the architecture and search grid;
these scores assess the resulting fixed candidates on this benchmark.

The [60 optical timing records](results/s2_full_nested_20261213/training_cost_records.json)
use config-file creation to the final checkpoint, matching Table A5. The median is
41.68 minutes and their sum is 41.08 GPU hours on an NVIDIA L40S. The longer
`runtime_seconds` includes waiting for a free GPU and is not the table's training-time
measure. Peak allocated memory was not recorded. Adding this experiment to the previous
cost table gives 195 models, about 197 GPU hours in total, including about 104 hours
for the 120 inner models. These totals exclude the later ablation grid.

## Appendix A.7: selection procedures on identical predictions

This comparison uses optical+radar with three-year weather. For test fold `f`, reuse
the three inner models trained on the folds other than `f` and `(f+1) % 5`.
Predict test fold `f` and average their probabilities. These same test predictions
receive three filters:

1. The benchmark default.
2. Next-fold selection, fitted only on predictions of `(f+1) % 5`.
3. The original full nested selection, fitted using all four non-test validation folds.

No models are retrained or refitted on four folds for this comparison. It reuses 15 of
the radar experiment's 60 inner checkpoints and needs 15 additional test exports.
For training those checkpoints and generating the nested reference report, follow
[the radar nested instructions](nested_alert_filter_selection.md#reproduce-the-results).
Then run:

```bash
uv run python -m scripts.compare_filter_validation \
  --config configs/hourly_weather_multiyear.yaml \
  --inner-runs "$FD_WORK/experiments/nested_filter_release_C/runs" \
  --nested-report "$FD_WORK/experiments/nested_filter_release_C/final_report.json" \
  --experiment-dir "$FD_WORK/experiments/next_fold_validation"
```

Initial test exports require a GPU. `--stage score` reuses them and runs on CPU.
Each checkpoint's training split is checked before exporting its test predictions.
Use a fresh experiment directory when changing inputs, models or selection settings.
The script writes `results.json`, per-fold counts, next-fold selections, and ensemble
predictions. Counts are pooled before F1 is computed, with the same
`pre_monitoring_events=retain` policy as the main results.

Published pooled F1, in percent:

| Filter | Binary 14d | 30d | 60d | 365d | Macro 14d | 30d | 60d | 365d |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Default | 17.99 | 25.54 | 41.70 | 68.47 | 18.95 | 24.66 | 37.27 | 53.51 |
| Next-fold | 34.26 | 42.34 | 50.88 | 66.29 | 30.94 | 36.84 | 44.11 | 54.90 |
| Full nested | 36.44 | 46.40 | 54.42 | 68.68 | 33.61 | 42.52 | 49.05 | 59.16 |

The [A.7 archive](results/next_fold_validation_20261211/results.json) contains per-fold
and per-class counts. Its [next-fold selections](results/next_fold_validation_20261211/filter_selections)
contain all candidate scores. The [manifest](results/next_fold_validation_20261211/manifest.json)
records original checkpoint, config and prediction hashes. Historical cluster paths
document the original runs; reproduction uses portable paths under your `FD_WORK`.

These three-fold-trained scores should not be compared directly with the four-fold
main-table scores to attribute a difference solely to filter selection. In particular,
fold 4 contains 193 of 292 wildfire events; its training-fold composition strongly
affects wildfire results, as discussed in Appendix A.7.

## Tables 1, 2 and A6 from the prediction tables

`scripts.paper_tables` scores every model in Table 1 from its held-out prediction
tables. It averages the seed predictions, applies the default or the fold-specific
tuned filter, and scores 14, 30, 60 and 365 days with
`pre_monitoring_events=retain`. Counts are pooled over the five held-out folds before
F1. The [archive](results/paper_tables_20261217/results.json) keeps per-fold and pooled
binary and per-cause counts, the filter used for each fold, and the SHA-256 of each
prediction file. Its [sources](results/paper_tables_20261217/sources.json) list the
files on the original cluster.

```bash
uv run python -m scripts.paper_tables \
  --sources docs/results/paper_tables_20261217/sources.json \
  --config configs/hourly_weather_multiyear.yaml \
  --output-dir "$FD_WORK/paper_tables"
```

To score your own runs, copy `sources.json` and change the paths. Each row gives
`per_fold` (fold id to the seed files of that fold) or `pooled` (seed files that
cover all folds), and a `filter`: `"default"` for [configs/common.yaml](../configs/common.yaml),
`{"report": ..., "key": "selections_by_outer_fold"}` for the radar selections, or
`{"selection_dir": ...}` for the optical `outer_k.json` files. `--rows` scores
selected rows only.

The archive covers:

- Table 1: all ten rows. Binary F1 (horizon order 14/30/60/365) and macro F1:

  | Row | Alerts | Binary F1 | Macro F1 |
  | --- | ---: | --- | --- |
  | Original MLP | 3569 | 13.60 / 22.53 / 35.84 / 57.95 | 15.96 / 23.88 / 32.36 / 47.85 |
  | Retrained MLP | 3176 | 18.77 / 28.05 / 40.42 / 62.43 | 19.28 / 27.06 / 34.46 / 50.71 |
  | Transformer, optical, no weather | 2825 | 20.02 / 30.49 / 46.11 / 69.26 | 19.75 / 29.19 / 41.75 / 62.32 |
  | Transformer, radar, no weather | 2739 | 20.29 / 31.78 / 46.58 / 70.85 | 21.10 / 31.79 / 43.13 / 62.04 |
  | Transformer, radar, 3y weather, seed 0 | 2765 | 22.15 / 32.61 / 47.51 / 70.14 | 24.27 / 33.96 / 44.46 / 62.48 |
  | Transformer, optical, 3y weather, seed 0 | 2752 | 20.40 / 30.37 / 46.49 / 70.39 | 20.26 / 29.09 / 42.28 / 63.53 |
  | Optical 3-seed ensemble, default filter | 2807 | 19.42 / 30.76 / 46.85 / 69.90 | 21.08 / 31.94 / 45.45 / 64.51 |
  | Radar 3-seed ensemble, default filter | 2944 | 17.02 / 30.42 / 45.18 / 67.70 | 18.93 / 33.96 / 44.69 / 61.73 |
  | Optical 3-seed ensemble, tuned filter | 2349 | 39.88 / 49.35 / 57.66 / 70.55 | 38.23 / 46.76 / 53.80 / 64.18 |
  | Radar 3-seed ensemble, tuned filter | 2331 | 41.75 / 50.54 / 57.30 / 70.57 | 40.17 / 47.47 / 52.77 / 62.37 |

  "Radar" means Sentinel-1 and Sentinel-2. All rows score the same 2377 events.
- Table 2: per-cause F1 at 30 days for its six rows, read from `per_class` in the
  pooled 30-day block. The same block at 14, 60 and 365 days holds the per-cause
  values behind Figure A2 (default against tuned filter).
- Table A6: `first_alert_30d` of the tuned radar ensemble, the cause of the first
  binary-matched alert for each event, or `No alert`.
- Text in Sections 6.1 to 6.3: alert totals, precision and recall at 30 days, and
  the radar seed-0 row with the tuned filter (`transformer_s1s2_w3_seed0_tuned`).
  The per-cause alert counts in 6.2 (1,606 to 1,941 and 1,159 to 1,003) come from
  `alerts_by_class` and add up to the alert totals of 2,765 and 2,944.

The [cost summary](results/computational_cost.csv) archives all nine Table A5 rows,
including the original training-log summaries and the 60 optical timing records.
It sums to 195 runs and about 196.58 GPU hours, including 104.44 hours for the
120 inner runs. This includes 25 development runs omitted from Table 1: 15 with
one-year weather and the ten extra no-weather radar seeds. The configurations
actually represented in Table 1 use 170 distinct models, including inner runs.
Costs use config creation to the final checkpoint; the original non-optical log
summaries are rounded to minutes in the archived CSV. Peak memory is the maximum
recorded PyTorch allocation, where available, rather than device capacity.

## Recommended filter for future use (Table A4)

`configs/hourly_weather_multiyear_recommended.yaml` inherits the optical+radar model
with three-year weather and supplies the recommended filter:

| Cause | Probability cutoff | Vote threshold |
|---|---:|---:|
| Clear-cutting | 0.85 | 1 |
| Thinning | 0.70 | 1 |
| Salvage logging | 0.40 | 1 |
| Wildfire | 0.30 | 1 |
| Wind damage | 0.60 | 1 |
| Biotic damage | 0.95 | 3 |

These are the medians of the five outer-fold selections, intended for future use
of this model. The combined recommended filter has not been evaluated on held-out
data. The paper's scores use the five original fold-specific selections. A different
model, including the optical-only variant, requires its own selection procedure.
The recommendation does not change model training or the original default config.

## Recreate Figures A1-A4

```bash
uv sync --locked --extra visualization
uv run python -m scripts.plot_paper_figures --output-dir artifacts/paper_figures
```

This requires neither the benchmark data nor a GPU. It writes PDF and SVG versions:

| Paper figure | Output stem | Source |
|---|---|---|
| Figure A1 | `fig_training_loss` | Actual training-loss forgetting rule, before class weights |
| Figure A2 | `fig_filter_selection_per_class` | Default/tuned radar ensemble in the paper-table archive (rows 8 and 10 of Table 1), by cause |
| Figure A3 | `fig_selection_procedures` | A.7 archive, three filters on identical three-fold predictions |
| Figure A4 | `fig_season_detection` | Season archive, complete system at 30 days |

`figure_data.json` records the exact plotted F1 percentages and season counts. Figure A1 holds wildfire
and no-disturbance probabilities at 90% and 5%, then reverses them; each other class
receives 1%. The hard switch to the no-disturbance loss occurs at day 335.
Portable fonts can differ from the manuscript's fonts; the numbers and comparisons
come directly from the released scoring archives.

## Recount events by season (Figure A4)

Figure A4 splits the events of the complete system at 30 days by the season of the
annotated start (winter: December to February). The counts reuse the saved alerts and
prediction dates of the nested filter run, so they need the benchmark data and that run:

```bash
uv run python -m scripts.export_season_counts --data-root DATA --nested-run RUN \
  --output-dir artifacts/season_detection
```

The [released export](results/season_detection_20261218) has one row per event
(`events.csv`), the counts per cause and season (`counts.csv`) and the input checksums
(`provenance.json`). An event without an eligible date has no prediction date inside
its 30-day matching window after the monitoring bounds. Its first alert per fold
equals Table A6, which `tests/test_paper_assets.py` checks.

## Recount winter wildfire training targets

This diagnostic counts eligible December--February optical targets with a wildfire
label and a valid centre-pixel scene class before the training loss's hard-forgetting cutoff (335 days since the last
evidence; age is zero during the evidence interval). It reconstructs targets from
the benchmark metadata, using the same eligibility and label-assignment functions
as training. It reads the centre-pixel scene classes from the raw S2 SCL arrays,
using the same alignment and accepted codes (2, 4, 5, 6, 7) as the model's optical
quality mask. It requires no reflectance images, predictions, weights, GPU or retraining.

```bash
uv run python -m scripts.count_winter_wildfire --data-root "$DISFOR_DATA_ROOT" \
  --output-dir "$FD_WORK/winter_wildfire_counts"
```

The [verified export](results/winter_wildfire_20261218) contains per-fold counts
and source checksums. There are **3,093** such observations: **3,075** belong to
fires whose annotated start is outside winter and **18** to fires starting in winter,
reproducing the paper's counts.
These are unique eligible acquisitions, counted once across all five held-out site
sets. They are not multiplied by seeds or repeated appearances in training sets,
and the alert-scoring monitoring bounds do not restrict this training diagnostic.
The cutoff is essential: older targets retain their cause label in metadata even
though the loss then uses only no disturbance. The centre-pixel quality mask is
also essential: counting all eligible targets gives 3,484, including 391 masked
observations. The earlier release recount omitted this quality restriction.

The command exports the individual observations, counts and provenance to the
chosen output directory. Winter and event season both use December--February,
with event season determined by the annotated start.

## Check the published numbers

```bash
uv sync --locked --group dev
uv run pytest tests/test_paper_release.py tests/test_nested_filter_c.py \
  tests/test_paper_tables.py tests/test_paper_assets.py tests/test_run_reuse.py -q
```

These tests recompute pooled scores from archived fold counts, check all ten
selection-grid winners, verify A.7 split exclusion, and check the 60 optical timing
records. `test_paper_tables.py` checks every published value in Tables 1, 2 and A6 and
the counts quoted in Sections 6.1 to 6.3 against the scoring archive, and that the
tuned rows used the archived selections. The assets tests also check the recommended
filter, cost totals, and plotted loss. Run-reuse tests reject mismatched models and
training folds before reusing checkpoints. They require no dataset or GPU. Retraining can introduce numerical
variation; the archives preserve the exact numbers reported in the paper.

Before release, both scoring commands were run on the original cluster prediction
tables using the current code. All optical pooled F1 values and all three A.7
procedures' pooled metrics matched the original reports exactly. See the
[verification record](results/paper_release_verification.json). This check reused
the saved test exports; fresh GPU inference and model retraining were not rerun.
