# Near-Real-Time Detection and Attribution of Forest Disturbances Using Satellite and Weather Data

Joseph Cornelius, Irene D'Onofrio, Benjamin Gundersen, Tobias Lippuner, Manuela Merlo

![From satellite images to a center-pixel alert](docs/figures/overview.png)

A forest alert must say both *that* a disturbance occurred (detection) and *what*
caused it (attribution). We train a spatio-temporal transformer on Sentinel-2 optical
images, Sentinel-1 radar and hourly weather. The model classifies the center pixel of a
15 × 15 crop on every Sentinel-2 date, and an alert filter turns these probabilities
into alerts. On the benchmark's five held-out folds, the complete system raises binary
F1 at 30 days from 22.53% to 50.54% and macro F1 from 23.88% to 47.47%. Tuning the
alert filter gives the largest gain; radar and weather add smaller, less consistent gains.

## Results

F1 (%) at 30 days, pooled over the five held-out folds and 2,377 annotated disturbances.
Binary F1 scores detection; macro F1 averages over the six causes and scores attribution.
Table 1 of the paper gives all four horizons (14, 30, 60 and 365 days).

| Model | Satellite inputs | Weather | Seeds | Alert filter | Binary F1 | Macro F1 |
|---|---|---|---:|---|---:|---:|
| Original MLP | Optical | None | 1 | Default | 22.53 | 23.88 |
| Retrained MLP | Optical | None | 1 | Default | 28.05 | 27.06 |
| Transformer | Optical | None | 1 | Default | 30.49 | 29.19 |
| Transformer | Optical and radar | 3 years | 1 | Default | 32.61 | 33.96 |
| Transformer | Optical and radar | 3 years | 3 | Default | 30.42 | 33.96 |
| Transformer | Optical | 3 years | 3 | Tuned | 49.35 | 46.76 |
| **Transformer (complete system)** | **Optical and radar** | **3 years** | **3** | **Tuned** | **50.54** | **47.47** |

The default filter is the benchmark's. Tuned filters are selected for each held-out fold
by nested cross-validation (Section 5.2 of the paper).

## Quick start: check the published numbers

These commands need neither the dataset nor a GPU. They recompute every value in
Tables 1, 2 and A6 from the archived counts and redraw Figures A1–A4.

```bash
uv sync --locked --group dev --extra visualization
uv run pytest tests/test_paper_release.py tests/test_nested_filter_c.py \
  tests/test_paper_tables.py tests/test_paper_assets.py -q
uv run python -m scripts.plot_paper_figures --output-dir artifacts/paper_figures
```

## Installation

The code uses Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --locked
export DISFOR_DATA_ROOT=/path/to/disfor   # read-only source dataset
export FD_WORK=/path/to/work              # caches, runs and results
```

Optional extras: `--extra hourly-download` to fetch weather, `--extra visualization`
for plots and `--extra tracking` for Weights & Biases. We trained each model on one
[NVIDIA L40S](https://www.nvidia.com/en-us/data-center/l40s/): 48 GB GDDR6 nominal,
46 GiB usable. NVIDIA states the nominal capacity of the card; the paper reports the
46 GiB available to training, because the GPU and its driver reserve part of the
memory. A transformer takes 50–80 minutes per fold and seed
(Table A5, [cost archive](docs/results/computational_cost.csv)).

## Data

We use the AI4Good course benchmark built on DISFOR: 3,777 European forest locations
with expert annotations, Sentinel-1 and Sentinel-2 patches, and five folds.

| Source | Access |
|---|---|
| DISFOR public dataset | [Dataset card](https://huggingface.co/datasets/JR-DIGITAL/DISFOR), [download files](https://huggingface.co/datasets/JR-DIGITAL/DISFOR/tree/main), [dataset DOI](https://doi.org/10.57967/hf/7983) |
| DISFOR documentation and paper | [Official code and usage guide](https://github.com/JR-DIGITAL/DISFOR), [Viehweger et al. preprint](https://doi.org/10.5194/essd-2026-185) |
| Weather data used by the downloader | [Open-Meteo AWS Open Data](https://registry.opendata.aws/open-meteo/), [archive layout and model documentation](https://github.com/open-meteo/open-data) |
| Weather API reference | [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api) |

The public DISFOR release provides labels and 32 × 32 Sentinel-2 chips. Exact
reproduction here requires the course bundle with 252 × 252 Sentinel-1/Sentinel-2
Zarr patches and the benchmark's labels, metadata and five folds. Obtain that bundle
from the benchmark maintainers; the [upstream setup guide](https://github.com/ecovision-uzh/ai4good_forest_disturbance/blob/main/docs/06_setup.md#2-point-at-the-data)
notes that its access path is supplied separately. The public files are not a direct substitute
for this prepared bundle. [The dataset guide](docs/02_dataset.md) describes its layout.

Our weather downloader reads the `copernicus_era5` and `ecmwf_ifs` archives directly
from Open-Meteo's public S3 bucket. It uses ERA5 through 2016 and IFS from 2017,
covering 1 October 2014 through 31 March 2025. Follow
[data preparation](docs/data_pipeline.md#weather-preparation) to fetch the hourly data
and build the 191-input three-year cache with `--history-years 3`.

## Training

Each row of Table 1 is one configuration, trained once per held-out fold (0–4) and seed:

| Table 1 row | Config | Seeds |
|---|---|---|
| Original MLP | `configs/statistical_mlp.yaml` (run with `scripts.train`) | 0 |
| Retrained MLP | `configs/statistical_mlp_fast.yaml` | 0 |
| Transformer, optical | `configs/sentinel2.yaml` | 0 |
| Transformer, optical and radar | `configs/causal_pixel_spatial_unpooled.yaml` | 0 |
| Transformer, optical and radar, 3 years of weather | `configs/hourly_weather_multiyear.yaml` | 0, 1, 2 |
| Transformer, optical, 3 years of weather | `configs/hourly_weather_multiyear_s2.yaml` | 0, 1, 2 |

```bash
for fold in 0 1 2 3 4; do
  uv run python -m scripts.train_experiment \
    --config configs/hourly_weather_multiyear.yaml data.fold=$fold seed=0
done
```

The original MLP uses the starter command
`uv run python -m scripts.train --config configs/statistical_mlp.yaml logger.kind=csv`.
Each run saves its expanded configuration, checkpoints and held-out predictions.
`configs/hourly_weather.yaml` (one year of weather) and the radar ensemble without
weather (`causal_pixel_spatial_unpooled.yaml`, seeds 0–2) belong to the comparisons
that Section 6.2 mentions but does not show.
An ensemble averages the class probabilities of seeds 0, 1 and 2 of the same fold:

```bash
uv run python -m scripts.pool_seeds --output "$FD_WORK/fold_0_ensemble.parquet" \
  RUN_SEED0/predictions/epoch_019.parquet RUN_SEED1/predictions/epoch_019.parquet \
  RUN_SEED2/predictions/epoch_019.parquet
```

## Alert filter selection

For each held-out fold, nested cross-validation trains 12 inner models (four validation
folds, three seeds) and selects, for each cause, the probability cutoff α and vote
threshold k that maximize the mean of 14- and 30-day F1 on their pooled predictions
(Algorithm 2 of the paper).

```bash
uv run python -m scripts.train_filter_folds   # GPU: 15 outer and 60 inner models
uv run python -m scripts.nested_filter_c      # CPU: selection and held-out scoring
```

[Nested filter selection](docs/nested_alert_filter_selection.md) explains the run
directories, reuse of existing models and selection for other horizons.

## From probabilities to scores

All results use the benchmark's scoring, applied to the held-out predictions:

1. **Alert filter.** On every Sentinel-2 date, each cause gains a vote when its
   probability exceeds the cutoff α and loses one otherwise; the count never drops
   below zero. An alert is issued when the count reaches k votes. The cause then stays
   silent for 365 days and its count restarts from zero.
2. **Monitoring period.** A location is monitored from one year after its first
   observation until its first ignored label, such as drought. Disturbances after that
   label are not scored.
3. **Matching.** An alert is correct if it falls in the window of an annotated
   disturbance not yet detected. The window opens up to 14 days before the annotated
   start, but not before the previous clear Sentinel-2 image, and closes at the end of
   the annotated evidence plus the horizon of 14, 30, 60 or 365 days. Biotic damage,
   which spreads slowly, may absorb several alerts. Unmatched alerts are false
   positives, disturbances without an alert false negatives.
4. **Scores.** Binary F1 matches alerts regardless of cause. Per-cause F1 matches only
   alerts of the annotated cause, and macro F1 averages the six. Counts are summed over
   the five held-out folds before F1 is computed.

We keep three clear-cutting events in fold 4 that start before monitoring; the original
scorer rejects them (`pre_monitoring_events=retain`, [details](docs/reproduction.md#scoring)).
The code is in `forest_disturbance/evaluation/operational.py`, with the reference
implementation in `forest_disturbance/metrics/operational.py`.

## Recommended filter settings

To use the complete system, take the median of the five per-fold selections (Table A4),
stored in `configs/hourly_weather_multiyear_recommended.yaml`:

| | Clear-cutting | Thinning | Salvage logging | Wildfire | Wind damage | Biotic damage |
|---|---:|---:|---:|---:|---:|---:|
| Cutoff α | 0.85 | 0.70 | 0.40 | 0.30 | 0.60 | 0.95 |
| Votes k | 1 | 1 | 1 | 1 | 1 | 3 |

To score predictions with these settings, give a row the filter `"default"` in a copy of
the sources manifest and pass this config to `scripts.paper_tables --config`. We have not
evaluated the combined setting on held-out data; the paper's scores use the per-fold
selections, and another model needs its own selection.

The evaluation is retrospective and uses archived weather; in operation, weather and
satellite products arrive with a delay. With k = 1, five causes alert after a single
confident prediction, so treat an alert as a prompt for a field inspection rather than
a confirmed cause.

## Reproducing the paper

| Paper | Command or archive |
|---|---|
| Tables 1, 2 and A6, counts in Section 6 | `scripts.paper_tables`, [archive](docs/results/paper_tables_20261217) |
| Table A4, per-fold settings | `scripts.nested_filter_c`, [radar](docs/results/nested_filter_release_C/final_report.json) and [optical](docs/results/s2_full_nested_20261213/filter_selections) selections |
| Table A5, training cost | [cost archive](docs/results/computational_cost.csv) |
| Appendix A.7, selection procedures | `scripts.compare_filter_validation`, [archive](docs/results/next_fold_validation_20261211) |
| Figures A1–A4 | `scripts.plot_paper_figures` |
| Figure A4, events by season | `scripts.export_season_counts`, [archive](docs/results/season_detection_20261218) |
| Winter wildfire training-target recount | `scripts.count_winter_wildfire`, [definition and command](docs/paper_reproduction.md#recount-winter-wildfire-training-targets) |

[Paper reproduction](docs/paper_reproduction.md) gives every command, the scoring policy
and the expected numbers. The archives record the SHA-256 of every prediction file they score.

## Repository structure

```text
configs/                experiment settings; each run saves its expanded config
forest_disturbance/
  data/                 satellite and weather inputs, labels, folds
  models/               MLP baseline and spatio-temporal transformer
  prediction/           seed averaging and earlier consensus rules
  metrics/ evaluation/  alert filter, event matching and F1
scripts/                training, prediction, filter selection, scoring, figures
docs/                   methods, data guide, reproduction, result archives
tests/                  unit tests and checks of every published number
```

[Methods](docs/methods.md) describes the model, weather features and ensembles.
Guides for the starter baseline and earlier experiments are in
[docs/README.md](docs/README.md) and [docs/reproduction.md](docs/reproduction.md).

## Citation

```bibtex
@misc{cornelius2026nrtforest,
  title  = {Near-Real-Time Detection and Attribution of Forest Disturbances
            Using Satellite and Weather Data},
  author = {Cornelius, Joseph and D'Onofrio, Irene and Gundersen, Benjamin and
            Lippuner, Tobias and Merlo, Manuela},
  year   = {2026},
  url    = {https://github.com/tolipp/ai4good_forest_disturbance}
}
```

## Acknowledgements

The benchmark, its scoring and the original MLP come from the AI4Good course
[starter project](https://github.com/ecovision-uzh/ai4good_forest_disturbance).
The labels and image patches come from DISFOR (Viehweger et al., 2026), which contains
modified Copernicus Sentinel data. Weather data are from
[Open-Meteo](https://open-meteo.com/), licensed under CC BY 4.0.
