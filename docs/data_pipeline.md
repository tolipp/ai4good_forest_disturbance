# Data preparation and model inputs

## Source dataset

The original DISFOR data are available from the authors on
[Hugging Face](https://huggingface.co/datasets/JR-DIGITAL/DISFOR), with
[downloadable files](https://huggingface.co/datasets/JR-DIGITAL/DISFOR/tree/main)
and [official usage documentation](https://github.com/JR-DIGITAL/DISFOR).
The public release contains 32 × 32 Sentinel-2 chips and its own label tables.

This repository expects the expanded AI4Good course bundle, which adds Sentinel-1,
252 × 252 patches, converted metadata and five benchmark folds. Obtain that bundle
from the benchmark maintainers. The
[course setup instructions](https://github.com/ecovision-uzh/ai4good_forest_disturbance/blob/main/docs/06_setup.md#2-point-at-the-data)
note that its access path is supplied separately.
Downloading the public DISFOR release alone does not produce the expected layout.
The course bundle's source directory contains
`labels.parquet`, `splits.parquet`, `zarr_frames.parquet`, `samples.parquet`,
`patches/<sample_id>.zarr` and, when supplied, `center_pixels.parquet`.
The full source image grid is **252 × 252**; the model crop is **15 × 15**. The source
center [126,126] becomes crop [7,7]. Coarser optical bands are replicated on the original
10 m grid before extracting the aligned crop. Values are not resized with interpolation.

Source Zarr stores are opened read-only. Save prepared inputs outside the source
directory. Preparation reuses files that already exist; the operator chooses the
correct dataset, settings and cache for the experiment.

## Satellite caches

```bash
uv run python -m scripts.build_sequence_cache   --data-root /path/to/disfor --output /path/to/work/cache/sequence_15 --workers 2
```

The reader supports the aligned compressed NPZ format produced here and the existing
lossless Zstandard/NPY caches used in the experiments. Existing caches can be moved
or reused directly.

The MLP uses `center_pixels.parquet`. If it is absent, create it outside the source:

```bash
uv run python -m scripts.build_pixel_cache --data-root /path/to/disfor   --output /path/to/work/prepared-data/center_pixels.parquet --workers 2
```

Point the baseline at a prepared-data directory containing that table and read-only
links or copies of the original labels, splits and frame metadata. The baseline loader
expects the table in its data root. Use the same labels and splits for every model.
Downloading the project dataset is not part of these commands.

## Weather preparation

Both weather models start from the same hourly Open-Meteo archive:

- [AWS Open Data registry entry](https://registry.opendata.aws/open-meteo/)
- [Official archive layout and model list](https://github.com/open-meteo/open-data)
- [Historical Weather API reference](https://open-meteo.com/en/docs/historical-weather-api)

`scripts.fetch_hourly_weather` reads native `.om` files anonymously from
`s3://openmeteo/data/copernicus_era5/` and `s3://openmeteo/data/ecmwf_ifs/`, rather
than issuing per-location requests to the HTTP API. The API documentation describes
the corresponding weather models; the AWS links identify the archive this script uses.
Site-specific caches are generated locally, rather than downloaded as a separate
project dataset. To fetch the source data, use the data and work directories from
the README.

```bash
uv run --extra hourly-download python -m scripts.map_hourly_weather \
  --data-root "$DISFOR_DATA_ROOT" --output "$FD_WORK/weather-grid.parquet"
uv run --extra hourly-download python -m scripts.fetch_hourly_weather \
  --cells "$FD_WORK/weather-grid.parquet" --data-root "$DISFOR_DATA_ROOT" \
  --output "$FD_WORK/hourly-raw" --workers 2
```

Use a separate prepared cache for each trained model.

```bash
# Original one-year hourly-weather model (149 inputs)
uv run python -m scripts.prepare_hourly_weather --raw "$FD_WORK/hourly-raw" \
  --data-root "$DISFOR_DATA_ROOT" --output "$FD_WORK/cache/hourly_weather"

# Three-year hourly-weather model used in the nested filter experiment (191 inputs)
uv run python -m scripts.prepare_hourly_weather --raw "$FD_WORK/hourly-raw" \
  --data-root "$DISFOR_DATA_ROOT" --history-years 3 --output "$FD_WORK/cache/hourly_weather_multiyear"
```

The grid mapper picks a land cell for each location and source. The historical archive
starts on 1 October 2014, switches from ERA5 to IFS on 1 January 2017 and ends on
31 March 2025 UTC. Early acquisitions have partial weather histories. Each statistic
includes the observed fraction of its window. If a raw archive has moved, pass
`--cells /path/to/weather-grid.parquet` with the matching cell assignments.

The downloader reads IFS annual files for 2017–2022, followed by 504-hour
`chunk_*.om` files for 2023 through March 2025. It slices the first and last chunks
to the requested UTC interval. These two file layouts together cover the full period.

Each `queries/<sample_id>.npz` contains satellite timestamps, hourly snapshots and
rolling summaries. Training reads these files directly. To use an existing cache, set
`data.hourly_weather_cache=/path/to/cache`.
See the [feature definitions](methods.md#hourly-weather).

## Reusing and clearing caches

Existing files are reused as supplied. To rebuild a cache after changing its inputs
or settings, delete that generated cache and rerun its preparation command. For example:

```bash
rm -r "$FD_WORK/cache/sequence_15"
uv run python -m scripts.build_sequence_cache --output "$FD_WORK/cache/sequence_15"
```

Likewise, remove `$FD_WORK/cache/hourly_weather` to rebuild weather summaries, or remove
one `queries/<sample_id>.npz` to rebuild just that location. An interrupted download
can be resumed by rerunning it; existing weather files are reused. Delete an incomplete
file before rerunning. The raw source dataset is not a generated cache.

## Sequence batch

| Field | Meaning |
|---|---|
| `inputs.s1.values` | `[B,A1,2,H,W]`; radar stored as dB × 100. |
| `inputs.s2.values` | `[B,A2,12,H,W]`; optical reflectance × 10000 + 1000. |
| `inputs.s2.scl` | `[B,A2,H,W]`; scene-classification codes on the aligned grid. |
| `inputs.<sensor>.timestamps` | Int64 microseconds since 2015-01-01 UTC. |
| `inputs.<sensor>.group` | Index into the sorted joint acquisition timeline. |
| `inputs.<sensor>.mask` | Distinguishes real acquisitions from padding. |
| `timestamps`, `sequence_mask` | Joint timeline and its padding mask. |
| `target_batch_index`, `target_time_index` | Which location and time each output represents. |
| `target` | Class and event age, passed only to the loss/evaluator. |
| `hourly_snapshot`, `hourly_summaries` | Weather features on the same joint acquisition grid. |

`B` is the number of locations in a batch; acquisition counts vary by sensor and
location. `H=W=15` for reported models. The output is `[N,7]` class logits for the
requested S2 targets, where `N` can differ from `B`. Probability exports retain
location, date, sensor, label, event age and all seven class probabilities.

The release's fixed class order is Clear Cut, Thinning, Salvage, Wildfire, Wind,
Biotic, No Disturbance. Saved checkpoints, correction weights and exported probabilities
use this same order. Consensus sorts each member's rows by location, date and sensor;
it assumes every member contains the same observations. Same-day rows are retained.
