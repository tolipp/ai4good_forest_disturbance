"""Hourly valid-time weather with past-only hourly summaries.

This is a retrospective archive experiment. Publication time is not inferred from
valid time. No daily aggregation, future interpolation or fitted climatology is used.
"""

import math

import numpy as np

HOUR_US = 3_600_000_000
EPOCH_HOUR = int(np.datetime64("2015-01-01T00", "h").astype(int))
RAW_VARIABLES = (
    "temperature_2m",
    "dew_point_2m",
    "precipitation",
    "wind_gusts_10m",
    "wind_u_component_10m",
    "wind_v_component_10m",
    "soil_moisture_0_to_7cm",
    "soil_moisture_7_to_28cm",
)
PHYSICAL = (*RAW_VARIABLES, "wind_speed", "vpd")
BOUNDS = (
    (-100, 70),
    (-110, 70),
    (0, 2000),
    (0, 150),
    (-150, 150),
    (-150, 150),
    (0, 1),
    (0, 1),
    (0, 150),
    (0, 30),
)
WINDOW_HOURS = (6, 24, 168, 720, 2160, 8760)
STATISTICS = (
    (3, "max"),
    (8, "max"),
    (8, "mean"),
    (0, "mean"),
    (0, "max"),
    (9, "mean"),
    (9, "max"),
    (2, "sum"),
    (6, "mean"),
    (7, "mean"),
)
TOKEN_DIM = 26  # ten physical values, ten validity flags, source and calendar pairs
SNAPSHOT_DIM = TOKEN_DIM + 1  # fractional age of the latest hourly valid time
SUMMARY_DIM = len(WINDOW_HOURS) * len(STATISTICS) * 2 + 2  # storm age and presence
YEAR_HOURS = 8760


def history_windows(history_years: int) -> tuple[int, ...]:
    if type(history_years) is not int or history_years < 1:
        raise ValueError("history_years must be a positive integer")
    return tuple(YEAR_HOURS * year for year in range(2, history_years + 1))


def summary_dim(history_years: int = 1) -> int:
    """One-year summaries plus appended multiyear statistics and storm recency."""
    windows = history_windows(history_years)
    return SUMMARY_DIM + (len(windows) * len(STATISTICS) * 2 + 2 if windows else 0)


def physical_values(raw: np.ndarray) -> np.ndarray:
    """Native archive columns -> ten physical variables, invalid values remain missing."""
    raw = np.asarray(raw, dtype=np.float64)
    clean = raw.copy()
    for column, (lo, hi) in enumerate(BOUNDS[:8]):
        valid = np.isfinite(clean[:, column]) & (clean[:, column] >= lo) & (clean[:, column] <= hi)
        clean[:, column] = np.where(valid, clean[:, column], np.nan)
    with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
        t, dew = clean[:, 0], clean[:, 1]
        vapor = lambda x: 0.6108 * np.exp(17.27 * x / (x + 237.3))  # noqa: E731
        vpd = np.maximum(vapor(t) - vapor(dew), 0)
    values = np.column_stack((clean, np.hypot(clean[:, 4], clean[:, 5]), vpd))
    for column, (lo, hi) in enumerate(BOUNDS):
        valid = (
            np.isfinite(values[:, column]) & (values[:, column] >= lo) & (values[:, column] <= hi)
        )
        values[:, column] = np.where(valid, values[:, column], np.nan)
    return values


def scale(values: np.ndarray, column: int) -> np.ndarray:
    if column in (0, 1, 4, 5):
        return values / 30
    if column in (3, 8):
        return np.log1p(values) / math.log(51)
    if column == 2:
        return np.log1p(values) / math.log(101)
    if column == 9:
        return values / 3
    return values


def tokenize(values: np.ndarray, first_hour: int, switch_hour: int) -> np.ndarray:
    valid = np.isfinite(values)
    result = np.zeros((len(values), TOKEN_DIM), dtype=np.float32)
    for column in range(len(PHYSICAL)):
        result[:, column] = scale(np.where(valid[:, column], values[:, column], 0), column)
    result[:, 10:20] = valid
    hours = first_hour + np.arange(len(values), dtype=np.int64)
    present = valid.any(axis=1)
    result[:, 20] = present & (hours < switch_hour)
    result[:, 21] = present & (hours >= switch_hour)
    annual = 2 * np.pi * (hours / 24 - 10957) / 365.2425
    daily = 2 * np.pi * (hours % 24) / 24
    result[:, 22:] = np.column_stack((np.sin(annual), np.cos(annual), np.sin(daily), np.cos(daily)))
    return result


def query_hours(timestamps: np.ndarray) -> np.ndarray:
    timestamps = np.asarray(timestamps)
    return EPOCH_HOUR + timestamps // HOUR_US


def _range_max(values: np.ndarray, left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Sparse-table range maxima: linear-log preparation, constant work per query."""
    size = len(values)
    if not size:
        return np.zeros(len(left))
    levels = [np.where(np.isfinite(values), values, -np.inf)]
    width = 1
    while 2 * width <= size:
        previous = levels[-1]
        levels.append(np.maximum(previous[:-width], previous[width:]))
        width *= 2
    lengths = right - left
    powers = np.floor(np.log2(np.maximum(lengths, 1))).astype(int)
    out = np.full(len(left), -np.inf)
    for power, level in enumerate(levels):
        use = (powers == power) & (lengths > 0)
        out[use] = np.maximum(level[left[use]], level[right[use] - 2**power])
    return np.where(np.isfinite(out), out, 0)


def summarize(
    values: np.ndarray,
    tokens: np.ndarray,
    first_hour: int,
    timestamps: np.ndarray,
    history_years: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Include hourly records with valid time <= query; rain intervals end at that hour."""
    windows = history_windows(history_years)
    hours = query_hours(timestamps)
    right = np.clip(hours - first_hour + 1, 0, len(values))
    snapshot = np.zeros((len(hours), SNAPSHOT_DIM), dtype=np.float32)
    present = right > 0
    snapshot[present, :TOKEN_DIM] = tokens[right[present] - 1]
    actual_hour = first_hour + np.maximum(right - 1, 0)
    ages = (timestamps / HOUR_US + EPOCH_HOUR) - actual_hour
    # Missing/ended source histories remain explicit; do not backfill from the future.
    snapshot[:, -1] = np.where(present, np.log1p(np.maximum(ages, 0)) / math.log(8761), 0)
    base = _rolling_features(values, hours, right, first_hour, WINDOW_HOURS)
    if not windows:
        return snapshot, base
    extended = _rolling_features(_decode_hourly_tokens(tokens), hours, right, first_hour, windows)
    return snapshot, np.concatenate((base, extended), axis=1)


def _decode_hourly_tokens(tokens: np.ndarray) -> np.ndarray:
    """Recover the physical values used to build the three-year training cache.

    That experiment extended the saved float32 tokens, including their rounding.
    """
    values = tokens[:, : len(PHYSICAL)].astype(np.float64)
    values[tokens[:, 10:20] <= 0.5] = np.nan
    values[:, [0, 1, 4, 5]] *= 30
    values[:, [3, 8]] = np.expm1(values[:, [3, 8]] * math.log(51))
    values[:, 2] = np.expm1(values[:, 2] * math.log(101))
    values[:, 9] *= 3
    # Restore native gusts at exactly 20 m/s before comparing with the storm threshold.
    values[:, 3] = np.round(values[:, 3], 4)
    return values


def _rolling_features(
    values: np.ndarray,
    hours: np.ndarray,
    right: np.ndarray,
    first_hour: int,
    windows: tuple[int, ...],
) -> np.ndarray:
    """Interleave each window statistic with its coverage, then append storm age and presence."""
    cap = windows[-1]
    left = np.stack(
        [np.clip(hours - first_hour - window + 1, 0, len(values)) for window in windows]
    )
    rights = np.broadcast_to(right, left.shape)
    summaries = np.zeros((len(hours), len(windows) * len(STATISTICS) * 2 + 2), dtype=np.float32)
    for stat, (column, operation) in enumerate(STATISTICS):
        raw = values[:, column]
        valid = np.isfinite(raw)
        counts = np.r_[0, np.cumsum(valid)]
        n = counts[rights] - counts[left]
        if operation == "max":
            reduced = _range_max(raw, left.ravel(), rights.ravel()).reshape(left.shape)
        else:
            sums = np.r_[0, np.cumsum(np.where(valid, raw, 0), dtype=np.float64)]
            reduced = sums[rights] - sums[left]
            if operation == "mean":
                reduced /= np.maximum(n, 1)
        for w, window in enumerate(windows):
            offset = (w * len(STATISTICS) + stat) * 2
            summaries[:, offset] = np.where(n[w] > 0, scale(reduced[w], column), 0)
            summaries[:, offset + 1] = n[w] / window
    if len(values):
        storm = np.where(
            np.isfinite(values[:, 3]) & (values[:, 3] >= 20), np.arange(len(values)), -1
        )
        latest = np.maximum.accumulate(storm)[np.maximum(right - 1, 0)]
        known = (right > 0) & (latest >= 0)
        storm_age = np.clip(hours - first_hour - latest, 0, cap)
        summaries[:, -2] = np.where(known, np.log1p(storm_age) / math.log(cap + 1), 0)
        summaries[:, -1] = known
    return summaries
