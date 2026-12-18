"""Fixed consensus rules from the completed five-fold studies.

Member order is seeds 0, 1, 2; mixed rules use normal then weather. Distances
are computed per observation. Labels, dates and validation scores never select
members or fit correction weights. Correction uses saved training-class weights.
"""

from itertools import combinations

import numpy as np
import polars as pl

from forest_disturbance.metrics.events import probability_column

METADATA = ["sample_id", "date", "sensor", "label", "days_since_event"]


def correct_probabilities(probabilities: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Fixed full inverse-weight correction, applied once after pooling.

    This is a predictor change, not a scoring change or a claim of calibration.
    The exact saved weights matter: recomputing them can change rounding.
    """
    p, weights = np.asarray(probabilities, dtype=np.float64), np.asarray(weights, dtype=np.float64)
    result = p / weights[None] ** 1.0
    return result / result.sum(1, keepdims=True)


def closest_pair(values: np.ndarray) -> np.ndarray:
    pairs = ((0, 1), (0, 2), (1, 2))
    distances = np.stack([np.abs(values[a] - values[b]).sum(1) for a, b in pairs])
    candidates = np.stack([(values[a] + values[b]) / 2 for a, b in pairs])
    return candidates[distances.argmin(0), np.arange(values.shape[1])]


def closest_triple(values: np.ndarray) -> np.ndarray:
    distances = {(a, b): np.abs(values[a] - values[b]).sum(1) for a, b in combinations(range(6), 2)}
    triples = list(combinations(range(6), 3))
    best = np.full(values.shape[1], np.inf)
    winner = np.zeros(values.shape[1], dtype=np.int64)
    for index, (a, b, c) in enumerate(triples):
        distance = distances[a, b] + distances[a, c] + distances[b, c]
        better = distance < best
        best[better], winner[better] = distance[better], index
    result = np.empty_like(values[0])
    for index, triple in enumerate(triples):
        selected = winner == index
        result[selected] = sum(values[member, selected] for member in triple) / 3
    return result


def combine_probabilities(values: np.ndarray, rule: str, weights=None) -> np.ndarray:
    """Apply a named, fixed rule without inspecting any targets."""
    values = np.asarray(values, dtype=np.float64)
    if rule == "closest_pair":
        pooled = closest_pair(values)
    elif rule == "closest_three_of_six":
        pooled = closest_triple(values)
    elif rule == "balanced_families":
        return (
            correct_probabilities(closest_pair(values[:3]), weights)
            + correct_probabilities(closest_pair(values[3:]), weights)
        ) / 2
    else:
        member_weights = np.ones(len(values), dtype=np.float64) / len(values)
        pooled = np.einsum("m,mnc->nc", member_weights, values)
    return pooled if rule == "mean" else correct_probabilities(pooled, weights)


def combine_frames(members: list[dict], mapping, rule: str) -> pl.DataFrame:
    """Align member rows, combine probabilities and apply saved training-class weights."""
    members = sorted(members, key=lambda m: (m["family"], m["seed"]))
    weights = members[0]["class_weights"]
    columns = [probability_column(mapping.class_names[i]) for i in range(mapping.num_classes)]
    frames = [m["frame"].sort(METADATA[:3], maintain_order=True) for m in members]
    identity = frames[0].select(METADATA)
    values = np.stack([frame.select(columns).to_numpy() for frame in frames])
    result = combine_probabilities(values, rule, weights)
    return identity.with_columns(pl.Series(c, result[:, i]) for i, c in enumerate(columns))
