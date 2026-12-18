"""Average aligned class probabilities across seeds."""

import argparse
from pathlib import Path

import numpy as np
import polars as pl

METADATA = ("sample_id", "date", "sensor", "label", "days_since_event")


def pool_predictions(
    predictions: list[pl.DataFrame], *, probability_columns: list[str] | None = None
) -> pl.DataFrame:
    """Return the arithmetic mean after requiring exact metadata alignment."""
    if len(predictions) < 2:
        raise ValueError("At least two seed prediction tables are required")
    reference = predictions[0]
    probabilities = probability_columns or [
        column for column in reference.columns if column.startswith("proba_")
    ]
    if not probabilities:
        raise ValueError("No class probability columns found")
    columns = [*METADATA, *probabilities]
    if any(frame.columns != columns for frame in predictions):
        raise ValueError("Seed prediction columns or class ordering differ")
    aligned = [frame.select(columns).sort(METADATA) for frame in predictions]
    reference_metadata = aligned[0].select(METADATA)
    if reference_metadata.select(METADATA).is_duplicated().any():
        raise ValueError("Prediction metadata rows must uniquely identify samples and dates")
    for index, frame in enumerate(aligned[1:], start=1):
        if not frame.select(METADATA).equals(reference_metadata):
            raise ValueError(f"Seed prediction metadata does not align for input {index}")
    arrays = [frame.select(probabilities).to_numpy().astype(np.float64) for frame in aligned]
    average = np.mean(np.stack(arrays), axis=0, dtype=np.float64)
    return reference_metadata.with_columns(
        pl.Series(name, average[:, index]) for index, name in enumerate(probabilities)
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("predictions", type=Path, nargs="+")
    args = parser.parse_args()
    frames = [pl.read_parquet(path) for path in args.predictions]
    result = pool_predictions(frames)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.write_parquet(args.output)
    print(f"Pooled {len(frames)} seeds / {result.height} rows -> {args.output}")


if __name__ == "__main__":
    main()
