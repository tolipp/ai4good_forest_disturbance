"""Map locations to native ERA5/IFS land cells using the existing upstream grid rules."""

import argparse
from pathlib import Path

import polars as pl

from forest_disturbance.data.sequence_reader import validate_cache_output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    # Optional dependencies are needed only for downloading grid orography.
    import s3fs

    from forest_disturbance.data.weather_grid import (
        Era5Grid,
        IfsGrid,
        load_elevation,
        nearest_land,
    )

    output = validate_cache_output(args.output, args.data_root)
    if output.exists():
        print(f"Using {output}")
        return
    samples = pl.read_parquet(
        args.data_root / "samples.parquet", columns=["sample_id", "lon", "lat"]
    )
    fs = s3fs.S3FileSystem(anon=True)
    result = samples.select("sample_id")
    for model, grid in (("era5", Era5Grid()), ("ifs", IfsGrid())):
        mapping = nearest_land(
            grid, load_elevation(fs, grid), samples["lat"].to_numpy(), samples["lon"].to_numpy()
        )
        result = result.with_columns(pl.Series(f"cell_{model}", mapping))
    output.parent.mkdir(parents=True, exist_ok=True)
    result.write_parquet(output)
    print(f"Mapped {result.height} locations: {output}")


if __name__ == "__main__":
    main()
