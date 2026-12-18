"""Read one fold's saved predictions and apply a specified model combination."""

from pathlib import Path

import polars as pl
import torch

from forest_disturbance.prediction.consensus import combine_frames


def predict_saved(root: Path, study: dict, name: str, fold: int, mapping) -> pl.DataFrame:
    spec = study["comparisons"][name]
    members = []
    for member in spec["members"]:
        slot = dict(member, fold=fold)
        frame = pl.read_parquet(root / study["predictions"].format(**slot))
        if spec.get("rule"):
            state = torch.load(
                root / study["checkpoint"].format(**slot), map_location="cpu", weights_only=True
            )
            weights = state["state_dict"]["class_weights"].numpy()
            members.append(dict(slot, frame=frame, class_weights=weights))
        else:
            return frame
    return combine_frames(members, mapping, spec["rule"])
