"""Whole histories with original S2 target selection and row-aligned metadata."""

from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from forest_disturbance.data.constants import IGNORE_INDEX
from forest_disturbance.data.dataset import DisforDataset
from forest_disturbance.data.labels import LabelMapping
from forest_disturbance.data.sequence_reader import SequenceReader
from forest_disturbance.data.temporal_attention import (
    TemporalAttentionConfig,
    collate_attention,
)


class SequenceDataset(Dataset):
    def __init__(
        self,
        frames: pl.DataFrame,
        labels: pl.DataFrame,
        mapping: LabelMapping,
        reader: SequenceReader,
        *,
        augment: bool = False,
        hourly_weather_cache: str | Path | None = None,
        days_before: int = 30,
        years_context: int = 1,
        days_context: int = 15,
    ) -> None:
        self.reader = reader
        self.augment = augment
        self.weather_root = None if hourly_weather_cache is None else Path(hourly_weather_cache)
        # Only S2 determines target eligibility, just as in statistical_mlp.yaml.
        baseline = DisforDataset(
            frames,
            labels,
            mapping,
            reader=None,
            sensors=["s2"],
            target_sensors=["s2"],
            days_before=days_before,
            years_context=years_context,
            days_context=days_context,
        )
        self.examples = baseline.examples
        self.sample_ids = sorted(self.examples["sample_id"].unique().to_list())
        self.frames = {
            int(k[0]): v for k, v in frames.partition_by("sample_id", as_dict=True).items()
        }
        self.targets = {
            int(k[0]): v for k, v in self.examples.partition_by("sample_id", as_dict=True).items()
        }
        self.lengths = [len(self.frames[s]) for s in self.sample_ids]
        self._metadata = {}
        labels_array = self.examples["label"].to_numpy()
        self.class_counts = torch.bincount(
            torch.from_numpy(labels_array[labels_array != IGNORE_INDEX].copy()),
            minlength=mapping.num_classes,
        )

    def __len__(self) -> int:
        return len(self.sample_ids)

    def metadata(self, sample_id: int) -> dict:
        if sample_id not in self._metadata:
            self._metadata[sample_id] = self.reader.metadata(sample_id, self.frames[sample_id])
        return self._metadata[sample_id]

    def __getitem__(self, index: int) -> dict:
        sample_id = self.sample_ids[index]
        metadata = self.metadata(sample_id)
        arrays = self.reader.read(sample_id, metadata)
        times = np.unique(np.concatenate([metadata[s]["timestamps"] for s in ("s1", "s2")]))
        inputs = {}
        rotation = int(torch.randint(4, ())) if self.augment else 0
        flip = bool(torch.randint(2, ())) if self.augment else False

        def spatial(value: np.ndarray, dtype: torch.dtype = torch.float32) -> torch.Tensor:
            # CPU rot90/flip do not support the native optical uint16 dtype.
            # Float32 represents every raw uint16 measurement exactly.
            tensor = torch.from_numpy(value.copy()).to(dtype)
            tensor = torch.rot90(tensor, rotation, (-2, -1))
            return tensor.flip(-1) if flip else tensor

        for sensor in ("s1", "s2"):
            item = metadata[sensor]
            inputs[sensor] = {
                "group": torch.from_numpy(np.searchsorted(times, item["timestamps"])),
                "timestamps": torch.from_numpy(item["timestamps"].copy()),
            }
            inputs[sensor]["values"] = spatial(arrays[sensor])
            if sensor == "s1":
                inputs[sensor].update(
                    {key: torch.from_numpy(item[key].copy()) for key in ("incidence", "direction")}
                )
            else:
                inputs[sensor]["scl"] = spatial(arrays["scl"], torch.long)
        rows = self.targets[sample_id]
        s2_groups = dict(
            zip(metadata["s2"]["zarr_ids"].tolist(), inputs["s2"]["group"].tolist(), strict=True)
        )
        example = {
            "location_id": sample_id,
            "inputs": inputs,
            "timestamps": torch.from_numpy(times),
            "target_time_index": torch.tensor([s2_groups[i] for i in rows["zarr_id"]]),
            "target_date": torch.tensor([d.toordinal() for d in rows["date"]]),
            "target_sensor": rows["sensor"].to_list(),
            "target": {
                "label": torch.tensor(rows["label"].to_list(), dtype=torch.long),
                "days_since_event": torch.tensor(rows["days_since_event"].to_list()),
            },
        }
        if self.weather_root is not None:
            with np.load(
                self.weather_root / "queries" / f"{sample_id}.npz", allow_pickle=False
            ) as weather:
                if not np.array_equal(weather["timestamps"], times):
                    raise ValueError(f"Weather timestamps differ from satellite times for {sample_id}")
                for name in ("snapshot", "summaries"):
                    example[f"hourly_{name}"] = torch.from_numpy(weather[name].copy())
        return example


def collate_sequences(
    examples: list[dict],
    temporal_attention: dict | None = None,
) -> dict:
    attention = (
        collate_attention(examples, TemporalAttentionConfig.parse(temporal_attention))
        if temporal_attention is not None
        else None
    )
    inputs = {}
    for sensor in ("s1", "s2"):
        items = [e["inputs"][sensor] for e in examples]
        length = torch.tensor([len(item["group"]) for item in items])
        inputs[sensor] = {
            key: pad_sequence([item[key] for item in items], batch_first=True) for key in items[0]
        }
        inputs[sensor]["mask"] = (
            torch.arange(inputs[sensor]["group"].shape[1])[None] < length[:, None]
        )
    timestamps = pad_sequence([e["timestamps"] for e in examples], batch_first=True)
    if attention is not None:
        length = attention["all"]["bounds"].shape[1]
        timestamps = torch.nn.functional.pad(timestamps, (0, length - timestamps.shape[1]))
    lengths = torch.tensor([len(e["timestamps"]) for e in examples])
    counts = [len(e["target_time_index"]) for e in examples]
    batch = {
        "inputs": inputs,
        "timestamps": timestamps,
        "sequence_mask": torch.arange(timestamps.shape[1])[None] < lengths[:, None],
        "location_id": torch.tensor([e["location_id"] for e in examples]),
        "target_batch_index": torch.repeat_interleave(
            torch.arange(len(examples)), torch.tensor(counts)
        ),
        "target_time_index": torch.cat([e["target_time_index"] for e in examples]),
        "sample_id": torch.cat(
            [
                torch.full((n,), e["location_id"], dtype=torch.long)
                for n, e in zip(counts, examples, strict=True)
            ]
        ),
        "target_date": torch.cat([e["target_date"] for e in examples]),
        "target_sensor": [s for e in examples for s in e["target_sensor"]],
        "target": {
            key: torch.cat([e["target"][key] for e in examples])
            for key in ("label", "days_since_event")
        },
    }
    if attention is not None:
        batch["temporal_attention"] = attention
    for key in ("hourly_snapshot", "hourly_summaries"):
        if key in examples[0]:
            padded = pad_sequence([e[key] for e in examples], batch_first=True)
            shape = (len(examples), timestamps.shape[1] - padded.shape[1], *padded.shape[2:])
            batch[key] = torch.cat((padded, padded.new_zeros(shape)), dim=1)
    return batch
