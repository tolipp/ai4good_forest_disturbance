"""Prepare the baseline's unchanged pixel windows with one gather per batch.

Only fixed measurements, normalization and window boundaries are prepared once.
No model features, statistics, labels or sampling rules are changed. The ordinary
DisforDataset remains the reference and the default implementation.
"""

from datetime import date

import numpy as np
import torch
from lightning.fabric.utilities.apply_func import move_data_to_device
from torch.utils.data import DataLoader, Dataset

from forest_disturbance.data.constants import BANDS
from forest_disturbance.data.dataset import DisforDataset, TimeSeries, _minus_years


def prepared_batch(batch: dict) -> dict:
    """Identity collator for a dataset indexed by a batch of example indices."""
    return batch


def gather_pixel_windows(batch: dict, sources: dict, device: torch.device) -> dict:
    """Gather unchanged native pixel windows from resident fixed measurements.

    The loader sends only target metadata, bounds and CPU-computed window lengths.
    No model outputs or trainable features are cached. Padded dates/values remain
    exactly zero, as in the ordinary collator.
    """
    batch = move_data_to_device(batch, device)
    batch.pop("_pixel_source")
    # Keep strings in a NumPy array through pinning/device transfer so recursive
    # utilities do not visit one identical Python string per target. Restore the
    # original public batch contract only after those expensive traversals.
    if isinstance(batch["target_sensor"], np.ndarray):
        batch["target_sensor"] = batch["target_sensor"].tolist()
    for sensor, windows in batch["inputs"].items():
        values, dates = sources[sensor]
        for series in [windows["recent"], *windows["yearly"]]:
            bounds = series.pop("bounds")
            positions = torch.arange(series.pop("length"), device=device)[None]
            mask = positions < (bounds[:, 1] - bounds[:, 0])[:, None]
            rows = (bounds[:, :1] + positions).masked_fill(~mask, 0)
            series.update(
                values=values[rows].masked_fill(~mask[:, :, None], 0)[:, :, :, None, None],
                dates=dates[rows].masked_fill(~mask, 0),
                mask=mask,
            )
    return batch


class PersistentPixelLoader(DataLoader):
    """Reuse a zero-worker iterator just like a persistent multi-worker loader.

    PyTorch otherwise draws a fresh iterator base seed from the global RNG on
    every pass with zero workers, but only on the first pass with persistent
    workers. That extra draw would change the baseline's weighted sampling in
    later epochs. Reusing/resetting the iterator preserves the original RNG
    consumption without changing the sampler or its generator.
    """

    def __iter__(self):
        if self.num_workers != 0:
            return super().__iter__()
        if self._iterator is None:
            self._iterator = self._get_iterator()
        else:
            self._iterator._reset(self)
        return self._iterator


class PixelWindowDataset(Dataset):
    """The same examples as DisforDataset, supporting vectorized batch indices.

    Use BatchSampler as DataLoader's sampler with batch_size=None. Thus the
    sampler still selects the same examples in the same order and groups of B;
    this dataset prepares each whole batch without per-example Python work.
    Integer indexing retains the ordinary dataset's public example contract.
    """

    def __init__(
        self, reference: DisforDataset, *, deferred_gather: bool = False, source_name: str = ""
    ) -> None:
        self.examples = reference.examples
        self.deferred_gather = deferred_gather
        self.source_name = source_name
        self.sensors = list(reference.sensors)
        self.years_context = reference.years_context
        self.sample_ids = self.examples["sample_id"].to_numpy().astype(np.int64)
        self.target_dates = np.fromiter(
            (d.toordinal() for d in self.examples["date"].to_list()), dtype=np.int64
        )
        self.target_sensors = self.examples["sensor"].to_numpy()
        self.labels = self.examples["label"].to_numpy().astype(np.int64)
        self.ages = self.examples["days_since_event"].to_numpy().astype(np.float32)
        self.values: dict[str, np.ndarray] = {}
        self.dates: dict[str, np.ndarray] = {}
        self.bounds: dict[str, np.ndarray] = {}
        # Date arithmetic is performed once per distinct day, including the
        # reference's exact Feb-29 rule (even when subtracting four years).
        days, day_index = np.unique(self.target_dates, return_inverse=True)
        windows = [(self.target_dates - reference.days_before, self.target_dates)]
        for year in range(1, self.years_context + 1):
            centres = np.array(
                [_minus_years(date.fromordinal(int(day)), year).toordinal() for day in days],
                dtype=np.int64,
            )[day_index]
            windows.append((centres - reference.days_context, centres + reference.days_context))

        # The reference sorts examples by sample_id/date/sensor/zarr_id. Retain
        # that ordering and duplicate dates/acquisitions without any grouping.
        samples, starts, counts = np.unique(self.sample_ids, return_index=True, return_counts=True)
        for sensor in self.sensors:
            bounds = np.zeros((len(self), len(windows), 2), dtype=np.int64)
            all_values, all_dates = [], []
            offset = 0
            for sample, start, count in zip(samples, starts, counts, strict=True):
                timeline = reference.timelines.get((int(sample), sensor))
                if timeline is None:
                    continue
                ordinals, ids = timeline
                values = reference.reader.read(int(sample), sensor, ids.tolist())
                if sensor in reference.normalization:
                    mean, std = reference.normalization[sensor]
                    values.sub_(mean).div_(std)
                all_values.append(values[:, :, 0, 0].numpy())
                all_dates.append(ordinals)
                for index, (lower, upper) in enumerate(windows):
                    span = slice(start, start + count)
                    bounds[span, index, 0] = offset + ordinals.searchsorted(
                        lower[span], side="left"
                    )
                    bounds[span, index, 1] = offset + ordinals.searchsorted(
                        upper[span], side="right"
                    )
                offset += len(ordinals)
            self.bounds[sensor] = bounds
            self.values[sensor] = (
                np.concatenate(all_values)
                if all_values
                else np.empty((0, len(BANDS[sensor])), dtype=np.float32)
            )
            self.dates[sensor] = (
                np.concatenate(all_dates) if all_dates else np.empty(0, dtype=np.int64)
            )

    def __len__(self) -> int:
        return self.examples.height

    def __getitem__(self, index: int | list[int]) -> dict:
        if isinstance(index, (int, np.integer)):
            batch = self.batch([int(index)])
            target = self.examples.row(int(index), named=True)

            def unpack(series: dict) -> TimeSeries:
                mask = series["mask"][0]
                return TimeSeries(
                    [date.fromordinal(day) for day in series["dates"][0, mask].tolist()],
                    series["values"][0, mask],
                )

            return {
                "sample_id": int(batch["sample_id"][0]),
                "target_date": date.fromordinal(int(batch["target_date"][0])),
                "target_sensor": batch["target_sensor"][0],
                "inputs": {
                    sensor: {
                        "recent": unpack(windows["recent"]),
                        "yearly": [unpack(year) for year in windows["yearly"]],
                    }
                    for sensor, windows in batch["inputs"].items()
                },
                "target": {
                    "label": int(target["label"]),
                    "days_since_event": float(target["days_since_event"]),
                },
            }
        return self.batch(index, deferred=self.deferred_gather)

    def batch(self, indices: list[int] | np.ndarray, *, deferred: bool = False) -> dict:
        indices = np.asarray(indices, dtype=np.int64)
        inputs = {}
        for sensor in self.sensors:
            bounds = self.bounds[sensor][indices]
            series = []
            for index in range(self.years_context + 1):
                window = bounds[:, index]
                series.append(
                    {
                        "bounds": torch.from_numpy(window.copy()),
                        "length": int((window[:, 1] - window[:, 0]).max()),
                    }
                    if deferred
                    else self._gather(sensor, window)
                )
            inputs[sensor] = {"recent": series[0], "yearly": series[1:]}
        return {
            **({"_pixel_source": self.source_name} if deferred else {}),
            "sample_id": torch.from_numpy(self.sample_ids[indices]),
            "target_date": torch.from_numpy(self.target_dates[indices]),
            "target_sensor": (
                self.target_sensors[indices] if deferred else self.target_sensors[indices].tolist()
            ),
            "inputs": inputs,
            "target": {
                "label": torch.from_numpy(self.labels[indices]),
                "days_since_event": torch.from_numpy(self.ages[indices]),
            },
        }

    def _gather(self, sensor: str, bounds: np.ndarray) -> dict:
        lengths = bounds[:, 1] - bounds[:, 0]
        positions = np.arange(int(lengths.max()), dtype=np.int64)[None, :]
        mask = positions < lengths[:, None]
        rows = np.where(mask, bounds[:, :1] + positions, 0)
        values = self.values[sensor][rows]
        dates = self.dates[sensor][rows]
        values[~mask] = 0
        dates[~mask] = 0
        return {
            "values": torch.from_numpy(values[:, :, :, None, None]),
            "dates": torch.from_numpy(dates),
            "mask": torch.from_numpy(mask),
        }

    def sampling_weights(self, alpha: float) -> torch.Tensor:
        # Exactly the reference calculation, including ignored labels.
        return DisforDataset.sampling_weights(self, alpha)
