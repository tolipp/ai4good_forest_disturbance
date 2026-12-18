"""Length-bucketed whole-location loaders with the original target population."""

import math
from collections.abc import Iterator
from functools import partial

import polars as pl
import torch
from torch.utils.data import DataLoader, Sampler

from forest_disturbance.data.datamodule import DisforDataModule
from forest_disturbance.data.labels import load_labels
from forest_disturbance.data.sequence import SequenceDataset, collate_sequences
from forest_disturbance.data.sequence_reader import SequenceReader


def configure_sequence_worker(worker_id: int, threads: int) -> None:
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)


class LengthBucketSampler(Sampler[list[int]]):
    def __init__(self, lengths: list[int], batch_size: int, shuffle: bool) -> None:
        self.lengths, self.batch_size, self.shuffle = lengths, batch_size, shuffle

    def __len__(self) -> int:
        return math.ceil(len(self.lengths) / self.batch_size)

    def __iter__(self) -> Iterator[list[int]]:
        order = (
            torch.randperm(len(self.lengths)).tolist()
            if self.shuffle
            else list(range(len(self.lengths)))
        )
        batches = []
        bucket_size = self.batch_size * 32
        for start in range(0, len(order), bucket_size):
            bucket = sorted(order[start : start + bucket_size], key=self.lengths.__getitem__)
            batches.extend(
                bucket[i : i + self.batch_size] for i in range(0, len(bucket), self.batch_size)
            )
        if self.shuffle:
            batches = [batches[i] for i in torch.randperm(len(batches)).tolist()]
        yield from batches


class SequenceDataModule(DisforDataModule):
    def __init__(
        self,
        *,
        cache_dir=None,
        hourly_weather_cache=None,
        augment: bool = True,
        temporal_attention: dict | None = None,
        worker_threads: int = 2,
        prefetch_factor: int = 1,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.cache_dir, self.augment = cache_dir, augment
        self.hourly_weather_cache = hourly_weather_cache
        self.temporal_attention = temporal_attention
        self.worker_threads, self.prefetch_factor = worker_threads, prefetch_factor

    def setup(self, stage: str | None = None) -> None:
        if self.train_set is not None:
            return
        self.labels = load_labels(self.root / "labels.parquet")
        self.frames = pl.read_parquet(self.root / "zarr_frames.parquet")
        splits = self.select_splits(pl.read_parquet(self.root / "splits.parquet"))
        reader = SequenceReader(self.root, self.image_size, self.cache_dir, sensors=self.sensors)
        datasets = {}
        for split in ("train", "val"):
            ids = splits.filter(pl.col("split") == split).select("sample_id")
            datasets[split] = SequenceDataset(
                self.frames.join(ids, on="sample_id"),
                self.labels,
                self.mapping,
                reader,
                augment=self.augment and split == "train",
                hourly_weather_cache=self.hourly_weather_cache,
                **self.windows,
            )
        # All variants retain the original frame counts for identical location batching.
        self.train_set, self.val_set = datasets["train"], datasets["val"]
        if self.training_folds is None:
            assignment = f"outer fold {self.fold}"
        else:
            assignment = (
                f"nested training={list(self.training_folds)} validation={self.validation_fold} "
                f"excluded={list(self.excluded_folds or [])}"
            )
        print(
            f"{assignment}: {len(self.train_set)} train / {len(self.val_set)} val locations; "
            f"{self.train_set.examples.height} / {self.val_set.examples.height} target rows"
        )

    def train_dataloader(self) -> DataLoader:
        return self._sequence_loader(self.train_set, shuffle=True)

    def val_dataloader(self) -> DataLoader:
        return self._sequence_loader(self.val_set, shuffle=False)

    def _sequence_loader(self, dataset: SequenceDataset, shuffle: bool) -> DataLoader:
        workers = self.num_workers
        return DataLoader(
            dataset,
            batch_sampler=LengthBucketSampler(dataset.lengths, self.batch_size, shuffle),
            num_workers=workers,
            collate_fn=partial(
                collate_sequences,
                temporal_attention=self.temporal_attention,
            ),
            worker_init_fn=partial(configure_sequence_worker, threads=self.worker_threads)
            if workers > 0
            else None,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=workers > 0,
            prefetch_factor=self.prefetch_factor if workers > 0 else None,
            multiprocessing_context="spawn" if workers > 0 else None,
        )
