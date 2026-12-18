"""Opt-in pixel batching; the original datamodule defines examples and sampling."""

import torch
from torch.utils.data import BatchSampler, DataLoader, RandomSampler, SequentialSampler

from forest_disturbance.data.datamodule import DisforDataModule
from forest_disturbance.data.pixel_windows import (
    PersistentPixelLoader,
    PixelWindowDataset,
    gather_pixel_windows,
    prepared_batch,
)


class FastPixelDataModule(DisforDataModule):
    """Prepare identical windows on CPU or gather them from resident device data.

    Only centre-pixel caches are supported. Device gathering uses zero workers;
    fixed measurements are transferred once per split and released at teardown.
    """

    def __init__(
        self,
        *,
        batch_preparation: str = "device_pixel",
        val_batch_size: int | None = None,
        persistent_iterator: bool = True,
        num_workers: int = 0,
        **kwargs,
    ) -> None:
        super().__init__(num_workers=num_workers, **kwargs)
        self.batch_preparation = batch_preparation
        self.val_batch_size = val_batch_size
        self.persistent_iterator = persistent_iterator
        self._pixel_sources: dict = {}

    def setup(self, stage: str | None = None) -> None:
        if self.train_set is not None:
            return
        super().setup(stage)
        for split in ("train", "val"):
            name = f"{split}_set"
            setattr(
                self,
                name,
                PixelWindowDataset(
                    getattr(self, name),
                    deferred_gather=self.batch_preparation == "device_pixel",
                    source_name=split,
                ),
            )

    # train_dataloader is inherited, including its exact weighted sampler.
    def val_dataloader(self) -> DataLoader:
        return self._loader(self.val_set, batch_size=self.val_batch_size, shuffle=False)

    def transfer_batch_to_device(self, batch: dict, device, dataloader_idx: int) -> dict:
        if "_pixel_source" not in batch:
            return super().transfer_batch_to_device(batch, device, dataloader_idx)
        source = batch["_pixel_source"]
        key = (str(device), source)
        if key not in self._pixel_sources:
            dataset = self.train_set if source == "train" else self.val_set
            self._pixel_sources[key] = {
                sensor: (
                    torch.from_numpy(dataset.values[sensor]).to(device),
                    torch.from_numpy(dataset.dates[sensor]).to(device),
                )
                for sensor in dataset.sensors
            }
        return gather_pixel_windows(batch, self._pixel_sources[key], device)

    def teardown(self, stage: str | None = None) -> None:
        self._pixel_sources.clear()

    def _loader(
        self, dataset: PixelWindowDataset, *, batch_size: int | None = None, **kwargs
    ) -> DataLoader:
        shuffle = kwargs.pop("shuffle", False)
        sampler = kwargs.pop("sampler", None)
        if sampler is None:
            sampler = RandomSampler(dataset) if shuffle else SequentialSampler(dataset)
        sampler = BatchSampler(
            sampler,
            batch_size=self.batch_size if batch_size is None else batch_size,
            drop_last=False,
        )
        workers = self.num_workers
        loader = PersistentPixelLoader if self.persistent_iterator else DataLoader
        return loader(
            dataset,
            batch_size=None,
            sampler=sampler,
            collate_fn=prepared_batch,
            num_workers=workers,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=workers > 0,
            prefetch_factor=2 if workers > 0 else None,
            multiprocessing_context="spawn" if workers > 0 else None,
            **kwargs,
        )
