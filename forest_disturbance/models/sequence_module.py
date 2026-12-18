"""Training-only class balancing and scheduling; validation is inherited unchanged."""

import math

import torch

from forest_disturbance.data.constants import IGNORE_INDEX
from forest_disturbance.models.evaluation_module import EvaluationBackendModule


def compile_sequence_forward(
    model: torch.nn.Module, options: dict | None = None, recompile_limit: int | None = None
) -> None:
    """Keep unused Python target metadata outside Dynamo's guarded input tree."""
    compile_policy = {}
    if recompile_limit is not None:
        compile_policy["recompile_limit"] = recompile_limit
    compiled = torch.compile(model.forward, dynamic=True, options=options)
    keys = (
        "inputs",
        "timestamps",
        "sequence_mask",
        "target_batch_index",
        "target_time_index",
        "temporal_attention",
        "hourly_snapshot",
        "hourly_summaries",
    )

    def predict(batch: dict) -> torch.Tensor:
        with torch._dynamo.config.patch(compile_policy):
            return compiled({key: batch[key] for key in keys if key in batch})

    model.forward = predict


def balanced_recent_loss(
    logits: torch.Tensor,
    target: dict,
    base_loss: torch.nn.Module,
    class_weights: torch.Tensor,
) -> torch.Tensor:
    """Reweight the existing loss without reimplementing its recency semantics."""
    labels = target["label"]
    numerator = logits.sum() * 0.0
    denominator = logits.new_zeros((), dtype=torch.float32)
    for class_id in range(logits.shape[1]):
        selected = labels == class_id
        # The original loss also handles empty selections; empty class means have zero weight.
        part = {key: value[selected] for key, value in target.items()}
        weight = class_weights[class_id] * selected.sum()
        numerator = numerator + weight * base_loss(logits[selected], part)
        denominator = denominator + weight
    return numerator / denominator.clamp_min(1e-12)


class SequenceDisturbanceModule(EvaluationBackendModule):
    def __init__(
        self,
        *args,
        class_balance_alpha: float = 0.5,
        warmup_fraction: float = 0.05,
        min_lr: float = 3e-5,
        compile_model: bool = False,
        compile_options: dict | None = None,
        compile_recompile_limit: int | None = None,
        gpu_allocator_limit_gib: float | None = None,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.class_balance_alpha = class_balance_alpha
        self.warmup_fraction, self.min_lr = warmup_fraction, min_lr
        self.gpu_allocator_limit_gib = gpu_allocator_limit_gib
        self.register_buffer("class_weights", torch.ones(self.mapping.num_classes))
        if compile_model:
            compile_sequence_forward(self.model, compile_options, compile_recompile_limit)

    def set_class_counts(self, counts: torch.Tensor) -> None:
        weights = counts.to(self.class_weights).clamp_min(1).pow(-self.class_balance_alpha)
        self.class_weights.copy_(weights / weights.mean())

    def initialize_training_weights(self, dataset) -> torch.Tensor:
        """Compute class weights from the training targets."""
        counts = dataset if isinstance(dataset, torch.Tensor) else dataset.class_counts
        self.set_class_counts(counts)
        return counts

    def training_loss(self, logits: torch.Tensor, target: dict) -> torch.Tensor:
        return balanced_recent_loss(logits, target, self.loss, self.class_weights)

    def on_fit_start(self) -> None:
        if self.gpu_allocator_limit_gib is not None and next(self.parameters()).is_cuda:
            total = torch.cuda.get_device_properties(self.device).total_memory
            torch.cuda.set_per_process_memory_fraction(
                min(1.0, self.gpu_allocator_limit_gib * 2**30 / total), self.device
            )
        self.initialize_training_weights(self.trainer.datamodule.train_set)

    def training_step(self, batch: dict, batch_idx: int) -> torch.Tensor:
        logits = self(batch)
        loss = self.training_loss(logits, batch["target"])
        self.log(
            "train/loss",
            loss,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            batch_size=max(1, int((batch["target"]["label"] != IGNORE_INDEX).sum())),
        )
        return loss

    def configure_optimizers(self) -> dict:
        return self.make_optimizers(int(self.trainer.estimated_stepping_batches))

    def make_optimizers(self, total_steps: int) -> dict:
        """AdamW with learning-rate warm-up followed by cosine decay."""
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        total = max(1, total_steps)
        warmup = max(1, math.ceil(total * self.warmup_fraction))

        def multiplier(step):
            if step < warmup:
                return (step + 1) / warmup
            progress = min(1.0, (step - warmup) / max(1, total - warmup - 1))
            floor = self.min_lr / self.lr
            return floor + (1 - floor) * (1 + math.cos(math.pi * progress)) / 2

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
        }
