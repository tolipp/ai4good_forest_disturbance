"""Opt-in training execution and schedule for the larger-batch statistical baseline.

Validation hooks remain inherited; metric dispatch uses the equivalent backend.
The default baseline keeps its original training implementation and optimizer settings.
"""

import math

import torch
from torch.nn import functional as F

from forest_disturbance.data.constants import IGNORE_INDEX
from forest_disturbance.models.baseline_graph import GraphedStatisticalForward
from forest_disturbance.models.evaluation_module import EvaluationBackendModule
from forest_disturbance.models.loss import RecentDisturbanceLoss


def training_recency_loss(
    loss: RecentDisturbanceLoss,
    logits: torch.Tensor,
    target: dict,
    valid_indices: torch.Tensor | None = None,
) -> torch.Tensor:
    """The same per-row objective without CUDA-to-host tests or dynamic indexing.

    Valid row indices are prepared from CPU target metadata before transfer. Keep
    the original mean reduction, including its BF16 backward rounding; replacing
    it with sum/count can change small gradients enough to alter Adam updates.
    """
    label, age = target["label"], target["days_since_event"]
    if valid_indices is None:
        valid_indices = (label != IGNORE_INDEX).nonzero(as_tuple=False).flatten()
    if valid_indices.numel() == 0:
        return logits.sum() * 0.0
    ce_true = F.cross_entropy(logits, label, ignore_index=IGNORE_INDEX, reduction="none")
    ce_none = F.cross_entropy(
        logits, torch.full_like(label, loss.no_disturbance_id), reduction="none"
    )
    forget = loss.forget_factor(age)
    values = (1.0 - forget) * ce_true + forget * torch.minimum(ce_true, ce_none)
    values = torch.where(loss.hard_forget_mask(age), ce_none, values)
    return values.index_select(0, valid_indices).mean()


def warmup_cosine_factor(
    step: int, *, total_steps: int, warmup_steps: int, min_ratio: float
) -> float:
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = min(1.0, max(0.0, (step - warmup_steps) / max(1, total_steps - warmup_steps - 1)))
    return min_ratio + (1 - min_ratio) * (1 + math.cos(math.pi * progress)) / 2


class ScaledBaselineModule(EvaluationBackendModule):
    def __init__(
        self,
        *args,
        baseline_optimization: bool = True,
        fused_optimizer: bool = True,
        warmup_fraction: float = 0.05,
        min_lr_ratio: float = 0.1,
        cuda_graph_model: bool = False,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.fused_optimizer = fused_optimizer
        self.warmup_fraction = warmup_fraction
        self.min_lr_ratio = min_lr_ratio
        self._training_graph = GraphedStatisticalForward(self.model) if cuda_graph_model else None

    def on_before_batch_transfer(self, batch: dict, dataloader_idx: int) -> dict:
        if self.training:
            labels = batch["target"]["label"]
            batch = dict(batch)
            batch["_training_valid_indices"] = (labels != IGNORE_INDEX).nonzero().flatten()
        return batch

    def training_step(self, batch: dict, batch_idx: int) -> torch.Tensor:
        logits = self._training_graph(batch) if self._training_graph is not None else self(batch)
        objective = training_recency_loss(
            self.loss, logits, batch["target"], batch["_training_valid_indices"]
        )
        self.log(
            "train/loss",
            objective,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            batch_size=len(batch["sample_id"]),
        )
        return objective

    def configure_optimizers(self) -> dict:
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,
            fused=self.fused_optimizer,
        )
        total = int(self.trainer.estimated_stepping_batches)
        warmup = min(total - 1, math.ceil(self.warmup_fraction * total))
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lambda step: warmup_cosine_factor(
                step, total_steps=total, warmup_steps=warmup, min_ratio=self.min_lr_ratio
            ),
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
        }

    def configure_gradient_clipping(
        self, optimizer, gradient_clip_val=None, gradient_clip_algorithm=None
    ) -> None:
        # Lightning 2.6 rejects every fused optimizer in its AMP clip hook, even
        # BF16 (which has no GradScaler). Clip the already-unscaled BF16 gradients
        # directly, just as in the matched learning-rate pilots.
        if self.fused_optimizer and gradient_clip_val is not None and gradient_clip_val > 0:
            parameters = [p for group in optimizer.param_groups for p in group["params"]]
            if gradient_clip_algorithm == "value":
                torch.nn.utils.clip_grad_value_(parameters, gradient_clip_val)
            else:
                torch.nn.utils.clip_grad_norm_(parameters, gradient_clip_val)
            return
        super().configure_gradient_clipping(optimizer, gradient_clip_val, gradient_clip_algorithm)
