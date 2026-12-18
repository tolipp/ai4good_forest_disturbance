"""Bounded CUDA graph replay of the unchanged statistical MLP's training kernels."""

import torch
from torch import nn


class _TensorInputs(nn.Module):
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, recent_values, recent_mask, yearly_values, yearly_mask):
        # Dates are unused by StatisticalMLP; mask placeholders avoid capturing
        # irrelevant metadata transfers while preserving the ordinary forward.
        return self.model(
            {
                "inputs": {
                    "s2": {
                        "recent": {
                            "values": recent_values,
                            "mask": recent_mask,
                            "dates": recent_mask,
                        },
                        "yearly": [
                            {"values": yearly_values, "mask": yearly_mask, "dates": yearly_mask}
                        ],
                    }
                },
            }
        )


class GraphedStatisticalForward:
    """Replay the statistical MLP training kernels for previously seen input shapes.

    Keep this plain Python object outside the registered module tree. Checkpoints
    retain the original parameter names, and validation calls the original model.
    New shapes beyond the bounded cache use eager execution.
    """

    def __init__(self, model: nn.Module, max_shapes: int = 8):
        self.model, self.max_shapes = model, max_shapes
        self.graphs = {}

    def __call__(self, batch: dict) -> torch.Tensor:
        sensor = batch["inputs"]["s2"]
        if not self.model.training or len(sensor["yearly"]) != 1:
            return self.model(batch)
        recent, yearly = sensor["recent"], sensor["yearly"][0]
        args = (recent["values"], recent["mask"], yearly["values"], yearly["mask"])
        if args[0].device.type != "cuda":
            return self.model(batch)
        key = tuple((tuple(t.shape), t.dtype, str(t.device)) for t in args)
        key += (torch.is_autocast_enabled("cuda"), torch.get_autocast_dtype("cuda"))
        with torch.autocast(
            "cuda",
            enabled=torch.is_autocast_enabled("cuda"),
            dtype=torch.get_autocast_dtype("cuda"),
            cache_enabled=False,
        ):
            if key not in self.graphs:
                if len(self.graphs) >= self.max_shapes:
                    return self.model(batch)
                self.graphs[key] = torch.cuda.make_graphed_callables(
                    _TensorInputs(self.model), args, allow_unused_input=True
                )
            return self.graphs[key](*args)
