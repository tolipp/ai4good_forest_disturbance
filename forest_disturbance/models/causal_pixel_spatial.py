"""Independent causal pixel histories followed by per-timestamp spatial attention.

All 225 pixel histories contribute to the center prediction.
Labels and event ages never enter model inputs.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from forest_disturbance.data.spectral_features import optical_features, radar_features
from forest_disturbance.data.temporal_attention import TemporalAttentionConfig
from forest_disturbance.models.temporal_attention import (
    make_block_mask,
    temporal_attention,
)

MICROSECONDS_PER_DAY = 86_400_000_000


class AttentionBlock(nn.Module):
    def __init__(self, dim: int, heads: int, ff_dim: int, dropout: float, causal: bool):
        super().__init__()
        self.heads, self.head_dim, self.causal = heads, dim // heads, causal
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.qkv, self.projection = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, ff_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(ff_dim, dim)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        metadata: dict | None = None,
        pixels: int = 1,
        block_size: int = 32,
        query_indices: torch.Tensor | None = None,
        block_mask=None,
    ) -> torch.Tensor:
        batch, length, dim = x.shape
        normalized = self.norm1(x)
        if query_indices is None:
            qkv = self.qkv(normalized).reshape(batch, length, 3, self.heads, self.head_dim)
            q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        else:
            gather = query_indices.repeat_interleave(pixels, 0)[..., None].expand(-1, -1, dim)
            q_input = normalized.gather(1, gather)
            x = x.gather(1, gather)
            q = F.linear(q_input, self.qkv.weight[:dim], self.qkv.bias[:dim])
            q = q.reshape(batch, -1, self.heads, self.head_dim).transpose(1, 2)
            kv = F.linear(normalized, self.qkv.weight[dim:], self.qkv.bias[dim:])
            kv = kv.reshape(batch, length, 2, self.heads, self.head_dim)
            k, v = kv.permute(2, 0, 3, 1, 4).unbind(0)
        if metadata is None:
            attended = F.scaled_dot_product_attention(q, k, v, is_causal=self.causal, dropout_p=0.0)
        else:
            attended = temporal_attention(q, k, v, metadata, pixels, block_size, block_mask)
        attended = attended.transpose(1, 2).reshape(batch, x.shape[1], dim)
        x = x + self.dropout(self.projection(attended))
        return x + self.dropout(self.ff(self.norm2(x)))


class CausalPixelSpatialTransformer(nn.Module):
    def __init__(
        self,
        num_classes: int,
        dim: int = 128,
        heads: int = 4,
        ff_dim: int = 256,
        temporal_layers: int = 2,
        spatial_layers: int = 2,
        dropout: float = 0.1,
        image_size: int = 15,
        temporal_attention: dict | None = None,
        requested_temporal_outputs: bool = False,
        spatial_dim: int | None = None,
        spatial_heads: int | None = None,
        spatial_ff_dim: int | None = None,
    ) -> None:
        super().__init__()
        self.dim, self.image_size = dim, image_size
        self.streams = image_size**2
        self.attention_config = TemporalAttentionConfig.parse(temporal_attention)
        self.requested_temporal_outputs = requested_temporal_outputs
        spatial_dim = dim if spatial_dim is None else spatial_dim
        spatial_heads = heads if spatial_heads is None else spatial_heads
        spatial_ff_dim = ff_dim if spatial_ff_dim is None else spatial_ff_dim
        self.spatial_dim = spatial_dim
        self.num_classes = num_classes
        self.sensor_mlps = nn.ModuleDict(
            {
                sensor: nn.Sequential(
                    nn.Linear(size, dim), nn.GELU(), nn.Linear(dim, dim), nn.LayerNorm(dim)
                )
                for sensor, size in (("s1", 11), ("s2", 46))
            }
        )
        self.sensor_embedding = nn.Parameter(torch.zeros(2, dim))
        self.presence_projection = nn.Linear(2, dim, bias=False)
        periods = torch.logspace(math.log10(2), math.log10(4096), 16)
        self.register_buffer("time_periods", periods)
        # 32 Fourier features, annual sin/cos, log gaps: all / last S1 / last S2.
        self.time_mlp = nn.Sequential(nn.Linear(37, dim), nn.GELU(), nn.Linear(dim, dim))
        self.temporal_blocks = nn.ModuleList(
            [AttentionBlock(dim, heads, ff_dim, dropout, True) for _ in range(temporal_layers)]
        )
        self.temporal_norm = nn.LayerNorm(dim)
        self.spatial_blocks = nn.ModuleList(
            [
                AttentionBlock(spatial_dim, spatial_heads, spatial_ff_dim, dropout, False)
                for _ in range(spatial_layers)
            ]
        )
        self.spatial_projection = (
            nn.Identity() if spatial_dim == dim else nn.Linear(dim, spatial_dim)
        )
        self.position_mlp = nn.Sequential(
            nn.Linear(2, spatial_dim),
            nn.GELU(),
            nn.Linear(spatial_dim, spatial_dim),
        )
        self.token_type = nn.Parameter(torch.zeros(2, spatial_dim))
        # The classifier reads token zero. Keep the centre once, followed
        # by every other pixel in raster order; no averaging or new weights.
        centre = image_size**2 // 2
        order = torch.cat(
            (
                torch.tensor([centre]),
                torch.arange(centre),
                torch.arange(centre + 1, image_size**2),
            )
        )
        self.register_buffer("spatial_pixel_order", order, persistent=False)
        coordinates = torch.arange(image_size).float() - image_size // 2
        yy, xx = torch.meshgrid(coordinates, coordinates, indexing="ij")
        positions = torch.stack((xx, yy), -1).flatten(0, 1)[order]
        positions = positions / max(image_size // 2, 1)
        self.register_buffer("spatial_positions", positions)
        self.head = nn.Sequential(nn.LayerNorm(spatial_dim), nn.Linear(spatial_dim, num_classes))
        nn.init.normal_(self.sensor_embedding, std=0.02)
        nn.init.normal_(self.token_type, std=0.02)

    def embed_observations(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """Place each observation at its own timestamp; padding contributes nothing."""
        batch_size, length = batch["timestamps"].shape
        pixels = self.streams
        total = None
        presence = batch["timestamps"].new_zeros((batch_size, length, 2), dtype=torch.float32)
        for sensor_index, sensor in enumerate(("s1", "s2")):
            item = batch["inputs"][sensor]
            features = radar_features(item) if sensor == "s1" else optical_features(item)
            embeddings = self.sensor_mlps[sensor](features)
            embeddings = embeddings + self.sensor_embedding[sensor_index].to(embeddings.dtype)
            if total is None:
                total = embeddings.new_zeros(batch_size, length, pixels, self.dim)
            mask = item["mask"].to(embeddings.dtype)
            indices = item["group"][:, :, None, None].expand(-1, -1, pixels, self.dim)
            total = total.scatter_add(1, indices, embeddings * mask[:, :, None, None])
            presence[:, :, sensor_index].scatter_add_(1, item["group"], item["mask"].float())
        # Actual observations have unique timestamps. The scatter only adds zeros
        # from padded sensor rows, whose placeholder index is zero.
        embeddings = total + self.presence_projection(presence).to(total.dtype)[:, :, None]
        return embeddings, presence

    def time_features(self, batch: dict, presence: torch.Tensor) -> torch.Tensor:
        # Convert relative int64 microseconds to days before casting, keeping sub-day precision.
        days = (batch["timestamps"].double() / MICROSECONDS_PER_DAY).float()
        phase = 2 * math.pi * days[..., None] / self.time_periods
        annual = 2 * math.pi * days / 365.2425
        gap = F.pad((days[:, 1:] - days[:, :-1]).clamp_min(0), (1, 0))
        gaps = [gap]
        for sensor in range(2):
            observed = torch.where(presence[:, :, sensor] > 0, days, -1e6)
            previous = F.pad(observed.cummax(dim=1).values[:, :-1], (1, 0), value=-1e6)
            # Zero denotes no preceding observation; presence still identifies current sensors.
            gaps.append(torch.where(previous > -1e5, (days - previous).clamp_min(0), 0.0))
        return torch.cat(
            (
                phase.sin(),
                phase.cos(),
                annual.sin()[..., None],
                annual.cos()[..., None],
                torch.log1p(torch.stack(gaps, -1)) / math.log(4097),
            ),
            -1,
        )

    def _embed_with_time(self, batch: dict) -> torch.Tensor:
        x, presence = self.embed_observations(batch)
        x = x + self.time_mlp(self.time_features(batch, presence)).to(x.dtype)[:, :, None]
        return x

    def encode_temporal(
        self, batch: dict, requested: bool = False, embeddings: torch.Tensor | None = None
    ) -> torch.Tensor:
        """[B,T,P,D]; every pixel is an independent sequence with shared weights."""
        x = embeddings if embeddings is not None else self._embed_with_time(batch)
        b, t, p, d = x.shape
        x = x.permute(0, 2, 1, 3).reshape(b * p, t, d)
        sparse = self.attention_config.mode == "seasonal_sparse"
        metadata = batch.get("temporal_attention")
        masks = {}
        if x.is_cuda and (sparse or requested):
            names = ("all", "requested") if requested else ("all",)
            masks = {
                name: make_block_mask(metadata[name], p, t, self.attention_config.block_size)
                for name in names
            }
        for i, block in enumerate(self.temporal_blocks):
            final = requested and i == len(self.temporal_blocks) - 1
            name = "requested" if final else "all"
            args = (
                metadata[name] if sparse or final else None,
                p,
                self.attention_config.block_size,
                metadata[name]["query_indices"] if final else None,
                masks.get(name),
            )
            x = block(x, *args)
        return self.temporal_norm(x).reshape(b, p, -1, d).permute(0, 2, 1, 3)

    def spatial_tokens(self, histories: torch.Tensor) -> torch.Tensor:
        """Keep the center first, followed by the other pixels in raster order."""
        tokens = self.spatial_projection(histories.index_select(1, self.spatial_pixel_order))
        types = torch.cat(
            (self.token_type[:1], self.token_type[1:].expand(tokens.shape[1] - 1, -1))
        )
        return (
            tokens
            + self.position_mlp(self.spatial_positions).to(tokens.dtype)
            + types.to(tokens.dtype)
        )

    def classify_spatial(self, histories: torch.Tensor) -> torch.Tensor:
        x = self.spatial_tokens(histories)
        for block in self.spatial_blocks:
            x = block(x)
        return self.head(x[:, 0])

    def forward(self, batch: dict) -> torch.Tensor:
        """Return [N,classes], preserving requested target order and duplicates."""
        histories = self.encode_temporal(batch, requested=self.requested_temporal_outputs)
        indices = (
            batch["temporal_attention"]["target_query_index"]
            if self.requested_temporal_outputs
            else batch["target_time_index"]
        )
        selected = histories[batch["target_batch_index"], indices]
        return self.classify_spatial(selected)
