"""225 independent pixel histories and one hourly-summary weather history."""

import torch
from torch import nn

from forest_disturbance.data.hourly_weather import SNAPSHOT_DIM, summary_dim
from forest_disturbance.models.causal_pixel_spatial import CausalPixelSpatialTransformer


class HourlyWeatherTransformer(CausalPixelSpatialTransformer):
    """Share temporal weights, then fuse weather and pixels in spatial attention."""

    def __init__(
        self,
        num_classes: int,
        *,
        weather_encoder: str = "summaries",
        weather_history_years: int = 1,
        **kwargs,
    ):
        if weather_encoder != "summaries":
            raise ValueError("This model supports the hourly summaries encoder")
        weather_inputs = SNAPSHOT_DIM + summary_dim(weather_history_years)
        super().__init__(num_classes, **kwargs)
        self.weather_encoder = weather_encoder
        self.weather_history_years = weather_history_years
        # Preserve the selected research model's type-vector initialization and
        # the satellite/sampler RNG state. Its first projection had 22 inputs and
        # was replaced by the 149-input projection in a second fork_rng scope.
        with torch.random.fork_rng(devices=[]):
            self.weather_mlp = nn.Sequential(
                nn.Linear(22, self.dim),
                nn.GELU(),
                nn.Linear(self.dim, self.dim),
                nn.LayerNorm(self.dim),
            )
            self.weather_temporal_type = nn.Parameter(torch.empty(self.dim))
            self.weather_spatial_type = nn.Parameter(torch.empty(self.spatial_dim))
            nn.init.normal_(self.weather_temporal_type, std=0.02)
            nn.init.normal_(self.weather_spatial_type, std=0.02)
        with torch.random.fork_rng(devices=[]):
            self.weather_mlp = nn.Sequential(
                nn.Linear(weather_inputs, self.dim),
                nn.GELU(),
                nn.Linear(self.dim, self.dim),
                nn.LayerNorm(self.dim),
            )

    def encode_local_weather(self, batch: dict) -> torch.Tensor:
        return self.weather_mlp(
            torch.cat((batch["hourly_snapshot"], batch["hourly_summaries"]), dim=-1)
        )

    def encode_weather(self, batch: dict, *, requested: bool) -> torch.Tensor:
        values = self.encode_local_weather(batch)
        presence = values.new_zeros(*values.shape[:2], 2)
        time = self.time_mlp(self.time_features(batch, presence)).to(values.dtype)
        values = values + time + self.weather_temporal_type.to(values.dtype)
        return self.encode_temporal(batch, requested=requested, embeddings=values[:, :, None])

    def select_histories(self, batch: dict):
        requested = self.requested_temporal_outputs
        pixels = self.encode_temporal(batch, requested=requested)
        weather = self.encode_weather(batch, requested=requested)
        locations = batch["target_batch_index"]
        indices = (
            batch["temporal_attention"]["target_query_index"]
            if requested
            else batch["target_time_index"]
        )
        return pixels[locations, indices], weather[locations, indices, 0]

    def joint_spatial_tokens(self, pixels: torch.Tensor, weather: torch.Tensor) -> torch.Tensor:
        pixel_tokens = self.spatial_tokens(pixels)
        weather_token = self.spatial_projection(weather)
        weather_token = weather_token + self.weather_spatial_type.to(weather_token.dtype)
        return torch.cat((pixel_tokens, weather_token[:, None]), dim=1)

    def classify_joint(self, pixels: torch.Tensor, weather: torch.Tensor) -> torch.Tensor:
        tokens = self.joint_spatial_tokens(pixels, weather)
        for block in self.spatial_blocks:
            tokens = block(tokens)
        return self.head(tokens[:, 0])

    def forward(self, batch: dict) -> torch.Tensor:
        return self.classify_joint(*self.select_histories(batch))
