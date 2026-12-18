"""Fixed float32 spectral transforms for aligned Sentinel pixel histories."""

import torch
from torch.nn import functional as F

from forest_disturbance.data.constants import S2_BANDS

INDEX_PAIRS = (("B08", "B04"), ("B08", "B11"), ("B03", "B08"), ("B08", "B12"), ("B08", "B05"))


def optical_components(raw: torch.Tensor, scl: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Float32 [...,pixels,12] measurements -> continuous values and boolean quality."""
    clear = (scl == 2) | ((scl >= 4) & (scl <= 7))
    valid = torch.isfinite(raw) & (raw != 0) & clear[..., None]
    reflectance = torch.where(valid, (raw - 1000.0) / 10000.0, 0.0)
    indices, index_valid = [], []
    for first, second in INDEX_PAIRS:
        a, b = S2_BANDS.index(first), S2_BANDS.index(second)
        denominator = reflectance[..., a] + reflectance[..., b]
        usable = valid[..., a] & valid[..., b] & (denominator.abs() > 1e-4)
        safe = torch.where(usable, denominator, 1.0)
        value = ((reflectance[..., a] - reflectance[..., b]) / safe).clamp(-1, 1)
        indices.append(torch.where(usable, value, 0.0))
        index_valid.append(usable)
    return (
        torch.cat((reflectance, torch.stack(indices, -1)), -1),
        torch.cat((valid, torch.stack(index_valid, -1)), -1),
    )


def radar_components(
    raw: torch.Tensor,
    incidence: torch.Tensor,
    direction: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Float32 [...,pixels,2] measurements; metadata is stored once per acquisition."""
    valid = torch.isfinite(raw) & (raw != -32768)
    db = torch.where(valid, raw / 1000.0, 0.0)
    both = valid.all(dim=-1, keepdim=True)
    contrast = torch.where(both, db[..., :1] - db[..., 1:], 0.0)
    angle_valid = torch.isfinite(incidence)
    angle = torch.where(angle_valid, (incidence - 35.0) / 15.0, 0.0)
    direction = F.one_hot(direction.long().clamp(-1, 1) + 1, 3).float()
    metadata = torch.cat((angle[..., None], angle_valid[..., None].float(), direction), -1)
    return torch.cat((db, contrast), -1), torch.cat((valid, both), -1), metadata


def optical_features(item: dict) -> torch.Tensor:
    """Raw [B,T,12,H,W] -> [B,T,H*W,46], preserving the original feature order."""
    raw = item["values"].float().movedim(2, -1).flatten(2, 3)
    scl = item["scl"].long().flatten(2, 3)
    continuous, valid = optical_components(raw, scl)
    return torch.cat((continuous, valid.float(), F.one_hot(scl.clamp(0, 11), 12).float()), -1)


def radar_features(item: dict) -> torch.Tensor:
    """Raw [B,T,2,H,W] -> [B,T,H*W,11], preserving the original feature order."""
    raw = item["values"].float().movedim(2, -1).flatten(2, 3)
    continuous, valid, metadata = radar_components(
        raw,
        item["incidence"].float(),
        item["direction"],
    )
    metadata = metadata[:, :, None].expand(-1, -1, raw.shape[2], -1)
    return torch.cat((continuous, valid.float(), metadata), -1)
