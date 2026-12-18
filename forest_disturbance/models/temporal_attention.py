"""Sparse temporal attention with GPU kernels and a dense CPU implementation."""

from functools import lru_cache

import torch
from torch.nn import functional as F
from torch.nn.attention.flex_attention import BlockMask, flex_attention


@lru_cache(maxsize=2)
def compiled_flex(block_size: int):
    # Scoped max-autotune includes 32x32 backward candidates on PyTorch 2.11.
    # Disable CUDA graphs to avoid retaining a memory pool for every ragged shape.
    return torch.compile(
        flex_attention, dynamic=True, fullgraph=True, mode="max-autotune-no-cudagraphs"
    )


def make_block_mask(metadata: dict, pixels: int, key_length: int, block_size: int) -> BlockMask:
    bounds = metadata["bounds"]
    query_length, windows = bounds.shape[1:3]

    def allowed(b, h, q, k):
        row = bounds[b // pixels, q.clamp(max=query_length - 1)]
        valid = (k >= row[0, 0]) & (k < row[0, 1])
        for window in range(1, windows):
            valid = valid | ((k >= row[window, 0]) & (k < row[window, 1]))
        return valid & (q < query_length) & (k < key_length)

    def broadcast(name):
        # Construct the pattern once per location, not once per pixel/head.
        return metadata[name].repeat_interleave(pixels, dim=0)[:, None]

    return BlockMask(
        seq_lengths=(query_length, key_length),
        kv_num_blocks=broadcast("kv_num"),
        kv_indices=broadcast("kv_indices"),
        full_kv_num_blocks=None,
        full_kv_indices=None,
        q_num_blocks=broadcast("q_num"),
        q_indices=broadcast("q_indices"),
        full_q_num_blocks=None,
        full_q_indices=None,
        BLOCK_SIZE=(block_size, block_size),
        mask_mod=allowed,
    )


def reference_attention(q, k, v, metadata, pixels):
    bounds = metadata["bounds"]
    keys = torch.arange(k.shape[-2], device=q.device)[None, None, :, None]
    valid = ((keys >= bounds[:, :, None, :, 0]) & (keys < bounds[:, :, None, :, 1])).any(-1)
    valid = valid.repeat_interleave(pixels, dim=0)[:, None]
    return F.scaled_dot_product_attention(q, k, v, attn_mask=valid, dropout_p=0.0)


def temporal_attention(q, k, v, metadata, pixels, block_size, block_mask=None):
    if q.device.type == "cpu":
        return reference_attention(q, k, v, metadata, pixels)
    if block_mask is None:
        block_mask = make_block_mask(metadata, pixels, k.shape[-2], block_size)
    options = {
        "BACKEND": "TRITON",
        "BLOCK_M": block_size,
        "BLOCK_N": block_size,
        "bwd_BLOCK_M1": block_size,
        "bwd_BLOCK_N1": block_size,
        "bwd_BLOCK_M2": block_size,
        "bwd_BLOCK_N2": block_size,
        # Seasonal blocks can have empty rows even though the complete query
        # always has a self key. Retain the kernel's masked-row safety checks.
        "ROWS_GUARANTEED_SAFE": False,
        "BLOCKS_ARE_CONTIGUOUS": False,
    }
    # Full/selected queries, train/eval and singleton batches have distinct
    # stride guards. Keep this allowance local to attention; fullgraph raises
    # if it is exhausted instead of silently using quadratic eager attention.
    with torch._dynamo.config.patch(recompile_limit=32):
        return compiled_flex(block_size)(q, k, v, block_mask=block_mask, kernel_options=options)
