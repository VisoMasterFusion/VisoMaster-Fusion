"""Resolution-aware K/V token merging utilities for ReF-LDM multi-source denoising.

When ``AverageKVToggle`` is disabled across many reference faces (e.g. 12 sources),
concatenating all sources along the token axis inflates the five 32x32 high-res
attention layers from 1,024 tokens to 12,288+ tokens (~92% of total UNet attention
compute), whereas the 11 lower-resolution layers (16x16 and 8x8) remain cheap.

This module implements one-time bipartite token merging (Bolya et al., ToMe) on
joint ``(K, V)`` pairs for high-resolution layers only:
- Low/mid-resolution layers (16x16, 8x8) keep all concatenated sources untouched.
- High-resolution layers (32x32, >= 1024 tokens per source) merge the most
  redundant near-duplicate ``(K, V)`` token pairs while preserving distinct,
  high-detail tokens unmerged.
- Runs once when ``assigned_kv_map`` is built (0 ms per frame, zero temporal flicker).
"""

from __future__ import annotations

from typing import Any, Dict, Sequence, Tuple

import torch
import torch.nn.functional as F

# Only compress layers whose single-source spatial token count is at least this
# threshold (ReF-LDM 32x32 layers have 1024 tokens/source; 16x16 has 256; 8x8 has 64).
HIGH_RES_KV_TOKEN_THRESHOLD: int = 1024


@torch.no_grad()
def merge_kv_tokens_bipartite(
    k_tensor: torch.Tensor,
    v_tensor: torch.Tensor,
    target_tokens: int,
    *,
    chunk_size: int = 1024,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compress concatenated ``(K, V)`` tensors along the token axis via bipartite ToMe.

    Args:
        k_tensor: Key tensor of shape ``(num_heads, head_dim, num_tokens)``.
        v_tensor: Value tensor of shape ``(num_heads, head_dim, num_tokens)``.
        target_tokens: Desired maximum token count along the last dimension.
        chunk_size: Row chunk size for similarity argmax to bound peak VRAM.

    Returns:
        Tuple ``(k_merged, v_merged)`` with shape ``(num_heads, head_dim, T_out)``
        where ``T_out <= target_tokens`` (exact ``target_tokens`` when input exceeds it).
    """
    if k_tensor.ndim != 3 or v_tensor.ndim != 3:
        raise ValueError(
            f"Expected 3D (H, D, T) tensors, got K={tuple(k_tensor.shape)}, V={tuple(v_tensor.shape)}"
        )
    if k_tensor.shape != v_tensor.shape:
        raise ValueError(
            f"K and V shapes must match, got K={tuple(k_tensor.shape)}, V={tuple(v_tensor.shape)}"
        )

    num_heads, head_dim, num_tokens = k_tensor.shape
    target_tokens = max(1, int(target_tokens))
    if num_tokens <= target_tokens:
        return k_tensor.contiguous(), v_tensor.contiguous()

    orig_dtype = k_tensor.dtype
    device = k_tensor.device

    # Work in float32 for accurate cosine normalization and size-weighted averaging.
    # Layout as (T, H*D) so all heads of a spatial token stay strictly co-merged.
    feat_dim = num_heads * head_dim
    k_flat = (
        k_tensor.to(dtype=torch.float32)
        .reshape(feat_dim, num_tokens)
        .transpose(0, 1)
        .contiguous()
    )
    v_flat = (
        v_tensor.to(dtype=torch.float32)
        .reshape(feat_dim, num_tokens)
        .transpose(0, 1)
        .contiguous()
    )
    sizes = torch.ones((num_tokens, 1), dtype=torch.float32, device=device)

    use_fp16_sim = device.type == "cuda"
    sim_dtype = torch.float16 if use_fp16_sim else torch.float32
    safe_chunk = max(64, int(chunk_size))

    while k_flat.shape[0] > target_tokens:
        curr_t = k_flat.shape[0]
        # Half-split ([:mid] vs [mid:]) pairs earlier sources against later sources.
        # Since each source has an even token count (1024), even/odd striding would
        # place identical spatial positions from different sources in the same half.
        mid = curr_t // 2
        if mid == 0:
            break
        src_k = k_flat[:mid]
        dst_k = k_flat[mid:]
        src_v = v_flat[:mid]
        dst_v = v_flat[mid:]
        src_s = sizes[:mid]
        dst_s = sizes[mid:]

        num_src = src_k.shape[0]
        num_dst = dst_k.shape[0]
        if num_dst == 0:
            break

        # Cap merges to at most half of src (~25% of curr_t) per round so that
        # only high-similarity duplicate pairs merge and unique detail tokens
        # are never forced into low-similarity merges.
        max_round_merges = max(1, num_src // 2)
        r = min(max_round_merges, curr_t - target_tokens)
        if r <= 0:
            break

        # L2-normalized joint key descriptors for cosine similarity matching
        src_norm = F.normalize(src_k, p=2, dim=-1, eps=1e-6).to(dtype=sim_dtype)
        dst_norm_t = (
            F.normalize(dst_k, p=2, dim=-1, eps=1e-6)
            .to(dtype=sim_dtype)
            .transpose(0, 1)
            .contiguous()
        )

        node_max = torch.empty(num_src, dtype=torch.float32, device=device)
        node_idx = torch.empty(num_src, dtype=torch.int64, device=device)

        for start in range(0, num_src, safe_chunk):
            end = min(start + safe_chunk, num_src)
            scores = torch.matmul(src_norm[start:end], dst_norm_t)
            chunk_max, chunk_idx = scores.max(dim=-1)
            node_max[start:end] = chunk_max.float()
            node_idx[start:end] = chunk_idx

        del src_norm, dst_norm_t

        # Sort src tokens by highest redundancy first; keep the lowest-similarity
        # (most distinct/unique detail) tokens completely unmerged.
        edge_order = torch.argsort(node_max, descending=True)
        merge_src_idx = edge_order[:r]
        unmerge_src_idx = edge_order[r:]

        merge_dst_idx = node_idx[merge_src_idx]
        merge_dst_feat_idx = merge_dst_idx.unsqueeze(-1).expand(-1, feat_dim)

        # Size-weighted centroid update for both K and V simultaneously
        dst_k_sum = dst_k * dst_s
        dst_v_sum = dst_v * dst_s
        dst_s_sum = dst_s.clone()

        merged_src_s = src_s[merge_src_idx]
        dst_k_sum.scatter_add_(
            0, merge_dst_feat_idx, src_k[merge_src_idx] * merged_src_s
        )
        dst_v_sum.scatter_add_(
            0, merge_dst_feat_idx, src_v[merge_src_idx] * merged_src_s
        )
        dst_s_sum.scatter_add_(0, merge_dst_idx.unsqueeze(-1), merged_src_s)

        inv_dst_s = 1.0 / dst_s_sum.clamp_min(1e-6)
        updated_dst_k = dst_k_sum * inv_dst_s
        updated_dst_v = dst_v_sum * inv_dst_s

        if unmerge_src_idx.numel() > 0:
            k_flat = torch.cat((src_k[unmerge_src_idx], updated_dst_k), dim=0)
            v_flat = torch.cat((src_v[unmerge_src_idx], updated_dst_v), dim=0)
            sizes = torch.cat((src_s[unmerge_src_idx], dst_s_sum), dim=0)
        else:
            k_flat = updated_dst_k
            v_flat = updated_dst_v
            sizes = dst_s_sum

    out_t = k_flat.shape[0]
    k_out = (
        k_flat.transpose(0, 1)
        .reshape(num_heads, head_dim, out_t)
        .to(dtype=orig_dtype)
        .contiguous()
    )
    v_out = (
        v_flat.transpose(0, 1)
        .reshape(num_heads, head_dim, out_t)
        .to(dtype=orig_dtype)
        .contiguous()
    )
    return k_out, v_out


@torch.no_grad()
def build_merged_kv_map(
    all_kv_maps: Sequence[Dict[str, Dict[str, torch.Tensor]]],
    target_device: Any,
    *,
    average_kv_maps: bool = True,
    token_merge_enabled: bool = False,
    token_merge_max_sources: int = 3,
    high_res_token_threshold: int = HIGH_RES_KV_TOKEN_THRESHOLD,
) -> Dict[str, Dict[str, torch.Tensor]]:
    """Merge a list of source K/V maps onto ``target_device``.

    Modes:
    - Single source: moves tensors to ``target_device``.
    - ``average_kv_maps=True``: averages across sources per layer/key.
    - ``average_kv_maps=False, token_merge_enabled=False``: full concatenation.
    - ``average_kv_maps=False, token_merge_enabled=True``: full concatenation on
      mid/low-res layers, and bipartite token merging on high-res layers
      (``per_source_tokens >= high_res_token_threshold``) down to
      ``per_source_tokens * token_merge_max_sources`` tokens.
    """
    if not all_kv_maps:
        return {}

    if len(all_kv_maps) == 1:
        local_kv_map: Dict[str, Dict[str, torch.Tensor]] = {}
        for layer_key, layer_dict in all_kv_maps[0].items():
            local_kv_map[layer_key] = {
                kv_key: tensor.to(target_device)
                for kv_key, tensor in layer_dict.items()
            }
        return local_kv_map

    merged_kv_map: Dict[str, Dict[str, torch.Tensor]] = {}
    first_map = all_kv_maps[0]
    max_sources = max(1, int(token_merge_max_sources))
    apply_tome = (
        (not average_kv_maps)
        and bool(token_merge_enabled)
        and len(all_kv_maps) > max_sources
    )

    for layer_key, layer_dict in first_map.items():
        merged_layer: Dict[str, torch.Tensor] = {}
        per_source_tokens = 0
        for kv_key in layer_dict.keys():
            tensors_to_merge = [
                m[layer_key][kv_key].to(target_device)
                for m in all_kv_maps
                if layer_key in m and kv_key in m[layer_key]
            ]
            if not tensors_to_merge:
                continue
            if per_source_tokens == 0 and tensors_to_merge[0].ndim == 3:
                per_source_tokens = int(tensors_to_merge[0].shape[-1])

            if average_kv_maps:
                stacked = torch.stack(tensors_to_merge, dim=0)
                merged_layer[kv_key] = torch.mean(stacked, dim=0)
            else:
                merged_layer[kv_key] = torch.cat(tensors_to_merge, dim=-1)

        if (
            apply_tome
            and "k" in merged_layer
            and "v" in merged_layer
            and per_source_tokens >= high_res_token_threshold
            and merged_layer["k"].ndim == 3
            and merged_layer["v"].ndim == 3
        ):
            target_tokens = per_source_tokens * max_sources
            k_merged, v_merged = merge_kv_tokens_bipartite(
                merged_layer["k"],
                merged_layer["v"],
                target_tokens=target_tokens,
            )
            merged_layer["k"] = k_merged
            merged_layer["v"] = v_merged

        merged_kv_map[layer_key] = merged_layer

    return merged_kv_map
