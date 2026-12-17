"""Helpers for 500xCompressor-style KV injection and adaptive KV cache compression.

Includes:
- ``keep_last_kv``: backward-compatible tail (+ optional attention-sink) trimming.
- ``pyramid_kv_budgets``: PyramidKV layer-adaptive budget schedule (monotonic, exact conservation).
- ``select_snapkv_indices`` / ``compress_kv_snapkv``: attention-sink + GQA-aware SnapKV selection.
- ``inverse_rope_reanchor``: orthogonal inverse-RoPE R(-L) re-anchoring for evicted key caches.
- ``trim_kv_cache``: unified cache trimmer supporting sinks, SnapKV, PyramidKV, and inverse-RoPE.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None


def _is_torch_tensor(x) -> bool:
    return torch is not None and isinstance(x, torch.Tensor)


def _clone_tensor(x):
    if _is_torch_tensor(x):
        return x.contiguous().clone()
    if isinstance(x, np.ndarray):
        return np.ascontiguousarray(x).copy()
    return x


def _wrap_cache(trimmed_layers: tuple, prefer_dynamic_cache: bool = True):
    if not prefer_dynamic_cache:
        return trimmed_layers
    # Only wrap in HuggingFace DynamicCache when tensors are torch.Tensor.
    if trimmed_layers and not _is_torch_tensor(trimmed_layers[0][0]):
        return trimmed_layers
    try:
        from transformers import DynamicCache
    except ImportError:
        return trimmed_layers

    if hasattr(DynamicCache, "from_legacy_cache"):
        return DynamicCache.from_legacy_cache(trimmed_layers)
    cache = DynamicCache()
    for layer_idx, (key, value) in enumerate(trimmed_layers):
        cache.update(key, value, layer_idx)
    return cache


def _to_legacy_layers(past_key_values) -> tuple[tuple, ...]:
    legacy = past_key_values
    if hasattr(past_key_values, "to_legacy_cache"):
        legacy = past_key_values.to_legacy_cache()
    layers = []
    for layer in legacy:
        if isinstance(layer, (tuple, list)) and len(layer) >= 2:
            layers.append((layer[0], layer[1]))
        else:
            raise TypeError(f"unsupported past_key_values layer type: {type(layer)}")
    return tuple(layers)


def pyramid_kv_budgets(
    num_layers: int,
    base_budget: int,
    compression_ratio: float = 2.0,
    min_budget: int = 8,
    max_budget: int | None = None,
    spread: float = 0.6,
    total_budget: int | None = None,
) -> list[int]:
    """Compute PyramidKV layer-adaptive KV budgets.

    Lower layers receive larger KV budgets (broader attention) while upper layers
    receive tighter budgets (localized/sink attention), conserving the exact total
    budget across all layers.

    Args:
        num_layers: Number of transformer layers (>= 1).
        base_budget: Uncompressed per-layer KV length / baseline budget (>= 1).
        compression_ratio: Target total KV reduction factor (e.g. 2.0 for 2x reduction).
            Ignored if ``total_budget`` is explicitly specified.
        min_budget: Minimum budget floor per layer (>= 1).
        max_budget: Maximum budget cap per layer (defaults to ``base_budget``).
        spread: Pyramid slope factor in [0.0, 1.0]. 0.0 yields uniform budgets;
            larger values allocate more budget to lower layers and less to upper layers.
        total_budget: Optional explicit total KV slots across all layers.

    Returns:
        List of ``num_layers`` integer budgets, monotonically non-increasing from
        layer 0 to layer ``num_layers - 1``, summing to ``target_total``.
    """
    if num_layers < 1:
        raise ValueError("num_layers must be >= 1")
    if base_budget < 1:
        raise ValueError("base_budget must be >= 1")
    if min_budget < 1:
        raise ValueError("min_budget must be >= 1")
    if compression_ratio <= 0:
        raise ValueError("compression_ratio must be > 0")
    if not (0.0 <= spread <= 1.0):
        raise ValueError("spread must be in [0.0, 1.0]")

    cap = base_budget if max_budget is None else max_budget
    if cap < min_budget:
        raise ValueError(f"max_budget ({cap}) must be >= min_budget ({min_budget})")

    if total_budget is None:
        target_total = int(round((num_layers * base_budget) / compression_ratio))
    else:
        target_total = int(total_budget)

    min_possible = num_layers * min_budget
    max_possible = num_layers * cap
    target_total = max(min_possible, min(max_possible, target_total))

    if num_layers == 1:
        return [target_total]

    mean_b = target_total / num_layers
    max_half_span = min(cap - mean_b, mean_b - min_budget)
    half_span = max_half_span * spread
    top_b = mean_b + half_span
    bot_b = mean_b - half_span

    raw = [
        top_b - (top_b - bot_b) * (i / (num_layers - 1))
        for i in range(num_layers)
    ]
    budgets = [max(min_budget, min(cap, int(math.floor(x)))) for x in raw]

    # Enforce monotonicity before remainder adjustment.
    for i in range(1, num_layers):
        if budgets[i] > budgets[i - 1]:
            budgets[i] = budgets[i - 1]

    diff = target_total - sum(budgets)
    # Add remainder from lower layers downward while preserving monotonicity.
    while diff > 0:
        progressed = False
        for i in range(num_layers):
            if diff <= 0:
                break
            can_inc = budgets[i] < cap and (i == 0 or budgets[i] < budgets[i - 1])
            if can_inc:
                budgets[i] += 1
                diff -= 1
                progressed = True
        if not progressed:
            break

    # Subtract excess from upper layers upward while preserving monotonicity.
    while diff < 0:
        progressed = False
        for i in range(num_layers - 1, -1, -1):
            if diff >= 0:
                break
            can_dec = budgets[i] > min_budget and (
                i == num_layers - 1 or budgets[i] > budgets[i + 1]
            )
            if can_dec:
                budgets[i] -= 1
                diff += 1
                progressed = True
        if not progressed:
            break

    return budgets


def inverse_rope_reanchor(
    keys,
    shift: int | Sequence[int] | np.ndarray,
    rope_base: float = 10000.0,
    rope_scaling: float = 1.0,
    interleaved: bool = False,
):
    """Apply inverse-RoPE R(-shift) to re-anchor evicted key caches.

    When ``shift`` tokens are evicted before a retained key (or each retained key
    at original position ``p_j`` is moved to contiguous slot ``j``, giving
    ``shift_j = p_j - j``), rotating by ``R(-shift)`` restores consistent relative
    RoPE distances while exactly preserving key L2 norms (orthogonal transform).

    Args:
        keys: Key tensor/ndarray of shape ``(..., seq_len, head_dim)`` with even ``head_dim``.
        shift: Scalar integer backward shift ``L`` (applies ``R(-L)`` to all positions)
            or array/tensor of per-position shifts broadcastable to ``(..., seq_len)``.
        rope_base: RoPE frequency base (default 10000.0).
        rope_scaling: Optional linear RoPE frequency scaling divisor (default 1.0).
        interleaved: If True, rotate adjacent pairs ``(2i, 2i+1)``; otherwise
            rotate HuggingFace/Llama half-split pairs ``(i, i + d/2)``.

    Returns:
        Re-anchored keys with the same type, shape, and dtype as ``keys``.
    """
    head_dim = keys.shape[-1]
    if head_dim % 2 != 0:
        raise ValueError(f"head_dim must be even for RoPE, got {head_dim}")
    half = head_dim // 2

    if _is_torch_tensor(keys):
        orig_dtype = keys.dtype
        work = keys.float()
        device = keys.device
        inv_freq = 1.0 / (
            (rope_base ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
            * float(rope_scaling)
        )
        if isinstance(shift, (int, float)):
            shift_t = torch.tensor(float(shift), device=device, dtype=torch.float32)
            angles = -shift_t * inv_freq  # (half,)
        else:
            shift_t = torch.as_tensor(shift, device=device, dtype=torch.float32)
            angles = -shift_t.unsqueeze(-1) * inv_freq  # (..., half)
        cos = torch.cos(angles)
        sin = torch.sin(angles)
        if interleaved:
            k1 = work[..., 0::2]
            k2 = work[..., 1::2]
            out1 = k1 * cos - k2 * sin
            out2 = k1 * sin + k2 * cos
            out = torch.stack((out1, out2), dim=-1).reshape_as(work)
        else:
            k1 = work[..., :half]
            k2 = work[..., half:]
            out1 = k1 * cos - k2 * sin
            out2 = k1 * sin + k2 * cos
            out = torch.cat((out1, out2), dim=-1)
        return out.to(orig_dtype)

    arr = np.asarray(keys)
    orig_dtype = arr.dtype
    work = arr.astype(np.float64 if orig_dtype == np.float64 else np.float32, copy=False)
    inv_freq = 1.0 / (
        (rope_base ** (np.arange(0, head_dim, 2, dtype=work.dtype) / head_dim))
        * float(rope_scaling)
    )
    if isinstance(shift, (int, float)):
        angles = (-float(shift)) * inv_freq  # (half,)
    else:
        shift_arr = np.asarray(shift, dtype=work.dtype)
        angles = (-shift_arr[..., None]) * inv_freq  # (..., half)
    cos = np.cos(angles)
    sin = np.sin(angles)
    if interleaved:
        k1 = work[..., 0::2]
        k2 = work[..., 1::2]
        out1 = k1 * cos - k2 * sin
        out2 = k1 * sin + k2 * cos
        out = np.empty_like(work)
        out[..., 0::2] = out1
        out[..., 1::2] = out2
    else:
        k1 = work[..., :half]
        k2 = work[..., half:]
        out1 = k1 * cos - k2 * sin
        out2 = k1 * sin + k2 * cos
        out = np.concatenate((out1, out2), axis=-1)
    return out.astype(orig_dtype, copy=False)


def _pool_1d_np(scores: np.ndarray, kernel_size: int) -> np.ndarray:
    if kernel_size <= 1 or scores.shape[-1] <= 1:
        return scores
    pad_left = (kernel_size - 1) // 2
    pad_right = kernel_size // 2
    padded = np.pad(
        scores,
        [(0, 0)] * (scores.ndim - 1) + [(pad_left, pad_right)],
        mode="edge",
    )
    # Sliding average via cumsum for O(N) pooling.
    cs = np.concatenate(
        [np.zeros(padded.shape[:-1] + (1,), dtype=padded.dtype), np.cumsum(padded, axis=-1)],
        axis=-1,
    )
    return (cs[..., kernel_size:] - cs[..., :-kernel_size]) / float(kernel_size)


def _pool_1d_torch(scores, kernel_size: int):
    if kernel_size <= 1 or scores.shape[-1] <= 1:
        return scores
    from torch.nn import functional as F

    orig_shape = scores.shape
    flat = scores.reshape(-1, 1, orig_shape[-1]).float()
    pad_left = (kernel_size - 1) // 2
    pad_right = kernel_size // 2
    padded = F.pad(flat, (pad_left, pad_right), mode="replicate")
    pooled = F.avg_pool1d(padded, kernel_size=kernel_size, stride=1)
    return pooled.reshape(orig_shape).to(scores.dtype)


def select_snapkv_indices(
    attn_scores,
    budget: int,
    sink_tokens: int = 4,
    recent_tokens: int = 16,
    num_kv_heads: int | None = None,
    kernel_size: int = 1,
    gqa_reduce: str = "mean",
):
    """Select KV positions via Attention-Sink + GQA-aware SnapKV salience pooling.

    Always retains:
    1. Initial ``sink_tokens`` positions ``[0, sink_tokens)``.
    2. Most recent ``recent_tokens`` positions ``[seq_len - recent_tokens, seq_len)``.
    3. Highest-salience middle positions from ``[sink_tokens, seq_len - recent_tokens)``
       after pooling attention scores across the observation window and GQA head groups.

    Args:
        attn_scores: Attention weights/scores of shape
            ``(batch, num_q_heads, obs_len, seq_len)`` or ``(batch, num_q_heads, seq_len)``.
        budget: Total number of KV positions to retain (>= 1).
        sink_tokens: Number of initial attention-sink tokens to preserve (>= 0).
        recent_tokens: Number of trailing recent window tokens to preserve (>= 0).
        num_kv_heads: Number of KV heads for GQA group pooling. If provided and
            ``num_q_heads != num_kv_heads``, ``num_q_heads`` must be divisible by
            ``num_kv_heads`` and scores are pooled across each GQA group.
        kernel_size: Optional 1D average pooling kernel width for SnapKV clustering.
        gqa_reduce: Reduction across query heads in a GQA group: ``"mean"`` or ``"max"``.

    Returns:
        Sorted integer indices of shape ``(batch, num_kv_heads, kept_len)`` with
        ``kept_len = min(seq_len, budget)``. Returns a ``torch.Tensor`` if ``attn_scores``
        is a ``torch.Tensor``, otherwise a ``numpy.ndarray``.
    """
    if budget < 1:
        raise ValueError("budget must be >= 1")
    if sink_tokens < 0 or recent_tokens < 0:
        raise ValueError("sink_tokens and recent_tokens must be >= 0")
    if gqa_reduce not in ("mean", "max"):
        raise ValueError(f"gqa_reduce must be 'mean' or 'max', got {gqa_reduce!r}")

    use_torch = _is_torch_tensor(attn_scores)
    if use_torch:
        scores = attn_scores.float()
        if scores.ndim == 4:
            scores = scores.mean(dim=-2)  # (B, H_q, S)
        elif scores.ndim != 3:
            raise ValueError(f"expected 3D or 4D attn_scores, got shape {tuple(scores.shape)}")
        batch, h_q, seq_len = scores.shape
        h_kv = h_q if num_kv_heads is None else num_kv_heads
        if h_q % h_kv != 0:
            raise ValueError(f"num_q_heads ({h_q}) must be divisible by num_kv_heads ({h_kv})")
        if h_q != h_kv:
            group = h_q // h_kv
            grouped = scores.reshape(batch, h_kv, group, seq_len)
            scores = grouped.mean(dim=2) if gqa_reduce == "mean" else grouped.max(dim=2).values

        if seq_len <= budget:
            idx = torch.arange(seq_len, device=scores.device, dtype=torch.long)
            return idx.view(1, 1, seq_len).expand(batch, h_kv, seq_len).contiguous()

        eff_sink = min(sink_tokens, budget)
        eff_recent = min(recent_tokens, budget - eff_sink)
        mid_budget = budget - eff_sink - eff_recent

        parts = []
        if eff_sink > 0:
            sink_idx = torch.arange(eff_sink, device=scores.device, dtype=torch.long)
            parts.append(sink_idx.view(1, 1, eff_sink).expand(batch, h_kv, eff_sink))

        if mid_budget > 0:
            mid_start = eff_sink
            mid_end = seq_len - eff_recent
            mid_scores = _pool_1d_torch(scores[:, :, mid_start:mid_end], kernel_size)
            topk_local = torch.topk(mid_scores, k=mid_budget, dim=-1, largest=True, sorted=False).indices
            topk_sorted = torch.sort(topk_local, dim=-1).values + mid_start
            parts.append(topk_sorted)

        if eff_recent > 0:
            rec_idx = torch.arange(seq_len - eff_recent, seq_len, device=scores.device, dtype=torch.long)
            parts.append(rec_idx.view(1, 1, eff_recent).expand(batch, h_kv, eff_recent))

        return torch.cat(parts, dim=-1).contiguous()

    scores = np.asarray(attn_scores, dtype=np.float64)
    if scores.ndim == 4:
        scores = scores.mean(axis=-2)  # (B, H_q, S)
    elif scores.ndim != 3:
        raise ValueError(f"expected 3D or 4D attn_scores, got shape {scores.shape}")
    batch, h_q, seq_len = scores.shape
    h_kv = h_q if num_kv_heads is None else num_kv_heads
    if h_q % h_kv != 0:
        raise ValueError(f"num_q_heads ({h_q}) must be divisible by num_kv_heads ({h_kv})")
    if h_q != h_kv:
        group = h_q // h_kv
        grouped = scores.reshape(batch, h_kv, group, seq_len)
        scores = grouped.mean(axis=2) if gqa_reduce == "mean" else grouped.max(axis=2)

    if seq_len <= budget:
        idx = np.arange(seq_len, dtype=np.int64)
        return np.broadcast_to(idx[None, None, :], (batch, h_kv, seq_len)).copy()

    eff_sink = min(sink_tokens, budget)
    eff_recent = min(recent_tokens, budget - eff_sink)
    mid_budget = budget - eff_sink - eff_recent

    parts = []
    if eff_sink > 0:
        sink_idx = np.broadcast_to(
            np.arange(eff_sink, dtype=np.int64)[None, None, :], (batch, h_kv, eff_sink)
        )
        parts.append(sink_idx)

    if mid_budget > 0:
        mid_start = eff_sink
        mid_end = seq_len - eff_recent
        mid_scores = _pool_1d_np(scores[:, :, mid_start:mid_end], kernel_size)
        mid_len = mid_end - mid_start
        if mid_budget >= mid_len:
            topk_sorted = np.broadcast_to(
                np.arange(mid_start, mid_end, dtype=np.int64)[None, None, :],
                (batch, h_kv, mid_len),
            )
        else:
            # argpartition is O(N) vs O(N log N) full sort.
            part_idx = np.argpartition(mid_scores, kth=mid_len - mid_budget, axis=-1)[
                :, :, mid_len - mid_budget:
            ]
            topk_sorted = np.sort(part_idx, axis=-1) + mid_start
        parts.append(topk_sorted.astype(np.int64, copy=False))

    if eff_recent > 0:
        rec_idx = np.broadcast_to(
            np.arange(seq_len - eff_recent, seq_len, dtype=np.int64)[None, None, :],
            (batch, h_kv, eff_recent),
        )
        parts.append(rec_idx)

    return np.ascontiguousarray(np.concatenate(parts, axis=-1))


def _gather_kv_by_indices(key, value, indices):
    """Gather (B, H_kv, S, D) key/value along seq dim using (B, H_kv, K) indices."""
    if _is_torch_tensor(key):
        idx_exp = indices.unsqueeze(-1).expand(-1, -1, -1, key.shape[-1])
        return torch.gather(key, dim=2, index=idx_exp).contiguous(), torch.gather(
            value, dim=2, index=idx_exp
        ).contiguous()
    idx_exp = np.broadcast_to(indices[..., None], indices.shape + (key.shape[-1],))
    return (
        np.ascontiguousarray(np.take_along_axis(key, idx_exp, axis=2)),
        np.ascontiguousarray(np.take_along_axis(value, idx_exp, axis=2)),
    )


def compress_kv_snapkv(
    key,
    value,
    budget: int,
    attn_scores=None,
    sink_tokens: int = 4,
    recent_tokens: int | None = None,
    kernel_size: int = 1,
    gqa_reduce: str = "mean",
    reanchor_rope: bool = False,
    rope_base: float = 10000.0,
    interleaved_rope: bool = False,
    clone: bool = True,
):
    """Compress a single layer's ``(key, value)`` tensors using Attention-Sink + GQA-SnapKV.

    When ``attn_scores`` is ``None``, retains ``sink_tokens`` initial positions plus
    the trailing ``budget - sink_tokens`` recent positions.
    When ``reanchor_rope=True``, applies inverse-RoPE ``R(-(old_pos - new_pos))`` to
    retained keys so relative RoPE offsets remain consistent after eviction.
    """
    if budget < 1:
        raise ValueError("budget must be >= 1")
    if sink_tokens < 0:
        raise ValueError("sink_tokens must be >= 0")

    seq_len = key.shape[-2]
    if seq_len <= budget:
        return (_clone_tensor(key), _clone_tensor(value)) if clone else (key, value)

    if attn_scores is not None:
        num_kv_heads = key.shape[1]
        eff_recent = max(1, (budget - min(sink_tokens, budget)) // 2) if recent_tokens is None else recent_tokens
        indices = select_snapkv_indices(
            attn_scores,
            budget=budget,
            sink_tokens=sink_tokens,
            recent_tokens=eff_recent,
            num_kv_heads=num_kv_heads,
            kernel_size=kernel_size,
            gqa_reduce=gqa_reduce,
        )
        new_k, new_v = _gather_kv_by_indices(key, value, indices)
        if reanchor_rope:
            if _is_torch_tensor(indices):
                new_pos = torch.arange(indices.shape[-1], device=indices.device, dtype=indices.dtype)
                shifts = indices - new_pos.view(1, 1, -1)
            else:
                new_pos = np.arange(indices.shape[-1], dtype=indices.dtype)
                shifts = indices - new_pos[None, None, :]
            new_k = inverse_rope_reanchor(
                new_k, shifts, rope_base=rope_base, interleaved=interleaved_rope
            )
        return new_k, new_v

    # Sink + tail fallback when no attention scores are available.
    eff_sink = min(sink_tokens, budget)
    tail = budget - eff_sink
    if eff_sink == 0:
        new_k = key[:, :, -tail:, :]
        new_v = value[:, :, -tail:, :]
        if clone:
            new_k, new_v = _clone_tensor(new_k), _clone_tensor(new_v)
        if reanchor_rope:
            evicted = seq_len - tail
            new_k = inverse_rope_reanchor(
                new_k, evicted, rope_base=rope_base, interleaved=interleaved_rope
            )
        return new_k, new_v

    if tail == 0:
        new_k = key[:, :, :eff_sink, :]
        new_v = value[:, :, :eff_sink, :]
        return (_clone_tensor(new_k), _clone_tensor(new_v)) if clone else (new_k, new_v)

    if _is_torch_tensor(key):
        new_k = torch.cat((key[:, :, :eff_sink, :], key[:, :, -tail:, :]), dim=2).contiguous()
        new_v = torch.cat((value[:, :, :eff_sink, :], value[:, :, -tail:, :]), dim=2).contiguous()
        if reanchor_rope:
            evicted = seq_len - budget
            shifts = torch.zeros(budget, device=key.device, dtype=torch.float32)
            shifts[eff_sink:] = float(evicted)
            new_k = inverse_rope_reanchor(
                new_k, shifts.view(1, 1, budget), rope_base=rope_base, interleaved=interleaved_rope
            )
        return new_k, new_v

    new_k = np.ascontiguousarray(np.concatenate((key[:, :, :eff_sink, :], key[:, :, -tail:, :]), axis=2))
    new_v = np.ascontiguousarray(np.concatenate((value[:, :, :eff_sink, :], value[:, :, -tail:, :]), axis=2))
    if reanchor_rope:
        evicted = seq_len - budget
        shifts = np.zeros((1, 1, budget), dtype=np.float32)
        shifts[:, :, eff_sink:] = float(evicted)
        new_k = inverse_rope_reanchor(
            new_k, shifts, rope_base=rope_base, interleaved=interleaved_rope
        )
    return new_k, new_v


def keep_last_kv(
    past_key_values,
    keep: int,
    *,
    sink_tokens: int = 0,
    clone: bool = True,
    reanchor_rope: bool = False,
    rope_base: float = 10000.0,
):
    """Drop document-side cache; retain the last ``keep`` positions (memory slots).

    Preserves 100% backward compatibility when called as ``keep_last_kv(past, keep)``.
    Optionally preserves ``sink_tokens`` initial attention-sink tokens and/or
    applies inverse-RoPE ``R(-L)`` re-anchoring to shifted keys.

    Returns a type compatible with the installed transformers (DynamicCache when available
    for torch tensors, otherwise a legacy tuple[(k,v), ...]).
    """
    if past_key_values is None:
        return None
    if keep < 1:
        raise ValueError("keep must be >= 1")
    if sink_tokens < 0:
        raise ValueError("sink_tokens must be >= 0")

    layers = _to_legacy_layers(past_key_values)
    trimmed = []
    for key, value in layers:
        new_k, new_v = compress_kv_snapkv(
            key,
            value,
            budget=keep,
            attn_scores=None,
            sink_tokens=sink_tokens,
            reanchor_rope=reanchor_rope,
            rope_base=rope_base,
            clone=clone,
        )
        trimmed.append((new_k, new_v))
    return _wrap_cache(tuple(trimmed))


def trim_kv_cache(
    past_key_values,
    keep: int | Sequence[int],
    *,
    sink_tokens: int = 4,
    recent_tokens: int | None = None,
    attn_scores: Sequence | None = None,
    use_pyramid: bool = False,
    compression_ratio: float = 2.0,
    min_budget: int = 8,
    pyramid_spread: float = 0.6,
    kernel_size: int = 1,
    gqa_reduce: str = "mean",
    reanchor_rope: bool = False,
    rope_base: float = 10000.0,
    interleaved_rope: bool = False,
    clone: bool = True,
):
    """Unified KV cache trimmer with Attention-Sink, GQA-SnapKV, PyramidKV, and inverse-RoPE.

    Args:
        past_key_values: Legacy tuple[(k, v), ...] or HuggingFace ``DynamicCache``.
        keep: Uniform integer budget per layer, or explicit per-layer budget sequence.
            When ``use_pyramid=True`` and ``keep`` is an int, ``keep`` acts as the
            baseline per-layer budget scaled down by ``compression_ratio``.
        sink_tokens: Initial attention-sink tokens to preserve per layer (default 4).
        recent_tokens: Recent trailing window size for SnapKV (defaults to half of non-sink budget).
        attn_scores: Optional per-layer attention score tensors for GQA-aware SnapKV selection.
        use_pyramid: If True and ``keep`` is an int, allocate layer budgets via ``pyramid_kv_budgets``.
        compression_ratio: PyramidKV total compression factor (default 2.0).
        min_budget: PyramidKV per-layer minimum budget floor (default 8).
        pyramid_spread: PyramidKV slope factor in [0, 1] (default 0.6).
        kernel_size: 1D SnapKV score pooling kernel size (default 1).
        gqa_reduce: GQA head-group reduction (``"mean"`` or ``"max"``).
        reanchor_rope: If True, apply inverse-RoPE ``R(-shift)`` to retained keys.
        rope_base: RoPE base frequency (default 10000.0).
        interleaved_rope: Whether keys use interleaved RoPE pairs.
        clone: Clone retained slices so dropped prefix storage can be freed.
    """
    if past_key_values is None:
        return None

    layers = _to_legacy_layers(past_key_values)
    num_layers = len(layers)
    if num_layers == 0:
        return _wrap_cache(())

    if isinstance(keep, int):
        if keep < 1:
            raise ValueError("keep must be >= 1")
        if use_pyramid:
            budgets = pyramid_kv_budgets(
                num_layers=num_layers,
                base_budget=keep,
                compression_ratio=compression_ratio,
                min_budget=min(min_budget, keep),
                spread=pyramid_spread,
            )
        else:
            budgets = [keep] * num_layers
    else:
        budgets = [int(b) for b in keep]
        if len(budgets) != num_layers:
            raise ValueError(
                f"per-layer keep length ({len(budgets)}) must match num_layers ({num_layers})"
            )

    if attn_scores is not None and len(attn_scores) != num_layers:
        raise ValueError(
            f"attn_scores length ({len(attn_scores)}) must match num_layers ({num_layers})"
        )

    trimmed = []
    for layer_idx, (key, value) in enumerate(layers):
        layer_scores = None if attn_scores is None else attn_scores[layer_idx]
        new_k, new_v = compress_kv_snapkv(
            key,
            value,
            budget=budgets[layer_idx],
            attn_scores=layer_scores,
            sink_tokens=sink_tokens,
            recent_tokens=recent_tokens,
            kernel_size=kernel_size,
            gqa_reduce=gqa_reduce,
            reanchor_rope=reanchor_rope,
            rope_base=rope_base,
            interleaved_rope=interleaved_rope,
            clone=clone,
        )
        trimmed.append((new_k, new_v))
    return _wrap_cache(tuple(trimmed))
