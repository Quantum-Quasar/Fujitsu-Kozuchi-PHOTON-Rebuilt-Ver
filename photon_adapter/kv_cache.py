"""Helpers for 500xCompressor-style KV injection and DuoAttention sink/head-aware pruning."""
from __future__ import annotations


def _concat_seq(head_part, tail_part):
    """Concatenate two 4D KV slices along sequence dim=2 (supports torch and numpy)."""
    if hasattr(head_part, "new_empty"):
        import torch

        return torch.cat((head_part, tail_part), dim=2)
    import numpy as np

    return np.concatenate((head_part, tail_part), axis=2)


def _clone_tensor(tensor):
    if hasattr(tensor, "clone"):
        return tensor.clone()
    return tensor.copy()


def _normalize_head_mask(retrieval_head_mask, num_layers: int, num_heads: int) -> list[list[bool]]:
    """Normalize a 1D (num_heads,) or 2D (num_layers, num_heads) mask into bool lists."""
    if hasattr(retrieval_head_mask, "tolist"):
        raw = retrieval_head_mask.tolist()
    else:
        raw = list(retrieval_head_mask)
    if not raw:
        raise ValueError("retrieval_head_mask cannot be empty")
    if isinstance(raw[0], (list, tuple)):
        if len(raw) != num_layers:
            raise ValueError(
                f"2D retrieval_head_mask layer count ({len(raw)}) != num_layers ({num_layers})"
            )
        masks = [[bool(v) for v in row] for row in raw]
    else:
        row = [bool(v) for v in raw]
        masks = [row for _ in range(num_layers)]
    for idx, row in enumerate(masks):
        if len(row) != num_heads:
            raise ValueError(
                f"retrieval_head_mask[{idx}] head count ({len(row)}) != num_heads ({num_heads})"
            )
    return masks


def keep_last_kv(
    past_key_values,
    keep: int,
    sink_tokens: int = 0,
    retrieval_head_mask=None,
):
    """Drop document-side cache; retain memory slots with optional DuoAttention routing.

    - Default (``sink_tokens=0, retrieval_head_mask=None``): retains the last ``keep``
      positions (100% backward compatible with 500xCompressor memory-slot slicing).
    - ``sink_tokens > 0``: retains ``[sinks || recent_window]`` (StreamingLLM /
      DuoAttention streaming-head pattern, arXiv:2410.10819).
    - ``retrieval_head_mask`` (1D ``(num_heads,)`` or 2D ``(num_layers, num_heads)``
      bool mask): keeps full KV slots for retrieval heads (``True``) and
      ``[sinks || recent_window]`` for streaming heads (``False``). All-streaming
      layers are physically compacted; mixed layers preserve full retrieval-head
      slots while zero-masking evicted middle positions on streaming heads without
      mutating the caller's tensors.

    Returns a type compatible with the installed transformers (DynamicCache when
    available, otherwise a legacy ``tuple[(k, v), ...]``).
    """
    if past_key_values is None:
        return None
    if keep < 1:
        raise ValueError("keep must be >= 1")
    if sink_tokens < 0:
        raise ValueError("sink_tokens must be >= 0")

    legacy = past_key_values
    if hasattr(past_key_values, "to_legacy_cache"):
        legacy = past_key_values.to_legacy_cache()
    legacy_list = list(legacy)
    if not legacy_list:
        return tuple()

    first_layer = legacy_list[0]
    if not (isinstance(first_layer, (tuple, list)) and len(first_layer) >= 2):
        raise TypeError(f"unsupported past_key_values layer type: {type(first_layer)}")
    num_heads = int(first_layer[0].shape[1])
    head_masks = (
        _normalize_head_mask(retrieval_head_mask, len(legacy_list), num_heads)
        if retrieval_head_mask is not None
        else None
    )

    trimmed = []
    for layer_idx, layer in enumerate(legacy_list):
        if not (isinstance(layer, (tuple, list)) and len(layer) >= 2):
            raise TypeError(f"unsupported past_key_values layer type: {type(layer)}")
        key, value = layer[0], layer[1]
        seq_len = int(key.shape[2])

        if head_masks is None:
            if sink_tokens == 0:
                trimmed.append((key[:, :, -keep:, :], value[:, :, -keep:, :]))
            elif seq_len <= sink_tokens + keep:
                trimmed.append((key, value))
            else:
                k_out = _concat_seq(key[:, :, :sink_tokens, :], key[:, :, -keep:, :])
                v_out = _concat_seq(value[:, :, :sink_tokens, :], value[:, :, -keep:, :])
                trimmed.append((k_out, v_out))
            continue

        layer_mask = head_masks[layer_idx]
        if all(layer_mask):
            # All retrieval heads: preserve full KV slots untouched.
            trimmed.append((key, value))
        elif not any(layer_mask):
            # All streaming heads: physically compact to [sinks || recent_window].
            if sink_tokens == 0:
                trimmed.append((key[:, :, -keep:, :], value[:, :, -keep:, :]))
            elif seq_len <= sink_tokens + keep:
                trimmed.append((key, value))
            else:
                k_out = _concat_seq(key[:, :, :sink_tokens, :], key[:, :, -keep:, :])
                v_out = _concat_seq(value[:, :, :sink_tokens, :], value[:, :, -keep:, :])
                trimmed.append((k_out, v_out))
        else:
            # Mixed DuoAttention layer: keep full slots for retrieval heads,
            # preserve [sinks || recent_window] and clear evicted middle slots
            # for streaming heads (without mutating caller tensors).
            evict_start = sink_tokens
            evict_end = seq_len - keep
            if evict_end <= evict_start:
                trimmed.append((key, value))
            else:
                k_out = _clone_tensor(key)
                v_out = _clone_tensor(value)
                streaming_heads = [h for h, is_ret in enumerate(layer_mask) if not is_ret]
                k_out[:, streaming_heads, evict_start:evict_end, :] = 0
                v_out[:, streaming_heads, evict_start:evict_end, :] = 0
                trimmed.append((k_out, v_out))

    trimmed_t = tuple(trimmed)

    try:
        from transformers import DynamicCache
    except ImportError:
        return trimmed_t

    if hasattr(DynamicCache, "from_legacy_cache"):
        return DynamicCache.from_legacy_cache(trimmed_t)
    # Fallback for older API shapes.
    cache = DynamicCache()
    for layer_idx, (key, value) in enumerate(trimmed_t):
        cache.update(key, value, layer_idx)
    return cache
