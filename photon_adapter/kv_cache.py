"""Helpers for 500xCompressor-style KV injection and batched EOS compaction."""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def _repack_cache(legacy_tuple: tuple, original_was_dynamic: bool):
    if not original_was_dynamic:
        return legacy_tuple
    try:
        from transformers import DynamicCache
    except ImportError:
        return legacy_tuple

    if hasattr(DynamicCache, "from_legacy_cache"):
        return DynamicCache.from_legacy_cache(legacy_tuple)
    cache = DynamicCache()
    for layer_idx, (key, value) in enumerate(legacy_tuple):
        cache.update(key, value, layer_idx)
    return cache


def keep_last_kv(past_key_values, keep: int):
    """Drop document-side cache; retain the last ``keep`` positions (memory slots).

    Returns a type compatible with the installed transformers (DynamicCache when available,
    otherwise a legacy tuple[(k,v), ...]).
    """
    if past_key_values is None:
        return None
    if keep < 1:
        raise ValueError("keep must be >= 1")

    legacy = past_key_values
    if hasattr(past_key_values, "to_legacy_cache"):
        legacy = past_key_values.to_legacy_cache()

    trimmed = []
    for layer in legacy:
        if isinstance(layer, (tuple, list)) and len(layer) >= 2:
            key, value = layer[0], layer[1]
            trimmed.append((key[:, :, -keep:, :], value[:, :, -keep:, :]))
        else:
            raise TypeError(f"unsupported past_key_values layer type: {type(layer)}")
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


def select_batch_kv(past_key_values, keep_indices: Sequence[int] | np.ndarray):
    """Select active batch rows along axis 0 from ``past_key_values`` (NumPy, Torch, or DynamicCache).

    Used during batched greedy decoding to compact out rows that have emitted EOS so
    subsequent decode steps only compute on remaining active rows.
    """
    if past_key_values is None:
        return None

    idx_list = [int(i) for i in (keep_indices.tolist() if isinstance(keep_indices, np.ndarray) else keep_indices)]
    if not idx_list:
        raise ValueError("keep_indices must be non-empty")

    is_dynamic = hasattr(past_key_values, "to_legacy_cache")
    legacy = past_key_values.to_legacy_cache() if is_dynamic else past_key_values

    selected = []
    for layer in legacy:
        if not (isinstance(layer, (tuple, list)) and len(layer) >= 2):
            raise TypeError(f"unsupported past_key_values layer type: {type(layer)}")
        key, value = layer[0], layer[1]
        if isinstance(key, np.ndarray):
            idx_np = np.asarray(idx_list, dtype=np.int64)
            selected.append((np.ascontiguousarray(key[idx_np]), np.ascontiguousarray(value[idx_np])))
        else:
            # PyTorch tensor (or tensor-like with .device / index_select).
            import torch

            idx_t = torch.tensor(idx_list, dtype=torch.long, device=key.device)
            selected.append((key.index_select(0, idx_t), value.index_select(0, idx_t)))

    return _repack_cache(tuple(selected), original_was_dynamic=is_dynamic)
