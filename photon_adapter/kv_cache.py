"""Helpers for 500xCompressor-style KV injection (keep memory slots only)."""
from __future__ import annotations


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
            trimmed.append((key[:, :, -keep:, :].contiguous().clone(), value[:, :, -keep:, :].contiguous().clone()))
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
