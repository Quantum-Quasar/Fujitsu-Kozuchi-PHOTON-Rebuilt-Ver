"""Helpers for 500xCompressor-style KV injection, MiniCache cross-layer sharing,
CaM mass-preserving KV merging, and per-head Ada-KV CSR allocation."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Tuple

import numpy as np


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


# ---------------------------------------------------------------------------
# Pure-NumPy + optional-PyTorch interop helpers
# ---------------------------------------------------------------------------

def _is_torch_tensor(x: Any) -> bool:
    return type(x).__module__.startswith("torch")


def _to_numpy(x: Any) -> Tuple[np.ndarray, bool, Any]:
    """Convert an array or torch.Tensor to a float32/float64 NumPy view/copy."""
    if _is_torch_tensor(x):
        arr = x.detach().cpu().numpy()
        return arr, True, x
    arr = np.asarray(x)
    return arr, False, None


def _from_numpy_like(arr: np.ndarray, was_torch: bool, ref_tensor: Any) -> Any:
    """Convert a NumPy array back to a torch.Tensor matching ``ref_tensor`` if needed."""
    if not was_torch:
        return arr
    import torch  # type: ignore[import-not-found]

    out = torch.from_numpy(np.ascontiguousarray(arr))
    if ref_tensor is not None:
        out = out.to(device=ref_tensor.device, dtype=ref_tensor.dtype)
    return out


# ---------------------------------------------------------------------------
# MiniCache Cross-Layer KV Sharing (Geodesic SLERP + Outlier Retention)
# ---------------------------------------------------------------------------

@dataclass
class MiniCacheLayerPair:
    """Compressed adjacent-layer KV pair using geodesic SLERP + outlier retention.

    For token positions with ``cos(u_l, u_{l+1}) >= tau``, both layers share a
    single unit-sphere SLERP midpoint direction ``u_mid`` paired with two scalar
    magnitudes ``(norm_l, norm_l1)``. High-divergence outlier tokens
    (``cos < tau``) are retained verbatim to preserve attention fidelity.
    """

    shared_dir: np.ndarray        # (n_merged, D) float32 unit directions
    norm_l: np.ndarray            # (n_merged,) float32 magnitudes for layer l
    norm_l1: np.ndarray           # (n_merged,) float32 magnitudes for layer l+1
    merged_indices: np.ndarray    # (n_merged,) int64 flat token indices
    outlier_indices: np.ndarray   # (n_outliers,) int64 flat token indices
    outlier_k_l: np.ndarray       # (n_outliers, D) original layer-l vectors
    outlier_k_l1: np.ndarray      # (n_outliers, D) original layer-(l+1) vectors
    shape: Tuple[int, ...]        # original tensor shape (..., T, D)
    dtype: np.dtype               # original element dtype
    tau: float
    was_torch: bool = False
    ref_tensor: Any = None

    @property
    def n_total(self) -> int:
        return int(self.merged_indices.size + self.outlier_indices.size)

    @property
    def n_merged(self) -> int:
        return int(self.merged_indices.size)

    @property
    def n_outliers(self) -> int:
        return int(self.outlier_indices.size)

    @property
    def merge_rate(self) -> float:
        return float(self.n_merged) / max(1, self.n_total)

    def compression_ratio(self, storage_bytes_per_elem: int = 2) -> float:
        """Exact compression ratio of stored bytes vs uncompressed pair.

        Defaults to FP16 (2 bytes/element) for KV payload storage, with FP16
        magnitudes, 1-bit outlier mask, and exact FP16 outlier vectors.
        """
        head_dim = self.shape[-1]
        uncompressed = 2 * self.n_total * head_dim * storage_bytes_per_elem
        # Merged tokens: 1 shared direction (D elems) + 2 scalar norms
        merged_bytes = self.n_merged * (head_dim + 2) * storage_bytes_per_elem
        # Outlier tokens: both full vectors retained verbatim
        outlier_bytes = 2 * self.n_outliers * head_dim * storage_bytes_per_elem
        # 1-bit mask over all N tokens to distinguish merged vs outlier
        mask_bytes = (self.n_total + 7) // 8
        compressed = max(1, merged_bytes + outlier_bytes + mask_bytes)
        return float(uncompressed) / float(compressed)

    def reconstruct(self) -> Tuple[Any, Any]:
        """Reconstruct ``(k_l_hat, k_l1_hat)`` in the original shape and type."""
        head_dim = self.shape[-1]
        flat_l = np.empty((self.n_total, head_dim), dtype=np.float32)
        flat_l1 = np.empty((self.n_total, head_dim), dtype=np.float32)

        if self.n_merged > 0:
            flat_l[self.merged_indices] = self.shared_dir * self.norm_l[:, None]
            flat_l1[self.merged_indices] = self.shared_dir * self.norm_l1[:, None]
        if self.n_outliers > 0:
            flat_l[self.outlier_indices] = self.outlier_k_l
            flat_l1[self.outlier_indices] = self.outlier_k_l1

        out_l = flat_l.reshape(self.shape).astype(self.dtype, copy=False)
        out_l1 = flat_l1.reshape(self.shape).astype(self.dtype, copy=False)
        return (
            _from_numpy_like(out_l, self.was_torch, self.ref_tensor),
            _from_numpy_like(out_l1, self.was_torch, self.ref_tensor),
        )


def minicache_merge_layer_pair(
    k_l: Any,
    k_l1: Any,
    tau: float = 0.80,
    t: float = 0.5,
    eps: float = 1e-8,
) -> MiniCacheLayerPair:
    """Merge an adjacent layer KV pair via geodesic SLERP + outlier retention.

    Parameters
    ----------
    k_l, k_l1:
        Adjacent-layer key or value tensors of identical shape ``(..., T, D)``.
    tau:
        Cosine similarity threshold for merging (tokens with ``cos < tau`` are
        retained verbatim as unmerged outliers).
    t:
        Geodesic interpolation factor on the unit sphere (default ``0.5``).
    eps:
        Numerical floor for norm division.
    """
    arr_l, was_torch_l, ref_l = _to_numpy(k_l)
    arr_l1, _, _ = _to_numpy(k_l1)
    if arr_l.shape != arr_l1.shape:
        raise ValueError(f"shape mismatch: {arr_l.shape} vs {arr_l1.shape}")
    if arr_l.ndim < 2:
        raise ValueError("expected at least 2D tensors of shape (..., T, D)")
    if not (0.0 <= t <= 1.0):
        raise ValueError("t must be in [0, 1]")

    orig_shape = arr_l.shape
    orig_dtype = arr_l.dtype
    head_dim = orig_shape[-1]

    flat_l = np.ascontiguousarray(arr_l, dtype=np.float32).reshape(-1, head_dim)
    flat_l1 = np.ascontiguousarray(arr_l1, dtype=np.float32).reshape(-1, head_dim)

    norm_l = np.linalg.norm(flat_l, axis=-1)
    norm_l1 = np.linalg.norm(flat_l1, axis=-1)
    u_l = flat_l / np.maximum(norm_l[:, None], eps)
    u_l1 = flat_l1 / np.maximum(norm_l1[:, None], eps)

    cos_sim = np.clip(np.sum(u_l * u_l1, axis=-1), -1.0, 1.0)
    merge_mask = cos_sim >= tau
    merged_idx = np.flatnonzero(merge_mask)
    outlier_idx = np.flatnonzero(~merge_mask)

    if merged_idx.size > 0:
        um_l = u_l[merged_idx]
        um_l1 = u_l1[merged_idx]
        c_m = cos_sim[merged_idx]
        omega = np.arccos(c_m)
        sin_omega = np.sin(omega)
        small = sin_omega < 1e-4

        # Geodesic SLERP on S^{D-1} with linear fallback for nearly collinear vectors.
        safe_sin = np.where(small, 1.0, sin_omega)
        w0 = np.where(small, 1.0 - t, np.sin((1.0 - t) * omega) / safe_sin)
        w1 = np.where(small, t, np.sin(t * omega) / safe_sin)
        u_mid = w0[:, None] * um_l + w1[:, None] * um_l1
        u_mid_norm = np.maximum(np.linalg.norm(u_mid, axis=-1, keepdims=True), eps)
        u_mid = (u_mid / u_mid_norm).astype(np.float32, copy=False)
        m_norm_l = norm_l[merged_idx].astype(np.float32, copy=False)
        m_norm_l1 = norm_l1[merged_idx].astype(np.float32, copy=False)
    else:
        u_mid = np.empty((0, head_dim), dtype=np.float32)
        m_norm_l = np.empty((0,), dtype=np.float32)
        m_norm_l1 = np.empty((0,), dtype=np.float32)

    out_k_l = flat_l[outlier_idx].copy() if outlier_idx.size > 0 else np.empty((0, head_dim), dtype=np.float32)
    out_k_l1 = flat_l1[outlier_idx].copy() if outlier_idx.size > 0 else np.empty((0, head_dim), dtype=np.float32)

    return MiniCacheLayerPair(
        shared_dir=u_mid,
        norm_l=m_norm_l,
        norm_l1=m_norm_l1,
        merged_indices=merged_idx,
        outlier_indices=outlier_idx,
        outlier_k_l=out_k_l,
        outlier_k_l1=out_k_l1,
        shape=orig_shape,
        dtype=orig_dtype,
        tau=float(tau),
        was_torch=was_torch_l,
        ref_tensor=ref_l,
    )


# ---------------------------------------------------------------------------
# Cross-Layer Residual Projection + 2-Bit Delta Quantization
# ---------------------------------------------------------------------------

@dataclass
class CrossLayerDeltaEncoded:
    """Layer l stored verbatim + layer l+1 stored as projection + 2-bit residual."""

    base_k_l: np.ndarray          # (..., T, D) base layer tensor
    alpha: np.ndarray             # (..., T, 1) float16 scalar projection coefficients
    packed_codes: np.ndarray      # (N_rows, n_groups, packed_group_bytes) uint8
    scales: np.ndarray            # (N_rows, n_groups) float16
    zero_points: np.ndarray       # (N_rows, n_groups) float16
    shape: Tuple[int, ...]
    dtype: np.dtype
    bits: int
    group_size: int
    padded_dim: int
    was_torch: bool = False
    ref_tensor: Any = None

    def compression_ratio(self, storage_bytes_per_elem: int = 2) -> float:
        """Exact byte compression ratio for the (k_l, k_l1) pair."""
        n_rows = int(np.prod(self.shape[:-1]))
        head_dim = self.shape[-1]
        uncompressed = 2 * n_rows * head_dim * storage_bytes_per_elem
        base_bytes = n_rows * head_dim * storage_bytes_per_elem
        delta_bytes = (
            self.alpha.nbytes
            + self.packed_codes.nbytes
            + self.scales.nbytes
            + self.zero_points.nbytes
        )
        return float(uncompressed) / float(max(1, base_bytes + delta_bytes))


def _pack_2bit(codes: np.ndarray) -> np.ndarray:
    """Pack uint8 values in {0, 1, 2, 3} along the last axis (4 per byte)."""
    last = codes.shape[-1]
    pad = (-last) % 4
    if pad:
        codes = np.pad(codes, [(0, 0)] * (codes.ndim - 1) + [(0, pad)], mode="constant")
    reshaped = codes.reshape(*codes.shape[:-1], -1, 4)
    packed = (
        (reshaped[..., 0] & 0x3)
        | ((reshaped[..., 1] & 0x3) << 2)
        | ((reshaped[..., 2] & 0x3) << 4)
        | ((reshaped[..., 3] & 0x3) << 6)
    )
    return packed.astype(np.uint8, copy=False)


def _unpack_2bit(packed: np.ndarray, orig_len: int) -> np.ndarray:
    """Unpack 4x 2-bit codes per byte back to uint8 array of length ``orig_len``."""
    out = np.empty((*packed.shape[:-1], packed.shape[-1] * 4), dtype=np.uint8)
    out[..., 0::4] = packed & 0x3
    out[..., 1::4] = (packed >> 2) & 0x3
    out[..., 2::4] = (packed >> 4) & 0x3
    out[..., 3::4] = (packed >> 6) & 0x3
    return out[..., :orig_len]


def cross_layer_delta_encode(
    k_l: Any,
    k_l1: Any,
    bits: int = 2,
    group_size: int = 32,
    eps: float = 1e-8,
) -> CrossLayerDeltaEncoded:
    """Encode ``k_l1`` relative to ``k_l`` via orthogonal projection + 2-bit residual."""
    if bits != 2:
        raise ValueError("cross_layer_delta_encode currently supports bits=2")
    arr_l, was_torch_l, ref_l = _to_numpy(k_l)
    arr_l1, _, _ = _to_numpy(k_l1)
    if arr_l.shape != arr_l1.shape:
        raise ValueError(f"shape mismatch: {arr_l.shape} vs {arr_l1.shape}")
    if arr_l.ndim < 2:
        raise ValueError("expected at least 2D tensors of shape (..., T, D)")

    orig_shape = arr_l.shape
    orig_dtype = arr_l.dtype
    head_dim = orig_shape[-1]
    eff_group = max(4, min(int(group_size), head_dim))

    flat_l = np.ascontiguousarray(arr_l, dtype=np.float32).reshape(-1, head_dim)
    flat_l1 = np.ascontiguousarray(arr_l1, dtype=np.float32).reshape(-1, head_dim)

    # Optimal scalar projection alpha = <k_l1, k_l> / (||k_l||^2 + eps)
    denom = np.sum(flat_l * flat_l, axis=-1, keepdims=True) + eps
    alpha_f32 = np.sum(flat_l1 * flat_l, axis=-1, keepdims=True) / denom
    alpha_f16 = alpha_f32.astype(np.float16)
    residual = flat_l1 - alpha_f16.astype(np.float32) * flat_l

    pad_dim = (-head_dim) % eff_group
    padded_dim = head_dim + pad_dim
    if pad_dim:
        residual = np.pad(residual, ((0, 0), (0, pad_dim)), mode="constant")

    n_rows = residual.shape[0]
    n_groups = padded_dim // eff_group
    grouped = residual.reshape(n_rows, n_groups, eff_group)

    r_min = np.min(grouped, axis=-1)
    r_max = np.max(grouped, axis=-1)
    qmax = float((1 << bits) - 1)  # 3.0 for 2-bit
    scales_f16 = np.maximum((r_max - r_min) / qmax, 1e-6).astype(np.float16)
    zps_f16 = r_min.astype(np.float16)

    scales_f32 = np.maximum(scales_f16.astype(np.float32), 1e-7)
    zps_f32 = zps_f16.astype(np.float32)
    q = np.rint((grouped - zps_f32[..., None]) / scales_f32[..., None])
    q = np.clip(q, 0.0, qmax).astype(np.uint8)
    packed = _pack_2bit(q)

    return CrossLayerDeltaEncoded(
        base_k_l=arr_l.copy(),
        alpha=alpha_f16.reshape(*orig_shape[:-1], 1),
        packed_codes=packed,
        scales=scales_f16,
        zero_points=zps_f16,
        shape=orig_shape,
        dtype=orig_dtype,
        bits=bits,
        group_size=eff_group,
        padded_dim=padded_dim,
        was_torch=was_torch_l,
        ref_tensor=ref_l,
    )


def cross_layer_delta_decode(encoded: CrossLayerDeltaEncoded) -> Tuple[Any, Any]:
    """Decode ``CrossLayerDeltaEncoded`` back into ``(k_l, k_l1_hat)``."""
    head_dim = encoded.shape[-1]
    n_rows = int(np.prod(encoded.shape[:-1]))
    flat_l = np.ascontiguousarray(encoded.base_k_l, dtype=np.float32).reshape(n_rows, head_dim)
    alpha = encoded.alpha.astype(np.float32).reshape(n_rows, 1)

    q = _unpack_2bit(encoded.packed_codes, encoded.group_size).astype(np.float32)
    scales = encoded.scales.astype(np.float32)[..., None]
    zps = encoded.zero_points.astype(np.float32)[..., None]
    res_hat = (q * scales + zps).reshape(n_rows, encoded.padded_dim)[:, :head_dim]

    k_l1_hat = (alpha * flat_l + res_hat).reshape(encoded.shape).astype(encoded.dtype, copy=False)
    k_l_out = encoded.base_k_l.astype(encoded.dtype, copy=False)
    return (
        _from_numpy_like(k_l_out, encoded.was_torch, encoded.ref_tensor),
        _from_numpy_like(k_l1_hat, encoded.was_torch, encoded.ref_tensor),
    )


# ---------------------------------------------------------------------------
# Attention-Weighted Mass-Preserving KV Token Merging (CaM)
# ---------------------------------------------------------------------------

def merge_evicted_kv(
    keys: Any,
    values: Any,
    keep: int,
    attn_scores: Optional[Any] = None,
    merge_mode: str = "cam",
    eps: float = 1e-8,
) -> Tuple[Any, Any, Any]:
    """Merge evicted KV tokens into cosine-nearest surviving anchors (CaM).

    Preserves attention output mass by merging evicted values into their
    cosine-nearest surviving anchor ``s`` using attention-weighted averaging
    ``v'_s = (m_s v_s + sum_{e in C(s)} m_e v_e) / m'_s`` and emitting the
    exact log-mass bias ``delta_l_s = log(m'_s / m_s)`` for softmax scoring.

    Parameters
    ----------
    keys, values:
        Arrays/tensors of shape ``(B, H, T, D)`` or ``(H, T, D)``.
    keep:
        Number of surviving anchor tokens per head (``>= 1``).
    attn_scores:
        Optional non-negative attention importance mass of shape ``(B, H, T)``
        or ``(H, T)``. When omitted, the last ``keep`` positions serve as
        anchors (matching ``keep_last_kv``) with uniform unit mass.
    merge_mode:
        ``"cam"`` (mass-preserving value merge + log-mass bias) or ``"drop"``
        (pure eviction with zero bias).

    Returns
    -------
    (merged_keys, merged_values, log_mass_bias)
        Shapes match input rank with sequence dimension ``min(T, keep)``, and
        ``log_mass_bias`` has shape ``(B, H, K)`` or ``(H, K)``.
    """
    if keep < 1:
        raise ValueError("keep must be >= 1")
    if merge_mode not in ("cam", "drop"):
        raise ValueError(f"unsupported merge_mode: {merge_mode!r}")

    k_np, was_torch, ref_k = _to_numpy(keys)
    v_np, _, ref_v = _to_numpy(values)
    if k_np.shape != v_np.shape:
        raise ValueError(f"keys/values shape mismatch: {k_np.shape} vs {v_np.shape}")
    if k_np.ndim not in (3, 4):
        raise ValueError("keys and values must have shape (H, T, D) or (B, H, T, D)")

    squeezed_batch = k_np.ndim == 3
    if squeezed_batch:
        k_4d = k_np[None, ...]
        v_4d = v_np[None, ...]
    else:
        k_4d = k_np
        v_4d = v_np

    B, H, T, D = k_4d.shape
    orig_dtype = k_np.dtype

    if keep >= T:
        bias_shape = (H, T) if squeezed_batch else (B, H, T)
        zero_bias = np.zeros(bias_shape, dtype=np.float32)
        return (
            keys,
            values,
            _from_numpy_like(zero_bias, was_torch, ref_k),
        )

    if attn_scores is not None:
        scores_np, _, _ = _to_numpy(attn_scores)
        if squeezed_batch and scores_np.ndim == 2:
            scores_3d = scores_np[None, ...]
        elif not squeezed_batch and scores_np.ndim == 3:
            scores_3d = scores_np
        else:
            raise ValueError(f"attn_scores shape {scores_np.shape} incompatible with keys {k_np.shape}")
        scores_3d = np.maximum(np.asarray(scores_3d, dtype=np.float64), eps)
        use_score_selection = True
    else:
        scores_3d = np.ones((B, H, T), dtype=np.float64)
        use_score_selection = False

    k_f32 = np.ascontiguousarray(k_4d, dtype=np.float32)
    v_f32 = np.ascontiguousarray(v_4d, dtype=np.float32)

    out_k = np.empty((B, H, keep, D), dtype=np.float32)
    out_v = np.empty((B, H, keep, D), dtype=np.float32)
    out_bias = np.zeros((B, H, keep), dtype=np.float32)

    for b in range(B):
        for h in range(H):
            k_bh = k_f32[b, h]         # (T, D)
            v_bh = v_f32[b, h]         # (T, D)
            m_bh = scores_3d[b, h]     # (T,)

            if use_score_selection:
                # Select top-`keep` anchors by attention mass, sorted chronologically.
                top_idx = np.argpartition(m_bh, T - keep)[T - keep:]
                keep_idx = np.sort(top_idx)
            else:
                keep_idx = np.arange(T - keep, T, dtype=np.int64)

            k_keep = k_bh[keep_idx]    # (K, D)
            v_keep = v_bh[keep_idx]    # (K, D)
            out_k[b, h] = k_keep

            if merge_mode == "drop":
                out_v[b, h] = v_keep
                continue

            evict_mask = np.ones(T, dtype=bool)
            evict_mask[keep_idx] = False
            evict_idx = np.flatnonzero(evict_mask)

            k_evict = k_bh[evict_idx]  # (E, D)
            v_evict = v_bh[evict_idx]  # (E, D)
            m_keep = m_bh[keep_idx]    # (K,)
            m_evict = m_bh[evict_idx]  # (E,)

            # Cosine-nearest surviving anchor for each evicted token.
            u_keep = k_keep / np.maximum(np.linalg.norm(k_keep, axis=-1, keepdims=True), eps)
            u_evict = k_evict / np.maximum(np.linalg.norm(k_evict, axis=-1, keepdims=True), eps)
            sim = u_evict @ u_keep.T   # (E, K)
            nearest = np.argmax(sim, axis=-1)  # (E,)

            # Accumulate merged mass m'_s and weighted values m_e * v_e per anchor.
            merged_mass = m_keep.copy()
            np.add.at(merged_mass, nearest, m_evict)

            weighted_v = v_keep.astype(np.float64) * m_keep[:, None]
            np.add.at(weighted_v, nearest, v_evict.astype(np.float64) * m_evict[:, None])

            out_v[b, h] = (weighted_v / np.maximum(merged_mass[:, None], eps)).astype(np.float32)
            out_bias[b, h] = np.log(np.maximum(merged_mass, eps) / np.maximum(m_keep, eps)).astype(np.float32)

    if squeezed_batch:
        out_k = out_k[0]
        out_v = out_v[0]
        out_bias = out_bias[0]

    out_k = out_k.astype(orig_dtype, copy=False)
    out_v = out_v.astype(orig_dtype, copy=False)
    return (
        _from_numpy_like(out_k, was_torch, ref_k),
        _from_numpy_like(out_v, was_torch, ref_v),
        _from_numpy_like(out_bias, was_torch, ref_k),
    )


def cam_attention(
    query: Any,
    keys: Any,
    values: Any,
    log_mass_bias: Optional[Any] = None,
    scale: Optional[float] = None,
) -> Any:
    """Scaled dot-product attention with optional CaM log-mass bias ``delta_l``."""
    q_np, was_torch, ref_q = _to_numpy(query)
    k_np, _, _ = _to_numpy(keys)
    v_np, _, _ = _to_numpy(values)

    q_f = np.asarray(q_np, dtype=np.float64)
    k_f = np.asarray(k_np, dtype=np.float64)
    v_f = np.asarray(v_np, dtype=np.float64)
    d = q_f.shape[-1]
    inv_sqrt_d = (1.0 / np.sqrt(float(d))) if scale is None else float(scale)

    logits = np.matmul(q_f, np.swapaxes(k_f, -1, -2)) * inv_sqrt_d
    if log_mass_bias is not None:
        b_np, _, _ = _to_numpy(log_mass_bias)
        b_f = np.asarray(b_np, dtype=np.float64)
        logits = logits + b_f[..., None, :]
    logits = logits - np.max(logits, axis=-1, keepdims=True)
    weights = np.exp(logits)
    weights = weights / np.maximum(np.sum(weights, axis=-1, keepdims=True), 1e-12)
    out = np.matmul(weights, v_f).astype(q_np.dtype, copy=False)
    return _from_numpy_like(out, was_torch, ref_q)


# ---------------------------------------------------------------------------
# Per-Head Dynamic Ada-KV Budget Allocator & Zero-Padding CSR Ragged Cache
# ---------------------------------------------------------------------------

def allocate_adakv_budgets(
    attn_scores: Any,
    avg_keep: float,
    min_keep: int = 1,
) -> np.ndarray:
    """Solve exact O(H*T) global top-mass per-head budget allocation (Ada-KV).

    Given per-head attention scores of shape ``(H, T)`` (or ``(B, H, T)``,
    averaged over batch), allocates integer budgets ``b_h >= min_keep`` with
    ``sum_h b_h == round(H * avg_keep)`` that globally maximize total retained
    attention mass across all heads.
    """
    scores_np, _, _ = _to_numpy(attn_scores)
    if scores_np.ndim == 3:
        scores_2d = np.mean(scores_np, axis=0, dtype=np.float64)
    elif scores_np.ndim == 2:
        scores_2d = np.asarray(scores_np, dtype=np.float64)
    else:
        raise ValueError(f"attn_scores must be 2D (H, T) or 3D (B, H, T), got {scores_np.shape}")

    H, T = scores_2d.shape
    if min_keep < 0 or min_keep > T:
        raise ValueError(f"min_keep={min_keep} must be in [0, T={T}]")

    total_budget = int(round(H * float(avg_keep)))
    min_total = H * min_keep
    max_total = H * T
    total_budget = max(min_total, min(max_total, total_budget))

    budgets = np.full(H, min_keep, dtype=np.int64)
    remaining = total_budget - min_total
    if remaining == 0:
        return budgets
    if total_budget == max_total:
        return np.full(H, T, dtype=np.int64)

    # Reserve each head's top `min_keep` tokens in O(T) via argpartition,
    # then collect all remaining H*(T - min_keep) candidates and select the
    # exact global top-`remaining` in O(H*T) via a single argpartition.
    rem_per_head = T - min_keep
    pool_scores = np.empty(H * rem_per_head, dtype=np.float64)
    pool_heads = np.repeat(np.arange(H, dtype=np.int64), rem_per_head)

    for h in range(H):
        row = scores_2d[h]
        if min_keep > 0:
            part = np.argpartition(row, rem_per_head)
            rem_vals = row[part[:rem_per_head]]
        else:
            rem_vals = row
        pool_scores[h * rem_per_head : (h + 1) * rem_per_head] = rem_vals

    pool_n = pool_scores.size
    if remaining >= pool_n:
        budgets[:] = T
        return budgets

    top_flat = np.argpartition(pool_scores, pool_n - remaining)[pool_n - remaining:]
    extra_per_head = np.bincount(pool_heads[top_flat], minlength=H)
    budgets += extra_per_head
    return budgets


@dataclass
class AdaKVCache:
    """Zero-padding CSR ragged KV cache for per-head dynamic Ada-KV budgets.

    Each head ``h`` owns the contiguous slice ``[indptr[h], indptr[h + 1])``
    inside ``keys``, ``values``, and ``positions`` with zero padding elements.
    """

    indptr: np.ndarray        # (H + 1,) int64 CSR offsets
    keys: np.ndarray          # (total_kept, D) contiguous keys
    values: np.ndarray        # (total_kept, D) contiguous values
    positions: np.ndarray     # (total_kept,) int64 original token positions
    head_budgets: np.ndarray  # (H,) int64 per-head kept counts
    num_heads: int
    head_dim: int
    was_torch: bool = False
    ref_tensor: Any = None

    @classmethod
    def from_dense(
        cls,
        keys: Any,
        values: Any,
        attn_scores: Any,
        avg_keep: float,
        min_keep: int = 1,
    ) -> "AdaKVCache":
        """Pack dense ``(H, T, D)`` (or ``(1, H, T, D)``) KV tensors into CSR."""
        k_np, was_torch, ref_k = _to_numpy(keys)
        v_np, _, _ = _to_numpy(values)
        s_np, _, _ = _to_numpy(attn_scores)

        if k_np.ndim == 4:
            if k_np.shape[0] != 1:
                raise ValueError("AdaKVCache.from_dense supports batch size 1 or unbatched (H, T, D)")
            k_np = k_np[0]
            v_np = v_np[0]
        if s_np.ndim == 3:
            if s_np.shape[0] != 1:
                s_np = np.mean(s_np, axis=0)
            else:
                s_np = s_np[0]

        if k_np.shape != v_np.shape or k_np.ndim != 3:
            raise ValueError(f"expected matching (H, T, D) tensors, got {k_np.shape} and {v_np.shape}")
        H, T, D = k_np.shape
        if s_np.shape != (H, T):
            raise ValueError(f"expected attn_scores shape ({H}, {T}), got {s_np.shape}")

        budgets = allocate_adakv_budgets(s_np, avg_keep=avg_keep, min_keep=min_keep)
        indptr = np.zeros(H + 1, dtype=np.int64)
        np.cumsum(budgets, out=indptr[1:])
        total_kept = int(indptr[-1])

        csr_k = np.empty((total_kept, D), dtype=k_np.dtype)
        csr_v = np.empty((total_kept, D), dtype=v_np.dtype)
        csr_pos = np.empty((total_kept,), dtype=np.int64)

        for h in range(H):
            k_h = int(budgets[h])
            start = int(indptr[h])
            end = int(indptr[h + 1])
            if k_h == 0:
                continue
            if k_h >= T:
                sel = np.arange(T, dtype=np.int64)
            else:
                part = np.argpartition(s_np[h], T - k_h)[T - k_h:]
                sel = np.sort(part)
            csr_k[start:end] = k_np[h, sel]
            csr_v[start:end] = v_np[h, sel]
            csr_pos[start:end] = sel

        return cls(
            indptr=indptr,
            keys=csr_k,
            values=csr_v,
            positions=csr_pos,
            head_budgets=budgets,
            num_heads=H,
            head_dim=D,
            was_torch=was_torch,
            ref_tensor=ref_k,
        )

    @property
    def total_kept(self) -> int:
        return int(self.indptr[-1])

    @property
    def nbytes(self) -> int:
        return int(self.keys.nbytes + self.values.nbytes + self.indptr.nbytes + self.positions.nbytes)

    @property
    def padded_kv_nbytes(self) -> int:
        max_b = int(np.max(self.head_budgets)) if self.head_budgets.size else 0
        return int(self.num_heads * max_b * self.head_dim * (self.keys.itemsize + self.values.itemsize))

    @property
    def padding_savings_ratio(self) -> float:
        kv_only = max(1, int(self.keys.nbytes + self.values.nbytes))
        return float(self.padded_kv_nbytes) / float(kv_only)

    def head_slice(self, head_idx: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return zero-copy ``(k_h, v_h, pos_h)`` views for head ``head_idx``."""
        start = int(self.indptr[head_idx])
        end = int(self.indptr[head_idx + 1])
        return self.keys[start:end], self.values[start:end], self.positions[start:end]

    def attention(self, query: Any, scale: Optional[float] = None) -> Any:
        """Compute exact per-head ragged SDPA over the CSR KV cache."""
        q_np, q_torch, ref_q = _to_numpy(query)
        squeezed_batch = False
        if q_np.ndim == 4:
            if q_np.shape[0] != 1:
                raise ValueError("AdaKVCache.attention supports batch size 1 or (H, Q, D)")
            q_3d = q_np[0]
            squeezed_batch = True
        elif q_np.ndim == 3:
            q_3d = q_np
        elif q_np.ndim == 2:
            # Single query token per head: (H, D) -> (H, 1, D)
            q_3d = q_np[:, None, :]
        else:
            raise ValueError(f"unsupported query shape {q_np.shape}")

        H, Q, D = q_3d.shape
        if H != self.num_heads or D != self.head_dim:
            raise ValueError(f"query shape {q_3d.shape} does not match cache ({self.num_heads}, *, {self.head_dim})")

        inv_sqrt_d = (1.0 / np.sqrt(float(D))) if scale is None else float(scale)
        out = np.zeros((H, Q, D), dtype=np.float32)

        for h in range(H):
            k_h, v_h, _ = self.head_slice(h)
            if k_h.shape[0] == 0:
                continue
            q_h = q_3d[h].astype(np.float64)
            logits = (q_h @ k_h.astype(np.float64).T) * inv_sqrt_d
            logits -= np.max(logits, axis=-1, keepdims=True)
            w = np.exp(logits)
            w /= np.maximum(np.sum(w, axis=-1, keepdims=True), 1e-12)
            out[h] = (w @ v_h.astype(np.float64)).astype(np.float32)

        if q_np.ndim == 2:
            out = out[:, 0, :]
        elif squeezed_batch:
            out = out[None, ...]
        out = out.astype(q_np.dtype, copy=False)
        return _from_numpy_like(out, q_torch, ref_q)
