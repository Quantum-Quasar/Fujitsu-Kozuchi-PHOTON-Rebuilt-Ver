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
# TransMLA GQA -> MLA Low-Rank KV Compression (Meng et al., NeurIPS 2025
# Spotlight, arXiv:2502.07864) & CacheBlend / EPIC Selective Non-Prefix KV
# Recomputation (Yao et al., EuroSys 2025, arXiv:2405.16444; Hu et al.,
# ICML 2025, arXiv:2410.15332).
# ---------------------------------------------------------------------------
from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np


def _is_torch_tensor(x) -> bool:
    return type(x).__module__.split(".")[0] == "torch"


def _to_numpy(x) -> np.ndarray:
    if _is_torch_tensor(x):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _flatten_tokens(arr: np.ndarray) -> tuple[np.ndarray, tuple[int, ...]]:
    """Flatten (N, D), (B, T, D), or (B, H, T, d_h) into 2D (num_tokens, feat_dim)."""
    if arr.ndim == 2:
        return arr, arr.shape
    if arr.ndim == 3:
        b, t, d = arr.shape
        return arr.reshape(b * t, d), arr.shape
    if arr.ndim == 4:
        b, h, t, dh = arr.shape
        return np.transpose(arr, (0, 2, 1, 3)).reshape(b * t, h * dh), arr.shape
    raise ValueError(f"expected 2D, 3D, or 4D KV array, got shape {arr.shape}")


@dataclass
class TransMLAProjection:
    """Joint low-rank SVD factorization of concatenated [K; V] into shared MLA latents."""

    w_dkv: np.ndarray  # (key_dim + value_dim, latent_dim)
    w_uk: np.ndarray   # (latent_dim, key_dim)
    w_uv: np.ndarray   # (latent_dim, value_dim)
    latent_dim: int
    key_dim: int
    value_dim: int
    explained_variance_ratio: float
    singular_values: np.ndarray


def transmla_fit_projection(keys, values, latent_dim: int) -> TransMLAProjection:
    """Fit a TransMLA joint low-rank KV projection via truncated SVD of [K; V].

    Given calibration keys ``K`` and values ``V``, computes the Eckart-Young optimal
    shared latent subspace ``c_t = [k_t; v_t] @ W_DKV`` (dimension ``latent_dim``)
    along with up-projection matrices ``W_UK`` and ``W_UV`` such that
    ``k_hat = c_t @ W_UK`` and ``v_hat = c_t @ W_UV``.
    """
    if latent_dim < 1:
        raise ValueError("latent_dim must be >= 1")

    k_np = _to_numpy(keys).astype(np.float64, copy=False)
    v_np = _to_numpy(values).astype(np.float64, copy=False)
    k_2d, _ = _flatten_tokens(k_np)
    v_2d, _ = _flatten_tokens(v_np)

    if k_2d.shape[0] != v_2d.shape[0]:
        raise ValueError(
            f"keys and values must have the same token count ({k_2d.shape[0]} vs {v_2d.shape[0]})"
        )
    if k_2d.shape[0] == 0:
        raise ValueError("keys and values must be non-empty")

    key_dim = k_2d.shape[1]
    value_dim = v_2d.shape[1]
    kv = np.concatenate((k_2d, v_2d), axis=1)

    _, s, vt = np.linalg.svd(kv, full_matrices=False)
    rank = min(int(latent_dim), vt.shape[0])
    vt_r = vt[:rank, :]

    total_energy = float(np.sum(s * s))
    kept_energy = float(np.sum(s[:rank] * s[:rank]))
    explained = kept_energy / total_energy if total_energy > 0.0 else 1.0

    w_dkv = np.ascontiguousarray(vt_r.T, dtype=np.float32)
    w_uk = np.ascontiguousarray(vt_r[:, :key_dim], dtype=np.float32)
    w_uv = np.ascontiguousarray(vt_r[:, key_dim:], dtype=np.float32)

    return TransMLAProjection(
        w_dkv=w_dkv,
        w_uk=w_uk,
        w_uv=w_uv,
        latent_dim=rank,
        key_dim=key_dim,
        value_dim=value_dim,
        explained_variance_ratio=explained,
        singular_values=s.astype(np.float32),
    )


class TransMLACache:
    """Low-rank Multi-Head Latent Attention KV cache (pure NumPy + optional torch).

    Stores only the shared compressed latent vector ``c_t`` of dimension ``latent_dim``
    per token rather than separate full-width ``K`` and ``V`` tensors, achieving
    ``1 - latent_dim / (key_dim + value_dim)`` KV memory reduction (~69-72% when
    ``latent_dim ~= 0.30 * (key_dim + value_dim)``).
    """

    def __init__(
        self,
        projection: TransMLAProjection,
        dtype: np.dtype | type = np.float32,
    ):
        self.projection = projection
        self.dtype = np.dtype(dtype)
        self._latents = np.empty((0, projection.latent_dim), dtype=self.dtype)

    @classmethod
    def from_calibration(
        cls,
        keys,
        values,
        latent_dim: int,
        dtype: np.dtype | type = np.float32,
    ) -> "TransMLACache":
        proj = transmla_fit_projection(keys, values, latent_dim)
        return cls(proj, dtype=dtype)

    def __len__(self) -> int:
        return int(self._latents.shape[0])

    @property
    def latents(self) -> np.ndarray:
        return self._latents

    def clear(self) -> None:
        self._latents = np.empty((0, self.projection.latent_dim), dtype=self.dtype)

    def append(self, keys, values) -> np.ndarray:
        """Compress ``[keys; values]`` into shared latents and append to the cache."""
        k_2d, _ = _flatten_tokens(_to_numpy(keys))
        v_2d, _ = _flatten_tokens(_to_numpy(values))
        if k_2d.shape[0] != v_2d.shape[0]:
            raise ValueError("keys and values must have the same number of tokens")
        if k_2d.shape[1] != self.projection.key_dim or v_2d.shape[1] != self.projection.value_dim:
            raise ValueError(
                f"expected dims ({self.projection.key_dim}, {self.projection.value_dim}), "
                f"got ({k_2d.shape[1]}, {v_2d.shape[1]})"
            )
        kv = np.concatenate((k_2d, v_2d), axis=1).astype(np.float32, copy=False)
        c = (kv @ self.projection.w_dkv).astype(self.dtype, copy=False)
        if self._latents.shape[0] == 0:
            self._latents = np.ascontiguousarray(c)
        else:
            self._latents = np.concatenate((self._latents, c), axis=0)
        return c

    def reconstruct(self, as_torch: bool = False):
        """Reconstruct ``(K_hat, V_hat)`` from the stored compressed latents."""
        c_f32 = self._latents.astype(np.float32, copy=False)
        k_hat = (c_f32 @ self.projection.w_uk).astype(self.dtype, copy=False)
        v_hat = (c_f32 @ self.projection.w_uv).astype(self.dtype, copy=False)
        if as_torch:
            import torch  # pragma: no cover

            return torch.from_numpy(k_hat), torch.from_numpy(v_hat)
        return k_hat, v_hat

    def memory_bytes(self) -> int:
        """Actual byte footprint of the stored compressed latents."""
        return int(self._latents.nbytes)

    def uncompressed_bytes(self) -> int:
        """Byte footprint that uncompressed ``(K, V)`` would require at the same dtype."""
        seq_len = int(self._latents.shape[0])
        width = self.projection.key_dim + self.projection.value_dim
        return seq_len * width * self.dtype.itemsize

    def compression_ratio(self) -> float:
        mem = self.memory_bytes()
        return float(self.uncompressed_bytes()) / float(mem) if mem > 0 else 0.0

    def memory_reduction(self) -> float:
        raw = self.uncompressed_bytes()
        return 1.0 - (float(self.memory_bytes()) / float(raw)) if raw > 0 else 0.0


def select_cacheblend_recompute_indices(
    k_cached,
    k_recomputed_layer0,
    recompute_ratio: float = 0.15,
    epic_boundary_indices: Sequence[int] | None = None,
):
    """Select the top-r% High-KV-Deviation (HKVD) token indices for CacheBlend / EPIC.

    Compares precomputed isolated-chunk keys ``k_cached`` against cross-chunk
    recomputed layer-0 keys ``k_recomputed_layer0`` and returns the sorted 1D
    indices of the top ``recompute_ratio`` tokens with largest L2 key deviation.

    Supports 2D ``(T, D)``, 3D ``(H, T, D_h)``, and 4D ``(B, H, T, D_h)`` inputs
    in NumPy or PyTorch.
    """
    if not (0.0 <= recompute_ratio <= 1.0):
        raise ValueError("recompute_ratio must be in [0.0, 1.0]")

    return_torch = _is_torch_tensor(k_cached) or _is_torch_tensor(k_recomputed_layer0)
    kc = _to_numpy(k_cached).astype(np.float64, copy=False)
    kr = _to_numpy(k_recomputed_layer0).astype(np.float64, copy=False)
    if kc.shape != kr.shape:
        raise ValueError(f"k_cached shape {kc.shape} does not match k_recomputed_layer0 {kr.shape}")

    if kc.ndim == 2:
        seq_len = kc.shape[0]
        diff_sq = np.sum((kr - kc) ** 2, axis=1)
    elif kc.ndim == 3:
        seq_len = kc.shape[1]
        diff_sq = np.sum((kr - kc) ** 2, axis=(0, 2))
    elif kc.ndim == 4:
        seq_len = kc.shape[2]
        diff_sq = np.sum((kr - kc) ** 2, axis=(0, 1, 3))
    else:
        raise ValueError(f"expected 2D, 3D, or 4D key tensor, got ndim={kc.ndim}")

    if seq_len == 0 or recompute_ratio == 0.0:
        out = np.empty((0,), dtype=np.int64)
    else:
        k = min(seq_len, max(1, int(math.ceil(recompute_ratio * seq_len - 1e-12))))
        scores = diff_sq.copy()
        if epic_boundary_indices is not None:
            boost = float(np.max(scores)) + 1.0 if scores.size > 0 else 1.0
            for idx in epic_boundary_indices:
                if 0 <= int(idx) < seq_len:
                    scores[int(idx)] += boost
        # Stable descending argsort so ties break deterministically by token index.
        order = np.argsort(-scores, kind="mergesort")
        out = np.sort(order[:k]).astype(np.int64)

    if return_torch:
        import torch  # pragma: no cover

        return torch.from_numpy(out)
    return out


def apply_cacheblend_selective_update(k_cached, v_cached, k_recomputed, v_recomputed, indices):
    """Splice recomputed KV states at ``indices`` into cached KV states."""
    idx = _to_numpy(indices).astype(np.int64, copy=False)
    k_out = _to_numpy(k_cached).copy()
    v_out = _to_numpy(v_cached).copy()
    kr = _to_numpy(k_recomputed)
    vr = _to_numpy(v_recomputed)

    if k_out.ndim == 2:
        k_out[idx, :] = kr[idx, :]
        v_out[idx, :] = vr[idx, :]
    elif k_out.ndim == 3:
        k_out[:, idx, :] = kr[:, idx, :]
        v_out[:, idx, :] = vr[:, idx, :]
    elif k_out.ndim == 4:
        k_out[:, :, idx, :] = kr[:, :, idx, :]
        v_out[:, :, idx, :] = vr[:, :, idx, :]
    else:
        raise ValueError(f"unsupported KV ndim={k_out.ndim}")
    return k_out, v_out
