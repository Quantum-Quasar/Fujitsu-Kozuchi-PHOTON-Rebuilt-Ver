"""Optional decoder/encoder-side adapters (LoRA, VeRA, SVFT). Base GGUF weights stay untouched."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

AdapterType = Literal["lora", "vera", "svft"]


@dataclass
class LoRAConfig:
    rank: int = 8
    alpha: float = 16.0
    target_modules: tuple[str, ...] = ("q_proj", "v_proj", "k_proj", "o_proj")
    dropout: float = 0.0


@dataclass
class AdapterConfig:
    """Unified adapter configuration supporting LoRA, VeRA, and SVFT."""

    adapter_type: AdapterType = "lora"
    rank: int = 8
    alpha: float = 16.0
    target_modules: tuple[str, ...] = ("q_proj", "v_proj", "k_proj", "o_proj")
    dropout: float = 0.0
    vera_rank: int = 256
    vera_seed: int = 42
    vera_d_init: float = 0.1
    svft_k: int = 16
    svft_bandwidth: int = 1

    def __post_init__(self) -> None:
        if self.adapter_type not in ("lora", "vera", "svft"):
            raise ValueError(f"unsupported adapter_type: {self.adapter_type!r}")
        if self.rank < 1:
            raise ValueError("rank must be >= 1")
        if self.vera_rank < 1:
            raise ValueError("vera_rank must be >= 1")
        if self.svft_k < 1:
            raise ValueError("svft_k must be >= 1")
        if self.svft_bandwidth < 0:
            raise ValueError("svft_bandwidth must be >= 0")

    def estimate_trainable_params(
        self,
        in_features: int,
        out_features: int,
        num_layers: int = 1,
        modules_per_layer: int = 1,
    ) -> int:
        """Estimate total trainable scalar parameters across adapted linear projections."""
        if in_features < 1 or out_features < 1:
            raise ValueError("in_features and out_features must be >= 1")
        if num_layers < 1 or modules_per_layer < 1:
            raise ValueError("num_layers and modules_per_layer must be >= 1")
        if self.adapter_type == "lora":
            per_proj = self.rank * (in_features + out_features)
        elif self.adapter_type == "vera":
            # Only scaling vectors lambda_d (vera_rank) and lambda_b (out_features) are trained;
            # shared frozen random matrices A, B contribute 0 trainable parameters.
            per_proj = self.vera_rank + out_features
        else:
            k = min(self.svft_k, in_features, out_features)
            bw = min(self.svft_bandwidth, k - 1)
            per_proj = k + 2 * sum(k - offset for offset in range(1, bw + 1))
        return int(per_proj * num_layers * modules_per_layer)


class SharedBasisRegistry:
    """Process-local cache of shared frozen random projection pairs (A, B) for VeRA.

    Layers with matching ``(in_features, out_features, rank, seed)`` share the exact
    same immutable basis arrays/tensors instead of allocating per-layer weights.
    """

    def __init__(self) -> None:
        self._numpy_cache: dict[tuple[int, int, int, int, str], tuple[np.ndarray, np.ndarray]] = {}
        self._torch_cache: dict[tuple[int, int, int, int, str, str], tuple] = {}

    def get_numpy(
        self,
        in_features: int,
        out_features: int,
        rank: int,
        seed: int = 42,
        dtype: np.dtype | type = np.float32,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return cached read-only ``(A, B)`` with shapes ``(rank, in_features)`` and ``(out_features, rank)``."""
        if in_features < 1 or out_features < 1 or rank < 1:
            raise ValueError("in_features, out_features, and rank must be >= 1")
        np_dtype = np.dtype(dtype)
        key = (int(in_features), int(out_features), int(rank), int(seed), np_dtype.str)
        cached = self._numpy_cache.get(key)
        if cached is not None:
            return cached
        rng = np.random.default_rng(seed)
        bound_a = np.sqrt(3.0 / float(in_features))
        bound_b = np.sqrt(3.0 / float(rank))
        a = rng.uniform(-bound_a, bound_a, size=(rank, in_features)).astype(np_dtype)
        b = rng.uniform(-bound_b, bound_b, size=(out_features, rank)).astype(np_dtype)
        a.setflags(write=False)
        b.setflags(write=False)
        self._numpy_cache[key] = (a, b)
        return a, b

    def get_torch(
        self,
        in_features: int,
        out_features: int,
        rank: int,
        seed: int = 42,
        device=None,
        dtype=None,
    ):
        """Return cached frozen Torch ``(A, B)`` tensors matching ``get_numpy`` values."""
        import torch

        dev = torch.device(device) if device is not None else torch.device("cpu")
        dt = dtype if dtype is not None else torch.float32
        key = (int(in_features), int(out_features), int(rank), int(seed), str(dev), str(dt))
        cached = self._torch_cache.get(key)
        if cached is not None:
            return cached
        a_np, b_np = self.get_numpy(in_features, out_features, rank, seed=seed, dtype=np.float32)
        a_t = torch.from_numpy(np.array(a_np, copy=True)).to(device=dev, dtype=dt)
        b_t = torch.from_numpy(np.array(b_np, copy=True)).to(device=dev, dtype=dt)
        a_t.requires_grad_(False)
        b_t.requires_grad_(False)
        self._torch_cache[key] = (a_t, b_t)
        return a_t, b_t

    def clear(self) -> None:
        self._numpy_cache.clear()
        self._torch_cache.clear()

    def __len__(self) -> int:
        return len(self._numpy_cache) + len(self._torch_cache)


def vera_delta_weight(
    A: np.ndarray,
    B: np.ndarray,
    lambda_d: np.ndarray,
    lambda_b: np.ndarray,
) -> np.ndarray:
    """Compute VeRA weight update ``diag(lambda_b) @ B @ diag(lambda_d) @ A`` in pure NumPy.

    Shapes:
      - ``A``: ``(rank, in_features)``
      - ``B``: ``(out_features, rank)``
      - ``lambda_d``: ``(rank,)``
      - ``lambda_b``: ``(out_features,)``
    Returns ``(out_features, in_features)``.
    """
    if A.ndim != 2 or B.ndim != 2:
        raise ValueError("A and B must be 2D matrices")
    rank, _in_f = A.shape
    out_f, rank_b = B.shape
    if rank != rank_b:
        raise ValueError(f"rank mismatch: A has {rank}, B has {rank_b}")
    if lambda_d.shape != (rank,):
        raise ValueError(f"lambda_d shape {lambda_d.shape} != ({rank},)")
    if lambda_b.shape != (out_f,):
        raise ValueError(f"lambda_b shape {lambda_b.shape} != ({out_f},)")
    scaled_b = (lambda_b[:, None] * B) * lambda_d[None, :]
    return scaled_b @ A


def svft_banded_indices(k: int, bandwidth: int) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(rows, cols)`` indices for a ``k x k`` banded matrix with half-width ``bandwidth``."""
    if k < 1:
        raise ValueError("k must be >= 1")
    if bandwidth < 0:
        raise ValueError("bandwidth must be >= 0")
    bw = min(int(bandwidth), k - 1)
    rows: list[int] = []
    cols: list[int] = []
    for offset in range(-bw, bw + 1):
        if offset >= 0:
            for r in range(k - offset):
                rows.append(r)
                cols.append(r + offset)
        else:
            for c in range(k + offset):
                rows.append(c - offset)
                cols.append(c)
    return np.asarray(rows, dtype=np.int64), np.asarray(cols, dtype=np.int64)


def svft_banded_matrix(coeffs: np.ndarray, k: int, bandwidth: int) -> np.ndarray:
    """Materialize a ``(k, k)`` sparse-banded matrix ``M`` from 1D trainable coefficients."""
    rows, cols = svft_banded_indices(k, bandwidth)
    arr = np.asarray(coeffs)
    if arr.ndim != 1 or arr.shape[0] != rows.shape[0]:
        raise ValueError(
            f"coeffs length {arr.shape} does not match banded size ({rows.shape[0]},) "
            f"for k={k}, bandwidth={bandwidth}"
        )
    mat = np.zeros((k, k), dtype=arr.dtype)
    mat[rows, cols] = arr
    return mat


def svft_delta_weight(
    U: np.ndarray,
    Vt: np.ndarray,
    coeffs: np.ndarray,
    bandwidth: int,
) -> np.ndarray:
    """Compute SVFT weight update ``U @ M @ Vt`` where ``M`` is ``(k, k)`` banded."""
    if U.ndim != 2 or Vt.ndim != 2:
        raise ValueError("U and Vt must be 2D matrices")
    k = U.shape[1]
    if Vt.shape[0] != k:
        raise ValueError(f"singular rank mismatch: U has {k}, Vt has {Vt.shape[0]}")
    m = svft_banded_matrix(coeffs, k, bandwidth).astype(U.dtype, copy=False)
    return (U @ m) @ Vt


def describe_phase3(config: LoRAConfig | AdapterConfig | None = None) -> dict:
    """Return a declarative Phase 3 plan without mutating any model weights."""
    config = config or LoRAConfig()
    adapter_type = getattr(config, "adapter_type", "lora")
    if adapter_type == "lora" and not 1 <= config.rank <= 64:
        raise ValueError("Phase 3 LoRA rank should stay small (1–64)")
    plan = {
        "phase": 3,
        "status": "stub",
        "adapter_type": adapter_type,
        "rank": config.rank,
        "alpha": config.alpha,
        "target_modules": list(config.target_modules),
        "dropout": config.dropout,
        "storage": "separate LoRA file; GGUF backbone remains byte-identical",
        "note": "Enable only if Phase 2 encoder-only training is insufficient.",
    }
    if isinstance(config, AdapterConfig):
        plan["vera_rank"] = config.vera_rank
        plan["vera_seed"] = config.vera_seed
        plan["svft_k"] = config.svft_k
        plan["svft_bandwidth"] = config.svft_bandwidth
    return plan


def save_plan(path: Path, config: LoRAConfig | AdapterConfig | None = None) -> Path:
    import json

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(describe_phase3(config), indent=2) + "\n", encoding="utf-8")
    return path
