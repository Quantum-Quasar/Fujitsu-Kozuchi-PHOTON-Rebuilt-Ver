"""Monarch / Butterfly structured O(d * sqrt(d)) linear projections.

Implements:
- ``MonarchProjection``: Pure-NumPy block-diagonal butterfly / Monarch operator
  ``y = sum_{s=0}^{r-1} P L_s P^T R_s x`` for square (d = b1 * b2) and
  rectangular (d_in = b1 * b2, d_out = c1 * c2) matrices.
- ``MonarchChainProjection``: Multi-stage K-layer Monarch composition.
- ``project_to_monarch``: Exact closed-form Frobenius-optimal Block-SVD
  projection (Dao et al., ICML 2022, Theorem 1).
- ``factorize_sidecar_matrix`` / ``factorize_sidecar_dict``: Helpers to
  factorize trained PHOTON sidecar matrices (``converter_down/up``,
  ``chunk_down/up``, ``to_soft``, ``upper_decoder``, etc.) with exact
  Frobenius approximation error and FLOP/parameter compression reports.
- ``TorchMonarchLinear``: Optional ``torch.nn.Module`` wrapper when PyTorch is
  installed (pure NumPy works with zero ``torch`` dependency).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, Iterable, Mapping, Optional, Sequence, Tuple

import numpy as np

try:
    import torch
    from torch import nn
except ImportError as error:  # pragma: no cover - optional dependency
    torch = None
    nn = None
    _TORCH_IMPORT_ERROR = error
else:
    _TORCH_IMPORT_ERROR = None


def choose_balanced_factors(dim: int) -> Tuple[int, int]:
    """Return ``(b1, b2)`` with ``b1 * b2 == dim`` minimizing ``|b2 - b1|``."""
    if dim <= 0:
        raise ValueError(f"dimension must be positive, got {dim}")
    root = math.isqrt(dim)
    for b1 in range(root, 0, -1):
        if dim % b1 == 0:
            return b1, dim // b1
    return 1, dim  # pragma: no cover - unreachable for dim >= 1


@dataclass(frozen=True)
class MonarchCompressionReport:
    """Approximation error and parameter/FLOP compression metrics."""

    name: str
    shape: Tuple[int, int]
    b1: int
    b2: int
    c1: int
    c2: int
    rank: int
    dense_params: int
    monarch_params: int
    param_compression_ratio: float
    dense_flops: int
    monarch_flops: int
    flop_reduction_ratio: float
    frobenius_error: float
    relative_frobenius_error: float
    max_abs_error: float


class MonarchProjection:
    """Rank-r Monarch structured linear operator: ``y = sum_s P L_s P^T R_s x``.

    Weight layouts (matching ``src/photon_monarch_matmul.h``):
      - ``R``: shape ``(rank, b1, c2, b2)``
      - ``L``: shape ``(rank, c2, c1, b1)``
      - ``bias``: optional shape ``(c1 * c2,)``

    Entry-wise dense equivalence:
      ``W[m * c2 + k, i * b2 + j] = sum_s L[s, k, m, i] * R[s, i, k, j]``.
    """

    def __init__(
        self,
        R: np.ndarray,
        L: np.ndarray,
        bias: Optional[np.ndarray] = None,
    ) -> None:
        R_arr = np.asarray(R)
        L_arr = np.asarray(L)
        if R_arr.ndim == 3 and L_arr.ndim == 3:
            R_arr = R_arr[None, ...]
            L_arr = L_arr[None, ...]
        if R_arr.ndim != 4 or L_arr.ndim != 4:
            raise ValueError(
                f"Expected 3D or 4D R and L arrays, got R.ndim={R_arr.ndim}, L.ndim={L_arr.ndim}"
            )
        rank_r, b1, c2, b2 = R_arr.shape
        rank_l, c2_l, c1, b1_l = L_arr.shape
        if rank_r != rank_l or b1 != b1_l or c2 != c2_l:
            raise ValueError(
                f"Incompatible Monarch factor shapes: R={R_arr.shape}, L={L_arr.shape}"
            )
        if min(rank_r, b1, b2, c1, c2) <= 0:
            raise ValueError("All Monarch block dimensions and rank must be positive")

        self.R = np.ascontiguousarray(R_arr)
        self.L = np.ascontiguousarray(L_arr)
        self.rank = int(rank_r)
        self.b1 = int(b1)
        self.b2 = int(b2)
        self.c1 = int(c1)
        self.c2 = int(c2)
        self.d_in = self.b1 * self.b2
        self.d_out = self.c1 * self.c2

        if bias is not None:
            bias_arr = np.ascontiguousarray(bias)
            if bias_arr.shape != (self.d_out,):
                raise ValueError(
                    f"Expected bias shape ({self.d_out},), got {bias_arr.shape}"
                )
            self.bias: Optional[np.ndarray] = bias_arr
        else:
            self.bias = None

    @classmethod
    def random(
        cls,
        b1: int,
        b2: int,
        c1: Optional[int] = None,
        c2: Optional[int] = None,
        rank: int = 1,
        dtype: np.dtype = np.float32,
        rng: Optional[np.random.Generator] = None,
    ) -> "MonarchProjection":
        """Create a random Monarch projection with variance-preserving scaling."""
        c1 = b1 if c1 is None else c1
        c2 = b2 if c2 is None else c2
        gen = rng if rng is not None else np.random.default_rng()
        r_scale = 1.0 / math.sqrt(b2)
        l_scale = 1.0 / math.sqrt(b1 * rank)
        R = (gen.standard_normal((rank, b1, c2, b2)) * r_scale).astype(dtype)
        L = (gen.standard_normal((rank, c2, c1, b1)) * l_scale).astype(dtype)
        return cls(R, L)

    def param_count(self) -> int:
        count = int(self.R.size + self.L.size)
        if self.bias is not None:
            count += int(self.bias.size)
        return count

    def dense_param_count(self) -> int:
        count = self.d_out * self.d_in
        if self.bias is not None:
            count += self.d_out
        return count

    def compression_ratio(self) -> float:
        return self.dense_param_count() / float(self.param_count())

    def flop_count(self) -> int:
        """Multiply-add FLOPs per input vector (2 FLOPs per MAC)."""
        return 2 * int(self.R.size + self.L.size)

    def dense_flop_count(self) -> int:
        return 2 * self.d_out * self.d_in

    def flop_reduction(self) -> float:
        return self.dense_flop_count() / float(self.flop_count())

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Apply Monarch projection to ``x`` of shape ``(..., d_in)``."""
        x_arr = np.asarray(x)
        if x_arr.shape[-1] != self.d_in:
            raise ValueError(
                f"Expected trailing dimension {self.d_in}, got {x_arr.shape[-1]}"
            )
        lead_shape = x_arr.shape[:-1]
        flat = x_arr.reshape(-1, self.b1, self.b2)
        batch = flat.shape[0]
        # (b1, batch, b2)
        x_t = flat.transpose(1, 0, 2)
        out_dtype = np.result_type(x_arr.dtype, self.R.dtype, self.L.dtype)
        acc = np.zeros((batch, self.c1, self.c2), dtype=out_dtype)

        for s in range(self.rank):
            # Step 1: R_s x -> (b1, batch, c2), then P^T -> (c2, batch, b1)
            u = np.matmul(x_t, self.R[s].swapaxes(-1, -2))
            u_t = u.transpose(2, 1, 0)
            # Step 2: L_s u_t -> (c2, batch, c1), then P -> (batch, c1, c2)
            v = np.matmul(u_t, self.L[s].swapaxes(-1, -2))
            acc += v.transpose(1, 2, 0)

        out = acc.reshape(*lead_shape, self.d_out)
        if self.bias is not None:
            out = out + self.bias
        return out

    __call__ = forward

    def to_dense(self) -> np.ndarray:
        """Materialize the exact dense matrix ``W = sum_s P L_s P^T R_s``."""
        w4 = np.einsum("rkmi,rikj->mkij", self.L, self.R, optimize=True)
        return np.ascontiguousarray(w4.reshape(self.d_out, self.d_in))


class MonarchChainProjection:
    """Multi-stage K-layer Monarch composition: ``y = M_{K-1}(... M_0(x))``."""

    def __init__(self, stages: Sequence[MonarchProjection]) -> None:
        if not stages:
            raise ValueError("MonarchChainProjection requires at least one stage")
        for idx in range(1, len(stages)):
            if stages[idx - 1].d_out != stages[idx].d_in:
                raise ValueError(
                    f"Stage {idx - 1} d_out={stages[idx - 1].d_out} != "
                    f"stage {idx} d_in={stages[idx].d_in}"
                )
        self.stages = list(stages)
        self.d_in = self.stages[0].d_in
        self.d_out = self.stages[-1].d_out

    def param_count(self) -> int:
        return sum(s.param_count() for s in self.stages)

    def flop_count(self) -> int:
        return sum(s.flop_count() for s in self.stages)

    def forward(self, x: np.ndarray) -> np.ndarray:
        cur = x
        for stage in self.stages:
            cur = stage.forward(cur)
        return cur

    __call__ = forward

    def to_dense(self) -> np.ndarray:
        acc = self.stages[0].to_dense()
        for stage in self.stages[1:]:
            acc = stage.to_dense() @ acc
        return acc


def project_to_monarch(
    W: np.ndarray,
    b1: Optional[int] = None,
    b2: Optional[int] = None,
    c1: Optional[int] = None,
    c2: Optional[int] = None,
    rank: int = 1,
    bias: Optional[np.ndarray] = None,
) -> MonarchProjection:
    """Exact closed-form Frobenius-optimal Block-SVD projection (Dao et al. Theorem 1).

    Solves:
        min_{L, R} || W - sum_{s=0}^{r-1} P L_s P^T R_s ||_F^2

    by reshaping ``W`` into ``c2 * b1`` disjoint sub-blocks ``M^{(k, i)}`` of
    shape ``(c1, b2)`` where ``M^{(k, i)}[m, j] = W[m * c2 + k, i * b2 + j]``,
    computing the exact rank-``r`` truncated SVD of every sub-block in one
    batched call, and symmetrically splitting singular values ``sqrt(sigma)``
    between ``L`` and ``R``.
    """
    W_arr = np.asarray(W)
    if W_arr.ndim != 2:
        raise ValueError(f"Expected 2D matrix W, got shape {W_arr.shape}")
    if rank < 1:
        raise ValueError(f"rank must be >= 1, got {rank}")

    d_out, d_in = W_arr.shape
    if b1 is None and b2 is None:
        b1, b2 = choose_balanced_factors(d_in)
    elif b1 is None:
        if d_in % b2 != 0:
            raise ValueError(f"d_in={d_in} is not divisible by b2={b2}")
        b1 = d_in // b2
    elif b2 is None:
        if d_in % b1 != 0:
            raise ValueError(f"d_in={d_in} is not divisible by b1={b1}")
        b2 = d_in // b1
    elif b1 * b2 != d_in:
        raise ValueError(f"b1*b2={b1 * b2} != d_in={d_in}")

    if c1 is None and c2 is None:
        if d_out == d_in:
            c1, c2 = b1, b2
        else:
            c1, c2 = choose_balanced_factors(d_out)
    elif c1 is None:
        if d_out % c2 != 0:
            raise ValueError(f"d_out={d_out} is not divisible by c2={c2}")
        c1 = d_out // c2
    elif c2 is None:
        if d_out % c1 != 0:
            raise ValueError(f"d_out={d_out} is not divisible by c1={c1}")
        c2 = d_out // c1
    elif c1 * c2 != d_out:
        raise ValueError(f"c1*c2={c1 * c2} != d_out={d_out}")

    max_rank = min(c1, b2)
    r_eff = min(rank, max_rank)

    # Permute W into (c2, b1, c1, b2) so blocks[k, i] = M^{(k, i)} in R^{c1 x b2}.
    blocks = W_arr.reshape(c1, c2, b1, b2).transpose(1, 2, 0, 3)
    # Run batched SVD in float64 for numerical accuracy, then cast back to input dtype.
    U, S, Vt = np.linalg.svd(blocks.astype(np.float64, copy=False), full_matrices=False)

    sqrt_s = np.sqrt(np.maximum(S[:, :, :r_eff], 0.0))  # (c2, b1, r_eff)
    # U[:, :, :, :r_eff] has shape (c2, b1, c1, r_eff) -> transpose to (r_eff, c2, c1, b1)
    L = (U[:, :, :, :r_eff] * sqrt_s[:, :, None, :]).transpose(3, 0, 2, 1)
    # Vt[:, :, :r_eff, :] has shape (c2, b1, r_eff, b2) -> transpose to (r_eff, b1, c2, b2)
    R = (Vt[:, :, :r_eff, :] * sqrt_s[:, :, :, None]).transpose(2, 1, 0, 3)

    target_dtype = W_arr.dtype if np.issubdtype(W_arr.dtype, np.floating) else np.float32
    return MonarchProjection(
        R=np.ascontiguousarray(R, dtype=target_dtype),
        L=np.ascontiguousarray(L, dtype=target_dtype),
        bias=bias,
    )


def factorize_sidecar_matrix(
    W: np.ndarray,
    name: str = "sidecar_projection",
    rank: int = 1,
    b1: Optional[int] = None,
    b2: Optional[int] = None,
    c1: Optional[int] = None,
    c2: Optional[int] = None,
    bias: Optional[np.ndarray] = None,
) -> Tuple[MonarchProjection, MonarchCompressionReport]:
    """Factorize a trained PHOTON sidecar matrix into a rank-r Monarch projection.

    Returns ``(projection, report)`` with exact Frobenius approximation error,
    parameter compression ratio, and FLOP reduction ratio.
    """
    W_arr = np.asarray(W)
    proj = project_to_monarch(
        W_arr, b1=b1, b2=b2, c1=c1, c2=c2, rank=rank, bias=bias
    )
    W_hat = proj.to_dense()
    diff = W_arr.astype(np.float64) - W_hat.astype(np.float64)
    frob_err = float(np.linalg.norm(diff, ord="fro"))
    w_norm = float(np.linalg.norm(W_arr.astype(np.float64), ord="fro"))
    rel_err = frob_err / w_norm if w_norm > 0.0 else 0.0
    max_abs_err = float(np.max(np.abs(diff))) if diff.size > 0 else 0.0

    report = MonarchCompressionReport(
        name=name,
        shape=(int(W_arr.shape[0]), int(W_arr.shape[1])),
        b1=proj.b1,
        b2=proj.b2,
        c1=proj.c1,
        c2=proj.c2,
        rank=proj.rank,
        dense_params=proj.dense_param_count(),
        monarch_params=proj.param_count(),
        param_compression_ratio=proj.compression_ratio(),
        dense_flops=proj.dense_flop_count(),
        monarch_flops=proj.flop_count(),
        flop_reduction_ratio=proj.flop_reduction(),
        frobenius_error=frob_err,
        relative_frobenius_error=rel_err,
        max_abs_error=max_abs_err,
    )
    return proj, report


def factorize_sidecar_dict(
    weights: Mapping[str, np.ndarray],
    rank: int = 1,
    target_keys: Optional[Iterable[str]] = None,
) -> Tuple[Dict[str, MonarchProjection], Dict[str, MonarchCompressionReport]]:
    """Factorize multiple PHOTON sidecar projection matrices at once."""
    keys = list(target_keys) if target_keys is not None else list(weights.keys())
    projections: Dict[str, MonarchProjection] = {}
    reports: Dict[str, MonarchCompressionReport] = {}
    for key in keys:
        proj, report = factorize_sidecar_matrix(weights[key], name=key, rank=rank)
        projections[key] = proj
        reports[key] = report
    return projections, reports


def _require_torch() -> None:
    if _TORCH_IMPORT_ERROR is not None:
        raise ImportError(
            "TorchMonarchLinear requires PyTorch; "
            f"import failed: {_TORCH_IMPORT_ERROR}"
        ) from _TORCH_IMPORT_ERROR


if nn is not None:  # pragma: no cover - optional PyTorch wrapper

    class TorchMonarchLinear(nn.Module):
        """Optional PyTorch ``nn.Module`` wrapper for Monarch linear projections."""

        def __init__(
            self,
            d_in: int,
            d_out: Optional[int] = None,
            b1: Optional[int] = None,
            b2: Optional[int] = None,
            c1: Optional[int] = None,
            c2: Optional[int] = None,
            rank: int = 1,
            bias: bool = False,
        ) -> None:
            _require_torch()
            super().__init__()
            d_out = d_in if d_out is None else d_out
            if b1 is None or b2 is None:
                b1, b2 = choose_balanced_factors(d_in)
            if c1 is None or c2 is None:
                c1, c2 = (b1, b2) if d_out == d_in else choose_balanced_factors(d_out)
            if b1 * b2 != d_in or c1 * c2 != d_out:
                raise ValueError("Invalid Monarch block factorization")
            self.b1, self.b2, self.c1, self.c2 = b1, b2, c1, c2
            self.d_in, self.d_out, self.rank = d_in, d_out, rank
            self.R = nn.Parameter(
                torch.randn(rank, b1, c2, b2) / math.sqrt(b2)
            )
            self.L = nn.Parameter(
                torch.randn(rank, c2, c1, b1) / math.sqrt(b1 * rank)
            )
            if bias:
                self.bias = nn.Parameter(torch.zeros(d_out))
            else:
                self.register_parameter("bias", None)

        @classmethod
        def from_numpy(cls, proj: MonarchProjection) -> "TorchMonarchLinear":
            mod = cls(
                d_in=proj.d_in,
                d_out=proj.d_out,
                b1=proj.b1,
                b2=proj.b2,
                c1=proj.c1,
                c2=proj.c2,
                rank=proj.rank,
                bias=proj.bias is not None,
            )
            with torch.no_grad():
                mod.R.copy_(torch.from_numpy(proj.R))
                mod.L.copy_(torch.from_numpy(proj.L))
                if proj.bias is not None and mod.bias is not None:
                    mod.bias.copy_(torch.from_numpy(proj.bias))
            return mod

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            lead = x.shape[:-1]
            flat = x.reshape(-1, self.b1, self.b2).transpose(0, 1)  # (b1, N, b2)
            acc = x.new_zeros((flat.shape[1], self.c1, self.c2))
            for s in range(self.rank):
                u = torch.matmul(flat, self.R[s].transpose(-1, -2))
                u_t = u.permute(2, 1, 0)
                v = torch.matmul(u_t, self.L[s].transpose(-1, -2))
                acc = acc + v.permute(1, 2, 0)
            out = acc.reshape(*lead, self.d_out)
            if self.bias is not None:
                out = out + self.bias
            return out

else:  # pragma: no cover

    class TorchMonarchLinear:  # type: ignore[no-redef]
        """Stub raised when PyTorch is unavailable."""

        def __init__(self, *args, **kwargs) -> None:
            _require_torch()


__all__ = [
    "MonarchCompressionReport",
    "MonarchProjection",
    "MonarchChainProjection",
    "TorchMonarchLinear",
    "choose_balanced_factors",
    "project_to_monarch",
    "factorize_sidecar_matrix",
    "factorize_sidecar_dict",
]
