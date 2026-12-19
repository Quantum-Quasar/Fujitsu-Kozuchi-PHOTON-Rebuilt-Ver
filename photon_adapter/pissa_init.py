"""PiSSA: Principal Singular Values and Singular Vectors Adaptation
(Meng et al., NeurIPS 2024).

Decomposes a pretrained weight matrix W in R^{m x n} into:
  W = W_res + A @ B
where A = U[:, :r] * sqrt(S[:r]) and B = sqrt(S[:r])[:, None] * Vt[:r, :]
capture the TOP-r principal singular directions of W (trainable), while
W_res = W - A @ B is frozen.

Advantages over standard LoRA (random A, zero B):
  1. Exact zero-perturbation initialization: W_res + A @ B == W to machine precision.
  2. Non-zero gradients on BOTH A and B from step 1, aligned with the highest-
     variance principal subspace of W, converging dramatically faster.
"""

from __future__ import annotations

import numpy as np


def pissa_decompose(
    W: np.ndarray, rank: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact PiSSA SVD decomposition W = W_res + A @ B."""
    W64 = np.asarray(W, dtype=np.float64)
    U, S, Vt = np.linalg.svd(W64, full_matrices=False)
    r = min(rank, len(S))
    sqrt_s = np.sqrt(S[:r])
    A = U[:, :r] * sqrt_s[None, :]
    B = sqrt_s[:, None] * Vt[:r, :]
    W_res = W64 - A @ B
    return W_res, A, B
