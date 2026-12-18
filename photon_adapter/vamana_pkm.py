"""Pure-NumPy exact Product-Key Memory (Lample et al., NeurIPS 2019) reference."""

from __future__ import annotations

import numpy as np


def product_key_exact_topk(
    q: np.ndarray, K1: np.ndarray, K2: np.ndarray, k: int = 10
) -> tuple[np.ndarray, np.ndarray]:
    """Exact top-k MIPS over K = C^2 Cartesian keys in O(C*d + k^2) time."""
    d2 = K1.shape[1]
    C = K1.shape[0]
    s1 = K1 @ q[:d2]
    s2 = K2 @ q[d2:]
    kk = min(k, C)
    idx1 = np.argpartition(s1, -kk)[-kk:]
    idx2 = np.argpartition(s2, -kk)[-kk:]

    # Cartesian sum over only kk x kk pairs
    grid_scores = s1[idx1][:, None] + s2[idx2][None, :]
    flat_scores = grid_scores.ravel()
    top_local = np.argpartition(flat_scores, -k)[-k:]
    top_local = top_local[np.argsort(flat_scores[top_local])[::-1]]

    r = top_local // kk
    c = top_local % kk
    global_ids = idx1[r] * C + idx2[c]
    return flat_scores[top_local], global_ids
