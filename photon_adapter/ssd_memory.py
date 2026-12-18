"""Pure-NumPy associative recall verifier for Gated DeltaNet vs linear attention.

Demonstrates why Gated DeltaNet's delta-rule update
  S_t = alpha_t * (I - beta_t k_t k_t^T) S_{t-1} + beta_t v_t k_t^T
cleanly overwrites stale key-value bindings in PHOTON's coarse memory,
whereas standard decay linear attention blurs old and new values together.
"""

from __future__ import annotations

import numpy as np


def compare_associative_overwrite(dim: int = 32, seed: int = 0) -> dict[str, float]:
    """Write (k, v_old) then overwrite with (k, v_new); measure retrieval MSE."""
    rng = np.random.default_rng(seed)
    k = rng.normal(size=dim)
    k /= np.linalg.norm(k)
    v_old = rng.normal(size=dim)
    v_new = rng.normal(size=dim)

    # Standard linear attention (additive accumulation)
    S_lin = np.outer(v_old, k) + np.outer(v_new, k)
    pred_lin = S_lin @ k
    mse_lin = float(np.mean((pred_lin - v_new) ** 2))

    # Gated DeltaNet with alpha=1, beta=1 (exact Householder overwrite)
    S_delta = np.outer(v_old, k)
    S_delta = S_delta + np.outer(v_new - (S_delta @ k), k)
    pred_delta = S_delta @ k
    mse_delta = float(np.mean((pred_delta - v_new) ** 2))

    return {
        "linear_attn_overwrite_mse": mse_lin,
        "deltanet_overwrite_mse": mse_delta,
    }
