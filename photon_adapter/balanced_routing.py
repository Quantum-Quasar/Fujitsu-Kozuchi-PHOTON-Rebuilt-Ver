"""Expert-Choice (Zhou et al., NeurIPS 2022) & Sinkhorn-Balanced Token Routing.

Eliminates load-imbalance and token-drop collapse in sparse hierarchical memory
routing:
  1. Expert-Choice Routing: Each expert/chunk slot selects its own top-C tokens,
     guaranteeing 100% perfect load balance with zero dropped capacity!
  2. Sinkhorn-Balanced Routing: Applies log-domain Sinkhorn-Knopp scaling to
     the token-to-expert affinity matrix so rows and columns are doubly-stochastic
     before top-k dispatch.
"""

from __future__ import annotations

import numpy as np


def expert_choice_route(
    router_logits: np.ndarray, capacity_factor: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    """Expert-Choice routing: each expert selects top-C tokens.

    Args:
        router_logits: shape [T, E]
        capacity_factor: multiplier for C = ceil(capacity_factor * T / E)

    Returns:
        (selected_tokens [E, C], selected_gates [E, C])
    """
    T, E = router_logits.shape
    C = max(1, min(T, int(np.ceil(capacity_factor * T / E))))
    # Softmax over experts per token
    shifted = router_logits - np.max(router_logits, axis=1, keepdims=True)
    probs = np.exp(shifted)
    probs /= np.sum(probs, axis=1, keepdims=True)

    # Transpose to [E, T]: each expert picks its top-C highest-affinity tokens
    P_T = probs.T
    idx = np.argpartition(P_T, -C, axis=1)[:, -C:]
    rows = np.arange(E)[:, None]
    gates = P_T[rows, idx]
    order = np.argsort(gates, axis=1)[:, ::-1]
    return idx[rows, order], gates[rows, order]


def sinkhorn_balanced_route(
    router_logits: np.ndarray, n_iters: int = 15, tau: float = 1.0
) -> np.ndarray:
    """Log-domain Sinkhorn-Knopp doubly-stochastic routing matrix [T, E]."""
    T, E = router_logits.shape
    log_K = np.asarray(router_logits, dtype=np.float64) / max(tau, 1e-6)
    log_r = np.full(T, -np.log(T), dtype=np.float64)
    log_c = np.full(E, -np.log(E), dtype=np.float64)

    u = np.zeros(T, dtype=np.float64)
    v = np.zeros(E, dtype=np.float64)
    for _ in range(n_iters):
        # Row normalization
        m_row = np.max(log_K + v[None, :], axis=1)
        u = log_r - (m_row + np.log(np.sum(np.exp(log_K + v[None, :] - m_row[:, None]), axis=1)))
        # Col normalization
        m_col = np.max(log_K + u[:, None], axis=0)
        v = log_c - (m_col + np.log(np.sum(np.exp(log_K + u[:, None] - m_col[None, :]), axis=0)))

    P = np.exp(log_K + u[:, None] + v[None, :])
    return P * T  # Row-normalized probabilities summing to 1 per token, E-balanced across experts
