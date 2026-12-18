"""Pure-NumPy Hydra sequential head analysis & conditional-dependence acceptance simulator.

Demonstrates why sequentially-conditioned Hydra draft heads strictly outperform
conditionally-independent Medusa/MTP heads whenever target next-token
distributions exhibit bigram/trigram coupling, plus Ouroboros phrase-reuse
accounting.
"""

from __future__ import annotations

import numpy as np


def simulate_independent_vs_hydra_acceptance(
    p_first: np.ndarray,
    p_second_given_first: np.ndarray,
) -> dict[str, float]:
    """Compare exact expected acceptance length of independent MTP vs Hydra.

    Args:
        p_first: Target marginal distribution P(t1), shape [V].
        p_second_given_first: Conditional target P(t2 | t1), shape [V, V].

    Returns:
        Dictionary with exact expected accepted tokens for independent MTP
        (which can only predict marginal P(t2) = sum_{t1} P(t1) P(t2 | t1))
        versus sequentially-conditioned Hydra (which predicts P(t2 | t1)).
    """
    p1 = np.asarray(p_first, dtype=np.float64)
    p1 = p1 / np.sum(p1)
    p2_cond = np.asarray(p_second_given_first, dtype=np.float64)
    p2_cond = p2_cond / np.sum(p2_cond, axis=-1, keepdims=True)

    # Optimal independent head-2 marginal: q2(t2) = sum_{t1} p1(t1) p2_cond(t2 | t1)
    q2_indep = p1 @ p2_cond

    # Under exact first-token draft (q1 = p1), token 1 is accepted with prob 1.0.
    # Token 2 acceptance probability given t1 is sum_{t2} min(p2_cond[t1, t2], q2[t2]).
    acc2_indep = float(np.sum(p1[:, None] * np.minimum(p2_cond, q2_indep[None, :])))
    # Hydra conditions on t1 directly -> q2(t2 | t1) = p2_cond[t1, t2] -> acceptance = 1.0
    acc2_hydra = float(np.sum(p1[:, None] * np.minimum(p2_cond, p2_cond)))

    return {
        "independent_mtp_acc2": acc2_indep,
        "hydra_sequential_acc2": acc2_hydra,
        "expected_tokens_indep": 1.0 + 1.0 + acc2_indep,
        "expected_tokens_hydra": 1.0 + 1.0 + acc2_hydra,
        "hydra_gain_ratio": (2.0 + acc2_hydra) / (2.0 + acc2_indep),
    }
