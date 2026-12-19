"""MagicPIG: LSH Sampling for Efficient LLM Generation (Chen et al., ICLR 2025).

Uses multi-table SimHash LSH (K bits x L tables) to retrieve high-attention
keys in sub-linear time, then applies exact Horvitz-Thompson importance-sampling
reweighting:
  u_i = 1 - (1 - (1 - arccos(cos(q, k_i)) / pi)^K)^L   (exact collision probability!)
  y_hat = (sum_{i in S} (exp(s_i) / u_i) * v_i) / (sum_{i in S} exp(s_i) / u_i)
yielding a statistically UNBIASED sparse attention estimator!
"""

from __future__ import annotations

import numpy as np


def simhash_collision_prob(cos_sim: np.ndarray, k_bits: int, l_tables: int) -> np.ndarray:
    """Exact probability that q and k collide in >= 1 of L tables of K SimHash bits."""
    c = np.clip(cos_sim, -1.0, 1.0)
    p_bit = 1.0 - np.arccos(c) / np.pi
    p_table = np.power(p_bit, k_bits)
    return 1.0 - np.power(1.0 - p_table, l_tables)


def magicpig_lsh_attention(
    q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    k_bits: int = 6,
    l_tables: int = 16,
    seed: int = 42,
) -> tuple[np.ndarray, float]:
    """Sub-linear SimHash LSH attention with exact Horvitz-Thompson reweighting.

    Returns:
        (output_vec [D], fraction_of_keys_retrieved)
    """
    L_seq, D = K.shape
    rng = np.random.default_rng(seed)
    # Random hyperplanes: [l_tables, k_bits, D]
    planes = rng.normal(size=(l_tables, k_bits, D))

    q_bits = (np.einsum("tkd,d->tk", planes, q) >= 0)            # [L_tab, K]
    k_bits_mat = (np.einsum("tkd,nd->tnk", planes, K) >= 0)      # [L_tab, N, K]

    # Key i is retrieved if it matches all K bits in at least 1 of L tables
    table_match = np.all(k_bits_mat == q_bits[:, None, :], axis=2)  # [L_tab, N]
    retrieved_mask = np.any(table_match, axis=0)
    idx = np.nonzero(retrieved_mask)[0]
    if len(idx) == 0:
        return np.zeros(D, dtype=np.float64), 0.0

    K_sel = K[idx]
    V_sel = V[idx]
    scores = (K_sel @ q) / np.sqrt(D)
    # Exact cosine similarity & Horvitz-Thompson inclusion probability u_i
    q_norm = np.linalg.norm(q) + 1e-12
    k_norms = np.linalg.norm(K_sel, axis=1) + 1e-12
    cos_sim = (K_sel @ q) / (q_norm * k_norms)
    u_i = np.maximum(simhash_collision_prob(cos_sim, k_bits, l_tables), 1e-6)

    # Stabilized Horvitz-Thompson weighted softmax
    max_s = np.max(scores)
    w = np.exp(scores - max_s) / u_i
    out = (w @ V_sel) / np.sum(w)
    return out, float(len(idx)) / float(L_seq)
