"""Pure-NumPy LayerSkip exit-layer sensitivity profiler & analytical speedup planner."""

from __future__ import annotations

import numpy as np


def estimate_layer_acceptance_from_probs(
    early_layer_probs: np.ndarray,
    final_layer_probs: np.ndarray,
) -> np.ndarray:
    """Compute exact expected speculative acceptance rate alpha(L_e) = E[sum_v min(p, q)]
    for each candidate exit layer L_e.

    Args:
        early_layer_probs: shape [num_layers, num_tokens, vocab]
        final_layer_probs: shape [num_tokens, vocab]
    """
    return np.mean(np.sum(np.minimum(early_layer_probs, final_layer_probs[None, :, :]), axis=-1), axis=-1)


def select_optimal_exit_layer(
    total_layers: int,
    layer_alphas: np.ndarray,
    max_gamma: int = 12,
    verify_batch_overhead: float = 0.04,
) -> dict[str, float | int]:
    """Solve (L_e*, gamma*) maximizing tokens per normalized full-model forward pass."""
    best: dict[str, float | int] = {
        "exit_layer": 1,
        "draft_len": 1,
        "expected_tokens": 1.0,
        "predicted_speedup": 1.0,
    }
    for le in range(1, min(total_layers, len(layer_alphas))):
        alpha = float(np.clip(layer_alphas[le], 0.0, 0.9999))
        early_frac = le / total_layers
        late_frac = 1.0 - early_frac
        for g in range(1, max_gamma + 1):
            exp_tok = (1.0 - alpha ** (g + 1)) / (1.0 - alpha) if abs(1.0 - alpha) > 1e-6 else float(g + 1)
            cost = g * early_frac + (1.0 + verify_batch_overhead * g) * late_frac
            speedup = exp_tok / cost
            if speedup > best["predicted_speedup"]:
                best = {
                    "exit_layer": le,
                    "draft_len": g,
                    "expected_tokens": exp_tok,
                    "predicted_speedup": speedup,
                }
    return best
