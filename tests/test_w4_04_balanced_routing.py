import numpy as np
from photon_adapter.balanced_routing import expert_choice_route, sinkhorn_balanced_route


def test_expert_choice_perfect_balance_and_sinkhorn_marginals():
    rng = np.random.default_rng(42)
    T, E = 64, 8
    # Skewed router logits (expert 0 dominates naive top-1 routing)
    logits = rng.normal(0.0, 1.0, size=(T, E))
    logits[:, 0] += 5.0

    # Expert-choice guarantees exact C = T/E = 8 tokens per expert
    toks, gates = expert_choice_route(logits, capacity_factor=1.0)
    assert toks.shape == (E, T // E)
    assert gates.shape == (E, T // E)

    # Sinkhorn-balanced routing eliminates expert-0 collapse: column sums == T/E
    P = sinkhorn_balanced_route(logits, n_iters=25, tau=1.0)
    np.testing.assert_allclose(P.sum(axis=1), np.ones(T), atol=1e-4)
    np.testing.assert_allclose(P.sum(axis=0), np.full(E, T / E), atol=1e-3)
    print(f"EXPERT_CHOICE_SHAPE={toks.shape} SINKHORN_COL_MAX_ERR={np.max(np.abs(P.sum(axis=0) - T/E)):.2e}")
