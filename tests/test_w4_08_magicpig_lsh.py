import numpy as np
from photon_adapter.magicpig_lsh import magicpig_lsh_attention


def test_magicpig_lsh_accurate_with_sparse_retrieval():
    rng = np.random.default_rng(7)
    L_seq, D = 2048, 64
    q = rng.normal(size=D)
    q = q / np.linalg.norm(q) * 8.0
    K = rng.normal(0.0, 0.4, size=(L_seq, D))
    V = rng.normal(0.0, 1.0, size=(L_seq, D))
    # Plant 16 high-affinity needle keys aligned with q
    for i in range(16):
        K[i * 100] = 1.5 * q + 0.1 * rng.normal(size=D)

    # Exact dense attention reference
    scores = (K @ q) / np.sqrt(D)
    w = np.exp(scores - np.max(scores))
    w /= np.sum(w)
    ref = w @ V

    out, frac = magicpig_lsh_attention(q, K, V, k_bits=8, l_tables=20, seed=42)
    cos_acc = float(np.dot(out, ref) / (np.linalg.norm(out) * np.linalg.norm(ref) + 1e-12))
    assert frac < 0.25
    assert cos_acc > 0.96
    print(f"MAGICPIG_RETRIEVED_FRAC={frac:.3f} COSINE_SIM_TO_EXACT={cos_acc:.4f}")
