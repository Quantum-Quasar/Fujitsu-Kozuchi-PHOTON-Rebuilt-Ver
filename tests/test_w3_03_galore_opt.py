import numpy as np
from photon_adapter.galore_optimizer import GaLoreAdamW


def test_galore_convergence_and_memory_savings():
    rng = np.random.default_rng(42)
    m, n = 128, 256
    X = rng.normal(0.0, 0.2, size=(64, m))
    # Target matrix with decaying spectrum (typical sidecar update)
    U_t = rng.normal(size=(m, 12))
    V_t = rng.normal(size=(12, n))
    W_star = U_t @ V_t + 0.02 * rng.normal(size=(m, n))
    Y = X @ W_star

    W = np.zeros((m, n), dtype=np.float64)
    opt = GaLoreAdamW(shape=(m, n), rank=16, update_proj_gap=40, lr=0.15)

    loss0 = float(np.mean((X @ W - Y) ** 2))
    for _ in range(250):
        err = X @ W - Y
        grad = (2.0 / X.shape[0]) * (X.T @ err)
        W = opt.step(W, grad)
    loss_final = float(np.mean((X @ W - Y) ** 2))

    # Verify strong convergence and > 80% optimizer state memory reduction
    assert loss_final < 0.05 * loss0
    mem_ratio = opt.state_memory_bytes() / opt.full_adam_memory_bytes()
    assert mem_ratio < 0.20
    print(f"GALORE_LOSS0={loss0:.4f} LOSS_FINAL={loss_final:.6f} STATE_MEM_RATIO={mem_ratio:.3f}")
