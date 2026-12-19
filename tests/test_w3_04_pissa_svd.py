import numpy as np
from photon_adapter.pissa_init import pissa_decompose


def test_pissa_exact_init_and_faster_convergence_than_lora():
    rng = np.random.default_rng(7)
    m, n, r = 64, 64, 8
    # Pretrained weight with structured principal subspace
    U0, _ = np.linalg.qr(rng.normal(size=(m, m)))
    V0, _ = np.linalg.qr(rng.normal(size=(n, n)))
    s0 = np.geomspace(5.0, 0.05, min(m, n))
    W0 = (U0 * s0[None, :]) @ V0.T

    # Exact zero-perturbation initialization check
    W_res, A_pissa, B_pissa = pissa_decompose(W0, rank=r)
    init_err = float(np.max(np.abs((W_res + A_pissa @ B_pissa) - W0)))
    assert init_err < 1e-12

    # Downstream target perturbs the principal directions of W0
    W_target = W0 + 0.5 * (U0[:, :r] * s0[:r]) @ V0[:, :r].T
    X = rng.normal(0.0, 0.3, size=(128, m))
    Y = X @ W_target

    # Compare 60 GD steps: PiSSA vs standard LoRA (Gaussian A, zero B)
    lr = 0.03
    A_p, B_p = A_pissa.copy(), B_pissa.copy()
    A_l = rng.normal(0.0, 0.05, size=(m, r))
    B_l = np.zeros((r, n), dtype=np.float64)

    for _ in range(60):
        # PiSSA step
        err_p = X @ (W_res + A_p @ B_p) - Y
        gW_p = (2.0 / X.shape[0]) * (X.T @ err_p)
        gA_p = gW_p @ B_p.T
        gB_p = A_p.T @ gW_p
        A_p -= lr * gA_p
        B_p -= lr * gB_p

        # LoRA step
        err_l = X @ (W0 + A_l @ B_l) - Y
        gW_l = (2.0 / X.shape[0]) * (X.T @ err_l)
        gA_l = gW_l @ B_l.T
        gB_l = A_l.T @ gW_l
        A_l -= lr * gA_l
        B_l -= lr * gB_l

    loss_pissa = float(np.mean((X @ (W_res + A_p @ B_p) - Y) ** 2))
    loss_lora = float(np.mean((X @ (W0 + A_l @ B_l) - Y) ** 2))
    assert loss_pissa < 0.25 * loss_lora
    print(f"PISSA_INIT_ERR={init_err:.2e} LOSS_PISSA={loss_pissa:.6f} LOSS_LORA={loss_lora:.6f}")
