import numpy as np
from photon_adapter.ekfac_precond import (
    compare_kfac_vs_ekfac_fisher_error,
    ekfac_precondition_gradient,
)


def test_ekfac_strictly_tighter_than_kfac_and_exact_precond():
    rng = np.random.default_rng(42)
    N, d_in, d_out = 256, 12, 10
    # Correlated activations & gradients (violating K-FAC independence assumption)
    z = rng.normal(size=(N, 4))
    A = z @ rng.normal(size=(4, d_in)) + 0.2 * rng.normal(size=(N, d_in))
    G = (z ** 2 - 1.0) @ rng.normal(size=(4, d_out)) + 0.2 * rng.normal(size=(N, d_out))

    res = compare_kfac_vs_ekfac_fisher_error(A, G)
    assert res["ekfac_fro_err"] < res["kfac_fro_err"]

    # Verify ekfac_precondition_gradient matches explicit matrix inverse to < 1e-12
    A_cov = (A.T @ A) / N
    G_cov = (G.T @ G) / N
    _, U_A = np.linalg.eigh(A_cov)
    _, U_G = np.linalg.eigh(G_cov)
    S_mat = np.mean(((G @ U_G)[:, :, None] * (A @ U_A)[:, None, :]) ** 2, axis=0)
    grad_W = rng.normal(size=(d_out, d_in))
    damping = 1e-2

    fast_step = ekfac_precondition_gradient(grad_W, U_A, U_G, S_mat, damping=damping)
    U_kron = np.kron(U_G, U_A)
    F_ekfac = (U_kron * S_mat.ravel()[None, :]) @ U_kron.T
    exact_step = np.linalg.solve(F_ekfac + damping * np.eye(d_in * d_out), grad_W.ravel()).reshape(d_out, d_in)
    np.testing.assert_allclose(fast_step, exact_step, atol=1e-12)
    print(f"KFAC_ERR={res['kfac_fro_err']:.4f} EKFAC_ERR={res['ekfac_fro_err']:.4f} RATIO={res['ekfac_improvement_ratio']:.3f}x")
