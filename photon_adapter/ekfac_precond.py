"""EK-FAC: Eigenvalue-Corrected Kronecker-Factored Approximate Curvature
(George et al., NeurIPS 2018).

Upgrades K-FAC by replacing the Kronecker-product eigenvalues (lambda_A (x) lambda_G)
with the EXACT empirical second moment of projected gradients in the Kronecker
eigenbasis (U_A (x) U_G):
  s_ij = E[ ((U_G^T g_n) (U_A^T a_n)^T)_{ij}^2 ]
yielding a strictly tighter Frobenius approximation to the true Fisher
information matrix F than standard K-FAC at the same O(d^3) cost!
"""

from __future__ import annotations

import numpy as np


def compare_kfac_vs_ekfac_fisher_error(
    A: np.ndarray, G: np.ndarray
) -> dict[str, float]:
    """Compare exact Frobenius error ||F_true - F_approx||_F for K-FAC vs EK-FAC.

    Args:
        A: layer input activations, shape [N, d_in]
        G: layer output gradients, shape [N, d_out]
    """
    N = A.shape[0]
    # Exact empirical Fisher F_true = (1/N) sum_n vec(g_n a_n^T) vec(g_n a_n^T)^T
    grads = np.einsum("no,ni->noi", G, A).reshape(N, -1)
    F_true = (grads.T @ grads) / N

    # Kronecker factors A_cov = (1/N) A^T A, G_cov = (1/N) G^T G
    A_cov = (A.T @ A) / N
    G_cov = (G.T @ G) / N
    eig_A, U_A = np.linalg.eigh(A_cov)
    eig_G, U_G = np.linalg.eigh(G_cov)

    # K-FAC approximation: F_kfac = G_cov (x) A_cov
    F_kfac = np.kron(G_cov, A_cov)
    err_kfac = float(np.linalg.norm(F_true - F_kfac, ord="fro"))

    # EK-FAC: exact diagonal in Kronecker eigenbasis U = U_G (x) U_A
    A_proj = A @ U_A  # [N, d_in]
    G_proj = G @ U_G  # [N, d_out]
    # Projected gradient second moment s_ij = (1/N) sum_n (G_proj[n, i] * A_proj[n, j])^2
    S_diag = np.mean((G_proj[:, :, None] * A_proj[:, None, :]) ** 2, axis=0).ravel()
    U_kron = np.kron(U_G, U_A)
    F_ekfac = (U_kron * S_diag[None, :]) @ U_kron.T
    err_ekfac = float(np.linalg.norm(F_true - F_ekfac, ord="fro"))

    return {
        "kfac_fro_err": err_kfac,
        "ekfac_fro_err": err_ekfac,
        "ekfac_improvement_ratio": err_kfac / max(err_ekfac, 1e-12),
    }


def ekfac_precondition_gradient(
    grad_W: np.ndarray,
    U_A: np.ndarray,
    U_G: np.ndarray,
    S_diag: np.ndarray,
    damping: float = 1e-3,
) -> np.ndarray:
    """Apply (F_ekfac + damping * I)^{-1} grad_W in O(d^3) without materializing F."""
    proj = U_G.T @ grad_W @ U_A
    scaled = proj / (S_diag + damping)
    return U_G @ scaled @ U_A.T
