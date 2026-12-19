"""GPTQ / Optimal Brain Quantization (Frantar et al., ICLR 2023).

Uses the exact Cholesky inverse of the damped input Hessian
  H = (2 / N) X^T X + lambda * I
to perform column-by-column / blockwise quantization error diffusion:
  err_j = (w_j - q_j) / [H^{-1}]_{jj}
  W[:, j+1:] -= err_j * [H^{-1}]_{j, j+1:}
compensating quantization error in unquantized weights in closed form!
"""

from __future__ import annotations

import numpy as np


def gptq_quantize_matrix(
    W: np.ndarray,
    X_calib: np.ndarray,
    bits: int = 4,
    block_size: int = 32,
    damp_percent: float = 0.01,
) -> tuple[np.ndarray, float, float]:
    """Quantize W [out_f, in_f] with GPTQ Cholesky-inverse Hessian error compensation.

    Returns:
        (W_gptq, mse_rtn, mse_gptq) measured on output Y = X_calib @ W.T
    """
    W64 = np.asarray(W, dtype=np.float64)
    X64 = np.asarray(X_calib, dtype=np.float64)
    out_f, in_f = W64.shape
    qmax = float((1 << (bits - 1)) - 1)

    # Per-row symmetric scale
    scales = np.maximum(np.max(np.abs(W64), axis=1, keepdims=True), 1e-8) / qmax

    # Baseline RTN output MSE
    Y_ref = X64 @ W64.T
    W_rtn = np.clip(np.round(W64 / scales), -qmax, qmax) * scales
    mse_rtn = float(np.mean((Y_ref - X64 @ W_rtn.T) ** 2))

    # Damped Hessian H = (2/N) X^T X + damp * I and its upper-triangular Cholesky inverse
    H = (2.0 / X64.shape[0]) * (X64.T @ X64)
    damp = damp_percent * float(np.mean(np.diag(H)))
    H[np.arange(in_f), np.arange(in_f)] += max(damp, 1e-6)
    H_inv = np.linalg.inv(H)
    # Upper triangular Cholesky of H^{-1} (Frantar et al. Eq. 4)
    H_inv_chol = np.linalg.cholesky(H_inv).T

    W_work = W64.copy()
    Q_out = np.zeros_like(W64)

    for b0 in range(0, in_f, block_size):
        b1 = min(in_f, b0 + block_size)
        W_blk = W_work[:, b0:b1].copy()
        Q_blk = np.zeros_like(W_blk)
        Err_blk = np.zeros_like(W_blk)
        H_blk = H_inv_chol[b0:b1, b0:b1]

        for j in range(b1 - b0):
            w = W_blk[:, j]
            d = H_blk[j, j]
            q = np.clip(np.round(w / scales[:, 0]), -qmax, qmax) * scales[:, 0]
            Q_blk[:, j] = q
            err = (w - q) / d
            Err_blk[:, j] = err
            if j + 1 < (b1 - b0):
                W_blk[:, j + 1 :] -= np.outer(err, H_blk[j, j + 1 :])

        Q_out[:, b0:b1] = Q_blk
        if b1 < in_f:
            W_work[:, b1:] -= Err_blk @ H_inv_chol[b0:b1, b1:]

    mse_gptq = float(np.mean((Y_ref - X64 @ Q_out.T) ** 2))
    return Q_out, mse_rtn, mse_gptq
