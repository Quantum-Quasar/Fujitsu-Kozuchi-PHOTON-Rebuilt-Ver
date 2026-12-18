"""SpinQuant Cayley-Transform Stiefel Rotation + HQQ Half-Quadratic Quantization.

1. SpinQuant Cayley-SGD (Liu et al., ICLR 2025):
   Optimizes orthogonal rotation R in O(d) directly for low-bit quantization
   distortion while preserving exact orthogonality R^T R = I at every step via
   the Cayley transform:
     A_t = G_t R_t^T - R_t G_t^T   (skew-symmetric Riemannian gradient)
     R_{t+1} = (I - (eta/2) A_t)^{-1} (I + (eta/2) A_t) R_t

2. HQQ (Half-Quadratic Quantization, Badri & Shaji 2023/2024):
   Zero-data outlier-robust quantization minimizing the non-convex l_p norm
   ||W - Q_{s,z}(W)||_p^p (p < 1) via alternating closed-form shrinkage
   proximal updates and exact least-squares zero-point updates.
"""

from __future__ import annotations

import numpy as np


def walsh_hadamard_matrix(n: int) -> np.ndarray:
    """Construct normalized n x n Walsh-Hadamard orthogonal matrix (n = 2^k)."""
    if n < 1 or (n & (n - 1)) != 0:
        raise ValueError(f"n must be a power of 2, got {n}")
    H = np.array([[1.0]], dtype=np.float64)
    while H.shape[0] < n:
        H = np.block([[H, H], [H, -H]])
    return H / np.sqrt(n)


def quantize_dequantize_symmetric(x: np.ndarray, bits: int = 4) -> np.ndarray:
    """Per-row symmetric uniform quantization."""
    qmax = (1 << (bits - 1)) - 1
    max_abs = np.maximum(np.max(np.abs(x), axis=-1, keepdims=True), 1e-8)
    scale = max_abs / qmax
    q = np.clip(np.round(x / scale), -qmax, qmax)
    return q * scale


def optimize_spinquant_cayley(
    W: np.ndarray,
    bits: int = 4,
    steps: int = 40,
    lr: float = 0.25,
    init_hadamard: bool = True,
) -> tuple[np.ndarray, list[float]]:
    """Optimize orthogonal rotation R in O(d) via Cayley-SGD to minimize
    quantization MSE ||W R - Q(W R)||_F^2.

    Uses straight-through surrogate gradient G = 2 W^T (W R - Q(W R)) projected
    onto the skew-symmetric tangent space T_R O(d) and retracted via the exact
    Cayley transform so R^T R = I holds to machine precision at every step.
    """
    W64 = np.asarray(W, dtype=np.float64)
    d = W64.shape[1]
    if init_hadamard and (d & (d - 1)) == 0:
        R = walsh_hadamard_matrix(d)
    else:
        R = np.eye(d, dtype=np.float64)

    I_d = np.eye(d, dtype=np.float64)
    best_R = R.copy()
    best_mse = float("inf")
    history: list[float] = []

    for step in range(steps):
        WR = W64 @ R
        QWR = quantize_dequantize_symmetric(WR, bits=bits)
        diff = WR - QWR
        mse = float(np.mean(diff ** 2))
        history.append(mse)
        if mse < best_mse:
            best_mse = mse
            best_R = R.copy()

        # Euclidean gradient w.r.t. R of (1/N)||W R - Q(W R)||_F^2 (treating Q as piecewise constant)
        G = (2.0 / W64.size) * (W64.T @ diff)
        # Skew-symmetric Riemannian gradient on O(d): A = G R^T - R G^T
        A = G @ R.T - R @ G.T
        a_norm = float(np.linalg.norm(A, ord="fro"))
        if a_norm < 1e-12:
            break
        # Normalized step size for stable Cayley retraction
        eta = lr * (0.95 ** step) / max(a_norm, 1.0)
        # Exact Cayley update: R_new = (I - (eta/2) A)^{-1} (I + (eta/2) A) R
        # (moves in -A descent direction)
        lhs = I_d + 0.5 * eta * A
        rhs = (I_d - 0.5 * eta * A) @ R
        R = np.linalg.solve(lhs, rhs)

    return best_R, history


def _shrink_lp(x: np.ndarray, beta: float, lp_norm: float) -> np.ndarray:
    """Half-quadratic proximal operator for |x|^p / beta."""
    return np.sign(x) * np.maximum(
        np.abs(x) - (1.0 / beta) * np.power(np.abs(x) + 1e-12, lp_norm - 1.0),
        0.0,
    )


def hqq_quantize_group(
    W_group: np.ndarray,
    bits: int = 4,
    lp_norm: float = 0.7,
    iters: int = 20,
    beta: float = 1.0,
    kappa: float = 1.01,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """HQQ half-quadratic l_p quantization per row/group.

    Returns:
        q_int: uint8/int32 quantized integers in [0, 2^bits - 1]
        scale: per-row scale (dequant = (q - zero) * scale)
        zero:  per-row zero point
    """
    W64 = np.asarray(W_group, dtype=np.float64)
    qmax = float((1 << bits) - 1)
    w_min = np.min(W64, axis=-1, keepdims=True)
    w_max = np.max(W64, axis=-1, keepdims=True)
    inv_scale = qmax / np.maximum(w_max - w_min, 1e-8)
    zero = -w_min * inv_scale

    cur_beta = beta
    for _ in range(iters):
        Q = np.clip(np.round(W64 * inv_scale + zero), 0.0, qmax)
        W_q = (Q - zero) / inv_scale
        E = _shrink_lp(W64 - W_q, cur_beta, lp_norm)
        # Closed-form optimal zero-point update given residual E
        zero = np.mean(Q - (W64 - E) * inv_scale, axis=-1, keepdims=True)
        cur_beta *= kappa

    Q_final = np.clip(np.round(W64 * inv_scale + zero), 0.0, qmax).astype(np.int32)
    scale = (1.0 / inv_scale).squeeze(-1)
    zero_out = zero.squeeze(-1)
    return Q_final, scale, zero_out


def hqq_dequantize_group(q_int: np.ndarray, scale: np.ndarray, zero: np.ndarray) -> np.ndarray:
    return (q_int.astype(np.float64) - zero[:, None]) * scale[:, None]
