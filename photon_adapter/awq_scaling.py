"""AWQ: Activation-Aware Weight Quantization (Lin et al., MLSys 2024 Best Paper).

Protects the top salient weight channels (identified by activation magnitude
s_X = mean(|X|, axis=0)) via an algebraically equivalent per-channel diagonal
scaling absorbed offline into the preceding RMSNorm / layer:
  Y = X W^T = (X diag(s)^{-1}) (diag(s) W^T)
Searches optimal exponent alpha* in [0, 1] for s = s_X^alpha minimizing
output reconstruction MSE ||X W^T - (X diag(s)^{-1}) Q(W diag(s))^T||_F^2
with zero mixed-precision runtime overhead!
"""

from __future__ import annotations

import numpy as np


def _quantize_dequantize_group(W: np.ndarray, bits: int = 4, group_size: int = 64) -> np.ndarray:
    """Group-wise symmetric uniform quantization along columns."""
    out_f, in_f = W.shape
    qmax = float((1 << (bits - 1)) - 1)
    W_q = np.empty_like(W)
    for g0 in range(0, in_f, group_size):
        g1 = min(in_f, g0 + group_size)
        blk = W[:, g0:g1]
        scale = np.maximum(np.max(np.abs(blk), axis=1, keepdims=True), 1e-8) / qmax
        W_q[:, g0:g1] = np.clip(np.round(blk / scale), -qmax, qmax) * scale
    return W_q


def awq_search_channel_scales(
    W: np.ndarray,
    X_calib: np.ndarray,
    bits: int = 4,
    group_size: int = 64,
    grid_points: int = 21,
) -> tuple[np.ndarray, float, float, float]:
    """Find optimal AWQ per-channel scale vector s* = s_X^{alpha*}.

    Returns:
        (best_scales, best_alpha, mse_baseline_rtn, mse_awq)
    """
    W64 = np.asarray(W, dtype=np.float64)
    X64 = np.asarray(X_calib, dtype=np.float64)
    Y_ref = X64 @ W64.T

    # Per-input-channel activation magnitude
    s_x = np.maximum(np.mean(np.abs(X64), axis=0), 1e-6)
    s_x = s_x / np.mean(s_x)

    # Baseline RTN (alpha = 0)
    W_rtn = _quantize_dequantize_group(W64, bits=bits, group_size=group_size)
    mse_rtn = float(np.mean((Y_ref - X64 @ W_rtn.T) ** 2))

    best_mse = mse_rtn
    best_alpha = 0.0
    best_scales = np.ones(W64.shape[1], dtype=np.float64)

    for alpha in np.linspace(0.0, 1.0, grid_points):
        scales = np.power(s_x, float(alpha))
        # Normalize geometric mean to 1 for numerical balance
        scales = scales / np.sqrt(np.max(scales) * np.min(scales))
        W_scaled = W64 * scales[None, :]
        W_sq = _quantize_dequantize_group(W_scaled, bits=bits, group_size=group_size)
        Y_awq = (X64 / scales[None, :]) @ W_sq.T
        mse = float(np.mean((Y_ref - Y_awq) ** 2))
        if mse < best_mse:
            best_mse = mse
            best_alpha = float(alpha)
            best_scales = scales.copy()

    return best_scales, best_alpha, mse_rtn, best_mse
