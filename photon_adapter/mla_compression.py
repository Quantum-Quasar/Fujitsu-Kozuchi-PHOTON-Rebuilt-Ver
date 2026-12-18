"""Pure-NumPy SVD-based TransMLA / MHA2MLA joint KV compression initializer.

Converts existing dense key/value projection weights (W_K, W_V) from standard
MHA or GQA layers into optimal low-rank DeepSeek-V2/V3 Multi-Head Latent
Attention (MLA) factors (W_DKV, W_UK, W_UV):

    [W_UK; W_UV] @ W_DKV  ~=  [W_K; W_V]

Supports both:
  1. Data-free joint SVD (MHA2MLA / TransMLA weight-space initialization)
  2. Activation-weighted joint SVD (calibration-aware ASVD / TransMLA), which
     minimizes || ([W_K; W_V] - [W_UK; W_UV] W_DKV) H^T ||_F^2 exactly via
     Cholesky whitening of the activation covariance S = (1/N) H^T H + lam * I.

Also provides NumPy weight-absorption helpers matching `src/photon_mla_absorbed.h`
(`absorb_weights_numpy`, `recommend_latent_dim`).

Purely opt-in; zero changes to default adapter or runtime behavior.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


@dataclass
class MlaCompressionResult:
    """Factorized MLA KV projection weights and exact reconstruction metrics."""

    w_dkv: np.ndarray  # [d_c, d_model]
    w_uk: np.ndarray   # [n_kv_heads, d_head, d_c]
    w_uv: np.ndarray   # [n_kv_heads, d_v, d_c]
    d_c: int
    d_rope: int
    n_kv_heads: int
    d_head: int
    d_v: int
    d_model: int
    kv_compression_ratio: float
    key_rel_frobenius_err: float
    value_rel_frobenius_err: float
    joint_rel_frobenius_err: float
    explained_variance_ratio: float
    singular_values: np.ndarray
    calib_key_rel_err: Optional[float] = None
    calib_value_rel_err: Optional[float] = None

    @property
    def standard_kv_floats_per_token(self) -> int:
        return self.n_kv_heads * (self.d_head + self.d_v)

    @property
    def mla_kv_floats_per_token(self) -> int:
        return self.d_c + self.d_rope


def recommend_latent_dim(
    n_kv_heads: int,
    d_head: int,
    d_v: Optional[int] = None,
    d_rope: int = 0,
    target_ratio: float = 12.0,
    alignment: int = 16,
) -> int:
    """Choose an SIMD-aligned latent dimension d_c to hit a target KV compression ratio.

    The KV compression ratio is:
        ratio = (n_kv_heads * (d_head + d_v)) / (d_c + d_rope).
    """
    if n_kv_heads <= 0 or d_head <= 0:
        raise ValueError("n_kv_heads and d_head must be > 0")
    dv = d_head if d_v is None else d_v
    if dv <= 0 or d_rope < 0 or target_ratio <= 0.0 or alignment <= 0:
        raise ValueError("invalid arguments to recommend_latent_dim")

    total_kv = n_kv_heads * (d_head + dv)
    raw_dc = int(round(total_kv / target_ratio)) - d_rope
    aligned = max(alignment, (raw_dc // alignment) * alignment)
    if aligned >= total_kv:
        aligned = max(1, total_kv // 2)
    return aligned


def _normalize_kv_matrix(
    w: np.ndarray, n_kv_heads: int, head_dim: int, name: str
) -> np.ndarray:
    arr = np.asarray(w, dtype=np.float64)
    if arr.ndim == 3:
        if arr.shape[0] != n_kv_heads or arr.shape[1] != head_dim:
            raise ValueError(
                f"{name} shape {arr.shape} does not match "
                f"(n_kv_heads={n_kv_heads}, head_dim={head_dim}, d_model)"
            )
        return arr.reshape(n_kv_heads * head_dim, arr.shape[2])
    if arr.ndim == 2:
        if arr.shape[0] != n_kv_heads * head_dim:
            raise ValueError(
                f"{name} rows {arr.shape[0]} != n_kv_heads * head_dim ({n_kv_heads * head_dim})"
            )
        return arr
    raise ValueError(f"{name} must be 2D or 3D, got ndim={arr.ndim}")


def transmla_compress_kv(
    w_k: np.ndarray,
    w_v: np.ndarray,
    n_kv_heads: int,
    d_head: int,
    d_c: int,
    *,
    d_v: Optional[int] = None,
    d_rope: int = 0,
    calib_hidden: Optional[np.ndarray] = None,
    damping: float = 1e-6,
    balance_kv_norms: bool = True,
    split_mode: str = "sqrt",
    output_dtype: np.dtype = np.float32,
) -> MlaCompressionResult:
    """Factorize dense (W_K, W_V) into optimal low-rank MLA (W_DKV, W_UK, W_UV).

    Args:
        w_k: Key projection, shape [n_kv_heads * d_head, d_model] or [n_kv_heads, d_head, d_model].
        w_v: Value projection, shape [n_kv_heads * d_v, d_model] or [n_kv_heads, d_v, d_model].
        n_kv_heads: Number of KV heads in the source layer.
        d_head: Key head dimension.
        d_c: Target compressed KV latent dimension.
        d_v: Value head dimension (defaults to d_head).
        d_rope: Decoupled RoPE key dimension (used for KV compression ratio accounting).
        calib_hidden: Optional calibration activations H of shape [N, d_model] for
            activation-weighted SVD (minimizing output reconstruction error on H).
        damping: Tikhonov regularization for covariance Cholesky when calib_hidden is given.
        balance_kv_norms: If True, balance Frobenius norms of W_K and W_V prior to SVD so
            neither dominates the shared latent subspace, then undo scaling on W_UK.
        split_mode: How to distribute singular values between up and down projections:
            "sqrt" (balanced, default), "right" (W_DKV absorbs Sigma), or "left" (W_UKV absorbs Sigma).
        output_dtype: Output NumPy dtype for factor matrices (default float32).

    Returns:
        MlaCompressionResult with factorized weights and exact reconstruction/compression metrics.
    """
    dv = d_head if d_v is None else d_v
    if n_kv_heads <= 0 or d_head <= 0 or dv <= 0 or d_c <= 0 or d_rope < 0:
        raise ValueError("n_kv_heads, d_head, d_v, d_c must be > 0 and d_rope >= 0")
    if split_mode not in ("sqrt", "right", "left"):
        raise ValueError(f"unsupported split_mode: {split_mode!r}")

    wk_2d = _normalize_kv_matrix(w_k, n_kv_heads, d_head, "w_k")
    wv_2d = _normalize_kv_matrix(w_v, n_kv_heads, dv, "w_v")
    if wk_2d.shape[1] != wv_2d.shape[1]:
        raise ValueError(
            f"d_model mismatch between w_k ({wk_2d.shape[1]}) and w_v ({wv_2d.shape[1]})"
        )

    d_model = wk_2d.shape[1]
    dk_rows = n_kv_heads * d_head
    dv_rows = n_kv_heads * dv
    max_rank = min(dk_rows + dv_rows, d_model)
    if d_c > max_rank:
        raise ValueError(f"d_c ({d_c}) exceeds max achievable rank ({max_rank})")

    # Optional K/V Frobenius norm balancing so both subspaces get fair singular energy.
    norm_k = float(np.linalg.norm(wk_2d, ord="fro"))
    norm_v = float(np.linalg.norm(wv_2d, ord="fro"))
    if balance_kv_norms and norm_k > 0.0 and norm_v > 0.0:
        gamma = norm_v / norm_k
    else:
        gamma = 1.0

    w_joint = np.vstack([wk_2d * gamma, wv_2d])  # [dk_rows + dv_rows, d_model]

    # Activation-weighted whitening (if calibration activations H are provided)
    chol_l: Optional[np.ndarray] = None
    h_mat: Optional[np.ndarray] = None
    if calib_hidden is not None:
        h_mat = np.asarray(calib_hidden, dtype=np.float64)
        if h_mat.ndim != 2 or h_mat.shape[1] != d_model or h_mat.shape[0] < 1:
            raise ValueError(
                f"calib_hidden must have shape [N, {d_model}] with N >= 1, got {h_mat.shape}"
            )
        cov = (h_mat.T @ h_mat) / float(h_mat.shape[0])
        diag_scale = float(np.mean(np.diag(cov))) if d_model > 0 else 1.0
        reg = max(damping, 1e-12) * max(diag_scale, 1.0)
        cov_reg = cov + reg * np.eye(d_model, dtype=np.float64)
        chol_l = np.linalg.cholesky(cov_reg)  # cov_reg = L @ L^T
        target_mat = w_joint @ chol_l
    else:
        target_mat = w_joint

    u, s, vt = np.linalg.svd(target_mat, full_matrices=False)
    total_energy = float(np.sum(s ** 2))
    kept_energy = float(np.sum(s[:d_c] ** 2))
    explained_var = kept_energy / total_energy if total_energy > 0.0 else 1.0

    u_r = u[:, :d_c]     # [dk_rows + dv_rows, d_c]
    s_r = s[:d_c]        # [d_c]
    vt_r = vt[:d_c, :]   # [d_c, d_model]

    if split_mode == "sqrt":
        sqrt_s = np.sqrt(np.maximum(s_r, 0.0))
        w_ukv = u_r * sqrt_s[None, :]
        w_dkv_white = sqrt_s[:, None] * vt_r
    elif split_mode == "right":
        w_ukv = u_r
        w_dkv_white = s_r[:, None] * vt_r
    else:  # "left"
        w_ukv = u_r * s_r[None, :]
        w_dkv_white = vt_r

    if chol_l is not None:
        # Unwhiten: W_DKV = W_DKV_white @ L^{-1}  <=>  L^T @ W_DKV^T = W_DKV_white^T
        w_dkv_64 = np.linalg.solve(chol_l.T, w_dkv_white.T).T
    else:
        w_dkv_64 = w_dkv_white

    w_uk_2d = w_ukv[:dk_rows, :] / gamma
    w_uv_2d = w_ukv[dk_rows:, :]

    # Exact reconstruction error metrics in float64
    wk_hat = w_uk_2d @ w_dkv_64
    wv_hat = w_uv_2d @ w_dkv_64
    key_err = float(np.linalg.norm(wk_2d - wk_hat, ord="fro")) / max(norm_k, 1e-12)
    val_err = float(np.linalg.norm(wv_2d - wv_hat, ord="fro")) / max(norm_v, 1e-12)
    joint_norm = float(np.linalg.norm(np.vstack([wk_2d, wv_2d]), ord="fro"))
    joint_err = float(
        np.linalg.norm(np.vstack([wk_2d - wk_hat, wv_2d - wv_hat]), ord="fro")
    ) / max(joint_norm, 1e-12)

    calib_k_err: Optional[float] = None
    calib_v_err: Optional[float] = None
    if h_mat is not None:
        k_true = h_mat @ wk_2d.T
        k_pred = (h_mat @ w_dkv_64.T) @ w_uk_2d.T
        v_true = h_mat @ wv_2d.T
        v_pred = (h_mat @ w_dkv_64.T) @ w_uv_2d.T
        calib_k_err = float(np.linalg.norm(k_true - k_pred, ord="fro")) / max(
            float(np.linalg.norm(k_true, ord="fro")), 1e-12
        )
        calib_v_err = float(np.linalg.norm(v_true - v_pred, ord="fro")) / max(
            float(np.linalg.norm(v_true, ord="fro")), 1e-12
        )

    kv_ratio = float(dk_rows + dv_rows) / float(d_c + d_rope)

    return MlaCompressionResult(
        w_dkv=w_dkv_64.astype(output_dtype, copy=False),
        w_uk=w_uk_2d.reshape(n_kv_heads, d_head, d_c).astype(output_dtype, copy=False),
        w_uv=w_uv_2d.reshape(n_kv_heads, dv, d_c).astype(output_dtype, copy=False),
        d_c=d_c,
        d_rope=d_rope,
        n_kv_heads=n_kv_heads,
        d_head=d_head,
        d_v=dv,
        d_model=d_model,
        kv_compression_ratio=kv_ratio,
        key_rel_frobenius_err=key_err,
        value_rel_frobenius_err=val_err,
        joint_rel_frobenius_err=joint_err,
        explained_variance_ratio=explained_var,
        singular_values=s.astype(np.float64, copy=False),
        calib_key_rel_err=calib_k_err,
        calib_value_rel_err=calib_v_err,
    )


def absorb_weights_numpy(
    w_q: np.ndarray,
    w_uk: np.ndarray,
    w_o: np.ndarray,
    w_uv: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Offline NumPy weight absorption matching `src/photon_mla_absorbed.h`.

    Args:
        w_q:  [n_heads, d_head, d_model]
        w_uk: [n_heads, d_head, d_c]
        w_o:  [d_model, n_heads * d_v]
        w_uv: [n_heads, d_v, d_c]

    Returns:
        (w_q_abs, w_o_abs) with shapes:
          w_q_abs: [n_heads, d_c, d_model]  where W_h^{Q,abs} = (W_h^{UK})^T W_h^Q
          w_o_abs: [n_heads, d_model, d_c]  where W_h^{O,abs} = W_h^O W_h^{UV}
    """
    n_heads, d_head, d_model = w_q.shape
    _, d_head_uk, d_c = w_uk.shape
    _, d_v, d_c_uv = w_uv.shape
    if d_head != d_head_uk or d_c != d_c_uv:
        raise ValueError("dimension mismatch between w_q, w_uk, and w_uv")
    if w_o.shape != (d_model, n_heads * d_v):
        raise ValueError(f"w_o must have shape ({d_model}, {n_heads * d_v}), got {w_o.shape}")

    # W_h^{Q,abs} = (W_h^{UK})^T @ W_h^Q -> [n_heads, d_c, d_model]
    w_q_abs = np.einsum("hkc,hkm->hcm", w_uk.astype(np.float64), w_q.astype(np.float64))

    # W_h^{O,abs} = W_h^O @ W_h^{UV} -> [n_heads, d_model, d_c]
    w_o_heads = w_o.astype(np.float64).reshape(d_model, n_heads, d_v).transpose(1, 0, 2)
    w_o_abs = np.einsum("hmv,hvc->hmc", w_o_heads, w_uv.astype(np.float64))

    return w_q_abs.astype(w_q.dtype), w_o_abs.astype(w_o.dtype)
