"""Fit only the PHOTON sidecar on labelled text with a frozen GGUF backbone."""
import hashlib
import math
import numpy as np

try:
    import torch
    from torch import nn
    from torch.nn import functional as F
except ImportError as _torch_err:  # pragma: no cover
    torch = None
    nn = None
    F = None
    _TORCH_IMPORT_ERROR = _torch_err
else:
    _TORCH_IMPORT_ERROR = None

try:
    from transformers import AutoModelForCausalLM
except ImportError as _tf_err:  # pragma: no cover
    AutoModelForCausalLM = None
    _TRANSFORMERS_IMPORT_ERROR = _tf_err
else:
    _TRANSFORMERS_IMPORT_ERROR = None

try:
    from calibration_data import TorchBackendUnavailable, examples, tokenize, write_sidecar
except ImportError as _cal_data_err:  # pragma: no cover
    class TorchBackendUnavailable(RuntimeError):
        pass
    examples = tokenize = write_sidecar = None
    _CAL_DATA_IMPORT_ERROR = _cal_data_err
else:
    _CAL_DATA_IMPORT_ERROR = None
from photon_adapter.losses import pack_sparse_topk_targets, sparse_topk_tail_kl


def _is_torch_tensor(value) -> bool:
    return torch is not None and isinstance(value, torch.Tensor)


def _hmt_sketch_svd(x_np: np.ndarray, target_rank: int, oversample: int = 16,
                    power_iters: int = 2, seed: int = 42):
    """Halko-Martinsson-Tropp randomized thin SVD of X (N, p) in O(N * p * ell).

    Returns ``(U, s, Vt, Q)`` where ``X ~= U @ diag(s) @ Vt`` with rank ``ell``,
    and ``Q`` is the ``(N, ell)`` orthonormal range basis. Never forms ``N x N``
    or ``p x p`` matrices.
    """
    n_samples, p_dim = x_np.shape
    ell = min(n_samples, p_dim, max(1, int(target_rank) + max(0, int(oversample))))
    rng = np.random.default_rng(seed)
    omega = rng.standard_normal((p_dim, ell), dtype=np.float64)
    y_mat = x_np @ omega  # (N, ell)
    q_mat, _ = np.linalg.qr(y_mat, mode="reduced")
    for _ in range(max(0, int(power_iters))):
        z_mat = x_np.T @ q_mat  # (p, ell)
        q_z, _ = np.linalg.qr(z_mat, mode="reduced")
        y_mat = x_np @ q_z  # (N, ell)
        q_mat, _ = np.linalg.qr(y_mat, mode="reduced")
    b_mat = q_mat.T @ x_np  # (ell, p)
    u_hat, s_vals, vt = np.linalg.svd(b_mat, full_matrices=False)
    u_mat = q_mat @ u_hat  # (N, ell)
    return u_mat, s_vals, vt, q_mat


def hmt_randomized_rrr(X, R, rank: int, lam: float = 1e-2, oversample: int = 16,
                       power_iters: int = 2, seed: int = 42, return_basis: bool = False):
    """Closed-form Ridge Reduced-Rank Regression via HMT Randomized SVD in O(N * (p + q) * ell).

    Solves:
        min_{rank(B) <= rank} ||R - X B||_F^2 + lam * ||B||_F^2
    without ever forming an ``N x N`` Gram matrix, scaling linearly in ``N`` for ``N > 256``.

    Returns ``(down, up)`` with shapes ``(rank, p)`` and ``(q, rank)`` such that
    ``B = down.T @ up.T``. When ``return_basis=True``, returns ``(down, up, Q)``
    where ``Q`` is the ``(N, ell)`` orthonormal HMT basis reusable for leverage scores.
    """
    is_torch = _is_torch_tensor(X) or _is_torch_tensor(R)
    if is_torch:
        device = X.device if _is_torch_tensor(X) else R.device
        dtype = X.dtype if _is_torch_tensor(X) else R.dtype
        x_np = X.detach().cpu().to(torch.float64).numpy()
        r_np = R.detach().cpu().to(torch.float64).numpy()
    else:
        x_np = np.asarray(X, dtype=np.float64)
        r_np = np.asarray(R, dtype=np.float64)
        dtype = np.asarray(X).dtype

    if x_np.ndim != 2 or r_np.ndim != 2 or x_np.shape[0] != r_np.shape[0]:
        raise ValueError(f"incompatible shapes X={x_np.shape}, R={r_np.shape}")
    n_samples, p_dim = x_np.shape
    q_dim = r_np.shape[1]
    if rank < 1:
        raise ValueError(f"rank must be >= 1; got {rank}")
    if lam <= 0.0 or not math.isfinite(lam):
        raise ValueError(f"lam must be strictly positive and finite; got {lam}")

    u_mat, s_vals, vt_x, q_basis = _hmt_sketch_svd(
        x_np, target_rank=rank, oversample=oversample, power_iters=power_iters, seed=seed,
    )
    s2 = s_vals * s_vals
    inv_s2_lam = 1.0 / (s2 + lam)

    ut_r = u_mat.T @ r_np  # (ell, q)
    w_scale = np.sqrt(s2 * inv_s2_lam)
    w_mat = w_scale[:, None] * ut_r  # (ell, q)
    _, _, vt_w = np.linalg.svd(w_mat, full_matrices=False)

    eff_rank = min(rank, vt_w.shape[0], p_dim, q_dim, n_samples)
    v_r = vt_w[:eff_rank].T  # (q, eff_rank)
    coeff = (s_vals * inv_s2_lam)[:, None] * (ut_r @ v_r)  # (ell, eff_rank)
    down_eff = coeff.T @ vt_x  # (eff_rank, p)

    down = np.zeros((rank, p_dim), dtype=np.float64)
    up = np.zeros((q_dim, rank), dtype=np.float64)
    down[:eff_rank] = down_eff
    up[:, :eff_rank] = v_r

    if is_torch:
        d_t = torch.from_numpy(down).to(device=device, dtype=dtype)
        u_t = torch.from_numpy(up).to(device=device, dtype=dtype)
        if return_basis:
            return d_t, u_t, torch.from_numpy(q_basis).to(device=device, dtype=dtype)
        return d_t, u_t
    out_dtype = np.float64 if dtype == np.float64 else np.float32
    d_out = down.astype(out_dtype, copy=False)
    u_out = up.astype(out_dtype, copy=False)
    if return_basis:
        return d_out, u_out, q_basis.astype(out_dtype, copy=False)
    return d_out, u_out


def alternating_diagonal_rrr_hoisted(
    H,
    T,
    rank: int,
    lam_g: float = 1e-3,
    lam_r: float = 1e-3,
    iters: int = 3,
    use_hmt: bool = False,
    oversample: int = 16,
    power_iters: int = 2,
    seed: int = 42,
):
    """Loop-hoisted closed-form alternating solver for condition()'s (gate, bias, down, up).

    Factors ``H`` ONCE outside the alternating loop instead of re-factoring on every
    iteration. When ``use_hmt=False`` (default), produces an exact match to unhoisted
    ``alternating_diagonal_rrr``. When ``use_hmt=True``, hoists an HMT randomized SVD
    of ``H`` for linear-in-``N`` scaling.
    """
    is_torch = _is_torch_tensor(H) or _is_torch_tensor(T)
    if is_torch:
        device = H.device if _is_torch_tensor(H) else T.device
        dtype = H.dtype if _is_torch_tensor(H) else T.dtype
        h_np = H.detach().cpu().to(torch.float64).numpy()
        t_np = T.detach().cpu().to(torch.float64).numpy()
    else:
        h_np = np.asarray(H, dtype=np.float64)
        t_np = np.asarray(T, dtype=np.float64)
        dtype = np.asarray(H).dtype

    if h_np.ndim != 2:
        raise ValueError(f"H must be 2D (N, d); got shape {h_np.shape}")
    n_samples, width = h_np.shape
    if t_np.ndim == 3:
        if t_np.shape[0] != n_samples or t_np.shape[2] != width:
            raise ValueError(f"incompatible T shape {t_np.shape} for H shape {h_np.shape}")
        prefix = t_np.shape[1]
    elif t_np.ndim == 2:
        if t_np.shape[0] != n_samples or t_np.shape[1] % width != 0:
            raise ValueError(f"incompatible T shape {t_np.shape} for H shape {h_np.shape}")
        prefix = t_np.shape[1] // width
        t_np = t_np.reshape(n_samples, prefix, width)
    else:
        raise ValueError(f"T must be 2D or 3D; got shape {t_np.shape}")
    if iters < 1:
        raise ValueError(f"iters must be >= 1; got {iters}")
    if rank < 1:
        raise ValueError(f"rank must be >= 1; got {rank}")
    if lam_g <= 0.0 or lam_r <= 0.0:
        raise ValueError("lam_g and lam_r must be strictly positive")

    # Precompute per-coordinate 2x2 normal-equation statistics for (gate, bias).
    s_hh = np.sum(h_np * h_np, axis=0) + lam_g  # (d,)
    s_h = np.sum(h_np, axis=0)  # (d,)
    s_11 = float(n_samples) + lam_g
    det = s_hh * s_11 - s_h * s_h  # (d,)

    # Hoist factorization of H ONCE outside the alternating loop.
    if use_hmt:
        u_mat, s_vals, vt_h, _ = _hmt_sketch_svd(
            h_np, target_rank=rank, oversample=oversample, power_iters=power_iters, seed=seed,
        )
        s2 = s_vals * s_vals
        inv_s2_lam = 1.0 / (s2 + lam_r)
        w_scale = np.sqrt(s2 * inv_s2_lam)
        hoisted_ut_h = (s_vals * inv_s2_lam)[:, None] * vt_h  # (ell, d)
        left_basis_t = u_mat.T  # (ell, N)
    elif n_samples <= width:
        gram = h_np @ h_np.T
        gram = 0.5 * (gram + gram.T)
        eigvals, eigvecs = np.linalg.eigh(gram)
        s2 = np.maximum(eigvals, 0.0)
        inv_s2_lam = 1.0 / (s2 + lam_r)
        w_scale = np.sqrt(s2 * inv_s2_lam)
        left_basis_t = eigvecs.T  # (N, N)
        hoisted_ut_h = inv_s2_lam[:, None] * (left_basis_t @ h_np)  # (N, d)
    else:
        u_mat, s_vals, vt_h = np.linalg.svd(h_np, full_matrices=False)
        s2 = s_vals * s_vals
        inv_s2_lam = 1.0 / (s2 + lam_r)
        w_scale = np.sqrt(s2 * inv_s2_lam)
        left_basis_t = u_mat.T  # (d, N)
        hoisted_ut_h = (s_vals * inv_s2_lam)[:, None] * vt_h  # (d, d)

    q_dim = prefix * width
    gate = np.ones((prefix, width), dtype=np.float64)
    bias = np.zeros((prefix, width), dtype=np.float64)
    down = np.zeros((rank, width), dtype=np.float64)
    up = np.zeros((q_dim, rank), dtype=np.float64)
    lowrank_pred = np.zeros((n_samples, prefix, width), dtype=np.float64)

    for _ in range(iters):
        # Step A: Exact closed-form per-coordinate affine update holding low-rank fixed.
        y_res = t_np - lowrank_pred  # (N, P, d)
        r_h = np.einsum("nd,npd->pd", h_np, y_res) + lam_g  # (P, d)
        r_1 = np.sum(y_res, axis=0)  # (P, d)
        gate = (s_11 * r_h - s_h[None, :] * r_1) / det[None, :]
        bias = (s_hh[None, :] * r_1 - s_h[None, :] * r_h) / det[None, :]

        # Step B: Closed-form RRR update reusing hoisted factorization of H.
        residual = (t_np - h_np[:, None, :] * gate[None, :, :] - bias[None, :, :]).reshape(
            n_samples, q_dim,
        )
        ut_r = left_basis_t @ residual  # (k_h, q)
        w_mat = w_scale[:, None] * ut_r
        _, _, vt_w = np.linalg.svd(w_mat, full_matrices=False)

        eff_rank = min(rank, vt_w.shape[0], width, q_dim, n_samples)
        v_r = vt_w[:eff_rank].T  # (q, eff_rank)
        down_eff = (ut_r @ v_r).T @ hoisted_ut_h  # (eff_rank, d)

        down.fill(0.0)
        up.fill(0.0)
        down[:eff_rank] = down_eff
        up[:, :eff_rank] = v_r
        lowrank_pred = ((h_np @ down.T) @ up.T).reshape(n_samples, prefix, width)

    if is_torch:
        return (
            torch.from_numpy(gate).to(device=device, dtype=dtype),
            torch.from_numpy(bias).to(device=device, dtype=dtype),
            torch.from_numpy(down).to(device=device, dtype=dtype),
            torch.from_numpy(up).to(device=device, dtype=dtype),
        )
    out_dtype = np.float64 if dtype == np.float64 else np.float32
    return (
        gate.astype(out_dtype, copy=False),
        bias.astype(out_dtype, copy=False),
        down.astype(out_dtype, copy=False),
        up.astype(out_dtype, copy=False),
    )


def row_token_features(rows, dim: int = 64) -> np.ndarray:
    """Build a lightweight deterministic L2-normalized hashed token-count sketch (N, dim)."""
    n_rows = len(rows)
    feats = np.zeros((n_rows, dim), dtype=np.float64)
    for i, row in enumerate(rows):
        ids = row.get("ids") or row.get("document_ids") or []
        if len(ids) == 0:
            feats[i, 0] = 1.0
            continue
        arr = np.asarray(ids, dtype=np.int64)
        buckets = (arr * 2654435761) % dim
        np.add.at(feats[i], buckets, 1.0)
        norm = float(np.linalg.norm(feats[i]))
        if norm > 0.0:
            feats[i] /= norm
    return feats


class ActiveCoreSetSampler:
    """Leverage-score + scale-matched online gradient-norm adaptive sampler.

    Initializes structural importance from statistical leverage scores
    ``l_i = ||Q[i, :]||_2^2`` (reusing an orthonormal HMT basis ``Q``), blends with
    scale-matched online gradient-norm EMAs, and returns clipped Horvitz-Thompson
    importance weights ``w_i in [w_min, w_max]`` (default ``[0.2, 5.0]``).
    """

    def __init__(
        self,
        n_items: int,
        *,
        basis_q=None,
        features=None,
        rank: int = 16,
        oversample: int = 8,
        power_iters: int = 1,
        grad_weight: float = 0.5,
        ema_beta: float = 0.7,
        explore_eps: float = 0.05,
        weight_clip: tuple[float, float] = (0.2, 5.0),
        seed: int = 42,
    ):
        if int(n_items) < 1:
            raise ValueError(f"n_items must be >= 1; got {n_items}")
        self.n_items = int(n_items)
        self.grad_weight = float(np.clip(grad_weight, 0.0, 1.0))
        self.ema_beta = float(np.clip(ema_beta, 0.0, 0.999))
        self.explore_eps = float(np.clip(explore_eps, 0.0, 1.0))
        self.w_min, self.w_max = float(weight_clip[0]), float(weight_clip[1])
        if self.w_min <= 0.0 or self.w_min > self.w_max:
            raise ValueError(f"invalid weight_clip={weight_clip}")
        self.rng = np.random.default_rng(seed)

        if basis_q is not None:
            q_np = np.asarray(basis_q, dtype=np.float64)
            if q_np.ndim != 2 or q_np.shape[0] != self.n_items:
                raise ValueError(f"basis_q shape {q_np.shape} does not match n_items={self.n_items}")
            self.basis_q = q_np
            self.leverage = np.sum(q_np * q_np, axis=1)
        elif features is not None:
            x_np = np.asarray(features, dtype=np.float64)
            if x_np.ndim != 2 or x_np.shape[0] != self.n_items:
                raise ValueError(f"features shape {x_np.shape} does not match n_items={self.n_items}")
            _, _, _, q_np = _hmt_sketch_svd(
                x_np, target_rank=min(rank, self.n_items, x_np.shape[1]),
                oversample=oversample, power_iters=power_iters, seed=seed,
            )
            self.basis_q = q_np
            self.leverage = np.sum(q_np * q_np, axis=1)
        else:
            self.basis_q = None
            self.leverage = np.ones(self.n_items, dtype=np.float64)

        lev_mean = float(np.mean(self.leverage))
        if lev_mean > 1e-12:
            self._lev_norm = np.maximum(self.leverage, 1e-12) / lev_mean
        else:
            self._lev_norm = np.ones(self.n_items, dtype=np.float64)

        self.grad_ema = np.zeros(self.n_items, dtype=np.float64)
        self.seen = np.zeros(self.n_items, dtype=bool)
        self.total_updates = 0

    def probabilities(self) -> np.ndarray:
        """Return current scale-matched sampling distribution over ``n_items``."""
        if not np.any(self.seen) or self.grad_weight <= 0.0:
            score = self._lev_norm.copy()
        else:
            seen_vals = self.grad_ema[self.seen]
            default_g = float(np.median(seen_vals)) if len(seen_vals) > 0 else 1.0
            g_filled = np.where(self.seen, self.grad_ema, max(default_g, 1e-12))
            g_mean = float(np.mean(g_filled))
            g_norm = (g_filled / g_mean) if g_mean > 1e-12 else np.ones(self.n_items, dtype=np.float64)
            # Ramp online gradient weight smoothly as coverage grows, keeping scale matched.
            coverage = float(np.mean(self.seen))
            alpha = self.grad_weight * max(0.25, coverage)
            score = (1.0 - alpha) * self._lev_norm + alpha * g_norm
        score = np.maximum(score, 1e-12)
        probs = score / float(np.sum(score))
        probs = (1.0 - self.explore_eps) * probs + self.explore_eps / self.n_items
        probs /= float(np.sum(probs))
        return probs

    def horvitz_thompson_weights(self, indices, probs=None) -> np.ndarray:
        """Compute clipped Horvitz-Thompson weights ``clip(1 / (N * p_i), w_min, w_max)``."""
        p = self.probabilities() if probs is None else probs
        idx = np.asarray(indices, dtype=np.int64)
        raw = 1.0 / np.maximum(self.n_items * p[idx], 1e-12)
        return np.clip(raw, self.w_min, self.w_max)

    def sample(self, batch_size: int = 1, replace: bool = True) -> tuple[np.ndarray, np.ndarray]:
        """Draw ``batch_size`` indices and their clipped Horvitz-Thompson weights."""
        k = int(batch_size)
        if not replace:
            k = min(k, self.n_items)
        probs = self.probabilities()
        indices = self.rng.choice(self.n_items, size=k, replace=replace, p=probs).astype(np.int64)
        weights = self.horvitz_thompson_weights(indices, probs=probs)
        return indices, weights

    def sample_one(self) -> tuple[int, float]:
        """Draw a single index and its clipped Horvitz-Thompson scalar weight."""
        idx, w = self.sample(batch_size=1, replace=True)
        return int(idx[0]), float(w[0])

    def update(self, indices, grad_norms) -> None:
        """Update online gradient-norm EMAs for observed example indices."""
        idx_arr = np.atleast_1d(np.asarray(indices, dtype=np.int64))
        gn_arr = np.atleast_1d(np.asarray(grad_norms, dtype=np.float64))
        if gn_arr.size == 1 and idx_arr.size > 1:
            gn_arr = np.full(idx_arr.size, float(gn_arr[0]), dtype=np.float64)
        for i, g in zip(idx_arr, gn_arr):
            if not (0 <= i < self.n_items) or not math.isfinite(float(g)):
                continue
            val = max(float(g), 1e-12)
            if not self.seen[i]:
                self.grad_ema[i] = val
                self.seen[i] = True
            else:
                self.grad_ema[i] = self.ema_beta * self.grad_ema[i] + (1.0 - self.ema_beta) * val
            self.total_updates += 1

    def select_subset(self, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Select a deterministic-size core-set of ``k`` unique indices + clipped HT weights."""
        return self.sample(batch_size=min(int(k), self.n_items), replace=False)


class _SpectralMajorizedFactor:
    """Rank-m spectral-majorized covariance with exact Woodbury inverse and tail floor tau."""

    def __init__(self, dim: int, rank_m: int = 32, damping: float = 1e-3, cov_ema: float = 0.85):
        self.dim = int(dim)
        self.rank_m = min(int(rank_m), self.dim)
        self.damping = float(damping)
        self.cov_ema = float(cov_ema)
        self.u_m = np.zeros((self.dim, 0), dtype=np.float64)  # (dim, k)
        self.eigvals = np.zeros((0,), dtype=np.float64)       # (k,)
        self.tail_eig = 0.0                                   # sigma_{m+1}^2
        self.steps = 0

    def update(self, samples: np.ndarray) -> None:
        """Update EMA low-rank spectral sketch from batch ``samples`` of shape ``(B, dim)``."""
        x = np.asarray(samples, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != self.dim or x.shape[0] == 0:
            raise ValueError(f"expected (B, {self.dim}) samples; got {x.shape}")
        b_size = x.shape[0]
        self.steps += 1
        beta = self.cov_ema if self.steps > 1 else 0.0
        scale_new = math.sqrt((1.0 - beta) / b_size)
        new_block = scale_new * x  # (B, dim)

        if self.u_m.shape[1] > 0 and beta > 0.0:
            old_block = (math.sqrt(beta) * np.sqrt(np.maximum(self.eigvals, 0.0)))[:, None] * self.u_m.T
            stacked = np.vstack((old_block, new_block))  # (k + B, dim)
        else:
            stacked = new_block

        # Small Gram eigendecomposition in O((k+B)^2 * dim), never forming (dim x dim).
        gram = stacked @ stacked.T
        gram = 0.5 * (gram + gram.T)
        vals, vecs = np.linalg.eigh(gram)
        order = np.argsort(vals)[::-1]
        vals = np.maximum(vals[order], 0.0)
        vecs = vecs[:, order]

        m = min(self.rank_m, vals.shape[0])
        top_vals = vals[:m]
        self.tail_eig = float(vals[m]) if vals.shape[0] > m else 0.0

        keep = top_vals > 1e-14
        if np.any(keep):
            s_keep = np.sqrt(top_vals[keep])
            self.eigvals = top_vals[keep]
            self.u_m = (stacked.T @ vecs[:, :m][:, keep]) / s_keep[None, :]
        else:
            self.eigvals = np.zeros((0,), dtype=np.float64)
            self.u_m = np.zeros((self.dim, 0), dtype=np.float64)

    @property
    def tau(self) -> float:
        """Spectral-majorization tail floor ``tau = sigma_{m+1}^2 + lambda``."""
        return self.tail_eig + self.damping

    def apply_inverse_right(self, mat: np.ndarray) -> np.ndarray:
        """Compute ``mat @ A_hat^{-1}`` for ``mat`` of shape ``(r, dim)`` in O(r * dim * m)."""
        tau = self.tau
        inv_tau = 1.0 / tau
        out = mat * inv_tau
        if self.u_m.shape[1] == 0:
            return out
        # Woodbury: A_hat^{-1} = (1/tau) I - U_m diag(1/tau - 1/(eig_i + damping)) U_m^T
        # Enforce majorization: effective eig >= tail_eig so coeff >= 0.
        eff_eig = np.maximum(self.eigvals, self.tail_eig)
        coeff = inv_tau - 1.0 / (eff_eig + self.damping)
        proj = mat @ self.u_m  # (r, k)
        return out - (proj * coeff[None, :]) @ self.u_m.T

    def apply_inverse_left(self, mat: np.ndarray) -> np.ndarray:
        """Compute ``A_hat^{-1} @ mat`` for ``mat`` of shape ``(dim, r)`` in O(r * dim * m)."""
        tau = self.tau
        inv_tau = 1.0 / tau
        out = mat * inv_tau
        if self.u_m.shape[1] == 0:
            return out
        eff_eig = np.maximum(self.eigvals, self.tail_eig)
        coeff = inv_tau - 1.0 / (eff_eig + self.damping)
        proj = self.u_m.T @ mat  # (k, r)
        return out - self.u_m @ (coeff[:, None] * proj)


class SpectralMajorizedKFAC:
    """Spectral-Majorized Low-Rank K-FAC Preconditioner for narrow-bottleneck MTP sidecars.

    Exploits bottleneck rank ``r << 2*d, k*d``:
    - Exact ``r x r`` inversion on ``G_D`` (``mtp_down`` pre-act grad cov) and ``A_U`` (``mtp_up`` input cov).
    - Rank-``m`` spectral-majorized Woodbury inverse on ``A_D`` (``2*d x 2*d``) with tail floor
      ``tau = sigma_{m+1}^2 + lam_a``, and optional rank-``m`` spectral-majorized inverse on ``G_U``.
    Works in pure NumPy and optionally attaches PyTorch hooks to ``(mtp_down, mtp_up)``.
    """

    def __init__(
        self,
        in_dim: int,
        rank: int,
        out_dim: int,
        *,
        spectral_rank: int = 32,
        lam_a: float = 1e-3,
        lam_g: float = 1e-3,
        cov_ema: float = 0.85,
        lr: float = 0.25,
        kl_clip: float = 0.05,
        weight_decay: float = 0.0,
        use_g_up: bool = False,
    ):
        self.in_dim = int(in_dim)
        self.rank = int(rank)
        self.out_dim = int(out_dim)
        self.spectral_rank = int(spectral_rank)
        self.lam_a = float(lam_a)
        self.lam_g = float(lam_g)
        self.cov_ema = float(cov_ema)
        self.lr = float(lr)
        self.kl_clip = float(kl_clip)
        self.weight_decay = float(weight_decay)
        self.use_g_up = bool(use_g_up)

        self.a_down_factor = _SpectralMajorizedFactor(
            self.in_dim, rank_m=self.spectral_rank, damping=self.lam_a, cov_ema=self.cov_ema,
        )
        self.g_up_factor = (
            _SpectralMajorizedFactor(
                self.out_dim, rank_m=self.spectral_rank, damping=self.lam_g, cov_ema=self.cov_ema,
            )
            if self.use_g_up
            else None
        )
        self.g_down_cov = np.zeros((self.rank, self.rank), dtype=np.float64)
        self.a_up_cov = np.zeros((self.rank, self.rank), dtype=np.float64)
        self.steps = 0

        # Optional PyTorch hook state
        self._handles = []
        self._modules = None
        self._cache = {}

    @staticmethod
    def _invert_small_spd(cov: np.ndarray, damping: float) -> np.ndarray:
        """Exact r x r SPD inverse via symmetric eigendecomposition."""
        sym = 0.5 * (cov + cov.T)
        vals, vecs = np.linalg.eigh(sym)
        inv_vals = 1.0 / (np.maximum(vals, 0.0) + damping)
        return (vecs * inv_vals[None, :]) @ vecs.T

    def update_factors(self, a_down, g_down, a_up, g_up=None) -> None:
        """Update curvature factors from batch activations/gradients."""
        ad = np.asarray(a_down, dtype=np.float64)
        gd = np.asarray(g_down, dtype=np.float64)
        au = np.asarray(a_up, dtype=np.float64)
        self.steps += 1
        beta = self.cov_ema if self.steps > 1 else 0.0

        self.a_down_factor.update(ad)
        gd_batch = (gd.T @ gd) / max(1, gd.shape[0])
        au_batch = (au.T @ au) / max(1, au.shape[0])
        self.g_down_cov = beta * self.g_down_cov + (1.0 - beta) * gd_batch
        self.a_up_cov = beta * self.a_up_cov + (1.0 - beta) * au_batch

        if self.g_up_factor is not None and g_up is not None:
            self.g_up_factor.update(np.asarray(g_up, dtype=np.float64))

    def precondition(self, grad_down, grad_up) -> tuple[np.ndarray, np.ndarray]:
        """Apply K-FAC preconditioner to ``(grad_down, grad_up)``."""
        gd_np = np.asarray(grad_down, dtype=np.float64)  # (r, in_dim)
        gu_np = np.asarray(grad_up, dtype=np.float64)    # (out_dim, r)

        inv_g_down = self._invert_small_spd(self.g_down_cov, self.lam_g)
        inv_a_up = self._invert_small_spd(self.a_up_cov, self.lam_a)

        # W_down update: (G_D + lam_g I)^{-1} @ grad_down @ A_D_hat^{-1}
        p_down = self.a_down_factor.apply_inverse_right(inv_g_down @ gd_np)

        # W_up update: G_U_hat^{-1} @ grad_up @ (A_U + lam_a I)^{-1}
        p_up = gu_np @ inv_a_up
        if self.g_up_factor is not None and self.g_up_factor.steps > 0:
            p_up = self.g_up_factor.apply_inverse_left(p_up)

        return p_down, p_up

    def step_numpy(self, w_down: np.ndarray, w_up: np.ndarray,
                   grad_down: np.ndarray, grad_up: np.ndarray,
                   lr: float | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Compute KL-clipped K-FAC update on NumPy weights ``(w_down, w_up)``."""
        step_lr = self.lr if lr is None else float(lr)
        p_down, p_up = self.precondition(grad_down, grad_up)
        # KL trust-region scaling
        vg = float(np.sum(grad_down * p_down) + np.sum(grad_up * p_up))
        if self.kl_clip > 0.0 and vg > 0.0:
            nu = min(1.0, math.sqrt(self.kl_clip / (step_lr * step_lr * vg + 1e-12)))
        else:
            nu = 1.0
        eff_lr = step_lr * nu
        if self.weight_decay > 0.0:
            w_down_new = w_down * (1.0 - eff_lr * self.weight_decay) - eff_lr * p_down
            w_up_new = w_up * (1.0 - eff_lr * self.weight_decay) - eff_lr * p_up
        else:
            w_down_new = w_down - eff_lr * p_down
            w_up_new = w_up - eff_lr * p_up
        return w_down_new.astype(w_down.dtype, copy=False), w_up_new.astype(w_up.dtype, copy=False)

    def attach_torch_modules(self, mtp_down, mtp_up) -> None:
        """Attach forward/backward hooks to PyTorch ``(mtp_down, mtp_up)`` Linear layers."""
        if torch is None:
            raise ImportError("attach_torch_modules requires torch")
        self.detach_torch_modules()
        self._modules = (mtp_down, mtp_up)
        self._cache = {}

        def _fwd_down(_mod, inp, _out):
            x = inp[0].detach()
            self._cache["a_down"] = x.reshape(-1, x.shape[-1]).float().cpu().numpy()

        def _bwd_down(_mod, _gin, gout):
            g = gout[0].detach()
            flat = g.reshape(-1, g.shape[-1]).float()
            # Scale batch-mean grad back to per-sample scale.
            self._cache["g_down"] = (flat * flat.shape[0]).cpu().numpy()

        def _fwd_up(_mod, inp, _out):
            x = inp[0].detach()
            self._cache["a_up"] = x.reshape(-1, x.shape[-1]).float().cpu().numpy()

        def _bwd_up(_mod, _gin, gout):
            if self.use_g_up:
                g = gout[0].detach()
                flat = g.reshape(-1, g.shape[-1]).float()
                self._cache["g_up"] = (flat * flat.shape[0]).cpu().numpy()

        self._handles = [
            mtp_down.register_forward_hook(_fwd_down),
            mtp_down.register_full_backward_hook(_bwd_down),
            mtp_up.register_forward_hook(_fwd_up),
            mtp_up.register_full_backward_hook(_bwd_up),
        ]

    def detach_torch_modules(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles = []
        self._cache = {}

    def step_torch(self, lr: float | None = None) -> None:
        """Update curvature factors from hooked tensors and apply K-FAC step to PyTorch weights."""
        if torch is None or self._modules is None:
            raise RuntimeError("SpectralMajorizedKFAC is not attached to PyTorch modules")
        mtp_down, mtp_up = self._modules
        if "a_down" in self._cache and "g_down" in self._cache and "a_up" in self._cache:
            self.update_factors(
                self._cache["a_down"],
                self._cache["g_down"],
                self._cache["a_up"],
                self._cache.get("g_up"),
            )
        if mtp_down.weight.grad is None or mtp_up.weight.grad is None:
            return
        w_d = mtp_down.weight.detach().float().cpu().numpy()
        w_u = mtp_up.weight.detach().float().cpu().numpy()
        g_d = mtp_down.weight.grad.detach().float().cpu().numpy()
        g_u = mtp_up.weight.grad.detach().float().cpu().numpy()
        w_d_new, w_u_new = self.step_numpy(w_d, w_u, g_d, g_u, lr=lr)
        with torch.no_grad():
            mtp_down.weight.copy_(torch.from_numpy(w_d_new).to(
                device=mtp_down.weight.device, dtype=mtp_down.weight.dtype,
            ))
            mtp_up.weight.copy_(torch.from_numpy(w_u_new).to(
                device=mtp_up.weight.device, dtype=mtp_up.weight.dtype,
            ))


def add_r12_args(parser):
    """Register optional Round 12 calibration CLI flags (all off/backward-compatible by default)."""
    parser.add_argument(
        "--sparse-topk-kl", type=int, default=0,
        help="Sparse Top-K + residual tail-bucket KL distillation (0 = full-vocab KL)",
    )
    parser.add_argument(
        "--active-coreset", action="store_true",
        help="Enable leverage-score + online grad-norm ActiveCoreSetSampler",
    )
    parser.add_argument(
        "--mtp-optimizer", choices=("adamw", "kfac"), default="adamw",
        help="Optimizer for MTP sidecar calibration (default: adamw)",
    )
    return parser


_ModuleBase = nn.Module if nn is not None else object


class Hierarchy(_ModuleBase):
    def __init__(self,width,chunk,prefix,rank,scale,mtp_steps=0,mtp_rank=None,
                 salience_heads=1,nonlinear_mlp=False):
        if nn is None:
            raise ImportError(f"Hierarchy requires torch ({_TORCH_IMPORT_ERROR})")
        super().__init__()
        if not (1<=salience_heads<=8 and width%salience_heads==0):
            raise ValueError("invalid salience_heads")
        self.width,self.chunk,self.prefix=width,chunk,prefix
        self.salience_heads=salience_heads
        self.nonlinear_mlp=nonlinear_mlp
        self.mtp_steps=mtp_steps
        self.mtp_rank=mtp_rank or rank
        self.register_buffer("scale",torch.tensor(scale))
        self.chunk_weights=nn.Parameter(torch.linspace(-.5,.5,chunk))
        sal_shape=(width,) if salience_heads==1 else (salience_heads,width)
        self.salience=nn.Parameter(torch.zeros(sal_shape))
        self.chunk_down=nn.Linear(4*width,rank,bias=False)
        self.chunk_up=nn.Linear(rank,width,bias=False)
        self.converter_down=nn.Linear(width,rank,bias=False)
        self.converter_up=nn.Linear(rank,prefix*width,bias=False)
        self.converter_gate=nn.Parameter(torch.ones(prefix,width))
        self.converter_bias=nn.Parameter(torch.zeros(prefix,width))
        nn.init.zeros_(self.chunk_up.weight)
        nn.init.zeros_(self.converter_up.weight)
        if mtp_steps>0:
            self.mtp_down=nn.Linear(2*width,self.mtp_rank,bias=False)
            self.mtp_up=nn.Linear(self.mtp_rank,mtp_steps*width,bias=False)
            nn.init.normal_(self.mtp_up.weight,mean=0.0,std=0.02/(self.mtp_rank**0.5))

    @staticmethod
    def unit(x):
        x=x.float()
        return x*x.square().mean(-1,keepdim=True).clamp_min(1e-12).rsqrt()

    def summarize(self,chunks,partial):
        chunks=chunks.float()
        if self.salience_heads==1:
            logits=self.chunk_weights+chunks@self.salience/(self.scale*self.width**.5)
            if partial:
                logits=logits.clone()
                logits[0,:self.chunk-partial]=-torch.inf
            mean=(logits.softmax(-1).unsqueeze(-1)*chunks).sum(-2)
        else:
            # Multi-head split-pooling: each head scores tokens and pools its own embedding slice.
            h=self.salience_heads
            slice_w=self.width//h
            scores=torch.einsum("ncd,hd->nhc",chunks,self.salience)/(self.scale*self.width**.5)
            logits=self.chunk_weights[None,None,:]+scores
            if partial:
                logits=logits.clone()
                logits[0,:,:self.chunk-partial]=-torch.inf
            weights=logits.softmax(-1)
            sliced=chunks.reshape(chunks.shape[0],self.chunk,h,slice_w)
            mean=torch.einsum("nhc,nchs->nhs",weights,sliced).reshape(chunks.shape[0],self.width)
        pooled=chunks.reshape(-1,4,self.chunk//4,self.width).mean(-2).flatten(-2)
        hidden=self.chunk_down(pooled)
        if self.nonlinear_mlp:
            hidden=F.silu(hidden)
        return self.scale*self.unit(mean+self.chunk_up(hidden))

    def condition(self,parent):
        parent=self.unit(parent)
        hidden=self.converter_down(parent)
        if self.nonlinear_mlp:
            hidden=F.silu(hidden)
        correction=self.converter_up(hidden).reshape(self.prefix,self.width)
        return self.scale*(parent.unsqueeze(0)*self.converter_gate+correction+self.converter_bias)

    def predict_mtp(self,hidden,token_emb):
        h=hidden.float()
        e=token_emb.float()
        h_rms=h.square().mean(-1,keepdim=True).clamp_min(1e-12).sqrt()
        z=torch.cat((h/h_rms,self.unit(e)),dim=-1)
        out=self.mtp_up(F.silu(self.mtp_down(z)))
        return h_rms.unsqueeze(-2)*out.reshape(*h.shape[:-1],self.mtp_steps,self.width)


def teacher_targets(model,rows,chunk,tail,device,max_cache_bytes=256<<20,sparse_topk_kl=0):
    output=model.get_output_embeddings()
    vocab=output.weight.shape[0] if output is not None else model.get_input_embeddings().weight.shape[0]
    k_sparse=int(sparse_topk_kl or 0)
    bytes_per_token=(min(k_sparse,vocab)*6+4) if k_sparse>0 else (vocab*2)
    needed=sum((len(r["ids"])-(r["prompt_tokens"]-(tail if tail else r["prompt_tokens"]%chunk)))*bytes_per_token for r in rows)
    if needed>max_cache_bytes:
        return None
    targets=[]
    with torch.no_grad():
        for row in rows:
            ids=torch.tensor(row["ids"],device=device)
            offset=row["prompt_tokens"]
            archived=offset-(tail if tail else offset%chunk)
            logits=model(input_ids=ids[:-1][None],use_cache=False).logits[0,archived-1:]
            if k_sparse>0:
                idx,lp,tail_lp=pack_sparse_topk_targets(logits,k=k_sparse,target_ids=ids[archived:])
                targets.append({
                    "sparse_topk":True,
                    "indices":idx.to("cpu"),
                    "log_probs":lp.to("cpu"),
                    "tail_log_prob":tail_lp.to("cpu"),
                })
            else:
                targets.append(logits.detach().clamp(-65000,65000).to("cpu",dtype=torch.float16))
    return targets


def nll(model,hierarchy,row,tail,device,teacher=None,sparse_topk_kl=0):
    ids=torch.tensor(row["ids"],device=device)
    with torch.no_grad():
        embeddings=model.get_input_embeddings()(ids)
    offset=row["prompt_tokens"]
    chunk=hierarchy.chunk
    initial_tail=tail if tail else offset%chunk
    start_archived=offset-initial_tail
    archived=start_archived
    partial=archived%chunk
    current=embeddings[archived:offset]
    position=offset
    k_sparse=int(sparse_topk_kl or 0)
    is_sparse_teacher=isinstance(teacher,dict) and teacher.get("sparse_topk",False)
    if teacher is not None and not is_sparse_teacher and not isinstance(teacher,torch.Tensor):
        with torch.no_grad():
            raw_t=model(input_ids=ids[:-1][None],use_cache=False).logits[0,start_archived-1:].detach()
            if k_sparse>0:
                idx,lp,tail_lp=pack_sparse_topk_targets(raw_t,k=k_sparse,target_ids=ids[start_archived:])
                teacher={"sparse_topk":True,"indices":idx,"log_probs":lp,"tail_log_prob":tail_lp}
                is_sparse_teacher=True
            else:
                teacher=raw_t
    loss=embeddings.new_zeros((),dtype=torch.float32)
    kl=embeddings.new_zeros((),dtype=torch.float32)
    kl_tokens=0
    while position<len(ids):
        archive=embeddings[:archived]
        if partial:
            archive=F.pad(archive,(0,0,chunk-partial,0))
        summary=hierarchy.summarize(archive.reshape(-1,chunk,hierarchy.width),partial).to(embeddings.dtype)
        parent=model.base_model(inputs_embeds=summary[None],use_cache=False).last_hidden_state[0,-1]
        local=hierarchy.condition(parent).to(embeddings.dtype)
        room=chunk+tail-len(current)
        count=min(len(ids)-position,room)
        inputs=torch.cat((local,current,embeddings[position:position+count-1]),dim=0)
        all_logits=model(inputs_embeds=inputs[None],use_cache=False).logits[0]
        predictions=all_logits[-count:]
        loss=loss+F.cross_entropy(predictions.float(),ids[position:position+count],reduction="sum")
        if teacher is not None:
            student=all_logits[hierarchy.prefix-1:]
            lo=archived-start_archived
            hi=position+count-start_archived
            if is_sparse_teacher:
                kl=kl+sparse_topk_tail_kl(
                    student,
                    teacher["indices"][lo:hi],
                    teacher["log_probs"][lo:hi],
                    teacher["tail_log_prob"][lo:hi],
                    reduction="sum",
                )
            else:
                ref=teacher[lo:hi].to(device=device,dtype=torch.float32)
                kl=kl+F.kl_div(F.log_softmax(student.float(),dim=-1),F.log_softmax(ref,dim=-1),log_target=True,reduction="sum")
            kl_tokens+=student.shape[0]
        position+=count
        if position<len(ids):
            archived+=chunk
            current=embeddings[archived:position]
    ce=loss/(len(ids)-offset)
    return ce+kl/kl_tokens if teacher is not None else ce


def evaluate(model,hierarchy,rows,tail,device):
    with torch.no_grad():
        return sum(nll(model,hierarchy,row,tail,device).item() for row in rows)/len(rows)


def project_output_logits(model,states):
    head=model.get_output_embeddings()
    if head is None:
        weight=model.get_input_embeddings().weight.float()
        logits=F.linear(states.float(),weight)
    else:
        weight=head.weight.float()
        bias=head.bias.float() if getattr(head,"bias",None) is not None else None
        logits=F.linear(states.float(),weight,bias)
    cap=getattr(model.config,"final_logit_softcap",None)
    if cap is not None and cap>0:
        logits=torch.tanh(logits/cap)*cap
    return logits


def collect_mtp_samples(model,hierarchy,rows,tail,device):
    k=hierarchy.mtp_steps
    h_list,e_list,th_list,tid_list,mask_list=[],[],[],[],[]
    with torch.no_grad():
        for row in rows:
            ids=torch.tensor(row["ids"],device=device)
            embeddings=model.get_input_embeddings()(ids)
            offset=row["prompt_tokens"]
            chunk=hierarchy.chunk
            initial_tail=tail if tail else offset%chunk
            archived=offset-initial_tail
            partial=archived%chunk
            current=embeddings[archived:offset]
            position=offset
            while position<len(ids):
                archive=embeddings[:archived]
                if partial:
                    archive=F.pad(archive,(0,0,chunk-partial,0))
                summary=hierarchy.summarize(archive.reshape(-1,chunk,hierarchy.width),partial).to(embeddings.dtype)
                parent=model.base_model(inputs_embeds=summary[None],use_cache=False).last_hidden_state[0,-1]
                local=hierarchy.condition(parent).to(embeddings.dtype)
                room=chunk+tail-len(current)
                count=min(len(ids)-position,room)
                inputs=torch.cat((local,current,embeddings[position:position+count-1]),dim=0)
                hidden=model.base_model(inputs_embeds=inputs[None],use_cache=False).last_hidden_state[0]
                local_hidden=hidden[hierarchy.prefix-1:].float()
                local_ids=ids[archived:position+count]
                local_emb=embeddings[archived:position+count].float()
                span=len(local_ids)
                if span>1:
                    # Vectorized packing of the (span-1) next-token windows.
                    # Identical to the previous per-token loop, but issued as
                    # batched index/mask ops instead of N Python iterations.
                    count_idx=torch.arange(span-1,device=device)[:,None]+1+torch.arange(k,device=device)[None,:]
                    valid=count_idx<span
                    clipped=count_idx.clamp_max(span-1)
                    th_window=local_hidden[clipped].masked_fill(~valid.unsqueeze(-1),0)
                    tid_window=local_ids[clipped].masked_fill(~valid,-100)
                    h_list.append(local_hidden[:-1])
                    e_list.append(local_emb[:-1])
                    th_list.append(th_window)
                    tid_list.append(tid_window)
                    mask_list.append(valid)
                position+=count
                if position<len(ids):
                    archived+=chunk
                    current=embeddings[archived:position]
    if not h_list:
        raise ValueError("calibration rows contain too few in-chunk tokens for MTP training")
    return (torch.cat(h_list),torch.cat(e_list),torch.cat(th_list),
            torch.cat(tid_list),torch.cat(mask_list))


def cache_mtp_teacher_logits(model,target_h,mask,max_cache_bytes=256<<20,sparse_topk_kl=0,target_ids=None):
    """Precompute frozen teacher output logits (or sparse Top-K targets) once if they fit."""
    head=model.get_output_embeddings()
    vocab=head.weight.shape[0] if head is not None else model.get_input_embeddings().weight.shape[0]
    n_rows,k,_=target_h.shape
    k_sparse=int(sparse_topk_kl or 0)
    if k_sparse>0:
        k_eff=min(k_sparse,vocab)
        needed=n_rows*k*(k_eff*6+4)
        if needed>max_cache_bytes:
            return None
        cached_idx=torch.zeros((n_rows,k,k_eff),dtype=torch.int32,device="cpu")
        cached_lp=torch.zeros((n_rows,k,k_eff),dtype=torch.float16,device="cpu")
        cached_tail=torch.full((n_rows,k),float("-inf"),dtype=torch.float32,device="cpu")
        with torch.no_grad():
            for start in range(0,n_rows,32):
                end=min(n_rows,start+32)
                sub_mask=mask[start:end].reshape(-1)
                if not sub_mask.any():
                    continue
                flat_h=target_h[start:end].reshape(-1,target_h.shape[-1])[sub_mask]
                flat_tid=target_ids[start:end].reshape(-1)[sub_mask] if target_ids is not None else None
                proj=project_output_logits(model,flat_h)
                idx,lp,tlp=pack_sparse_topk_targets(proj,k=k_eff,target_ids=flat_tid)
                sub_cpu=sub_mask.cpu()
                b_idx=torch.zeros((end-start)*k,k_eff,dtype=torch.int32,device="cpu")
                b_lp=torch.zeros((end-start)*k,k_eff,dtype=torch.float16,device="cpu")
                b_tlp=torch.full(((end-start)*k,),float("-inf"),dtype=torch.float32,device="cpu")
                b_idx[sub_cpu]=idx.to("cpu")
                b_lp[sub_cpu]=lp.to("cpu")
                b_tlp[sub_cpu]=tlp.to("cpu")
                cached_idx[start:end]=b_idx.reshape(end-start,k,k_eff)
                cached_lp[start:end]=b_lp.reshape(end-start,k,k_eff)
                cached_tail[start:end]=b_tlp.reshape(end-start,k)
        return {"sparse_topk":True,"indices":cached_idx,"log_probs":cached_lp,"tail_log_prob":cached_tail}
    needed=n_rows*k*vocab*2
    if needed>max_cache_bytes:
        return None
    cached=torch.empty((n_rows,k,vocab),dtype=torch.float16,device="cpu")
    with torch.no_grad():
        for start in range(0,n_rows,32):
            end=min(n_rows,start+32)
            sub_mask=mask[start:end].reshape(-1)
            if not sub_mask.any():
                continue
            flat_h=target_h[start:end].reshape(-1,target_h.shape[-1])[sub_mask]
            proj=project_output_logits(model,flat_h).clamp(-65000,65000).to("cpu",dtype=torch.float16)
            buf=torch.zeros((end-start)*k,vocab,dtype=torch.float16,device="cpu")
            buf[sub_mask.cpu()]=proj
            cached[start:end]=buf.reshape(end-start,k,vocab)
    return cached


def mtp_batch_loss(model,hierarchy,h,e,target_h,target_ids,mask,cached_teacher=None,sparse_topk_kl=0):
    draft_h=hierarchy.predict_mtp(h,e)
    # The output head acts independently on each row. Select valid states
    # before projection to avoid materializing vocabulary-sized padded rows.
    valid=mask.reshape(-1)
    d_flat=project_output_logits(model,draft_h.reshape(-1,draft_h.shape[-1])[valid])
    y_flat=target_ids.reshape(-1)[valid]
    is_sparse=isinstance(cached_teacher,dict) and cached_teacher.get("sparse_topk",False)
    k_sparse=int(sparse_topk_kl or 0)
    if is_sparse:
        valid_cpu=valid.cpu()
        idx_f=cached_teacher["indices"].reshape(-1,cached_teacher["indices"].shape[-1])[valid_cpu]
        lp_f=cached_teacher["log_probs"].reshape(-1,cached_teacher["log_probs"].shape[-1])[valid_cpu]
        tlp_f=cached_teacher["tail_log_prob"].reshape(-1)[valid_cpu]
        kl=sparse_topk_tail_kl(d_flat,idx_f,lp_f,tlp_f,reduction="batchmean")
        teacher_top1=idx_f[:,0].to(device=d_flat.device,dtype=torch.long)
    else:
        with torch.no_grad():
            if cached_teacher is not None:
                t_flat=cached_teacher.reshape(-1,cached_teacher.shape[-1])[valid.cpu()].to(
                    device=d_flat.device,dtype=torch.float32)
            else:
                t_flat=project_output_logits(model,target_h.reshape(-1,target_h.shape[-1])[valid])
        if k_sparse>0:
            idx_f,lp_f,tlp_f=pack_sparse_topk_targets(t_flat,k=k_sparse,target_ids=y_flat)
            kl=sparse_topk_tail_kl(d_flat,idx_f,lp_f,tlp_f,reduction="batchmean")
            teacher_top1=idx_f[:,0].to(device=d_flat.device,dtype=torch.long)
        else:
            kl=F.kl_div(F.log_softmax(d_flat,dim=-1),F.log_softmax(t_flat,dim=-1),
                        log_target=True,reduction="batchmean")
            teacher_top1=t_flat.argmax(-1)
    ce=F.cross_entropy(d_flat,y_flat)
    with torch.no_grad():
        acc=(d_flat.argmax(-1)==teacher_top1).float().mean().item()
    return kl+0.1*ce,acc


def _slice_cached_teacher(cached_teacher, indexer):
    if cached_teacher is None:
        return None
    if isinstance(cached_teacher, dict) and cached_teacher.get("sparse_topk", False):
        return {
            "sparse_topk": True,
            "indices": cached_teacher["indices"][indexer],
            "log_probs": cached_teacher["log_probs"][indexer],
            "tail_log_prob": cached_teacher["tail_log_prob"][indexer],
        }
    return cached_teacher[indexer]


def evaluate_mtp(model,hierarchy,samples,batch_size=64,cached_teacher=None,sparse_topk_kl=0):
    h,e,th,tid,mask=samples
    total_loss,total_acc,total_count=0.0,0.0,0
    with torch.no_grad():
        for start in range(0,len(h),batch_size):
            end=min(len(h),start+batch_size)
            weight=int(mask[start:end].sum().item())
            t_slice=_slice_cached_teacher(cached_teacher,slice(start,end))
            loss,acc=mtp_batch_loss(model,hierarchy,h[start:end],e[start:end],
                                    th[start:end],tid[start:end],mask[start:end],
                                    cached_teacher=t_slice,sparse_topk_kl=sparse_topk_kl)
            total_loss+=loss.item()*weight
            total_acc+=acc*weight
            total_count+=weight
    return total_loss/total_count,total_acc/total_count


def train_mtp(model,hierarchy,training,validation,tail,steps,lr,device,
              sparse_topk_kl=0,mtp_optimizer="adamw"):
    train_samples=collect_mtp_samples(model,hierarchy,training,tail,device)
    val_samples=collect_mtp_samples(model,hierarchy,validation,tail,device)
    train_teacher=cache_mtp_teacher_logits(
        model,train_samples[2],train_samples[4],
        sparse_topk_kl=sparse_topk_kl,target_ids=train_samples[3],
    )
    val_teacher=cache_mtp_teacher_logits(
        model,val_samples[2],val_samples[4],
        sparse_topk_kl=sparse_topk_kl,target_ids=val_samples[3],
    )
    initial_loss,initial_acc=evaluate_mtp(
        model,hierarchy,val_samples,cached_teacher=val_teacher,sparse_topk_kl=sparse_topk_kl,
    )
    if not np.isfinite(initial_loss):
        raise ValueError("non-finite initial MTP validation loss")
    mtp_params=[hierarchy.mtp_down.weight,hierarchy.mtp_up.weight]
    best_loss,best_acc=initial_loss,initial_acc
    best_weights={k:v.detach().cpu().clone() for k,v in hierarchy.state_dict().items()
                  if k.startswith("mtp_")}
    mtp_steps_total=max(32,steps*4)
    mtp_lr=max(lr*10.0,3e-3)
    use_kfac=(mtp_optimizer=="kfac")
    kfac=None
    if use_kfac:
        kfac=SpectralMajorizedKFAC(
            in_dim=2*hierarchy.width,
            rank=hierarchy.mtp_rank,
            out_dim=hierarchy.mtp_steps*hierarchy.width,
            lr=min(0.25,max(mtp_lr*10.0,0.05)),
        )
        kfac.attach_torch_modules(hierarchy.mtp_down,hierarchy.mtp_up)
        optimizer=None
        scheduler=None
    else:
        optimizer=torch.optim.AdamW(mtp_params,lr=mtp_lr,weight_decay=0.0)
        scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=mtp_steps_total,eta_min=0.1*mtp_lr)
    h,e,th,tid,mask=train_samples
    batch_size=min(64,len(h))
    eval_every=max(1,mtp_steps_total//4)
    try:
        for step in range(mtp_steps_total):
            if use_kfac:
                for p in mtp_params:
                    if p.grad is not None:
                        p.grad.zero_()
            else:
                optimizer.zero_grad()
            if batch_size<len(h):
                indices=torch.randint(0,len(h),(batch_size,),device=device)
                t_batch=_slice_cached_teacher(train_teacher,indices.cpu())
                loss,_=mtp_batch_loss(model,hierarchy,h[indices],e[indices],
                                      th[indices],tid[indices],mask[indices],
                                      cached_teacher=t_batch,sparse_topk_kl=sparse_topk_kl)
            else:
                loss,_=mtp_batch_loss(model,hierarchy,h,e,th,tid,mask,
                                      cached_teacher=train_teacher,sparse_topk_kl=sparse_topk_kl)
            if not torch.isfinite(loss):
                raise ValueError("non-finite MTP calibration loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mtp_params,1.0)
            if use_kfac:
                cos_decay=0.5*(1.0+math.cos(math.pi*step/max(1,mtp_steps_total)))
                kfac.step_torch(lr=kfac.lr*(0.1+0.9*cos_decay))
            else:
                optimizer.step()
                scheduler.step()
            if (step+1)%eval_every==0 or step+1==mtp_steps_total:
                val_loss,val_acc=evaluate_mtp(
                    model,hierarchy,val_samples,cached_teacher=val_teacher,sparse_topk_kl=sparse_topk_kl,
                )
                if np.isfinite(val_loss) and val_loss<best_loss:
                    best_loss,best_acc=val_loss,val_acc
                    best_weights={k:v.detach().cpu().clone() for k,v in hierarchy.state_dict().items()
                                  if k.startswith("mtp_")}
    finally:
        if kfac is not None:
            kfac.detach_torch_modules()
    state=hierarchy.state_dict()
    for key,value in best_weights.items():
        state[key]=value.to(device)
    hierarchy.load_state_dict(state)
    return {
        "mtp_steps":hierarchy.mtp_steps,
        "mtp_rank":hierarchy.mtp_rank,
        "mtp_optimizer":mtp_optimizer,
        "mtp_val_loss_initial":initial_loss,
        "mtp_val_loss_final":best_loss,
        "mtp_val_top1_acc":best_acc,
    }


def export(module,path,source,config,audit):
    tensors={}
    for key,value in module.state_dict().items():
        if key=="scale":
            tensors["embedding_rms"]=value.detach().cpu().float().numpy().reshape(1)
        else:
            value=value.softmax(-1) if key=="chunk_weights" else value
            tensors[key.removesuffix(".weight")]=value.detach().cpu().float().numpy()
    write_sidecar(path,source,config,audit,tensors)


def train(args,source,source_sha,path):
    if torch is None:
        raise ImportError(f"torch calibration requires torch ({_TORCH_IMPORT_ERROR})")
    if AutoModelForCausalLM is None:
        raise ImportError(f"torch calibration requires transformers ({_TRANSFORMERS_IMPORT_ERROR})")
    mtp_steps=getattr(args,"mtp_steps",0)
    mtp_rank=getattr(args,"mtp_rank",None) or args.rank
    salience_heads=getattr(args,"salience_heads",None) or 1
    nonlinear_mlp=bool(getattr(args,"nonlinear_mlp",False))
    sparse_topk_kl=int(getattr(args,"sparse_topk_kl",0) or 0)
    active_coreset=bool(getattr(args,"active_coreset",False))
    mtp_optimizer=str(getattr(args,"mtp_optimizer","adamw") or "adamw")
    names=("chunk_size","prefix_tokens","rank","prompt_tail_tokens","training_steps")
    config=dict(zip(names,(args.chunk,args.prefix,args.rank,args.tail,args.steps),strict=True))
    if not (4<=args.chunk<=2048 and args.chunk%4==0 and 2<=args.prefix<=32 and
            1<=args.rank<=256 and 0<=args.tail<args.chunk and 1<=args.steps and args.lr>0 and
            0<=mtp_steps<=4 and 1<=mtp_rank<=256 and sparse_topk_kl>=0):
        raise ValueError("invalid calibration dimensions or optimizer settings")
    if mtp_optimizer not in ("adamw","kfac"):
        raise ValueError(f"unsupported mtp_optimizer={mtp_optimizer!r}")
    if mtp_steps>0:
        config["mtp_steps"]=mtp_steps
        config["mtp_rank"]=mtp_rank
    if salience_heads>1:
        config["salience_heads"]=salience_heads
    if nonlinear_mlp:
        config["nonlinear_mlp"]=1
    torch.set_num_threads(min(4,torch.get_num_threads()))
    torch.manual_seed(42)
    train_raw,eval_raw=examples(args.train),examples(args.validation)
    if {r["prompt"] for r in train_raw}&{r["prompt"] for r in eval_raw}:
        raise ValueError("the calibration and validation prompts must be distinct")
    training=tokenize(args.worker,source,train_raw,args.calibration_max_tokens,args.chunk)
    validation=tokenize(args.worker,source,eval_raw,args.calibration_max_tokens,args.chunk)
    try:
        model=AutoModelForCausalLM.from_pretrained(str(source.parent),
            gguf_file=source.name,local_files_only=True,dtype=torch.float32)
    except (OSError,ValueError,NotImplementedError,KeyError) as error:
        raise TorchBackendUnavailable(f"the installed training backend cannot load {source.name}: {error}") from error
    device=torch.device(args.calibration_device)
    model=model.to(device).requires_grad_(False).eval()
    embeddings=model.get_input_embeddings().weight
    indices=torch.linspace(0,len(embeddings)-1,min(512,len(embeddings)),device=embeddings.device).long()
    scale=embeddings[indices].float().square().mean().sqrt().item()
    if not np.isfinite(scale) or scale<=0:raise ValueError("invalid input embedding scale")
    hierarchy=Hierarchy(embeddings.shape[1],args.chunk,args.prefix,args.rank,scale,
                        mtp_steps=mtp_steps,mtp_rank=mtp_rank,
                        salience_heads=salience_heads,nonlinear_mlp=nonlinear_mlp).to(device)
    before=evaluate(model,hierarchy,validation,args.tail,device)
    if not np.isfinite(before):raise ValueError("non-finite held-out calibration metric")
    best_nll,best_gain=before,1.0
    best_state={k:v.detach().cpu().clone() for k,v in hierarchy.state_dict().items()}
    for gain in (0.1,0.3):
        with torch.no_grad():
            hierarchy.converter_gate.fill_(gain)
        score=evaluate(model,hierarchy,validation,args.tail,device)
        if np.isfinite(score) and score<best_nll:
            best_nll,best_gain=score,gain
            best_state={k:v.detach().cpu().clone() for k,v in hierarchy.state_dict().items()}
    with torch.no_grad():
        hierarchy.converter_gate.fill_(best_gain)
    teachers=teacher_targets(model,training,args.chunk,args.tail,device,sparse_topk_kl=sparse_topk_kl)
    sampler=ActiveCoreSetSampler(len(training),features=row_token_features(training),seed=42) if active_coreset else None
    base_params=[p for name,p in hierarchy.named_parameters() if not name.startswith("mtp_")]
    optimizer=torch.optim.AdamW(base_params,lr=args.lr,weight_decay=0.0)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=args.steps,eta_min=0.1*args.lr)
    eval_every=max(1,args.steps//4)
    for index in range(args.steps):
        optimizer.zero_grad()
        if sampler is not None:
            row_idx,ht_weight=sampler.sample_one()
        else:
            row_idx,ht_weight=index%len(training),1.0
        row=training[row_idx]
        target=True if teachers is None else teachers[row_idx]
        loss=nll(model,hierarchy,row,args.tail,device,teacher=target,sparse_topk_kl=sparse_topk_kl)
        if not torch.isfinite(loss):raise ValueError("non-finite calibration loss")
        (loss*ht_weight if sampler is not None else loss).backward()
        grad_norm=float(torch.nn.utils.clip_grad_norm_(base_params,1.0))
        if sampler is not None:
            sampler.update(row_idx,grad_norm/max(ht_weight,1e-6))
        optimizer.step()
        scheduler.step()
        if (index+1)%eval_every==0 or index+1==args.steps:
            score=evaluate(model,hierarchy,validation,args.tail,device)
            if np.isfinite(score) and score<best_nll:
                best_nll=score
                best_state={k:v.detach().cpu().clone() for k,v in hierarchy.state_dict().items()}
    hierarchy.load_state_dict({k:v.to(device) for k,v in best_state.items()})
    after=best_nll
    audit={"validation_nll_initial":before,"validation_nll_final":after,
           "train_examples":len(training),"validation_examples":len(validation),"seed":42,
           "sparse_topk_kl":sparse_topk_kl,"active_coreset":active_coreset}
    if not np.isfinite(after):
        raise ValueError("non-finite held-out calibration metric")
    if mtp_steps>0:
        audit.update(train_mtp(
            model,hierarchy,training,validation,args.tail,args.steps,args.lr,device,
            sparse_topk_kl=sparse_topk_kl,mtp_optimizer=mtp_optimizer,
        ))
    for label,file in (("train",args.train),("validation",args.validation)):
        with file.open("rb") as stream:audit[label+"_sha256"]=hashlib.file_digest(stream,"sha256").hexdigest()
    export(hierarchy,path,source_sha,config,audit)
    return audit
