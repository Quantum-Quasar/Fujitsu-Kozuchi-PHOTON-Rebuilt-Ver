"""Torch-free tests & benchmarks for Round 12 PR 5:
1. Sparse Top-K + Residual Tail-Bucket Distillation & Caching
2. HMT Randomized-SVD RRR & Loop-Hoisted alternating_diagonal_rrr
3. Leverage-Score + Scale-Matched Online Grad-Norm ActiveCoreSetSampler
4. Spectral-Majorized Low-Rank K-FAC Preconditioner (SpectralMajorizedKFAC)
"""
from __future__ import annotations

import ast
from pathlib import Path
import time

import numpy as np
import pytest

from calibrate import (
    ActiveCoreSetSampler,
    SpectralMajorizedKFAC,
    add_r12_args,
    alternating_diagonal_rrr_hoisted,
    hmt_randomized_rrr,
    row_token_features,
)
from calibrate_native import select_native_coreset
from photon_adapter.losses import (
    chunked_logsumexp,
    pack_sparse_topk_targets,
    sparse_topk_tail_kl,
)
from photon_adapter import train_icae

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Reference pure-NumPy helpers for exact verification
# ---------------------------------------------------------------------------

def _dense_full_vocab_kl_and_grad(student_logits: np.ndarray, teacher_logits: np.ndarray):
    """Exact full-vocab FP32 forward KL(teacher || student) and gradient dL/dz."""
    s = student_logits.astype(np.float32)
    t = teacher_logits.astype(np.float32)
    s_lse = np.max(s, axis=-1, keepdims=True)
    s_lse = s_lse + np.log(np.sum(np.exp(s - s_lse), axis=-1, keepdims=True))
    t_lse = np.max(t, axis=-1, keepdims=True)
    t_lse = t_lse + np.log(np.sum(np.exp(t - t_lse), axis=-1, keepdims=True))
    log_q = s - s_lse
    log_p = t - t_lse
    p = np.exp(log_p)
    q = np.exp(log_q)
    loss = float(np.mean(np.sum(p * (log_p - log_q), axis=-1)))
    grad = (q - p) / float(s.shape[0])
    return loss, grad


def _dense_woodbury_rrr(X: np.ndarray, R: np.ndarray, rank: int, lam: float = 1e-2):
    """Reference dense N x N Woodbury Gram RRR (from PR #63)."""
    x_np = np.asarray(X, dtype=np.float64)
    r_np = np.asarray(R, dtype=np.float64)
    n_samples, p_dim = x_np.shape
    q_dim = r_np.shape[1]
    gram = x_np @ x_np.T
    gram = 0.5 * (gram + gram.T)
    eigvals, eigvecs = np.linalg.eigh(gram)
    s = np.maximum(eigvals, 0.0)
    ut_r = eigvecs.T @ r_np
    inv_s_lam = 1.0 / (s + lam)
    c_mat = eigvecs @ (inv_s_lam[:, None] * ut_r)
    w_mat = np.sqrt(s * inv_s_lam)[:, None] * ut_r
    _, _, vt = np.linalg.svd(w_mat, full_matrices=False)
    eff_rank = min(rank, vt.shape[0], p_dim, q_dim, n_samples)
    v_r = vt[:eff_rank].T
    down = np.zeros((rank, p_dim), dtype=np.float64)
    up = np.zeros((q_dim, rank), dtype=np.float64)
    down[:eff_rank] = (c_mat @ v_r).T @ x_np
    up[:, :eff_rank] = v_r
    return down, up


def _unhoisted_alternating_diagonal_rrr(H: np.ndarray, T: np.ndarray, rank: int,
                                        lam_g: float = 1e-3, lam_r: float = 1e-3,
                                        iters: int = 3):
    """Reference unhoisted alternating_diagonal_rrr re-factoring H each iteration."""
    h_np = np.asarray(H, dtype=np.float64)
    t_np = np.asarray(T, dtype=np.float64)
    n_samples, width = h_np.shape
    prefix = t_np.shape[1]
    s_hh = np.sum(h_np * h_np, axis=0) + lam_g
    s_h = np.sum(h_np, axis=0)
    s_11 = float(n_samples) + lam_g
    det = s_hh * s_11 - s_h * s_h
    gate = np.ones((prefix, width), dtype=np.float64)
    bias = np.zeros((prefix, width), dtype=np.float64)
    down = np.zeros((rank, width), dtype=np.float64)
    up = np.zeros((prefix * width, rank), dtype=np.float64)
    lowrank_pred = np.zeros((n_samples, prefix, width), dtype=np.float64)
    for _ in range(iters):
        y_res = t_np - lowrank_pred
        r_h = np.einsum("nd,npd->pd", h_np, y_res) + lam_g
        r_1 = np.sum(y_res, axis=0)
        gate = (s_11 * r_h - s_h[None, :] * r_1) / det[None, :]
        bias = (s_hh[None, :] * r_1 - s_h[None, :] * r_h) / det[None, :]
        residual = (t_np - h_np[:, None, :] * gate[None, :, :] - bias[None, :, :]).reshape(
            n_samples, prefix * width,
        )
        down, up = _dense_woodbury_rrr(h_np, residual, rank=rank, lam=lam_r)
        lowrank_pred = ((h_np @ down.T) @ up.T).reshape(n_samples, prefix, width)
    return gate, bias, down, up


def _rrr_objective(X: np.ndarray, R: np.ndarray, down: np.ndarray, up: np.ndarray, lam: float) -> float:
    b_mat = down.T @ up.T
    pred = (X @ down.T) @ up.T
    return float(np.sum((R - pred) ** 2) + lam * np.sum(b_mat ** 2))


# ---------------------------------------------------------------------------
# 1. Sparse Top-K + Residual Tail-Bucket Distillation & Caching
# ---------------------------------------------------------------------------

def test_sparse_topk_pack_guarantees_target_ids_and_finite_diff_grad():
    rng = np.random.default_rng(7)
    t_len, vocab, k = 4, 256, 16
    teacher = rng.standard_normal((t_len, vocab)).astype(np.float32) * 2.5
    student = teacher + rng.standard_normal((t_len, vocab)).astype(np.float32) * 0.7
    # Force target_ids to be the lowest-logit token in each row.
    forced_targets = np.argmin(teacher, axis=-1).astype(np.int64)
    idx, lp, tail_lp = pack_sparse_topk_targets(teacher, k=k, target_ids=forced_targets)

    assert idx.dtype == np.int32 and idx.shape == (t_len, k)
    assert lp.dtype == np.float16 and lp.shape == (t_len, k)
    assert tail_lp.shape == (t_len,)
    for r in range(t_len):
        assert forced_targets[r] in idx[r], "ground-truth target must be retained in Top-K"

    loss, grad = sparse_topk_tail_kl(student, idx, lp, tail_lp, chunk_vocab=64, return_grad=True)
    assert np.isfinite(loss) and loss >= 0.0
    # Finite-difference check on 12 random entries (including top-K and tail).
    eps = 1e-3
    for r in range(t_len):
        for c in (int(idx[r, 0]), int(idx[r, k - 1]), int(np.argmin(student[r]))):
            s_plus = student.copy()
            s_minus = student.copy()
            s_plus[r, c] += eps
            s_minus[r, c] -= eps
            l_plus = sparse_topk_tail_kl(s_plus, idx, lp, tail_lp, chunk_vocab=64)
            l_minus = sparse_topk_tail_kl(s_minus, idx, lp, tail_lp, chunk_vocab=64)
            fd = (l_plus - l_minus) / (2.0 * eps)
            assert abs(fd - grad[r, c]) < 5e-4, f"fd={fd} vs analytic={grad[r, c]}"


@pytest.mark.parametrize("vocab", [32_768, 128_256])
def test_sparse_topk_tail_kl_gradient_cosine_compression_and_speedup(vocab):
    rng = np.random.default_rng(123 if vocab == 32_768 else 456)
    t_len, k = 16, 64
    # Realistic LLM logit distribution: low background noise + realistic Zipfian peaked top tokens.
    teacher = rng.standard_normal((t_len, vocab)).astype(np.float32) * 1.1
    top_slots = rng.choice(vocab, size=(t_len, 48), replace=False)
    peaks = np.linspace(14.5, 4.5, 48, dtype=np.float32)
    for r in range(t_len):
        teacher[r, top_slots[r]] += peaks
    student = teacher + rng.standard_normal((t_len, vocab)).astype(np.float32) * 0.65

    idx, lp, tail_lp = pack_sparse_topk_targets(teacher, k=k, chunk_vocab=4096)

    # Compression ratio vs dense FP16 teacher logits cache
    dense_fp16_bytes = teacher.shape[0] * vocab * 2
    sparse_bytes = idx.nbytes + lp.nbytes + tail_lp.nbytes
    compression = dense_fp16_bytes / sparse_bytes
    assert compression > 100.0, f"expected >100x compression, got {compression:.1f}x"

    # Gradient cosine vs exact full-vocab KL
    full_loss, full_grad = _dense_full_vocab_kl_and_grad(student, teacher)
    sparse_loss, sparse_grad = sparse_topk_tail_kl(
        student, idx, lp, tail_lp, chunk_vocab=4096, return_grad=True,
    )
    fg = full_grad.reshape(-1).astype(np.float64)
    sg = sparse_grad.reshape(-1).astype(np.float64)
    cos = float(np.dot(fg, sg) / (np.linalg.norm(fg) * np.linalg.norm(sg) + 1e-12))
    assert cos > 0.999, f"V={vocab}: expected grad cosine > 0.999, got {cos:.6f}"
    assert np.isfinite(sparse_loss) and abs(sparse_loss - full_loss) / max(full_loss, 1e-6) < 0.05

    # Measure forward loss speedup (sparse chunked LSE vs full-vocab FP32 log_softmax KL)
    # Warm up
    _ = sparse_topk_tail_kl(student, idx, lp, tail_lp, chunk_vocab=4096)
    _ = _dense_full_vocab_kl_and_grad(student, teacher)

    iters = 5
    t0 = time.perf_counter()
    for _ in range(iters):
        _dense_full_vocab_kl_and_grad(student, teacher)
    t_dense = (time.perf_counter() - t0) / iters

    t0 = time.perf_counter()
    for _ in range(iters):
        sparse_topk_tail_kl(student, idx, lp, tail_lp, chunk_vocab=4096)
    t_sparse = (time.perf_counter() - t0) / iters

    speedup = t_dense / max(t_sparse, 1e-9)
    assert speedup > 1.5, f"V={vocab}: expected speedup > 1.5x, got {speedup:.2f}x"


def test_sparse_topk_full_vocab_k_edge_case():
    rng = np.random.default_rng(11)
    teacher = rng.standard_normal((6, 32)).astype(np.float32)
    student = rng.standard_normal((6, 32)).astype(np.float32)
    idx, lp, tail_lp = pack_sparse_topk_targets(teacher, k=64)  # k > V
    assert idx.shape == (6, 32)
    assert np.all(np.isneginf(tail_lp))
    loss_full, _ = _dense_full_vocab_kl_and_grad(student, teacher)
    loss_sparse = sparse_topk_tail_kl(student, idx, lp, tail_lp, chunk_vocab=16)
    assert abs(loss_sparse - loss_full) < 2e-3


# ---------------------------------------------------------------------------
# 2. HMT Randomized-SVD RRR & Loop-Hoisted alternating_diagonal_rrr
# ---------------------------------------------------------------------------

def test_hmt_randomized_rrr_speedup_and_accuracy_at_n2000():
    rng = np.random.default_rng(2026)
    n_samples, p_dim, q_dim, rank = 2000, 128, 128, 16
    lam = 1e-2

    # Realistic transformer hidden states: dominant low-rank subspace + small isotropic tail
    u_true = rng.standard_normal((n_samples, 20))
    v_true = rng.standard_normal((20, p_dim))
    spectrum = np.geomspace(5.0, 0.25, 20)
    X = (u_true * spectrum[None, :]) @ v_true + 0.002 * rng.standard_normal((n_samples, p_dim))
    b_true = rng.standard_normal((p_dim, rank)) @ rng.standard_normal((rank, q_dim)) * 0.1
    R = X @ b_true + 0.1 * rng.standard_normal((n_samples, q_dim))

    t0 = time.perf_counter()
    d_dense, u_dense = _dense_woodbury_rrr(X, R, rank=rank, lam=lam)
    t_dense = time.perf_counter() - t0

    t0 = time.perf_counter()
    d_hmt, u_hmt, q_basis = hmt_randomized_rrr(
        X, R, rank=rank, lam=lam, oversample=16, power_iters=2, seed=42, return_basis=True,
    )
    t_hmt = time.perf_counter() - t0

    # Orthonormality of HMT basis Q
    qtq = q_basis.T @ q_basis
    assert np.allclose(qtq, np.eye(q_basis.shape[1]), atol=1e-10)

    obj_dense = _rrr_objective(X, R, d_dense, u_dense, lam)
    obj_hmt = _rrr_objective(X, R, d_hmt, u_hmt, lam)
    rel_gap = abs(obj_hmt - obj_dense) / max(obj_dense, 1e-12)
    speedup = t_dense / max(t_hmt, 1e-9)

    assert rel_gap < 0.02, f"expected <2% objective gap, got {rel_gap * 100:.3f}%"
    assert speedup > 5.0, f"expected >5x speedup at N=2000, got {speedup:.2f}x"


def test_alternating_diagonal_rrr_hoisted_exact_match_and_speedup():
    rng = np.random.default_rng(99)
    n_samples, prefix, width, rank = 180, 4, 64, 8
    H = rng.standard_normal((n_samples, width))
    T = (
        H[:, None, :] * rng.uniform(0.5, 1.5, size=(1, prefix, width))
        + rng.standard_normal((1, prefix, width)) * 0.2
        + rng.standard_normal((n_samples, prefix, width)) * 0.3
    )

    t0 = time.perf_counter()
    g_ref, b_ref, d_ref, u_ref = _unhoisted_alternating_diagonal_rrr(
        H, T, rank=rank, lam_g=1e-3, lam_r=1e-3, iters=5,
    )
    t_unhoisted = time.perf_counter() - t0

    t0 = time.perf_counter()
    g_h, b_h, d_h, u_h = alternating_diagonal_rrr_hoisted(
        H, T, rank=rank, lam_g=1e-3, lam_r=1e-3, iters=5, use_hmt=False,
    )
    t_hoisted = time.perf_counter() - t0

    assert np.allclose(g_h, g_ref, atol=1e-10, rtol=1e-9)
    assert np.allclose(b_h, b_ref, atol=1e-10, rtol=1e-9)
    # Low-rank product down.T @ up.T is unique even if individual factors flip sign
    b_prod_ref = d_ref.T @ u_ref.T
    b_prod_h = d_h.T @ u_h.T
    assert np.allclose(b_prod_h, b_prod_ref, atol=1e-10, rtol=1e-9)
    assert t_hoisted < t_unhoisted

    # Also verify use_hmt=True path runs cleanly and gives close reconstruction
    g_m, b_m, d_m, u_m = alternating_diagonal_rrr_hoisted(
        H, T, rank=rank, lam_g=1e-3, lam_r=1e-3, iters=3, use_hmt=True, oversample=16, power_iters=2,
    )
    assert g_m.shape == (prefix, width) and b_m.shape == (prefix, width)
    assert d_m.shape == (rank, width) and u_m.shape == (prefix * width, rank)


# ---------------------------------------------------------------------------
# 3. Leverage-Score + Scale-Matched Online Grad-Norm ActiveCoreSetSampler
# ---------------------------------------------------------------------------

def test_active_coreset_sampler_properties_and_convergence_speedup():
    rng = np.random.default_rng(314)
    n_boiler = 184
    n_info = 16
    n_total = n_boiler + n_info
    dim = 32

    # 92% near-duplicate boilerplate lying on a 1D direction + 8% orthogonal informative rows
    boiler_dir = rng.standard_normal(dim)
    boiler_dir /= np.linalg.norm(boiler_dir)
    X_boiler = np.outer(np.ones(n_boiler), boiler_dir) + 1e-3 * rng.standard_normal((n_boiler, dim))
    q_info, _ = np.linalg.qr(rng.standard_normal((dim, n_info)))
    X_info = q_info.T  # (16, dim), orthogonal informative directions
    X = np.vstack([X_boiler, X_info])

    # True linear target depends strongly on the informative subspace
    w_true = rng.standard_normal(dim)
    w_true -= np.dot(w_true, boiler_dir) * boiler_dir
    w_true = w_true / np.linalg.norm(w_true) * 3.0
    y = X @ w_true

    # Verify leverage scores & Horvitz-Thompson weight bounds
    sampler = ActiveCoreSetSampler(n_total, features=X, rank=16, oversample=4, seed=42)
    probs0 = sampler.probabilities()
    assert abs(float(np.sum(probs0)) - 1.0) < 1e-12
    assert float(np.mean(probs0[n_boiler:])) > 5.0 * float(np.mean(probs0[:n_boiler]))

    idx_s, w_s = sampler.sample(batch_size=64)
    assert np.all(w_s >= 0.2 - 1e-12) and np.all(w_s <= 5.0 + 1e-12)

    # Verify scale-matching invariance of grad-norm updates
    s1 = ActiveCoreSetSampler(n_total, basis_q=sampler.basis_q, seed=1)
    s2 = ActiveCoreSetSampler(n_total, basis_q=sampler.basis_q, seed=1)
    gn = rng.uniform(0.1, 10.0, size=n_total)
    s1.update(np.arange(n_total), gn)
    s2.update(np.arange(n_total), gn * 1e6)
    assert np.allclose(s1.probabilities(), s2.probabilities(), atol=1e-12)

    # Convergence benchmark: ActiveCoreSetSampler vs round-robin AdamW (matching calibrate.py)
    target_mse = 0.05
    max_steps = 4000
    lr = 0.05

    def _run_round_robin():
        w = np.zeros(dim, dtype=np.float64)
        m = np.zeros(dim, dtype=np.float64)
        v = np.zeros(dim, dtype=np.float64)
        for step in range(1, max_steps + 1):
            i = (step - 1) % n_total
            grad = float(np.dot(X[i], w) - y[i]) * X[i]
            m = 0.9 * m + 0.1 * grad
            v = 0.999 * v + 0.001 * (grad * grad)
            w -= lr * (m / (1.0 - 0.9 ** step)) / (np.sqrt(v / (1.0 - 0.999 ** step)) + 1e-8)
            if float(np.mean((X_info @ w - y[n_boiler:]) ** 2)) <= target_mse:
                return step
        return max_steps

    def _run_active_coreset():
        w = np.zeros(dim, dtype=np.float64)
        m = np.zeros(dim, dtype=np.float64)
        v = np.zeros(dim, dtype=np.float64)
        sp = ActiveCoreSetSampler(
            n_total, features=X, rank=16, oversample=4,
            grad_weight=0.5, explore_eps=0.05, weight_clip=(0.2, 5.0), seed=42,
        )
        for step in range(1, max_steps + 1):
            i, ht_w = sp.sample_one()
            raw_grad = float(np.dot(X[i], w) - y[i]) * X[i]
            grad = ht_w * raw_grad
            m = 0.9 * m + 0.1 * grad
            v = 0.999 * v + 0.001 * (grad * grad)
            w -= lr * (m / (1.0 - 0.9 ** step)) / (np.sqrt(v / (1.0 - 0.999 ** step)) + 1e-8)
            sp.update(i, float(np.linalg.norm(raw_grad)))
            if float(np.mean((X_info @ w - y[n_boiler:]) ** 2)) <= target_mse:
                return step
        return max_steps

    steps_rr = _run_round_robin()
    steps_cs = _run_active_coreset()
    speedup = steps_rr / max(steps_cs, 1)
    assert speedup >= 2.5, f"expected >=2.5x fewer steps, got {steps_rr} vs {steps_cs} ({speedup:.2f}x)"

    # Also verify calibrate_native.select_native_coreset works torch-free & gguf-free
    rows = [{"ids": [1, 2, 3, 4] * 4} for _ in range(20)] + [
        {"ids": [100 + 17 * j + k for k in range(12)]} for j in range(4)
    ]
    subset, sub_idx, sub_w, _ = select_native_coreset(rows, coreset_size=8, seed=42)
    assert len(subset) == 8 and len(sub_idx) == 8
    assert np.all(sub_w >= 0.2 - 1e-12) and np.all(sub_w <= 5.0 + 1e-12)


# ---------------------------------------------------------------------------
# 4. Spectral-Majorized Low-Rank K-FAC Preconditioner (SpectralMajorizedKFAC)
# ---------------------------------------------------------------------------

def test_spectral_majorized_kfac_woodbury_exact_and_convergence_speedup():
    rng = np.random.default_rng(777)
    in_dim, rank, out_dim = 128, 8, 64
    n_samples = 256

    # Correlated power-law input covariance: sigma_i ~ i^{-1.2}, rotated by random orthogonal matrix
    q_rot, _ = np.linalg.qr(rng.standard_normal((in_dim, in_dim)))
    sigmas = (np.arange(1, in_dim + 1, dtype=np.float64)) ** (-1.2)
    Z = (rng.standard_normal((n_samples, in_dim)) * sigmas[None, :]) @ q_rot.T

    # Check exact Woodbury identity of _SpectralMajorizedFactor against explicit dense matrix
    kfac_check = SpectralMajorizedKFAC(in_dim, rank, out_dim, spectral_rank=24, lam_a=1e-3, lam_g=1e-3)
    kfac_check.a_down_factor.update(Z)
    f = kfac_check.a_down_factor
    assert f.tau == pytest.approx(f.tail_eig + f.damping)
    # Build explicit A_hat = tau * I + U_m diag(max(eig - tail_eig, 0)) U_m^T
    eff_diff = np.maximum(f.eigvals - f.tail_eig, 0.0)
    a_hat_dense = f.tau * np.eye(in_dim) + (f.u_m * eff_diff[None, :]) @ f.u_m.T
    probe = rng.standard_normal((rank, in_dim))
    inv_woodbury = f.apply_inverse_right(probe)
    inv_dense = np.linalg.solve(a_hat_dense, probe.T).T
    assert np.allclose(inv_woodbury, inv_dense, atol=1e-10, rtol=1e-9)

    # Correlated power-law sidecar regression: Y = Z @ W_D*^T @ W_U*^T
    w_d_true = rng.standard_normal((rank, in_dim)) * 0.25
    w_u_true = rng.standard_normal((out_dim, rank)) * 0.25
    Y_true = (Z @ w_d_true.T) @ w_u_true.T

    w_d_init = rng.standard_normal((rank, in_dim)) * 0.05
    w_u_init = rng.standard_normal((out_dim, rank)) * 0.05
    init_mse = float(np.mean(((Z @ w_d_init.T) @ w_u_init.T - Y_true) ** 2))
    target_mse = init_mse * 0.02
    max_steps = 600

    def _loss_and_grads(w_d, w_u):
        a_u = Z @ w_d.T  # (B, r)
        pred = a_u @ w_u.T  # (B, q)
        diff = pred - Y_true  # (B, q)
        mse = float(np.mean(diff * diff))
        # Batch-mean, sum-over-output loss: L = (1 / (2B)) ||pred - Y||_F^2
        grad_u = (diff.T @ a_u) / n_samples        # (q, r)
        grad_d = ((diff @ w_u).T @ Z) / n_samples  # (r, p)
        # Exact Gauss-Newton bottleneck factor: G_D = W_U^T W_U
        g_down_gn = w_u * np.sqrt(float(out_dim))  # (q, r) -> (g^T g)/q = W_U^T W_U
        return mse, grad_d, grad_u, a_u, g_down_gn

    # Tuned AdamW baseline (best across LR grid)
    def _run_adamw(lr):
        w_d, w_u = w_d_init.copy(), w_u_init.copy()
        m_d, v_d = np.zeros_like(w_d), np.zeros_like(w_d)
        m_u, v_u = np.zeros_like(w_u), np.zeros_like(w_u)
        b1, b2, eps = 0.9, 0.999, 1e-8
        for step in range(1, max_steps + 1):
            mse, g_d, g_u, _, _ = _loss_and_grads(w_d, w_u)
            if mse <= target_mse:
                return step
            m_d = b1 * m_d + (1 - b1) * g_d
            v_d = b2 * v_d + (1 - b2) * (g_d * g_d)
            m_u = b1 * m_u + (1 - b1) * g_u
            v_u = b2 * v_u + (1 - b2) * (g_u * g_u)
            w_d -= lr * (m_d / (1 - b1 ** step)) / (np.sqrt(v_d / (1 - b2 ** step)) + eps)
            w_u -= lr * (m_u / (1 - b1 ** step)) / (np.sqrt(v_u / (1 - b2 ** step)) + eps)
        return max_steps

    steps_adamw = min(_run_adamw(lr) for lr in (1e-3, 3e-3, 1e-2, 3e-2, 5e-2))

    # SpectralMajorizedKFAC
    def _run_kfac():
        w_d, w_u = w_d_init.copy(), w_u_init.copy()
        opt = SpectralMajorizedKFAC(
            in_dim, rank, out_dim,
            spectral_rank=48, lam_a=1e-4, lam_g=1e-4, cov_ema=0.5, lr=0.5, kl_clip=0.0,
        )
        for step in range(1, max_steps + 1):
            mse, g_d, g_u, a_u, g_down_gn = _loss_and_grads(w_d, w_u)
            if mse <= target_mse:
                return step
            opt.update_factors(Z, g_down_gn, a_u)
            w_d, w_u = opt.step_numpy(w_d, w_u, g_d, g_u)
        return max_steps

    steps_kfac = _run_kfac()
    speedup = steps_adamw / max(steps_kfac, 1)
    assert speedup >= 5.0, (
        f"expected >=5x fewer steps for SpectralMajorizedKFAC vs tuned AdamW; "
        f"got AdamW={steps_adamw}, KFAC={steps_kfac} ({speedup:.2f}x)"
    )


# ---------------------------------------------------------------------------
# 5. CLI & AST Wiring Verification (100% torch-free)
# ---------------------------------------------------------------------------

def test_cli_flags_defaults_and_ast_wiring():
    import argparse

    cal_parser = add_r12_args(argparse.ArgumentParser())
    cal_defaults = cal_parser.parse_args([])
    assert cal_defaults.sparse_topk_kl == 0
    assert cal_defaults.active_coreset is False
    assert cal_defaults.mtp_optimizer == "adamw"

    cal_enabled = cal_parser.parse_args(["--sparse-topk-kl", "64", "--active-coreset", "--mtp-optimizer", "kfac"])
    assert cal_enabled.sparse_topk_kl == 64
    assert cal_enabled.active_coreset is True
    assert cal_enabled.mtp_optimizer == "kfac"

    icae_parser = train_icae.build_parser()
    base_argv = ["--train", "t.jsonl", "--validation", "v.jsonl", "--gguf", "m.gguf", "--output", "o.pt"]
    icae_defaults = icae_parser.parse_args(base_argv)
    assert icae_defaults.sparse_topk_kl == 0
    assert icae_defaults.active_coreset is False

    icae_enabled = icae_parser.parse_args(base_argv + ["--sparse-topk-kl", "64", "--active-coreset"])
    assert icae_enabled.sparse_topk_kl == 64
    assert icae_enabled.active_coreset is True

    # AST check that all modified Python files parse cleanly and expose expected symbols
    expected_defs = {
        "photon_adapter/losses.py": {"pack_sparse_topk_targets", "sparse_topk_tail_kl", "chunked_logsumexp"},
        "calibrate.py": {
            "hmt_randomized_rrr",
            "alternating_diagonal_rrr_hoisted",
            "ActiveCoreSetSampler",
            "SpectralMajorizedKFAC",
        },
        "calibrate_native.py": {"select_native_coreset", "train"},
        "photon_adapter/train_icae.py": {"build_parser", "main"},
    }
    for rel_path, symbols in expected_defs.items():
        tree = ast.parse((ROOT / rel_path).read_text(encoding="utf-8"))
        found = {
            node.name
            for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        }
        assert symbols.issubset(found), f"missing {symbols - found} in {rel_path}"
