"""Tests for Wave 1 Subagent 08: Expected Attention KV Eviction & PolarQuant KV Quantization.

Compiles a C++17 shared library directly against src/photon_expected_polar_kv.h
(with -O3 -march=native on AVX-512 hosts) to verify exact closed-form Gaussian
log-MGF scoring, superior unseen-query attention-mass retention vs SnapKV/L2-norm,
PolarQuant >=4x compression with zero per-block metadata, inner-product unbiasedness
and cosine > 0.985, and AVX-512 speedup over portable scalar fallback.
"""

from __future__ import annotations

import ctypes
import math
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
HEADER_PATH = REPO_ROOT / "src" / "photon_expected_polar_kv.h"
HIERGEN_PATH = REPO_ROOT / "src" / "hiergen_model.h"

_HARNESS_CPP = r"""
#include "photon_expected_polar_kv.h"
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <vector>

extern "C" {

int ea_compute_log_mgf(
    const float* queries, size_t num_queries,
    const float* keys, size_t num_keys,
    size_t head_dim, int cov_mode,
    int use_scalar,
    float* out_log_mgf
) {
    photon::kv::ExpectedAttentionConfig cfg;
    cfg.head_dim = head_dim;
    cfg.cov_mode = cov_mode == 0 ? photon::kv::CovarianceMode::Full
                                 : photon::kv::CovarianceMode::Diagonal;
    photon::kv::ExpectedAttentionEvictor ev(cfg);
    ev.observe_queries(queries, num_queries);
    if (use_scalar) {
        ev.compute_log_mgf_scalar(keys, num_keys, out_log_mgf);
    } else {
        ev.compute_log_mgf(keys, num_keys, out_log_mgf);
    }
    return 0;
}

int ea_select_indices(
    const float* queries, size_t num_queries,
    const float* keys, const float* values, size_t num_tokens,
    size_t head_dim, size_t keep_budget,
    size_t sink_tokens, size_t recent_tokens,
    float value_norm_eps, int cov_mode,
    size_t* out_indices, size_t* out_count
) {
    photon::kv::ExpectedAttentionConfig cfg;
    cfg.head_dim = head_dim;
    cfg.cov_mode = cov_mode == 0 ? photon::kv::CovarianceMode::Full
                                 : photon::kv::CovarianceMode::Diagonal;
    cfg.sink_tokens = sink_tokens;
    cfg.recent_tokens = recent_tokens;
    cfg.value_norm_epsilon = value_norm_eps;
    photon::kv::ExpectedAttentionEvictor ev(cfg);
    ev.observe_queries(queries, num_queries);
    auto kept = ev.select_kept_indices(keys, values, num_tokens, keep_budget);
    *out_count = kept.size();
    for (size_t i = 0; i < kept.size(); ++i) {
        out_indices[i] = kept[i];
    }
    return 0;
}

int pq_has_avx512() {
    return photon::kv::PolarQuantKV::has_avx512() ? 1 : 0;
}

int pq_metrics(
    size_t head_dim, size_t num_tokens,
    size_t* out_bytes_per_token, size_t* out_metadata_bytes,
    double* out_ratio_fp16, double* out_ratio_fp32
) {
    photon::kv::PolarQuantConfig cfg;
    cfg.head_dim = head_dim;
    photon::kv::PolarQuantKV pq(cfg);
    std::vector<float> zeros(head_dim * num_tokens, 0.0f);
    pq.append_batch(zeros.data(), num_tokens);
    *out_bytes_per_token = pq.bytes_per_token();
    *out_metadata_bytes = pq.metadata_bytes();
    *out_ratio_fp16 = pq.compression_ratio_vs_fp16();
    *out_ratio_fp32 = pq.compression_ratio_vs_fp32();
    return 0;
}

int pq_roundtrip_and_dots(
    const float* keys, size_t num_keys,
    const float* query, size_t head_dim,
    int unbiased_dot,
    float* out_recon,
    float* out_dots_simd,
    float* out_dots_scalar
) {
    photon::kv::PolarQuantConfig cfg;
    cfg.head_dim = head_dim;
    cfg.unbiased_dot = unbiased_dot != 0;
    photon::kv::PolarQuantKV pq(cfg);
    pq.append_batch(keys, num_keys);
    if (out_recon != nullptr) {
        for (size_t i = 0; i < num_keys; ++i) {
            pq.dequantize(i, out_recon + i * head_dim);
        }
    }
    if (out_dots_simd != nullptr) {
        pq.batch_dot(query, out_dots_simd);
    }
    if (out_dots_scalar != nullptr) {
        pq.batch_dot_scalar(query, out_dots_scalar);
    }
    return 0;
}

int pq_precondition_roundtrip(
    const float* vec, size_t head_dim,
    float* out_rot, float* out_inv
) {
    photon::kv::PolarQuantConfig cfg;
    cfg.head_dim = head_dim;
    photon::kv::PolarQuantKV pq(cfg);
    pq.precondition(vec, out_rot);
    pq.unprecondition(out_rot, out_inv);
    return 0;
}

int pq_bench_dots(
    const float* keys, size_t num_keys,
    const float* queries, size_t num_queries,
    size_t head_dim, int repeats,
    double* out_simd_ms, double* out_scalar_ms
) {
    photon::kv::PolarQuantConfig cfg;
    cfg.head_dim = head_dim;
    photon::kv::PolarQuantKV pq(cfg);
    pq.append_batch(keys, num_keys);
    std::vector<float> sink(num_keys);

    // Warmup
    pq.batch_dot(queries, sink.data());
    pq.batch_dot_scalar(queries, sink.data());

    using Clock = std::chrono::steady_clock;
    auto t0 = Clock::now();
    for (int r = 0; r < repeats; ++r) {
        for (size_t q = 0; q < num_queries; ++q) {
            pq.batch_dot(queries + q * head_dim, sink.data());
        }
    }
    auto t1 = Clock::now();
    for (int r = 0; r < repeats; ++r) {
        for (size_t q = 0; q < num_queries; ++q) {
            pq.batch_dot_scalar(queries + q * head_dim, sink.data());
        }
    }
    auto t2 = Clock::now();

    *out_simd_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    *out_scalar_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    return 0;
}

}  // extern "C"
"""


@pytest.fixture(scope="module")
def kv_lib():
    with tempfile.TemporaryDirectory(prefix="photon_w1_08_") as tmpdir:
        tmp = Path(tmpdir)
        cpp_file = tmp / "harness.cpp"
        so_file = tmp / "libphoton_w1_08.so"
        cpp_file.write_text(_HARNESS_CPP)
        cmd = [
            "g++",
            "-std=c++17",
            "-O3",
            "-march=native",
            "-shared",
            "-fPIC",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{REPO_ROOT / 'src'}",
            str(cpp_file),
            "-o",
            str(so_file),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert res.returncode == 0, f"Compile failed:\n{res.stderr}"

        lib = ctypes.CDLL(str(so_file))

        f32_p = ctypes.POINTER(ctypes.c_float)
        sz_p = ctypes.POINTER(ctypes.c_size_t)
        f64_p = ctypes.POINTER(ctypes.c_double)

        lib.ea_compute_log_mgf.argtypes = [
            f32_p, ctypes.c_size_t, f32_p, ctypes.c_size_t,
            ctypes.c_size_t, ctypes.c_int, ctypes.c_int, f32_p,
        ]
        lib.ea_select_indices.argtypes = [
            f32_p, ctypes.c_size_t, f32_p, f32_p, ctypes.c_size_t,
            ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
            ctypes.c_float, ctypes.c_int, sz_p, sz_p,
        ]
        lib.pq_has_avx512.restype = ctypes.c_int
        lib.pq_metrics.argtypes = [
            ctypes.c_size_t, ctypes.c_size_t, sz_p, sz_p, f64_p, f64_p,
        ]
        lib.pq_roundtrip_and_dots.argtypes = [
            f32_p, ctypes.c_size_t, f32_p, ctypes.c_size_t, ctypes.c_int,
            f32_p, f32_p, f32_p,
        ]
        lib.pq_precondition_roundtrip.argtypes = [
            f32_p, ctypes.c_size_t, f32_p, f32_p,
        ]
        lib.pq_bench_dots.argtypes = [
            f32_p, ctypes.c_size_t, f32_p, ctypes.c_size_t,
            ctypes.c_size_t, ctypes.c_int, f64_p, f64_p,
        ]
        yield lib


def _as_f32_ptr(arr: np.ndarray):
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    return arr, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=axis, keepdims=True)


def test_expected_attention_exact_mgf_vs_monte_carlo(kv_lib):
    """Verify closed-form log-MGF matches exact formula & Monte-Carlo expectation (rel_err < 1e-2)."""
    rng = np.random.default_rng(20261218)
    d = 64
    num_prefill = 2048
    num_keys = 64

    # Non-isotropic correlated Gaussian query distribution N(mu, Sigma)
    true_mu = rng.normal(0.0, 0.35, size=d)
    A = rng.normal(0.0, 0.25, size=(d, d)) / math.sqrt(d)
    true_cov = A @ A.T + np.diag(rng.uniform(0.15, 0.65, size=d))
    chol = np.linalg.cholesky(true_cov)

    prefill_q = (true_mu + rng.standard_normal((num_prefill, d)) @ chol.T).astype(np.float32)
    keys = rng.normal(0.0, 0.8, size=(num_keys, d)).astype(np.float32)

    q_arr, q_ptr = _as_f32_ptr(prefill_q)
    k_arr, k_ptr = _as_f32_ptr(keys)
    out_simd = np.zeros(num_keys, dtype=np.float32)
    out_scalar = np.zeros(num_keys, dtype=np.float32)
    _, out_simd_ptr = _as_f32_ptr(out_simd)
    _, out_scalar_ptr = _as_f32_ptr(out_scalar)

    kv_lib.ea_compute_log_mgf(q_ptr, num_prefill, k_ptr, num_keys, d, 0, 0, out_simd_ptr)
    kv_lib.ea_compute_log_mgf(q_ptr, num_prefill, k_ptr, num_keys, d, 0, 1, out_scalar_ptr)

    # 1. Exact parity between AVX-512 and scalar
    assert np.max(np.abs(out_simd - out_scalar)) < 1e-5

    # 2. Exact match against NumPy sample Welford closed-form
    mu_hat = prefill_q.astype(np.float64).mean(axis=0)
    cov_hat = np.cov(prefill_q.astype(np.float64), rowvar=False, ddof=1)
    k64 = keys.astype(np.float64)
    expected_closed_form = (k64 @ mu_hat) / math.sqrt(d) + 0.5 * np.einsum("ni,ij,nj->n", k64, cov_hat, k64) / d
    assert np.max(np.abs(out_simd - expected_closed_form)) < 1e-4

    # 3. Monte-Carlo future-query expectation log E_q[exp(q^T k_i / sqrt(d))]
    #    drawn from N(mu_hat, cov_hat) with M = 250,000 unseen queries
    chol_hat = np.linalg.cholesky(cov_hat + 1e-9 * np.eye(d))
    mc_M = 250_000
    chunk = 25_000
    max_logits = np.full(num_keys, -np.inf, dtype=np.float64)
    # Two-pass log-sum-exp for exact MC without overflow
    mc_chunks = []
    for _ in range(mc_M // chunk):
        q_mc = mu_hat + rng.standard_normal((chunk, d)) @ chol_hat.T
        logits = (q_mc @ k64.T) / math.sqrt(d)
        max_logits = np.maximum(max_logits, logits.max(axis=0))
        mc_chunks.append(logits)
    sum_exp = np.zeros(num_keys, dtype=np.float64)
    for logits in mc_chunks:
        sum_exp += np.exp(logits - max_logits).sum(axis=0)
    mc_log_mgf = max_logits + np.log(sum_exp / mc_M)

    rel_err = np.linalg.norm(out_simd - mc_log_mgf) / (np.linalg.norm(mc_log_mgf) + 1e-12)
    print(f"\n[ExpectedAttention] Closed-form vs MC (M={mc_M}) rel_err = {rel_err:.6f}")
    assert rel_err < 1e-2

    # 4. Diagonal covariance mode parity
    out_diag_simd = np.zeros(num_keys, dtype=np.float32)
    out_diag_scalar = np.zeros(num_keys, dtype=np.float32)
    _, ods_ptr = _as_f32_ptr(out_diag_simd)
    _, odsc_ptr = _as_f32_ptr(out_diag_scalar)
    kv_lib.ea_compute_log_mgf(q_ptr, num_prefill, k_ptr, num_keys, d, 1, 0, ods_ptr)
    kv_lib.ea_compute_log_mgf(q_ptr, num_prefill, k_ptr, num_keys, d, 1, 1, odsc_ptr)
    assert np.max(np.abs(out_diag_simd - out_diag_scalar)) < 1e-5
    diag_ref = (k64 @ mu_hat) / math.sqrt(d) + 0.5 * ((k64 ** 2) @ np.diag(cov_hat)) / d
    assert np.max(np.abs(out_diag_simd - diag_ref)) < 1e-4


def test_expected_attention_beats_snapkv_and_l2_on_shifted_future_queries(kv_lib):
    """Verify Expected Attention retains more future attention mass than SnapKV & L2-norm eviction."""
    rng = np.random.default_rng(42)
    d = 64
    num_tokens = 512
    keep_budget = 96
    sink_tokens = 4
    obs_window = 32  # SnapKV observation window (last 32 prefill queries)

    # Structured multi-topic subspace:
    # - Main future-query subspace spans dims [0..7] (high variance across prefill & future)
    # - Local tail topic (present ONLY in the last 32 prefill tokens) spans dims [8..11]
    # - Distractor keys have large L2 norm along orthogonal dims [12..23] (never queried)
    prefill_q = rng.normal(0.0, 0.25, size=(num_tokens, d))
    prefill_q[:, :8] += rng.normal(0.8, 1.4, size=(num_tokens, 8))
    # Tail observation window shifts temporarily to a local topic (fools SnapKV!)
    prefill_q[-obs_window:, :8] *= 0.15
    prefill_q[-obs_window:, 8:12] += rng.normal(3.2, 0.4, size=(obs_window, 4))

    keys = rng.normal(0.0, 0.4, size=(num_tokens, d))
    values = rng.normal(0.0, 0.5, size=(num_tokens, d))

    # 60 true important keys aligned with future query subspace [0..7] + strong values
    true_idx = np.arange(16, 76)
    keys[true_idx, :8] += rng.normal(2.2, 0.6, size=(len(true_idx), 8))
    values[true_idx] *= 2.5

    # 90 local-tail decoy keys aligned with [8..11] (high SnapKV score, irrelevant to future)
    tail_decoy_idx = np.arange(100, 190)
    keys[tail_decoy_idx, 8:12] += rng.normal(3.5, 0.3, size=(len(tail_decoy_idx), 4))
    values[tail_decoy_idx] *= 1.0

    # 90 high-L2-norm distractor keys orthogonal to queries (fools L2-norm eviction!)
    l2_decoy_idx = np.arange(220, 310)
    keys[l2_decoy_idx, 12:24] += rng.normal(3.5, 0.4, size=(len(l2_decoy_idx), 12))
    values[l2_decoy_idx] *= 0.3

    q_arr, q_ptr = _as_f32_ptr(prefill_q)
    k_arr, k_ptr = _as_f32_ptr(keys)
    v_arr, v_ptr = _as_f32_ptr(values)
    kept_ea = np.zeros(keep_budget, dtype=np.uintp)
    kept_count = ctypes.c_size_t(0)
    kv_lib.ea_select_indices(
        q_ptr, num_tokens, k_ptr, v_ptr, num_tokens,
        d, keep_budget, sink_tokens, 0, 0.0, 0,
        kept_ea.ctypes.data_as(ctypes.POINTER(ctypes.c_size_t)),
        ctypes.byref(kept_count),
    )
    assert kept_count.value == keep_budget
    kept_ea = kept_ea[: kept_count.value]

    # Verify sink-token protection & chronological sorting
    assert list(kept_ea[:sink_tokens]) == list(range(sink_tokens))
    assert np.all(np.diff(kept_ea) > 0)

    # Baseline 1: SnapKV (average attention from last obs_window prefill queries, sink protected)
    snap_logits = (prefill_q[-obs_window:] @ keys.T) / math.sqrt(d)
    snap_scores = _softmax(snap_logits, axis=-1).mean(axis=0)
    snap_scores[:sink_tokens] = np.inf
    kept_snapkv = np.sort(np.argsort(-snap_scores)[:keep_budget])

    # Baseline 2: Key L2-norm eviction (sink protected)
    l2_scores = np.linalg.norm(keys, axis=-1)
    l2_scores[:sink_tokens] = np.inf
    kept_l2 = np.sort(np.argsort(-l2_scores)[:keep_budget])

    # Unseen shifted future queries drawn from the future-query distribution
    future_q = rng.normal(0.0, 0.25, size=(512, d))
    future_q[:, :8] += rng.normal(0.9, 1.5, size=(512, 8))
    full_attn = _softmax((future_q @ keys.T) / math.sqrt(d), axis=-1)
    full_out = full_attn @ values

    def eval_kept(kept_idx: np.ndarray):
        mass = full_attn[:, kept_idx].sum(axis=-1).mean()
        sub_attn = _softmax((future_q @ keys[kept_idx].T) / math.sqrt(d), axis=-1)
        sub_out = sub_attn @ values[kept_idx]
        rel_out_err = np.linalg.norm(sub_out - full_out) / np.linalg.norm(full_out)
        return float(mass), float(rel_out_err)

    ea_mass, ea_err = eval_kept(kept_ea)
    snap_mass, snap_err = eval_kept(kept_snapkv)
    l2_mass, l2_err = eval_kept(kept_l2)

    print(
        f"\n[Eviction @ {keep_budget}/{num_tokens}] "
        f"ExpectedAttn: mass={ea_mass:.4f}, out_err={ea_err:.4f} | "
        f"SnapKV: mass={snap_mass:.4f}, out_err={snap_err:.4f} | "
        f"L2-norm: mass={l2_mass:.4f}, out_err={l2_err:.4f}"
    )
    assert ea_mass > snap_mass + 0.15
    assert ea_mass > l2_mass + 0.15
    assert ea_err < snap_err * 0.5
    assert ea_err < l2_err * 0.5


def test_polarquant_compression_zero_metadata_and_orthogonality(kv_lib):
    """Verify PolarQuant >=4x compression vs FP16, 0 metadata bytes, and exact P^T P = I."""
    for d in (64, 96, 128, 256):
        bpt = ctypes.c_size_t(0)
        meta = ctypes.c_size_t(0)
        r16 = ctypes.c_double(0.0)
        r32 = ctypes.c_double(0.0)
        kv_lib.pq_metrics(d, 1024, ctypes.byref(bpt), ctypes.byref(meta), ctypes.byref(r16), ctypes.byref(r32))
        assert meta.value == 0
        assert r16.value >= 4.0
        assert r32.value >= 8.0
        assert bpt.value == (d // 32) * 16

    # Orthogonality check on d=128 and d=96
    rng = np.random.default_rng(7)
    for d in (96, 128):
        v = rng.normal(0.0, 2.5, size=d).astype(np.float32)
        rot = np.zeros(d, dtype=np.float32)
        inv = np.zeros(d, dtype=np.float32)
        _, vp = _as_f32_ptr(v)
        _, rp = _as_f32_ptr(rot)
        _, ip = _as_f32_ptr(inv)
        kv_lib.pq_precondition_roundtrip(vp, d, rp, ip)
        assert np.max(np.abs(inv - v)) < 1e-4
        assert abs(np.linalg.norm(rot) - np.linalg.norm(v)) < 1e-4


def test_polarquant_accuracy_unbiasedness_and_outliers(kv_lib):
    """Verify PolarQuant cosine > 0.985, unbiased inner products, and outlier resilience."""
    rng = np.random.default_rng(12345)
    d = 128
    num_keys = 1024
    num_queries = 16

    # Realistic LLM keys with channel-wise outlier spikes (15x magnitude in 4 channels)
    keys = rng.normal(0.0, 1.0, size=(num_keys, d)).astype(np.float32)
    keys[:, [3, 17, 64, 111]] *= 15.0
    queries = rng.normal(0.0, 1.0, size=(num_queries, d)).astype(np.float32)

    _, k_ptr = _as_f32_ptr(keys)
    recon = np.zeros_like(keys)
    _, r_ptr = _as_f32_ptr(recon)

    all_exact = []
    all_simd = []
    max_simd_diff = 0.0

    for qi in range(num_queries):
        _, q_ptr = _as_f32_ptr(queries[qi])
        dots_simd = np.zeros(num_keys, dtype=np.float32)
        dots_scalar = np.zeros(num_keys, dtype=np.float32)
        _, ds_ptr = _as_f32_ptr(dots_simd)
        _, dsc_ptr = _as_f32_ptr(dots_scalar)
        kv_lib.pq_roundtrip_and_dots(
            k_ptr, num_keys, q_ptr, d, 1,
            r_ptr if qi == 0 else None,
            ds_ptr, dsc_ptr,
        )
        max_simd_diff = max(max_simd_diff, float(np.max(np.abs(dots_simd - dots_scalar))))
        all_exact.append(keys @ queries[qi])
        all_simd.append(dots_simd)

    # 1. Exact SIMD vs scalar parity
    assert max_simd_diff < 1e-4, f"AVX-512 vs scalar mismatch: {max_simd_diff}"

    # 2. Vector reconstruction cosine similarity > 0.985 (even with 15x channel outliers!)
    vec_cos = np.sum(keys * recon, axis=1) / (
        np.linalg.norm(keys, axis=1) * np.linalg.norm(recon, axis=1) + 1e-12
    )
    mean_vec_cos = float(vec_cos.mean())

    # 3. Inner-product cosine similarity > 0.985 & unbiasedness across queries
    exact_flat = np.concatenate(all_exact)
    simd_flat = np.concatenate(all_simd)
    dot_cos = float(
        np.dot(exact_flat, simd_flat)
        / (np.linalg.norm(exact_flat) * np.linalg.norm(simd_flat) + 1e-12)
    )
    slope = float(np.dot(exact_flat, simd_flat) / (np.dot(exact_flat, exact_flat) + 1e-12))
    rel_bias = float(abs(np.mean(simd_flat - exact_flat)) / (np.std(exact_flat) + 1e-12))

    print(
        f"\n[PolarQuant d={d}, 15x outliers, Q={num_queries}] "
        f"vec_cos={mean_vec_cos:.5f}, dot_cos={dot_cos:.5f}, "
        f"slope={slope:.5f}, rel_bias={rel_bias:.5f}, simd_diff={max_simd_diff:.2e}"
    )
    assert mean_vec_cos > 0.985
    assert dot_cos > 0.985
    assert 0.985 <= slope <= 1.015
    assert rel_bias < 0.02


def test_polarquant_avx512_speedup(kv_lib):
    """Verify AVX-512 LUT-based inner-product kernel outperforms portable scalar fallback."""
    has_avx512 = bool(kv_lib.pq_has_avx512())
    rng = np.random.default_rng(999)
    d = 128
    num_keys = 8192
    num_queries = 8
    repeats = 12

    keys = rng.normal(0.0, 1.0, size=(num_keys, d)).astype(np.float32)
    queries = rng.normal(0.0, 1.0, size=(num_queries, d)).astype(np.float32)
    _, k_ptr = _as_f32_ptr(keys)
    _, q_ptr = _as_f32_ptr(queries)

    simd_ms = ctypes.c_double(0.0)
    scalar_ms = ctypes.c_double(0.0)
    kv_lib.pq_bench_dots(
        k_ptr, num_keys, q_ptr, num_queries, d, repeats,
        ctypes.byref(simd_ms), ctypes.byref(scalar_ms),
    )
    speedup = scalar_ms.value / max(simd_ms.value, 1e-9)
    print(
        f"\n[PolarQuant Bench N={num_keys}, d={d}, Q={num_queries}x{repeats}] "
        f"AVX512={has_avx512}: simd={simd_ms.value:.2f}ms, scalar={scalar_ms.value:.2f}ms, "
        f"speedup={speedup:.2f}x"
    )
    if has_avx512:
        assert speedup > 1.5, f"Expected AVX-512 speedup > 1.5x, got {speedup:.2f}x"


def test_hiergen_model_opt_in_hook_defaults():
    """Verify src/hiergen_model.h wires ExpectedPolarKvOptions opt-in with default-off safety."""
    text = HIERGEN_PATH.read_text()
    assert '#include "photon_expected_polar_kv.h"' in text
    assert "const photon::kv::ExpectedPolarKvOptions & expected_polar_kv = {}" in text
    header_text = HEADER_PATH.read_text()
    assert "bool enable_expected_attention = false;" in header_text
    assert "bool enable_polar_quant = false;" in header_text
