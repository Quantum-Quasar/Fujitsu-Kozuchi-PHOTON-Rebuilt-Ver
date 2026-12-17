"""Torch-free & native C++17 (-O3) verification suite for Frontier Research PR 3:
1. TurboQuantKV (Zandieh et al., ICLR 2026, arXiv:2504.19874) in src/hiergen_model.h
2. TransMLA projection & TransMLACache (Meng et al., NeurIPS 2025, arXiv:2502.07864)
3. CacheBlend / EPIC selective recomputation (Yao et al., EuroSys 2025, arXiv:2405.16444;
   Hu et al., ICML 2025, arXiv:2410.15332)
4. TitansSurpriseMemory & M+ bank (Behrouz et al., NeurIPS 2025, arXiv:2501.00663;
   arXiv:2502.00592)
"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import pytest

from photon_adapter.icae_encoder import TitansSurpriseMemory
from photon_adapter.kv_cache import (
    TransMLACache,
    apply_cacheblend_selective_update,
    keep_last_kv,
    select_cacheblend_recompute_indices,
    transmla_fit_projection,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
HIERGEN_HEADER = REPO_ROOT / "src" / "hiergen_model.h"


def _extract_turboquant_block() -> str:
    text = HIERGEN_HEADER.read_text(encoding="utf-8")
    start_marker = "// === BEGIN TURBOQUANT_KV ==="
    end_marker = "// === END TURBOQUANT_KV ==="
    start = text.index(start_marker)
    end = text.index(end_marker) + len(end_marker)
    return text[start:end]


def _run_turboquant_cpp_harness() -> dict:
    tq_code = _extract_turboquant_block()
    harness = f"""
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

{tq_code}

static double dot_f32(const std::vector<float> & a, const std::vector<float> & b) {{
    double s = 0.0;
    for (size_t i = 0; i < a.size(); ++i) s += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    return s;
}}

static double cosine_f32(const std::vector<float> & a, const std::vector<float> & b) {{
    double na = 0.0, nb = 0.0, d = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {{
        d += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }}
    return d / std::sqrt(std::max(na * nb, 1e-24));
}}

int main() {{
    const int head_dim = 128;
    const int num_keys = 512;
    const int num_queries = 16;
    TurboQuantKV kv(head_dim, 42ULL);
    kv.reserve(num_keys);

    std::mt19937_64 rng(12345ULL);
    std::normal_distribution<float> dist(0.0f, 1.0f / std::sqrt(static_cast<float>(head_dim)));

    std::vector<std::vector<float>> raw_keys(num_keys, std::vector<float>(head_dim));
    std::vector<std::vector<float>> raw_vals(num_keys, std::vector<float>(head_dim));
    for (int t = 0; t < num_keys; ++t) {{
        for (int i = 0; i < head_dim; ++i) {{
            raw_keys[t][i] = dist(rng);
            raw_vals[t][i] = dist(rng);
        }}
        kv.append(raw_keys[t].data(), raw_vals[t].data());
    }}

    double key_cos_prod_sum = 0.0;
    double key_cos_mse_sum = 0.0;
    double val_cos_sum = 0.0;
    for (int t = 0; t < num_keys; ++t) {{
        const auto k_prod = kv.dequantize_key(kv.key_at(t));
        const auto k_mse = kv.dequantize_key_mse(kv.key_at(t));
        const auto v_hat = kv.dequantize_value(kv.value_at(t));
        key_cos_prod_sum += cosine_f32(raw_keys[t], k_prod);
        key_cos_mse_sum += cosine_f32(raw_keys[t], k_mse);
        val_cos_sum += cosine_f32(raw_vals[t], v_hat);
    }}

    double bias_sum = 0.0;
    double abs_err_sum = 0.0;
    double max_score_all_diff = 0.0;
    int total_pairs = 0;
    for (int qi = 0; qi < num_queries; ++qi) {{
        std::vector<float> q(head_dim);
        for (int i = 0; i < head_dim; ++i) q[i] = dist(rng);
        const auto scores = kv.score_all(q.data());
        for (int t = 0; t < num_keys; ++t) {{
            const double exact = dot_f32(q, raw_keys[t]);
            const double est = static_cast<double>(scores[t]);
            const double single = static_cast<double>(kv.inner_product(q.data(), kv.key_at(t)));
            max_score_all_diff = std::max(max_score_all_diff, std::abs(est - single));
            bias_sum += (est - exact);
            abs_err_sum += std::abs(est - exact);
            ++total_pairs;
        }}
    }}

    // Zero-vector & non-power-of-2 dimension edge cases.
    TurboQuantKV kv96(96, 7ULL);
    std::vector<float> zeros(96, 0.0f);
    kv96.append(zeros.data(), zeros.data());
    const float zero_ip = kv96.inner_product(zeros.data(), kv96.key_at(0));
    const auto zero_k = kv96.dequantize_key(kv96.key_at(0));
    bool zero_finite = std::isfinite(zero_ip);
    for (float x : zero_k) zero_finite = zero_finite && (x == 0.0f);

    std::cout << "{{"
              << "\\"mean_bias\\":" << (bias_sum / total_pairs) << ","
              << "\\"mean_abs_err\\":" << (abs_err_sum / total_pairs) << ","
              << "\\"key_cos_prod\\":" << (key_cos_prod_sum / num_keys) << ","
              << "\\"key_cos_mse\\":" << (key_cos_mse_sum / num_keys) << ","
              << "\\"val_cos\\":" << (val_cos_sum / num_keys) << ","
              << "\\"compression_ratio\\":" << kv.compression_ratio_vs_fp16() << ","
              << "\\"total_bytes\\":" << kv.total_bytes() << ","
              << "\\"fp16_bytes\\":" << kv.fp16_bytes() << ","
              << "\\"max_score_all_diff\\":" << max_score_all_diff << ","
              << "\\"zero_finite\\":" << (zero_finite ? "true" : "false")
              << "}}" << std::endl;
    return 0;
}}
"""
    with tempfile.TemporaryDirectory() as tmpdir:
        src = Path(tmpdir) / "test_turboquant.cpp"
        exe = Path(tmpdir) / "test_turboquant"
        src.write_text(harness, encoding="utf-8")
        compile_res = subprocess.run(
            ["g++", "-std=c++17", "-O3", "-Wall", "-Wextra", "-Werror", str(src), "-o", str(exe)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert compile_res.returncode == 0, f"C++ compile failed:\n{compile_res.stderr}"
        run_res = subprocess.run([str(exe)], capture_output=True, text=True, check=True)
        return json.loads(run_res.stdout.strip())


def test_turboquant_kv_unbiased_inner_product_and_compression():
    metrics = _run_turboquant_cpp_harness()
    assert abs(metrics["mean_bias"]) < 0.02, f"bias too high: {metrics}"
    assert metrics["key_cos_prod"] > 0.96, f"3+1 bit key cosine too low: {metrics}"
    assert metrics["key_cos_mse"] > 0.97, f"3-bit MSE key cosine too low: {metrics}"
    assert metrics["val_cos"] > 0.97, f"3-bit value cosine too low: {metrics}"
    assert metrics["compression_ratio"] >= 4.0, f"compression ratio < 4.0x: {metrics}"
    assert metrics["max_score_all_diff"] < 1e-5, f"score_all mismatch: {metrics}"
    assert metrics["zero_finite"] is True


def test_transmla_projection_and_cache_compression():
    rng = np.random.default_rng(2025)
    seq_len = 512
    key_dim = 256
    value_dim = 256
    true_rank = 48
    latent_dim = 152  # 1 - 152 / 512 = 70.31% KV memory reduction

    # Low-rank + small noise KV states (realistic GQA KV spectrum).
    factors = rng.standard_normal((seq_len, true_rank))
    basis_k = rng.standard_normal((true_rank, key_dim)) / np.sqrt(true_rank)
    basis_v = rng.standard_normal((true_rank, value_dim)) / np.sqrt(true_rank)
    keys = (factors @ basis_k + 0.05 * rng.standard_normal((seq_len, key_dim))).astype(np.float32)
    values = (factors @ basis_v + 0.05 * rng.standard_normal((seq_len, value_dim))).astype(np.float32)

    proj = transmla_fit_projection(keys, values, latent_dim=latent_dim)
    assert proj.latent_dim == latent_dim
    assert proj.w_dkv.shape == (key_dim + value_dim, latent_dim)
    assert proj.w_uk.shape == (latent_dim, key_dim)
    assert proj.w_uv.shape == (latent_dim, value_dim)
    assert proj.explained_variance_ratio > 0.99

    cache = TransMLACache(proj, dtype=np.float32)
    cache.append(keys[:256], values[:256])
    cache.append(keys[256:], values[256:])
    assert len(cache) == seq_len

    reduction = cache.memory_reduction()
    assert 0.69 <= reduction <= 0.72, f"unexpected memory reduction: {reduction:.4f}"
    assert cache.compression_ratio() > 3.3

    k_hat, v_hat = cache.reconstruct()
    assert k_hat.shape == keys.shape
    assert v_hat.shape == values.shape

    rel_mse_k = float(np.mean((k_hat - keys) ** 2) / np.mean(keys ** 2))
    rel_mse_v = float(np.mean((v_hat - values) ** 2) / np.mean(values ** 2))
    assert rel_mse_k < 0.01, f"key relative MSE too high: {rel_mse_k}"
    assert rel_mse_v < 0.01, f"value relative MSE too high: {rel_mse_v}"

    # Verify 4D (batch, heads, seq, head_dim) compatibility via from_calibration.
    k_4d = keys.reshape(1, 4, seq_len, key_dim // 4)
    v_4d = values.reshape(1, 4, seq_len, value_dim // 4)
    cache_4d = TransMLACache.from_calibration(k_4d, v_4d, latent_dim=latent_dim)
    cache_4d.append(k_4d, v_4d)
    assert len(cache_4d) == seq_len
    assert abs(cache_4d.memory_reduction() - reduction) < 1e-6


def test_cacheblend_hkvd_selection_and_error_reduction():
    rng = np.random.default_rng(77)
    num_heads, seq_len, head_dim = 4, 200, 64
    recompute_ratio = 0.15
    expected_k = 30  # exact 15% of 200

    k_cached = rng.standard_normal((1, num_heads, seq_len, head_dim)).astype(np.float32)
    v_cached = rng.standard_normal((1, num_heads, seq_len, head_dim)).astype(np.float32)

    # Small drift everywhere + large cross-chunk attention shift on 30 HKVD tokens.
    k_recomp = k_cached + 0.05 * rng.standard_normal(k_cached.shape).astype(np.float32)
    v_recomp = v_cached + 0.05 * rng.standard_normal(v_cached.shape).astype(np.float32)
    true_hkvd = np.sort(rng.choice(seq_len, size=expected_k, replace=False))
    k_recomp[:, :, true_hkvd, :] += 2.5 * rng.standard_normal(
        (1, num_heads, expected_k, head_dim)
    ).astype(np.float32)
    v_recomp[:, :, true_hkvd, :] += 2.5 * rng.standard_normal(
        (1, num_heads, expected_k, head_dim)
    ).astype(np.float32)

    selected = select_cacheblend_recompute_indices(
        k_cached, k_recomp, recompute_ratio=recompute_ratio
    )
    assert selected.shape == (expected_k,)
    assert np.array_equal(selected, true_hkvd), "did not recover exact top-15% HKVD tokens"

    k_cb, v_cb = apply_cacheblend_selective_update(k_cached, v_cached, k_recomp, v_recomp, selected)
    cb_mse = float(np.mean((k_cb - k_recomp) ** 2) + np.mean((v_cb - v_recomp) ** 2))

    # Compare against random 15% selection averaged over 20 draws.
    rand_mses = []
    for _ in range(20):
        rand_idx = np.sort(rng.choice(seq_len, size=expected_k, replace=False))
        k_r, v_r = apply_cacheblend_selective_update(k_cached, v_cached, k_recomp, v_recomp, rand_idx)
        rand_mses.append(float(np.mean((k_r - k_recomp) ** 2) + np.mean((v_r - v_recomp) ** 2)))
    mean_rand_mse = float(np.mean(rand_mses))

    assert cb_mse < 0.01 * mean_rand_mse, f"CacheBlend MSE {cb_mse} not << random {mean_rand_mse}"

    # Verify EPIC boundary pinning preserves budget and includes boundary indices.
    epic_idx = select_cacheblend_recompute_indices(
        k_cached[0], k_recomp[0], recompute_ratio=0.15, epic_boundary_indices=[0, 50, 100, 150]
    )
    assert epic_idx.shape == (expected_k,)
    for b in (0, 50, 100, 150):
        assert b in set(epic_idx.tolist())


def test_titans_surprise_memory_needle_recall_vs_mean_pooling():
    rng = np.random.default_rng(31415)
    dim = 64
    seq_len = 240
    num_needles = 8

    # Construct orthogonal basis for background subspace (rank 4) and 8 rare needle entities.
    q_mat, _ = np.linalg.qr(rng.standard_normal((dim, 4 + num_needles)))
    bg_basis = q_mat[:, :4]
    needle_keys = q_mat[:, 4 : 4 + num_needles].T.astype(np.float32)  # (8, dim)

    v_mat, _ = np.linalg.qr(rng.standard_normal((dim, 4 + num_needles)))
    bg_val_basis = v_mat[:, :4]
    needle_vals = v_mat[:, 4 : 4 + num_needles].T.astype(np.float32)  # (8, dim)

    # Stream 232 repetitive background tokens + 8 rare needles spaced across the context.
    keys = np.zeros((seq_len, dim), dtype=np.float32)
    vals = np.zeros((seq_len, dim), dtype=np.float32)
    bg_map = rng.standard_normal((4, 4))
    for t in range(seq_len):
        c = rng.standard_normal(4)
        k = bg_basis @ c
        k /= np.linalg.norm(k)
        v = bg_val_basis @ (bg_map @ c)
        v /= np.linalg.norm(v)
        keys[t] = k.astype(np.float32)
        vals[t] = v.astype(np.float32)

    needle_positions = [15, 45, 75, 105, 135, 165, 195, 225]
    for idx, pos in enumerate(needle_positions):
        keys[pos] = needle_keys[idx]
        vals[pos] = needle_vals[idx]

    mem = TitansSurpriseMemory(
        key_dim=dim,
        value_dim=dim,
        alpha=1e-3,
        eta=0.5,
        bank_size=32,
        surprise_threshold=0.6,
        bank_weight=0.5,
    )
    surprises = mem.update_sequence(keys, vals)

    needle_mask = np.zeros(seq_len, dtype=bool)
    needle_mask[needle_positions] = True
    mean_needle_surprise = float(np.mean(surprises[needle_mask]))
    mean_bg_surprise = float(np.mean(surprises[~needle_mask]))
    assert mean_needle_surprise > 2.5 * mean_bg_surprise

    def cos(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))

    # Compare pure fast-weight M_t, Titans+M+ bank, and uniform mean pooling.
    mean_pool = np.mean(vals, axis=0)
    fast_cos_list = []
    bank_cos_list = []
    pool_cos_list = []
    fast_top1_hits = 0
    bank_top1_hits = 0
    pool_top1_hits = 0

    for i in range(num_needles):
        v_fast = mem.retrieve(needle_keys[i], use_bank=False)
        v_bank = mem.retrieve(needle_keys[i], use_bank=True)
        fast_cos_list.append(cos(v_fast, needle_vals[i]))
        bank_cos_list.append(cos(v_bank, needle_vals[i]))
        pool_cos_list.append(cos(mean_pool, needle_vals[i]))

        fast_top1_hits += int(int(np.argmax([cos(v_fast, needle_vals[j]) for j in range(num_needles)])) == i)
        bank_top1_hits += int(int(np.argmax([cos(v_bank, needle_vals[j]) for j in range(num_needles)])) == i)
        pool_top1_hits += int(int(np.argmax([cos(mean_pool, needle_vals[j]) for j in range(num_needles)])) == i)

    assert float(np.mean(fast_cos_list)) > 0.90
    assert float(np.mean(bank_cos_list)) > 0.95
    assert float(np.mean(fast_cos_list)) > float(np.mean(pool_cos_list)) + 0.65
    assert fast_top1_hits == num_needles
    assert bank_top1_hits == num_needles
    assert pool_top1_hits <= 2


def test_keep_last_kv_backward_compatibility():
    k = np.arange(1 * 2 * 10 * 4).reshape(1, 2, 10, 4)
    v = k + 100
    trimmed = keep_last_kv(((k, v),), keep=3)
    assert isinstance(trimmed, tuple)
    assert trimmed[0][0].shape == (1, 2, 3, 4)
    assert np.array_equal(trimmed[0][0], k[:, :, -3:, :])
    assert np.array_equal(trimmed[0][1], v[:, :, -3:, :])
    assert keep_last_kv(None, keep=3) is None
    with pytest.raises(ValueError):
        keep_last_kv(((k, v),), keep=0)
