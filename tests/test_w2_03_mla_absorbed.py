"""Tests and benchmarks for Wave 2 Track W2-03: DeepSeek-V2/V3 MLA Absorbed-Weight Algebra."""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest

from photon_adapter.mla_compression import (
    absorb_weights_numpy,
    recommend_latent_dim,
    transmla_compress_kv,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
HEADER_PATH = REPO_ROOT / "src" / "photon_mla_absorbed.h"

CPP_HARNESS = r"""
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <random>
#include <vector>

#include "photon_mla_absorbed.h"

using namespace photon::mla;

static std::vector<float> rand_vec(size_t n, float scale, std::mt19937 & rng) {
    std::normal_distribution<float> dist(0.0f, scale);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) {
        v[i] = dist(rng);
    }
    return v;
}

static float max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        const float d = std::fabs(a[i] - b[i]);
        if (d > m) m = d;
    }
    return m;
}

struct EquivCase {
    const char * name;
    MlaConfig cfg;
    int L;
    int pos;
    bool use_hidden_append;
};

static double run_equiv_case(const EquivCase & tc, uint32_t seed) {
    std::mt19937 rng(seed);
    const MlaConfig & cfg = tc.cfg;
    const int nh = cfg.n_heads;
    const int dh = cfg.d_head;
    const int dv = cfg.effective_d_v();
    const int dc = cfg.d_c;
    const int dr = cfg.d_rope;
    const int dm = cfg.d_model;

    const float w_scale = 1.0f / std::sqrt(static_cast<float>(dm));
    const float u_scale = 1.0f / std::sqrt(static_cast<float>(dc));

    auto W_Q = rand_vec(static_cast<size_t>(nh) * dh * dm, w_scale, rng);
    auto W_UK = rand_vec(static_cast<size_t>(nh) * dh * dc, u_scale, rng);
    auto W_UV = rand_vec(static_cast<size_t>(nh) * dv * dc, u_scale, rng);
    auto W_O = rand_vec(static_cast<size_t>(dm) * nh * dv, 1.0f / std::sqrt(static_cast<float>(nh * dv)), rng);
    auto W_QR = dr > 0 ? rand_vec(static_cast<size_t>(nh) * dr * dm, w_scale, rng) : std::vector<float>{};
    auto W_DKV = rand_vec(static_cast<size_t>(dc) * dm, w_scale, rng);
    auto W_KR = dr > 0 ? rand_vec(static_cast<size_t>(dr) * dm, w_scale, rng) : std::vector<float>{};
    auto h_t = rand_vec(dm, 1.0f, rng);

    MlaAbsorbedCache cache(tc.L, dc, dr);
    if (tc.use_hidden_append) {
        for (int j = 0; j < tc.L; ++j) {
            auto h_j = rand_vec(dm, 1.0f, rng);
            cache.append_from_hidden(h_j.data(), W_DKV.data(),
                                     dr > 0 ? W_KR.data() : nullptr, dm, j, true);
        }
    } else {
        for (int j = 0; j < tc.L; ++j) {
            auto c_j = rand_vec(dc, 1.0f, rng);
            auto kr_j = dr > 0 ? rand_vec(dr, 1.0f, rng) : std::vector<float>{};
            cache.append(c_j.data(), dr > 0 ? kr_j.data() : nullptr);
        }
    }

    auto W_Q_abs = absorb_qk_weights(W_Q.data(), W_UK.data(), nh, dh, dc, dm);
    auto W_O_abs = absorb_vo_weights(W_O.data(), W_UV.data(), nh, dm, dv, dc);

    std::vector<float> out_abs(dm, 0.0f);
    std::vector<float> out_ref(dm, 0.0f);

    MlaDecodeWorkspace ws;
    mla_absorbed_decode_step(cfg, h_t.data(), W_Q_abs.data(),
                             dr > 0 ? W_QR.data() : nullptr,
                             W_O_abs.data(), cache, tc.pos, out_abs.data(), &ws);

    mla_decompressed_decode_step_ref(cfg, h_t.data(), W_Q.data(), W_UK.data(), W_UV.data(),
                                     dr > 0 ? W_QR.data() : nullptr,
                                     W_O.data(), cache, tc.pos, out_ref.data());

    return static_cast<double>(max_abs_diff(out_abs, out_ref));
}

int main() {
    // 1. Equivalence test suite
    const std::vector<EquivCase> cases = {
        {"avx512_aligned_rope", {512, 16, 128, 128, 256, 64, 0.0f}, 128, 128, true},
        {"non_aligned_tails",   {99,  6,  50,  42,  37,  14, 0.0f}, 131, 131, true},
        {"no_rope_content_only",{128, 8,  64,  64,  64,  0,  0.0f}, 97,  97,  false},
        {"single_token_L1",     {128, 8,  64,  64,  48,  16, 0.0f}, 1,   1,   false},
        {"exact_tile_L64",      {128, 8,  64,  64,  48,  16, 0.0f}, 64,  64,  false},
        {"cross_tile_L65",      {128, 8,  64,  64,  48,  16, 0.0f}, 65,  65,  false},
    };

    std::printf("{\n  \"avx512_enabled\": %s,\n  \"equiv\": {\n",
#if defined(__AVX512F__)
                "true"
#else
                "false"
#endif
    );

    for (size_t i = 0; i < cases.size(); ++i) {
        const double err = run_equiv_case(cases[i], 42u + static_cast<uint32_t>(i));
        std::printf("    \"%s\": %.9e%s\n", cases[i].name, err, (i + 1 < cases.size() ? "," : ""));
    }
    std::printf("  },\n");

    // 2. Benchmark suite for L in {1024, 4096, 8192}
    // Config: n_heads=16, d_head=128, d_v=128 => standard MHA KV = 4096 floats/tok (16384 B/tok)
    //         d_c=256, d_rope=64              => MLA absorbed KV =  320 floats/tok ( 1280 B/tok)
    //         KV compression ratio = 12.8x (in 8x-16x target band)
    MlaConfig bcfg;
    bcfg.d_model = 512;
    bcfg.n_heads = 16;
    bcfg.d_head = 128;
    bcfg.d_v = 128;
    bcfg.d_c = 256;
    bcfg.d_rope = 64;

    std::mt19937 rng(20261218u);
    const int nh = bcfg.n_heads;
    const int dh = bcfg.d_head;
    const int dv = bcfg.effective_d_v();
    const int dc = bcfg.d_c;
    const int dr = bcfg.d_rope;
    const int dm = bcfg.d_model;

    const float w_scale = 1.0f / std::sqrt(static_cast<float>(dm));
    const float u_scale = 1.0f / std::sqrt(static_cast<float>(dc));

    auto W_Q = rand_vec(static_cast<size_t>(nh) * dh * dm, w_scale, rng);
    auto W_UK = rand_vec(static_cast<size_t>(nh) * dh * dc, u_scale, rng);
    auto W_UV = rand_vec(static_cast<size_t>(nh) * dv * dc, u_scale, rng);
    auto W_O = rand_vec(static_cast<size_t>(dm) * nh * dv, 1.0f / std::sqrt(static_cast<float>(nh * dv)), rng);
    auto W_QR = rand_vec(static_cast<size_t>(nh) * dr * dm, w_scale, rng);
    auto h_t = rand_vec(dm, 1.0f, rng);

    auto W_Q_abs = absorb_qk_weights(W_Q.data(), W_UK.data(), nh, dh, dc, dm);
    auto W_O_abs = absorb_vo_weights(W_O.data(), W_UV.data(), nh, dm, dv, dc);

    const int lengths[3] = {1024, 4096, 8192};
    std::printf("  \"kv_compression_ratio\": %.6f,\n", bcfg.kv_compression_ratio());
    std::printf("  \"benchmarks\": [\n");

    MlaDecodeWorkspace ws;
    for (int idx = 0; idx < 3; ++idx) {
        const int L = lengths[idx];
        MlaAbsorbedCache cache(L, dc, dr);
        for (int j = 0; j < L; ++j) {
            auto c_j = rand_vec(dc, 0.5f, rng);
            auto kr_j = rand_vec(dr, 0.5f, rng);
            cache.append(c_j.data(), kr_j.data());
        }

        // Also build materialized standard MHA KV cache for memory & bandwidth comparison
        std::vector<float> K_full(static_cast<size_t>(nh) * L * dh);
        std::vector<float> V_full(static_cast<size_t>(nh) * L * dv);
        for (int h = 0; h < nh; ++h) {
            const float * wuk_h = W_UK.data() + static_cast<size_t>(h) * dh * dc;
            const float * wuv_h = W_UV.data() + static_cast<size_t>(h) * dv * dc;
            for (int j = 0; j < L; ++j) {
                detail::gemv_f32(wuk_h, cache.c_kv_row(j),
                                 K_full.data() + (static_cast<size_t>(h) * L + j) * dh, dh, dc);
                detail::gemv_f32(wuv_h, cache.c_kv_row(j),
                                 V_full.data() + (static_cast<size_t>(h) * L + j) * dv, dv, dc);
            }
        }

        std::vector<float> out_abs(dm, 0.0f);
        std::vector<float> out_decomp(dm, 0.0f);
        std::vector<float> out_mha(dm, 0.0f);

        // Warmup + accuracy verification
        mla_absorbed_decode_step(bcfg, h_t.data(), W_Q_abs.data(), W_QR.data(),
                                 W_O_abs.data(), cache, L, out_abs.data(), &ws);
        mla_decompressed_decode_step_ref(bcfg, h_t.data(), W_Q.data(), W_UK.data(), W_UV.data(),
                                         W_QR.data(), W_O.data(), cache, L, out_decomp.data());
        mha_materialized_decode_step_ref(bcfg, h_t.data(), W_Q.data(), W_QR.data(), W_O.data(),
                                         K_full.data(), V_full.data(), cache.k_rope_data(),
                                         L, L, out_mha.data());

        const double err_vs_decomp = static_cast<double>(max_abs_diff(out_abs, out_decomp));
        const double err_vs_mha = static_cast<double>(max_abs_diff(out_abs, out_mha));

        using Clock = std::chrono::steady_clock;
        const int abs_iters = (L <= 1024) ? 20 : ((L <= 4096) ? 10 : 5);
        const int mha_iters = (L <= 1024) ? 10 : ((L <= 4096) ? 5 : 3);
        const int decomp_iters = (L <= 1024) ? 3 : 1;

        auto t0 = Clock::now();
        for (int it = 0; it < abs_iters; ++it) {
            mla_absorbed_decode_step(bcfg, h_t.data(), W_Q_abs.data(), W_QR.data(),
                                     W_O_abs.data(), cache, L, out_abs.data(), &ws);
        }
        auto t1 = Clock::now();
        const double abs_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / abs_iters;

        auto t2 = Clock::now();
        for (int it = 0; it < decomp_iters; ++it) {
            mla_decompressed_decode_step_ref(bcfg, h_t.data(), W_Q.data(), W_UK.data(), W_UV.data(),
                                             W_QR.data(), W_O.data(), cache, L, out_decomp.data());
        }
        auto t3 = Clock::now();
        const double decomp_ms = std::chrono::duration<double, std::milli>(t3 - t2).count() / decomp_iters;

        auto t4 = Clock::now();
        for (int it = 0; it < mha_iters; ++it) {
            mha_materialized_decode_step_ref(bcfg, h_t.data(), W_Q.data(), W_QR.data(), W_O.data(),
                                             K_full.data(), V_full.data(), cache.k_rope_data(),
                                             L, L, out_mha.data());
        }
        auto t5 = Clock::now();
        const double mha_ms = std::chrono::duration<double, std::milli>(t5 - t4).count() / mha_iters;

        const size_t mla_bytes = cache.used_bytes();
        const size_t std_bytes = static_cast<size_t>(L) * bcfg.standard_kv_bytes_per_token();

        std::printf(
            "    {\"L\": %d, \"mla_bytes\": %zu, \"std_kv_bytes\": %zu, \"mem_reduction\": %.4f, "
            "\"err_vs_decomp\": %.9e, \"err_vs_mha\": %.9e, "
            "\"absorbed_ms\": %.4f, \"decompressed_ms\": %.4f, \"mha_materialized_ms\": %.4f, "
            "\"speedup_vs_decomp\": %.2f, \"speedup_vs_mha\": %.2f}%s\n",
            L, mla_bytes, std_bytes,
            static_cast<double>(std_bytes) / static_cast<double>(mla_bytes),
            err_vs_decomp, err_vs_mha,
            abs_ms, decomp_ms, mha_ms,
            decomp_ms / abs_ms, mha_ms / abs_ms,
            (idx + 1 < 3 ? "," : ""));
    }
    std::printf("  ]\n}\n");
    return 0;
}
"""


@pytest.fixture(scope="module")
def cpp_benchmark_results():
    """Compile and execute the C++ AVX-512 verification and benchmark binary."""
    assert HEADER_PATH.exists(), f"Missing header: {HEADER_PATH}"
    with tempfile.TemporaryDirectory(prefix="w2_03_mla_") as tmpdir:
        src_file = Path(tmpdir) / "bench_mla.cpp"
        bin_file = Path(tmpdir) / "bench_mla"
        src_file.write_text(CPP_HARNESS, encoding="utf-8")

        compile_cmd = [
            "g++",
            "-std=c++17",
            "-O3",
            "-march=native",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{REPO_ROOT / 'src'}",
            str(src_file),
            "-o",
            str(bin_file),
        ]
        comp = subprocess.run(compile_cmd, capture_output=True, text=True, check=False)
        assert comp.returncode == 0, f"C++ compile failed:\nSTDOUT:\n{comp.stdout}\nSTDERR:\n{comp.stderr}"

        run = subprocess.run([str(bin_file)], capture_output=True, text=True, check=False)
        assert run.returncode == 0, f"C++ benchmark failed:\nSTDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}"
        return json.loads(run.stdout)


def test_cpp_mla_absorbed_exact_mathematical_equivalence(cpp_benchmark_results):
    """Absorbed-weight MLA must match full-decompression MLA to < 1e-5 across all shapes."""
    equiv = cpp_benchmark_results["equiv"]
    assert len(equiv) == 6
    for case_name, max_err in equiv.items():
        assert max_err < 1e-5, f"Equivalence failed for {case_name}: max_abs_err={max_err:.3e}"


def test_cpp_mla_kv_memory_reduction_and_speedup(cpp_benchmark_results):
    """Verify 8x-16x KV cache memory reduction and decode-step speedup for L in {1024, 4096, 8192}."""
    ratio = cpp_benchmark_results["kv_compression_ratio"]
    assert 8.0 <= ratio <= 16.0, f"Expected 8x-16x KV compression ratio, got {ratio:.2f}x"

    benchmarks = cpp_benchmark_results["benchmarks"]
    assert [b["L"] for b in benchmarks] == [1024, 4096, 8192]

    for row in benchmarks:
        assert 8.0 <= row["mem_reduction"] <= 16.0
        assert row["err_vs_decomp"] < 1e-5, f"L={row['L']} err_vs_decomp={row['err_vs_decomp']}"
        assert row["err_vs_mha"] < 1e-5, f"L={row['L']} err_vs_mha={row['err_vs_mha']}"
        # Absorbed decode avoids per-token O(L * nh * dc * (dh + dv)) decompression -> huge speedup
        assert row["speedup_vs_decomp"] > 10.0, (
            f"Expected >10x speedup vs full decompression at L={row['L']}, "
            f"got {row['speedup_vs_decomp']:.2f}x"
        )
        # Absorbed decode should also be faster than naive materialized MHA due to 12.8x smaller cache
        assert row["absorbed_ms"] < row["mha_materialized_ms"], (
            f"Expected absorbed MLA ({row['absorbed_ms']:.3f} ms) < "
            f"materialized MHA ({row['mha_materialized_ms']:.3f} ms) at L={row['L']}"
        )


def test_transmla_exact_low_rank_recovery():
    """If (W_K, W_V) share an exact rank-r latent subspace, TransMLA recovers it to machine precision."""
    rng = np.random.default_rng(1234)
    n_kv_heads, d_head, d_v, d_model, true_rank = 16, 64, 64, 256, 48
    true_dkv = rng.normal(0.0, 0.1, size=(true_rank, d_model))
    true_uk = rng.normal(0.0, 0.1, size=(n_kv_heads * d_head, true_rank))
    true_uv = rng.normal(0.0, 0.1, size=(n_kv_heads * d_v, true_rank))

    w_k = true_uk @ true_dkv
    w_v = true_uv @ true_dkv

    res = transmla_compress_kv(
        w_k, w_v, n_kv_heads=n_kv_heads, d_head=d_head, d_c=true_rank, d_v=d_v, d_rope=16
    )
    assert res.w_dkv.shape == (true_rank, d_model)
    assert res.w_uk.shape == (n_kv_heads, d_head, true_rank)
    assert res.w_uv.shape == (n_kv_heads, d_v, true_rank)
    assert res.key_rel_frobenius_err < 1e-12
    assert res.value_rel_frobenius_err < 1e-12
    assert res.joint_rel_frobenius_err < 1e-12
    assert res.explained_variance_ratio == pytest.approx(1.0, abs=1e-12)
    # 16 * (64 + 64) / (48 + 16) = 2048 / 64 = 32x
    assert res.kv_compression_ratio == pytest.approx(32.0, rel=1e-6)


def test_transmla_8x_to_16x_compression_and_split_modes():
    """Verify 8x-16x KV compression ratio, balanced K/V norm handling, and all SVD split modes."""
    rng = np.random.default_rng(7)
    n_kv_heads, d_head, d_model = 16, 128, 512
    d_rope = 64
    d_c = recommend_latent_dim(n_kv_heads, d_head, d_rope=d_rope, target_ratio=12.8, alignment=16)
    assert d_c % 16 == 0

    # Construct realistic rapidly decaying spectrum with 10x K/V scale skew
    base_dkv = rng.normal(0.0, 1.0, size=(d_c, d_model))
    decay = np.exp(-np.linspace(0.0, 2.5, d_c))[:, None]
    w_k = 10.0 * (rng.normal(0.0, 0.05, size=(n_kv_heads * d_head, d_c)) @ (decay * base_dkv))
    w_v = 1.0 * (rng.normal(0.0, 0.05, size=(n_kv_heads * d_head, d_c)) @ (decay * base_dkv))
    # Add small full-rank perturbation
    w_k += rng.normal(0.0, 0.01, size=w_k.shape)
    w_v += rng.normal(0.0, 0.001, size=w_v.shape)

    res_bal = transmla_compress_kv(
        w_k, w_v, n_kv_heads=n_kv_heads, d_head=d_head, d_c=d_c, d_rope=d_rope,
        balance_kv_norms=True, split_mode="sqrt",
    )
    assert 8.0 <= res_bal.kv_compression_ratio <= 16.0
    assert res_bal.explained_variance_ratio > 0.99
    assert res_bal.key_rel_frobenius_err < 0.06
    assert res_bal.value_rel_frobenius_err < 0.06

    # All split modes must reconstruct the exact same matrix product
    wk_sqrt = res_bal.w_uk.reshape(-1, d_c).astype(np.float64) @ res_bal.w_dkv.astype(np.float64)
    for mode in ("right", "left"):
        res_m = transmla_compress_kv(
            w_k, w_v, n_kv_heads=n_kv_heads, d_head=d_head, d_c=d_c, d_rope=d_rope,
            balance_kv_norms=True, split_mode=mode,
        )
        wk_m = res_m.w_uk.reshape(-1, d_c).astype(np.float64) @ res_m.w_dkv.astype(np.float64)
        np.testing.assert_allclose(wk_m, wk_sqrt, rtol=1e-4, atol=1e-4)


def test_transmla_activation_weighted_beats_data_free_on_anisotropic_calib():
    """Calibration-aware activation-weighted SVD must beat data-free SVD on activation output error."""
    rng = np.random.default_rng(99)
    n_kv_heads, d_head, d_model, d_c = 8, 64, 128, 32

    w_k = rng.normal(0.0, 0.1, size=(n_kv_heads * d_head, d_model))
    w_v = rng.normal(0.0, 0.1, size=(n_kv_heads * d_head, d_model))

    # Strongly anisotropic hidden-state distribution (concentrated in a 24D subspace + small noise)
    basis = rng.normal(0.0, 1.0, size=(24, d_model))
    coeffs = rng.normal(0.0, 5.0, size=(256, 24))
    calib_h = coeffs @ basis + rng.normal(0.0, 0.05, size=(256, d_model))

    res_free = transmla_compress_kv(
        w_k, w_v, n_kv_heads=n_kv_heads, d_head=d_head, d_c=d_c, balance_kv_norms=False
    )
    res_calib = transmla_compress_kv(
        w_k, w_v, n_kv_heads=n_kv_heads, d_head=d_head, d_c=d_c,
        calib_hidden=calib_h, balance_kv_norms=False,
    )

    # Evaluate data-free factors on calib_h
    k_true = calib_h @ w_k.T
    k_free = (calib_h @ res_free.w_dkv.astype(np.float64).T) @ res_free.w_uk.reshape(-1, d_c).astype(np.float64).T
    free_calib_k_err = np.linalg.norm(k_true - k_free) / np.linalg.norm(k_true)

    assert res_calib.calib_key_rel_err is not None
    assert res_calib.calib_value_rel_err is not None
    assert res_calib.calib_key_rel_err < free_calib_k_err * 0.25


def test_numpy_weight_absorption_equivalence():
    """Verify absorb_weights_numpy matches full-decompression MLA attention to < 1e-5."""
    rng = np.random.default_rng(2026)
    nh, dh, dv, dc, dm, L = 8, 64, 64, 48, 128, 64

    w_q = rng.normal(0.0, 0.1, size=(nh, dh, dm)).astype(np.float32)
    w_uk = rng.normal(0.0, 0.1, size=(nh, dh, dc)).astype(np.float32)
    w_uv = rng.normal(0.0, 0.1, size=(nh, dv, dc)).astype(np.float32)
    w_o = rng.normal(0.0, 0.1, size=(dm, nh * dv)).astype(np.float32)
    c_kv = rng.normal(0.0, 1.0, size=(L, dc)).astype(np.float32)
    h_t = rng.normal(0.0, 1.0, size=(dm,)).astype(np.float32)

    w_q_abs, w_o_abs = absorb_weights_numpy(w_q, w_uk, w_o, w_uv)
    scale = 1.0 / np.sqrt(float(dh))

    # Absorbed forward
    q_tilde = np.einsum("hcm,m->hc", w_q_abs, h_t)
    logits_abs = np.einsum("hc,lc->hl", q_tilde, c_kv) * scale
    logits_abs -= np.max(logits_abs, axis=-1, keepdims=True)
    probs_abs = np.exp(logits_abs)
    probs_abs /= np.sum(probs_abs, axis=-1, keepdims=True)
    u_tilde = np.einsum("hl,lc->hc", probs_abs, c_kv)
    out_abs = np.einsum("hmc,hc->m", w_o_abs, u_tilde)

    # Decompressed reference forward
    q_c = np.einsum("hkm,m->hk", w_q, h_t)
    k_c = np.einsum("hkc,lc->hlk", w_uk, c_kv)
    v_c = np.einsum("hvc,lc->hlv", w_uv, c_kv)
    logits_ref = np.einsum("hk,hlk->hl", q_c, k_c) * scale
    logits_ref -= np.max(logits_ref, axis=-1, keepdims=True)
    probs_ref = np.exp(logits_ref)
    probs_ref /= np.sum(probs_ref, axis=-1, keepdims=True)
    u_ref = np.einsum("hl,hlv->hv", probs_ref, v_c).reshape(-1)
    out_ref = w_o @ u_ref

    max_err = float(np.max(np.abs(out_abs - out_ref)))
    assert max_err < 1e-5, f"NumPy absorbed equivalence max_err={max_err:.3e}"
