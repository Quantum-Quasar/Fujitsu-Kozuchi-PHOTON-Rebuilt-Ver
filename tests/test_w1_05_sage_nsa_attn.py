import json
import os
import subprocess
import tempfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"

HARNESS_CPP = r"""
#include "photon_sage_moba_attn.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace photon_attn;

static double vec_mse(const std::vector<float> & a, const std::vector<float> & b) {
    double s = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        s += d * d;
    }
    return s / static_cast<double>(a.size());
}

static double vec_max_err(const std::vector<float> & a, const std::vector<float> & b) {
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
        if (d > m) m = d;
    }
    return m;
}

static double vec_cosine(const std::vector<float> & a, const std::vector<float> & b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    return dot / (std::sqrt(na * nb) + 1e-18);
}

int main() {
    std::mt19937 rng(20261218);
    std::normal_distribution<float> norm(0.0f, 1.0f);
    std::uniform_real_distribution<float> unif(-1.0f, 1.0f);

    // ------------------------------------------------------------------------
    // 1. SmoothK exact mathematical invariance in FP32 (max_err < 1e-6)
    // ------------------------------------------------------------------------
    double fp32_invariance_max_err = 0.0;
    for (int D : {80, 128, 256}) {
        const int L = 512;
        const float scale = 1.0f / std::sqrt(static_cast<float>(D));
        std::vector<float> q(D), K(L * D), V(L * D), bias(L);
        std::vector<float> ch_bias(D, 0.0f);
        for (int d = 0; d < D; ++d) {
            q[d] = norm(rng);
            if (d % 11 == 0) ch_bias[d] = (d % 2 == 0 ? 24.0f : -22.0f);
        }
        for (int j = 0; j < L; ++j) {
            bias[j] = 0.25f * unif(rng);
            for (int d = 0; d < D; ++d) {
                K[j * D + d] = ch_bias[d] + 0.5f * norm(rng);
                V[j * D + d] = norm(rng);
            }
        }
        std::vector<float> out_raw(D), out_smooth(D);
        SmoothKInt8Attention::attend_fp32(q.data(), K.data(), V.data(), L, D, D, scale, out_raw.data(), false, bias.data());
        SmoothKInt8Attention::attend_fp32(q.data(), K.data(), V.data(), L, D, D, scale, out_smooth.data(), true, bias.data());
        const double err = vec_max_err(out_raw, out_smooth);
        if (err > fp32_invariance_max_err) fp32_invariance_max_err = err;
    }

    // ------------------------------------------------------------------------
    // 2. SmoothK INT8 MSE reduction vs unsmoothed INT8 under channel outliers
    // ------------------------------------------------------------------------
    double mse_unsmooth_sum = 0.0;
    double mse_smooth_sum = 0.0;
    double cos_unsmooth_sum = 0.0;
    double cos_smooth_sum = 0.0;
    const int n_trials = 16;
    {
        const int L = 512;
        const int D = 128;
        const float scale = 1.0f / std::sqrt(static_cast<float>(D));
        std::vector<float> ch_bias(D, 0.0f);
        for (int d = 0; d < D; ++d) {
            if (d % 12 == 0) ch_bias[d] = (d % 24 == 0 ? 28.0f : -25.0f);
        }
        std::vector<float> K(L * D), V(L * D);
        for (int j = 0; j < L; ++j) {
            for (int d = 0; d < D; ++d) {
                K[j * D + d] = ch_bias[d] + 0.6f * norm(rng);
                V[j * D + d] = norm(rng);
            }
        }
        const auto cache_unsmooth = SmoothKInt8Attention::quantize_keys(K.data(), L, D, 64, false);
        const auto cache_smooth = SmoothKInt8Attention::quantize_keys(K.data(), L, D, 64, true);
        for (int t = 0; t < n_trials; ++t) {
            std::vector<float> q(D), o_fp32(D), o_unsmooth(D), o_smooth(D);
            for (int d = 0; d < D; ++d) q[d] = norm(rng);
            SmoothKInt8Attention::attend_fp32(q.data(), K.data(), V.data(), L, D, D, scale, o_fp32.data(), false);
            SmoothKInt8Attention::attend_cached(q.data(), cache_unsmooth, V.data(), D, scale, o_unsmooth.data());
            SmoothKInt8Attention::attend_cached(q.data(), cache_smooth, V.data(), D, scale, o_smooth.data());
            mse_unsmooth_sum += vec_mse(o_fp32, o_unsmooth);
            mse_smooth_sum += vec_mse(o_fp32, o_smooth);
            cos_unsmooth_sum += vec_cosine(o_fp32, o_unsmooth);
            cos_smooth_sum += vec_cosine(o_fp32, o_smooth);
        }
    }
    const double mse_unsmooth = mse_unsmooth_sum / n_trials;
    const double mse_smooth = mse_smooth_sum / n_trials;
    const double mse_reduction = mse_unsmooth / std::max(mse_smooth, 1e-18);
    const double cos_unsmooth = cos_unsmooth_sum / n_trials;
    const double cos_smooth = cos_smooth_sum / n_trials;

    // ------------------------------------------------------------------------
    // 3. Deterministic checksum for VNNI vs portable scalar equivalence
    // ------------------------------------------------------------------------
    double parity_checksum = 0.0;
    {
        std::mt19937 rng_p(424242);
        std::normal_distribution<float> np(0.0f, 1.0f);
        for (int D : {96, 128, 150}) {
            const int L = 192;
            const float scale = 1.0f / std::sqrt(static_cast<float>(D));
            std::vector<float> q(D), K(L * D), V(L * D), out(D);
            for (auto & x : q) x = np(rng_p);
            for (auto & x : K) x = np(rng_p);
            for (auto & x : V) x = np(rng_p);
            SmoothKInt8Attention::attend(q.data(), K.data(), V.data(), L, D, D, scale, out.data(), 64, true);
            for (int d = 0; d < D; ++d) parity_checksum += static_cast<double>(out[d]) * (d + 1);
        }
    }

    // ------------------------------------------------------------------------
    // 4. VNNI Speedup vs FP32 Attention (L=4096, D=256)
    // ------------------------------------------------------------------------
    double qk_fp32_ms = 0.0, qk_vnni_ms = 0.0;
    double attn_fp32_ms = 0.0, attn_vnni_ms = 0.0;
    {
        const int L = 4096;
        const int D = 256;
        const int iters = 30;
        const float scale = 1.0f / std::sqrt(static_cast<float>(D));
        std::vector<float> q(D), K(L * D), V(L * D), scores(L), out(D);
        for (auto & x : q) x = norm(rng);
        for (auto & x : K) x = norm(rng);
        for (auto & x : V) x = norm(rng);
        const auto cache = SmoothKInt8Attention::quantize_keys(K.data(), L, D, 64, true);

        // Warmup
        SmoothKInt8Attention::score_all_keys(q.data(), cache, scale, scores.data());
        SmoothKInt8Attention::attend_cached(q.data(), cache, V.data(), D, scale, out.data());
        SmoothKInt8Attention::attend_fp32(q.data(), K.data(), V.data(), L, D, D, scale, out.data(), false);

        volatile float sink = 0.0f;
        // 4a. QK^T scoring: FP32 vs SmoothK-INT8 VNNI
        auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < iters; ++it) {
            for (int j = 0; j < L; ++j) {
                scores[j] = detail::dot_fp32(q.data(), K.data() + static_cast<size_t>(j) * D, D) * scale;
            }
            sink += scores[it % L];
        }
        auto t1 = std::chrono::steady_clock::now();
        qk_fp32_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;

        t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < iters; ++it) {
            SmoothKInt8Attention::score_all_keys(q.data(), cache, scale, scores.data());
            sink += scores[it % L];
        }
        t1 = std::chrono::steady_clock::now();
        qk_vnni_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;

        // 4b. Full online-softmax attention: FP32 vs SmoothK-INT8 VNNI
        t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < iters; ++it) {
            SmoothKInt8Attention::attend_fp32(q.data(), K.data(), V.data(), L, D, D, scale, out.data(), false);
            sink += out[0];
        }
        t1 = std::chrono::steady_clock::now();
        attn_fp32_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;

        t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < iters; ++it) {
            SmoothKInt8Attention::attend_cached(q.data(), cache, V.data(), D, scale, out.data());
            sink += out[0];
        }
        t1 = std::chrono::steady_clock::now();
        attn_vnni_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
        (void)sink;
    }

    // ------------------------------------------------------------------------
    // 5. DeepSeek-NSA (3-branch) & Moonshot-MoBA Recall & Speedup on L=4096
    // ------------------------------------------------------------------------
    double moba_block_recall = 0.0;
    double moba_cos_vs_fp32 = 0.0;
    double nsa_block_recall = 0.0;
    double nsa_learned_gate_sum = 0.0;
    double full_l4096_ms = 0.0;
    double moba_l4096_ms = 0.0;
    double nsa_l4096_ms = 0.0;
    int moba_tokens_attended = 0;
    {
        const int L = 4096;
        const int D = 128;
        const int B = 64;
        const int top_k = 4;
        const int win = 128;
        const float scale = 1.0f / std::sqrt(static_cast<float>(D));

        // Build clustered-topic KV sequence (64 blocks of 64 tokens each) where
        // each block has a distinct topic centroid + per-token noise.
        std::vector<float> K(L * D), V(L * D);
        const int n_blocks = L / B;
        std::vector<std::vector<float>> centroids(n_blocks, std::vector<float>(D));
        for (int b = 0; b < n_blocks; ++b) {
            for (int d = 0; d < D; ++d) centroids[b][d] = norm(rng);
            for (int t = 0; t < B; ++t) {
                const int j = b * B + t;
                for (int d = 0; d < D; ++d) {
                    K[j * D + d] = centroids[b][d] + 0.35f * norm(rng);
                    V[j * D + d] = 0.5f * centroids[b][d] + 0.5f * norm(rng);
                }
            }
        }

        const auto index = NsaMobaBlockAttention::build_index(K.data(), V.data(), L, D, D, B, true, true);

        const int n_queries = 16;
        int hits_moba = 0, hits_nsa = 0, total_planted = 0;
        double cos_sum = 0.0;
        std::vector<std::vector<float>> queries(n_queries, std::vector<float>(D));
        for (int qi = 0; qi < n_queries; ++qi) {
            const int b1 = (qi * 7 + 3) % (n_blocks - 3);
            const int b2 = (qi * 13 + 11) % (n_blocks - 3);
            for (int d = 0; d < D; ++d) {
                queries[qi][d] = 1.2f * centroids[b1][d] + 1.0f * centroids[b2][d] + 0.2f * norm(rng);
            }
            std::vector<float> o_fp32(D), o_moba(D), o_nsa(D);
            NsaMobaBlockAttention::AttendStats st_moba, st_nsa;

            SmoothKInt8Attention::attend_fp32(queries[qi].data(), K.data(), V.data(), L, D, D, scale, o_fp32.data(), false);
            NsaMobaBlockAttention::attend_moba(queries[qi].data(), index, K.data(), V.data(), scale, top_k, win, o_moba.data(), nullptr, &st_moba);

            NsaMobaBlockAttention::LearnedGateWeights lg;
            lg.w_cmp.assign(D, 0.05f);
            lg.w_slc.assign(D, 0.10f);
            lg.w_win.assign(D, -0.02f);
            lg.b_cmp = 0.0f; lg.b_slc = 0.8f; lg.b_win = 0.0f;
            lg.normalize = true;
            NsaMobaBlockAttention::attend_nsa(queries[qi].data(), index, K.data(), V.data(), scale, top_k, win,
                                              {0.25f, 0.50f, 0.25f}, o_nsa.data(), &lg, nullptr, &st_nsa);

            auto has_blk = [](const std::vector<int> & v, int b) {
                return std::find(v.begin(), v.end(), b) != v.end();
            };
            hits_moba += has_blk(st_moba.selected_blocks, b1) ? 1 : 0;
            hits_moba += has_blk(st_moba.selected_blocks, b2) ? 1 : 0;
            hits_nsa += has_blk(st_nsa.selected_blocks, b1) ? 1 : 0;
            hits_nsa += has_blk(st_nsa.selected_blocks, b2) ? 1 : 0;
            total_planted += 2;
            cos_sum += vec_cosine(o_fp32, o_moba);
            moba_tokens_attended = st_moba.fine_tokens_attended;
            nsa_learned_gate_sum = st_nsa.effective_gates.g_cmp + st_nsa.effective_gates.g_slc + st_nsa.effective_gates.g_win;
        }
        moba_block_recall = static_cast<double>(hits_moba) / total_planted;
        nsa_block_recall = static_cast<double>(hits_nsa) / total_planted;
        moba_cos_vs_fp32 = cos_sum / n_queries;

        // Timing on L=4096, D=128 (warmup + median of 5 trials of 40 iters)
        const int iters = 40;
        std::vector<float> out(D);
        volatile float sink = 0.0f;
        auto bench_median = [&](auto fn) {
            fn(); // warmup
            std::vector<double> samples(5);
            for (int r = 0; r < 5; ++r) {
                auto t0 = std::chrono::steady_clock::now();
                for (int it = 0; it < iters; ++it) {
                    fn();
                    sink += out[it % D];
                }
                auto t1 = std::chrono::steady_clock::now();
                samples[r] = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
            }
            std::sort(samples.begin(), samples.end());
            return samples[2];
        };

        int qidx = 0;
        full_l4096_ms = bench_median([&]() {
            SmoothKInt8Attention::attend_fp32(queries[(qidx++) % n_queries].data(), K.data(), V.data(), L, D, D, scale, out.data(), false);
        });
        qidx = 0;
        moba_l4096_ms = bench_median([&]() {
            NsaMobaBlockAttention::attend_moba(queries[(qidx++) % n_queries].data(), index, K.data(), V.data(), scale, top_k, win, out.data());
        });
        qidx = 0;
        nsa_l4096_ms = bench_median([&]() {
            NsaMobaBlockAttention::attend_nsa(queries[(qidx++) % n_queries].data(), index, K.data(), V.data(), scale, top_k, win,
                                              {0.25f, 0.50f, 0.25f}, out.data());
        });
        (void)sink;
    }

    std::printf(
        "{\n"
        "  \"has_avx512_vnni\": %s,\n"
        "  \"fp32_invariance_max_err\": %.12e,\n"
        "  \"mse_unsmooth\": %.12e,\n"
        "  \"mse_smooth\": %.12e,\n"
        "  \"mse_reduction_x\": %.6f,\n"
        "  \"cos_unsmooth\": %.8f,\n"
        "  \"cos_smooth\": %.8f,\n"
        "  \"parity_checksum\": %.10f,\n"
        "  \"qk_fp32_ms\": %.6f,\n"
        "  \"qk_vnni_ms\": %.6f,\n"
        "  \"qk_speedup_x\": %.4f,\n"
        "  \"attn_fp32_ms\": %.6f,\n"
        "  \"attn_vnni_ms\": %.6f,\n"
        "  \"attn_speedup_x\": %.4f,\n"
        "  \"moba_block_recall\": %.6f,\n"
        "  \"nsa_block_recall\": %.6f,\n"
        "  \"moba_cos_vs_fp32\": %.8f,\n"
        "  \"nsa_learned_gate_sum\": %.8f,\n"
        "  \"moba_tokens_attended\": %d,\n"
        "  \"full_l4096_ms\": %.6f,\n"
        "  \"moba_l4096_ms\": %.6f,\n"
        "  \"moba_speedup_x\": %.4f,\n"
        "  \"nsa_l4096_ms\": %.6f,\n"
        "  \"nsa_speedup_x\": %.4f\n"
        "}\n",
        SmoothKInt8Attention::has_avx512_vnni() ? "true" : "false",
        fp32_invariance_max_err,
        mse_unsmooth, mse_smooth, mse_reduction,
        cos_unsmooth, cos_smooth,
        parity_checksum,
        qk_fp32_ms, qk_vnni_ms, qk_fp32_ms / std::max(qk_vnni_ms, 1e-9),
        attn_fp32_ms, attn_vnni_ms, attn_fp32_ms / std::max(attn_vnni_ms, 1e-9),
        moba_block_recall, nsa_block_recall, moba_cos_vs_fp32, nsa_learned_gate_sum,
        moba_tokens_attended,
        full_l4096_ms, moba_l4096_ms, full_l4096_ms / std::max(moba_l4096_ms, 1e-9),
        nsa_l4096_ms, full_l4096_ms / std::max(nsa_l4096_ms, 1e-9)
    );
    return 0;
}
"""


def _compile_and_run(extra_flags):
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "harness.cpp"
        exe = Path(tmp) / "harness"
        src.write_text(HARNESS_CPP)
        cmd = [
            "g++", "-std=c++17", "-O3", "-Wall", "-Wextra", "-Werror",
            f"-I{SRC_DIR}",
            *extra_flags,
            str(src), "-o", str(exe),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        assert res.returncode == 0, f"Compile failed: {' '.join(cmd)}\n{res.stderr}"
        run = subprocess.run([str(exe)], capture_output=True, text=True)
        assert run.returncode == 0, f"Execution failed:\n{run.stderr}"
        return json.loads(run.stdout)


@pytest.fixture(scope="module")
def native_results():
    return _compile_and_run(["-march=native"])


@pytest.fixture(scope="module")
def portable_results():
    return _compile_and_run(["-mno-avx512f", "-mno-avx512vnni"])


def test_smoothk_exact_fp32_invariance(native_results, portable_results):
    assert native_results["fp32_invariance_max_err"] < 1e-6, (
        f"Native FP32 SmoothK invariance violated: {native_results['fp32_invariance_max_err']}"
    )
    assert portable_results["fp32_invariance_max_err"] < 1e-6, (
        f"Portable FP32 SmoothK invariance violated: {portable_results['fp32_invariance_max_err']}"
    )


def test_smoothk_cuts_int8_quantization_mse(native_results):
    assert native_results["mse_smooth"] < native_results["mse_unsmooth"]
    assert native_results["mse_reduction_x"] >= 10.0, (
        f"Expected >=10x MSE reduction from SmoothK, got {native_results['mse_reduction_x']:.2f}x"
    )
    assert native_results["cos_smooth"] > 0.999, (
        f"Expected SmoothK INT8 cosine > 0.999, got {native_results['cos_smooth']}"
    )
    assert native_results["cos_smooth"] > native_results["cos_unsmooth"]


def test_vnni_and_portable_scalar_parity(native_results, portable_results):
    assert portable_results["has_avx512_vnni"] is False
    diff = abs(native_results["parity_checksum"] - portable_results["parity_checksum"])
    assert diff < 1e-3, f"VNNI vs scalar parity mismatch: diff={diff}"


def test_vnni_speedup_vs_fp32(native_results):
    print("\n[Native Results]", json.dumps(native_results, indent=2))
    if native_results["has_avx512_vnni"]:
        assert native_results["qk_speedup_x"] > 2.0, (
            f"Expected >2x QK^T VNNI speedup, got {native_results['qk_speedup_x']:.2f}x"
        )
        assert native_results["attn_speedup_x"] > 1.3, (
            f"Expected >1.3x end-to-end attention speedup, got {native_results['attn_speedup_x']:.2f}x"
        )


def test_nsa_and_moba_recall_and_speedup_l4096(native_results):
    assert native_results["moba_block_recall"] >= 0.95, (
        f"MoBA block recall too low: {native_results['moba_block_recall']}"
    )
    assert native_results["nsa_block_recall"] >= 0.95, (
        f"NSA block recall too low: {native_results['nsa_block_recall']}"
    )
    assert native_results["moba_cos_vs_fp32"] >= 0.98, (
        f"MoBA output cosine vs FP32 too low: {native_results['moba_cos_vs_fp32']}"
    )
    assert abs(native_results["nsa_learned_gate_sum"] - 1.0) < 1e-5
    assert native_results["moba_tokens_attended"] <= 384
    assert native_results["moba_speedup_x"] > 3.0, (
        f"Expected >3x MoBA speedup on L=4096, got {native_results['moba_speedup_x']:.2f}x"
    )
    assert native_results["nsa_speedup_x"] > 2.5, (
        f"Expected >2.5x NSA speedup on L=4096, got {native_results['nsa_speedup_x']:.2f}x"
    )


def test_opt_in_hooks_preserve_default_fp32():
    hiergen = (SRC_DIR / "hiergen_model.h").read_text()
    retrofit = (SRC_DIR / "photon_retrofit.h").read_text()
    header = (SRC_DIR / "photon_sage_moba_attn.h").read_text()

    assert '#include "photon_sage_moba_attn.h"' in hiergen
    assert '#include "photon_sage_moba_attn.h"' in retrofit
    assert "photon_attn::AttentionConfig attn_config{};" in hiergen
    assert "photon_attn::AttentionConfig attn_config{};" in retrofit
    assert "AttentionMode mode = AttentionMode::DefaultFP32;" in header
