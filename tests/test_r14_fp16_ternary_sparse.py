"""Round 14 PR 1 verification & benchmarks:
Native AVX-512 FP16 Sidecar Suite, 2:4 Wanda Sparse FP16 (vpexpandw / vpermi2w),
and Hybrid 16x 2-Plane Binary FP16 + BitNet TL1 LUT-9 Kernels.

Compiles and executes both native (-O3 -march=native) and portable scalar
fallback (-O3 -mno-avx512f) C++17 harnesses against src/photon_fp16_lowbit_kernels.h.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"

HARNESS_CPP = r"""
#include "photon_fp16_lowbit_kernels.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>

using Clock = std::chrono::steady_clock;

static double cosine_sim(const std::vector<float> & a, const std::vector<float> & b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    if (na == 0.0 || nb == 0.0) return 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

static float max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        float d = std::abs(a[i] - b[i]);
        if (d > m) m = d;
    }
    return m;
}

static void fp32_gemv_ref(const float * W, const float * x, float * y, int M, int K) {
    for (int r = 0; r < M; ++r) {
        const float * row = W + static_cast<size_t>(r) * K;
        float acc = 0.0f;
        for (int c = 0; c < K; ++c) {
            acc += row[c] * x[c];
        }
        y[r] = acc;
    }
}

static void fp32_rmsnorm_silu_ref(const float * x, float * y, int n, float scale, float eps) {
    float ssq = 0.0f;
    for (int i = 0; i < n; ++i) ssq += x[i] * x[i];
    const float inv = scale / std::max(std::sqrt(ssq / static_cast<float>(n)), eps);
    for (int i = 0; i < n; ++i) {
        const float z = x[i] * inv;
        y[i] = z >= 0.0f ? z / (1.0f + std::exp(-z))
                         : (z * std::exp(z)) / (1.0f + std::exp(z));
    }
}

static void fp32_salience_pool_ref(const float * flat_rows,
                                   const float * salience,
                                   const float * log_w,
                                   int count, int width, int heads, int pad,
                                   float sal_scale, float * mean) {
    const int slice = width / heads;
    std::fill(mean, mean + width, 0.0f);
    std::vector<float> logits(count);
    for (int h = 0; h < heads; ++h) {
        const float * sal = salience + static_cast<size_t>(h) * width;
        float mx = -1e30f;
        for (int i = 0; i < count; ++i) {
            const float * row = flat_rows + static_cast<size_t>(i) * width;
            float dot = 0.0f;
            for (int k = 0; k < width; ++k) dot += sal[k] * row[k];
            logits[i] = log_w[pad + i] + dot / sal_scale;
            if (logits[i] > mx) mx = logits[i];
        }
        float sum = 0.0f;
        for (int i = 0; i < count; ++i) {
            const float w = std::exp(logits[i] - mx);
            sum += w;
            const float * row = flat_rows + static_cast<size_t>(i) * width;
            for (int j = h * slice; j < (h + 1) * slice; ++j) mean[j] += row[j] * w;
        }
        for (int j = h * slice; j < (h + 1) * slice; ++j) mean[j] /= sum;
    }
}

template <typename Fn>
static double bench_us(Fn && fn, int warmup, int iters) {
    for (int i = 0; i < warmup; ++i) fn();
    const auto t0 = Clock::now();
    for (int i = 0; i < iters; ++i) fn();
    const auto t1 = Clock::now();
    return std::chrono::duration<double, std::micro>(t1 - t0).count() / static_cast<double>(iters);
}

int main() {
    std::mt19937 rng(42);
    std::normal_distribution<float> norm(0.0f, 0.15f);

    // 1. Native FP16 Row GEMV (short-wide chunk_down: 64 x 8192)
    const int M_down = 64, K_down = 8192;
    std::vector<float> W_down(static_cast<size_t>(M_down) * K_down);
    std::vector<float> x_down(K_down);
    for (auto & v : W_down) v = norm(rng);
    for (auto & v : x_down) v = norm(rng);

    std::vector<float> y_down_ref(M_down), y_down_fp16(M_down);
    fp32_gemv_ref(W_down.data(), x_down.data(), y_down_ref.data(), M_down, K_down);
    photon_fp16::Fp16RowMatrix mat_down_fp16;
    mat_down_fp16.pack(W_down.data(), M_down, K_down);
    photon_fp16::fp16_gemv_row(mat_down_fp16, x_down.data(), y_down_fp16.data());
    const double fp16_row_cos = cosine_sim(y_down_ref, y_down_fp16);

    const double fp32_down_us = bench_us([&]() {
        fp32_gemv_ref(W_down.data(), x_down.data(), y_down_ref.data(), M_down, K_down);
    }, 5, 40);
    const double fp16_down_us = bench_us([&]() {
        photon_fp16::fp16_gemv_row(mat_down_fp16, x_down.data(), y_down_fp16.data());
    }, 5, 40);

    // 2. Native FP16 Col AXPY GEMV (tall-skinny converter_up: 8192 x 64)
    const int M_up = 8192, K_up = 64;
    std::vector<float> W_up(static_cast<size_t>(M_up) * K_up);
    std::vector<float> x_up(K_up);
    for (auto & v : W_up) v = norm(rng);
    for (auto & v : x_up) v = norm(rng);

    std::vector<float> y_up_ref(M_up), y_up_fp16(M_up);
    fp32_gemv_ref(W_up.data(), x_up.data(), y_up_ref.data(), M_up, K_up);
    photon_fp16::Fp16ColMatrix mat_up_fp16;
    mat_up_fp16.pack(W_up.data(), M_up, K_up);
    photon_fp16::fp16_gemv_col_axpy(mat_up_fp16, x_up.data(), y_up_fp16.data());
    const double fp16_col_cos = cosine_sim(y_up_ref, y_up_fp16);

    const double fp32_up_us = bench_us([&]() {
        fp32_gemv_ref(W_up.data(), x_up.data(), y_up_ref.data(), M_up, K_up);
    }, 5, 40);
    const double fp16_up_us = bench_us([&]() {
        photon_fp16::fp16_gemv_col_axpy(mat_up_fp16, x_up.data(), y_up_fp16.data());
    }, 5, 40);

    // 3. Fused RMSNorm + SiLU (n = 4096)
    const int N_rms = 4096;
    std::vector<float> x_rms(N_rms), y_rms_ref(N_rms), y_rms_fp16(N_rms);
    for (auto & v : x_rms) v = norm(rng) * 8.0f;
    fp32_rmsnorm_silu_ref(x_rms.data(), y_rms_ref.data(), N_rms, 1.25f, 1.0e-6f);
    photon_fp16::fp16_rmsnorm_silu(x_rms.data(), y_rms_fp16.data(), N_rms, 1.25f, 1.0e-6f);
    const double rms_silu_cos = cosine_sim(y_rms_ref, y_rms_fp16);

    const double fp32_rms_us = bench_us([&]() {
        fp32_rmsnorm_silu_ref(x_rms.data(), y_rms_ref.data(), N_rms, 1.25f, 1.0e-6f);
    }, 10, 100);
    const double fp16_rms_us = bench_us([&]() {
        photon_fp16::fp16_rmsnorm_silu(x_rms.data(), y_rms_fp16.data(), N_rms, 1.25f, 1.0e-6f);
    }, 10, 100);

    // 4. Multi-head Salience Pooling (count = 128, width = 2048, heads = 4)
    const int S_cnt = 128, S_w = 2048, S_h = 4;
    std::vector<float> flat_rows(static_cast<size_t>(S_cnt) * S_w);
    std::vector<float> sal(static_cast<size_t>(S_h) * S_w);
    std::vector<float> log_w(S_cnt, -std::log(static_cast<float>(S_cnt)));
    for (auto & v : flat_rows) v = norm(rng);
    for (auto & v : sal) v = norm(rng);

    const int S_wpad = ((S_w + 31) / 32) * 32;
    photon_fp16::AlignedBuffer<uint16_t> sal_f16(static_cast<size_t>(S_h) * S_wpad, 0);
    for (int h = 0; h < S_h; ++h) {
        photon_fp16::f32_to_f16_vec(sal.data() + static_cast<size_t>(h) * S_w,
                                    sal_f16.data() + static_cast<size_t>(h) * S_wpad, S_w, S_wpad);
    }
    std::vector<float> mean_ref(S_w), mean_fp16(S_w);
    fp32_salience_pool_ref(flat_rows.data(), sal.data(), log_w.data(), S_cnt, S_w, S_h, 0, 10.0f, mean_ref.data());
    photon_fp16::fp16_salience_pool(flat_rows.data(), sal_f16.data(), log_w.data(), S_cnt, S_w, S_h, 0, 10.0f, mean_fp16.data());
    const double sal_cos = cosine_sim(mean_ref, mean_fp16);

    const double fp32_sal_us = bench_us([&]() {
        fp32_salience_pool_ref(flat_rows.data(), sal.data(), log_w.data(), S_cnt, S_w, S_h, 0, 10.0f, mean_ref.data());
    }, 5, 30);
    const double fp16_sal_us = bench_us([&]() {
        photon_fp16::fp16_salience_pool(flat_rows.data(), sal_f16.data(), log_w.data(), S_cnt, S_w, S_h, 0, 10.0f, mean_fp16.data());
    }, 5, 30);

    // 5. 2:4 Wanda Sparse FP16 (Expand + Perm2) with realistic outlier activations
    std::vector<float> act_norms(K_down, 1.0f);
    std::vector<float> x_wanda(K_down);
    for (int c = 0; c < K_down; ++c) {
        const float ch_scale = (c % 4 < 2) ? 1.5f : 0.1f;  // 15:1 heavy-tailed LLM channels (RMS-normalized scale)
        act_norms[c] = ch_scale;
        x_wanda[c] = norm(rng) * ch_scale;
    }
    std::vector<float> y_wanda_dense(M_down);
    fp32_gemv_ref(W_down.data(), x_wanda.data(), y_wanda_dense.data(), M_down, K_down);

    auto W_pruned = photon_fp16::wanda_prune_2to4(W_down.data(), M_down, K_down, act_norms.data());
    photon_fp16::Fp16RowMatrix mat_pruned_fp16;
    mat_pruned_fp16.pack(W_pruned.data(), M_down, K_down);
    std::vector<float> y_pruned_fp16(M_down);
    photon_fp16::fp16_gemv_row(mat_pruned_fp16, x_wanda.data(), y_pruned_fp16.data());

    photon_fp16::Sparse24ExpandFP16 s24_exp;
    s24_exp.pack_wanda(W_down.data(), M_down, K_down, act_norms.data());
    std::vector<float> y_s24_exp(M_down);
    s24_exp.gemv(x_wanda.data(), y_s24_exp.data());

    photon_fp16::Sparse24PermFP16 s24_perm;
    s24_perm.pack_wanda(W_down.data(), M_down, K_down, act_norms.data());
    std::vector<float> y_s24_perm(M_down);
    s24_perm.gemv(x_wanda.data(), y_s24_perm.data());

    const float s24_exp_err = max_abs_diff(y_pruned_fp16, y_s24_exp);
    const float s24_perm_err = max_abs_diff(y_pruned_fp16, y_s24_perm);
    const double s24_wanda_cos = cosine_sim(y_wanda_dense, y_s24_exp);

    const double s24_exp_us = bench_us([&]() {
        s24_exp.gemv(x_wanda.data(), y_s24_exp.data());
    }, 5, 40);
    const double s24_perm_us = bench_us([&]() {
        s24_perm.gemv(x_wanda.data(), y_s24_perm.data());
    }, 5, 40);

    // 6. FWHT-256 Orthogonality + BinaryResidual2PlaneFP16
    std::vector<float> fvec(1024), fvec_orig(1024), gvec(1024);
    for (int i = 0; i < 1024; ++i) {
        fvec[i] = norm(rng) * 3.0f;
        fvec_orig[i] = fvec[i];
        gvec[i] = norm(rng) * 3.0f;
    }
    double dot_before = 0.0;
    for (int i = 0; i < 1024; ++i) dot_before += static_cast<double>(fvec[i]) * gvec[i];
    photon_fp16::fwht_256_avx512(fvec.data(), 1024);
    photon_fp16::fwht_256_avx512(gvec.data(), 1024);
    double dot_after = 0.0;
    for (int i = 0; i < 1024; ++i) dot_after += static_cast<double>(fvec[i]) * gvec[i];
    photon_fp16::fwht_256_avx512(fvec.data(), 1024);  // H(H(x)) == x
    const float fwht_inv_err = max_abs_diff(fvec_orig, fvec);
    const double fwht_dot_err = std::abs(dot_before - dot_after);

    photon_fp16::BinaryResidual2PlaneFP16 bin2;
    bin2.pack(W_down.data(), M_down, K_down, true);
    std::vector<float> y_bin2(M_down);
    bin2.gemv(x_down.data(), y_bin2.data());
    const double bin2_cos = cosine_sim(y_down_ref, y_bin2);
    const double bin2_us = bench_us([&]() {
        bin2.gemv(x_down.data(), y_bin2.data());
    }, 5, 40);

    // 7. TernaryTL1LUT9Matrix exact parity vs scalar ternary + 16x compression + speedup
    photon_fp16::TernaryTL1LUT9Matrix tl1;
    tl1.pack(W_up.data(), M_up, K_up);
    std::vector<float> y_tl1(M_up);
    tl1.gemv(x_up.data(), y_tl1.data());

    // Exact scalar ternary reference with the same int8-quantized x in [-63, 63]
    float max_x = 0.0f;
    for (float v : x_up) max_x = std::max(max_x, std::abs(v));
    const float xs = max_x / 63.0f;
    std::vector<int8_t> qx(K_up);
    for (int c = 0; c < K_up; ++c) {
        qx[c] = static_cast<int8_t>(std::max(-63, std::min(63, static_cast<int>(std::lrintf(x_up[c] / xs)))));
    }
    std::vector<float> y_tl1_scalar_ref(M_up, 0.0f);
    for (int r = 0; r < M_up; ++r) {
        int32_t acc = 0;
        for (int c = 0; c < K_up; ++c) {
            acc += static_cast<int32_t>(tl1.get_trit(r, c)) * static_cast<int32_t>(qx[c]);
        }
        y_tl1_scalar_ref[r] = static_cast<float>(acc) * tl1.row_scales[r] * xs;
    }
    const float tl1_exact_err = max_abs_diff(y_tl1_scalar_ref, y_tl1);
    const double tl1_cos = cosine_sim(y_up_ref, y_tl1);
    const double tl1_us = bench_us([&]() {
        tl1.gemv(x_up.data(), y_tl1.data());
    }, 5, 40);

    // 8. Unaligned / odd tail shapes sanity check (M = 67, K = 131)
    const int Mo = 67, Ko = 131;
    std::vector<float> Wo(Mo * Ko), xo(Ko), yo_ref(Mo), yo_fp16r(Mo), yo_fp16c(Mo), yo_tl1(Mo);
    for (auto & v : Wo) v = norm(rng);
    for (auto & v : xo) v = norm(rng);
    fp32_gemv_ref(Wo.data(), xo.data(), yo_ref.data(), Mo, Ko);
    photon_fp16::Fp16RowMatrix odd_r; odd_r.pack(Wo.data(), Mo, Ko);
    photon_fp16::fp16_gemv_row(odd_r, xo.data(), yo_fp16r.data());
    photon_fp16::Fp16ColMatrix odd_c; odd_c.pack(Wo.data(), Mo, Ko);
    photon_fp16::fp16_gemv_col_axpy(odd_c, xo.data(), yo_fp16c.data());
    const double odd_row_cos = cosine_sim(yo_ref, yo_fp16r);
    const double odd_col_cos = cosine_sim(yo_ref, yo_fp16c);

    // Emit JSON summary
    std::printf(
        "{\n"
        "  \"avx512_fp16\": %d,\n"
        "  \"avx512_vbmi2\": %d,\n"
        "  \"avx512_bw\": %d,\n"
        "  \"fp16_row_cos\": %.8f,\n"
        "  \"fp16_col_cos\": %.8f,\n"
        "  \"rms_silu_cos\": %.8f,\n"
        "  \"sal_cos\": %.8f,\n"
        "  \"odd_row_cos\": %.8f,\n"
        "  \"odd_col_cos\": %.8f,\n"
        "  \"fp32_down_us\": %.3f,\n"
        "  \"fp16_down_us\": %.3f,\n"
        "  \"fp16_down_speedup\": %.3f,\n"
        "  \"fp32_up_us\": %.3f,\n"
        "  \"fp16_up_us\": %.3f,\n"
        "  \"fp16_up_speedup\": %.3f,\n"
        "  \"fp32_rms_us\": %.3f,\n"
        "  \"fp16_rms_us\": %.3f,\n"
        "  \"fp16_rms_speedup\": %.3f,\n"
        "  \"fp32_sal_us\": %.3f,\n"
        "  \"fp16_sal_us\": %.3f,\n"
        "  \"fp16_sal_speedup\": %.3f,\n"
        "  \"s24_exp_err\": %.8f,\n"
        "  \"s24_perm_err\": %.8f,\n"
        "  \"s24_wanda_cos\": %.8f,\n"
        "  \"s24_exp_comp\": %.4f,\n"
        "  \"s24_perm_comp\": %.4f,\n"
        "  \"s24_exp_us\": %.3f,\n"
        "  \"s24_exp_speedup\": %.3f,\n"
        "  \"s24_perm_us\": %.3f,\n"
        "  \"s24_perm_speedup\": %.3f,\n"
        "  \"fwht_inv_err\": %.8f,\n"
        "  \"fwht_dot_err\": %.8f,\n"
        "  \"bin2_cos\": %.8f,\n"
        "  \"bin2_comp\": %.4f,\n"
        "  \"bin2_us\": %.3f,\n"
        "  \"bin2_speedup\": %.3f,\n"
        "  \"tl1_exact_err\": %.8f,\n"
        "  \"tl1_cos\": %.8f,\n"
        "  \"tl1_comp\": %.4f,\n"
        "  \"tl1_us\": %.3f,\n"
        "  \"tl1_speedup\": %.3f\n"
        "}\n",
#if defined(__AVX512FP16__)
        1,
#else
        0,
#endif
#if defined(__AVX512VBMI2__)
        1,
#else
        0,
#endif
#if defined(__AVX512BW__)
        1,
#else
        0,
#endif
        fp16_row_cos, fp16_col_cos, rms_silu_cos, sal_cos, odd_row_cos, odd_col_cos,
        fp32_down_us, fp16_down_us, fp32_down_us / fp16_down_us,
        fp32_up_us, fp16_up_us, fp32_up_us / fp16_up_us,
        fp32_rms_us, fp16_rms_us, fp32_rms_us / fp16_rms_us,
        fp32_sal_us, fp16_sal_us, fp32_sal_us / fp16_sal_us,
        s24_exp_err, s24_perm_err, s24_wanda_cos,
        s24_exp.compression_vs_fp32(), s24_perm.compression_vs_fp32(),
        s24_exp_us, fp32_down_us / s24_exp_us,
        s24_perm_us, fp32_down_us / s24_perm_us,
        fwht_inv_err, fwht_dot_err,
        bin2_cos, bin2.compression_vs_fp32(), bin2_us, fp32_down_us / bin2_us,
        tl1_exact_err, tl1_cos, tl1.compression_vs_fp32(), tl1_us, fp32_up_us / tl1_us
    );
    return 0;
}
"""


def _compile_and_run(extra_flags: list[str]) -> dict:
    with tempfile.TemporaryDirectory() as tmpdir:
        src = Path(tmpdir) / "harness.cpp"
        exe = Path(tmpdir) / "harness"
        src.write_text(HARNESS_CPP)
        cmd = [
            "g++",
            "-std=c++17",
            "-O3",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-Wno-maybe-uninitialized",
            *extra_flags,
            f"-I{SRC_DIR}",
            str(src),
            "-o",
            str(exe),
        ]
        comp = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert comp.returncode == 0, f"Compile failed ({extra_flags}):\n{comp.stderr}"
        run = subprocess.run([str(exe)], capture_output=True, text=True, check=True)
        return json.loads(run.stdout)


@pytest.fixture(scope="module")
def native_results() -> dict:
    return _compile_and_run(["-march=native"])


@pytest.fixture(scope="module")
def scalar_results() -> dict:
    return _compile_and_run(["-mno-avx512f"])


def test_native_fp16_sidecar_accuracy_and_speedup(native_results: dict) -> None:
    r = native_results
    assert r["avx512_fp16"] == 1
    assert r["fp16_row_cos"] >= 0.9999
    assert r["fp16_col_cos"] >= 0.9999
    assert r["rms_silu_cos"] >= 0.9999
    assert r["sal_cos"] >= 0.9999
    assert r["odd_row_cos"] >= 0.9999
    assert r["odd_col_cos"] >= 0.9999
    assert r["fp16_down_speedup"] > 1.0
    assert r["fp16_up_speedup"] > 1.0
    assert r["fp16_rms_speedup"] > 1.0
    assert r["fp16_sal_speedup"] > 1.0


def test_native_sparse24_wanda_parity_compression_and_speedup(native_results: dict) -> None:
    r = native_results
    assert r["avx512_vbmi2"] == 1
    assert r["s24_exp_err"] < 1e-2
    assert r["s24_perm_err"] < 1e-2
    assert r["s24_wanda_cos"] >= 0.975
    assert r["s24_exp_comp"] >= 3.5
    assert r["s24_perm_comp"] >= 3.5
    assert r["s24_exp_speedup"] > 1.0
    assert r["s24_perm_speedup"] > 1.0


def test_native_hybrid16x_fwht_binary_and_tl1_lut9(native_results: dict) -> None:
    r = native_results
    assert r["avx512_bw"] == 1
    assert r["fwht_inv_err"] < 1e-5
    assert r["fwht_dot_err"] < 1e-5
    assert r["bin2_comp"] >= 15.9
    assert r["bin2_cos"] >= 0.90
    assert r["bin2_speedup"] > 1.0
    assert r["tl1_exact_err"] < 1e-5
    assert r["tl1_comp"] >= 15.9
    assert r["tl1_cos"] >= 0.80
    assert r["tl1_speedup"] > 1.0


def test_scalar_fallback_parity_and_correctness(scalar_results: dict) -> None:
    r = scalar_results
    assert r["avx512_fp16"] == 0
    assert r["avx512_vbmi2"] == 0
    assert r["avx512_bw"] == 0
    assert r["fp16_row_cos"] >= 0.9999
    assert r["fp16_col_cos"] >= 0.9999
    assert r["rms_silu_cos"] >= 0.9999
    assert r["sal_cos"] >= 0.9999
    assert r["odd_row_cos"] >= 0.9999
    assert r["odd_col_cos"] >= 0.9999
    assert r["s24_exp_err"] < 1e-2
    assert r["s24_perm_err"] < 1e-2
    assert r["s24_wanda_cos"] >= 0.975
    assert r["s24_exp_comp"] >= 3.5
    assert r["s24_perm_comp"] >= 3.5
    assert r["fwht_inv_err"] < 1e-5
    assert r["fwht_dot_err"] < 1e-5
    assert r["bin2_comp"] >= 15.9
    assert r["bin2_cos"] >= 0.90
    assert r["tl1_exact_err"] < 1e-5
    assert r["tl1_comp"] >= 15.9


def test_hiergen_model_opt_in_hooks_present() -> None:
    text = (SRC_DIR / "hiergen_model.h").read_text()
    assert '#include "photon_fp16_lowbit_kernels.h"' in text
    assert "void enable_fp16_sidecar(" in text
    assert "bool fp16_sidecar_enabled() const" in text
    assert "void enable_sparse24_sidecar(" in text
    assert "void enable_hybrid16x_sidecar(" in text
    assert "bool use_fp16_sidecar_ = false;" in text
    assert "bool use_sparse24_sidecar_ = false;" in text
    assert "bool use_hybrid16x_sidecar_ = false;" in text
