"""Round 12 PR 1 tests & benchmarks for AVX-512 VNNI W4A8, Int8 T-MAC LUT-16,
Batched LUT/VNNI-GEMM, Fused 4-Row FlatQuant-Kronecker LUT-16, and BF16 Cone-B&B Argmax.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"

HARNESS_CPP = r"""
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

#include "photon_vnni_kernels.h"

using Clock = std::chrono::steady_clock;

static double elapsed_us(Clock::time_point t0, Clock::time_point t1) {
    return std::chrono::duration<double, std::micro>(t1 - t0).count();
}

static double cosine_sim(const float * a, const float * b, int n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (int i = 0; i < n; ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    const double denom = std::sqrt(na) * std::sqrt(nb);
    return denom > 0.0 ? (dot / denom) : 1.0;
}

static void fp32_gemv(const float * W, int rows, int cols, const float * x, float * y) {
    for (int r = 0; r < rows; ++r) {
        y[r] = photon_vnni::fp32_dot(W + static_cast<size_t>(r) * static_cast<size_t>(cols), x, cols);
    }
}

int main() {
    std::mt19937 rng(20261217u);
    std::normal_distribution<float> norm(0.0f, 1.0f);

    photon_vnni::VnniScratchpad scratch;

    // ------------------------------------------------------------------------
    // 1. VnniW4A8Matrix (wide-K: rows=128, cols=8192)
    // ------------------------------------------------------------------------
    const int w_rows = 128;
    const int w_cols = 8192;
    std::vector<float> W_wide(static_cast<size_t>(w_rows) * w_cols);
    for (float & v : W_wide) v = norm(rng) * 0.05f;
    std::vector<float> x_wide(w_cols);
    for (float & v : x_wide) v = norm(rng);

    auto mat_vnni = photon_vnni::VnniW4A8Matrix::quantize(W_wide.data(), w_rows, w_cols);
    std::vector<float> y_fp32_w(w_rows), y_vnni_w(w_rows), y_scalar_w(w_rows);

    fp32_gemv(W_wide.data(), w_rows, w_cols, x_wide.data(), y_fp32_w.data());
    photon_vnni::vnni_w4a8_gemv(mat_vnni, x_wide.data(), y_vnni_w.data(), &scratch);
    photon_vnni::vnni_w4a8_gemv_scalar(mat_vnni, x_wide.data(), y_scalar_w.data(), &scratch);

    const double vnni_cos = cosine_sim(y_fp32_w.data(), y_vnni_w.data(), w_rows);
    float vnni_vs_scalar_max_diff = 0.0f;
    for (int i = 0; i < w_rows; ++i) {
        vnni_vs_scalar_max_diff = std::max(vnni_vs_scalar_max_diff, std::fabs(y_vnni_w[i] - y_scalar_w[i]));
    }

    constexpr int kVnniIters = 120;
    for (int i = 0; i < 10; ++i) {
        fp32_gemv(W_wide.data(), w_rows, w_cols, x_wide.data(), y_fp32_w.data());
        photon_vnni::vnni_w4a8_gemv(mat_vnni, x_wide.data(), y_vnni_w.data(), &scratch);
    }
    auto t0 = Clock::now();
    for (int i = 0; i < kVnniIters; ++i) {
        fp32_gemv(W_wide.data(), w_rows, w_cols, x_wide.data(), y_fp32_w.data());
    }
    const double fp32_wide_us = elapsed_us(t0, Clock::now()) / kVnniIters;

    t0 = Clock::now();
    for (int i = 0; i < kVnniIters; ++i) {
        photon_vnni::vnni_w4a8_gemv_scalar(mat_vnni, x_wide.data(), y_scalar_w.data(), &scratch);
    }
    const double scalar_wide_us = elapsed_us(t0, Clock::now()) / kVnniIters;

    t0 = Clock::now();
    for (int i = 0; i < kVnniIters; ++i) {
        photon_vnni::vnni_w4a8_gemv(mat_vnni, x_wide.data(), y_vnni_w.data(), &scratch);
    }
    const double vnni_wide_us = elapsed_us(t0, Clock::now()) / kVnniIters;

    // Non-aligned shape check for VnniW4A8Matrix
    std::vector<float> W_na(19 * 300), x_na(300), y_na_fp32(19), y_na_q(19);
    for (float & v : W_na) v = norm(rng);
    for (float & v : x_na) v = norm(rng);
    auto mat_na = photon_vnni::ShapeDispatchedLowBitMatrix::quantize(W_na.data(), 19, 300);
    fp32_gemv(W_na.data(), 19, 300, x_na.data(), y_na_fp32.data());
    mat_na.gemv(x_na.data(), y_na_q.data(), &scratch);
    const double vnni_na_cos = cosine_sim(y_na_fp32.data(), y_na_q.data(), 19);
    const int wide_dispatch_is_vnni = (mat_na.mode() == photon_vnni::ShapeDispatchedLowBitMatrix::Mode::VnniW4A8) ? 1 : 0;

    // ------------------------------------------------------------------------
    // 2. TMacQ4VnniMatrix (tall-narrow: rows=8192, cols=128)
    // ------------------------------------------------------------------------
    const int t_rows = 8192;
    const int t_cols = 128;
    std::vector<float> W_tall(static_cast<size_t>(t_rows) * t_cols);
    for (float & v : W_tall) v = norm(rng) * 0.05f;
    std::vector<float> x_tall(t_cols);
    for (float & v : x_tall) v = norm(rng);

    auto mat_tmac = photon_vnni::TMacQ4VnniMatrix::quantize(W_tall.data(), t_rows, t_cols);
    std::vector<float> y_fp32_t(t_rows), y_tmac_t(t_rows), y_tmac_scalar_t(t_rows);

    fp32_gemv(W_tall.data(), t_rows, t_cols, x_tall.data(), y_fp32_t.data());
    photon_vnni::tmac_q4_vnni_gemv(mat_tmac, x_tall.data(), y_tmac_t.data(), &scratch);
    photon_vnni::tmac_q4_vnni_gemv_scalar(mat_tmac, x_tall.data(), y_tmac_scalar_t.data(), &scratch);

    const double tmac_cos = cosine_sim(y_fp32_t.data(), y_tmac_t.data(), t_rows);
    float tmac_vs_scalar_max_diff = 0.0f;
    for (int i = 0; i < t_rows; ++i) {
        tmac_vs_scalar_max_diff = std::max(tmac_vs_scalar_max_diff, std::fabs(y_tmac_t[i] - y_tmac_scalar_t[i]));
    }

    constexpr int kTmacIters = 120;
    for (int i = 0; i < 10; ++i) {
        fp32_gemv(W_tall.data(), t_rows, t_cols, x_tall.data(), y_fp32_t.data());
        photon_vnni::tmac_q4_vnni_gemv(mat_tmac, x_tall.data(), y_tmac_t.data(), &scratch);
    }
    t0 = Clock::now();
    for (int i = 0; i < kTmacIters; ++i) {
        fp32_gemv(W_tall.data(), t_rows, t_cols, x_tall.data(), y_fp32_t.data());
    }
    const double fp32_tall_us = elapsed_us(t0, Clock::now()) / kTmacIters;

    t0 = Clock::now();
    for (int i = 0; i < kTmacIters; ++i) {
        photon_vnni::tmac_q4_vnni_gemv_scalar(mat_tmac, x_tall.data(), y_tmac_scalar_t.data(), &scratch);
    }
    const double scalar_tall_us = elapsed_us(t0, Clock::now()) / kTmacIters;

    t0 = Clock::now();
    for (int i = 0; i < kTmacIters; ++i) {
        photon_vnni::tmac_q4_vnni_gemv(mat_tmac, x_tall.data(), y_tmac_t.data(), &scratch);
    }
    const double tmac_tall_us = elapsed_us(t0, Clock::now()) / kTmacIters;

    // Non-aligned shape check for TMacQ4VnniMatrix
    std::vector<float> W_tna(50 * 30), x_tna(30), y_tna_fp32(50), y_tna_q(50);
    for (float & v : W_tna) v = norm(rng);
    for (float & v : x_tna) v = norm(rng);
    auto mat_tna = photon_vnni::ShapeDispatchedLowBitMatrix::quantize(W_tna.data(), 50, 30);
    fp32_gemv(W_tna.data(), 50, 30, x_tna.data(), y_tna_fp32.data());
    mat_tna.gemv(x_tna.data(), y_tna_q.data(), &scratch);
    const double tmac_na_cos = cosine_sim(y_tna_fp32.data(), y_tna_q.data(), 50);
    const int tall_dispatch_is_tmac = (mat_tna.mode() == photon_vnni::ShapeDispatchedLowBitMatrix::Mode::TMacQ4Vnni) ? 1 : 0;

    // ------------------------------------------------------------------------
    // 3. Batched Multi-Vector GEMM (M = 8) for both VNNI W4A8 and T-MAC LUT-16
    // ------------------------------------------------------------------------
    constexpr int M = 8;
    std::vector<float> X_wide_b(static_cast<size_t>(M) * w_cols);
    for (float & v : X_wide_b) v = norm(rng);
    std::vector<float> Y_wide_single(static_cast<size_t>(M) * w_rows);
    std::vector<float> Y_wide_batch(static_cast<size_t>(M) * w_rows);

    for (int m = 0; m < M; ++m) {
        photon_vnni::vnni_w4a8_gemv(mat_vnni, X_wide_b.data() + static_cast<size_t>(m) * w_cols,
                                   Y_wide_single.data() + static_cast<size_t>(m) * w_rows, &scratch);
    }
    photon_vnni::vnni_w4a8_gemm_batch(mat_vnni, X_wide_b.data(), M, Y_wide_batch.data(), &scratch);
    float vnni_batch_max_diff = 0.0f;
    for (size_t i = 0; i < Y_wide_single.size(); ++i) {
        vnni_batch_max_diff = std::max(vnni_batch_max_diff, std::fabs(Y_wide_single[i] - Y_wide_batch[i]));
    }

    constexpr int kBatchIters = 40;
    t0 = Clock::now();
    for (int it = 0; it < kBatchIters; ++it) {
        for (int m = 0; m < M; ++m) {
            photon_vnni::vnni_w4a8_gemv(mat_vnni, X_wide_b.data() + static_cast<size_t>(m) * w_cols,
                                       Y_wide_single.data() + static_cast<size_t>(m) * w_rows, &scratch);
        }
    }
    const double vnni_8x_single_us = elapsed_us(t0, Clock::now()) / kBatchIters;

    t0 = Clock::now();
    for (int it = 0; it < kBatchIters; ++it) {
        photon_vnni::vnni_w4a8_gemm_batch(mat_vnni, X_wide_b.data(), M, Y_wide_batch.data(), &scratch);
    }
    const double vnni_batch8_us = elapsed_us(t0, Clock::now()) / kBatchIters;

    std::vector<float> X_tall_b(static_cast<size_t>(M) * t_cols);
    for (float & v : X_tall_b) v = norm(rng);
    std::vector<float> Y_tall_single(static_cast<size_t>(M) * t_rows);
    std::vector<float> Y_tall_batch(static_cast<size_t>(M) * t_rows);

    for (int m = 0; m < M; ++m) {
        photon_vnni::tmac_q4_vnni_gemv(mat_tmac, X_tall_b.data() + static_cast<size_t>(m) * t_cols,
                                       Y_tall_single.data() + static_cast<size_t>(m) * t_rows, &scratch);
    }
    photon_vnni::tmac_q4_vnni_gemm_batch(mat_tmac, X_tall_b.data(), M, Y_tall_batch.data(), &scratch);
    float tmac_batch_max_diff = 0.0f;
    for (size_t i = 0; i < Y_tall_single.size(); ++i) {
        tmac_batch_max_diff = std::max(tmac_batch_max_diff, std::fabs(Y_tall_single[i] - Y_tall_batch[i]));
    }

    t0 = Clock::now();
    for (int it = 0; it < kBatchIters; ++it) {
        for (int m = 0; m < M; ++m) {
            photon_vnni::tmac_q4_vnni_gemv(mat_tmac, X_tall_b.data() + static_cast<size_t>(m) * t_cols,
                                           Y_tall_single.data() + static_cast<size_t>(m) * t_rows, &scratch);
        }
    }
    const double tmac_8x_single_us = elapsed_us(t0, Clock::now()) / kBatchIters;

    t0 = Clock::now();
    for (int it = 0; it < kBatchIters; ++it) {
        photon_vnni::tmac_q4_vnni_gemm_batch(mat_tmac, X_tall_b.data(), M, Y_tall_batch.data(), &scratch);
    }
    const double tmac_batch8_us = elapsed_us(t0, Clock::now()) / kBatchIters;

    // ------------------------------------------------------------------------
    // 4. Fused 4-Row FlatQuant-Kronecker + SIMD Int8 LUT-16 (d_L=64, d_R=64, K=4096)
    // ------------------------------------------------------------------------
    const int d_L = 64;
    const int d_R = 64;
    const int fq_K = d_L * d_R;
    const int fq_groups = fq_K / 4;
    std::vector<float> fq_x(fq_K), P_L(d_L * d_L), P_R(d_R * d_R);
    for (float & v : fq_x) v = norm(rng);
    for (float & v : P_L) v = norm(rng) / std::sqrt(static_cast<float>(d_L));
    for (float & v : P_R) v = norm(rng) / std::sqrt(static_cast<float>(d_R));

    std::vector<int8_t> lut_fused(static_cast<size_t>(fq_groups) * 16u);
    std::vector<int8_t> lut_unfused(static_cast<size_t>(fq_groups) * 16u);
    float scale_fused = 0.0f, scale_unfused = 0.0f;

    photon_vnni::flatquant_fused_kronecker_lut16_i8(
        fq_x.data(), P_L.data(), P_R.data(), d_L, d_R, lut_fused.data(), &scale_fused, &scratch);
    photon_vnni::flatquant_unfused_kronecker_lut16_i8(
        fq_x.data(), P_L.data(), P_R.data(), d_L, d_R, lut_unfused.data(), &scale_unfused);

    int fq_max_lut_diff = 0;
    for (size_t i = 0; i < lut_fused.size(); ++i) {
        fq_max_lut_diff = std::max(fq_max_lut_diff, std::abs(static_cast<int>(lut_fused[i]) - static_cast<int>(lut_unfused[i])));
    }
    const float fq_scale_rel_diff = scale_unfused > 0.0f
        ? std::fabs(scale_fused - scale_unfused) / scale_unfused
        : 0.0f;

    constexpr int kFqIters = 80;
    t0 = Clock::now();
    for (int it = 0; it < kFqIters; ++it) {
        photon_vnni::flatquant_unfused_kronecker_lut16_i8(
            fq_x.data(), P_L.data(), P_R.data(), d_L, d_R, lut_unfused.data(), &scale_unfused);
    }
    const double fq_unfused_us = elapsed_us(t0, Clock::now()) / kFqIters;

    t0 = Clock::now();
    for (int it = 0; it < kFqIters; ++it) {
        photon_vnni::flatquant_fused_kronecker_lut16_i8(
            fq_x.data(), P_L.data(), P_R.data(), d_L, d_R, lut_fused.data(), &scale_fused, &scratch);
    }
    const double fq_fused_us = elapsed_us(t0, Clock::now()) / kFqIters;

    // ------------------------------------------------------------------------
    // 5. BF16 Cone-B&B Exact Argmax (V=32768, r=256) + residual-guard test
    // ------------------------------------------------------------------------
    const int V = 32768;
    const int r = 256;
    std::vector<float> M_vocab(static_cast<size_t>(V) * r);
    for (float & v : M_vocab) v = norm(rng) * 0.1f;

    // Inject an adversarial near-tie pair at rows 12345 and 23456
    for (int k = 0; k < r; ++k) {
        M_vocab[static_cast<size_t>(23456) * r + k] = M_vocab[static_cast<size_t>(12345) * r + k];
    }
    M_vocab[static_cast<size_t>(23456) * r + 0] += 1e-4f;

    auto bf16_idx = photon_vnni::Bf16ConeBnBIndex::build(M_vocab.data(), V, r);
    const float bf16_mem_ratio = bf16_idx.compression_ratio_vs_fp32();

    constexpr int kQueries = 20;
    int bnb_1t_errors = 0;
    int bnb_2t_errors = 0;
    long long total_cands_checked = 0;

    std::vector<std::vector<float>> queries(kQueries, std::vector<float>(r));
    for (int q = 0; q < kQueries; ++q) {
        if (q == 0) {
            // Query aligned directly with the adversarial near-tie pair!
            for (int k = 0; k < r; ++k) {
                queries[q][k] = M_vocab[static_cast<size_t>(12345) * r + k];
            }
            queries[q][0] += 0.5f;
        } else {
            for (int k = 0; k < r; ++k) queries[q][k] = norm(rng);
        }
        auto ref = photon_vnni::fp32_exact_argmax(M_vocab.data(), V, r, queries[q].data());
        auto got1 = bf16_idx.argmax(queries[q].data(), M_vocab.data(), r, queries[q].data(), 0.0f, 1, &scratch);
        auto got2 = bf16_idx.argmax(queries[q].data(), M_vocab.data(), r, queries[q].data(), 0.0f, 2, &scratch);
        if (got1.best_index != ref.best_index) ++bnb_1t_errors;
        if (got2.best_index != ref.best_index) ++bnb_2t_errors;
        total_cands_checked += got1.candidates_checked;
    }

    // Residual-guard Cone-B&B test (V=8192, r=128, full D=256)
    const int Vr = 8192, rr = 128, Dr = 256;
    std::vector<float> W_full(static_cast<size_t>(Vr) * Dr);
    std::vector<float> W_head(static_cast<size_t>(Vr) * rr);
    std::vector<float> res_norms(Vr);
    for (int i = 0; i < Vr; ++i) {
        double rsq = 0.0;
        for (int k = 0; k < Dr; ++k) {
            float v = norm(rng) * (k < rr ? 0.25f : 0.03f);
            W_full[static_cast<size_t>(i) * Dr + k] = v;
            if (k < rr) {
                W_head[static_cast<size_t>(i) * rr + k] = v;
            } else {
                rsq += static_cast<double>(v) * static_cast<double>(v);
            }
        }
        res_norms[i] = static_cast<float>(std::sqrt(rsq));
    }
    auto bf16_res_idx = photon_vnni::Bf16ConeBnBIndex::build(W_head.data(), Vr, rr, res_norms.data());
    int bnb_residual_errors = 0;
    for (int q = 0; q < 10; ++q) {
        std::vector<float> z_full(Dr);
        double z_rsq = 0.0;
        for (int k = 0; k < Dr; ++k) {
            z_full[k] = norm(rng);
            if (k >= rr) z_rsq += static_cast<double>(z_full[k]) * static_cast<double>(z_full[k]);
        }
        const float z_rnorm = static_cast<float>(std::sqrt(z_rsq));
        auto ref = photon_vnni::fp32_exact_argmax(W_full.data(), Vr, Dr, z_full.data());
        auto got = bf16_res_idx.argmax(z_full.data(), W_full.data(), Dr, z_full.data(), z_rnorm, 1, &scratch);
        if (got.best_index != ref.best_index) ++bnb_residual_errors;
    }

    // Timing for BF16 Cone-B&B vs FP32 exact scan
    constexpr int kBnbIters = 20;
    volatile int sink_idx = 0;
    t0 = Clock::now();
    for (int it = 0; it < kBnbIters; ++it) {
        auto r0 = photon_vnni::fp32_exact_argmax(M_vocab.data(), V, r, queries[it % kQueries].data());
        sink_idx = r0.best_index;
    }
    const double fp32_argmax_us = elapsed_us(t0, Clock::now()) / kBnbIters;

    t0 = Clock::now();
    for (int it = 0; it < kBnbIters; ++it) {
        auto r1 = bf16_idx.argmax(queries[it % kQueries].data(), M_vocab.data(), r, queries[it % kQueries].data(), 0.0f, 1, &scratch);
        sink_idx = r1.best_index;
    }
    const double bf16_argmax_1t_us = elapsed_us(t0, Clock::now()) / kBnbIters;

    t0 = Clock::now();
    for (int it = 0; it < kBnbIters; ++it) {
        auto r2 = bf16_idx.argmax(queries[it % kQueries].data(), M_vocab.data(), r, queries[it % kQueries].data(), 0.0f, 2, &scratch);
        sink_idx = r2.best_index;
    }
    const double bf16_argmax_2t_us = elapsed_us(t0, Clock::now()) / kBnbIters;
    (void)sink_idx;

    std::cout << std::fixed << std::setprecision(6);
    std::cout << "{\n"
              << "  \"has_avx512_vnni\": " << (photon_vnni::kHasAvx512Vnni ? "true" : "false") << ",\n"
              << "  \"has_avx512_bf16\": " << (photon_vnni::kHasAvx512Bf16 ? "true" : "false") << ",\n"
              << "  \"vnni_cos\": " << vnni_cos << ",\n"
              << "  \"vnni_na_cos\": " << vnni_na_cos << ",\n"
              << "  \"vnni_compression\": " << mat_vnni.compression_ratio() << ",\n"
              << "  \"vnni_vs_scalar_max_diff\": " << vnni_vs_scalar_max_diff << ",\n"
              << "  \"wide_dispatch_is_vnni\": " << wide_dispatch_is_vnni << ",\n"
              << "  \"fp32_wide_us\": " << fp32_wide_us << ",\n"
              << "  \"scalar_wide_us\": " << scalar_wide_us << ",\n"
              << "  \"vnni_wide_us\": " << vnni_wide_us << ",\n"
              << "  \"vnni_speedup_vs_fp32\": " << (fp32_wide_us / vnni_wide_us) << ",\n"
              << "  \"vnni_speedup_vs_scalar\": " << (scalar_wide_us / vnni_wide_us) << ",\n"
              << "  \"tmac_cos\": " << tmac_cos << ",\n"
              << "  \"tmac_na_cos\": " << tmac_na_cos << ",\n"
              << "  \"tmac_compression\": " << mat_tmac.compression_ratio() << ",\n"
              << "  \"tmac_vs_scalar_max_diff\": " << tmac_vs_scalar_max_diff << ",\n"
              << "  \"tall_dispatch_is_tmac\": " << tall_dispatch_is_tmac << ",\n"
              << "  \"fp32_tall_us\": " << fp32_tall_us << ",\n"
              << "  \"scalar_tall_us\": " << scalar_tall_us << ",\n"
              << "  \"tmac_tall_us\": " << tmac_tall_us << ",\n"
              << "  \"tmac_speedup_vs_fp32\": " << (fp32_tall_us / tmac_tall_us) << ",\n"
              << "  \"tmac_speedup_vs_scalar\": " << (scalar_tall_us / tmac_tall_us) << ",\n"
              << "  \"vnni_batch_max_diff\": " << vnni_batch_max_diff << ",\n"
              << "  \"vnni_8x_single_us\": " << vnni_8x_single_us << ",\n"
              << "  \"vnni_batch8_us\": " << vnni_batch8_us << ",\n"
              << "  \"vnni_batch8_speedup\": " << (vnni_8x_single_us / vnni_batch8_us) << ",\n"
              << "  \"tmac_batch_max_diff\": " << tmac_batch_max_diff << ",\n"
              << "  \"tmac_8x_single_us\": " << tmac_8x_single_us << ",\n"
              << "  \"tmac_batch8_us\": " << tmac_batch8_us << ",\n"
              << "  \"tmac_batch8_speedup\": " << (tmac_8x_single_us / tmac_batch8_us) << ",\n"
              << "  \"fq_max_lut_diff\": " << fq_max_lut_diff << ",\n"
              << "  \"fq_scale_rel_diff\": " << fq_scale_rel_diff << ",\n"
              << "  \"fq_unfused_us\": " << fq_unfused_us << ",\n"
              << "  \"fq_fused_us\": " << fq_fused_us << ",\n"
              << "  \"fq_speedup\": " << (fq_unfused_us / fq_fused_us) << ",\n"
              << "  \"bf16_mem_ratio\": " << bf16_mem_ratio << ",\n"
              << "  \"bnb_1t_errors\": " << bnb_1t_errors << ",\n"
              << "  \"bnb_2t_errors\": " << bnb_2t_errors << ",\n"
              << "  \"bnb_residual_errors\": " << bnb_residual_errors << ",\n"
              << "  \"bnb_avg_candidates\": " << (static_cast<double>(total_cands_checked) / kQueries) << ",\n"
              << "  \"fp32_argmax_us\": " << fp32_argmax_us << ",\n"
              << "  \"bf16_argmax_1t_us\": " << bf16_argmax_1t_us << ",\n"
              << "  \"bf16_argmax_2t_us\": " << bf16_argmax_2t_us << ",\n"
              << "  \"bf16_1t_speedup\": " << (fp32_argmax_us / bf16_argmax_1t_us) << ",\n"
              << "  \"bf16_2t_speedup\": " << (fp32_argmax_us / bf16_argmax_2t_us) << "\n"
              << "}\n";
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
            "-Wno-uninitialized",
            "-Wno-maybe-uninitialized",
            "-pthread",
            f"-I{SRC_DIR}",
            *extra_flags,
            str(src),
            "-o",
            str(exe),
        ]
        comp = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert comp.returncode == 0, f"Compile failed:\n{comp.stderr}"
        run = subprocess.run([str(exe)], capture_output=True, text=True, check=False)
        assert run.returncode == 0, f"Run failed:\n{run.stderr}"
        return json.loads(run.stdout)


@pytest.fixture(scope="module")
def native_metrics() -> dict:
    return _compile_and_run(["-march=native"])


@pytest.fixture(scope="module")
def scalar_metrics() -> dict:
    return _compile_and_run(["-mno-avx512f", "-mno-avx512vnni", "-mno-avx512bf16"])


def test_vnni_w4a8_accuracy_compression_and_speedup(native_metrics: dict) -> None:
    assert native_metrics["wide_dispatch_is_vnni"] == 1
    assert native_metrics["vnni_cos"] > 0.99
    assert native_metrics["vnni_na_cos"] > 0.98
    assert native_metrics["vnni_compression"] >= 7.0
    assert native_metrics["vnni_vs_scalar_max_diff"] < 1e-4
    if native_metrics["has_avx512_vnni"]:
        assert native_metrics["vnni_speedup_vs_fp32"] > 1.2
        assert native_metrics["vnni_speedup_vs_scalar"] > 3.0


def test_tmac_q4_vnni_accuracy_compression_and_speedup(native_metrics: dict) -> None:
    assert native_metrics["tall_dispatch_is_tmac"] == 1
    assert native_metrics["tmac_cos"] > 0.995
    assert native_metrics["tmac_na_cos"] > 0.99
    assert native_metrics["tmac_compression"] >= 5.0
    assert native_metrics["tmac_vs_scalar_max_diff"] < 1e-4
    if native_metrics["has_avx512_vnni"]:
        assert native_metrics["tmac_speedup_vs_fp32"] > 1.2
        assert native_metrics["tmac_speedup_vs_scalar"] > 3.0


def test_batched_gemm_exact_parity_and_speedup(native_metrics: dict) -> None:
    assert native_metrics["vnni_batch_max_diff"] == 0.0
    assert native_metrics["tmac_batch_max_diff"] == 0.0
    if native_metrics["has_avx512_vnni"]:
        assert native_metrics["vnni_batch8_speedup"] > 1.05
        assert native_metrics["tmac_batch8_speedup"] > 1.1


def test_fused_flatquant_kronecker_lut16_parity_and_speedup(native_metrics: dict) -> None:
    assert native_metrics["fq_max_lut_diff"] <= 1
    assert native_metrics["fq_scale_rel_diff"] < 1e-5
    if native_metrics["has_avx512_vnni"]:
        assert native_metrics["fq_speedup"] > 1.5


def test_bf16_cone_bnb_exact_argmax_memory_and_speedup(native_metrics: dict) -> None:
    assert native_metrics["bnb_1t_errors"] == 0
    assert native_metrics["bnb_2t_errors"] == 0
    assert native_metrics["bnb_residual_errors"] == 0
    assert native_metrics["bf16_mem_ratio"] >= 1.95
    if native_metrics["has_avx512_bf16"]:
        assert native_metrics["bf16_1t_speedup"] > 1.2
        assert native_metrics["bf16_2t_speedup"] > 1.5


def test_portable_scalar_fallback(scalar_metrics: dict) -> None:
    assert scalar_metrics["has_avx512_vnni"] is False
    assert scalar_metrics["has_avx512_bf16"] is False
    assert scalar_metrics["vnni_cos"] > 0.99
    assert scalar_metrics["tmac_cos"] > 0.995
    assert scalar_metrics["vnni_batch_max_diff"] == 0.0
    assert scalar_metrics["tmac_batch_max_diff"] == 0.0
    assert scalar_metrics["fq_max_lut_diff"] <= 1
    assert scalar_metrics["bnb_1t_errors"] == 0
    assert scalar_metrics["bnb_2t_errors"] == 0
    assert scalar_metrics["bnb_residual_errors"] == 0


if __name__ == "__main__":
    print(json.dumps(_compile_and_run(["-march=native"]), indent=2))
