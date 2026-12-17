"""Frontier Research PR 1 tests: T-MAC 4-bit LUT GEMV, FlatQuant Kronecker
outlier smoothing, and QServe W4A8 progressive quantization + MARLIN packing.
"""

import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest

import calibrate

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"

CPP_HARNESS = r"""
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

#include "photon_lowbit_kernels.h"

static double cosine_similarity(const std::vector<float> & a, const std::vector<float> & b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    return (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
}

static std::vector<float> fp32_gemv(const std::vector<float> & w, int rows, int cols,
                                    const std::vector<float> & x) {
    std::vector<float> y(static_cast<size_t>(rows), 0.0f);
    for (int r = 0; r < rows; ++r) {
        const float * row = w.data() + static_cast<size_t>(r) * static_cast<size_t>(cols);
        float acc = 0.0f;
        for (int c = 0; c < cols; ++c) {
            acc += row[c] * x[static_cast<size_t>(c)];
        }
        y[static_cast<size_t>(r)] = acc;
    }
    return y;
}

// Baseline scalar 4-bit dequantize-and-FMA GEMV for throughput comparison.
struct ScalarQ4Baseline {
    int rows = 0;
    int cols = 0;
    int group_size = 64;
    std::vector<uint8_t> nibbles; // 2 weights per byte
    std::vector<float> scales;
    std::vector<float> mins;

    static ScalarQ4Baseline quantize(const std::vector<float> & w, int rows, int cols, int group_size = 64) {
        ScalarQ4Baseline b;
        b.rows = rows;
        b.cols = cols;
        b.group_size = group_size;
        const int num_g = (cols + group_size - 1) / group_size;
        b.scales.resize(static_cast<size_t>(rows) * static_cast<size_t>(num_g));
        b.mins.resize(static_cast<size_t>(rows) * static_cast<size_t>(num_g));
        b.nibbles.assign(static_cast<size_t>(rows) * static_cast<size_t>((cols + 1) / 2), 0u);
        for (int r = 0; r < rows; ++r) {
            for (int g = 0; g < num_g; ++g) {
                const int k0 = g * group_size;
                const int k1 = std::min(cols, k0 + group_size);
                float mn = w[static_cast<size_t>(r) * cols + k0];
                float mx = mn;
                for (int k = k0 + 1; k < k1; ++k) {
                    const float v = w[static_cast<size_t>(r) * cols + k];
                    mn = std::min(mn, v);
                    mx = std::max(mx, v);
                }
                const float s = (mx > mn) ? ((mx - mn) / 15.0f) : 0.0f;
                const float inv_s = s > 0.0f ? (1.0f / s) : 0.0f;
                b.scales[static_cast<size_t>(r) * num_g + g] = s;
                b.mins[static_cast<size_t>(r) * num_g + g] = mn;
                for (int k = k0; k < k1; ++k) {
                    int q = static_cast<int>(std::lround((w[static_cast<size_t>(r) * cols + k] - mn) * inv_s));
                    q = std::max(0, std::min(15, q));
                    const size_t idx = static_cast<size_t>(r) * static_cast<size_t>((cols + 1) / 2) + static_cast<size_t>(k / 2);
                    if ((k & 1) == 0) b.nibbles[idx] |= static_cast<uint8_t>(q);
                    else b.nibbles[idx] |= static_cast<uint8_t>(q << 4);
                }
            }
        }
        return b;
    }

    __attribute__((noinline))
    void gemv(const float * x, float * out) const {
        const int num_g = (cols + group_size - 1) / group_size;
        const int row_bytes = (cols + 1) / 2;
        for (int r = 0; r < rows; ++r) {
            float acc = 0.0f;
            const uint8_t * nb = nibbles.data() + static_cast<size_t>(r) * static_cast<size_t>(row_bytes);
            for (int g = 0; g < num_g; ++g) {
                const float s = scales[static_cast<size_t>(r) * num_g + g];
                const float mn = mins[static_cast<size_t>(r) * num_g + g];
                const int k0 = g * group_size;
                const int k1 = std::min(cols, k0 + group_size);
                for (int k = k0; k < k1; ++k) {
                    const uint8_t byte = nb[k >> 1];
                    const int q = (k & 1) ? (byte >> 4) : (byte & 0x0F);
                    acc += (mn + s * static_cast<float>(q)) * x[k];
                }
            }
            out[r] = acc;
        }
    }
};

static double excess_kurtosis(const std::vector<float> & v) {
    double mean = 0.0;
    for (float x : v) mean += x;
    mean /= static_cast<double>(v.size());
    double m2 = 0.0, m4 = 0.0;
    for (float x : v) {
        const double d = x - mean;
        const double d2 = d * d;
        m2 += d2;
        m4 += d2 * d2;
    }
    m2 /= static_cast<double>(v.size());
    m4 /= static_cast<double>(v.size());
    return m4 / (m2 * m2 + 1e-18);
}

static double fake_quant4_mse(const std::vector<float> & v) {
    float max_abs = 0.0f;
    for (float x : v) max_abs = std::max(max_abs, std::fabs(x));
    const float s = max_abs > 0.0f ? (max_abs / 7.0f) : 1.0f;
    double mse = 0.0;
    for (float x : v) {
        int q = static_cast<int>(std::lround(x / s));
        q = std::max(-7, std::min(7, q));
        const double err = static_cast<double>(x) - static_cast<double>(q * s);
        mse += err * err;
    }
    return mse / static_cast<double>(v.size());
}

static std::vector<float> make_hadamard(int d) {
    std::vector<float> h(static_cast<size_t>(d) * d, 1.0f);
    for (int step = 1; step < d; step <<= 1) {
        for (int i = 0; i < d; i += 2 * step) {
            for (int j = 0; j < d; j += 2 * step) {
                for (int r = 0; r < step; ++r) {
                    for (int c = 0; c < step; ++c) {
                        const float v = h[static_cast<size_t>(i + r) * d + (j + c)];
                        h[static_cast<size_t>(i + r) * d + (j + step + c)] = v;
                        h[static_cast<size_t>(i + step + r) * d + (j + c)] = v;
                        h[static_cast<size_t>(i + step + r) * d + (j + step + c)] = -v;
                    }
                }
            }
        }
    }
    const float inv = 1.0f / std::sqrt(static_cast<float>(d));
    for (float & v : h) v *= inv;
    return h;
}

int main() {
    std::mt19937 rng(42);
    std::normal_distribution<float> norm(0.0f, 1.0f);

    // 1. T-MAC 4-bit LUT GEMV accuracy, compression, and throughput benchmark.
    const int M = 1024;
    const int K = 2048;
    std::vector<float> W(static_cast<size_t>(M) * K);
    std::vector<float> X(static_cast<size_t>(K));
    for (float & v : W) v = norm(rng) * 0.05f;
    for (float & v : X) v = norm(rng);

    const auto y_ref = fp32_gemv(W, M, K, X);
    const auto tmac_asym = photon_lowbit::TMacQ4Matrix::quantize_from_fp32(W.data(), M, K, false, 32);
    const auto tmac_sym  = photon_lowbit::TMacQ4Matrix::quantize_from_fp32(W.data(), M, K, true, 32);
    const auto y_tmac_asym = photon_lowbit::tmac_q4_gemv(tmac_asym, X);
    const auto y_tmac_sym  = photon_lowbit::tmac_q4_gemv(tmac_sym, X);

    const double tmac_cos_asym = cosine_similarity(y_ref, y_tmac_asym);
    const double tmac_cos_sym  = cosine_similarity(y_ref, y_tmac_sym);
    const double fp32_bytes = static_cast<double>(W.size() * sizeof(float));
    const double tmac_comp_asym = fp32_bytes / static_cast<double>(tmac_asym.memory_bytes());
    const double tmac_comp_sym  = fp32_bytes / static_cast<double>(tmac_sym.memory_bytes());

    // Unpadded odd dimensions check (e.g., 77 x 195).
    const int M_odd = 77, K_odd = 195;
    std::vector<float> W_odd(static_cast<size_t>(M_odd) * K_odd);
    std::vector<float> X_odd(static_cast<size_t>(K_odd));
    for (float & v : W_odd) v = norm(rng) * 0.1f;
    for (float & v : X_odd) v = norm(rng);
    const auto y_odd_ref = fp32_gemv(W_odd, M_odd, K_odd, X_odd);
    const auto tmac_odd = photon_lowbit::TMacQ4Matrix::quantize_from_fp32(W_odd.data(), M_odd, K_odd, false, 32);
    const auto y_odd_tmac = photon_lowbit::tmac_q4_gemv(tmac_odd, X_odd);
    const double tmac_cos_odd = cosine_similarity(y_odd_ref, y_odd_tmac);

    // Throughput benchmark: T-MAC Q4 vs scalar dequantize-FMA baseline.
    const auto baseline = ScalarQ4Baseline::quantize(W, M, K, 32);
    std::vector<float> y_bench(static_cast<size_t>(M), 0.0f);
    const int iters = 40;
    // Warmup
    for (int i = 0; i < 4; ++i) {
        photon_lowbit::tmac_q4_gemv(tmac_asym, X.data(), y_bench.data());
        baseline.gemv(X.data(), y_bench.data());
    }
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        photon_lowbit::tmac_q4_gemv(tmac_asym, X.data(), y_bench.data());
    }
    const auto t1 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        baseline.gemv(X.data(), y_bench.data());
    }
    const auto t2 = std::chrono::steady_clock::now();
    const double tmac_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
    const double scalar_ms = std::chrono::duration<double, std::milli>(t2 - t1).count() / iters;
    const double speedup = scalar_ms / std::max(tmac_ms, 1e-9);

    // 2. FlatQuant Kronecker transform exact matmul invariance & outlier flattening.
    const int d_l = 16, d_r = 16, D = d_l * d_r;
    const auto H_l = make_hadamard(d_l);
    const auto H_r = make_hadamard(d_r);
    // Construct well-conditioned affine factors P_L = diag(1/s_L) H_L, P_R = diag(1/s_R) H_R.
    photon_lowbit::FlatQuantKroneckerTransform fq;
    fq.d_l = d_l;
    fq.d_r = d_r;
    fq.p_l.resize(static_cast<size_t>(d_l) * d_l);
    fq.p_r.resize(static_cast<size_t>(d_r) * d_r);
    fq.p_l_inv.resize(static_cast<size_t>(d_l) * d_l);
    fq.p_r_inv.resize(static_cast<size_t>(d_r) * d_r);

    // Heavy-tailed activation with strong outlier channels (50x spikes).
    std::vector<float> x_heavy(static_cast<size_t>(D));
    for (int i = 0; i < D; ++i) x_heavy[static_cast<size_t>(i)] = norm(rng);
    x_heavy[0] = 55.0f;
    x_heavy[17] = -48.0f;
    x_heavy[131] = 62.0f;

    std::vector<float> s_l(d_l, 1.0f), s_r(d_r, 1.0f);
    for (int i = 0; i < d_l; ++i) s_l[i] = (i == 0 || i == 1 || i == 8) ? 4.0f : 1.0f;
    for (int j = 0; j < d_r; ++j) s_r[j] = (j == 0 || j == 1 || j == 3) ? 4.0f : 1.0f;
    for (int i = 0; i < d_l; ++i) {
        for (int j = 0; j < d_l; ++j) {
            fq.p_l[static_cast<size_t>(i) * d_l + j] = (1.0f / s_l[i]) * H_l[static_cast<size_t>(i) * d_l + j];
            fq.p_l_inv[static_cast<size_t>(i) * d_l + j] = H_l[static_cast<size_t>(j) * d_l + i] * s_l[j];
        }
    }
    for (int i = 0; i < d_r; ++i) {
        for (int j = 0; j < d_r; ++j) {
            fq.p_r[static_cast<size_t>(i) * d_r + j] = (1.0f / s_r[i]) * H_r[static_cast<size_t>(i) * d_r + j];
            fq.p_r_inv[static_cast<size_t>(i) * d_r + j] = H_r[static_cast<size_t>(j) * d_r + i] * s_r[j];
        }
    }

    std::vector<float> x_flat(static_cast<size_t>(D));
    fq.apply_activation(x_heavy.data(), x_flat.data());

    const int M_fq = 64;
    double fq_max_err = 0.0;
    for (int r = 0; r < M_fq; ++r) {
        std::vector<float> w_row(static_cast<size_t>(D));
        for (float & v : w_row) v = norm(rng) * 0.1f;
        std::vector<float> w_flat(static_cast<size_t>(D));
        fq.apply_weight_row(w_row.data(), w_flat.data());
        double dot_orig = 0.0, dot_flat = 0.0;
        for (int k = 0; k < D; ++k) {
            dot_orig += static_cast<double>(x_heavy[static_cast<size_t>(k)]) * static_cast<double>(w_row[static_cast<size_t>(k)]);
            dot_flat += static_cast<double>(x_flat[static_cast<size_t>(k)]) * static_cast<double>(w_flat[static_cast<size_t>(k)]);
        }
        fq_max_err = std::max(fq_max_err, std::fabs(dot_orig - dot_flat));
    }
    const double kurt_before = excess_kurtosis(x_heavy);
    const double kurt_after  = excess_kurtosis(x_flat);
    const double qmse_before = fake_quant4_mse(x_heavy);
    const double qmse_after  = fake_quant4_mse(x_flat);

    // 3. MARLIN packing round-trip & QServe W4A8 progressive group-to-channel GEMV.
    bool marlin_exact = true;
    int8_t test_w[8] = {-8, -5, -1, 0, 1, 3, 6, 7};
    uint32_t packed = photon_lowbit::marlin_pack_u32(test_w);
    int8_t unpacked[8] = {};
    photon_lowbit::marlin_unpack_u32(packed, unpacked);
    for (int i = 0; i < 8; ++i) {
        if (unpacked[i] != test_w[i]) marlin_exact = false;
    }

    const auto qserve_mat = photon_lowbit::qserve_w4a8_quantize_matrix(W.data(), M, K, 64);
    const auto y_qserve = photon_lowbit::qserve_w4a8_gemv(qserve_mat, X);
    const double qserve_cos = cosine_similarity(y_ref, y_qserve);
    const double qserve_comp = fp32_bytes / static_cast<double>(qserve_mat.memory_bytes());

    const auto qserve_odd = photon_lowbit::qserve_w4a8_quantize_matrix(W_odd.data(), M_odd, K_odd, 64);
    const auto y_qserve_odd = photon_lowbit::qserve_w4a8_gemv(qserve_odd, X_odd);
    const double qserve_cos_odd = cosine_similarity(y_odd_ref, y_qserve_odd);

    std::cout << std::fixed << std::setprecision(8)
              << "{"
              << "\"tmac_cos_asym\":" << tmac_cos_asym << ","
              << "\"tmac_cos_sym\":" << tmac_cos_sym << ","
              << "\"tmac_cos_odd\":" << tmac_cos_odd << ","
              << "\"tmac_comp_asym\":" << tmac_comp_asym << ","
              << "\"tmac_comp_sym\":" << tmac_comp_sym << ","
              << "\"tmac_ms\":" << tmac_ms << ","
              << "\"scalar_ms\":" << scalar_ms << ","
              << "\"tmac_speedup\":" << speedup << ","
              << "\"fq_max_err\":" << fq_max_err << ","
              << "\"fq_kurt_before\":" << kurt_before << ","
              << "\"fq_kurt_after\":" << kurt_after << ","
              << "\"fq_qmse_before\":" << qmse_before << ","
              << "\"fq_qmse_after\":" << qmse_after << ","
              << "\"marlin_exact\":" << (marlin_exact ? "true" : "false") << ","
              << "\"qserve_cos\":" << qserve_cos << ","
              << "\"qserve_cos_odd\":" << qserve_cos_odd << ","
              << "\"qserve_comp\":" << qserve_comp
              << "}\n";
    return 0;
}
"""


def _compile_and_run_harness(extra_flags):
    with tempfile.TemporaryDirectory() as tmpdir:
        src_path = Path(tmpdir) / "harness.cpp"
        bin_path = Path(tmpdir) / "harness"
        src_path.write_text(CPP_HARNESS)
        cmd = [
            "g++",
            "-std=c++17",
            "-O3",
            "-Wall",
            "-Wextra",
            *extra_flags,
            f"-I{SRC_DIR}",
            str(src_path),
            "-o",
            str(bin_path),
        ]
        comp = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert comp.returncode == 0, f"compile failed:\n{comp.stderr}"
        assert comp.stderr.strip() == "", f"unexpected compiler warnings:\n{comp.stderr}"
        run = subprocess.run([str(bin_path)], capture_output=True, text=True, check=True)
        return json.loads(run.stdout.strip())


def test_native_lowbit_kernels_accuracy_compression_and_speed():
    metrics = _compile_and_run_harness(["-march=native"])

    # 1. T-MAC Q4 accuracy, compression ratio (>= 3.5x), and SIMD speedup.
    assert metrics["tmac_cos_asym"] > 0.995, metrics
    assert metrics["tmac_cos_sym"] > 0.995, metrics
    assert metrics["tmac_cos_odd"] > 0.995, metrics
    assert metrics["tmac_comp_asym"] >= 3.5, metrics
    assert metrics["tmac_comp_sym"] >= 3.5, metrics
    assert metrics["tmac_speedup"] > 1.0, metrics

    # 2. FlatQuant Kronecker transform exact matmul invariance & outlier reduction.
    assert metrics["fq_max_err"] < 1e-5, metrics
    assert metrics["fq_kurt_after"] < metrics["fq_kurt_before"] * 0.25, metrics
    assert metrics["fq_qmse_after"] < metrics["fq_qmse_before"] * 0.25, metrics

    # 3. MARLIN packing exact round-trip & QServe W4A8 accuracy (> 0.99).
    assert metrics["marlin_exact"] is True
    assert metrics["qserve_cos"] > 0.99, metrics
    assert metrics["qserve_cos_odd"] > 0.99, metrics
    assert metrics["qserve_comp"] >= 3.5, metrics


@pytest.mark.parametrize(
    "isa_flags",
    [
        ["-mavx2", "-mfma", "-mno-avx512f"],
        ["-mno-avx2", "-mno-avx512f"],
    ],
)
def test_avx2_and_scalar_fallback_paths(isa_flags):
    metrics = _compile_and_run_harness(isa_flags)
    assert metrics["tmac_cos_asym"] > 0.995, (isa_flags, metrics)
    assert metrics["tmac_cos_sym"] > 0.995, (isa_flags, metrics)
    assert metrics["tmac_cos_odd"] > 0.995, (isa_flags, metrics)
    assert metrics["qserve_cos"] > 0.99, (isa_flags, metrics)
    assert metrics["marlin_exact"] is True


def _fake_quant_int4_mse(x):
    max_abs = np.max(np.abs(x), axis=-1, keepdims=True)
    scale = np.where(max_abs > 0.0, max_abs / 7.0, 1.0)
    q = np.clip(np.round(x / scale), -7.0, 7.0)
    return float(np.mean((x - q * scale) ** 2))


def _kurtosis(x):
    xc = x - np.mean(x, axis=-1, keepdims=True)
    m2 = np.mean(xc ** 2, axis=-1)
    m4 = np.mean(xc ** 4, axis=-1)
    return float(np.mean(m4 / (m2 ** 2 + 1e-18)))


@pytest.mark.parametrize("dim", [256, 192])
def test_python_flatquant_kronecker_invariance_and_outlier_flattening(dim):
    rng = np.random.default_rng(123)
    n_tokens, out_features = 32, 48
    X = rng.standard_normal((n_tokens, dim), dtype=np.float32)
    # Inject heavy-tailed channel outliers (50x spikes) typical of LLM hidden states.
    outlier_cols = [0, 7, dim // 3, dim - 5]
    for col in outlier_cols:
        X[:, col] *= 50.0
    W = (rng.standard_normal((out_features, dim)) * 0.05).astype(np.float32)

    tf = calibrate.fit_flatquant_kronecker(X, weights=W, alpha=0.5, max_cond=32.0)
    X_flat = calibrate.apply_flatquant_kronecker(X, tf["P_L"], tf["P_R"], is_weight_row=False)
    W_flat = calibrate.apply_flatquant_kronecker(W, tf["P_L_inv"], tf["P_R_inv"], is_weight_row=True)

    # Exact matmul invariance: (X P)(P^{-1} W^T) == X W^T
    ref = X.astype(np.float64) @ W.astype(np.float64).T
    got = X_flat.astype(np.float64) @ W_flat.astype(np.float64).T
    max_err = float(np.max(np.abs(ref - got)))
    assert max_err < 1e-5, f"dim={dim} max_err={max_err}"

    # Pure FP64 exactness check (< 1e-5, in practice < 1e-11)
    tf64 = calibrate.fit_flatquant_kronecker(X.astype(np.float64), weights=W.astype(np.float64))
    X_flat64 = calibrate.apply_flatquant_kronecker(X.astype(np.float64), tf64["P_L"], tf64["P_R"], is_weight_row=False)
    W_flat64 = calibrate.apply_flatquant_kronecker(W.astype(np.float64), tf64["P_L_inv"], tf64["P_R_inv"], is_weight_row=True)
    max_err64 = float(np.max(np.abs(ref - (X_flat64 @ W_flat64.T))))
    assert max_err64 < 1e-5, f"dim={dim} max_err64={max_err64}"

    # Measurable kurtosis & 4-bit quantization MSE reduction on heavy-tailed activations.
    kurt_before = _kurtosis(X)
    kurt_after = _kurtosis(X_flat)
    mse_before = _fake_quant_int4_mse(X)
    mse_after = _fake_quant_int4_mse(X_flat)
    assert kurt_after < kurt_before * 0.25, (kurt_before, kurt_after)
    assert mse_after < mse_before * 0.25, (mse_before, mse_after)
