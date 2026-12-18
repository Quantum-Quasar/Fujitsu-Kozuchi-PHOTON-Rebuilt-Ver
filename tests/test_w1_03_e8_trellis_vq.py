"""Wave 1 Subagent 03 tests: QuIP# E8-Lattice (E8P) & QTIP Bitshift Trellis 2-bit VQ kernels."""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
VQ_HEADER = SRC_DIR / "photon_e8_trellis_vq.h"
HIERGEN_HEADER = SRC_DIR / "hiergen_model.h"

CPP_HARNESS = r"""
#include "photon_e8_trellis_vq.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <random>
#include <vector>

using namespace photon::vq;

struct Metrics {
    double mse;
    double cos_sim;
    double snr_db;
};

static Metrics compute_metrics(const std::vector<float> & ref, const std::vector<float> & approx) {
    double err2 = 0.0, ref2 = 0.0, app2 = 0.0, dot = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double r = ref[i];
        const double a = approx[i];
        const double d = r - a;
        err2 += d * d;
        ref2 += r * r;
        app2 += a * a;
        dot += r * a;
    }
    Metrics m;
    m.mse = err2 / static_cast<double>(ref.size());
    m.cos_sim = dot / (std::sqrt(ref2) * std::sqrt(app2) + 1e-30);
    m.snr_db = 10.0 * std::log10((ref2 + 1e-30) / (err2 + 1e-30));
    return m;
}

static void fp32_gemv(const float * W, const float * x, float * y, int rows, int cols) {
    for (int r = 0; r < rows; ++r) {
        const float * wrow = W + static_cast<size_t>(r) * static_cast<size_t>(cols);
        float acc = 0.0f;
        for (int c = 0; c < cols; ++c) {
            acc += wrow[c] * x[c];
        }
        y[r] = acc;
    }
}

int main() {
    std::mt19937 rng(20261218u);
    std::normal_distribution<float> norm(0.0f, 1.0f);

    // 1. Exact E8 nearest-lattice-point test against all 240 minimal E8 root vectors.
    bool e8_exact = true;
    for (int t = 0; t < 256; ++t) {
        float x[8], q[8];
        for (int i = 0; i < 8; ++i) {
            x[i] = norm(rng) * 2.5f;
        }
        e8_quantize_vec(x, q);
        if (!is_valid_e8_point(q)) {
            e8_exact = false;
            break;
        }
        float best_d2 = 0.0f;
        for (int i = 0; i < 8; ++i) {
            best_d2 += (x[i] - q[i]) * (x[i] - q[i]);
        }
        // Check all 112 D8 root neighbors: +/-e_i +/-e_j
        for (int i = 0; i < 8 && e8_exact; ++i) {
            for (int j = i + 1; j < 8 && e8_exact; ++j) {
                for (int si : {-1, 1}) {
                    for (int sj : {-1, 1}) {
                        float d2 = 0.0f;
                        for (int k = 0; k < 8; ++k) {
                            float ck = q[k] + (k == i ? static_cast<float>(si) : 0.0f)
                                            + (k == j ? static_cast<float>(sj) : 0.0f);
                            d2 += (x[k] - ck) * (x[k] - ck);
                        }
                        if (d2 + 1e-4f < best_d2) {
                            e8_exact = false;
                        }
                    }
                }
            }
        }
        // Check all 128 half-integer E8 root neighbors: (+/-0.5)^8 with even number of minus signs
        for (int mask = 0; mask < 256 && e8_exact; ++mask) {
            int pop = 0;
            for (int b = 0; b < 8; ++b) pop += ((mask >> b) & 1);
            if (pop & 1) continue;
            float d2 = 0.0f;
            for (int k = 0; k < 8; ++k) {
                float ck = q[k] + (((mask >> k) & 1) ? -0.5f : 0.5f);
                d2 += (x[k] - ck) * (x[k] - ck);
            }
            if (d2 + 1e-4f < best_d2) {
                e8_exact = false;
            }
        }
    }

    // 2. Randomized Hadamard orthogonality & invertibility (power-of-2 and non-power-of-2).
    double rht_max_err = 0.0;
    for (int n : {16, 37, 64, 96, 150, 256}) {
        std::vector<float> orig(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) orig[static_cast<size_t>(i)] = norm(rng);
        auto signs = make_rht_signs(n, static_cast<uint64_t>(n) * 997ULL);
        auto buf = orig;
        rht_forward_inplace(buf.data(), n, signs.data());
        double n_orig = 0.0, n_rot = 0.0;
        for (int i = 0; i < n; ++i) {
            n_orig += orig[static_cast<size_t>(i)] * orig[static_cast<size_t>(i)];
            n_rot += buf[static_cast<size_t>(i)] * buf[static_cast<size_t>(i)];
        }
        rht_max_err = std::max(rht_max_err, std::fabs(n_orig - n_rot) / (n_orig + 1e-12));
        rht_inverse_inplace(buf.data(), n, signs.data());
        for (int i = 0; i < n; ++i) {
            rht_max_err = std::max(rht_max_err,
                static_cast<double>(std::fabs(orig[static_cast<size_t>(i)] - buf[static_cast<size_t>(i)])));
        }
    }

    // 3. Quality & sphere-packing gain on Gaussian & Outlier-heavy 256x256 matrices.
    const int M = 256, N = 256;
    std::vector<float> W_gauss(static_cast<size_t>(M) * N);
    std::vector<float> W_outlier(static_cast<size_t>(M) * N);
    for (int i = 0; i < M * N; ++i) {
        const float v = norm(rng);
        W_gauss[static_cast<size_t>(i)] = v;
        W_outlier[static_cast<size_t>(i)] = (i % 64 == 0) ? v * 8.0f : v;
    }

    auto sc_g = compute_metrics(W_gauss, scalar_2bit_quantize_dequant(W_gauss.data(), M, N));
    auto e8_g_mat = E8LatticeMatrix::quantize(W_gauss.data(), M, N, true);
    auto tr_g_mat = Trellis2BitMatrix::quantize(W_gauss.data(), M, N, true);
    auto e8_g = compute_metrics(W_gauss, e8_g_mat.dequantize());
    auto tr_g = compute_metrics(W_gauss, tr_g_mat.dequantize());

    auto sc_o = compute_metrics(W_outlier, scalar_2bit_quantize_dequant(W_outlier.data(), M, N));
    auto e8_o_mat = E8LatticeMatrix::quantize(W_outlier.data(), M, N, true);
    auto tr_o_mat = Trellis2BitMatrix::quantize(W_outlier.data(), M, N, true);
    auto e8_o = compute_metrics(W_outlier, e8_o_mat.dequantize());
    auto tr_o = compute_metrics(W_outlier, tr_o_mat.dequantize());

    // 4. Exact AVX-512 vs Scalar vs Dequant*x parity across aligned & non-aligned shapes.
    double max_e8_parity = 0.0;
    double max_tr_parity = 0.0;
    for (auto shape : std::vector<std::pair<int, int>>{{256, 256}, {37, 53}, {19, 29}, {64, 128}}) {
        const int r = shape.first, c = shape.second;
        std::vector<float> W(static_cast<size_t>(r) * c), x(static_cast<size_t>(c));
        for (auto & v : W) v = norm(rng);
        for (auto & v : x) v = norm(rng);
        for (bool use_rht : {false, true}) {
            auto e8m = E8LatticeMatrix::quantize(W.data(), r, c, use_rht, 777ULL, 1);
            auto trm = Trellis2BitMatrix::quantize(W.data(), r, c, use_rht, 777ULL, 1);
            auto W_e8 = e8m.dequantize();
            auto W_tr = trm.dequantize();

            std::vector<float> y_e8_sc(static_cast<size_t>(r)), y_e8_vx(static_cast<size_t>(r)), y_e8_ref(static_cast<size_t>(r));
            std::vector<float> y_tr_sc(static_cast<size_t>(r)), y_tr_vx(static_cast<size_t>(r)), y_tr_ref(static_cast<size_t>(r));
            e8m.gemv_scalar(x.data(), y_e8_sc.data());
            e8m.gemv_avx512(x.data(), y_e8_vx.data());
            fp32_gemv(W_e8.data(), x.data(), y_e8_ref.data(), r, c);

            trm.gemv_scalar(x.data(), y_tr_sc.data());
            trm.gemv_avx512(x.data(), y_tr_vx.data());
            fp32_gemv(W_tr.data(), x.data(), y_tr_ref.data(), r, c);

            for (int i = 0; i < r; ++i) {
                max_e8_parity = std::max(max_e8_parity, static_cast<double>(std::fabs(y_e8_sc[i] - y_e8_vx[i])));
                max_e8_parity = std::max(max_e8_parity, static_cast<double>(std::fabs(y_e8_sc[i] - y_e8_ref[i])));
                max_tr_parity = std::max(max_tr_parity, static_cast<double>(std::fabs(y_tr_sc[i] - y_tr_vx[i])));
                max_tr_parity = std::max(max_tr_parity, static_cast<double>(std::fabs(y_tr_sc[i] - y_tr_ref[i])));
            }
        }
    }

    // 5. GEMV latency benchmark on 2048 x 2048 (16 MiB FP32 vs 1 MiB 2-bit).
    const int BM = 2048, BN = 2048;
    std::vector<float> W_big(static_cast<size_t>(BM) * BN);
    for (auto & v : W_big) v = norm(rng) * 0.02f;
    std::vector<float> x_big(static_cast<size_t>(BN));
    for (auto & v : x_big) v = norm(rng);
    std::vector<float> y_fp32(static_cast<size_t>(BM)), y_e8(static_cast<size_t>(BM)), y_tr(static_cast<size_t>(BM));

    auto e8_big = E8LatticeMatrix::quantize(W_big.data(), BM, BN, true, 12345ULL, 1);
    auto tr_big = Trellis2BitMatrix::quantize(W_big.data(), BM, BN, true, 12345ULL, 1);

    fp32_gemv(W_big.data(), x_big.data(), y_fp32.data(), BM, BN);
    e8_big.gemv(x_big.data(), y_e8.data());
    tr_big.gemv(x_big.data(), y_tr.data());

    const int iters = 15;
    auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < iters; ++it) fp32_gemv(W_big.data(), x_big.data(), y_fp32.data(), BM, BN);
    auto t1 = std::chrono::steady_clock::now();
    for (int it = 0; it < iters; ++it) e8_big.gemv(x_big.data(), y_e8.data());
    auto t2 = std::chrono::steady_clock::now();
    for (int it = 0; it < iters; ++it) tr_big.gemv(x_big.data(), y_tr.data());
    auto t3 = std::chrono::steady_clock::now();

    const double ms_fp32 = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
    const double ms_e8 = std::chrono::duration<double, std::milli>(t2 - t1).count() / iters;
    const double ms_tr = std::chrono::duration<double, std::milli>(t3 - t2).count() / iters;

    std::printf(
        "{\"e8_exact\":%s,\"rht_max_err\":%.9e,"
        "\"e8_bpw\":%.4f,\"tr_bpw\":%.4f,"
        "\"gauss\":{\"sc_mse\":%.6f,\"sc_cos\":%.6f,\"e8_mse\":%.6f,\"e8_cos\":%.6f,\"tr_mse\":%.6f,\"tr_cos\":%.6f},"
        "\"outlier\":{\"sc_mse\":%.6f,\"sc_cos\":%.6f,\"e8_mse\":%.6f,\"e8_cos\":%.6f,\"tr_mse\":%.6f,\"tr_cos\":%.6f},"
        "\"max_e8_parity\":%.6e,\"max_tr_parity\":%.6e,"
        "\"ms_fp32\":%.4f,\"ms_e8\":%.4f,\"ms_tr\":%.4f,"
        "\"speedup_e8\":%.3f,\"speedup_tr\":%.3f,"
        "\"checksum\":%.6f}\n",
        e8_exact ? "true" : "false", rht_max_err,
        e8_big.bits_per_weight(), tr_big.bits_per_weight(),
        sc_g.mse, sc_g.cos_sim, e8_g.mse, e8_g.cos_sim, tr_g.mse, tr_g.cos_sim,
        sc_o.mse, sc_o.cos_sim, e8_o.mse, e8_o.cos_sim, tr_o.mse, tr_o.cos_sim,
        max_e8_parity, max_tr_parity,
        ms_fp32, ms_e8, ms_tr,
        ms_fp32 / ms_e8, ms_fp32 / ms_tr,
        static_cast<double>(y_fp32[0] + y_e8[0] + y_tr[0]));
    return 0;
}
"""


def _compile_and_run(extra_flags: list[str]) -> dict:
    assert shutil.which("g++") is not None, "g++ is required for C++ kernel verification"
    with tempfile.TemporaryDirectory() as tmpdir:
        src = Path(tmpdir) / "test_vq.cpp"
        exe = Path(tmpdir) / "test_vq"
        src.write_text(CPP_HARNESS, encoding="utf-8")
        cmd = [
            "g++",
            "-std=c++17",
            "-O3",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{SRC_DIR}",
            *extra_flags,
            str(src),
            "-o",
            str(exe),
        ]
        comp = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert comp.returncode == 0, f"Compile failed ({' '.join(cmd)}):\n{comp.stderr}"
        run = subprocess.run([str(exe)], capture_output=True, text=True, check=True)
        return json.loads(run.stdout.strip())


def test_native_avx512_e8_and_trellis_vq():
    """Verify exact E8 CVP, RHT orthogonality, 2-bit sphere-packing gain, AVX-512 parity, and speedup."""
    res = _compile_and_run(["-march=native"])

    assert res["e8_exact"] is True
    assert res["rht_max_err"] < 1e-5
    assert abs(res["e8_bpw"] - 2.0) < 1e-6
    assert abs(res["tr_bpw"] - 2.0) < 1e-6

    # Gaussian sphere-packing gain: E8P and Trellis beat scalar 2-bit at identical 2.0 bpw.
    g = res["gauss"]
    assert g["e8_mse"] < g["sc_mse"] * 0.82, f"Expected >18% MSE reduction on Gaussian: {g}"
    assert g["e8_cos"] > g["sc_cos"] + 0.010, f"Expected higher cosine on Gaussian: {g}"
    assert g["tr_mse"] < g["sc_mse"] * 0.85, f"Expected >15% MSE reduction for Trellis on Gaussian: {g}"
    assert g["tr_cos"] > g["sc_cos"] + 0.010, f"Expected higher Trellis cosine on Gaussian: {g}"

    # Outlier-heavy matrices: Hadamard incoherence + VQ yields dramatic MSE reduction.
    o = res["outlier"]
    assert o["e8_mse"] < o["sc_mse"] * 0.35, f"Expected >65% MSE reduction on outliers: {o}"
    assert o["e8_cos"] > o["sc_cos"] + 0.15, f"Expected large cosine gain on outliers: {o}"
    assert o["tr_mse"] < o["sc_mse"] * 0.35, f"Expected >65% Trellis MSE reduction on outliers: {o}"

    # Exact AVX-512 vs scalar vs dequant*x parity across aligned and odd shapes.
    assert res["max_e8_parity"] < 1e-4, f"E8 parity drift too large: {res['max_e8_parity']}"
    assert res["max_tr_parity"] < 1e-4, f"Trellis parity drift too large: {res['max_tr_parity']}"

    # Real GEMV speedup vs FP32 on native Xeon AVX-512.
    assert res["speedup_e8"] > 1.5, f"Expected E8P AVX-512 speedup > 1.5x, got {res['speedup_e8']}"
    assert res["speedup_tr"] > 1.5, f"Expected Trellis AVX-512 speedup > 1.5x, got {res['speedup_tr']}"


def test_portable_scalar_fallback_build():
    """Verify portable scalar-only build (-mno-avx512f) compiles with -Werror and passes all checks."""
    res = _compile_and_run(["-mno-avx512f"])

    assert res["e8_exact"] is True
    assert res["rht_max_err"] < 1e-5
    assert res["max_e8_parity"] < 1e-4
    assert res["max_tr_parity"] < 1e-4
    assert res["gauss"]["e8_mse"] < res["gauss"]["sc_mse"] * 0.82
    assert res["outlier"]["e8_mse"] < res["outlier"]["sc_mse"] * 0.35


def test_hiergen_opt_in_hook_surface():
    """Verify LearnedHierarchy exposes the opt-in VQ hook while keeping FP32 default unchanged."""
    text = HIERGEN_HEADER.read_text(encoding="utf-8")
    assert '#include "photon_e8_trellis_vq.h"' in text
    assert "enum class VqMode" in text
    assert "VqMode vq_mode = VqMode::None;" in text
    assert "void enable_vq(" in text
    assert "void disable_vq(" in text
    assert "size_t vq_weight_bytes() const" in text
    assert "multiply_opt(" in text
    assert VQ_HEADER.exists()
