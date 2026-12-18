"""Tests and AVX-512 benchmarks for TEAL + PowerInfer dynamic activation & channel sparsity."""

from __future__ import annotations

import json
import pathlib
import subprocess
import tempfile
import textwrap

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
HEADER_PATH = SRC_DIR / "photon_dynamic_sparsity.h"
HIERGEN_PATH = SRC_DIR / "hiergen_model.h"


def _compile_and_run(cpp_source: str, extra_flags: list[str]) -> dict:
    with tempfile.TemporaryDirectory(prefix="photon_teal_") as tmp:
        tmp_path = pathlib.Path(tmp)
        src_file = tmp_path / "harness.cpp"
        bin_file = tmp_path / "harness"
        src_file.write_text(cpp_source, encoding="utf-8")
        cmd = [
            "g++",
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{SRC_DIR}",
            *extra_flags,
            str(src_file),
            "-o",
            str(bin_file),
        ]
        comp = subprocess.run(cmd, capture_output=True, text=True)
        assert comp.returncode == 0, f"Compilation failed:\nSTDOUT:\n{comp.stdout}\nSTDERR:\n{comp.stderr}"
        run = subprocess.run([str(bin_file)], capture_output=True, text=True)
        assert run.returncode == 0, f"Binary failed:\nSTDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}"
        return json.loads(run.stdout.strip())


PARITY_CPP = textwrap.dedent(r"""
#include "photon_dynamic_sparsity.h"
#include <cmath>
#include <iostream>
#include <random>
#include <vector>

static std::vector<float> ref_gemv(const std::vector<float> & W, size_t M, size_t K, const std::vector<float> & x) {
    std::vector<float> y(M, 0.0f);
    for (size_t i = 0; i < M; ++i) {
        double acc = 0.0;
        for (size_t j = 0; j < K; ++j) {
            acc += static_cast<double>(W[i * K + j]) * static_cast<double>(x[j]);
        }
        y[i] = static_cast<float>(acc);
    }
    return y;
}

static float max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    float mx = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        mx = std::max(mx, std::fabs(a[i] - b[i]));
    }
    return mx;
}

int main() {
    using namespace photon_sparsity;
    std::mt19937 rng(12345);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    // Non-multiple-of-16 dimensions to exercise AVX-512 / AVX2 / scalar tail paths.
    const size_t in_dim = 197;
    const size_t out_dim = 339;
    const size_t rank = 53;

    std::vector<float> W_down(rank * in_dim);
    std::vector<float> W_up(out_dim * rank);
    std::vector<float> x(in_dim);
    for (float & v : W_down) v = dist(rng) * 0.1f;
    for (float & v : W_up) v = dist(rng) * 0.1f;
    for (float & v : x) v = dist(rng);

    // Reference dense forward: y = W_up @ silu(W_down @ x)
    std::vector<float> hidden_lin = ref_gemv(W_down, rank, in_dim, x);
    std::vector<float> hidden_silu = hidden_lin;
    for (float & v : hidden_silu) v = detail::silu_scalar(v);
    const std::vector<float> y_ref_silu = ref_gemv(W_up, out_dim, rank, hidden_silu);
    const std::vector<float> y_ref_lin = ref_gemv(W_up, out_dim, rank, hidden_lin);

    ColumnSkipSparseUpMatrix up(W_up.data(), out_dim, rank);
    std::vector<float> y_dense(out_dim), y_sparse_null(out_dim), y_sparse_zero_tau(out_dim), y_sparse_unif(out_dim);
    std::vector<float> zero_tau(rank, 0.0f);

    up.gemv_dense(hidden_silu.data(), y_dense.data());
    auto st_null = up.gemv_sparse(hidden_silu.data(), nullptr, y_sparse_null.data());
    auto st_zero = up.gemv_sparse(hidden_silu.data(), zero_tau.data(), y_sparse_zero_tau.data());
    auto st_unif = up.gemv_sparse_uniform(hidden_silu.data(), 0.0f, y_sparse_unif.data());

    // Exact zero-skip parity when 50% of activations are literal 0.0f.
    std::vector<float> half_zero = hidden_silu;
    for (size_t j = 0; j < rank; j += 2) half_zero[j] = 0.0f;
    const std::vector<float> y_ref_half = ref_gemv(W_up, out_dim, rank, half_zero);
    std::vector<float> y_sparse_half(out_dim);
    auto st_half = up.gemv_sparse(half_zero.data(), zero_tau.data(), y_sparse_half.data());

    // HotColdNeuronPartitioner exact parity at tau = 0 (both SiLU and linear, partial m_out + scale).
    DynamicSparsityConfig cfg;
    cfg.hot_fraction = 0.3f;
    cfg.predictor_rank = 8;
    cfg.skip_cold_down = true;  // Must still be exact when tau == 0!

    HotColdNeuronPartitioner part_silu;
    part_silu.build(W_down.data(), in_dim, W_up.data(), out_dim, rank, true, {}, zero_tau, cfg);
    std::vector<float> y_part_silu(out_dim);
    auto st_part = part_silu.forward(x.data(), y_part_silu.data());

    const size_t sub_m = 173;
    const float scale = 2.5f;
    std::vector<float> y_part_sub(sub_m);
    part_silu.forward(x.data(), y_part_sub.data(), sub_m, scale);
    std::vector<float> y_ref_sub(sub_m);
    for (size_t i = 0; i < sub_m; ++i) y_ref_sub[i] = y_ref_silu[i] * scale;

    HotColdNeuronPartitioner part_lin;
    part_lin.build(W_down.data(), in_dim, W_up.data(), out_dim, rank, false, {}, zero_tau, cfg);
    std::vector<float> y_part_lin(out_dim);
    part_lin.forward(x.data(), y_part_lin.data());

    std::cout << "{"
              << "\"isa\":\"" << detail::active_simd_isa() << "\","
              << "\"err_dense\":" << max_abs_diff(y_ref_silu, y_dense) << ","
              << "\"err_sparse_null\":" << max_abs_diff(y_ref_silu, y_sparse_null) << ","
              << "\"err_sparse_zero_tau\":" << max_abs_diff(y_ref_silu, y_sparse_zero_tau) << ","
              << "\"err_sparse_unif\":" << max_abs_diff(y_ref_silu, y_sparse_unif) << ","
              << "\"err_half_zero\":" << max_abs_diff(y_ref_half, y_sparse_half) << ","
              << "\"half_skipped\":" << st_half.skipped_channels << ","
              << "\"err_part_silu\":" << max_abs_diff(y_ref_silu, y_part_silu) << ","
              << "\"err_part_sub\":" << max_abs_diff(y_ref_sub, y_part_sub) << ","
              << "\"err_part_lin\":" << max_abs_diff(y_ref_lin, y_part_lin) << ","
              << "\"part_down_skipped\":" << st_part.down_rows_skipped << ","
              << "\"active_null\":" << st_null.active_channels << ","
              << "\"active_zero\":" << st_zero.active_channels << ","
              << "\"active_unif\":" << st_unif.active_channels
              << "}\n";
    return 0;
}
""")


TEAL_AND_POWERINFER_CPP = textwrap.dedent(r"""
#include "photon_dynamic_sparsity.h"
#include <cmath>
#include <iostream>
#include <random>
#include <vector>

static double cosine_sim(const std::vector<float> & a, const std::vector<float> & b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
}

int main() {
    using namespace photon_sparsity;
    std::mt19937 rng(20261218);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    const size_t in_dim = 512;
    const size_t out_dim = 2048;
    const size_t rank = 128;

    // Power-law skewed channel scales (PowerInfer insight): first 32 channels are hot
    // (larger gain), remaining 96 channels are colder with low-rank structure.
    std::vector<float> W_down(rank * in_dim);
    std::vector<float> W_up(out_dim * rank);

    // Construct low-rank + small-residual cold W_down so the PowerInfer sketch predictor
    // has realistic predictive power, matching LLM MLP subspace structure.
    const size_t true_subspace = 8;
    std::vector<float> basis(true_subspace * in_dim);
    for (float & v : basis) v = dist(rng) / std::sqrt(static_cast<float>(in_dim));

    for (size_t j = 0; j < rank; ++j) {
        const bool is_hot = (j < 32);
        if (is_hot) {
            for (size_t d = 0; d < in_dim; ++d) {
                W_down[j * in_dim + d] = dist(rng) * (2.5f / std::sqrt(static_cast<float>(in_dim)));
            }
        } else {
            // Cold channel: mostly in 8D subspace + small noise, lower magnitude.
            std::vector<float> coeff(true_subspace);
            for (float & c : coeff) c = dist(rng) * 0.20f;
            for (size_t d = 0; d < in_dim; ++d) {
                float val = dist(rng) * (0.08f / std::sqrt(static_cast<float>(in_dim)));
                for (size_t k = 0; k < true_subspace; ++k) {
                    val += coeff[k] * basis[k * in_dim + d];
                }
                W_down[j * in_dim + d] = val;
            }
        }
    }
    for (size_t i = 0; i < out_dim; ++i) {
        for (size_t j = 0; j < rank; ++j) {
            W_up[i * rank + j] = dist(rng) / std::sqrt(static_cast<float>(rank));
        }
    }

    ColumnSkipSparseUpMatrix up(W_up.data(), out_dim, rank);

    // 1. Calibrate TEAL thresholds on 256 streaming samples (test reservoir with cap 192).
    TealThresholdCalibrator cal(rank, 192);
    std::vector<float> x(in_dim);
    std::vector<float> act(rank);
    for (int s = 0; s < 256; ++s) {
        for (float & v : x) v = dist(rng);
        for (size_t j = 0; j < rank; ++j) {
            act[j] = detail::silu_scalar(detail::dot_f32(W_down.data() + j * in_dim, x.data(), in_dim));
        }
        cal.observe(act);
    }

    const auto tau_per_chan = cal.compute_thresholds(0.50f);
    const float tau_global = cal.compute_global_threshold(0.50f);
    const auto tau_weighted = cal.compute_weighted_thresholds(0.50f, up.col_norms());
    const auto hotness = cal.channel_hotness(tau_weighted);

    // 2. Evaluate on 64 held-out test vectors.
    double cos_per_chan = 0.0, sp_per_chan = 0.0;
    double cos_global = 0.0, sp_global = 0.0;
    double cos_weighted = 0.0, sp_weighted = 0.0;
    double cos_powerinfer = 0.0, sp_powerinfer = 0.0, down_skip_powerinfer = 0.0;

    DynamicSparsityConfig pi_cfg;
    pi_cfg.target_sparsity = 0.50f;
    pi_cfg.hot_fraction = 0.25f;
    pi_cfg.predictor_rank = 8;
    pi_cfg.predictor_margin = 0.50f;
    pi_cfg.skip_cold_down = true;

    HotColdNeuronPartitioner partitioner;
    partitioner.build(W_down.data(), in_dim, W_up.data(), out_dim, rank, true,
                      hotness, tau_weighted, pi_cfg);

    // Check how many of the true top-32 hot channels landed in the hot partition [0, n_hot).
    size_t true_hot_in_hot_part = 0;
    for (size_t idx = 0; idx < partitioner.n_hot(); ++idx) {
        if (partitioner.permutation()[idx] < 32) {
            ++true_hot_in_hot_part;
        }
    }

    std::vector<float> y_dense(out_dim), y_pc(out_dim), y_gl(out_dim), y_wt(out_dim), y_pi(out_dim);
    const int n_eval = 64;
    for (int t = 0; t < n_eval; ++t) {
        for (float & v : x) v = dist(rng);
        for (size_t j = 0; j < rank; ++j) {
            act[j] = detail::silu_scalar(detail::dot_f32(W_down.data() + j * in_dim, x.data(), in_dim));
        }
        up.gemv_dense(act.data(), y_dense.data());

        auto st_pc = up.gemv_sparse(act.data(), tau_per_chan.data(), y_pc.data());
        auto st_gl = up.gemv_sparse_uniform(act.data(), tau_global, y_gl.data());
        auto st_wt = up.gemv_sparse(act.data(), tau_weighted.data(), y_wt.data());
        auto st_pi = partitioner.forward(x.data(), y_pi.data());

        cos_per_chan += cosine_sim(y_dense, y_pc);
        sp_per_chan += st_pc.sparsity_ratio();
        cos_global += cosine_sim(y_dense, y_gl);
        sp_global += st_gl.sparsity_ratio();
        cos_weighted += cosine_sim(y_dense, y_wt);
        sp_weighted += st_wt.sparsity_ratio();
        cos_powerinfer += cosine_sim(y_dense, y_pi);
        sp_powerinfer += st_pi.sparsity_ratio();
        down_skip_powerinfer += st_pi.down_skip_ratio();
    }

    std::cout << "{"
              << "\"samples_observed\":" << cal.samples_observed() << ","
              << "\"cos_per_chan\":" << (cos_per_chan / n_eval) << ","
              << "\"sp_per_chan\":" << (sp_per_chan / n_eval) << ","
              << "\"cos_global\":" << (cos_global / n_eval) << ","
              << "\"sp_global\":" << (sp_global / n_eval) << ","
              << "\"cos_weighted\":" << (cos_weighted / n_eval) << ","
              << "\"sp_weighted\":" << (sp_weighted / n_eval) << ","
              << "\"cos_powerinfer\":" << (cos_powerinfer / n_eval) << ","
              << "\"sp_powerinfer\":" << (sp_powerinfer / n_eval) << ","
              << "\"down_skip_powerinfer\":" << (down_skip_powerinfer / n_eval) << ","
              << "\"n_hot\":" << partitioner.n_hot() << ","
              << "\"true_hot_in_hot_part\":" << true_hot_in_hot_part
              << "}\n";
    return 0;
}
""")


BENCH_CPP = textwrap.dedent(r"""
#include "photon_dynamic_sparsity.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <functional>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>

static double bench_us(std::function<void()> fn, int warmup, int iters) {
    for (int i = 0; i < warmup; ++i) fn();
    std::vector<double> samples;
    samples.reserve(iters);
    for (int i = 0; i < iters; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        fn();
        const auto t1 = std::chrono::steady_clock::now();
        samples.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];  // median us
}

int main() {
    using namespace photon_sparsity;
    std::mt19937 rng(777);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    // Realistic PHOTON converter_up shape: prefix=8, width=2048 => M=16384, rank=256 (16 MB > L2).
    const size_t M = 16384;
    const size_t rank = 256;

    std::vector<float> W_up(M * rank);
    for (float & v : W_up) v = dist(rng) * 0.05f;
    ColumnSkipSparseUpMatrix up(W_up.data(), M, rank);

    // Build activation vector with exact SiLU distribution and calibrate thresholds.
    TealThresholdCalibrator cal(rank, 512);
    std::vector<float> act(rank);
    for (int s = 0; s < 256; ++s) {
        for (size_t j = 0; j < rank; ++j) act[j] = detail::silu_scalar(dist(rng));
        cal.observe(act);
    }
    for (size_t j = 0; j < rank; ++j) act[j] = detail::silu_scalar(dist(rng));

    std::vector<float> out(M, 0.0f);
    volatile float sink = 0.0f;

    // 1. Stock row-major std::inner_product baseline (LearnedHierarchy::multiply).
    const double us_stock_rowmajor = bench_us([&]() {
        for (size_t i = 0; i < M; ++i) {
            out[i] = std::inner_product(act.begin(), act.end(), W_up.begin() + i * rank, 0.0f);
        }
        sink = out[0];
    }, 3, 15);

    // 2. AVX-512 dense column-major 4-col unrolled AXPY (0% sparsity baseline).
    const double us_avx512_dense = bench_us([&]() {
        up.gemv_dense(act.data(), out.data());
        sink = out[0];
    }, 10, 60);

    auto measure_sparsity = [&](float target_s) {
        const float tau = cal.compute_global_threshold(target_s);
        SparsityStats st;
        const double us = bench_us([&]() {
            st = up.gemv_sparse_uniform(act.data(), tau, out.data());
            sink = out[0];
        }, 10, 60);
        return std::pair<double, double>{us, st.sparsity_ratio()};
    };

    const auto [us_40, sp_40] = measure_sparsity(0.40f);
    const auto [us_50, sp_50] = measure_sparsity(0.50f);
    const auto [us_60, sp_60] = measure_sparsity(0.60f);
    const auto [us_70, sp_70] = measure_sparsity(0.70f);
    (void)sink;

    std::cout << "{"
              << "\"isa\":\"" << detail::active_simd_isa() << "\","
              << "\"M\":" << M << ","
              << "\"rank\":" << rank << ","
              << "\"us_stock_rowmajor\":" << us_stock_rowmajor << ","
              << "\"us_avx512_dense\":" << us_avx512_dense << ","
              << "\"us_40\":" << us_40 << ",\"sp_40\":" << sp_40 << ","
              << "\"us_50\":" << us_50 << ",\"sp_50\":" << sp_50 << ","
              << "\"us_60\":" << us_60 << ",\"sp_60\":" << sp_60 << ","
              << "\"us_70\":" << us_70 << ",\"sp_70\":" << sp_70 << ","
              << "\"speedup_40_vs_dense\":" << (us_avx512_dense / us_40) << ","
              << "\"speedup_50_vs_dense\":" << (us_avx512_dense / us_50) << ","
              << "\"speedup_60_vs_dense\":" << (us_avx512_dense / us_60) << ","
              << "\"speedup_70_vs_dense\":" << (us_avx512_dense / us_70) << ","
              << "\"speedup_50_vs_stock\":" << (us_stock_rowmajor / us_50)
              << "}\n";
    return 0;
}
""")


@pytest.mark.parametrize(
    "label,flags",
    [
        ("portable_scalar", ["-O2", "-mno-avx", "-mno-avx2", "-mno-avx512f"]),
        ("native_simd", ["-O3", "-march=native"]),
    ],
)
def test_exact_parity_at_tau_zero(label: str, flags: list[str]) -> None:
    res = _compile_and_run(PARITY_CPP, flags)
    assert res["err_dense"] < 1e-5, f"{label}: {res}"
    assert res["err_sparse_null"] < 1e-5, f"{label}: {res}"
    assert res["err_sparse_zero_tau"] < 1e-5, f"{label}: {res}"
    assert res["err_sparse_unif"] < 1e-5, f"{label}: {res}"
    assert res["err_half_zero"] < 1e-5, f"{label}: {res}"
    assert res["half_skipped"] >= 26, f"{label}: expected exact zero-skip on half of 53 channels, got {res}"
    assert res["err_part_silu"] < 1e-5, f"{label}: {res}"
    assert res["err_part_sub"] < 1e-5, f"{label}: {res}"
    assert res["err_part_lin"] < 1e-5, f"{label}: {res}"
    assert res["part_down_skipped"] == 0, f"{label}: tau=0 must never skip down rows"


def test_teal_calibrator_and_powerinfer_accuracy_at_50pct_sparsity() -> None:
    res = _compile_and_run(TEAL_AND_POWERINFER_CPP, ["-O3", "-march=native"])
    print("\n[W1-04 TEAL+PowerInfer Accuracy]", json.dumps(res, indent=2))
    assert res["samples_observed"] == 256
    # Global and column-norm weighted TEAL at 50% sparsity preserve > 0.99 cosine similarity.
    assert 0.42 <= res["sp_global"] <= 0.58, res
    assert 0.42 <= res["sp_weighted"] <= 0.58, res
    assert 0.42 <= res["sp_per_chan"] <= 0.58, res
    assert res["cos_global"] > 0.99, res
    assert res["cos_weighted"] > 0.99, res
    assert res["cos_per_chan"] > 0.95, res
    # PowerInfer hot/cold partitioner captures the true hot channels and skips cold down rows
    # while retaining > 0.99 cosine similarity.
    assert res["n_hot"] == 32
    assert res["true_hot_in_hot_part"] >= 28, res
    assert res["down_skip_powerinfer"] > 0.20, res
    assert res["cos_powerinfer"] > 0.99, res


def test_avx512_wall_clock_speedup() -> None:
    res = _compile_and_run(BENCH_CPP, ["-O3", "-march=native"])
    print("\n[W1-04 TEAL AVX-512 Benchmark]", json.dumps(res, indent=2))
    assert res["sp_40"] >= 0.30 and res["sp_50"] >= 0.40 and res["sp_70"] >= 0.60, res
    # Verify real wall-clock speedup over dense SIMD at 50% and 70% sparsity.
    assert res["speedup_50_vs_dense"] >= 1.35, f"Expected >=1.35x speedup at 50% sparsity: {res}"
    assert res["speedup_70_vs_dense"] >= 1.85, f"Expected >=1.85x speedup at 70% sparsity: {res}"
    assert res["speedup_50_vs_stock"] >= 3.0, f"Expected >=3.0x speedup vs stock row-major: {res}"


def test_hiergen_model_opt_in_hook_defaults_off() -> None:
    text = HIERGEN_PATH.read_text(encoding="utf-8")
    assert '#include "photon_dynamic_sparsity.h"' in text
    assert "bool dynamic_sparsity_enabled_ = false;" in text
    assert "void enable_dynamic_sparsity(" in text
    assert "void disable_dynamic_sparsity()" in text
    assert "void set_dynamic_sparsity_thresholds(" in text
    assert "photon_sparsity::SparsityStats last_sparsity_stats() const" in text
