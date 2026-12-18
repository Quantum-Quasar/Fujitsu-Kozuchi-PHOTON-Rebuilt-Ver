"""Tests and C++ AVX-512 benchmarks for Monarch / Butterfly O(d * sqrt(d)) matmul."""
from __future__ import annotations

import json
import pathlib
import subprocess
import tempfile

import numpy as np
import pytest

from photon_adapter.monarch_linear import (
    MonarchChainProjection,
    MonarchProjection,
    choose_balanced_factors,
    factorize_sidecar_dict,
    factorize_sidecar_matrix,
    project_to_monarch,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"

CPP_HARNESS = r"""
#include "photon_monarch_matmul.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <random>
#include <vector>

using namespace photon::monarch;

static float max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    float err = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        err = std::max(err, std::fabs(a[i] - b[i]));
    }
    return err;
}

static MonarchMatrix make_random_monarch(const MonarchConfig & cfg, std::mt19937 & rng) {
    std::normal_distribution<float> dist_r(0.0f, 1.0f / std::sqrt(static_cast<float>(cfg.b2)));
    std::normal_distribution<float> dist_l(0.0f, 1.0f / std::sqrt(static_cast<float>(cfg.b1)));
    MonarchMatrix m(cfg);
    for (float & v : m.R) v = dist_r(rng);
    for (float & v : m.L) v = dist_l(rng);
    return m;
}

static std::vector<float> make_random_vec(size_t n, std::mt19937 & rng) {
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> v(n);
    for (float & x : v) x = dist(rng);
    return v;
}

int main() {
    std::mt19937 rng(42);
    MonarchWorkspace ws;

    const std::vector<std::pair<int, int>> square_dims = {
        {8, 8},      // d = 64
        {12, 12},    // d = 144 (non-multiple-of-16 tail test)
        {16, 16},    // d = 256
        {32, 32},    // d = 1024
        {48, 48},    // d = 2304 (Gemma-2-2B width)
    };

    float worst_matvec_err = 0.0f;
    float worst_scalar_err = 0.0f;
    float worst_gemm_err = 0.0f;

    for (const auto & [b1, b2] : square_dims) {
        const MonarchConfig cfg(b1, b2);
        const int d = cfg.d_in();
        const MonarchMatrix m = make_random_monarch(cfg, rng);
        const std::vector<float> W = m.materialize_dense();

        // Single-vector matvec check (AVX-512 vs dense & scalar vs dense)
        const std::vector<float> x = make_random_vec(static_cast<size_t>(d), rng);
        std::vector<float> y_dense(d), y_fast(d), y_scalar(d);
        dense_matvec(W.data(), x.data(), y_dense.data(), d, d);
        m.matvec(x.data(), y_fast.data(), ws);
        m.matvec_scalar(x.data(), y_scalar.data(), ws);

        const float err_fast = max_abs_diff(y_dense, y_fast);
        const float err_scalar = max_abs_diff(y_dense, y_scalar);
        worst_matvec_err = std::max(worst_matvec_err, err_fast);
        worst_scalar_err = std::max(worst_scalar_err, err_scalar);
        if (err_fast >= 1e-5f || err_scalar >= 1e-5f) {
            std::fprintf(stderr, "FAIL matvec d=%d fast=%g scalar=%g\n", d, err_fast, err_scalar);
            return 1;
        }

        // Zero-allocation check on pre-sized workspace
        const float * ptr_before = ws.u_t.data();
        m.matvec(x.data(), y_fast.data(), ws);
        if (ws.u_t.data() != ptr_before) {
            std::fprintf(stderr, "FAIL workspace reallocated on matvec d=%d\n", d);
            return 1;
        }

        // Batched GEMM check (batch=7 covers 4-tile + 3-tail)
        const int batch = 7;
        const std::vector<float> X = make_random_vec(static_cast<size_t>(batch) * d, rng);
        std::vector<float> Y_dense(static_cast<size_t>(batch) * d);
        std::vector<float> Y_fast(static_cast<size_t>(batch) * d);
        dense_gemm(W.data(), X.data(), Y_dense.data(), batch, d, d);
        m.gemm(X.data(), Y_fast.data(), batch, ws);
        const float err_gemm = max_abs_diff(Y_dense, Y_fast);
        worst_gemm_err = std::max(worst_gemm_err, err_gemm);
        if (err_gemm >= 1e-5f) {
            std::fprintf(stderr, "FAIL gemm d=%d err=%g\n", d, err_gemm);
            return 1;
        }
    }

    // Rectangular Monarch test: d_in = 16*16=256 -> d_out = 8*16=128
    {
        const MonarchConfig rcfg(16, 16, 8, 16);
        const MonarchMatrix rm = make_random_monarch(rcfg, rng);
        const std::vector<float> W = rm.materialize_dense();
        const std::vector<float> x = make_random_vec(rcfg.d_in(), rng);
        std::vector<float> y_dense(rcfg.d_out()), y_fast(rcfg.d_out());
        dense_matvec(W.data(), x.data(), y_dense.data(), rcfg.d_out(), rcfg.d_in());
        rm.matvec(x.data(), y_fast.data(), ws);
        const float err = max_abs_diff(y_dense, y_fast);
        if (err >= 1e-5f) {
            std::fprintf(stderr, "FAIL rectangular matvec err=%g\n", err);
            return 1;
        }
    }

    // Multi-stage MonarchChain (K=3 stages, d=256)
    float chain_err = 0.0f;
    {
        MonarchChain chain;
        for (int s = 0; s < 3; ++s) {
            chain.add_stage(make_random_monarch(MonarchConfig(16, 16), rng));
        }
        const std::vector<float> W_chain = chain.materialize_dense();
        const int batch = 5;
        const std::vector<float> X = make_random_vec(static_cast<size_t>(batch) * 256, rng);
        std::vector<float> Y_dense(static_cast<size_t>(batch) * 256);
        std::vector<float> Y_chain(static_cast<size_t>(batch) * 256);
        dense_gemm(W_chain.data(), X.data(), Y_dense.data(), batch, 256, 256);
        chain.gemm(X.data(), Y_chain.data(), batch, ws);
        chain_err = max_abs_diff(Y_dense, Y_chain);
        if (chain_err >= 1e-5f) {
            std::fprintf(stderr, "FAIL chain gemm err=%g\n", chain_err);
            return 1;
        }
    }

    // Rank-r MonarchRankR (r=3, d=256)
    float rank_r_err = 0.0f;
    {
        MonarchRankR mr;
        for (int s = 0; s < 3; ++s) {
            mr.add_component(make_random_monarch(MonarchConfig(16, 16), rng));
        }
        const std::vector<float> W_mr = mr.materialize_dense();
        const int batch = 5;
        const std::vector<float> X = make_random_vec(static_cast<size_t>(batch) * 256, rng);
        std::vector<float> Y_dense(static_cast<size_t>(batch) * 256);
        std::vector<float> Y_mr(static_cast<size_t>(batch) * 256);
        dense_gemm(W_mr.data(), X.data(), Y_dense.data(), batch, 256, 256);
        mr.gemm(X.data(), Y_mr.data(), batch, ws);
        rank_r_err = max_abs_diff(Y_dense, Y_mr);
        if (rank_r_err >= 1e-5f) {
            std::fprintf(stderr, "FAIL rank-r gemm err=%g\n", rank_r_err);
            return 1;
        }
    }

    // Benchmark d = 2304 (48 x 48 blocks) matvec & batched GEMM (B=16)
    const MonarchConfig bcfg(48, 48);
    const int d = bcfg.d_in();
    const MonarchMatrix bm = make_random_monarch(bcfg, rng);
    const std::vector<float> W_bench = bm.materialize_dense();
    const std::vector<float> x_bench = make_random_vec(d, rng);
    std::vector<float> y_bench_dense(d), y_bench_monarch(d);

    // Warmup
    for (int i = 0; i < 20; ++i) {
        dense_matvec(W_bench.data(), x_bench.data(), y_bench_dense.data(), d, d);
        bm.matvec(x_bench.data(), y_bench_monarch.data(), ws);
    }

    const int mv_iters = 400;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < mv_iters; ++i) {
        dense_matvec(W_bench.data(), x_bench.data(), y_bench_dense.data(), d, d);
    }
    const auto t1 = std::chrono::steady_clock::now();
    for (int i = 0; i < mv_iters; ++i) {
        bm.matvec(x_bench.data(), y_bench_monarch.data(), ws);
    }
    const auto t2 = std::chrono::steady_clock::now();

    const double dense_mv_us =
        std::chrono::duration<double, std::micro>(t1 - t0).count() / mv_iters;
    const double monarch_mv_us =
        std::chrono::duration<double, std::micro>(t2 - t1).count() / mv_iters;

    const int B = 16;
    const std::vector<float> X_bench = make_random_vec(static_cast<size_t>(B) * d, rng);
    std::vector<float> Y_bench_dense(static_cast<size_t>(B) * d);
    std::vector<float> Y_bench_monarch(static_cast<size_t>(B) * d);

    for (int i = 0; i < 10; ++i) {
        dense_gemm(W_bench.data(), X_bench.data(), Y_bench_dense.data(), B, d, d);
        bm.gemm(X_bench.data(), Y_bench_monarch.data(), B, ws);
    }

    const int gemm_iters = 100;
    const auto g0 = std::chrono::steady_clock::now();
    for (int i = 0; i < gemm_iters; ++i) {
        dense_gemm(W_bench.data(), X_bench.data(), Y_bench_dense.data(), B, d, d);
    }
    const auto g1 = std::chrono::steady_clock::now();
    for (int i = 0; i < gemm_iters; ++i) {
        bm.gemm(X_bench.data(), Y_bench_monarch.data(), B, ws);
    }
    const auto g2 = std::chrono::steady_clock::now();

    const double dense_gemm_us =
        std::chrono::duration<double, std::micro>(g1 - g0).count() / gemm_iters;
    const double monarch_gemm_us =
        std::chrono::duration<double, std::micro>(g2 - g1).count() / gemm_iters;

    const double compression =
        static_cast<double>(bcfg.dense_param_count()) / static_cast<double>(bcfg.param_count());

    std::printf(
        "{\"avx512\": %s, \"worst_matvec_err\": %.9g, \"worst_scalar_err\": %.9g, "
        "\"worst_gemm_err\": %.9g, \"chain_err\": %.9g, \"rank_r_err\": %.9g, "
        "\"dense_params\": %zu, \"monarch_params\": %zu, \"param_compression\": %.4f, "
        "\"dense_mv_us\": %.3f, \"monarch_mv_us\": %.3f, \"mv_speedup\": %.3f, "
        "\"dense_gemm_us\": %.3f, \"monarch_gemm_us\": %.3f, \"gemm_speedup\": %.3f}\n",
        avx512_enabled() ? "true" : "false",
        worst_matvec_err,
        worst_scalar_err,
        worst_gemm_err,
        chain_err,
        rank_r_err,
        bcfg.dense_param_count(),
        bcfg.param_count(),
        compression,
        dense_mv_us,
        monarch_mv_us,
        dense_mv_us / monarch_mv_us,
        dense_gemm_us,
        monarch_gemm_us,
        dense_gemm_us / monarch_gemm_us);
    return 0;
}
"""


def _compile_and_run_cpp(extra_flags: list[str] | None = None) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        src = pathlib.Path(tmp) / "test_monarch.cpp"
        exe = pathlib.Path(tmp) / "test_monarch"
        src.write_text(CPP_HARNESS, encoding="utf-8")
        cmd = [
            "g++",
            "-std=c++17",
            "-O3",
            "-march=native",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{SRC_DIR}",
            str(src),
            "-o",
            str(exe),
        ]
        if extra_flags:
            cmd.extend(extra_flags)
        comp = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert comp.returncode == 0, f"g++ failed:\n{comp.stderr}"
        run = subprocess.run([str(exe)], capture_output=True, text=True, check=False)
        assert run.returncode == 0, f"C++ test binary failed:\n{run.stderr}\n{run.stdout}"
        return json.loads(run.stdout.strip())


def test_cpp_avx512_equivalence_and_benchmark():
    stats = _compile_and_run_cpp()
    assert stats["worst_matvec_err"] < 1e-5
    assert stats["worst_scalar_err"] < 1e-5
    assert stats["worst_gemm_err"] < 1e-5
    assert stats["chain_err"] < 1e-5
    assert stats["rank_r_err"] < 1e-5
    assert stats["dense_params"] == 2304 * 2304
    assert stats["monarch_params"] == 2304 * 96
    assert abs(stats["param_compression"] - 24.0) < 1e-6
    assert stats["mv_speedup"] > 3.0, f"Expected >3x matvec speedup, got {stats}"
    assert stats["gemm_speedup"] > 3.0, f"Expected >3x GEMM speedup, got {stats}"


def test_cpp_scalar_fallback_compilation_and_equivalence():
    stats = _compile_and_run_cpp(extra_flags=["-mno-avx512f"])
    assert stats["avx512"] is False
    assert stats["worst_matvec_err"] < 1e-5
    assert stats["worst_gemm_err"] < 1e-5
    assert stats["chain_err"] < 1e-5
    assert stats["rank_r_err"] < 1e-5


@pytest.mark.parametrize("d,b1,b2", [(64, 8, 8), (256, 16, 16), (1024, 32, 32), (2304, 48, 48)])
def test_python_monarch_forward_matches_dense(d: int, b1: int, b2: int):
    rng = np.random.default_rng(100 + d)
    proj = MonarchProjection.random(b1, b2, dtype=np.float32, rng=rng)
    bias = rng.standard_normal(d).astype(np.float32)
    proj_b = MonarchProjection(proj.R, proj.L, bias=bias)
    W = proj.to_dense()

    x1 = rng.standard_normal(d).astype(np.float32)
    x2 = rng.standard_normal((5, d)).astype(np.float32)
    x3 = rng.standard_normal((2, 3, d)).astype(np.float32)

    assert np.max(np.abs(proj(x1) - x1 @ W.T)) < 1e-5
    assert np.max(np.abs(proj(x2) - x2 @ W.T)) < 1e-5
    assert np.max(np.abs(proj_b(x3) - (x3 @ W.T + bias))) < 1e-5
    assert proj.compression_ratio() == pytest.approx(d / (b1 + b2))
    assert proj.flop_reduction() == pytest.approx(d / (b1 + b2))


@pytest.mark.parametrize("d,b1,b2", [(64, 8, 8), (256, 16, 16), (1024, 32, 32), (2304, 48, 48)])
def test_block_svd_exact_recovery_of_monarch_matrix(d: int, b1: int, b2: int):
    rng = np.random.default_rng(200 + d)
    true_proj = MonarchProjection.random(b1, b2, dtype=np.float64, rng=rng)
    W_true = true_proj.to_dense()

    recovered = project_to_monarch(W_true, b1=b1, b2=b2, rank=1)
    W_rec = recovered.to_dense()
    rel_err = np.linalg.norm(W_true - W_rec, ord="fro") / np.linalg.norm(W_true, ord="fro")
    assert rel_err < 1e-6


def test_block_svd_exact_recovery_rank_r_and_rectangular():
    rng = np.random.default_rng(777)
    # Rectangular rank-3 Monarch: d_in = 16*16 = 256, d_out = 8*16 = 128
    true_proj = MonarchProjection.random(16, 16, c1=8, c2=16, rank=3, dtype=np.float64, rng=rng)
    W_true = true_proj.to_dense()

    rec = project_to_monarch(W_true, b1=16, b2=16, c1=8, c2=16, rank=3)
    rel_err = np.linalg.norm(W_true - rec.to_dense(), ord="fro") / np.linalg.norm(W_true, ord="fro")
    assert rel_err < 1e-6


def test_block_svd_optimality_and_monotonic_rank_error():
    rng = np.random.default_rng(999)
    W = rng.standard_normal((256, 256)).astype(np.float64)

    errs = []
    for r in (1, 2, 4, 8, 16):
        _, report = factorize_sidecar_matrix(W, name=f"rank_{r}", rank=r)
        errs.append(report.relative_frobenius_error)

    # Error strictly decreases with rank and hits ~0 at full sub-block rank (min(16, 16) = 16).
    for i in range(len(errs) - 1):
        assert errs[i] > errs[i + 1]
    assert errs[-1] < 1e-12

    # Verify Dao et al. Theorem 1 global optimality against local perturbations of rank-1 factors.
    proj1 = project_to_monarch(W, rank=1)
    opt_err = np.linalg.norm(W - proj1.to_dense(), ord="fro")
    for scale in (1e-3, 1e-2, 1e-1):
        R_pert = proj1.R + rng.standard_normal(proj1.R.shape) * scale
        L_pert = proj1.L + rng.standard_normal(proj1.L.shape) * scale
        pert_err = np.linalg.norm(W - MonarchProjection(R_pert, L_pert).to_dense(), ord="fro")
        assert opt_err <= pert_err + 1e-12


def test_monarch_chain_python_matches_dense():
    rng = np.random.default_rng(314)
    stages = [MonarchProjection.random(16, 16, dtype=np.float32, rng=rng) for _ in range(3)]
    chain = MonarchChainProjection(stages)
    W_dense = chain.to_dense()
    x = rng.standard_normal((4, 256)).astype(np.float32)
    assert np.max(np.abs(chain(x) - x @ W_dense.T)) < 1e-5


def test_factorize_photon_sidecar_dict():
    rng = np.random.default_rng(2026)
    # Representative PHOTON sidecar projection shapes (e.g., width=256, rank=64, prefix=4)
    sidecar = {
        "upper_decoder": rng.standard_normal((256, 256)).astype(np.float32),
        "converter_down": rng.standard_normal((64, 256)).astype(np.float32),
        "converter_up": rng.standard_normal((1024, 64)).astype(np.float32),
        "chunk_down": rng.standard_normal((64, 1024)).astype(np.float32),
        "chunk_up": rng.standard_normal((256, 64)).astype(np.float32),
    }
    projs, reports = factorize_sidecar_dict(sidecar, rank=2)
    assert set(projs.keys()) == set(sidecar.keys())
    for key, rep in reports.items():
        assert rep.shape == sidecar[key].shape
        assert rep.param_compression_ratio > 1.0
        assert rep.flop_reduction_ratio > 1.0
        assert 0.0 <= rep.relative_frobenius_error <= 1.0


def test_choose_balanced_factors():
    assert choose_balanced_factors(64) == (8, 8)
    assert choose_balanced_factors(256) == (16, 16)
    assert choose_balanced_factors(1024) == (32, 32)
    assert choose_balanced_factors(2304) == (48, 48)
    assert choose_balanced_factors(4096) == (64, 64)
    assert choose_balanced_factors(768) == (24, 32)


def test_cpp_python_cross_language_parity():
    """Verify C++ AVX-512 kernel matches Python MonarchProjection on identical weights."""
    rng = np.random.default_rng(12345)
    b1, b2 = 16, 16
    d = b1 * b2
    proj = MonarchProjection.random(b1, b2, dtype=np.float32, rng=rng)
    x = rng.standard_normal(d).astype(np.float32)
    y_py = proj(x)

    cpp_parity = r"""
#include "photon_monarch_matmul.h"
#include <cstdio>
#include <fstream>
#include <vector>

int main(int argc, char ** argv) {
    if (argc < 5) return 2;
    const int b1 = 16, b2 = 16, d = 256;
    photon::monarch::MonarchMatrix m(photon::monarch::MonarchConfig(b1, b2));
    std::vector<float> x(d), y(d);
    std::ifstream fr(argv[1], std::ios::binary);
    std::ifstream fl(argv[2], std::ios::binary);
    std::ifstream fx(argv[3], std::ios::binary);
    fr.read(reinterpret_cast<char *>(m.R.data()), m.R.size() * sizeof(float));
    fl.read(reinterpret_cast<char *>(m.L.data()), m.L.size() * sizeof(float));
    fx.read(reinterpret_cast<char *>(x.data()), x.size() * sizeof(float));
    photon::monarch::MonarchWorkspace ws;
    m.matvec(x.data(), y.data(), ws);
    std::ofstream fy(argv[4], std::ios::binary);
    fy.write(reinterpret_cast<const char *>(y.data()), y.size() * sizeof(float));
    return 0;
}
"""
    with tempfile.TemporaryDirectory() as tmp:
        td = pathlib.Path(tmp)
        (td / "parity.cpp").write_text(cpp_parity, encoding="utf-8")
        proj.R[0].astype(np.float32).tofile(td / "R.bin")
        proj.L[0].astype(np.float32).tofile(td / "L.bin")
        x.astype(np.float32).tofile(td / "x.bin")

        subprocess.run(
            [
                "g++", "-std=c++17", "-O3", "-march=native",
                "-Wall", "-Wextra", "-Werror",
                f"-I{SRC_DIR}",
                str(td / "parity.cpp"), "-o", str(td / "parity"),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        subprocess.run(
            [
                str(td / "parity"),
                str(td / "R.bin"),
                str(td / "L.bin"),
                str(td / "x.bin"),
                str(td / "y.bin"),
            ],
            check=True,
        )
        y_cpp = np.fromfile(td / "y.bin", dtype=np.float32)
        assert np.max(np.abs(y_py - y_cpp)) < 1e-5
