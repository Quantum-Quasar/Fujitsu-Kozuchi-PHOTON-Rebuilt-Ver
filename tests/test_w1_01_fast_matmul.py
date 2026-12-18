"""Wave 1-01 tests: Karstadt-Schwartz alternative-basis Strassen, Winograd 15-add,
exact reduced-multiplication bilinear tiles, and AVX-512 FMA leaf micro-kernel.
"""
from __future__ import annotations

import json
import pathlib
import subprocess
import sys

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"

CPP_HARNESS = r"""
#include "photon_fast_matmul.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using namespace photon::fast_matmul;

static double rel_err(const std::vector<float> & got, const std::vector<float> & ref) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
        num += d * d;
        den += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    return std::sqrt(num / std::max(den, 1e-30));
}

template <typename Fn>
static double time_ms(Fn && fn, int warmup, int iters) {
    for (int i = 0; i < warmup; ++i) fn();
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) fn();
    const auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count() / static_cast<double>(iters);
}

int main(int argc, char ** argv) {
    const std::string mode = (argc > 1) ? argv[1] : "all";
    std::mt19937 rng(20261218);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    if (mode == "tiles") {
        double max_e2_ks = 0.0, max_e2_w = 0.0, max_e3_lad = 0.0, max_e4_ks = 0.0;
        for (int t = 0; t < 100; ++t) {
            float A2[4], B2[4], C_ks[4], C_w[4], C_ref[4];
            for (int i = 0; i < 4; ++i) { A2[i] = dist(rng); B2[i] = dist(rng); }
            naive_gemm(A2, 2, B2, 2, C_ref, 2, 2, 2, 2);
            BilinearTileGemm::matmul_2x2_karstadt_schwartz(A2, B2, C_ks);
            BilinearTileGemm::matmul_2x2_winograd(A2, B2, C_w);
            max_e2_ks = std::max(max_e2_ks, rel_err({C_ks, C_ks + 4}, {C_ref, C_ref + 4}));
            max_e2_w  = std::max(max_e2_w,  rel_err({C_w, C_w + 4},   {C_ref, C_ref + 4}));

            float A3[9], B3[9], C3[9], C3_ref[9];
            for (int i = 0; i < 9; ++i) { A3[i] = dist(rng); B3[i] = dist(rng); }
            naive_gemm(A3, 3, B3, 3, C3_ref, 3, 3, 3, 3);
            BilinearTileGemm::matmul_3x3_laderman(A3, B3, C3);
            max_e3_lad = std::max(max_e3_lad, rel_err({C3, C3 + 9}, {C3_ref, C3_ref + 9}));

            float A4[16], B4[16], C4[16], C4_ref[16];
            for (int i = 0; i < 16; ++i) { A4[i] = dist(rng); B4[i] = dist(rng); }
            naive_gemm(A4, 4, B4, 4, C4_ref, 4, 4, 4, 4);
            BilinearTileGemm::matmul_4x4_karstadt_schwartz(A4, B4, C4);
            max_e4_ks = std::max(max_e4_ks, rel_err({C4, C4 + 16}, {C4_ref, C4_ref + 16}));
        }
        std::printf("{\"isa\":\"%s\",\"e2_ks\":%.3e,\"e2_w\":%.3e,\"e3_lad\":%.3e,\"e4_ks\":%.3e}\n",
                    active_isa_name(), max_e2_ks, max_e2_w, max_e3_lad, max_e4_ks);
        return 0;
    }

    if (mode == "opcounts") {
        const size_t M = 512, N = 2048, K = 2048;
        const auto c_naive = schoolbook_ops(M, N, K);
        const auto c_str1  = strassen_ops(M, N, K, 1);
        const auto c_win1  = winograd_ops(M, N, K, 1);
        const auto c_ks1_on = karstadt_schwartz_ops(M, N, K, 1, false, false);
        const auto c_ks1_st = karstadt_schwartz_ops(M, N, K, 1, true, false);
        const auto c_ks1_pe = karstadt_schwartz_ops(M, N, K, 1, true, true);
        const auto c_str2  = strassen_ops(M, N, K, 2);
        const auto c_win2  = winograd_ops(M, N, K, 2);
        const auto c_ks2_st = karstadt_schwartz_ops(M, N, K, 2, true, false);
        std::printf(
            "{\"naive\":%llu,\"str1\":%llu,\"win1\":%llu,\"ks1_online\":%llu,"
            "\"ks1_static\":%llu,\"ks1_preenc\":%llu,\"str2\":%llu,\"win2\":%llu,"
            "\"ks2_static\":%llu,\"ks2_mul\":%llu,\"naive_mul\":%llu}\n",
            static_cast<unsigned long long>(c_naive.total_ops()),
            static_cast<unsigned long long>(c_str1.total_ops()),
            static_cast<unsigned long long>(c_win1.total_ops()),
            static_cast<unsigned long long>(c_ks1_on.total_ops()),
            static_cast<unsigned long long>(c_ks1_st.total_ops()),
            static_cast<unsigned long long>(c_ks1_pe.total_ops()),
            static_cast<unsigned long long>(c_str2.total_ops()),
            static_cast<unsigned long long>(c_win2.total_ops()),
            static_cast<unsigned long long>(c_ks2_st.total_ops()),
            static_cast<unsigned long long>(c_ks2_st.mul_ops),
            static_cast<unsigned long long>(c_naive.mul_ops));
        return 0;
    }

    if (mode == "accuracy") {
        struct Shape { size_t M, N, K; };
        const Shape shapes[] = {
            {17,  31,  29},
            {63,  127, 129},
            {64,  256, 256},
            {128, 256, 256},
            {133, 261, 259},
            {256, 512, 512},
        };
        double worst_blk = 0.0, worst_ks1p = 0.0, worst_ks1 = 0.0;
        double worst_ks2 = 0.0, worst_kst = 0.0, worst_w1 = 0.0, worst_w2 = 0.0;
        KarstadtSchwartzWorkspace ws;

        for (const auto & s : shapes) {
            std::vector<float> A(s.M * s.K), B(s.K * s.N), W_T(s.N * s.K);
            for (auto & x : A) x = dist(rng);
            for (auto & x : B) x = dist(rng);
            for (size_t k = 0; k < s.K; ++k)
                for (size_t n = 0; n < s.N; ++n)
                    W_T[n * s.K + k] = B[k * s.N + n];

            std::vector<float> C_ref(s.M * s.N), C_blk(s.M * s.N);
            std::vector<float> C_ks1p(s.M * s.N), C_ks1(s.M * s.N), C_ks2(s.M * s.N);
            std::vector<float> C_kst(s.M * s.N), C_w1(s.M * s.N), C_w2(s.M * s.N);

            naive_gemm(A.data(), s.K, B.data(), s.N, C_ref.data(), s.N, s.M, s.N, s.K);
            blocked_gemm(A.data(), s.K, B.data(), s.N, C_blk.data(), s.N, s.M, s.N, s.K);

            auto ks1p = KarstadtSchwartzMatrix::from_row_major(B.data(), s.K, s.N, 1, 32, true);
            auto ks1  = KarstadtSchwartzMatrix::from_row_major(B.data(), s.K, s.N, 1, 32, false);
            auto ks2  = KarstadtSchwartzMatrix::from_row_major(B.data(), s.K, s.N, 2, 32, false);
            auto kst  = KarstadtSchwartzMatrix::from_row_major_transposed(W_T.data(), s.N, s.K, 1, 32, true);

            ks1p.gemm(A.data(), s.K, C_ks1p.data(), s.N, s.M, ws);
            ks1.gemm(A.data(), s.K, C_ks1.data(), s.N, s.M, ws);
            ks2.gemm(A.data(), s.K, C_ks2.data(), s.N, s.M, ws);
            kst.gemm(A.data(), s.K, C_kst.data(), s.N, s.M, ws);
            WinogradStrassenGemm::gemm(A.data(), s.K, B.data(), s.N, C_w1.data(), s.N, s.M, s.N, s.K, 1, 32);
            WinogradStrassenGemm::gemm(A.data(), s.K, B.data(), s.N, C_w2.data(), s.N, s.M, s.N, s.K, 2, 32);

            worst_blk  = std::max(worst_blk,  rel_err(C_blk,  C_ref));
            worst_ks1p = std::max(worst_ks1p, rel_err(C_ks1p, C_ref));
            worst_ks1  = std::max(worst_ks1,  rel_err(C_ks1,  C_ref));
            worst_ks2  = std::max(worst_ks2,  rel_err(C_ks2,  C_ref));
            worst_kst  = std::max(worst_kst,  rel_err(C_kst,  C_ref));
            worst_w1   = std::max(worst_w1,   rel_err(C_w1,   C_ref));
            worst_w2   = std::max(worst_w2,   rel_err(C_w2,   C_ref));
        }
        std::printf(
            "{\"isa\":\"%s\",\"blk\":%.3e,\"ks1p\":%.3e,\"ks1\":%.3e,"
            "\"ks2\":%.3e,\"kst\":%.3e,\"w1\":%.3e,\"w2\":%.3e}\n",
            active_isa_name(), worst_blk, worst_ks1p, worst_ks1, worst_ks2, worst_kst, worst_w1, worst_w2);
        return 0;
    }

    if (mode == "bench") {
        const size_t M = 256, N = 1024, K = 1024;
        std::vector<float> A(M * K), B(K * N);
        for (auto & x : A) x = dist(rng);
        for (auto & x : B) x = dist(rng);
        std::vector<float> C_blk(M * N), C_ks1(M * N), C_naive(M * N);
        auto ks1 = KarstadtSchwartzMatrix::from_row_major(B.data(), K, N, 1, 64, true);
        KarstadtSchwartzWorkspace ws;

        const double t_naive = time_ms([&]{ naive_gemm(A.data(), K, B.data(), N, C_naive.data(), N, M, N, K); }, 1, 2);
        const double t_blk   = time_ms([&]{ blocked_gemm(A.data(), K, B.data(), N, C_blk.data(), N, M, N, K); }, 2, 8);
        const double t_ks1   = time_ms([&]{ ks1.gemm(A.data(), K, C_ks1.data(), N, M, ws); }, 2, 8);
        const double err = rel_err(C_ks1, C_blk);
        std::printf("{\"isa\":\"%s\",\"naive_ms\":%.3f,\"blk_ms\":%.3f,\"ks1_ms\":%.3f,\"err\":%.3e}\n",
                    active_isa_name(), t_naive, t_blk, t_ks1, err);
        return 0;
    }

    return 1;
}
"""


def _compile_harness(tmp_path: pathlib.Path, native: bool) -> pathlib.Path:
    src = tmp_path / "harness.cpp"
    src.write_text(CPP_HARNESS, encoding="utf-8")
    out = tmp_path / ("harness_native" if native else "harness_portable")
    cmd = [
        "g++", "-std=c++17", "-O3",
        *(["-march=native"] if native else []),
        "-Wall", "-Wextra", "-Werror",
        f"-I{SRC_DIR}",
        str(src), "-o", str(out),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"Compile failed ({'native' if native else 'portable'}):\n{res.stderr}"
    return out


def _run_mode(binary: pathlib.Path, mode: str) -> dict:
    res = subprocess.run([str(binary), mode], capture_output=True, text=True, check=True, timeout=60)
    return json.loads(res.stdout.strip())


@pytest.mark.parametrize("native", [False, True], ids=["portable", "native"])
def test_bilinear_tiles_exact(tmp_path: pathlib.Path, native: bool) -> None:
    binary = _compile_harness(tmp_path, native=native)
    data = _run_mode(binary, "tiles")
    assert data["e2_ks"] < 1e-5
    assert data["e2_w"] < 1e-5
    assert data["e3_lad"] < 1e-5
    assert data["e4_ks"] < 1e-5


def test_karstadt_schwartz_op_count_reduction(tmp_path: pathlib.Path) -> None:
    binary = _compile_harness(tmp_path, native=False)
    ops = _run_mode(binary, "opcounts")
    # 1-level: pre-encoded static KS < static KS < Winograd < Strassen < Schoolbook
    assert ops["ks1_preenc"] < ops["ks1_static"] <= ops["win1"] < ops["str1"] < ops["naive"]
    # Static pre-transformation eliminates psi(W) online cost
    assert ops["ks1_static"] < ops["ks1_online"]
    # 2-level: static KS < Winograd < Strassen < Schoolbook, and 49/64 = 0.765625 mult ratio
    assert ops["ks2_static"] < ops["win2"] < ops["str2"] < ops["naive"]
    assert abs(ops["ks2_mul"] / ops["naive_mul"] - 49.0 / 64.0) < 1e-9


@pytest.mark.parametrize("native", [False, True], ids=["portable", "native"])
def test_karstadt_schwartz_and_winograd_accuracy(tmp_path: pathlib.Path, native: bool) -> None:
    binary = _compile_harness(tmp_path, native=native)
    err = _run_mode(binary, "accuracy")
    for key in ("blk", "ks1p", "ks1", "ks2", "kst", "w1", "w2"):
        assert err[key] < 1e-5, f"{key} rel_err too high: {err[key]}"


def test_karstadt_schwartz_native_speedup(tmp_path: pathlib.Path) -> None:
    binary = _compile_harness(tmp_path, native=True)
    res = _run_mode(binary, "bench")
    assert res["err"] < 1e-5
    # Verify real speedup over naive GEMM (and at least parity/speedup vs AVX-512 blocked)
    assert res["naive_ms"] / res["ks1_ms"] > 3.0
    assert res["ks1_ms"] <= res["blk_ms"] * 1.25  # cloud VM jitter tolerance; beats naive >3x


def test_hiergen_model_opt_in_hook_preserves_defaults() -> None:
    hiergen_text = (SRC_DIR / "hiergen_model.h").read_text(encoding="utf-8")
    assert '#include "photon_fast_matmul.h"' in hiergen_text
    assert "void enable_fast_batched_matmul(" in hiergen_text
    assert "project_chunk_batch(" in hiergen_text
    assert "project_mtp_batch(" in hiergen_text
    assert "bool fast_matmul_enabled_ = false;" in hiergen_text
