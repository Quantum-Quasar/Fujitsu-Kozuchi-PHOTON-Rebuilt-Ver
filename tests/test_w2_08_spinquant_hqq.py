import subprocess
import tempfile
from pathlib import Path

import numpy as np
from photon_adapter.spinquant_hqq import (
    hqq_dequantize_group,
    hqq_quantize_group,
    optimize_spinquant_cayley,
    quantize_dequantize_symmetric,
    walsh_hadamard_matrix,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

CPP_HARNESS = r"""
#include <cassert>
#include <chrono>
#include <cmath>
#include <iostream>
#include <random>
#include <vector>
#include "photon_spinquant_hqq.h"

using namespace photon::spinquant_hqq;

int main() {
    const int num_blocks = 36; // 2304 weights
    const int D = num_blocks * 64;
    std::mt19937 rng(42);
    std::uniform_int_distribution<int32_t> qd(0, 15);
    std::normal_distribution<float> xd(0.0f, 1.0f);

    std::vector<HqqBlock4> blocks(num_blocks);
    std::vector<float> w_ref(D), x(D);
    for (int i = 0; i < D; ++i) x[i] = xd(rng);

    for (int b = 0; b < num_blocks; ++b) {
        int32_t q64[64];
        float scale = 0.05f + 0.01f * (b % 5);
        float zero = 7.3f;
        for (int i = 0; i < 64; ++i) {
            q64[i] = qd(rng);
            w_ref[b * 64 + i] = (static_cast<float>(q64[i]) - zero) * scale;
        }
        pack_hqq_block4(q64, scale, zero, blocks[b]);
    }

    float ref = 0.0f;
    for (int i = 0; i < D; ++i) ref += w_ref[i] * x[i];
    float got = hqq4_dot_f32(blocks.data(), x.data(), num_blocks);
    assert(std::abs(ref - got) < 1e-3f);

    // Benchmark 20,000 dot products
    volatile float sink = 0.0f;
    auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < 20000; ++it) {
        sink += hqq4_dot_f32(blocks.data(), x.data(), num_blocks);
    }
    auto t1 = std::chrono::steady_clock::now();
    double us_per_dot = std::chrono::duration<double, std::micro>(t1 - t0).count() / 20000.0;
    std::cout << "HQQ4_DOT_ERR=" << std::abs(ref - got)
              << " US_PER_2304_DOT=" << us_per_dot
              << " SINK=" << (sink * 0.0f) << "\n";
    return 0;
}
"""


def test_spinquant_cayley_orthogonality_and_mse_reduction():
    rng = np.random.default_rng(7)
    # Heavy-tailed LLM-like activation/weight matrix with strong channel outliers
    W = rng.normal(0.0, 0.2, size=(128, 32))
    W[:, 0] *= 25.0
    W[:, 5] *= 18.0
    W[:, 17] *= 15.0

    mse_rtn = float(np.mean((W - quantize_dequantize_symmetric(W, bits=4)) ** 2))
    H = walsh_hadamard_matrix(32)
    WH = W @ H
    mse_had = float(np.mean((WH - quantize_dequantize_symmetric(WH, bits=4)) ** 2))

    R_opt, hist = optimize_spinquant_cayley(W, bits=4, steps=35, lr=0.35, init_hadamard=True)
    # Exact orthogonality preserved by Cayley transform
    orth_err = float(np.max(np.abs(R_opt.T @ R_opt - np.eye(32))))
    assert orth_err < 1e-10

    WR = W @ R_opt
    mse_spin = float(np.mean((WR - quantize_dequantize_symmetric(WR, bits=4)) ** 2))
    assert mse_spin < mse_rtn
    assert mse_spin <= mse_had + 1e-12


def test_hqq_beats_rtn_on_outliers():
    rng = np.random.default_rng(99)
    W = rng.normal(0.0, 0.25, size=(64, 64))
    # Inject extreme outlier in every row
    W[:, 0] += rng.choice([-12.0, 12.0], size=64)

    # Standard asymmetric RTN
    qmax = 15.0
    wmin = W.min(axis=-1, keepdims=True)
    wmax = W.max(axis=-1, keepdims=True)
    s_rtn = (wmax - wmin) / qmax
    q_rtn = np.clip(np.round((W - wmin) / s_rtn), 0, qmax)
    W_rtn = q_rtn * s_rtn + wmin
    err_rtn = float(np.mean(np.abs(W - W_rtn)))

    q_hqq, s_hqq, z_hqq = hqq_quantize_group(W, bits=4, lp_norm=0.7, iters=25)
    W_hqq = hqq_dequantize_group(q_hqq, s_hqq, z_hqq)
    err_hqq = float(np.mean(np.abs(W - W_hqq)))
    assert err_hqq < err_rtn


def test_hqq4_cpp_avx512_kernel():
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "test_hqq.cpp"
        exe = Path(tmp) / "test_hqq"
        src.write_text(CPP_HARNESS)
        cmd = [
            "g++", "-std=c++17", "-O3", "-march=native", "-Wall", "-Wextra",
            f"-I{REPO_ROOT / 'src'}", str(src), "-o", str(exe),
        ]
        subprocess.run(cmd, capture_output=True, text=True, check=True)
        run = subprocess.run([str(exe)], capture_output=True, text=True, check=True)
        assert "HQQ4_DOT_ERR=" in run.stdout
        print(run.stdout.strip())
