import subprocess
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

CPP_HARNESS = r"""
#include <cassert>
#include <chrono>
#include <cmath>
#include <iostream>
#include <random>
#include <vector>
#include "photon_qjl_1bit_kv.h"

using namespace photon::qjl_kv;

int main() {
    const int D = 128;
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    std::vector<float> q(D), k(D);
    for (int i = 0; i < D; ++i) {
        q[i] = nd(rng);
        k[i] = 0.6f * q[i] + 0.8f * nd(rng);
    }
    double true_dot = 0.0;
    for (int i = 0; i < D; ++i) true_dot += static_cast<double>(q[i]) * k[i];

    // Verify empirical unbiasedness across 400 independent JL matrices S ~ N(0, 1)
    double mean_est = 0.0;
    const int TRIALS = 400;
    std::vector<float> S(D * D);
    for (int t = 0; t < TRIALS; ++t) {
        for (auto& x : S) x = nd(rng);
        auto qk = qjl_quantize_key(k.data(), S.data(), D);
        auto qp = qjl_project_query(q.data(), S.data(), D);
        mean_est += qjl_estimate_dot(qp.data(), qk, D);
    }
    mean_est /= TRIALS;
    double rel_bias = std::abs(mean_est - true_dot) / std::max(std::abs(true_dot), 1.0);
    assert(rel_bias < 0.05);

    // Benchmark 100,000 1-bit QJL inner-product estimates
    auto qk = qjl_quantize_key(k.data(), S.data(), D);
    auto qp = qjl_project_query(q.data(), S.data(), D);
    volatile float sink = 0.0f;
    auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < 100000; ++it) {
        sink += qjl_estimate_dot(qp.data(), qk, D);
    }
    auto t1 = std::chrono::steady_clock::now();
    double ns_per_dot = std::chrono::duration<double, std::nano>(t1 - t0).count() / 100000.0;

    // Compression ratio: fp16 (256 bytes) vs QJL (16 bytes bits + 4 bytes norm = 20 bytes -> 12.8x)
    size_t qjl_bytes = qk.sign_bits.size() * sizeof(uint64_t) + sizeof(float);
    double fp16_ratio = (D * 2.0) / static_cast<double>(qjl_bytes);

    std::cout << "QJL_TRUE_DOT=" << true_dot
              << " QJL_MEAN_EST=" << mean_est
              << " REL_BIAS=" << rel_bias
              << " FP16_COMPRESSION=" << fp16_ratio
              << " NS_PER_DOT=" << ns_per_dot
              << " SINK=" << (sink * 0.0f) << "\n";
    return 0;
}
"""


def test_qjl_1bit_unbiased_and_benchmark():
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "t.cpp"
        exe = Path(tmp) / "t"
        src.write_text(CPP_HARNESS)
        subprocess.run(
            ["g++", "-std=c++17", "-O3", "-march=native", "-Wall", "-Wextra",
             f"-I{REPO_ROOT / 'src'}", str(src), "-o", str(exe)],
            capture_output=True, text=True, check=True,
        )
        run = subprocess.run([str(exe)], capture_output=True, text=True, check=True)
        assert "QJL_TRUE_DOT=" in run.stdout
        print(run.stdout.strip())
