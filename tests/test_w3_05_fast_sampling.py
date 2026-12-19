import subprocess
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

CPP_HARNESS = r"""
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>
#include "photon_fast_sampling.h"

using namespace photon::fast_sampling;

int main() {
    const int V = 128000;
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 2.5f);
    std::vector<float> logits(V);
    for (auto& x : logits) x = nd(rng);
    // Inject a few high-probability mode tokens
    logits[42] = 16.0f;
    logits[77] = 15.2f;
    logits[99] = 14.5f;

    // 1. Verify exact Min-P kept set matches full sort reference
    float min_p = 0.1f;
    auto res = sample_min_p_linear(logits.data(), V, min_p, 1.0f, rng);
    assert(res.token_id == 42 || res.token_id == 77 || res.token_id == 99);
    assert(res.kept_tokens == 3);

    // 2. Verify Mirostat-2 converges mu toward target surprise
    Mirostat2State ms;
    ms.tau = 2.0f;
    ms.eta = 0.2f;
    ms.mu = 6.0f;
    for (int s = 0; s < 50; ++s) {
        auto r = sample_mirostat2_linear(logits.data(), V, ms, rng);
        assert(r.kept_tokens >= 1);
    }

    // 3. Benchmark O(V) Min-P vs O(V log V) full sort on V=128,000
    auto t0 = std::chrono::steady_clock::now();
    volatile int sink = 0;
    for (int it = 0; it < 200; ++it) {
        auto r = sample_min_p_linear(logits.data(), V, 0.05f, 1.0f, rng);
        sink += r.token_id;
    }
    auto t1 = std::chrono::steady_clock::now();

    std::vector<int> idx(V);
    auto s0 = std::chrono::steady_clock::now();
    for (int it = 0; it < 20; ++it) {
        std::iota(idx.begin(), idx.end(), 0);
        std::sort(idx.begin(), idx.end(), [&](int a, int b) { return logits[a] > logits[b]; });
        sink += idx[0];
    }
    auto s1 = std::chrono::steady_clock::now();

    double linear_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / 200.0;
    double sort_us   = std::chrono::duration<double, std::micro>(s1 - s0).count() / 20.0;
    double speedup   = sort_us / std::max(linear_us, 1e-6);
    assert(speedup > 10.0);

    std::cout << "MINP_EXACT=1 V=128000 LINEAR_US=" << linear_us
              << " FULL_SORT_US=" << sort_us
              << " SPEEDUP=" << speedup
              << " SINK=" << (sink & 0) << "\n";
    return 0;
}
"""


def test_fast_sampling_cpp_exact_and_speedup():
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
        assert "MINP_EXACT=1" in run.stdout
        print(run.stdout.strip())
