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
#include "photon_flashdecode_ring.h"

using namespace photon::flashdecode_ring;

int main() {
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const int L = 4096, D = 128;
    std::vector<float> q(D), K(L * D), V(L * D);
    for (auto& x : q) x = nd(rng);
    for (auto& x : K) x = nd(rng);
    for (auto& x : V) x = nd(rng);

    // Full 2-pass exact fp64 reference
    const double inv_sd = 1.0 / std::sqrt(static_cast<double>(D));
    std::vector<double> scores(L);
    double max_s = -1e30;
    for (int t = 0; t < L; ++t) {
        double dot = 0.0;
        for (int d = 0; d < D; ++d) dot += static_cast<double>(q[d]) * K[t * D + d];
        scores[t] = dot * inv_sd;
        if (scores[t] > max_s) max_s = scores[t];
    }
    double denom = 0.0;
    std::vector<double> ref(D, 0.0);
    for (int t = 0; t < L; ++t) {
        double w = std::exp(scores[t] - max_s);
        denom += w;
        for (int d = 0; d < D; ++d) ref[d] += w * V[t * D + d];
    }
    for (int d = 0; d < D; ++d) ref[d] /= denom;

    for (int splits : {1, 4, 16, 64}) {
        auto got = flashdecoding_splitk_attention(q.data(), K.data(), V.data(), L, D, splits);
        double max_err = 0.0;
        for (int d = 0; d < D; ++d) max_err = std::max(max_err, std::abs(ref[d] - got[d]));
        assert(max_err < 1e-5);
    }

    auto t0 = std::chrono::steady_clock::now();
    std::vector<float> out;
    for (int it = 0; it < 200; ++it) {
        out = flashdecoding_splitk_attention(q.data(), K.data(), V.data(), L, D, 16);
    }
    auto t1 = std::chrono::steady_clock::now();
    double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / 200.0;
    std::cout << "FLASHDECODE_EXACT=1 L=4096 D=128 SPLITS=16 US_PER_QUERY=" << us
              << " OUT0=" << out[0] << "\n";
    return 0;
}
"""


def test_flashdecode_ring_exact_equivalence():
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
        assert "FLASHDECODE_EXACT=1" in run.stdout
        print(run.stdout.strip())
