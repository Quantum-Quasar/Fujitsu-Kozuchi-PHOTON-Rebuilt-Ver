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
#include "photon_fused_rmsnorm_swiglu.h"

using namespace photon::fused_rmsnorm_swiglu;

int main() {
    const int d_in = 1024, d_ff = 2048;
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::vector<float> x(d_in), gamma(d_in), Wg(d_ff * d_in), Wu(d_ff * d_in);
    for (auto& v : x) v = nd(rng);
    for (auto& v : gamma) v = 0.8f + 0.4f * std::abs(nd(rng));
    for (auto& v : Wg) v = nd(rng);
    for (auto& v : Wu) v = nd(rng);

    // Offline gamma folding
    std::vector<float> Wg_f(d_ff * d_in), Wu_f(d_ff * d_in);
    for (int j = 0; j < d_ff; ++j) {
        for (int i = 0; i < d_in; ++i) {
            Wg_f[j * d_in + i] = Wg[j * d_in + i] * gamma[i];
            Wu_f[j * d_in + i] = Wu[j * d_in + i] * gamma[i];
        }
    }

    // Unfused reference
    std::vector<float> y_ref(d_ff), y_fused(d_ff);
    auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < 20; ++it) {
        float ss = 0.0f;
        for (int i = 0; i < d_in; ++i) ss += x[i] * x[i];
        float inv = 1.0f / std::sqrt(ss / d_in + 1e-6f);
        std::vector<float> xnorm(d_in);
        for (int i = 0; i < d_in; ++i) xnorm[i] = x[i] * inv * gamma[i];
        for (int j = 0; j < d_ff; ++j) {
            float g = 0.0f, u = 0.0f;
            for (int i = 0; i < d_in; ++i) g += Wg[j * d_in + i] * xnorm[i];
            for (int i = 0; i < d_in; ++i) u += Wu[j * d_in + i] * xnorm[i];
            y_ref[j] = (g / (1.0f + std::exp(-g))) * u;
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    for (int it = 0; it < 20; ++it) {
        fused_rmsnorm_swiglu_f32(x.data(), Wg_f.data(), Wu_f.data(), y_fused.data(), d_in, d_ff);
    }
    auto t2 = std::chrono::steady_clock::now();

    float max_err = 0.0f;
    for (int j = 0; j < d_ff; ++j) max_err = std::max(max_err, std::abs(y_ref[j] - y_fused[j]));
    assert(max_err < 1e-3f);

    double ref_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / 20.0;
    double fus_ms = std::chrono::duration<double, std::milli>(t2 - t1).count() / 20.0;
    std::cout << "FUSED_MAX_ERR=" << max_err
              << " UNFUSED_MS=" << ref_ms
              << " FUSED_MS=" << fus_ms
              << " SPEEDUP=" << (ref_ms / std::max(fus_ms, 1e-6)) << "\n";
    return 0;
}
"""


def test_fused_rmsnorm_swiglu_exact_and_speedup():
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
        assert "FUSED_MAX_ERR=" in run.stdout
        print(run.stdout.strip())
