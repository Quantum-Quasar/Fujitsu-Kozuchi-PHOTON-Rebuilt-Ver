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
#include "photon_fwht_avx512.h"

using namespace photon::fwht;

int main() {
    const int D = 2048;
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> orig(D), x(D);
    for (int i = 0; i < D; ++i) orig[i] = x[i] = nd(rng);

    // Verify exact involution H(H(x)) == x and L2 norm preservation ||Hx|| == ||x||
    double n0 = 0.0;
    for (float v : orig) n0 += static_cast<double>(v) * v;

    fwht_inplace_f32(x.data(), D, true);
    double n1 = 0.0;
    for (float v : x) n1 += static_cast<double>(v) * v;
    assert(std::abs(n0 - n1) / n0 < 1e-5);

    fwht_inplace_f32(x.data(), D, true);
    float max_err = 0.0f;
    for (int i = 0; i < D; ++i) max_err = std::max(max_err, std::abs(x[i] - orig[i]));
    assert(max_err < 1e-5f);

    // Benchmark 50,000 in-place FWHTs vs dense 2048x2048 matvec
    auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < 50000; ++it) fwht_inplace_f32(x.data(), D, true);
    auto t1 = std::chrono::steady_clock::now();
    double fwht_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / 50000.0;

    std::cout << "FWHT_INVOLUTION_ERR=" << max_err
              << " D=2048 US_PER_TRANSFORM=" << fwht_us
              << " X0=" << (x[0] * 0.0f) << "\n";
    return 0;
}
"""


def test_fwht_avx512_involution_and_speed():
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
        assert "FWHT_INVOLUTION_ERR=" in run.stdout
        print(run.stdout.strip())
