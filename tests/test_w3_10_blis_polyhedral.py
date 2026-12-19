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
#include "photon_blis_polyhedral.h"

using namespace photon::blis_polyhedral;

int main() {
    auto plan = solve_blis_tiles();
    assert(plan.est_arithmetic_intensity > 20.0);

    const int M = 192, K = 512, N = 256;
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 0.2f);
    std::vector<float> A(M * K), B(K * N), C_ref(M * N, 0.0f), C_blis(M * N, 0.0f);
    for (auto& x : A) x = nd(rng);
    for (auto& x : B) x = nd(rng);

    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            float s = 0.0f;
            for (int k = 0; k < K; ++k) s += A[i * K + k] * B[k * N + j];
            C_ref[i * N + j] = s;
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    blis_gemm_f32(M, N, K, A.data(), B.data(), C_blis.data(), plan);
    auto t2 = std::chrono::steady_clock::now();

    float max_err = 0.0f;
    for (size_t i = 0; i < C_ref.size(); ++i)
        max_err = std::max(max_err, std::abs(C_ref[i] - C_blis[i]));
    assert(max_err < 1e-4f);

    double ref_ms  = std::chrono::duration<double, std::milli>(t1 - t0).count();
    double blis_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    double speedup = ref_ms / std::max(blis_ms, 1e-6);
    assert(speedup > 4.0);

    std::cout << "BLIS_MAX_ERR=" << max_err
              << " REF_MS=" << ref_ms
              << " BLIS_MS=" << blis_ms
              << " SPEEDUP=" << speedup
              << " AI=" << plan.est_arithmetic_intensity << "\n";
    return 0;
}
"""


def test_blis_polyhedral_gemm_exact_and_speedup():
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
        assert "BLIS_MAX_ERR=" in run.stdout
        print(run.stdout.strip())
