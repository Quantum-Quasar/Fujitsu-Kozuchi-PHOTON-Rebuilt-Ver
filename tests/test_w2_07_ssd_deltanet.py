import subprocess
import tempfile
from pathlib import Path

from photon_adapter.ssd_memory import compare_associative_overwrite

REPO_ROOT = Path(__file__).resolve().parents[1]

CPP_HARNESS = r"""
#include <cassert>
#include <chrono>
#include <cmath>
#include <iostream>
#include <random>
#include <vector>
#include "photon_ssd_deltanet.h"

using namespace photon::ssd_deltanet;

int main() {
    std::mt19937 rng(123);
    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::uniform_real_distribution<float> ad(0.92f, 0.99f);
    std::uniform_real_distribution<float> bd(0.05f, 0.4f);

    // 1. Verify exact SSD chunkwise vs recurrent equivalence
    {
        const int L = 256, N = 32, P = 64, Q = 32;
        std::vector<float> X(L * P), B(L * N), C(L * N), a(L);
        for (auto& v : X) v = nd(rng);
        for (auto& v : B) v = nd(rng);
        for (auto& v : C) v = nd(rng);
        for (auto& v : a) v = ad(rng);

        std::vector<float> Y_rec(L * P), Y_chk(L * P), H_rec, H_chk;
        ssd_recurrent(L, N, P, X.data(), B.data(), C.data(), a.data(), Y_rec.data(), &H_rec);
        ssd_chunkwise(L, N, P, Q, X.data(), B.data(), C.data(), a.data(), Y_chk.data(), &H_chk);

        float max_y_err = 0.0f, max_h_err = 0.0f;
        for (size_t i = 0; i < Y_rec.size(); ++i)
            max_y_err = std::max(max_y_err, std::abs(Y_rec[i] - Y_chk[i]));
        for (size_t i = 0; i < H_rec.size(); ++i)
            max_h_err = std::max(max_h_err, std::abs(H_rec[i] - H_chk[i]));
        assert(max_y_err < 1e-4f);
        assert(max_h_err < 1e-4f);
        std::cout << "SSD_MAX_Y_ERR=" << max_y_err << " SSD_MAX_H_ERR=" << max_h_err;
    }

    // 2. Verify exact Gated DeltaNet WY-chunkwise vs recurrent equivalence + benchmark
    {
        const int L = 512, D = 64, B_chunk = 32;
        std::vector<float> Qm(L * D), Km(L * D), Vm(L * D), a(L), b(L);
        for (auto& v : Qm) v = nd(rng);
        for (auto& v : Km) v = nd(rng);
        for (auto& v : Vm) v = nd(rng);
        for (int t = 0; t < L; ++t) {
            // Normalize keys to unit norm (standard DeltaNet L2-norm keys)
            float norm = 0.0f;
            for (int d = 0; d < D; ++d) norm += Km[t * D + d] * Km[t * D + d];
            norm = std::sqrt(norm) + 1e-6f;
            for (int d = 0; d < D; ++d) Km[t * D + d] /= norm;
            a[t] = ad(rng);
            b[t] = bd(rng);
        }

        std::vector<float> Y_rec(L * D), Y_wy(L * D), S_rec, S_wy;

        auto t0 = std::chrono::steady_clock::now();
        deltanet_recurrent(L, D, Qm.data(), Km.data(), Vm.data(), a.data(), b.data(), Y_rec.data(), &S_rec);
        auto t1 = std::chrono::steady_clock::now();
        deltanet_chunkwise_wy(L, D, B_chunk, Qm.data(), Km.data(), Vm.data(), a.data(), b.data(), Y_wy.data(), &S_wy);
        auto t2 = std::chrono::steady_clock::now();

        float max_y_err = 0.0f, max_s_err = 0.0f;
        for (size_t i = 0; i < Y_rec.size(); ++i)
            max_y_err = std::max(max_y_err, std::abs(Y_rec[i] - Y_wy[i]));
        for (size_t i = 0; i < S_rec.size(); ++i)
            max_s_err = std::max(max_s_err, std::abs(S_rec[i] - S_wy[i]));
        assert(max_y_err < 1e-4f);
        assert(max_s_err < 1e-4f);

        double rec_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        double wy_ms  = std::chrono::duration<double, std::milli>(t2 - t1).count();
        std::cout << " DELTANET_MAX_Y_ERR=" << max_y_err
                  << " DELTANET_MAX_S_ERR=" << max_s_err
                  << " DELTANET_REC_MS=" << rec_ms
                  << " DELTANET_WY_MS=" << wy_ms
                  << " SPEEDUP=" << (rec_ms / std::max(wy_ms, 1e-6))
                  << "\n";
    }
    return 0;
}
"""


def test_deltanet_exact_associative_overwrite():
    res = compare_associative_overwrite(dim=64, seed=42)
    assert res["deltanet_overwrite_mse"] < 1e-28
    assert res["linear_attn_overwrite_mse"] > 0.5


def test_ssd_and_deltanet_cpp_exact_and_benchmark():
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "test_ssd.cpp"
        exe = Path(tmp) / "test_ssd"
        src.write_text(CPP_HARNESS)
        cmd = [
            "g++", "-std=c++17", "-O3", "-march=native", "-Wall", "-Wextra",
            f"-I{REPO_ROOT / 'src'}", str(src), "-o", str(exe),
        ]
        subprocess.run(cmd, capture_output=True, text=True, check=True)
        run = subprocess.run([str(exe)], capture_output=True, text=True, check=True)
        assert "SSD_MAX_Y_ERR=" in run.stdout
        assert "DELTANET_MAX_Y_ERR=" in run.stdout
        print(run.stdout.strip())
