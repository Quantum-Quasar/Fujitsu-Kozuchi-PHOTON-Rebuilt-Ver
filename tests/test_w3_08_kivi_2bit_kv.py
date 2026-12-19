import subprocess
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

CPP_HARNESS = r"""
#include <cassert>
#include <cmath>
#include <iostream>
#include <random>
#include <vector>
#include "photon_kivi_2bit_kv.h"

using namespace photon::kivi_kv;

int main() {
    const int G = 32, D = 128;
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 0.3f);

    // Keys with persistent channel-wise outliers (classic Transformer K pattern)
    std::vector<float> K(G * D), q(D);
    for (int t = 0; t < G; ++t) {
        for (int d = 0; d < D; ++d) K[t * D + d] = nd(rng);
        K[t * D + 0] += 15.0f;
        K[t * D + 7] -= 12.0f;
    }
    for (auto& x : q) x = nd(rng);

    auto kg = kivi_quantize_keys_per_channel(K.data(), G, D);
    std::vector<float> kivi_scores(G);
    kivi_key_group_scores(q.data(), kg, kivi_scores.data());

    // Compare MSE of KIVI per-channel 2-bit vs naive per-token 2-bit on outlier keys!
    double mse_kivi = 0.0, mse_pertok = 0.0;
    for (int t = 0; t < G; ++t) {
        float exact = 0.0f;
        float mn = K[t * D], mx = K[t * D];
        for (int d = 0; d < D; ++d) {
            exact += q[d] * K[t * D + d];
            mn = std::min(mn, K[t * D + d]);
            mx = std::max(mx, K[t * D + d]);
        }
        float sc = (mx - mn) / 3.0f;
        float pt_dot = 0.0f;
        for (int d = 0; d < D; ++d) {
            int q2 = std::clamp(static_cast<int>(std::lround((K[t * D + d] - mn) / sc)), 0, 3);
            pt_dot += q[d] * (mn + sc * q2);
        }
        mse_kivi   += (exact - kivi_scores[t]) * (exact - kivi_scores[t]);
        mse_pertok += (exact - pt_dot) * (exact - pt_dot);
    }
    mse_kivi /= G;
    mse_pertok /= G;
    assert(mse_kivi < 0.05 * mse_pertok);

    // Verify per-token 2-bit value quantization
    std::vector<float> v(D);
    for (auto& x : v) x = nd(rng);
    auto vt = kivi_quantize_val_per_token(v.data(), D);
    std::vector<float> acc(D, 0.0f);
    kivi_dequant_val_axpy(1.0f, vt, acc.data(), D);
    double v_mse = 0.0;
    for (int d = 0; d < D; ++d) v_mse += (v[d] - acc[d]) * (v[d] - acc[d]);
    v_mse /= D;
    assert(v_mse < 0.05);

    std::cout << "KIVI_MSE=" << mse_kivi
              << " PER_TOKEN_MSE=" << mse_pertok
              << " MSE_IMPROVEMENT=" << (mse_pertok / std::max(mse_kivi, 1e-9))
              << " VAL_MSE=" << v_mse << "\n";
    return 0;
}
"""


def test_kivi_2bit_asymmetric_kv():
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
        assert "KIVI_MSE=" in run.stdout
        print(run.stdout.strip())
