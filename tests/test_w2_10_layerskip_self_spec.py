import subprocess
import tempfile
from pathlib import Path

import numpy as np
from photon_adapter.layerskip_planner import (
    estimate_layer_acceptance_from_probs,
    select_optimal_exit_layer,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

CPP_HARNESS = r"""
#include <cassert>
#include <cmath>
#include <iostream>
#include <random>
#include <vector>
#include "photon_layerskip_self_spec.h"

using namespace photon::layerskip;

int main() {
    // 1. Analytical optimal (L_e*, gamma*) solver on a 32-layer model
    const int L = 32;
    std::vector<double> alphas(L, 0.0);
    for (int l = 1; l < L; ++l) {
        // Realistic saturating early-exit acceptance curve
        alphas[l] = 1.0 - std::exp(-0.22 * l);
    }
    auto plan = solve_optimal_exit_plan(L, alphas, 12, 0.04);
    assert(plan.exit_layer >= 1 && plan.exit_layer < L);
    assert(plan.draft_len >= 1);
    assert(plan.predicted_speedup > 1.8);

    // 2. Monte-Carlo lossless distribution check + split KV watermark invariant
    const int V = 6;
    std::vector<float> p_full  = {0.40f, 0.25f, 0.15f, 0.10f, 0.06f, 0.04f};
    std::vector<float> p_early = {0.30f, 0.20f, 0.20f, 0.15f, 0.10f, 0.05f};
    std::mt19937 rng(42);
    std::discrete_distribution<int32_t> q_dist(p_early.begin(), p_early.end());

    SplitKvWatermarks kv;
    kv.reset(128);
    int32_t expected_pos = 128;

    std::vector<uint64_t> counts(V, 0);
    const int N_MC = 150000;
    for (int it = 0; it < N_MC; ++it) {
        std::vector<int32_t> draft = {q_dist(rng), q_dist(rng), q_dist(rng)};
        kv.advance_early_draft(3);
        std::vector<std::vector<float>> ep = {p_early, p_early, p_early};
        std::vector<std::vector<float>> fp = {p_full, p_full, p_full, p_full};
        auto acc = verify_layerskip_step(draft, ep, fp, kv, rng);
        expected_pos += static_cast<int32_t>(acc.size());
        assert(kv.kv_early == expected_pos);
        assert(kv.kv_late == expected_pos);
        counts[acc[0]]++;
    }

    double max_tv = 0.0;
    for (int v = 0; v < V; ++v) {
        double emp = static_cast<double>(counts[v]) / N_MC;
        max_tv = std::max(max_tv, std::abs(emp - p_full[v]));
    }
    assert(max_tv < 0.005);

    std::cout << "OPT_EXIT_LAYER=" << plan.exit_layer
              << " OPT_GAMMA=" << plan.draft_len
              << " PREDICTED_SPEEDUP=" << plan.predicted_speedup
              << " LOSSLESS_MAX_TV=" << max_tv
              << " KV_WATERMARK_SYNC=1\n";
    return 0;
}
"""


def test_layerskip_python_planner():
    L, N, V = 32, 64, 16
    rng = np.random.default_rng(7)
    final_p = rng.dirichlet(np.ones(V), size=N)
    early_p = np.zeros((L, N, V))
    for l in range(L):
        w = 1.0 - np.exp(-0.22 * l)
        noise = rng.dirichlet(np.ones(V), size=N)
        early_p[l] = w * final_p + (1.0 - w) * noise
    alphas = estimate_layer_acceptance_from_probs(early_p, final_p)
    plan = select_optimal_exit_layer(L, alphas)
    assert plan["predicted_speedup"] > 1.8


def test_layerskip_cpp_lossless_and_kv_watermarks():
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "test_ls.cpp"
        exe = Path(tmp) / "test_ls"
        src.write_text(CPP_HARNESS)
        cmd = [
            "g++", "-std=c++17", "-O3", "-march=native", "-Wall", "-Wextra",
            f"-I{REPO_ROOT / 'src'}", str(src), "-o", str(exe),
        ]
        subprocess.run(cmd, capture_output=True, text=True, check=True)
        run = subprocess.run([str(exe)], capture_output=True, text=True, check=True)
        assert "KV_WATERMARK_SYNC=1" in run.stdout
        print(run.stdout.strip())
