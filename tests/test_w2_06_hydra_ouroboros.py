import subprocess
import tempfile
from pathlib import Path

import numpy as np
from photon_adapter.hydra_heads import simulate_independent_vs_hydra_acceptance

REPO_ROOT = Path(__file__).resolve().parents[1]

CPP_HARNESS = r"""
#include <cassert>
#include <chrono>
#include <cmath>
#include <iostream>
#include <random>
#include <vector>
#include "photon_hydra_ouroboros.h"

using namespace photon::hydra_ouroboros;

int main() {
    // 1. Monte-Carlo lossless verification test for verify_and_harvest_ouroboros
    const int V = 8;
    std::vector<float> p_target = {0.35f, 0.25f, 0.15f, 0.10f, 0.05f, 0.04f, 0.03f, 0.03f};
    std::vector<float> q_draft  = {0.20f, 0.15f, 0.25f, 0.15f, 0.10f, 0.05f, 0.05f, 0.05f};

    std::mt19937 rng(42);
    OuroborosPhraseBank bank(8, 2);
    std::vector<uint64_t> counts(V, 0);
    const int N_MC = 200000;
    std::discrete_distribution<int32_t> q_dist(q_draft.begin(), q_draft.end());

    for (int i = 0; i < N_MC; ++i) {
        int32_t d0 = q_dist(rng);
        int32_t d1 = (d0 + 1) % V;
        int32_t d2 = (d0 + 2) % V;
        std::vector<int32_t> draft = {d0, d1, d2};
        std::vector<std::vector<float>> dp = {q_draft, q_draft, q_draft};
        std::vector<std::vector<float>> tp = {p_target, p_target, p_target, p_target};
        auto acc = verify_and_harvest_ouroboros(draft, dp, tp, bank, rng);
        counts[acc[0]]++;
    }

    double max_tv = 0.0;
    for (int v = 0; v < V; ++v) {
        double emp = static_cast<double>(counts[v]) / N_MC;
        max_tv = std::max(max_tv, std::abs(emp - p_target[v]));
    }
    assert(max_tv < 0.005);
    assert(bank.harvested_count() > 0);

    // Verify Ouroboros phrase lookup succeeds for recycled suffix
    std::vector<int32_t> recycled;
    bool found = bank.lookup_phrase(2, recycled);
    assert(found && recycled.size() >= 1);

    // 2. Hydra sequential head AVX-512 benchmark (d=256, bottleneck=64, V=1024, 4 heads)
    const int D = 256, B = 64, VB = 1024;
    HydraDraftEngine eng(D, VB);
    std::mt19937 wrng(7);
    std::normal_distribution<float> nd(0.0f, 0.05f);
    for (int h = 0; h < 4; ++h) {
        HydraHeadWeights w;
        w.d_in = D;
        w.d_bottleneck = B;
        w.vocab_size = VB;
        w.W_h.resize(B * D);
        w.W_e.resize(B * D);
        w.bias.assign(B, 0.0f);
        w.W_out.resize(VB * B);
        for (auto& x : w.W_h) x = nd(wrng);
        for (auto& x : w.W_e) x = nd(wrng);
        for (auto& x : w.W_out) x = nd(wrng);
        eng.add_head(std::move(w));
    }
    std::vector<float> h_t(D, 0.1f);
    std::vector<float> emb(VB * D, 0.02f);
    std::vector<int32_t> drafted;
    std::vector<std::vector<float>> dprobs;

    auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < 50; ++it) {
        eng.draft_sequence(h_t.data(), emb.data(), 4, drafted, dprobs);
    }
    auto t1 = std::chrono::steady_clock::now();
    double ms_per_4tok = std::chrono::duration<double, std::milli>(t1 - t0).count() / 50.0;
    assert(drafted.size() == 4);

    std::cout << "LOSSLESS_MAX_TV=" << max_tv
              << " OUROBOROS_HARVESTED=" << bank.harvested_count()
              << " OUROBOROS_KEYS=" << bank.num_keys()
              << " HYDRA_4TOK_MS=" << ms_per_4tok
              << "\n";
    return 0;
}
"""


def test_hydra_vs_independent_acceptance_gain():
    # Strongly coupled bigram distribution (e.g., open-brace -> newline, def -> space)
    V = 8
    p1 = np.ones(V) / V
    p2_cond = np.full((V, V), 0.01)
    for i in range(V):
        p2_cond[i, (i + 1) % V] = 0.93
    res = simulate_independent_vs_hydra_acceptance(p1, p2_cond)
    assert res["hydra_sequential_acc2"] > 0.999
    assert res["independent_mtp_acc2"] < 0.25
    assert res["hydra_gain_ratio"] > 1.30


def test_hydra_ouroboros_cpp_lossless_and_benchmark():
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "test_ho.cpp"
        exe = Path(tmp) / "test_ho"
        src.write_text(CPP_HARNESS)
        cmd = [
            "g++", "-std=c++17", "-O3", "-march=native", "-Wall", "-Wextra",
            f"-I{REPO_ROOT / 'src'}", str(src), "-o", str(exe),
        ]
        subprocess.run(cmd, capture_output=True, text=True, check=True)
        run = subprocess.run([str(exe)], capture_output=True, text=True, check=True)
        assert "LOSSLESS_MAX_TV=" in run.stdout
        print(run.stdout.strip())
