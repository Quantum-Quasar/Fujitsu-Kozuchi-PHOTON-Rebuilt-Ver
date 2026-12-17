"""Verification and benchmark suite for Frontier Research PR 2:
- EAGLE-3 Multi-Layer Feature Fusion & HASS Multi-Step Rollout Alignment
- OPT-Tree / EAGLE-2 Dynamic Draft-Tree Construction & Exact Lossless Verification
- FlashInfer Dual-Pivot & FlashSampling Sort-Free O(V) Sampling
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import pytest

import calibrate

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"

CPP_HARNESS = r'''
#define PHOTON_HIERGEN_FRONTIER_ONLY
#include "hiergen_model.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>

static std::vector<double> reference_softmax_top_p_full_sort(
    const std::vector<float> & logits, float temperature, float top_p) {
    const float peak = *std::max_element(logits.begin(), logits.end());
    const double inv_t = 1.0 / static_cast<double>(temperature);
    std::vector<double> probs(logits.size(), 0.0);
    double sum = 0.0;
    for (size_t i = 0; i < logits.size(); ++i) {
        if (std::isfinite(logits[i])) {
            probs[i] = std::exp((static_cast<double>(logits[i]) - static_cast<double>(peak)) * inv_t);
            sum += probs[i];
        }
    }
    const double inv_sum = 1.0 / sum;
    for (double & p : probs) {
        p *= inv_sum;
    }
    if (top_p < 1.0f) {
        std::vector<size_t> order(probs.size());
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            return probs[a] > probs[b];
        });
        double kept = 0.0;
        size_t cutoff = 0;
        for (; cutoff < order.size(); ++cutoff) {
            kept += probs[order[cutoff]];
            if (kept >= static_cast<double>(top_p)) {
                ++cutoff;
                break;
            }
        }
        std::vector<double> filtered(probs.size(), 0.0);
        const double inv_kept = 1.0 / kept;
        for (size_t i = 0; i < cutoff; ++i) {
            filtered[order[i]] = probs[order[i]] * inv_kept;
        }
        probs.swap(filtered);
    }
    return probs;
}

static llama_token reference_sorted_top_p_sample(
    const std::vector<float> & logits, float temperature, float top_p, std::mt19937_64 & rng) {
    const auto probs = reference_softmax_top_p_full_sort(logits, temperature, top_p);
    const double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
    double cum = 0.0;
    llama_token last = 0;
    for (size_t i = 0; i < probs.size(); ++i) {
        if (probs[i] > 0.0) {
            last = static_cast<llama_token>(i);
            cum += probs[i];
            if (u < cum) {
                return last;
            }
        }
    }
    return last;
}

static uint64_t hash_path(const std::vector<llama_token> & path) {
    uint64_t h = 1469598103934665603ULL;
    for (llama_token t : path) {
        h ^= static_cast<uint64_t>(t + 1);
        h *= 1099511628211ULL;
    }
    return h;
}

int main() {
    using Clock = std::chrono::steady_clock;

    // ------------------------------------------------------------------
    // 1. OPT-Tree vs fixed linear chain of equal node budget B
    // ------------------------------------------------------------------
    const int budget = 16;

    // Bimodal / uncertain draft distribution: top-2 tokens ~0.42, ~0.38, rest small.
    auto uncertain_expand = [](const std::vector<llama_token> & path) {
        const uint64_t h = hash_path(path);
        const llama_token t0 = static_cast<llama_token>(h % 16);
        const llama_token t1 = static_cast<llama_token>((h / 16 + 1) % 16);
        const llama_token t2 = static_cast<llama_token>((h / 256 + 2) % 16);
        const llama_token t3 = static_cast<llama_token>((h / 4096 + 3) % 16);
        std::vector<OptTreeCandidate> cands;
        const double ps[4] = {0.42, 0.36, 0.14, 0.08};
        const llama_token ts[4] = {t0, t1, t2, t3};
        for (int i = 0; i < 4; ++i) {
            bool seen = false;
            for (const auto & c : cands) {
                if (c.token == ts[i]) seen = true;
            }
            if (!seen) cands.push_back({ts[i], ps[i]});
        }
        return cands;
    };

    // High-confidence draft distribution: top-1 token 0.94.
    auto confident_expand = [](const std::vector<llama_token> & path) {
        const llama_token t0 = static_cast<llama_token>(path.size() % 16);
        const llama_token t1 = static_cast<llama_token>((path.size() + 1) % 16);
        return std::vector<OptTreeCandidate>{{t0, 0.94}, {t1, 0.06}};
    };

    OptTreeBuilder opt_builder(budget, budget, 8);
    OptTreeBuilder chain_builder(budget, budget, 1);

    const OptTree opt_uncertain = opt_builder.build(uncertain_expand);
    const OptTree chain_uncertain = chain_builder.build(uncertain_expand);
    const OptTree opt_confident = opt_builder.build(confident_expand);

    // ------------------------------------------------------------------
    // 2. Exact lossless tree verification Monte-Carlo check (N = 200,000)
    // ------------------------------------------------------------------
    const int verify_vocab = 16;
    const OptTree verify_tree = OptTreeBuilder(12, 6, 4).build(uncertain_expand);
    std::vector<std::vector<double>> target_probs(verify_tree.nodes.size(),
                                                  std::vector<double>(verify_vocab, 0.0));
    for (size_t u = 0; u < verify_tree.nodes.size(); ++u) {
        const uint64_t h = hash_path(verify_tree.path_tokens(static_cast<int>(u))) ^ 0x517cc1b727220a95ULL;
        std::mt19937_64 local_rng(h);
        std::normal_distribution<double> nd(0.0, 1.3);
        double max_l = -1e9;
        std::vector<double> lg(verify_vocab);
        for (int v = 0; v < verify_vocab; ++v) {
            lg[v] = nd(local_rng);
            if (lg[v] > max_l) max_l = lg[v];
        }
        // Shift mass partially toward drafted children so multi-step acceptance occurs.
        for (int c_idx : verify_tree.nodes[u].children) {
            lg[verify_tree.nodes[static_cast<size_t>(c_idx)].token] += 1.4;
        }
        max_l = *std::max_element(lg.begin(), lg.end());
        double s = 0.0;
        for (int v = 0; v < verify_vocab; ++v) {
            target_probs[u][v] = std::exp(lg[v] - max_l);
            s += target_probs[u][v];
        }
        for (int v = 0; v < verify_vocab; ++v) {
            target_probs[u][v] /= s;
        }
    }

    // Exact theoretical expected accepted draft count under target_probs:
    std::vector<double> target_path_prob(verify_tree.nodes.size(), 1.0);
    double theoretical_accepted = 0.0;
    for (size_t u = 1; u < verify_tree.nodes.size(); ++u) {
        const int par = verify_tree.nodes[u].parent;
        const llama_token tok = verify_tree.nodes[u].token;
        target_path_prob[u] = target_path_prob[static_cast<size_t>(par)] * target_probs[static_cast<size_t>(par)][tok];
        theoretical_accepted += target_path_prob[u];
    }

    const int N_mc = 200000;
    std::mt19937_64 mc_rng(20261217ULL);
    std::vector<int> first_tok_counts(verify_vocab, 0);
    int probe_child = verify_tree.nodes[0].children.front();
    for (int c_idx : verify_tree.nodes[0].children) {
        if (target_probs[0][verify_tree.nodes[static_cast<size_t>(c_idx)].token] >
            target_probs[0][verify_tree.nodes[static_cast<size_t>(probe_child)].token]) {
            probe_child = c_idx;
        }
    }
    const llama_token probe_tok = verify_tree.nodes[static_cast<size_t>(probe_child)].token;
    std::vector<int> second_tok_counts(verify_vocab, 0);
    int probe_hits = 0;
    int64_t total_accepted_draft = 0;

    for (int i = 0; i < N_mc; ++i) {
        const auto res = verify_opt_tree_exact(verify_tree, target_probs, mc_rng);
        first_tok_counts[res.tokens[0]]++;
        total_accepted_draft += res.accepted_draft_count;
        if (res.tokens[0] == probe_tok && res.tokens.size() >= 2) {
            second_tok_counts[res.tokens[1]]++;
            ++probe_hits;
        }
    }

    double tree_l_inf_root = 0.0;
    for (int v = 0; v < verify_vocab; ++v) {
        const double emp = static_cast<double>(first_tok_counts[v]) / static_cast<double>(N_mc);
        tree_l_inf_root = std::max(tree_l_inf_root, std::abs(emp - target_probs[0][v]));
    }
    double tree_l_inf_child = 0.0;
    for (int v = 0; v < verify_vocab; ++v) {
        const double emp = static_cast<double>(second_tok_counts[v]) / static_cast<double>(std::max(1, probe_hits));
        tree_l_inf_child = std::max(tree_l_inf_child, std::abs(emp - target_probs[static_cast<size_t>(probe_child)][v]));
    }
    const double empirical_accepted = static_cast<double>(total_accepted_draft) / static_cast<double>(N_mc);

    // ------------------------------------------------------------------
    // 3. Distribution equivalence: dual_pivot_top_p & flash_gumbel (N=200k)
    // ------------------------------------------------------------------
    const size_t V_dist = 64;
    std::mt19937_64 dist_rng(1337ULL);
    std::normal_distribution<float> norm_dist(0.0f, 1.5f);
    std::vector<float> small_logits(V_dist);
    for (size_t i = 0; i < V_dist; ++i) {
        small_logits[i] = norm_dist(dist_rng);
    }
    const float temp = 0.85f;
    const float top_p = 0.90f;
    const auto exact_top_p = reference_softmax_top_p_full_sort(small_logits, temp, top_p);
    const auto exact_full = reference_softmax_top_p_full_sort(small_logits, temp, 1.0f);

    std::vector<int> dp_counts(V_dist, 0);
    std::vector<int> fg_counts(V_dist, 0);
    std::mt19937_64 dp_rng(424242ULL);
    std::mt19937_64 fg_rng(987654ULL);
    for (int i = 0; i < N_mc; ++i) {
        dp_counts[static_cast<size_t>(dual_pivot_top_p_sample(small_logits, temp, top_p, dp_rng))]++;
        fg_counts[static_cast<size_t>(flash_gumbel_sample(small_logits, temp, fg_rng))]++;
    }
    double dp_l_inf = 0.0;
    double fg_l_inf = 0.0;
    for (size_t i = 0; i < V_dist; ++i) {
        dp_l_inf = std::max(dp_l_inf, std::abs(static_cast<double>(dp_counts[i]) / N_mc - exact_top_p[i]));
        fg_l_inf = std::max(fg_l_inf, std::abs(static_cast<double>(fg_counts[i]) / N_mc - exact_full[i]));
    }

    // ------------------------------------------------------------------
    // 4. Latency benchmark on V = 128,000 vocabulary
    // ------------------------------------------------------------------
    const size_t V_bench = 128000;
    std::mt19937_64 bench_rng(2026ULL);
    std::normal_distribution<float> bench_nd(0.0f, 2.2f);
    std::vector<float> big_logits(V_bench);
    for (size_t i = 0; i < V_bench; ++i) {
        big_logits[i] = bench_nd(bench_rng);
    }
    // Add a few realistic high-probability head tokens.
    big_logits[42] = 9.5f;
    big_logits[1337] = 8.9f;
    big_logits[9999] = 8.1f;

    const int bench_iters = 40;
    volatile int64_t sink = 0;

    // Warmup
    for (int i = 0; i < 3; ++i) {
        sink += reference_sorted_top_p_sample(big_logits, temp, top_p, bench_rng);
        sink += dual_pivot_top_p_sample(big_logits, temp, top_p, bench_rng);
        sink += flash_gumbel_sample(big_logits, temp, bench_rng);
    }

    auto t0 = Clock::now();
    for (int i = 0; i < bench_iters; ++i) {
        sink += reference_sorted_top_p_sample(big_logits, temp, top_p, bench_rng);
    }
    auto t1 = Clock::now();
    for (int i = 0; i < bench_iters; ++i) {
        sink += dual_pivot_top_p_sample(big_logits, temp, top_p, bench_rng);
    }
    auto t2 = Clock::now();
    for (int i = 0; i < bench_iters; ++i) {
        sink += flash_gumbel_sample(big_logits, temp, bench_rng);
    }
    auto t3 = Clock::now();

    const double sorted_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / bench_iters;
    const double dual_pivot_ms = std::chrono::duration<double, std::milli>(t2 - t1).count() / bench_iters;
    const double flash_gumbel_ms = std::chrono::duration<double, std::milli>(t3 - t2).count() / bench_iters;

    // ------------------------------------------------------------------
    // 5. Eagle3FeatureFuser deterministic output for C++/Python parity
    // ------------------------------------------------------------------
    const int width = 32;
    const int rank = 8;
    std::vector<float> h_low(width), h_mid(width), h_high(width);
    for (int i = 0; i < width; ++i) {
        h_low[i] = std::sin(0.3f * static_cast<float>(i + 1));
        h_mid[i] = std::cos(0.5f * static_cast<float>(i + 1));
        h_high[i] = 0.7f * std::sin(0.2f * static_cast<float>(i)) + 0.4f;
    }
    std::vector<float> w_down(static_cast<size_t>(rank) * static_cast<size_t>(3 * width));
    std::vector<float> w_up(static_cast<size_t>(width) * static_cast<size_t>(rank));
    for (size_t i = 0; i < w_down.size(); ++i) {
        w_down[i] = 0.05f * std::sin(0.11f * static_cast<float>(i + 1));
    }
    for (size_t i = 0; i < w_up.size(); ++i) {
        w_up[i] = 0.07f * std::cos(0.17f * static_cast<float>(i + 1));
    }

    Eagle3FeatureFuser inactive_fuser;
    const auto passthrough = inactive_fuser.fuse(h_low, h_mid, h_high);
    bool passthrough_exact = (passthrough == h_high);

    Eagle3FeatureFuser active_fuser(width, rank, w_down, w_up, 1.0f);
    const auto fused = active_fuser.fuse(h_low, h_mid, h_high);

    std::cout << std::setprecision(10);
    std::cout << "{\n";
    std::cout << "  \"opt_uncertain_nodes\": " << opt_uncertain.num_draft_nodes() << ",\n";
    std::cout << "  \"chain_uncertain_nodes\": " << chain_uncertain.num_draft_nodes() << ",\n";
    std::cout << "  \"opt_uncertain_expected\": " << opt_uncertain.expected_accepted_length() << ",\n";
    std::cout << "  \"chain_uncertain_expected\": " << chain_uncertain.expected_accepted_length() << ",\n";
    std::cout << "  \"opt_uncertain_depth\": " << opt_uncertain.max_depth() << ",\n";
    std::cout << "  \"opt_uncertain_root_children\": " << opt_uncertain.nodes[0].children.size() << ",\n";
    std::cout << "  \"opt_confident_depth\": " << opt_confident.max_depth() << ",\n";
    std::cout << "  \"opt_confident_root_children\": " << opt_confident.nodes[0].children.size() << ",\n";
    std::cout << "  \"tree_l_inf_root\": " << tree_l_inf_root << ",\n";
    std::cout << "  \"tree_l_inf_child\": " << tree_l_inf_child << ",\n";
    std::cout << "  \"tree_theoretical_accepted\": " << theoretical_accepted << ",\n";
    std::cout << "  \"tree_empirical_accepted\": " << empirical_accepted << ",\n";
    std::cout << "  \"dual_pivot_l_inf\": " << dp_l_inf << ",\n";
    std::cout << "  \"flash_gumbel_l_inf\": " << fg_l_inf << ",\n";
    std::cout << "  \"sorted_128k_ms\": " << sorted_ms << ",\n";
    std::cout << "  \"dual_pivot_128k_ms\": " << dual_pivot_ms << ",\n";
    std::cout << "  \"flash_gumbel_128k_ms\": " << flash_gumbel_ms << ",\n";
    std::cout << "  \"eagle3_passthrough_exact\": " << (passthrough_exact ? "true" : "false") << ",\n";
    std::cout << "  \"eagle3_fused\": [";
    for (size_t i = 0; i < fused.size(); ++i) {
        if (i) std::cout << ", ";
        std::cout << fused[i];
    }
    std::cout << "],\n";
    std::cout << "  \"sink\": " << static_cast<int64_t>(sink) << "\n";
    std::cout << "}\n";
    return 0;
}
'''


@pytest.fixture(scope="module")
def cpp_results() -> dict:
    with tempfile.TemporaryDirectory() as tmpdir:
        src_path = Path(tmpdir) / "frontier_bench.cpp"
        bin_path = Path(tmpdir) / "frontier_bench"
        src_path.write_text(CPP_HARNESS, encoding="utf-8")
        compile_cmd = [
            "g++",
            "-std=c++17",
            "-O3",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{SRC_DIR}",
            str(src_path),
            "-o",
            str(bin_path),
        ]
        comp = subprocess.run(compile_cmd, capture_output=True, text=True, check=False)
        assert comp.returncode == 0, f"C++ compile failed:\n{comp.stderr}"
        run = subprocess.run([str(bin_path)], capture_output=True, text=True, check=False, timeout=120)
        assert run.returncode == 0, f"C++ binary failed:\n{run.stderr}"
        return json.loads(run.stdout)


def test_opt_tree_beats_fixed_linear_chain_and_adapts_shape(cpp_results: dict) -> None:
    assert cpp_results["opt_uncertain_nodes"] == 16
    assert cpp_results["chain_uncertain_nodes"] == 16
    assert cpp_results["opt_uncertain_expected"] > cpp_results["chain_uncertain_expected"] * 1.25
    # Uncertain bimodal draft should branch at the root; confident draft should go deep.
    assert cpp_results["opt_uncertain_root_children"] >= 2
    assert cpp_results["opt_confident_depth"] > cpp_results["opt_uncertain_depth"]


def test_opt_tree_exact_lossless_verification_monte_carlo(cpp_results: dict) -> None:
    assert cpp_results["tree_l_inf_root"] < 0.005
    assert cpp_results["tree_l_inf_child"] < 0.005
    assert abs(cpp_results["tree_empirical_accepted"] - cpp_results["tree_theoretical_accepted"]) < 0.02


def test_dual_pivot_and_flash_gumbel_distribution_equivalence_and_speedup(cpp_results: dict) -> None:
    assert cpp_results["dual_pivot_l_inf"] < 0.005
    assert cpp_results["flash_gumbel_l_inf"] < 0.005
    # Both sort-free O(V) samplers must beat the O(V log V) sorted reference on V=128,000.
    assert cpp_results["dual_pivot_128k_ms"] < cpp_results["sorted_128k_ms"]
    assert cpp_results["flash_gumbel_128k_ms"] < cpp_results["sorted_128k_ms"]


def test_eagle3_feature_fuser_cpp_python_numerical_consistency(cpp_results: dict) -> None:
    assert cpp_results["eagle3_passthrough_exact"] is True

    width, rank = 32, 8
    idx = np.arange(width, dtype=np.float32)
    h_low = np.sin(0.3 * (idx + 1.0)).astype(np.float32)
    h_mid = np.cos(0.5 * (idx + 1.0)).astype(np.float32)
    h_high = (0.7 * np.sin(0.2 * idx) + 0.4).astype(np.float32)
    w_down = (0.05 * np.sin(0.11 * (np.arange(rank * 3 * width, dtype=np.float32) + 1.0))).reshape(rank, 3 * width)
    w_up = (0.07 * np.cos(0.17 * (np.arange(width * rank, dtype=np.float32) + 1.0))).reshape(width, rank)

    py_fused = calibrate.eagle3_fuse_features(h_low, h_mid, h_high, w_down, w_up, residual_scale=1.0)
    cpp_fused = np.asarray(cpp_results["eagle3_fused"], dtype=np.float32)
    max_diff = float(np.max(np.abs(py_fused - cpp_fused)))
    assert max_diff < 1e-5, f"C++ vs Python Eagle3FeatureFuser max_diff={max_diff}"

    # Batched input support check
    batched = calibrate.eagle3_fuse_features(
        np.stack([h_low, h_low]), np.stack([h_mid, h_mid]), np.stack([h_high, h_high]), w_down, w_up
    )
    assert batched.shape == (2, width)
    assert np.allclose(batched[0], py_fused, atol=1e-6)


def test_hass_rollout_kl_loss_nonnegative_and_monotonically_decreasing() -> None:
    rng = np.random.default_rng(2026)
    batch, dim, vocab, steps = 8, 12, 16, 4
    h0 = rng.normal(size=(batch, dim)).astype(np.float64)
    embs = [rng.normal(size=(batch, dim)).astype(np.float64) for _ in range(steps)]
    w_head = rng.normal(scale=0.5, size=(dim, vocab)).astype(np.float64)

    # Ground-truth rollout trajectory generated by target transition matrix A_true.
    a_true = 0.6 * np.eye(dim) + 0.1 * rng.normal(size=(dim, dim))
    b_true = 0.25 * np.eye(dim)
    target_logits = []
    h_t = h0
    for s in range(steps):
        h_t = np.tanh(h_t @ a_true + embs[s] @ b_true)
        target_logits.append(h_t @ w_head)

    # Exact match must give KL == 0.
    exact_kl = calibrate.hass_rollout_kl_loss(
        lambda h, e, _s: (np.tanh(h @ a_true + e @ b_true), np.tanh(h @ a_true + e @ b_true) @ w_head),
        h0,
        embs,
        target_logits,
        steps=steps,
    )
    assert exact_kl >= 0.0
    assert exact_kl < 1e-12

    # Interpolate a misaligned draft transition A(alpha) = (1 - alpha) * A_init + alpha * A_true
    # and verify HASS rollout KL is strictly non-negative and decreases monotonically as alpha -> 1.
    a_init = rng.normal(scale=0.35, size=(dim, dim))
    losses = []
    for alpha in np.linspace(0.0, 1.0, 11):
        a_cur = (1.0 - alpha) * a_init + alpha * a_true

        def make_step(mat):
            def _step(h, e, _s):
                nxt = np.tanh(h @ mat + e @ b_true)
                return nxt, nxt @ w_head
            return _step

        loss, per_step = calibrate.hass_rollout_kl_loss(
            make_step(a_cur), h0, embs, target_logits, steps=steps, decay=0.9, return_per_step=True
        )
        assert loss >= 0.0 and math.isfinite(loss)
        assert len(per_step) == steps and all(v >= 0.0 for v in per_step)
        losses.append(loss)

    assert losses[0] > 0.1
    assert losses[-1] < 1e-12
    for prev, nxt in zip(losses, losses[1:]):
        assert nxt <= prev + 1e-12, f"HASS rollout KL failed monotonic decrease: {losses}"


def test_calibrate_cli_frontier_flags() -> None:
    parser = calibrate.build_arg_parser()
    defaults = parser.parse_args([])
    assert defaults.eagle3_fusion is False
    assert defaults.eagle3_rank is None
    assert defaults.hass_steps == 0

    parsed = parser.parse_args(["--eagle3-fusion", "--eagle3-rank", "32", "--hass-steps", "4"])
    assert parsed.eagle3_fusion is True
    assert parsed.eagle3_rank == 32
    assert parsed.hass_steps == 4
