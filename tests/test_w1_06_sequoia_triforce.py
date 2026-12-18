"""Tests for Wave 1 Subagent 06: Sequoia Hardware-Aware Exact DP Tree Topology
& TriForce/MagicDec 3-Level Hierarchical Sparse-KV Self-Speculation.

Compiles a C++17 harness directly against `src/photon_sequoia_triforce.h` to verify:
1. Exact DP optimality vs exhaustive brute-force tree enumeration for small N.
2. Hardware-aware (N*, D*) selection maximizing f(N, D) / t(N).
3. Expected accepted-token gain over fixed chain and complete binary trees (N=8..64).
4. Monte-Carlo exact distribution parity (TV < 0.005) of without-replacement
   verification and strict acceptance-rate dominance over with-replacement.
5. Exact lossless 3-level TriForce verification (TV < 0.005) and long-context
   (S=32k..128k) adaptive stride L*(S) and throughput speedup.
6. Clean opt-in hook in `src/hiergen_model.h` with unchanged defaults.
"""

from __future__ import annotations

import json
import math
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
HEADER_PATH = REPO_ROOT / "src" / "photon_sequoia_triforce.h"
HIERGEN_PATH = REPO_ROOT / "src" / "hiergen_model.h"

HARNESS_CPP = r"""
#include "photon_sequoia_triforce.h"

#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace photon_spec;

static void print_int_vec(const std::vector<int> & v) {
    std::cout << "[";
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) std::cout << ",";
        std::cout << v[i];
    }
    std::cout << "]";
}

static void print_u64_vec(const std::vector<uint64_t> & v) {
    std::cout << "[";
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) std::cout << ",";
        std::cout << v[i];
    }
    std::cout << "]";
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        std::cerr << "usage: harness <mode> [args...]\n";
        return 2;
    }
    const std::string mode = argv[1];
    std::cout << std::setprecision(15);

    if (mode == "dp_grid") {
        // args: max_n max_d p0 p1 ...
        const int max_n = std::stoi(argv[2]);
        const int max_d = std::stoi(argv[3]);
        std::vector<double> p;
        for (int i = 4; i < argc; ++i) {
            p.push_back(std::stod(argv[i]));
        }
        SequoiaTreeOptimizer opt(p, max_n, max_d);
        std::cout << "{";
        bool first = true;
        for (int n = 1; n <= max_n; ++n) {
            for (int d = 0; d <= max_d; ++d) {
                const auto topo = opt.optimize_for_budget(n, d);
                if (!first) std::cout << ",";
                first = false;
                std::cout << "\"" << n << "_" << d << "\":{"
                          << "\"dp\":" << opt.expected_tokens(n, d) << ","
                          << "\"eval\":" << topo.evaluate_expected_tokens(opt.positional_probs()) << ","
                          << "\"budget\":" << topo.budget << ","
                          << "\"max_depth\":" << topo.max_depth << ","
                          << "\"parent\":";
                print_int_vec(topo.parent);
                std::cout << ",\"rank\":";
                print_int_vec(topo.sibling_rank);
                std::cout << ",\"mask\":";
                print_u64_vec(topo.ancestor_mask);
                std::cout << "}";
            }
        }
        std::cout << "}\n";
        return 0;
    }

    if (mode == "hw_opt") {
        // Test hardware-aware (N*, D*) selection with realistic GPU verify-cost curve.
        const std::vector<double> p = {0.5608, 0.1077, 0.0539, 0.0343, 0.0236, 0.0186, 0.0146, 0.0122};
        const int max_n = 64;
        const int max_d = 12;
        const double draft_ms = std::stod(argv[2]);
        std::vector<double> latency(static_cast<size_t>(max_n + 1), 0.0);
        // Roofline verify curve: nearly flat up to N=16, then gentle linear slope.
        for (int n = 1; n <= max_n; ++n) {
            latency[static_cast<size_t>(n)] = 10.0 + 0.04 * static_cast<double>(std::min(n, 16))
                                            + 0.35 * static_cast<double>(std::max(0, n - 16));
        }
        SequoiaTreeOptimizer opt(p, max_n, max_d);
        const auto best = opt.optimize_hardware_aware(latency, max_d, draft_ms);

        // Compute brute-force best (n, d) over DP table for verification.
        int ref_n = 1, ref_d = 0;
        double ref_score = -1.0;
        for (int n = 1; n <= max_n; ++n) {
            for (int d = 0; d <= std::min(max_d, n - 1); ++d) {
                const double score = opt.expected_tokens(n, d) /
                                     (latency[static_cast<size_t>(n)] + static_cast<double>(d) * draft_ms);
                if (score > ref_score + 1.0e-12) {
                    ref_score = score;
                    ref_n = n;
                    ref_d = d;
                }
            }
        }
        std::cout << "{"
                  << "\"best_n\":" << best.budget << ","
                  << "\"best_d\":" << best.max_depth << ","
                  << "\"expected_tokens\":" << best.expected_tokens << ","
                  << "\"verify_ms\":" << best.verify_latency_ms << ","
                  << "\"total_ms\":" << best.total_step_latency_ms << ","
                  << "\"tps\":" << best.throughput_tps << ","
                  << "\"ref_n\":" << ref_n << ","
                  << "\"ref_d\":" << ref_d << ","
                  << "\"ref_score\":" << ref_score
                  << "}\n";
        return 0;
    }

    if (mode == "tree_compare") {
        // Compare Sequoia DP optimal tree vs fixed chain and complete binary tree.
        const std::vector<double> p = {0.5608, 0.1077, 0.0539, 0.0343, 0.0236, 0.0186, 0.0146, 0.0122};
        SequoiaTreeOptimizer opt(p, 64, 12);
        const std::vector<int> budgets = {8, 16, 32, 64};
        std::cout << "{";
        for (size_t i = 0; i < budgets.size(); ++i) {
            const int n = budgets[i];
            const auto seq = opt.optimize_for_budget(n, 12);
            const auto chain = SequoiaTreeOptimizer::make_chain_topology(n, p);
            const auto binary = SequoiaTreeOptimizer::make_binary_tree_topology(n, p);
            if (i) std::cout << ",";
            std::cout << "\"" << n << "\":{"
                      << "\"sequoia\":" << seq.expected_tokens << ","
                      << "\"sequoia_eval\":" << seq.evaluate_expected_tokens(p) << ","
                      << "\"sequoia_depth\":" << seq.max_depth << ","
                      << "\"chain\":" << chain.expected_tokens << ","
                      << "\"binary\":" << binary.expected_tokens << ","
                      << "\"gain_vs_chain\":" << (seq.expected_tokens / chain.expected_tokens) << ","
                      << "\"gain_vs_binary\":" << (seq.expected_tokens / binary.expected_tokens)
                      << "}";
        }
        std::cout << "}\n";
        return 0;
    }

    if (mode == "mc_wor") {
        // Monte-Carlo distribution parity + without-replacement vs with-replacement dominance.
        const int trials = std::stoi(argv[2]);
        const int k = std::stoi(argv[3]);
        const std::vector<double> target = {0.34, 0.24, 0.16, 0.11, 0.07, 0.04, 0.025, 0.015};
        const std::vector<double> draft  = {0.42, 0.14, 0.19, 0.06, 0.09, 0.05, 0.03,  0.02};
        const size_t V = target.size();

        std::mt19937_64 rng_wor(20261218ULL);
        std::mt19937_64 rng_wr(20261219ULL);

        std::vector<uint64_t> counts_wor(V, 0);
        std::vector<uint64_t> counts_wr(V, 0);
        uint64_t accept_wor = 0;
        uint64_t accept_wr = 0;
        uint64_t duplicate_violations = 0;

        for (int t = 0; t < trials; ++t) {
            // Without-replacement sampling + verification
            const auto kids_wor = SequoiaWithoutReplacementVerifier::sample_children_without_replacement(
                draft, k, rng_wor);
            for (size_t a = 0; a < kids_wor.size(); ++a) {
                for (size_t b = a + 1; b < kids_wor.size(); ++b) {
                    if (kids_wor[a] == kids_wor[b]) {
                        ++duplicate_violations;
                    }
                }
            }
            const auto res_wor = SequoiaWithoutReplacementVerifier::verify_siblings_without_replacement(
                target, draft, kids_wor, rng_wor);
            counts_wor[static_cast<size_t>(res_wor.output_token)]++;
            if (res_wor.accepted_child_index >= 0) {
                ++accept_wor;
            }

            // With-replacement independent sampling + verification
            std::vector<int32_t> kids_wr;
            kids_wr.reserve(static_cast<size_t>(k));
            for (int j = 0; j < k; ++j) {
                kids_wr.push_back(detail::sample_categorical(draft, rng_wr));
            }
            const auto res_wr = SequoiaWithoutReplacementVerifier::verify_siblings_with_replacement(
                target, draft, kids_wr, rng_wr);
            counts_wr[static_cast<size_t>(res_wr.output_token)]++;
            if (res_wr.accepted_child_index >= 0) {
                ++accept_wr;
            }
        }

        double tv_wor = 0.0;
        double tv_wr = 0.0;
        for (size_t v = 0; v < V; ++v) {
            tv_wor += std::abs(static_cast<double>(counts_wor[v]) / trials - target[v]);
            tv_wr += std::abs(static_cast<double>(counts_wr[v]) / trials - target[v]);
        }
        tv_wor *= 0.5;
        tv_wr *= 0.5;

        std::cout << "{"
                  << "\"tv_wor\":" << tv_wor << ","
                  << "\"tv_wr\":" << tv_wr << ","
                  << "\"accept_rate_wor\":" << (static_cast<double>(accept_wor) / trials) << ","
                  << "\"accept_rate_wr\":" << (static_cast<double>(accept_wr) / trials) << ","
                  << "\"duplicate_violations\":" << duplicate_violations
                  << "}\n";
        return 0;
    }

    if (mode == "mc_triforce_3level") {
        // Monte-Carlo exact distribution parity for 3-level TriForce lossless verification
        // (Level 0 q0 -> Level 1 q1 -> Level 2 p2).
        const int trials = std::stoi(argv[2]);
        const std::vector<double> q0 = {0.50, 0.22, 0.13, 0.08, 0.05, 0.02};
        const std::vector<double> q1 = {0.38, 0.28, 0.15, 0.09, 0.06, 0.04};
        const std::vector<double> p2 = {0.30, 0.25, 0.18, 0.12, 0.09, 0.06};
        const size_t V = p2.size();
        const int gamma0 = 3;

        std::mt19937_64 rng(99887766ULL);
        std::vector<uint64_t> first_tok_counts(V, 0);
        uint64_t total_tokens = 0;

        for (int t = 0; t < trials; ++t) {
            std::vector<int32_t> l0_toks;
            std::vector<std::vector<double>> l0_ps;
            std::vector<std::vector<double>> l1_ps;
            std::vector<std::vector<double>> l2_ps;
            for (int j = 0; j < gamma0; ++j) {
                l0_toks.push_back(detail::sample_categorical(q0, rng));
                l0_ps.push_back(q0);
                l1_ps.push_back(q1);
                l2_ps.push_back(p2);
            }
            l1_ps.push_back(q1);  // bonus pos for L0->L1
            l2_ps.push_back(p2);  // extra pos for L1->L2
            l2_ps.push_back(p2);  // bonus pos for L1->L2

            const auto res = TriForceCoarseDraftController::verify_three_level_step(
                l0_toks, l0_ps, l1_ps, l2_ps, rng);
            first_tok_counts[static_cast<size_t>(res.tokens[0])]++;
            total_tokens += res.tokens.size();
        }

        double tv = 0.0;
        for (size_t v = 0; v < V; ++v) {
            tv += std::abs(static_cast<double>(first_tok_counts[v]) / trials - p2[v]);
        }
        tv *= 0.5;
        std::cout << "{"
                  << "\"tv_3level\":" << tv << ","
                  << "\"avg_tokens_per_step\":" << (static_cast<double>(total_tokens) / trials)
                  << "}\n";
        return 0;
    }

    if (mode == "triforce_scaling") {
        TriForceConfig cfg;
        cfg.coarse_kv_budget = 1024;
        cfg.max_stride = 32;
        cfg.max_micro_stride = 4;
        cfg.alpha0 = 0.65;
        cfg.alpha1 = 0.90;
        TriForceCoarseDraftController ctrl(cfg);
        const std::vector<int> contexts = {1024, 8192, 32768, 65536, 131072};
        std::cout << "{";
        for (size_t i = 0; i < contexts.size(); ++i) {
            const auto plan = ctrl.optimize_stride(contexts[i]);
            if (i) std::cout << ",";
            std::cout << "\"" << contexts[i] << "\":{"
                      << "\"micro_stride\":" << plan.optimal_micro_stride << ","
                      << "\"stride\":" << plan.optimal_stride << ","
                      << "\"expected_accepted\":" << plan.expected_accepted_l1 << ","
                      << "\"ar_tps\":" << plan.ar_tps << ","
                      << "\"triforce_tps\":" << plan.triforce_tps << ","
                      << "\"speedup\":" << plan.speedup
                      << "}";
        }
        std::cout << "}\n";
        return 0;
    }

    std::cerr << "unknown mode: " << mode << "\n";
    return 2;
}
"""


@pytest.fixture(scope="module")
def harness_binary():
    with tempfile.TemporaryDirectory(prefix="photon_w1_06_") as tmpdir:
        tmp = Path(tmpdir)
        src = tmp / "harness.cpp"
        exe = tmp / "harness"
        src.write_text(HARNESS_CPP, encoding="utf-8")
        cmd = [
            "g++",
            "-std=c++17",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Wpedantic",
            "-Werror",
            f"-I{REPO_ROOT / 'src'}",
            str(src),
            "-o",
            str(exe),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        assert res.returncode == 0, f"Harness compile failed:\n{res.stderr}"
        yield exe


def _run_harness(exe: Path, *args: str) -> dict:
    res = subprocess.run([str(exe), *args], capture_output=True, text=True, check=True)
    return json.loads(res.stdout)


def _brute_force_optimal_expected(n: int, d: int, p: tuple[float, ...]) -> float:
    """Exact exhaustive enumeration over all rooted ordered trees with <= n nodes,
    depth <= d, and branching <= len(p)."""
    k_max = len(p)

    @lru_cache(maxsize=None)
    def best_tree(budget: int, depth: int) -> float:
        if budget <= 0:
            return 0.0
        if budget == 1 or depth == 0:
            return 1.0
        rem = budget - 1

        def alloc_children(idx: int, left: int) -> float:
            if idx == k_max or left == 0:
                return 0.0
            # Option 1: stop adding more children (contiguous ranks 0..idx-1)
            best = 0.0
            # Option 2: allocate b >= 1 nodes to child idx
            for b in range(1, left + 1):
                cand = p[idx] * best_tree(b, depth - 1) + alloc_children(idx + 1, left - b)
                if cand > best:
                    best = cand
            return best

        return 1.0 + alloc_children(0, rem)

    return best_tree(n, d)


def test_dp_optimality_matches_brute_force(harness_binary: Path):
    """Exact O(N^2 D) DP matches exhaustive tree enumeration on all (n, d) for N <= 8, D <= 4."""
    test_vectors = [
        (0.5608, 0.1077, 0.0539, 0.0343),
        (0.80, 0.12, 0.05, 0.02),
        (0.35, 0.30, 0.20, 0.10),
    ]
    for p in test_vectors:
        data = _run_harness(harness_binary, "dp_grid", "8", "4", *[str(x) for x in p])
        for n in range(1, 9):
            for d in range(0, 5):
                entry = data[f"{n}_{d}"]
                bf = _brute_force_optimal_expected(n, d, p)
                assert math.isclose(entry["dp"], bf, rel_tol=1e-12, abs_tol=1e-12), (
                    f"DP mismatch for p={p}, n={n}, d={d}: dp={entry['dp']} vs bf={bf}"
                )
                assert math.isclose(entry["eval"], bf, rel_tol=1e-12, abs_tol=1e-12), (
                    f"Reconstructed tree eval mismatch for n={n}, d={d}: {entry['eval']} vs {bf}"
                )
                parent = entry["parent"]
                mask = entry["mask"]
                assert parent[0] == -1
                assert entry["budget"] == len(parent) <= n
                assert entry["max_depth"] <= d
                for u in range(1, len(parent)):
                    assert 0 <= parent[u] < u
                    # Ancestor mask must include root, parent, and self
                    assert (mask[u] & 1) == 1
                    assert (mask[u] & (1 << parent[u])) != 0
                    assert (mask[u] & (1 << u)) != 0


def test_hardware_aware_optimizer_picks_exact_optimum(harness_binary: Path):
    """Hardware-aware optimizer selects exact (N*, D*) maximizing f(N, D) / (t(N) + D * t_draft)."""
    for draft_ms in ("0.0", "0.35"):
        out = _run_harness(harness_binary, "hw_opt", draft_ms)
        assert out["best_n"] == out["ref_n"]
        assert out["best_d"] == out["ref_d"]
        assert math.isclose(out["tps"], out["ref_score"], rel_tol=1e-12, abs_tol=1e-12)
        assert out["best_n"] > 1


def test_sequoia_beats_fixed_chain_and_binary_trees(harness_binary: Path):
    """Sequoia DP optimal tree achieves higher expected accepted tokens than chain & binary trees."""
    out = _run_harness(harness_binary, "tree_compare")
    for budget_str in ("8", "16", "32", "64"):
        row = out[budget_str]
        assert math.isclose(row["sequoia"], row["sequoia_eval"], rel_tol=1e-12, abs_tol=1e-12)
        assert row["sequoia"] > row["chain"], f"N={budget_str}: Sequoia did not beat chain"
        assert row["sequoia"] > row["binary"], f"N={budget_str}: Sequoia did not beat binary"
    # At N=64, Sequoia substantially outperforms both fixed topologies
    assert out["64"]["gain_vs_chain"] > 1.30
    assert out["64"]["gain_vs_binary"] > 1.05


def test_without_replacement_monte_carlo_exact_parity_and_dominance(harness_binary: Path):
    """Without-replacement verification preserves exact target distribution (TV < 0.005),
    emits zero duplicate siblings, and strictly dominates with-replacement acceptance rate."""
    out = _run_harness(harness_binary, "mc_wor", "250000", "4")
    assert out["duplicate_violations"] == 0
    assert out["tv_wor"] < 0.005, f"Without-replacement TV too large: {out['tv_wor']}"
    assert out["tv_wr"] < 0.005, f"With-replacement TV too large: {out['tv_wr']}"
    assert out["accept_rate_wor"] > out["accept_rate_wr"] + 0.02, (
        f"Expected without-replacement ({out['accept_rate_wor']:.4f}) to strictly dominate "
        f"with-replacement ({out['accept_rate_wr']:.4f})"
    )


def test_triforce_three_level_exact_lossless_parity(harness_binary: Path):
    """3-level hierarchical verification (L0 -> L1 -> L2) preserves exact L2 target distribution."""
    out = _run_harness(harness_binary, "mc_triforce_3level", "250000")
    assert out["tv_3level"] < 0.005, f"3-level TriForce TV too large: {out['tv_3level']}"
    assert out["avg_tokens_per_step"] > 1.5


def test_triforce_long_context_scaling_and_speedup(harness_binary: Path):
    """TriForce optimal stride L*(S) grows with context length and delivers strong speedup at 32k..128k."""
    out = _run_harness(harness_binary, "triforce_scaling")
    s1k = out["1024"]
    s32k = out["32768"]
    s64k = out["65536"]
    s128k = out["131072"]

    assert s128k["stride"] >= s64k["stride"] >= s32k["stride"] >= s1k["stride"]
    assert s32k["speedup"] > 1.8
    assert s64k["speedup"] > 2.5
    assert s128k["speedup"] > 3.5
    assert s128k["speedup"] > s64k["speedup"] > s32k["speedup"]


def test_hiergen_opt_in_hook_preserves_defaults():
    """src/hiergen_model.h includes the new header and keeps spec_config opt-in (default nullptr)."""
    text = HIERGEN_PATH.read_text(encoding="utf-8")
    assert '#include "photon_sequoia_triforce.h"' in text
    assert "photon_plan_sequoia_triforce(" in text
    assert "const photon_spec::SequoiaTriForceConfig * spec_config = nullptr" in text
    assert HEADER_PATH.exists()
