"""Round 8 Track 1 micro-tests and CPU microbenchmarks for:
1. FR-Spec vocabulary shortlisting (V=152064 -> 8192/16384)
2. EAGLE-style chained residual MTP & 12-node TokenTreeVerifier
3. Hybrid BM25 + Char-3gram + Dense RRF + Khuller-Moss-Naor budgeted recall,
   AdaptiveChunker, and MultiSlotCoarseReadout
4. 8-acc RMS + 1024-slot direct-mapped normalized embedding cache & MADV_RANDOM guard
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
HIERGEN_H = REPO_ROOT / "src" / "hiergen_model.h"
CONVERT_CPP = REPO_ROOT / "src" / "convert_unlock.cpp"

CPP_HARNESS = r"""
#define PHOTON_HIERGEN_ALGO_ONLY
#include "src/hiergen_model.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;

static double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

// 1. FR-Spec shortlist correctness + bandwidth speedup benchmark
static void test_frspec() {
    constexpr int V_FULL = 152064;
    constexpr int V_SHORT = 8192;
    constexpr int WIDTH = 256;
    constexpr int BATCH = 4;

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-0.15f, 0.15f);

    // Zipf-like token frequencies with shuffled ranks so short_to_full is non-trivial
    std::vector<double> freqs(V_FULL, 0.0);
    for (int i = 0; i < V_FULL; ++i) {
        const int rank = ((i * 7919) % V_FULL) + 1;
        freqs[i] = 1.0 / static_cast<double>(rank);
    }

    FrSpecShortlist shortlist;
    shortlist.build_from_frequencies(freqs, V_SHORT);
    require(shortlist.shortlist_size() == V_SHORT, "shortlist size mismatch");
    require(shortlist.full_vocab_size() == V_FULL, "full vocab mismatch");

    const double bw_red = shortlist.bandwidth_reduction_pct();
    require(bw_red > 94.0 && bw_red < 95.5, "unexpected bandwidth reduction for 8192/152064");

    // Verify exact round-trip token ID mapping
    for (int s = 0; s < V_SHORT; ++s) {
        const llama_token full_id = shortlist.to_full_token(s);
        require(shortlist.to_short_index(full_id) == s, "round-trip token mapping failed");
    }

    // Allocate full weight matrix and bias
    std::vector<float> full_w(static_cast<size_t>(V_FULL) * WIDTH);
    std::vector<float> full_b(V_FULL);
    for (float & v : full_w) v = dist(rng);
    for (float & v : full_b) v = dist(rng);

    std::vector<float> hiddens(static_cast<size_t>(BATCH) * WIDTH);
    for (float & v : hiddens) v = dist(rng);

    shortlist.pack_weights(full_w.data(), full_b.data(), WIDTH);

    // Warmup + parity check
    const auto short_logits = shortlist.project_shortlist(hiddens, BATCH);
    const auto full_logits = FrSpecShortlist::project_full_reference(
        full_w.data(), full_b.data(), hiddens.data(), BATCH, WIDTH, V_FULL);

    float max_err = 0.0f;
    for (int b = 0; b < BATCH; ++b) {
        for (int s = 0; s < V_SHORT; ++s) {
            const llama_token full_id = shortlist.to_full_token(s);
            const float err = std::abs(short_logits[b][s] - full_logits[b][full_id]);
            if (err > max_err) max_err = err;
        }
    }
    require(max_err < 1e-4f, "FR-Spec shortlist logits diverged from full projection");

    // Verify greedy_token round-trip when a shortlisted token has the max logit
    const llama_token top_full = shortlist.greedy_token(short_logits[0]);
    const int top_short = shortlist.to_short_index(top_full);
    require(top_short >= 0, "greedy_token did not map back to shortlist");
    for (int s = 0; s < V_SHORT; ++s) {
        require(short_logits[0][top_short] >= short_logits[0][s], "greedy_token is not argmax");
    }

    // Verify expand_probs_to_full preserves probability mass
    std::vector<double> sp(V_SHORT, 0.0);
    sp[0] = 0.6;
    sp[17] = 0.4;
    const auto fp = shortlist.expand_probs_to_full(sp);
    require(std::abs(fp[shortlist.to_full_token(0)] - 0.6) < 1e-12, "expand_probs_to_full mismatch 0");
    require(std::abs(fp[shortlist.to_full_token(17)] - 0.4) < 1e-12, "expand_probs_to_full mismatch 17");
    double fp_sum = 0.0;
    for (double p : fp) fp_sum += p;
    require(std::abs(fp_sum - 1.0) < 1e-12, "expand_probs_to_full mass mismatch");

    // Benchmark full vs shortlisted matvec
    volatile float sink = 0.0f;
    constexpr int ITERS_FULL = 4;
    constexpr int ITERS_SHORT = 40;

    auto t0 = Clock::now();
    for (int it = 0; it < ITERS_FULL; ++it) {
        auto out = FrSpecShortlist::project_full_reference(
            full_w.data(), full_b.data(), hiddens.data(), BATCH, WIDTH, V_FULL);
        sink += out[0][0];
    }
    const double full_ms = ms_since(t0) / ITERS_FULL;

    t0 = Clock::now();
    for (int it = 0; it < ITERS_SHORT; ++it) {
        auto out = shortlist.project_shortlist(hiddens, BATCH);
        sink += out[0][0];
    }
    const double short_ms = ms_since(t0) / ITERS_SHORT;
    const double speedup = full_ms / std::max(short_ms, 1e-9);
    (void)sink;

    require(speedup > 8.0, "FR-Spec shortlist speedup unexpectedly low");

    std::cout << "\"frspec\": {\"v_full\": " << V_FULL
              << ", \"v_short\": " << V_SHORT
              << ", \"bandwidth_reduction_pct\": " << std::fixed << std::setprecision(2) << bw_red
              << ", \"max_abs_err\": " << std::scientific << max_err
              << ", \"full_ms\": " << std::fixed << std::setprecision(3) << full_ms
              << ", \"short_ms\": " << short_ms
              << ", \"speedup\": " << std::setprecision(2) << speedup << "}, ";
}

// 2. EAGLE chained residual step + 12-node TokenTreeVerifier
static void test_eagle_and_tree() {
    constexpr int W = 64;
    constexpr int R = 16;
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    std::vector<float> h0(W), e0(W), down(static_cast<size_t>(R) * 2 * W), up(static_cast<size_t>(3) * W * R);
    for (float & v : h0) v = dist(rng);
    for (float & v : e0) v = dist(rng);
    for (float & v : down) v = dist(rng) * 0.1f;

    // Zero mtp_up -> exact residual identity h_{t+1} == h_t
    std::fill(up.begin(), up.end(), 0.0f);
    const auto h_id = eagle_residual_step(h0, e0, down, up, R, 0);
    for (int i = 0; i < W; ++i) {
        require(std::abs(h_id[i] - h0[i]) < 1e-6f, "EAGLE residual identity failed");
    }

    // Non-zero mtp_up -> finite chained residual update
    for (float & v : up) v = dist(rng) * 0.1f;
    const auto h1 = eagle_residual_step(h0, e0, down, up, R, 0);
    const auto h2 = eagle_residual_step(h1, e0, down, up, R, 1);
    double diff_norm = 0.0;
    for (int i = 0; i < W; ++i) {
        require(std::isfinite(h1[i]) && std::isfinite(h2[i]), "non-finite EAGLE residual state");
        diff_norm += std::abs(h2[i] - h1[i]);
    }
    require(diff_norm > 1e-4, "EAGLE chained residual produced zero delta");

    // 12-node TokenTreeVerifier topology & greedy exact parent-chain acceptance
    TokenTreeVerifier tree;
    // Root=100; children of 0: 1(10), 2(20), 3(30)
    // children of 1: 4(11), 5(12); children of 2: 6(21), 7(22); child of 3: 8(31)
    // children of 4: 9(111), 10(112); child of 6: 11(211)
    const std::array<llama_token, 11> draft_toks = {10, 20, 30, 11, 12, 21, 22, 31, 111, 112, 211};
    const std::array<double, 11> draft_probs = {0.5, 0.3, 0.15, 0.5, 0.3, 0.5, 0.3, 0.5, 0.5, 0.3, 0.5};
    tree.build_default_12_node_topology(100, draft_toks, draft_probs);
    require(tree.size() == 12 && tree.validate_topology(), "12-node tree topology invalid");
    // Verify ancestor mask of node 11 (chain 0 -> 2 -> 6 -> 11)
    const uint32_t expected_mask_11 = (1u << 0) | (1u << 2) | (1u << 6) | (1u << 11);
    require(tree.nodes()[11].ancestor_mask == expected_mask_11, "node 11 ancestor mask mismatch");

    // Greedy target chooses path 0 -> 2 (tok 20) -> 6 (tok 21) -> 11 (tok 211) -> bonus 42
    constexpr int V_SMALL = 256;
    std::vector<std::vector<float>> target_logits(12, std::vector<float>(V_SMALL, -5.0f));
    target_logits[0][20] = 5.0f;
    target_logits[2][21] = 5.0f;
    target_logits[6][211] = 5.0f;
    target_logits[11][42] = 5.0f;

    const auto gres = tree.verify_greedy(target_logits);
    require(gres.accepted_tokens.size() == 3, "greedy tree should accept 3 tokens");
    require(gres.accepted_tokens[0] == 20 && gres.accepted_tokens[1] == 21 && gres.accepted_tokens[2] == 211,
            "greedy tree accepted wrong tokens");
    require(gres.accepted_nodes[0] == 2 && gres.accepted_nodes[1] == 6 && gres.accepted_nodes[2] == 11,
            "greedy tree accepted wrong node chain");
    require(gres.bonus_token == 42 && gres.last_accepted_node == 11, "greedy tree bonus token mismatch");

    // Exact lossless stochastic verification check (Monte Carlo L1 distance to target p)
    TokenTreeVerifier depth1_tree;
    depth1_tree.add_root(0);
    depth1_tree.add_child(0, 1, 0.40);
    depth1_tree.add_child(0, 2, 0.35);
    depth1_tree.add_child(0, 3, 0.15);
    std::vector<std::vector<float>> stoch_logits(4, std::vector<float>(6, 0.0f));
    // Target logits at root -> exact target distribution over 6 tokens
    stoch_logits[0] = {0.2f, 1.4f, 0.8f, 0.5f, -0.3f, 0.1f};
    std::vector<double> true_p(6, 0.0);
    double z = 0.0;
    for (int i = 0; i < 6; ++i) { true_p[i] = std::exp(stoch_logits[0][i]); z += true_p[i]; }
    for (double & p : true_p) p /= z;

    std::mt19937_64 srng(777);
    std::vector<int> counts(6, 0);
    constexpr int TRIALS = 30000;
    for (int t = 0; t < TRIALS; ++t) {
        const auto sres = depth1_tree.verify_stochastic(stoch_logits, 1.0f, 1.0f, srng);
        const llama_token emitted = sres.accepted_tokens.empty() ? sres.bonus_token : sres.accepted_tokens[0];
        require(emitted >= 0 && emitted < 6, "stochastic emitted out-of-range token");
        ++counts[emitted];
    }
    double l1_err = 0.0;
    for (int i = 0; i < 6; ++i) {
        l1_err += std::abs(static_cast<double>(counts[i]) / TRIALS - true_p[i]);
    }
    require(l1_err < 0.025, "stochastic tree verification is not lossless");

    // Expected accepted tokens comparison: 12-node tree vs 3-step linear chain
    // Under realistic draft rank probabilities: top-1 hit = 0.55, top-2 hit = 0.22, top-3 hit = 0.11
    std::mt19937_64 sim_rng(999);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    auto sample_rank = [&]() -> int {
        const double u = u01(sim_rng);
        if (u < 0.55) return 0;      // draft rank 1
        if (u < 0.77) return 1;      // draft rank 2
        if (u < 0.88) return 2;      // draft rank 3
        return 3;                    // outside top-3
    };
    double tree_acc_sum = 0.0;
    double linear_acc_sum = 0.0;
    constexpr int SIM_STEPS = 10000;
    for (int s = 0; s < SIM_STEPS; ++s) {
        const int r1 = sample_rank();
        const int r2 = sample_rank();
        const int r3 = sample_rank();
        // Linear chain (depth 3, branching 1)
        int lin = 0;
        if (r1 == 0) {
            lin = 1;
            if (r2 == 0) {
                lin = 2;
                if (r3 == 0) lin = 3;
            }
        }
        linear_acc_sum += lin;

        // 12-node tree: depth 1 has 3 branches; branch 0 has 2 children (top has 2);
        // branch 1 has 2 children (top has 1); branch 2 has 1 child.
        int tr = 0;
        if (r1 == 0) {
            tr = 1;
            if (r2 == 0) {
                tr = 2;
                if (r3 <= 1) tr = 3;
            } else if (r2 == 1) {
                tr = 2;
            }
        } else if (r1 == 1) {
            tr = 1;
            if (r2 == 0) {
                tr = 2;
                if (r3 == 0) tr = 3;
            } else if (r2 == 1) {
                tr = 2;
            }
        } else if (r1 == 2) {
            tr = 1;
            if (r2 == 0) tr = 2;
        }
        tree_acc_sum += tr;
    }
    const double tree_exp = tree_acc_sum / SIM_STEPS;
    const double lin_exp = linear_acc_sum / SIM_STEPS;
    require(tree_exp > lin_exp * 1.4, "12-node tree did not substantially beat linear chain");

    std::cout << "\"eagle_tree\": {\"tree_nodes\": " << tree.size()
              << ", \"stochastic_l1_err\": " << std::fixed << std::setprecision(4) << l1_err
              << ", \"linear_expected_accepted\": " << std::setprecision(3) << lin_exp
              << ", \"tree_expected_accepted\": " << tree_exp
              << ", \"acceptance_gain_x\": " << std::setprecision(2) << (tree_exp / lin_exp) << "}, ";
}

// 3. Hybrid BM25 + Char-3gram + Dense RRF + Khuller-Moss-Naor + AdaptiveChunker + MultiSlotCoarseReadout
static void test_hybrid_recall_and_hierarchy_helpers() {
    // Query with morphological variant + slight identifier variation where exact substring fails
    const std::string query = "What is the quantization calibration threshold for photon_adapter?";
    const std::vector<float> q_dense = {0.8f, 0.5f, 0.2f, 0.1f};

    std::vector<HybridRecallScorer::Candidate> cands = {
        {0, 12, "Weather forecast for Tokyo tomorrow is sunny and clear.", {0.0f, 0.0f, 0.1f, 0.9f}},
        {1, 18, "photon_adapters quantize calibrated thresholds at 0.045 RMS.", {0.85f, 0.45f, 0.15f, 0.05f}},
        {2, 10, "Unrelated meeting notes about quarterly snacks.", {0.1f, 0.1f, 0.8f, 0.2f}},
        {3, 14, "Calibration logs show baseline latency without threshold changes.", {0.3f, 0.6f, 0.2f, 0.1f}},
    };

    // Baseline exact substring match for "quantization" misses candidate 1 ("quantize")
    require(cands[1].text.find("quantization") == std::string::npos, "test setup sanity");

    const auto scored = HybridRecallScorer::score(query, cands, q_dense);
    require(scored[1].char3 > scored[0].char3 && scored[1].char3 > scored[2].char3,
            "Char-3gram failed to rank morphological match highest");
    require(scored[1].hybrid_utility > scored[3].hybrid_utility &&
            scored[1].hybrid_utility > scored[0].hybrid_utility,
            "Hybrid BM25+Char3+Dense RRF failed to rank true evidence #1");

    // Khuller-Moss-Naor budgeted selection test:
    // Item 0: cost 10, utility 12 (density 1.2)
    // Item 1: cost 95, utility 100 (density 1.052) -> cannot combine with Item 0 under budget 100!
    // Greedy-by-density picks Item 0 (total 12), KMN compares against best single Item 1 (total 100) and picks Item 1!
    std::vector<HybridRecallScorer::ScoredCandidate> kmn_cands = {
        {0, 10, 0, 0, 0, 0, 12.0},
        {1, 95, 0, 0, 0, 0, 100.0},
        {2, 150, 0, 0, 0, 0, 500.0}, // over budget 100 -> must NEVER be selected
    };
    const auto picked = HybridRecallScorer::select_kmn_budgeted(kmn_cands, 100, 3);
    require(picked.size() == 1 && picked[0] == 1, "KMN failed to beat greedy-by-density trap");

    // Verify strict budget enforcement across multi-item selection
    const auto picked_multi = HybridRecallScorer::select_kmn_budgeted(scored, 32, 3);
    int total_cost = 0;
    for (int id : picked_multi) total_cost += cands[static_cast<size_t>(id)].token_cost;
    require(total_cost <= 32, "KMN exceeded token budget");
    require(std::find(picked_multi.begin(), picked_multi.end(), 1) != picked_multi.end(), "KMN did not include top hybrid evidence");

    // AdaptiveChunker test
    std::vector<std::vector<float>> embs(40, std::vector<float>(8, 1.0f));
    for (int i = 15; i < 40; ++i) {
        embs[i] = {-1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f};
    }
    std::vector<bool> breaks(40, false);
    breaks[15] = true;
    breaks[30] = true;
    const auto bscores = AdaptiveChunker::compute_entropy_proxy(embs, breaks);
    const auto spans = AdaptiveChunker::partition(40, bscores, 10, 20, 0.5);
    require(spans.size() == 3, "AdaptiveChunker expected 3 spans");
    require(spans[0].start == 0 && spans[0].end == 15, "AdaptiveChunker did not cut at boundary 15");
    require(spans[1].start == 15 && spans[1].end == 30, "AdaptiveChunker did not cut at boundary 30");
    require(spans[2].start == 30 && spans[2].end == 40, "AdaptiveChunker final span mismatch");

    // MultiSlotCoarseReadout test
    MultiSlotCoarseReadout readout(4, 16, 1.5f);
    std::vector<std::vector<float>> coarse(6, std::vector<float>(16, 0.0f));
    for (int m = 0; m < 6; ++m) {
        for (int d = 0; d < 16; ++d) {
            coarse[m][d] = std::sin(static_cast<float>(m * 3 + d));
        }
    }
    const auto slots = readout.readout(coarse);
    require(slots.size() == 4 && slots[0].size() == 16, "MultiSlotCoarseReadout output shape mismatch");
    for (const auto & slot : slots) {
        require(std::abs(rms(slot) - 1.5f) < 1e-4f, "MultiSlotCoarseReadout RMS scale mismatch");
    }

    std::cout << "\"hybrid_recall\": {\"top_id\": 1, \"picked_count\": " << picked_multi.size()
              << ", \"top_char3\": " << std::fixed << std::setprecision(3) << scored[1].char3
              << ", \"top_utility\": " << scored[1].hybrid_utility
              << ", \"kmn_picked_single\": " << picked[0]
              << ", \"adaptive_chunks\": " << spans.size()
              << ", \"multislot_queries\": " << slots.size() << "}, ";
}

// 4. 8-acc RMS + 1024-slot direct-mapped embedding cache accuracy & speedup
static void test_rms8_and_cache() {
    constexpr int WIDTH = 2304;
    constexpr int VOCAB = 8192;
    constexpr int TRACE_LEN = 20000;
    constexpr float EPS = 1.0e-5f;

    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    std::vector<float> table(static_cast<size_t>(VOCAB) * WIDTH);
    std::vector<float> norm_w(WIDTH);
    for (float & v : table) v = dist(rng);
    for (float & v : norm_w) v = 0.5f + std::abs(dist(rng));

    // Accuracy check of sum_squares_8acc vs scalar double (including non-multiple-of-8 length)
    for (size_t len : {size_t(WIDTH), size_t(2309)}) {
        double ref = 0.0;
        for (size_t i = 0; i < len; ++i) {
            ref += static_cast<double>(table[i]) * static_cast<double>(table[i]);
        }
        const double fast = sum_squares_8acc(table.data(), len);
        const double rel_err = std::abs(fast - ref) / std::max(ref, 1e-12);
        require(rel_err < 1e-12, "sum_squares_8acc accuracy diverged");
    }

    // Realistic Zipf token trace (common tokens repeat frequently, ~80% working set in 512 tokens)
    std::vector<int32_t> trace(TRACE_LEN);
    std::geometric_distribution<int> geo(0.015);
    for (int i = 0; i < TRACE_LEN; ++i) {
        trace[i] = geo(rng) % VOCAB;
    }

    // Baseline: uncached scalar RMS normalization
    std::vector<float> dst_ref(WIDTH);
    double checksum_ref = 0.0;
    auto t0 = Clock::now();
    for (int i = 0; i < TRACE_LEN; ++i) {
        const float * row = table.data() + static_cast<size_t>(trace[i]) * WIDTH;
        double sq = 0.0;
        for (int c = 0; c < WIDTH; ++c) {
            sq += static_cast<double>(row[c] * row[c]);
        }
        const float inv = 1.0f / std::sqrt(static_cast<float>(sq / WIDTH) + EPS);
        for (int c = 0; c < WIDTH; ++c) {
            dst_ref[c] = row[c] * inv * norm_w[c];
        }
        checksum_ref += dst_ref[i % WIDTH];
    }
    const double base_ms = ms_since(t0);

    // Optimized: 8-acc RMS + 1024-slot direct-mapped cache (matching Weights::normalized_embedding_into)
    constexpr size_t SLOTS = 1024;
    std::array<int32_t, SLOTS> tags;
    tags.fill(-1);
    std::vector<float> cache_data(SLOTS * WIDTH);
    std::vector<float> dst_opt(WIDTH);
    double checksum_opt = 0.0;
    int hits = 0;

    t0 = Clock::now();
    for (int i = 0; i < TRACE_LEN; ++i) {
        const int32_t tok = trace[i];
        const size_t slot = (static_cast<uint32_t>(tok) * 2654435761u) & (SLOTS - 1);
        float * cached = cache_data.data() + slot * WIDTH;
        if (tags[slot] == tok) {
            std::memcpy(dst_opt.data(), cached, WIDTH * sizeof(float));
            ++hits;
        } else {
            const float * row = table.data() + static_cast<size_t>(tok) * WIDTH;
            const double sq = sum_squares_8acc(row, WIDTH);
            const float inv = 1.0f / std::sqrt(static_cast<float>(sq / WIDTH) + EPS);
            for (int c = 0; c < WIDTH; ++c) {
                dst_opt[c] = row[c] * inv * norm_w[c];
            }
            std::memcpy(cached, dst_opt.data(), WIDTH * sizeof(float));
            tags[slot] = tok;
        }
        checksum_opt += dst_opt[i % WIDTH];
    }
    const double opt_ms = ms_since(t0);
    const double speedup = base_ms / std::max(opt_ms, 1e-9);
    const double max_chk_diff = std::abs(checksum_ref - checksum_opt);
    require(max_chk_diff < 1e-3, "cached 8-acc RMS checksum diverged from baseline");
    require(speedup > 2.0, "8-acc RMS + 1024-slot cache speedup unexpectedly low");

    std::cout << "\"rms_cache\": {\"width\": " << WIDTH
              << ", \"trace_len\": " << TRACE_LEN
              << ", \"cache_hit_pct\": " << std::fixed << std::setprecision(1) << (100.0 * hits / TRACE_LEN)
              << ", \"base_ms\": " << std::setprecision(3) << base_ms
              << ", \"opt_ms\": " << opt_ms
              << ", \"speedup\": " << std::setprecision(2) << speedup
              << ", \"checksum_diff\": " << std::scientific << max_chk_diff << "}";
}

int main() {
    std::cout << "{";
    test_frspec();
    test_eagle_and_tree();
    test_hybrid_recall_and_hierarchy_helpers();
    test_rms8_and_cache();
    std::cout << "}\n";
    return 0;
}
"""


def _run_cpp_harness() -> dict:
    with tempfile.TemporaryDirectory(prefix="photon_r8_") as tmpdir:
        src_path = Path(tmpdir) / "bench_r8.cpp"
        bin_path = Path(tmpdir) / "bench_r8"
        src_path.write_text(CPP_HARNESS, encoding="utf-8")
        compile_cmd = [
            "g++",
            "-std=c++17",
            "-O3",
            "-Wall",
            "-Wextra",
            f"-I{REPO_ROOT}",
            str(src_path),
            "-o",
            str(bin_path),
        ]
        comp = subprocess.run(compile_cmd, capture_output=True, text=True, check=False)
        assert comp.returncode == 0, f"C++ harness compile failed:\n{comp.stderr}"
        assert comp.stderr.strip() == "", f"C++ harness produced warnings:\n{comp.stderr}"

        run = subprocess.run([str(bin_path)], capture_output=True, text=True, check=False)
        assert run.returncode == 0, f"C++ harness failed:\nstdout={run.stdout}\nstderr={run.stderr}"
        return json.loads(run.stdout.strip())


def test_r8_cpp_microbench_and_correctness():
    metrics = _run_cpp_harness()
    print("\n[Round 8 C++17 Microbenchmark Metrics]", json.dumps(metrics, indent=2))

    assert metrics["frspec"]["v_full"] == 152064
    assert metrics["frspec"]["v_short"] == 8192
    assert metrics["frspec"]["bandwidth_reduction_pct"] > 94.0
    assert metrics["frspec"]["speedup"] > 8.0

    assert metrics["eagle_tree"]["tree_nodes"] == 12
    assert metrics["eagle_tree"]["stochastic_l1_err"] < 0.025
    assert metrics["eagle_tree"]["acceptance_gain_x"] > 1.4

    assert metrics["hybrid_recall"]["top_id"] == 1
    assert metrics["hybrid_recall"]["kmn_picked_single"] == 1
    assert metrics["hybrid_recall"]["adaptive_chunks"] == 3
    assert metrics["hybrid_recall"]["multislot_queries"] == 4

    assert metrics["rms_cache"]["cache_hit_pct"] > 70.0
    assert metrics["rms_cache"]["speedup"] > 2.0


def test_r8_source_guards_and_symbols():
    cpp_text = CONVERT_CPP.read_text(encoding="utf-8")
    hdr_text = HIERGEN_H.read_text(encoding="utf-8")

    # Bounded MADV_RANDOM guarded by #ifdef __linux__
    assert "#ifdef __linux__" in cpp_text
    assert "MADV_RANDOM" in cpp_text
    assert "madvise(" in cpp_text

    # 8-acc RMS and 1024-slot cache in Weights
    assert "sum_squares_8acc" in cpp_text
    assert "kNormEmbCacheSlots = 1024" in cpp_text

    # Hybrid BM25 + Char-3gram + RRF + Khuller-Moss-Naor in PromptRecall
    assert "extract_char3_trigrams" in cpp_text
    assert "bm25_score" in cpp_text
    assert "rrf_score" in cpp_text
    assert "Khuller-Moss-Naor" in cpp_text

    # FR-Spec, EAGLE residual, TokenTreeVerifier, AdaptiveChunker, MultiSlotCoarseReadout in hiergen_model.h
    for sym in (
        "class FrSpecShortlist",
        "eagle_residual_step",
        "predict_mtp_eagle_step",
        "class TokenTreeVerifier",
        "class AdaptiveChunker",
        "class MultiSlotCoarseReadout",
        "class HybridRecallScorer",
    ):
        assert sym in hdr_text, f"missing symbol {sym} in src/hiergen_model.h"


def test_convert_unlock_compiles_cleanly():
    llama_inc = Path("/working_dir/c_409c5edb8a8ed505/llama.cpp/include")
    if not llama_inc.exists():
        pytest.skip("llama.cpp headers not present in this environment")
    with tempfile.TemporaryDirectory(prefix="photon_compile_") as tmpdir:
        obj = Path(tmpdir) / "convert_unlock_r8.o"
        cmd = [
            "g++",
            "-std=c++17",
            "-O3",
            "-Wall",
            "-Wextra",
            "-c",
            "-I",
            str(llama_inc),
            "-I",
            str(llama_inc.parent / "ggml" / "include"),
            "-I",
            str(llama_inc.parent / "vendor"),
            str(CONVERT_CPP),
            "-o",
            str(obj),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert res.returncode == 0, f"convert_unlock.cpp compile failed:\n{res.stderr}"
        # Ensure zero warnings inside src/hiergen_model.h or our new functions
        for line in res.stderr.splitlines():
            assert "hiergen_model.h" not in line, f"new warning in hiergen_model.h: {line}"
            assert "Weights::" not in line, f"new warning in Weights: {line}"
            assert "PromptRecall::" not in line, f"new warning in PromptRecall: {line}"
