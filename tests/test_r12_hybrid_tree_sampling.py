"""Round 12 PR 2 verification & benchmark suite for:
1. Fused single-pass SparseSamplerWorkspace + SparseDist residual identity
2. Unified HybridOptTreeBuilder + exact verify_hybrid_tree_exact (zero TV distance)
3. Zero-allocation FlatTreeBatch<32> + zero-copy logit view overhead
4. Closed-loop AdaptiveSpecController (EWMA + Roofline + high-entropy auto-bypass)
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"

CPP_HARNESS = r"""
#define PHOTON_HIERGEN_STANDALONE_R12
#include "hiergen_model.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <random>
#include <string>
#include <tuple>
#include <vector>

using Clock = std::chrono::steady_clock;

static double elapsed_us(Clock::time_point t0, Clock::time_point t1) {
    return std::chrono::duration<double, std::micro>(t1 - t0).count();
}

// Generate realistic Zipf-like LLM logits over V tokens.
static std::vector<float> make_logits(int32_t V, float scale, uint64_t seed, int32_t peak_offset = 0) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> noise(0.0f, 1.0f);
    std::vector<float> z(static_cast<size_t>(V));
    for (int32_t i = 0; i < V; ++i) {
        z[static_cast<size_t>(i)] = -8.0f + 1.2f * noise(rng);
    }
    // Place ~40 active modes with Zipfian decay.
    for (int32_t k = 0; k < 40; ++k) {
        const int32_t tok = (peak_offset + k * 997) % V;
        z[static_cast<size_t>(tok)] = scale * (10.0f - 2.2f * std::log(static_cast<float>(k + 1)));
    }
    return z;
}

static void run_sparse_sampler_tests_and_bench() {
    constexpr int32_t V = 128256;
    constexpr int32_t K = 4;

    SparseSamplerWorkspace ws;
    ws.reserve(V);

    // 1a. Exact distribution parity vs dense softmax_top_p (min_p=0, top_k=0, rep_penalty=1.0).
    double max_tv_parity = 0.0;
    double max_res_mass_err = 0.0;
    const float temps[3] = {0.6f, 0.8f, 1.0f};
    const float top_ps[3] = {0.9f, 0.95f, 1.0f};

    SparseDist sp_p, sp_q;
    sp_p.reserve(2048);
    sp_q.reserve(2048);

    for (int c = 0; c < 3; ++c) {
        auto z_p = make_logits(V, 1.0f, 100u + c, 17);
        auto z_q = make_logits(V, 0.95f, 200u + c, 17);
        auto dense_p = softmax_top_p(z_p, temps[c], top_ps[c]);
        auto dense_q = softmax_top_p(z_q, temps[c], top_ps[c]);

        SparseSamplerParams params;
        params.temperature = temps[c];
        params.top_p = top_ps[c];
        ws.build_sparse_dist(z_p.data(), V, params, sp_p);
        ws.build_sparse_dist(z_q.data(), V, params, sp_q);

        // Compare dense_p vs sp_p (L1 / 2 = TV distance).
        std::vector<double> sp_dense(V, 0.0);
        for (const auto & e : sp_p.entries) {
            sp_dense[static_cast<size_t>(e.tok)] = static_cast<double>(e.prob);
        }
        double l1 = 0.0;
        for (int32_t i = 0; i < V; ++i) {
            l1 += std::abs(dense_p[static_cast<size_t>(i)] - sp_dense[static_cast<size_t>(i)]);
        }
        max_tv_parity = std::max(max_tv_parity, 0.5 * l1);

        // Compare exact sparse residual mass R_i = S_i + (1 - r_i) vs dense sum max(0, p - q).
        double dense_res = 0.0;
        for (int32_t i = 0; i < V; ++i) {
            const double d = dense_p[static_cast<size_t>(i)] - dense_q[static_cast<size_t>(i)];
            if (d > 0.0) dense_res += d;
        }
        const double sparse_res = ws.residual_mass(sp_p, sp_q);
        max_res_mass_err = std::max(max_res_mass_err, std::abs(dense_res - sparse_res));
    }

    // 1b. Verify RepPen + Min-P + Top-K + Top-P correctness against brute-force reference.
    auto z_ref = make_logits(4096, 1.0f, 777u, 5);
    std::vector<int32_t> recent = {5, 1002, 1999, 2996, 5}; // includes duplicate
    const float rep_pen = 1.25f;
    const float min_p = 0.05f;
    const int32_t top_k = 16;
    const float temp = 0.8f;
    const float top_p = 0.92f;

    SparseSamplerParams fused_params{temp, top_p, min_p, top_k, rep_pen};
    SparseDist sp_fused;
    ws.build_sparse_dist(z_ref.data(), 4096, fused_params, sp_fused,
                         recent.data(), static_cast<int32_t>(recent.size()));

    // Brute-force reference
    std::vector<float> z_mod = z_ref;
    std::vector<bool> seen(4096, false);
    for (int32_t t : recent) {
        if (!seen[static_cast<size_t>(t)]) {
            seen[static_cast<size_t>(t)] = true;
            z_mod[static_cast<size_t>(t)] = (z_mod[static_cast<size_t>(t)] > 0.0f)
                ? (z_mod[static_cast<size_t>(t)] / rep_pen)
                : (z_mod[static_cast<size_t>(t)] * rep_pen);
        }
    }
    const float m_ref = *std::max_element(z_mod.begin(), z_mod.end());
    const float z_floor_ref = m_ref + std::max(-18.0f * temp, temp * std::log(min_p));
    std::vector<std::pair<float, int32_t>> cand_ref;
    for (int32_t i = 0; i < 4096; ++i) {
        if (z_mod[static_cast<size_t>(i)] >= z_floor_ref) {
            cand_ref.push_back({z_mod[static_cast<size_t>(i)], i});
        }
    }
    std::sort(cand_ref.begin(), cand_ref.end(), [](const auto & a, const auto & b) {
        return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
    });
    if (static_cast<int32_t>(cand_ref.size()) > top_k) cand_ref.resize(top_k);
    double sum_ref = 0.0;
    std::vector<double> w_ref(cand_ref.size());
    for (size_t i = 0; i < cand_ref.size(); ++i) {
        w_ref[i] = std::exp((cand_ref[i].first - cand_ref[0].first) / temp);
        sum_ref += w_ref[i];
    }
    double kept_ref = 0.0;
    size_t cut_ref = 0;
    for (; cut_ref < cand_ref.size(); ++cut_ref) {
        kept_ref += w_ref[cut_ref];
        if (kept_ref >= top_p * sum_ref) { ++cut_ref; break; }
    }
    double fused_max_err = 0.0;
    require(sp_fused.size() == cut_ref, "fused RepPen+MinP+TopK+TopP support size mismatch");
    for (size_t i = 0; i < cut_ref; ++i) {
        require(sp_fused.entries[i].tok == cand_ref[i].second, "fused token order mismatch");
        const double ref_p = w_ref[i] / kept_ref;
        fused_max_err = std::max(fused_max_err, std::abs(ref_p - sp_fused.entries[i].prob));
    }

    // 1c. Benchmark: V=128,256, k=4 full verify step (4 drafts + 5 targets + residual).
    std::vector<std::vector<float>> draft_z(K), target_z(K + 1);
    for (int j = 0; j < K; ++j) draft_z[static_cast<size_t>(j)] = make_logits(V, 0.9f, 500u + j, 31 + j);
    for (int j = 0; j <= K; ++j) target_z[static_cast<size_t>(j)] = make_logits(V, 1.0f, 600u + j, 31 + j);

    std::mt19937_64 rng_dense(42), rng_sparse(42);
    volatile int32_t sink = 0;

    // Warmup
    SparseSamplerParams bench_params{0.8f, 0.95f, 0.02f, 64, 1.1f};
    std::vector<int32_t> recent_ctx(128);
    std::iota(recent_ctx.begin(), recent_ctx.end(), 100);
    SparseDist d_arr[K], t_dist;
    for (int j = 0; j < K; ++j) d_arr[j].reserve(512);
    t_dist.reserve(512);
    ws.build_sparse_dist(target_z[0].data(), V, bench_params, t_dist, recent_ctx.data(), 128);

    constexpr int ITERS = 25;
    // Dense baseline: softmax_top_p + sample_categorical + sample_residual
    auto t0 = Clock::now();
    for (int it = 0; it < ITERS; ++it) {
        std::vector<std::vector<double>> dq(K);
        for (int j = 0; j < K; ++j) {
            dq[static_cast<size_t>(j)] = softmax_top_p(draft_z[static_cast<size_t>(j)], 0.8f, 0.95f);
            sink ^= sample_categorical(dq[static_cast<size_t>(j)], rng_dense);
        }
        for (int j = 0; j < K; ++j) {
            auto tp = softmax_top_p(target_z[static_cast<size_t>(j)], 0.8f, 0.95f);
            sink ^= sample_residual(tp, dq[static_cast<size_t>(j)], rng_dense);
        }
        auto tp_bonus = softmax_top_p(target_z[K], 0.8f, 0.95f);
        sink ^= sample_categorical(tp_bonus, rng_dense);
    }
    auto t1 = Clock::now();
    const double dense_us = elapsed_us(t0, t1) / ITERS;

    // Fused SparseSamplerWorkspace (exact parity config: min_p=0, top_k=0, rep_penalty=1.0)
    SparseSamplerParams parity_params{0.8f, 0.95f, 0.0f, 0, 1.0f};
    auto t2 = Clock::now();
    for (int it = 0; it < ITERS; ++it) {
        for (int j = 0; j < K; ++j) {
            ws.build_sparse_dist(draft_z[static_cast<size_t>(j)].data(), V, parity_params, d_arr[j]);
            sink ^= SparseSamplerWorkspace::sample_categorical(d_arr[j], rng_sparse);
        }
        for (int j = 0; j < K; ++j) {
            ws.build_sparse_dist(target_z[static_cast<size_t>(j)].data(), V, parity_params, t_dist);
            sink ^= ws.sample_residual(t_dist, d_arr[j], rng_sparse);
        }
        ws.build_sparse_dist(target_z[K].data(), V, parity_params, t_dist);
        sink ^= SparseSamplerWorkspace::sample_categorical(t_dist, rng_sparse);
    }
    auto t3 = Clock::now();
    const double sparse_parity_us = elapsed_us(t2, t3) / ITERS;

    // Fused SparseSamplerWorkspace (full RepPen + Min-P + Top-K + Top-P)
    auto t4 = Clock::now();
    for (int it = 0; it < ITERS; ++it) {
        for (int j = 0; j < K; ++j) {
            ws.build_sparse_dist(draft_z[static_cast<size_t>(j)].data(), V, bench_params, d_arr[j],
                                 recent_ctx.data(), 128);
            sink ^= SparseSamplerWorkspace::sample_categorical(d_arr[j], rng_sparse);
        }
        for (int j = 0; j < K; ++j) {
            ws.build_sparse_dist(target_z[static_cast<size_t>(j)].data(), V, bench_params, t_dist,
                                 recent_ctx.data(), 128);
            sink ^= ws.sample_residual(t_dist, d_arr[j], rng_sparse);
        }
        ws.build_sparse_dist(target_z[K].data(), V, bench_params, t_dist, recent_ctx.data(), 128);
        sink ^= SparseSamplerWorkspace::sample_categorical(t_dist, rng_sparse);
    }
    auto t5 = Clock::now();
    const double sparse_full_us = elapsed_us(t4, t5) / ITERS;

    std::printf("SPARSE_RESULT %.8f %.8f %.8f %.2f %.2f %.2f %.2f %.2f\n",
                max_tv_parity, max_res_mass_err, fused_max_err,
                dense_us, sparse_parity_us, dense_us / sparse_parity_us,
                sparse_full_us, dense_us / sparse_full_us);
    (void)sink;
}

static void run_hybrid_tree_tests_and_bench() {
    constexpr int32_t SMALL_V = 12;
    SparseSamplerWorkspace ws;
    ws.reserve(SMALL_V + 8);

    // 2a. Monte-Carlo exactness test (N=200,000) of verify_hybrid_tree_exact:
    // Root has 1 deterministic suffix child (sibling 0) + 3 stochastic MTP children
    // drawn independently from distinct proposal distributions q_0, q_1, q_2 != p_root.
    SparseDist p_root;
    p_root.entries = {
        {0, 0.24f}, {1, 0.19f}, {2, 0.14f}, {3, 0.11f},
        {4, 0.09f}, {5, 0.07f}, {6, 0.05f}, {7, 0.04f},
        {8, 0.03f}, {9, 0.02f}, {10, 0.01f}, {11, 0.01f}
    };
    // Distinct intentionally mismatched draft proposals.
    SparseDist q0, q1, q2;
    q0.entries = {{1, 0.35f}, {0, 0.20f}, {3, 0.18f}, {4, 0.12f}, {7, 0.10f}, {9, 0.05f}};
    q1.entries = {{2, 0.30f}, {0, 0.25f}, {5, 0.20f}, {6, 0.15f}, {8, 0.10f}};
    q2.entries = {{3, 0.28f}, {4, 0.22f}, {5, 0.18f}, {1, 0.16f}, {10, 0.10f}, {11, 0.06f}};
    SparseDist draft_dists[3] = {q0, q1, q2};

    std::mt19937_64 rng(20261217ULL);
    std::array<int64_t, SMALL_V> counts{};
    constexpr int64_t N_TRIALS = 200000;

    SparseDist target_dists[5];
    target_dists[0] = p_root;
    for (int i = 1; i < 5; ++i) target_dists[i] = p_root;

    SparseDist p_rem_scratch;
    p_rem_scratch.reserve(SMALL_V);

    for (int64_t t = 0; t < N_TRIALS; ++t) {
        // Draw fresh independent stochastic proposals x_c ~ q_c for each trial!
        const int32_t x_suf = 2; // deterministic suffix sibling 0
        const int32_t x0 = SparseSamplerWorkspace::sample_categorical(q0, rng);
        const int32_t x1 = SparseSamplerWorkspace::sample_categorical(q1, rng);
        const int32_t x2 = SparseSamplerWorkspace::sample_categorical(q2, rng);

        HybridOptTree tree;
        tree.clear();
        tree.nodes[0] = {99, -1, 0, 1.0f, true, -1};
        tree.nodes[1] = {x_suf, 0, 1, 0.85f, true, -1};  // deterministic suffix
        tree.nodes[2] = {x0, 0, 1, 0.60f, false, 0};     // stochastic MTP 0
        tree.nodes[3] = {x1, 0, 1, 0.50f, false, 1};     // stochastic MTP 1
        tree.nodes[4] = {x2, 0, 1, 0.40f, false, 2};     // stochastic MTP 2
        tree.n_nodes = 5;
        tree.rebuild_children();
        require(tree.nodes[static_cast<size_t>(tree.children[0][0])].is_deterministic,
                "deterministic suffix must be sibling 0");

        const auto res = verify_hybrid_tree_exact(tree, target_dists, draft_dists, ws, rng, p_rem_scratch);
        require(res.n_emitted >= 1, "must emit at least 1 token");
        const int32_t first_tok = res.emitted_tokens[0];
        require(first_tok >= 0 && first_tok < SMALL_V, "emitted token out of range");
        ++counts[static_cast<size_t>(first_tok)];
    }

    double tv_dist = 0.0;
    for (const auto & e : p_root.entries) {
        const double emp = static_cast<double>(counts[static_cast<size_t>(e.tok)]) / static_cast<double>(N_TRIALS);
        tv_dist += std::abs(emp - static_cast<double>(e.prob));
    }
    tv_dist *= 0.5;

    // 2b. Tok/step gain: Unified Hybrid OPT-Tree (B=12, D=5) vs Linear k=4 across
    // sharp, mixed, and flat regimes.
    HybridOptTreeBuilder builder;
    auto eval_regime = [&](double suffix_hit_p, double top1_p, double top2_p, double top3_p, int trials) {
        std::mt19937_64 r(9001ULL + static_cast<uint64_t>(top1_p * 1000));
        double sum_lin = 0.0, sum_tree = 0.0;

        // Build target distribution over 12 tokens.
        SparseDist p_node;
        const double rest = std::max(0.0, 1.0 - top1_p - top2_p - top3_p);
        p_node.entries = {
            {0, static_cast<float>(top1_p)},
            {1, static_cast<float>(top2_p)},
            {2, static_cast<float>(top3_p)},
        };
        for (int32_t tok = 3; tok < SMALL_V; ++tok) {
            p_node.entries.push_back({tok, static_cast<float>(rest / (SMALL_V - 3))});
        }
        // Realistic MTP draft distribution: sharper agreement in sharp regime,
        // partial shift onto secondary modes in mixed/flat regimes.
        SparseDist q_mtp;
        const double q0 = std::clamp(top1_p * 0.80, 0.04, 0.85);
        const double q1 = std::clamp(top2_p * 0.90 + (1.0 - top1_p) * 0.10, 0.04, 1.0 - q0 - 0.10);
        const double q2 = std::clamp(top3_p * 0.85 + (1.0 - top1_p) * 0.10, 0.04, 1.0 - q0 - q1 - 0.06);
        const double qrest = std::max(0.0, 1.0 - q0 - q1 - q2);
        // Shift part of draft tail mass to out-of-support tokens [12..19] to model realistic draft mismatch.
        q_mtp.entries = {
            {0, static_cast<float>(q0)},
            {1, static_cast<float>(q1)},
            {2, static_cast<float>(q2)},
        };
        for (int32_t tok = 3; tok < SMALL_V; ++tok) {
            q_mtp.entries.push_back({tok, static_cast<float>(0.35 * qrest / (SMALL_V - 3))});
        }
        for (int32_t tok = SMALL_V; tok < SMALL_V + 8; ++tok) {
            q_mtp.entries.push_back({tok, static_cast<float>(0.65 * qrest / 8.0)});
        }

        std::array<SparseDist, 32> targets;
        targets.fill(p_node);
        std::array<SparseDist, 32> drafts;
        drafts.fill(q_mtp);

        std::uniform_real_distribution<double> uni(0.0, 1.0);
        for (int it = 0; it < trials; ++it) {
            // Linear k=4 baseline (no suffix, branching=1)
            HybridOptTree lin_tree;
            builder.build(
                lin_tree, 0, 4, 4, nullptr, nullptr, 0,
                [&](int32_t /*parent*/, int32_t /*depth*/, HybridTreeProposal * out, int32_t /*cap*/) -> int32_t {
                    const int32_t tok = SparseSamplerWorkspace::sample_categorical(q_mtp, r);
                    out[0] = {tok, std::max(0.05f, q_mtp.prob_of(tok)), false, 0};
                    return 1;
                });
            sum_lin += verify_hybrid_tree_exact(lin_tree, targets.data(), drafts.data(), ws, r, p_rem_scratch).n_emitted;

            // Unified Hybrid OPT-Tree (B=12, D=5): suffix chain + branching stochastic MTP
            int32_t suf_toks[5];
            float suf_probs[5];
            const bool suf_matches = (uni(r) < suffix_hit_p);
            for (int d = 0; d < 5; ++d) {
                suf_toks[d] = suf_matches ? 0 : (3 + d);
                suf_probs[d] = suf_matches ? 0.88f : 0.35f;
            }
            HybridOptTree opt_tree;
            builder.build(
                opt_tree, 0, 12, 5, suf_toks, suf_probs, 5,
                [&](int32_t /*parent*/, int32_t /*depth*/, HybridTreeProposal * out, int32_t /*cap*/) -> int32_t {
                    // Primary stochastic MTP continuation + secondary stochastic branch.
                    const float primary_accept = static_cast<float>(std::clamp(0.35 + 0.60 * top1_p, 0.35, 0.90));
                    const int32_t tok0 = SparseSamplerWorkspace::sample_categorical(q_mtp, r);
                    const int32_t tok1 = SparseSamplerWorkspace::sample_categorical(q_mtp, r);
                    out[0] = {tok0, primary_accept, false, 0};
                    out[1] = {tok1, primary_accept * 0.45f, false, 0};
                    return 2;
                });
            sum_tree += verify_hybrid_tree_exact(opt_tree, targets.data(), drafts.data(), ws, r, p_rem_scratch).n_emitted;
        }
        return std::pair<double, double>{sum_lin / trials, sum_tree / trials};
    };

    const auto sharp = eval_regime(0.75, 0.78, 0.12, 0.05, 5000);
    const auto mixed = eval_regime(0.45, 0.48, 0.24, 0.12, 5000);
    const auto flat  = eval_regime(0.10, 0.18, 0.15, 0.13, 5000);

    std::printf("HYBRID_RESULT %.6f %.3f %.3f %.3f %.3f %.3f %.3f\n",
                tv_dist, sharp.first, sharp.second, mixed.first, mixed.second, flat.first, flat.second);
}

static void run_flat_tree_batch_tests_and_bench() {
    // Build a 13-node tree (root + 12 draft nodes, 5 leaves, depth up to 4).
    // Tree edges: 0->{1,2,3}, 1->{4,5}, 2->6, 3->7, 4->8, 6->9, 7->{10,11}, 8->12.
    const int32_t toks[13]    = {10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22};
    const int32_t parents[13] = {-1,  0,  0,  0,  1,  1,  2,  3,  4,  6,  7,  7,  8};
    constexpr llama_pos base_pos = 512;

    FlatTreeBatch<32> batch;
    batch.build(toks, parents, 13, base_pos);

    require(batch.n_nodes == 13, "FlatTreeBatch node count mismatch");
    require(batch.n_leaves == 5, "FlatTreeBatch leaf count mismatch");

    // Verify all invariants: pos, depth, ancestor_mask, leaf_seq_mask.
    for (int32_t i = 0; i < batch.n_nodes; ++i) {
        // Walk path to root
        uint32_t expected_anc = 0u;
        int32_t d = 0;
        for (int32_t u = i; u >= 0; u = parents[u]) {
            expected_anc |= (1u << u);
            if (u != i) ++d;
        }
        require(batch.depth[static_cast<size_t>(i)] == d, "depth invariant failed");
        require(batch.pos[static_cast<size_t>(i)] == base_pos + d, "pos invariant failed");
        require(batch.ancestor_mask[static_cast<size_t>(i)] == expected_anc, "ancestor_mask invariant failed");

        // Winning seq must be a leaf whose ancestor_mask includes i.
        const int32_t wseq = batch.winning_seq_for_node(i);
        const int32_t leaf_node = batch.leaf_nodes[static_cast<size_t>(wseq)];
        require((batch.ancestor_mask[static_cast<size_t>(leaf_node)] & (1u << i)) != 0u,
                "winning_seq leaf does not contain node");
        require(batch.keep_end_for_node(i) == base_pos + d + 1, "keep_end invariant failed");
    }
    // Root must belong to ALL 5 leaf sequences.
    require(batch.leaf_seq_mask[0] == ((1u << 5) - 1u), "root leaf_seq_mask must contain all leaves");
    // Each leaf must belong to exactly 1 leaf sequence.
    for (int32_t s = 0; s < batch.n_leaves; ++s) {
        const int32_t ln = batch.leaf_nodes[static_cast<size_t>(s)];
        require(batch.leaf_seq_mask[static_cast<size_t>(ln)] == (1u << s), "leaf seq_mask must be singleton");
    }

    // Zero-copy logit view overhead benchmark vs copying 13 x 128,256 floats.
    constexpr int32_t V = 128256;
    std::vector<float> llama_buf(static_cast<size_t>(13) * V, 0.25f);
    volatile float sink = 0.0f;
    constexpr int ITERS = 100;

    auto t0 = Clock::now();
    for (int it = 0; it < ITERS; ++it) {
        std::vector<std::vector<float>> copied;
        copied.reserve(13);
        for (int i = 0; i < 13; ++i) {
            const float * row = llama_buf.data() + static_cast<size_t>(i) * V;
            copied.emplace_back(row, row + V);
        }
        sink += copied[12][0];
    }
    auto t1 = Clock::now();
    const double copy_us = elapsed_us(t0, t1) / ITERS;

    auto t2 = Clock::now();
    for (int it = 0; it < ITERS; ++it) {
        FlatTreeBatch<32> fb;
        fb.build(toks, parents, 13, base_pos);
        std::array<const float *, 32> views{};
        for (int i = 0; i < fb.n_nodes; ++i) {
            views[static_cast<size_t>(i)] = llama_buf.data() + static_cast<size_t>(i) * V;
        }
        sink += views[12][0];
    }
    auto t3 = Clock::now();
    const double zc_us = elapsed_us(t2, t3) / ITERS;

    std::printf("FLAT_RESULT %d %d %.2f %.4f %.1f\n",
                batch.n_nodes, batch.n_leaves, copy_us, zc_us, copy_us / std::max(zc_us, 1e-6));
    (void)sink;
}

static void run_adaptive_controller_tests_and_bench() {
    // 3-phase entropy mix:
    // Phase 1 (120 steps): Sharp/repetitive (alpha = 0.82)
    // Phase 2 (120 steps): High-entropy/flat (alpha = 0.08) -> should trigger auto-bypass + B=2 probes
    // Phase 3 (120 steps): Mixed/structured (alpha = 0.62) -> should recover from bypass via probe
    struct Phase {
        int steps;
        double true_alpha;
    };
    const Phase phases[3] = {{120, 0.82}, {120, 0.08}, {120, 0.62}};
    const double base_verify_ms = 10.0;
    const double slope_verify_ms = 0.35;
    const double draft_depth_ms = 0.70;

    auto simulate_policy = [&](const char * mode, AdaptiveSpecController * ctrl_out) {
        std::mt19937_64 rng(12345ULL);
        std::uniform_real_distribution<double> uni(0.0, 1.0);
        AdaptiveSpecController ctrl;
        double total_toks = 0.0;
        double total_ms = 0.0;
        int phase2_bypass = 0;
        int phase3_active = 0;

        for (int ph = 0; ph < 3; ++ph) {
            const double alpha = phases[ph].true_alpha;
            for (int step = 0; step < phases[ph].steps; ++step) {
                int32_t B = 0, D = 0;
                bool is_probe = false;
                if (std::string(mode) == "none") {
                    B = 0; D = 0;
                } else if (std::string(mode) == "fixed_k4") {
                    B = 4; D = 4;
                } else if (std::string(mode) == "fixed_b16") {
                    B = 16; D = 6;
                } else {
                    auto dec = ctrl.select(16, 6);
                    B = dec.budget;
                    D = dec.depth;
                    is_probe = dec.is_probe;
                    if (ph == 1 && dec.is_bypass) ++phase2_bypass;
                    if (ph == 2 && B > 0 && !is_probe) ++phase3_active;
                }

                // Simulate stochastic acceptance along tree of (B, D).
                int32_t accepted = 0;
                if (B > 0 && D > 0) {
                    const double avg_w = std::max(1.0, static_cast<double>(B) / static_cast<double>(D));
                    const double w_eff = 1.0 + 0.65 * std::log(1.0 + std::max(0.0, avg_w - 1.0));
                    const double a_eff = 1.0 - std::pow(1.0 - alpha, w_eff);
                    for (int d = 0; d < D; ++d) {
                        if (uni(rng) < a_eff) {
                            ++accepted;
                        } else {
                            break;
                        }
                    }
                }
                const double draft_ms = (B > 0) ? (draft_depth_ms * D) : 0.0;
                const double verify_ms = base_verify_ms + slope_verify_ms * B;
                total_toks += (1.0 + accepted);
                total_ms += (draft_ms + verify_ms);

                if (std::string(mode) == "adaptive") {
                    ctrl.observe(B, accepted, draft_ms, verify_ms, B + 1, D, is_probe);
                }
            }
        }
        if (ctrl_out) *ctrl_out = ctrl;
        return std::make_tuple(1000.0 * total_toks / total_ms, phase2_bypass, phase3_active);
    };

    AdaptiveSpecController ctrl;
    const auto [tps_none, _1, _2] = simulate_policy("none", nullptr);
    const auto [tps_k4, _3, _4] = simulate_policy("fixed_k4", nullptr);
    const auto [tps_b16, _5, _6] = simulate_policy("fixed_b16", nullptr);
    const auto [tps_adapt, p2_bypass, p3_active] = simulate_policy("adaptive", &ctrl);

    std::printf("ADAPT_RESULT %.2f %.2f %.2f %.2f %d %d %d\n",
                tps_none, tps_k4, tps_b16, tps_adapt,
                p2_bypass, ctrl.probe_steps(), p3_active);
}

int main() {
    run_sparse_sampler_tests_and_bench();
    run_hybrid_tree_tests_and_bench();
    run_flat_tree_batch_tests_and_bench();
    run_adaptive_controller_tests_and_bench();
    return 0;
}
"""


@pytest.fixture(scope="module")
def native_results() -> dict[str, list[float]]:
    with tempfile.TemporaryDirectory() as tmp:
        src_path = Path(tmp) / "r12_bench.cpp"
        bin_path = Path(tmp) / "r12_bench"
        src_path.write_text(CPP_HARNESS, encoding="utf-8")

        compile_cmd = [
            "g++",
            "-std=c++17",
            "-O3",
            "-Wall",
            "-Wextra",
            f"-I{SRC_DIR}",
            str(src_path),
            "-o",
            str(bin_path),
        ]
        comp = subprocess.run(compile_cmd, capture_output=True, text=True, check=False)
        assert comp.returncode == 0, f"C++ compile failed:\n{comp.stderr}"
        assert comp.stderr.strip() == "", f"Unexpected C++ warnings:\n{comp.stderr}"

        run = subprocess.run([str(bin_path)], capture_output=True, text=True, check=False)
        assert run.returncode == 0, f"C++ binary failed:\n{run.stderr}\n{run.stdout}"

        parsed: dict[str, list[float]] = {}
        for line in run.stdout.strip().splitlines():
            parts = line.split()
            parsed[parts[0]] = [float(x) for x in parts[1:]]
        print("\n" + run.stdout.strip())
        return parsed


def test_sparse_sampler_parity_and_speedup(native_results: dict[str, list[float]]) -> None:
    max_tv, max_res_err, fused_err, dense_us, sp_par_us, par_speedup, sp_full_us, full_speedup = (
        native_results["SPARSE_RESULT"]
    )
    assert max_tv < 1e-3, f"SparseDist vs softmax_top_p TV distance too high: {max_tv}"
    assert max_res_err < 1e-3, f"Exact sparse residual identity error too high: {max_res_err}"
    assert fused_err < 1e-5, f"Fused RepPen+MinP+TopK+TopP max error too high: {fused_err}"
    assert par_speedup > 2.0, f"Expected >2x speedup for sparse parity sampler, got {par_speedup:.2f}x"
    assert full_speedup > 2.0, f"Expected >2x speedup for full fused sparse sampler, got {full_speedup:.2f}x"
    assert sp_par_us < dense_us and sp_full_us < dense_us


def test_hybrid_opt_tree_exactness_and_gain(native_results: dict[str, list[float]]) -> None:
    tv_dist, sharp_lin, sharp_tree, mixed_lin, mixed_tree, flat_lin, flat_tree = native_results[
        "HYBRID_RESULT"
    ]
    assert tv_dist < 0.005, f"verify_hybrid_tree_exact TV distance {tv_dist:.6f} >= 0.005"
    assert sharp_tree > sharp_lin, f"Sharp regime: tree ({sharp_tree:.3f}) should beat linear ({sharp_lin:.3f})"
    assert mixed_tree > mixed_lin, f"Mixed regime: tree ({mixed_tree:.3f}) should beat linear ({mixed_lin:.3f})"
    assert flat_tree > flat_lin, f"Flat regime: tree ({flat_tree:.3f}) should beat linear ({flat_lin:.3f})"


def test_flat_tree_batch_invariants_and_zero_copy(native_results: dict[str, list[float]]) -> None:
    n_nodes, n_leaves, copy_us, zc_us, speedup = native_results["FLAT_RESULT"]
    assert int(n_nodes) == 13
    assert int(n_leaves) == 5
    assert zc_us < copy_us
    assert speedup > 100.0, f"Expected >100x zero-copy logit view speedup, got {speedup:.1f}x"


def test_adaptive_spec_controller_3phase(native_results: dict[str, list[float]]) -> None:
    tps_none, tps_k4, tps_b16, tps_adapt, p2_bypass, probe_steps, p3_active = native_results[
        "ADAPT_RESULT"
    ]
    assert tps_adapt > tps_none, f"Adaptive ({tps_adapt:.2f}) should beat no-spec ({tps_none:.2f})"
    assert tps_adapt > tps_k4, f"Adaptive ({tps_adapt:.2f}) should beat fixed k=4 ({tps_k4:.2f})"
    assert tps_adapt > tps_b16, f"Adaptive ({tps_adapt:.2f}) should beat fixed B=16 ({tps_b16:.2f})"
    assert int(p2_bypass) >= 50, f"Expected high-entropy auto-bypass in Phase 2, got {int(p2_bypass)}"
    assert int(probe_steps) >= 4, f"Expected periodic B=2 probes during bypass, got {int(probe_steps)}"
    assert int(p3_active) >= 80, f"Expected recovery in Phase 3, got {int(p3_active)}"
