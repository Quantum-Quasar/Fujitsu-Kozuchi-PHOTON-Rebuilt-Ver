"""Round 12 PR 4 native C++17 -O3 verification & benchmark suite.

Tests and benchmarks the four R12 optimizations directly against the production
C++17 implementations in `src/hiergen_model.h` and `src/convert_unlock.cpp`:
  1. SubChunkQuestIndex (16-tok min/max sub-envelopes, multi-term anchor scoring,
     top-K MaxSim reranking) + rrf_fuse_ranks + O(C) slice_optimal_answer_span
  2. MidTierPyramidBuffer (3-level 1:1 -> 8:1 -> 64:1 context pyramid, K_mid=4)
  3. welford_chunk_variance + adaptive_slot_budget ({1, 2, 4} iso-budget) +
     route_coarse_latents_by_query (zero-train query-conditioned coarse routing)
  4. EntityCorefGraph (Union-Find X (Y) / X = Y / compound sub-atoms + bounded
     Centering Stack cross-boundary pronouns + 1-hop inverted postings lookup)
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
HIERGEN_HEADER = REPO_ROOT / "src" / "hiergen_model.h"
CONVERT_UNLOCK_CPP = REPO_ROOT / "src" / "convert_unlock.cpp"

COREF_START = "// BEGIN_PHOTON_R12_ENTITY_COREF_GRAPH"
COREF_END = "// END_PHOTON_R12_ENTITY_COREF_GRAPH"


def _extract_coref_graph_source() -> str:
    text = CONVERT_UNLOCK_CPP.read_text(encoding="utf-8")
    i = text.index(COREF_START)
    j = text.index(COREF_END) + len(COREF_END)
    return text[i:j]


CPP_HARNESS = r"""
#define PHOTON_R12_PRIMITIVES_ONLY
#include "hiergen_model.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <string_view>
#include <vector>

#include "entity_coref_extracted.h"

static void l2_normalize(float * v, int d) {
    double s = 0.0;
    for (int i = 0; i < d; ++i) s += static_cast<double>(v[i]) * v[i];
    const float inv = 1.0f / static_cast<float>(std::sqrt(std::max(s, 1.0e-12)));
    for (int i = 0; i < d; ++i) v[i] *= inv;
}

static float dot_vec(const float * a, const float * b, int d) {
    double s = 0.0;
    for (int i = 0; i < d; ++i) s += static_cast<double>(a[i]) * b[i];
    return static_cast<float>(s);
}

static float cosine_vec(const std::vector<float> & a, const std::vector<float> & b) {
    double d = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        d += static_cast<double>(a[i]) * b[i];
        na += static_cast<double>(a[i]) * a[i];
        nb += static_cast<double>(b[i]) * b[i];
    }
    return static_cast<float>(d / std::sqrt(std::max(na * nb, 1.0e-12)));
}

static float mse_vec(const std::vector<float> & a, const std::vector<float> & b) {
    double s = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double diff = static_cast<double>(a[i]) - b[i];
        s += diff * diff;
    }
    return static_cast<float>(s / std::max<size_t>(1, a.size()));
}

int main() {
    std::mt19937 rng(20261217);
    std::normal_distribution<float> gauss(0.0f, 1.0f);

    // =========================================================================
    // 1. SubChunkQuestIndex + RRF + O(C) slice_optimal_answer_span
    // =========================================================================
    constexpr int D = 64;
    constexpr int C = 64;
    constexpr int NUM_CHUNKS = 32;
    constexpr int WINDOW_W = 20;

    SubChunkQuestIndex quest(D, 16);
    std::vector<std::vector<float>> query_terms(3, std::vector<float>(D));
    for (auto & q : query_terms) {
        for (int j = 0; j < D; ++j) q[j] = gauss(rng);
        l2_normalize(q.data(), D);
    }

    int target_chunk = 27; // deep in archive (plus we test a rolled-over chunk 32)
    int rollover_chunk = 32;
    std::vector<int> true_answer_starts(NUM_CHUNKS + 1, 0);

    auto make_chunk = [&](int cid, bool inject_answer, int ans_pos) {
        std::vector<float> embs(static_cast<size_t>(C) * D);
        for (int t = 0; t < C; ++t) {
            float * row = embs.data() + static_cast<size_t>(t) * D;
            for (int j = 0; j < D; ++j) row[j] = 0.25f * gauss(rng);
            if (inject_answer && t >= ans_pos && t < ans_pos + 12) {
                const auto & qt = query_terms[static_cast<size_t>((t - ans_pos) % 3)];
                for (int j = 0; j < D; ++j) row[j] += 2.2f * qt[static_cast<size_t>(j)];
            }
            l2_normalize(row, D);
        }
        quest.add_chunk(cid, cid * C, embs.data(), C);
        return embs;
    };

    for (int c = 0; c < NUM_CHUNKS; ++c) {
        const int ans_pos = (c == target_chunk) ? 40 : ((c * 13) % (C - 16));
        true_answer_starts[static_cast<size_t>(c)] = ans_pos;
        make_chunk(c, c == target_chunk, ans_pos);
    }
    // Also index a rolled-over chunk (chunk 32) containing a second strong match at tail [42..54).
    true_answer_starts[static_cast<size_t>(rollover_chunk)] = 42;
    make_chunk(rollover_chunk, true, 42);

    const auto quest_ub_ranked = quest.score_chunks_quest(query_terms);
    const auto maxsim_ranked = quest.rerank_maxsim(query_terms, 8, 16);

    // Verify Quest upper bound >= exact MaxSim for all reranked chunks.
    std::unordered_map<int, float> ub_map;
    for (const auto & r : quest_ub_ranked) ub_map[r.id] = r.score;
    bool quest_ub_valid = true;
    for (const auto & r : maxsim_ranked) {
        if (ub_map[r.id] + 1.0e-4f < r.score) quest_ub_valid = false;
    }

    // Verify RRF fuses lexical + dense rankings cleanly (consensus target_chunk wins rank 1).
    std::vector<int> lex_rank = {5, target_chunk, 12, rollover_chunk, 3};
    std::vector<int> dense_rank;
    for (const auto & r : maxsim_ranked) dense_rank.push_back(r.id);
    const auto fused = rrf_fuse_ranks(lex_rank, dense_rank, 60.0f);
    const bool rrf_top2_has_target_and_rollover =
        fused.size() >= 2 &&
        ((fused[0].id == target_chunk && fused[1].id == rollover_chunk) ||
         (fused[0].id == rollover_chunk && fused[1].id == target_chunk));

    // Benchmark slice_optimal_answer_span vs head-of-chunk truncation [0, W) across 200 trials
    // where the 10-token answer span is placed uniformly across [0, C - 10].
    constexpr int SLICE_TRIALS = 200;
    constexpr int ANS_LEN = 10;
    int head_hits = 0;
    int slice_hits = 0;
    double head_density_sum = 0.0;
    double slice_density_sum = 0.0;
    auto t0_slice = std::chrono::steady_clock::now();
    for (int trial = 0; trial < SLICE_TRIALS; ++trial) {
        const int ans_start = (trial * 7) % (C - ANS_LEN + 1);
        const int ans_end = ans_start + ANS_LEN;
        std::vector<float> scores(C, 0.0f);
        for (int i = 0; i < C; ++i) {
            scores[static_cast<size_t>(i)] = (i >= ans_start && i < ans_end)
                ? (1.0f + 0.1f * std::abs(gauss(rng)))
                : (0.05f * std::abs(gauss(rng)));
        }
        const auto sl = slice_optimal_answer_span(scores, WINDOW_W);
        // Full span containment check
        if (0 <= ans_start && WINDOW_W >= ans_end) ++head_hits;
        if (sl.start <= ans_start && sl.end >= ans_end) ++slice_hits;
        double head_sum = 0.0;
        for (int i = 0; i < WINDOW_W; ++i) head_sum += scores[static_cast<size_t>(i)];
        head_density_sum += head_sum / static_cast<double>(WINDOW_W);
        slice_density_sum += static_cast<double>(sl.density);
    }
    auto t1_slice = std::chrono::steady_clock::now();
    const double slice_us =
        std::chrono::duration<double, std::micro>(t1_slice - t0_slice).count() / SLICE_TRIALS;
    const double head_hit_rate = static_cast<double>(head_hits) / SLICE_TRIALS;
    const double slice_hit_rate = static_cast<double>(slice_hits) / SLICE_TRIALS;
    const double head_density = head_density_sum / SLICE_TRIALS;
    const double slice_density = slice_density_sum / SLICE_TRIALS;

    // Also test SubChunkQuestIndex::slice_chunk_for_query on the rolled-over chunk 32 (answer at [42..54))
    const auto rollover_slice = quest.slice_chunk_for_query(rollover_chunk, query_terms, WINDOW_W);
    const bool rollover_span_hit = (rollover_slice.start <= 42 && rollover_slice.end >= 54);

    // =========================================================================
    // 2. MidTierPyramidBuffer (1:1 -> 8:1 -> 64:1, K_mid = 4, +28 net KV slots)
    // =========================================================================
    MidTierPyramidBuffer pyramid(4, 8);
    std::vector<int> promoted_ids;
    std::vector<std::vector<float>> cliff_tokens; // 4 * 64 tokens across 4 cliff-zone chunks
    std::vector<std::vector<float>> chunk_coarse_reps;

    // Push 6 chunks (each 64 tokens composed of 8 distinct 8-token topic blocks)
    // -> chunks 0, 1 promote FIFO to coarse; chunks 2, 3, 4, 5 stay in 8:1 mid-tier.
    for (int cid = 0; cid < 6; ++cid) {
        std::vector<std::vector<float>> toks(C, std::vector<float>(D, 0.0f));
        for (int blk = 0; blk < 8; ++blk) {
            std::vector<float> proto(D);
            for (int j = 0; j < D; ++j) proto[static_cast<size_t>(j)] = gauss(rng);
            l2_normalize(proto.data(), D);
            for (int k = 0; k < 8; ++k) {
                auto & row = toks[static_cast<size_t>(blk * 8 + k)];
                for (int j = 0; j < D; ++j) {
                    row[static_cast<size_t>(j)] = proto[static_cast<size_t>(j)] + 0.08f * gauss(rng);
                }
                l2_normalize(row.data(), D);
            }
        }
        auto summarize_slice = [&](int off, int cnt) {
            std::vector<float> mean(D, 0.0f);
            for (int t = off; t < off + cnt; ++t) {
                for (int j = 0; j < D; ++j) mean[static_cast<size_t>(j)] += toks[static_cast<size_t>(t)][static_cast<size_t>(j)];
            }
            l2_normalize(mean.data(), D);
            return mean;
        };
        auto entry = pyramid.build_chunk(cid, C, summarize_slice);
        if (cid >= 2) {
            for (const auto & tk : toks) cliff_tokens.push_back(tk);
            chunk_coarse_reps.push_back(entry.coarse_slot);
        }
        MidTierPyramidBuffer::MidTierChunk evicted;
        if (pyramid.push_chunk(std::move(entry), &evicted)) {
            promoted_ids.push_back(evicted.chunk_id);
        }
    }

    const bool fifo_ok = (promoted_ids.size() == 2 && promoted_ids[0] == 0 && promoted_ids[1] == 1 &&
                          pyramid.size() == 4 && pyramid.total_fine_slots() == 32 &&
                          pyramid.net_extra_kv_slots() == 28);

    const auto mid_slots = pyramid.flatten_fine_slots(); // 32 slots covering 256 cliff-zone tokens
    double cos_2tier = 0.0, cos_3tier = 0.0;
    double mse_2tier = 0.0, mse_3tier = 0.0;
    for (int t = 0; t < 256; ++t) {
        const auto & orig = cliff_tokens[static_cast<size_t>(t)];
        const auto & rep64 = chunk_coarse_reps[static_cast<size_t>(t / 64)];
        const auto & rep8 = mid_slots[static_cast<size_t>(t / 8)];
        cos_2tier += cosine_vec(orig, rep64);
        cos_3tier += cosine_vec(orig, rep8);
        mse_2tier += mse_vec(orig, rep64);
        mse_3tier += mse_vec(orig, rep8);
    }
    cos_2tier /= 256.0;
    cos_3tier /= 256.0;
    mse_2tier /= 256.0;
    mse_3tier /= 256.0;

    // =========================================================================
    // 3. Welford Adaptive Compression Ratio {1, 2, 4} & Query-Conditioned Routing
    // =========================================================================
    // 3a. Verify Welford accuracy against two-pass reference on shifted data.
    std::vector<float> shifted_embs(static_cast<size_t>(C) * D);
    for (int t = 0; t < C; ++t) {
        for (int j = 0; j < D; ++j) {
            shifted_embs[static_cast<size_t>(t) * D + j] = 1000.0f + 0.5f * gauss(rng);
        }
    }
    const float welford_v = welford_chunk_variance(shifted_embs.data(), C, D);
    double ref_var_sum = 0.0;
    for (int j = 0; j < D; ++j) {
        double m = 0.0;
        for (int t = 0; t < C; ++t) m += shifted_embs[static_cast<size_t>(t) * D + j];
        m /= C;
        double ss = 0.0;
        for (int t = 0; t < C; ++t) {
            double df = shifted_embs[static_cast<size_t>(t) * D + j] - m;
            ss += df * df;
        }
        ref_var_sum += ss / (C - 1);
    }
    const float ref_v = static_cast<float>(ref_var_sum / D);
    const float welford_abs_err = std::abs(welford_v - ref_v);

    // 3b. Iso-budget distortion test: 16 chunks (4 high-variance 4-topic chunks,
    //     4 medium 2-topic chunks, 8 low-variance boilerplate chunks).
    constexpr int M_CHUNKS = 16;
    std::vector<std::vector<float>> chunk_raw(M_CHUNKS, std::vector<float>(static_cast<size_t>(C) * D));
    std::vector<float> chunk_vars(M_CHUNKS, 0.0f);
    std::vector<float> chunk_anchors(M_CHUNKS, 0.0f);
    for (int c = 0; c < M_CHUNKS; ++c) {
        const int n_topics = (c < 4) ? 4 : ((c < 8) ? 2 : 1);
        chunk_anchors[static_cast<size_t>(c)] = (c < 4) ? 0.90f : ((c < 8) ? 0.45f : 0.05f);
        std::vector<std::vector<float>> topics(static_cast<size_t>(n_topics), std::vector<float>(D));
        for (int k = 0; k < n_topics; ++k) {
            for (int j = 0; j < D; ++j) topics[static_cast<size_t>(k)][static_cast<size_t>(j)] = gauss(rng);
            l2_normalize(topics[static_cast<size_t>(k)].data(), D);
        }
        const int seg = C / n_topics;
        for (int t = 0; t < C; ++t) {
            const int k = std::min(n_topics - 1, t / seg);
            float * row = chunk_raw[static_cast<size_t>(c)].data() + static_cast<size_t>(t) * D;
            for (int j = 0; j < D; ++j) {
                row[j] = topics[static_cast<size_t>(k)][static_cast<size_t>(j)] + 0.05f * gauss(rng);
            }
            l2_normalize(row, D);
        }
        chunk_vars[static_cast<size_t>(c)] = welford_chunk_variance(chunk_raw[static_cast<size_t>(c)].data(), C, D);
    }

    const auto adapt_slots = adaptive_slot_budget(chunk_vars, chunk_anchors, 2.0f);
    int adapt_total_slots = 0;
    bool valid_slot_set = true;
    for (int s : adapt_slots) {
        adapt_total_slots += s;
        if (s != 1 && s != 2 && s != 4) valid_slot_set = false;
    }
    const int uniform_total_slots = M_CHUNKS * 2;

    auto chunk_recon_mse = [&](int c, int num_slots) {
        const int seg = C / num_slots;
        double total_mse = 0.0;
        for (int s = 0; s < num_slots; ++s) {
            const int a = s * seg;
            const int b = (s + 1 == num_slots) ? C : (s + 1) * seg;
            std::vector<float> mean(D, 0.0f);
            for (int t = a; t < b; ++t) {
                const float * row = chunk_raw[static_cast<size_t>(c)].data() + static_cast<size_t>(t) * D;
                for (int j = 0; j < D; ++j) mean[static_cast<size_t>(j)] += row[j] / static_cast<float>(b - a);
            }
            for (int t = a; t < b; ++t) {
                const float * row = chunk_raw[static_cast<size_t>(c)].data() + static_cast<size_t>(t) * D;
                for (int j = 0; j < D; ++j) {
                    const double diff = static_cast<double>(row[j]) - mean[static_cast<size_t>(j)];
                    total_mse += diff * diff;
                }
            }
        }
        return total_mse / (static_cast<double>(C) * D);
    };

    double uniform_mse = 0.0, adaptive_mse = 0.0;
    for (int c = 0; c < M_CHUNKS; ++c) {
        uniform_mse += chunk_recon_mse(c, 2);
        adaptive_mse += chunk_recon_mse(c, adapt_slots[static_cast<size_t>(c)]);
    }
    uniform_mse /= M_CHUNKS;
    adaptive_mse /= M_CHUNKS;

    // 3c. Query-conditioned coarse routing target-chunk SNR gain over M=32 cached latents.
    constexpr int ROUTE_M = 32;
    const int route_target = 19;
    std::vector<std::vector<float>> cached_Z(ROUTE_M, std::vector<float>(D));
    for (int i = 0; i < ROUTE_M; ++i) {
        for (int j = 0; j < D; ++j) cached_Z[static_cast<size_t>(i)][static_cast<size_t>(j)] = gauss(rng);
        l2_normalize(cached_Z[static_cast<size_t>(i)].data(), D);
    }
    std::vector<float> q_turn = cached_Z[static_cast<size_t>(route_target)];
    for (int j = 0; j < D; ++j) q_turn[static_cast<size_t>(j)] += 0.15f * gauss(rng);
    l2_normalize(q_turn.data(), D);

    const auto routed = route_coarse_latents_by_query(cached_Z, q_turn, 0.2f, 0.10f);
    std::vector<float> uniform_z(D, 0.0f);
    for (int i = 0; i < ROUTE_M; ++i) {
        for (int j = 0; j < D; ++j) uniform_z[static_cast<size_t>(j)] += cached_Z[static_cast<size_t>(i)][static_cast<size_t>(j)] / ROUTE_M;
    }

    auto compute_snr = [&](const std::vector<float> & z) {
        const auto & tgt = cached_Z[static_cast<size_t>(route_target)];
        const float proj = dot_vec(z.data(), tgt.data(), D);
        double sig_p = static_cast<double>(proj) * proj;
        double noise_p = 0.0;
        for (int j = 0; j < D; ++j) {
            const double resid = static_cast<double>(z[static_cast<size_t>(j)]) - proj * tgt[static_cast<size_t>(j)];
            noise_p += resid * resid;
        }
        return sig_p / std::max(noise_p, 1.0e-12);
    };
    const double uniform_snr = compute_snr(uniform_z);
    const double routed_snr = compute_snr(routed.routed_latent);
    const double snr_gain_db = 10.0 * std::log10(routed_snr / std::max(uniform_snr, 1.0e-12));

    // =========================================================================
    // 4. EntityCorefGraph (alias + cross-boundary pronoun recall & latency)
    // =========================================================================
    EntityCorefGraph coref;
    struct TestSpan {
        int id;
        const char * text;
    };
    // 3 entities x 3 spans each = 9 spans (1 direct definition with alias,
    // 1 cross-boundary pronoun span, 1 alias/sub-atom span)
    const std::vector<TestSpan> spans = {
        {0, "Project Helios (PH-9) operates at 420 MHz in Sector North."},
        {1, "It requires coolant type Cryo-7 during peak load."},
        {2, "PH-9 passed thermal certification on Tuesday."},
        {3, "CLUSTER_A = us-west-prod handles primary billing traffic."},
        {4, "They migrated the database shards overnight without downtime."},
        {5, "Traffic on us-west-prod peaked at 18,400 RPS."},
        {6, "Elena Rostova (ER-42) leads the photonics kernel group."},
        {7, "She authored the 3-tier pyramid specification."},
        {8, "Approval from ER-42 is required before release."},
    };
    for (const auto & sp : spans) {
        coref.ingest_span(sp.id, sp.text);
    }

    struct CorefQuery {
        const char * query;
        const char * direct_token;
        std::vector<int> expected_spans;
    };
    const std::vector<CorefQuery> queries = {
        {"What coolant does Project Helios require?", "project helios", {0, 1, 2}},
        {"What happened on CLUSTER_A overnight?", "cluster_a", {3, 4, 5}},
        {"What did Elena Rostova author?", "elena rostova", {6, 7, 8}},
    };

    int baseline_hits = 0;
    int coref_hits = 0;
    int total_expected = 0;
    for (const auto & q : queries) {
        const auto found = coref.lookup_query_spans(q.query);
        for (int exp_id : q.expected_spans) {
            ++total_expected;
            // Baseline exact substring match of query entity in span text
            std::string lower_span(spans[static_cast<size_t>(exp_id)].text);
            for (char & ch : lower_span) {
                if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch + ('a' - 'A'));
            }
            if (lower_span.find(q.direct_token) != std::string::npos) {
                ++baseline_hits;
            }
            if (std::find(found.begin(), found.end(), exp_id) != found.end()) {
                ++coref_hits;
            }
        }
    }
    const double baseline_recall = static_cast<double>(baseline_hits) / total_expected;
    const double coref_recall = static_cast<double>(coref_hits) / total_expected;

    // Verify alias equivalence and bounded Centering Stack
    const bool alias_coref_ok =
        coref.are_coreferent("Project Helios", "PH-9") &&
        coref.are_coreferent("CLUSTER_A", "us-west-prod") &&
        coref.are_coreferent("Elena Rostova", "ER-42") &&
        !coref.are_coreferent("PH-9", "ER-42") &&
        coref.centering_depth() <= EntityCorefGraph::kMaxCenteringStack;

    // Benchmark 1-hop lookup_postings latency (100,000 lookups)
    constexpr int LOOKUP_ITERS = 100000;
    const char * probe_keys[3] = {"PH-9", "CLUSTER_A", "ER-42"};
    volatile size_t sink = 0;
    auto t0_lut = std::chrono::steady_clock::now();
    for (int i = 0; i < LOOKUP_ITERS; ++i) {
        const auto & p = coref.lookup_postings(probe_keys[i % 3]);
        sink += p.size();
    }
    auto t1_lut = std::chrono::steady_clock::now();
    const double lookup_ns =
        std::chrono::duration<double, std::nano>(t1_lut - t0_lut).count() / LOOKUP_ITERS;

    // Emit JSON report
    std::printf(
        "{\n"
        "  \"quest_ub_valid\": %s,\n"
        "  \"quest_num_chunks\": %zu,\n"
        "  \"quest_num_subchunks\": %zu,\n"
        "  \"rrf_top2_has_target_and_rollover\": %s,\n"
        "  \"rollover_span_hit\": %s,\n"
        "  \"head_span_hit_rate\": %.4f,\n"
        "  \"slice_span_hit_rate\": %.4f,\n"
        "  \"head_recall_density\": %.4f,\n"
        "  \"slice_recall_density\": %.4f,\n"
        "  \"slice_latency_us\": %.4f,\n"
        "  \"pyramid_fifo_ok\": %s,\n"
        "  \"pyramid_net_extra_kv_slots\": %d,\n"
        "  \"pyramid_2tier_cos\": %.4f,\n"
        "  \"pyramid_3tier_cos\": %.4f,\n"
        "  \"pyramid_2tier_mse\": %.6f,\n"
        "  \"pyramid_3tier_mse\": %.6f,\n"
        "  \"welford_abs_err\": %.8f,\n"
        "  \"adaptive_valid_slot_set\": %s,\n"
        "  \"adaptive_total_slots\": %d,\n"
        "  \"uniform_total_slots\": %d,\n"
        "  \"uniform_recon_mse\": %.6f,\n"
        "  \"adaptive_recon_mse\": %.6f,\n"
        "  \"route_top_chunk\": %d,\n"
        "  \"route_expected_chunk\": %d,\n"
        "  \"route_uniform_snr\": %.4f,\n"
        "  \"route_query_snr\": %.4f,\n"
        "  \"route_snr_gain_db\": %.2f,\n"
        "  \"coref_alias_ok\": %s,\n"
        "  \"coref_baseline_recall\": %.4f,\n"
        "  \"coref_graph_recall\": %.4f,\n"
        "  \"coref_lookup_ns\": %.2f,\n"
        "  \"coref_sink\": %zu\n"
        "}\n",
        quest_ub_valid ? "true" : "false",
        quest.num_chunks(),
        quest.num_subchunks(),
        rrf_top2_has_target_and_rollover ? "true" : "false",
        rollover_span_hit ? "true" : "false",
        head_hit_rate,
        slice_hit_rate,
        head_density,
        slice_density,
        slice_us,
        fifo_ok ? "true" : "false",
        pyramid.net_extra_kv_slots(),
        cos_2tier,
        cos_3tier,
        mse_2tier,
        mse_3tier,
        welford_abs_err,
        valid_slot_set ? "true" : "false",
        adapt_total_slots,
        uniform_total_slots,
        uniform_mse,
        adaptive_mse,
        routed.top_chunk_idx,
        route_target,
        uniform_snr,
        routed_snr,
        snr_gain_db,
        alias_coref_ok ? "true" : "false",
        baseline_recall,
        coref_recall,
        lookup_ns,
        static_cast<size_t>(sink)
    );
    return 0;
}
"""


@pytest.fixture(scope="module")
def cpp_benchmark_metrics() -> dict:
    coref_src = _extract_coref_graph_source()
    with tempfile.TemporaryDirectory(prefix="r12_pyramid_rrf_coref_") as tmpdir:
        tmp = Path(tmpdir)
        (tmp / "entity_coref_extracted.h").write_text(coref_src, encoding="utf-8")
        harness_cpp = tmp / "r12_bench.cpp"
        harness_cpp.write_text(CPP_HARNESS, encoding="utf-8")
        binary = tmp / "r12_bench"

        cmd = [
            "g++",
            "-std=c++17",
            "-O3",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{REPO_ROOT / 'src'}",
            f"-I{tmp}",
            str(harness_cpp),
            "-o",
            str(binary),
        ]
        compile_res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert compile_res.returncode == 0, (
            f"C++17 -O3 compile failed:\nSTDOUT:\n{compile_res.stdout}\nSTDERR:\n{compile_res.stderr}"
        )

        run_res = subprocess.run([str(binary)], capture_output=True, text=True, check=False)
        assert run_res.returncode == 0, (
            f"C++17 benchmark failed:\nSTDOUT:\n{run_res.stdout}\nSTDERR:\n{run_res.stderr}"
        )
        return json.loads(run_res.stdout)


def test_subchunk_quest_rrf_and_answer_span_slicing(cpp_benchmark_metrics: dict) -> None:
    m = cpp_benchmark_metrics
    assert m["quest_ub_valid"] is True
    assert m["quest_num_chunks"] == 33  # 32 prefill + 1 rolled-over chunk
    assert m["quest_num_subchunks"] == 33 * 4  # 4 x 16-token sub-envelopes per 64-tok chunk
    assert m["rrf_top2_has_target_and_rollover"] is True
    assert m["rollover_span_hit"] is True
    assert m["slice_span_hit_rate"] == 1.0
    assert m["slice_span_hit_rate"] > m["head_span_hit_rate"] + 0.50
    assert m["slice_recall_density"] > m["head_recall_density"] * 1.8
    assert m["slice_latency_us"] < 50.0


def test_mid_tier_pyramid_fifo_and_cliff_zone_gain(cpp_benchmark_metrics: dict) -> None:
    m = cpp_benchmark_metrics
    assert m["pyramid_fifo_ok"] is True
    assert m["pyramid_net_extra_kv_slots"] == 28
    assert m["pyramid_3tier_cos"] > m["pyramid_2tier_cos"] + 0.40
    assert m["pyramid_3tier_mse"] < m["pyramid_2tier_mse"] * 0.25


def test_welford_adaptive_budget_and_query_coarse_routing(cpp_benchmark_metrics: dict) -> None:
    m = cpp_benchmark_metrics
    assert m["welford_abs_err"] < 1.0e-5
    assert m["adaptive_valid_slot_set"] is True
    assert m["adaptive_total_slots"] <= m["uniform_total_slots"]
    assert m["adaptive_recon_mse"] < m["uniform_recon_mse"] * 0.65
    assert m["route_top_chunk"] == m["route_expected_chunk"]
    assert m["route_query_snr"] > m["route_uniform_snr"] * 10.0
    assert m["route_snr_gain_db"] > 10.0


def test_entity_coref_graph_recall_and_sub_microsecond_lookup(cpp_benchmark_metrics: dict) -> None:
    m = cpp_benchmark_metrics
    assert m["coref_alias_ok"] is True
    assert m["coref_baseline_recall"] < 0.70
    assert m["coref_graph_recall"] == 1.0
    assert m["coref_graph_recall"] > m["coref_baseline_recall"]
    assert m["coref_lookup_ns"] < 1000.0  # sub-microsecond 1-hop postings lookup


def test_source_wiring_present() -> None:
    hiergen_src = HIERGEN_HEADER.read_text(encoding="utf-8")
    convert_src = CONVERT_UNLOCK_CPP.read_text(encoding="utf-8")
    for sym in (
        "class SubChunkQuestIndex",
        "rrf_fuse_ranks",
        "slice_optimal_answer_span",
        "class MidTierPyramidBuffer",
        "welford_chunk_variance",
        "adaptive_slot_budget",
        "route_coarse_latents_by_query",
        "recall.refresh_on_rollover(",
    ):
        assert sym in hiergen_src, f"Missing {sym} in src/hiergen_model.h"
    for sym in (
        "class EntityCorefGraph",
        "refresh_on_rollover(",
        "coref_graph.ingest_span(",
        "coref_graph.lookup_query_spans(",
    ):
        assert sym in convert_src, f"Missing {sym} in src/convert_unlock.cpp"
