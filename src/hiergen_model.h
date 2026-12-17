#pragma once

#include <deque>
#ifdef PHOTON_R12_PRIMITIVES_ONLY
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <numeric>
#include <unordered_map>
#include <utility>
#include <vector>
#endif

// ============================================================================
// Round 12 PR 4 Primitives:
// 1. SubChunkQuestIndex (16-tok min/max sub-envelopes, multi-term anchor Quest
//    scoring, top-K MaxSim reranking), rrf_fuse_ranks, slice_optimal_answer_span
// 2. MidTierPyramidBuffer (3-level 1:1 -> 8:1 -> 64:1 context pyramid, K_mid=4)
// 3. welford_chunk_variance, adaptive_slot_budget ({1,2,4} iso-budget),
//    route_coarse_latents_by_query (zero-train query-conditioned coarse routing)
// ============================================================================

struct RankedCandidate {
    int id = -1;
    float score = 0.0f;
};

struct AnswerSpanSlice {
    int start = 0;
    int end = 0;
    float score = 0.0f;
    float density = 0.0f;
};

// Reciprocal Rank Fusion over a lexical ranking and a dense/Quest ranking.
// RRF(d) = w_lex / (k_rrf + r_lex(d)) + w_dense / (k_rrf + r_dense(d))
static std::vector<RankedCandidate> rrf_fuse_ranks(
    const std::vector<int> & lexical_ranked_ids,
    const std::vector<int> & dense_ranked_ids,
    float k_rrf = 60.0f,
    float lexical_weight = 1.0f,
    float dense_weight = 1.0f) {
    const float k = std::max(1.0f, k_rrf);
    std::unordered_map<int, float> fused;
    fused.reserve(lexical_ranked_ids.size() + dense_ranked_ids.size());

    std::unordered_map<int, int> seen_lex;
    seen_lex.reserve(lexical_ranked_ids.size());
    for (size_t i = 0; i < lexical_ranked_ids.size(); ++i) {
        const int id = lexical_ranked_ids[i];
        if (seen_lex.try_emplace(id, static_cast<int>(i) + 1).second) {
            fused[id] += lexical_weight / (k + static_cast<float>(i + 1));
        }
    }

    std::unordered_map<int, int> seen_dense;
    seen_dense.reserve(dense_ranked_ids.size());
    for (size_t i = 0; i < dense_ranked_ids.size(); ++i) {
        const int id = dense_ranked_ids[i];
        if (seen_dense.try_emplace(id, static_cast<int>(i) + 1).second) {
            fused[id] += dense_weight / (k + static_cast<float>(i + 1));
        }
    }

    std::vector<RankedCandidate> out;
    out.reserve(fused.size());
    for (const auto & kv : fused) {
        out.push_back({kv.first, kv.second});
    }
    std::sort(out.begin(), out.end(), [](const RankedCandidate & a, const RankedCandidate & b) {
        if (std::abs(a.score - b.score) > 1.0e-7f) return a.score > b.score;
        return a.id < b.id;
    });
    return out;
}

// O(C) prefix-sum optimal W-token (typically 16-24 tok) answer-span slicer.
// Finds [start, start + W) maximizing sum(token_scores[start..start+W-1]).
static AnswerSpanSlice slice_optimal_answer_span(
    const std::vector<float> & token_scores,
    int window_len = 20) {
    const int n = static_cast<int>(token_scores.size());
    if (n <= 0) return {};
    const int w = std::clamp(window_len, 1, n);
    std::vector<double> prefix(static_cast<size_t>(n) + 1, 0.0);
    for (int i = 0; i < n; ++i) {
        prefix[static_cast<size_t>(i) + 1] = prefix[static_cast<size_t>(i)] + static_cast<double>(token_scores[static_cast<size_t>(i)]);
    }
    int best_start = 0;
    double best_sum = -std::numeric_limits<double>::infinity();
    for (int i = 0; i + w <= n; ++i) {
        const double s = prefix[static_cast<size_t>(i + w)] - prefix[static_cast<size_t>(i)];
        if (s > best_sum) {
            best_sum = s;
            best_start = i;
        }
    }
    return {
        best_start,
        best_start + w,
        static_cast<float>(best_sum),
        static_cast<float>(best_sum / static_cast<double>(w))
    };
}

// 16-token Sub-Chunk Quest Index with multi-term anchor upper-bound scoring,
// top-K exact MaxSim reranking, and O(C) answer-span slicing.
class SubChunkQuestIndex {
public:
    struct SubChunkEnvelope {
        int chunk_idx = -1;
        int sub_idx = 0;
        int token_start = 0;
        int token_end = 0;
        std::vector<float> min_vec;
        std::vector<float> max_vec;
    };

    struct ChunkEntry {
        int chunk_idx = -1;
        int token_start = 0;
        int token_count = 0;
        std::vector<float> token_embs; // flattened [token_count * dim]
        std::vector<size_t> envelope_indices;
    };

    explicit SubChunkQuestIndex(int dim = 0, int sub_chunk_size = 16)
        : emb_dim(dim), sub_size(std::max(1, sub_chunk_size)) {}

    void reset(int dim, int sub_chunk_size = 16) {
        emb_dim = dim;
        sub_size = std::max(1, sub_chunk_size);
        envelopes.clear();
        chunks.clear();
        chunk_id_to_slot.clear();
    }

    int dim() const { return emb_dim; }
    int sub_chunk_size() const { return sub_size; }
    size_t num_chunks() const { return chunks.size(); }
    size_t num_subchunks() const { return envelopes.size(); }

    // Index a 64-token (or partial/rolled-over) chunk into 16-token min/max sub-envelopes.
    void add_chunk(int chunk_idx, int chunk_token_start, const float * token_embs, int token_count) {
        if (emb_dim <= 0 || token_embs == nullptr || token_count <= 0) return;
        const size_t slot = chunks.size();
        chunk_id_to_slot[chunk_idx] = slot;
        ChunkEntry entry;
        entry.chunk_idx = chunk_idx;
        entry.token_start = chunk_token_start;
        entry.token_count = token_count;
        entry.token_embs.assign(token_embs, token_embs + static_cast<size_t>(token_count) * static_cast<size_t>(emb_dim));

        int sub_idx = 0;
        for (int pos = 0; pos < token_count; pos += sub_size, ++sub_idx) {
            const int end = std::min(token_count, pos + sub_size);
            SubChunkEnvelope env;
            env.chunk_idx = chunk_idx;
            env.sub_idx = sub_idx;
            env.token_start = chunk_token_start + pos;
            env.token_end = chunk_token_start + end;
            env.min_vec.assign(static_cast<size_t>(emb_dim), std::numeric_limits<float>::infinity());
            env.max_vec.assign(static_cast<size_t>(emb_dim), -std::numeric_limits<float>::infinity());
            for (int t = pos; t < end; ++t) {
                const float * row = token_embs + static_cast<size_t>(t) * static_cast<size_t>(emb_dim);
                for (int d = 0; d < emb_dim; ++d) {
                    const float v = row[d];
                    if (v < env.min_vec[static_cast<size_t>(d)]) env.min_vec[static_cast<size_t>(d)] = v;
                    if (v > env.max_vec[static_cast<size_t>(d)]) env.max_vec[static_cast<size_t>(d)] = v;
                }
            }
            entry.envelope_indices.push_back(envelopes.size());
            envelopes.push_back(std::move(env));
        }
        chunks.push_back(std::move(entry));
    }

    // Channel-wise Quest dot-product upper bound: sum_d max(q_d * min_d, q_d * max_d).
    static float quest_upper_bound(const float * query, const SubChunkEnvelope & env) {
        const size_t d_len = env.min_vec.size();
        float acc = 0.0f;
        for (size_t d = 0; d < d_len; ++d) {
            const float q = query[d];
            const float lo = q * env.min_vec[d];
            const float hi = q * env.max_vec[d];
            acc += (lo > hi) ? lo : hi;
        }
        return acc;
    }

    // Multi-term anchor Quest upper-bound scoring per chunk:
    // score(chunk) = sum_{q in Q} max_{env in chunk} quest_upper_bound(q, env).
    // Guaranteed >= exact MaxSim(Q, chunk).
    std::vector<RankedCandidate> score_chunks_quest(
        const std::vector<std::vector<float>> & query_terms) const {
        std::vector<RankedCandidate> scored;
        if (query_terms.empty() || chunks.empty()) return scored;
        scored.reserve(chunks.size());
        for (const auto & ch : chunks) {
            float chunk_ub = 0.0f;
            for (const auto & q : query_terms) {
                if (static_cast<int>(q.size()) != emb_dim) continue;
                float best_sub = -std::numeric_limits<float>::infinity();
                for (size_t env_i : ch.envelope_indices) {
                    const float ub = quest_upper_bound(q.data(), envelopes[env_i]);
                    if (ub > best_sub) best_sub = ub;
                }
                if (std::isfinite(best_sub)) chunk_ub += best_sub;
            }
            scored.push_back({ch.chunk_idx, chunk_ub});
        }
        std::sort(scored.begin(), scored.end(), [](const RankedCandidate & a, const RankedCandidate & b) {
            if (std::abs(a.score - b.score) > 1.0e-6f) return a.score > b.score;
            return a.id < b.id;
        });
        return scored;
    }

    // Two-stage Quest upper-bound candidate pruning + exact top-K MaxSim reranking.
    std::vector<RankedCandidate> rerank_maxsim(
        const std::vector<std::vector<float>> & query_terms,
        int top_k,
        int quest_candidates = 0) const {
        if (top_k <= 0 || query_terms.empty() || chunks.empty()) return {};
        const auto quest_ranked = score_chunks_quest(query_terms);
        const int cand_limit = quest_candidates > 0
            ? std::min<int>(quest_candidates, static_cast<int>(quest_ranked.size()))
            : std::min<int>(std::max(top_k * 2, top_k), static_cast<int>(quest_ranked.size()));

        std::vector<RankedCandidate> reranked;
        reranked.reserve(static_cast<size_t>(cand_limit));
        for (int c = 0; c < cand_limit; ++c) {
            const int cid = quest_ranked[static_cast<size_t>(c)].id;
            const auto it = chunk_id_to_slot.find(cid);
            if (it == chunk_id_to_slot.end()) continue;
            const auto & ch = chunks[it->second];
            float maxsim = 0.0f;
            for (const auto & q : query_terms) {
                if (static_cast<int>(q.size()) != emb_dim) continue;
                float best_tok = -std::numeric_limits<float>::infinity();
                for (int t = 0; t < ch.token_count; ++t) {
                    const float * row = ch.token_embs.data() + static_cast<size_t>(t) * static_cast<size_t>(emb_dim);
                    float dot = 0.0f;
                    for (int d = 0; d < emb_dim; ++d) dot += q[static_cast<size_t>(d)] * row[d];
                    if (dot > best_tok) best_tok = dot;
                }
                if (std::isfinite(best_tok)) maxsim += best_tok;
            }
            reranked.push_back({cid, maxsim});
        }
        std::sort(reranked.begin(), reranked.end(), [](const RankedCandidate & a, const RankedCandidate & b) {
            if (std::abs(a.score - b.score) > 1.0e-6f) return a.score > b.score;
            return a.id < b.id;
        });
        if (static_cast<int>(reranked.size()) > top_k) {
            reranked.resize(static_cast<size_t>(top_k));
        }
        return reranked;
    }

    // Score each token inside `chunk_idx` by max query-term dot product (+ optional lexical
    // anchor bonus) and return the O(C) prefix-sum optimal W-token answer span.
    AnswerSpanSlice slice_chunk_for_query(
        int chunk_idx,
        const std::vector<std::vector<float>> & query_terms,
        int window_len = 20,
        const std::vector<float> * lexical_bonus = nullptr) const {
        const auto it = chunk_id_to_slot.find(chunk_idx);
        if (it == chunk_id_to_slot.end()) return {};
        const auto & ch = chunks[it->second];
        std::vector<float> tok_scores(static_cast<size_t>(ch.token_count), 0.0f);
        for (int t = 0; t < ch.token_count; ++t) {
            const float * row = ch.token_embs.data() + static_cast<size_t>(t) * static_cast<size_t>(emb_dim);
            float best = -std::numeric_limits<float>::infinity();
            for (const auto & q : query_terms) {
                if (static_cast<int>(q.size()) != emb_dim) continue;
                float dot = 0.0f;
                for (int d = 0; d < emb_dim; ++d) dot += q[static_cast<size_t>(d)] * row[d];
                if (dot > best) best = dot;
            }
            float score = std::isfinite(best) ? best : 0.0f;
            if (lexical_bonus != nullptr && static_cast<size_t>(t) < lexical_bonus->size()) {
                score += (*lexical_bonus)[static_cast<size_t>(t)];
            }
            tok_scores[static_cast<size_t>(t)] = score;
        }
        return slice_optimal_answer_span(tok_scores, window_len);
    }

private:
    int emb_dim = 0;
    int sub_size = 16;
    std::vector<SubChunkEnvelope> envelopes;
    std::vector<ChunkEntry> chunks;
    std::unordered_map<int, size_t> chunk_id_to_slot;
};

// 3-Level Multi-Resolution Context Pyramid (1:1 -> 8:1 -> 64:1).
// Holds a bounded FIFO ring of K_mid = 4 chunks (256 tokens -> 32 fine 8:1 slots
// produced via existing summarize(..., 8) with zero retraining) between the live
// 1:1 window and the 64:1 coarse archive (+28 constant net KV slots).
class MidTierPyramidBuffer {
public:
    struct MidTierChunk {
        int chunk_id = -1;
        std::vector<std::vector<float>> fine_slots; // e.g. 8 slots per 64-token chunk
        std::vector<float> coarse_slot;             // 1 slot (64:1) promoted on eviction
    };

    explicit MidTierPyramidBuffer(int max_chunks = 4, int fine_ratio = 8)
        : k_mid(std::max(1, max_chunks)), ratio(std::max(1, fine_ratio)) {}

    void clear() { ring.clear(); }

    int capacity() const { return k_mid; }
    int fine_compression_ratio() const { return ratio; }
    int size() const { return static_cast<int>(ring.size()); }

    int total_fine_slots() const {
        int total = 0;
        for (const auto & ch : ring) total += static_cast<int>(ch.fine_slots.size());
        return total;
    }

    // Net extra KV slots vs placing the same chunks at 64:1 (+28 for K_mid=4, 8:1).
    int net_extra_kv_slots() const {
        return total_fine_slots() - size();
    }

    const MidTierChunk & at(size_t idx) const { return ring[idx]; }

    // Push a newly archived chunk into the 8:1 mid-tier ring.
    // If full (size == K_mid), evicts the oldest chunk FIFO into `*evicted_out`
    // for promotion to the 64:1 coarse archive and returns true.
    bool push_chunk(MidTierChunk entry, MidTierChunk * evicted_out = nullptr) {
        bool evicted = false;
        if (static_cast<int>(ring.size()) >= k_mid) {
            if (evicted_out != nullptr) {
                *evicted_out = std::move(ring.front());
            }
            ring.pop_front();
            evicted = true;
        }
        ring.push_back(std::move(entry));
        return evicted;
    }

    // Build a MidTierChunk using any existing `summarize(offset, count)` callable
    // with zero retraining: calls summarize(..., 8) for each fine slice and
    // summarize(0, total_tokens) for the 64:1 coarse slot.
    template <typename SummarizeSliceFn>
    MidTierChunk build_chunk(int chunk_id, int total_tokens, SummarizeSliceFn && summarize_slice) const {
        MidTierChunk out;
        out.chunk_id = chunk_id;
        if (total_tokens <= 0) return out;
        const int n_fine = (total_tokens + ratio - 1) / ratio;
        out.fine_slots.reserve(static_cast<size_t>(n_fine));
        for (int pos = 0; pos < total_tokens; pos += ratio) {
            const int len = std::min(ratio, total_tokens - pos);
            out.fine_slots.push_back(summarize_slice(pos, len));
        }
        out.coarse_slot = summarize_slice(0, total_tokens);
        return out;
    }

    std::vector<std::vector<float>> flatten_fine_slots() const {
        std::vector<std::vector<float>> flat;
        flat.reserve(static_cast<size_t>(total_fine_slots()));
        for (const auto & ch : ring) {
            for (const auto & slot : ch.fine_slots) {
                flat.push_back(slot);
            }
        }
        return flat;
    }

private:
    int k_mid = 4;
    int ratio = 8;
    std::deque<MidTierChunk> ring;
};

// Online single-pass Welford variance across `count` token embeddings of width `dim`.
// Returns mean per-dimension sample variance.
static float welford_chunk_variance(const float * token_embs, int count, int dim) {
    if (token_embs == nullptr || count <= 1 || dim <= 0) return 0.0f;
    std::vector<double> mean(static_cast<size_t>(dim), 0.0);
    std::vector<double> m2(static_cast<size_t>(dim), 0.0);
    for (int i = 0; i < count; ++i) {
        const float * row = token_embs + static_cast<size_t>(i) * static_cast<size_t>(dim);
        const double inv_n = 1.0 / static_cast<double>(i + 1);
        for (int d = 0; d < dim; ++d) {
            const double x = static_cast<double>(row[d]);
            const double delta = x - mean[static_cast<size_t>(d)];
            mean[static_cast<size_t>(d)] += delta * inv_n;
            const double delta2 = x - mean[static_cast<size_t>(d)];
            m2[static_cast<size_t>(d)] += delta * delta2;
        }
    }
    double var_sum = 0.0;
    const double denom = static_cast<double>(count - 1);
    for (int d = 0; d < dim; ++d) {
        var_sum += m2[static_cast<size_t>(d)] / denom;
    }
    return static_cast<float>(var_sum / static_cast<double>(dim));
}

// Iso-budget adaptive sub-chunk slot allocator assigning {1, 2, 4} slots per chunk
// by online Welford embedding variance + lexical anchor density under a global average
// budget `avg_slots_per_chunk` (default 1.5, valid in [1.0, 4.0]).
static std::vector<int> adaptive_slot_budget(
    const std::vector<float> & chunk_variances,
    const std::vector<float> & lexical_anchor_densities,
    float avg_slots_per_chunk = 1.5f,
    float variance_weight = 0.6f,
    float anchor_weight = 0.4f) {
    const size_t m = chunk_variances.size();
    std::vector<int> slots(m, 1);
    if (m == 0) return slots;

    const float clamped_avg = std::clamp(avg_slots_per_chunk, 1.0f, 4.0f);
    int remaining = std::max(0, static_cast<int>(std::floor(static_cast<double>(m) * clamped_avg + 1.0e-6)) -
                                    static_cast<int>(m));
    if (remaining <= 0) return slots;

    auto normalize_vec = [](const std::vector<float> & v) {
        std::vector<float> out(v.size(), 0.0f);
        if (v.empty()) return out;
        float lo = v[0], hi = v[0];
        for (float x : v) {
            if (x < lo) lo = x;
            if (x > hi) hi = x;
        }
        const float span = hi - lo;
        if (span > 1.0e-9f) {
            for (size_t i = 0; i < v.size(); ++i) out[i] = (v[i] - lo) / span;
        } else if (hi > 0.0f) {
            std::fill(out.begin(), out.end(), 1.0f);
        }
        return out;
    };

    const auto norm_var = normalize_vec(chunk_variances);
    std::vector<float> anchors(m, 0.0f);
    for (size_t i = 0; i < m && i < lexical_anchor_densities.size(); ++i) {
        anchors[i] = std::max(0.0f, lexical_anchor_densities[i]);
    }
    const auto norm_anc = normalize_vec(anchors);

    std::vector<float> complexity(m, 0.0f);
    for (size_t i = 0; i < m; ++i) {
        complexity[i] = variance_weight * norm_var[i] + anchor_weight * norm_anc[i];
    }

    // Greedy marginal-distortion-reduction water-filling over {1 -> 2 (cost 1), 2 -> 4 (cost 2)}.
    // Under a 1/s distortion model, 1->2 saves 0.5*c per slot, while 2->4 saves 0.125*c per slot.
    while (remaining > 0) {
        size_t best_idx = m;
        float best_gain_per_slot = -1.0f;
        int best_cost = 0;
        for (size_t i = 0; i < m; ++i) {
            if (slots[i] == 1 && remaining >= 1) {
                const float gain_per_slot = 0.5f * complexity[i];
                if (gain_per_slot > best_gain_per_slot) {
                    best_gain_per_slot = gain_per_slot;
                    best_idx = i;
                    best_cost = 1;
                }
            } else if (slots[i] == 2 && remaining >= 2) {
                const float gain_per_slot = 0.125f * complexity[i];
                if (gain_per_slot > best_gain_per_slot) {
                    best_gain_per_slot = gain_per_slot;
                    best_idx = i;
                    best_cost = 2;
                }
            }
        }
        if (best_idx == m || best_cost == 0 || best_gain_per_slot <= 0.0f) break;
        slots[best_idx] += best_cost;
        remaining -= best_cost;
    }
    return slots;
}

struct QueryRoutingResult {
    std::vector<float> routed_latent;
    std::vector<float> attention_weights;
    int top_chunk_idx = -1;
};

// Opt-in zero-train attention-weighted routing over cached chunk latents Z
// modulated by active turn query embedding q_turn.
static QueryRoutingResult route_coarse_latents_by_query(
    const std::vector<std::vector<float>> & chunk_latents,
    const std::vector<float> & query_emb,
    float temperature = 0.0f,
    float residual_mix = 0.15f) {
    QueryRoutingResult res;
    const size_t m = chunk_latents.size();
    const size_t d = query_emb.size();
    if (m == 0 || d == 0) return res;

    const float tau = temperature > 0.0f ? temperature : 0.25f;
    const float mix = std::clamp(residual_mix, 0.0f, 1.0f);

    double q_norm2 = 0.0;
    for (size_t j = 0; j < d; ++j) q_norm2 += static_cast<double>(query_emb[j]) * query_emb[j];
    const double q_norm = std::sqrt(std::max(q_norm2, 1.0e-12));

    std::vector<double> logits(m, 0.0);
    double max_logit = -std::numeric_limits<double>::infinity();
    int best_idx = 0;
    for (size_t i = 0; i < m; ++i) {
        const auto & z = chunk_latents[i];
        if (z.size() != d) continue;
        double dot = 0.0, z_norm2 = 0.0;
        for (size_t j = 0; j < d; ++j) {
            dot += static_cast<double>(z[j]) * query_emb[j];
            z_norm2 += static_cast<double>(z[j]) * z[j];
        }
        const double z_norm = std::sqrt(std::max(z_norm2, 1.0e-12));
        const double cos_sim = dot / (q_norm * z_norm);
        logits[i] = cos_sim / static_cast<double>(tau);
        if (logits[i] > max_logit) {
            max_logit = logits[i];
            best_idx = static_cast<int>(i);
        }
    }

    res.attention_weights.assign(m, 0.0f);
    double sum_exp = 0.0;
    for (size_t i = 0; i < m; ++i) {
        const double e = std::exp(logits[i] - max_logit);
        res.attention_weights[i] = static_cast<float>(e);
        sum_exp += e;
    }
    const double inv_sum = 1.0 / std::max(sum_exp, 1.0e-12);
    for (size_t i = 0; i < m; ++i) {
        res.attention_weights[i] = static_cast<float>(static_cast<double>(res.attention_weights[i]) * inv_sum);
    }

    res.routed_latent.assign(d, 0.0f);
    const float inv_m = 1.0f / static_cast<float>(m);
    for (size_t i = 0; i < m; ++i) {
        const auto & z = chunk_latents[i];
        if (z.size() != d) continue;
        const float w = (1.0f - mix) * res.attention_weights[i] + mix * inv_m;
        for (size_t j = 0; j < d; ++j) {
            res.routed_latent[j] += w * z[j];
        }
    }
    res.top_chunk_idx = best_idx;
    return res;
}

#ifndef PHOTON_R12_PRIMITIVES_ONLY

// Learned PHOTON hierarchy. The encoder and local decoder share the original
// weights, while their KV states and their attention spans are independent.
class LearnedHierarchy {
public:
    LearnedHierarchy(const fs::path & path, int width, const json & description) : width(width) {
        std::ifstream file(path, std::ios::binary);
        require(bool(file), "could not open the learned PHOTON weights");
        std::unique_ptr<gguf_context, decltype(&gguf_free)> header(
            gguf_init_from_file(path.u8string().c_str(), {true, nullptr}), gguf_free);
        require(bool(header), "could not read learned PHOTON weights");
        const auto uint_value = [&](const char * name) {
            const auto key = gguf_find_key(header.get(), name);
            require(key >= 0 && gguf_get_kv_type(header.get(), key) == GGUF_TYPE_UINT32,
                    "invalid PHOTON integer metadata");
            return gguf_get_val_u32(header.get(), key);
        };
        const auto optional_uint_value = [&](const char * name, uint32_t fallback) {
            const auto key = gguf_find_key(header.get(), name);
            if (key < 0) {
                return fallback;
            }
            require(gguf_get_kv_type(header.get(), key) == GGUF_TYPE_UINT32,
                    "invalid PHOTON integer metadata");
            return gguf_get_val_u32(header.get(), key);
        };
        const auto string_value = [&](const char * name) {
            const auto key = gguf_find_key(header.get(), name);
            require(key >= 0 && gguf_get_kv_type(header.get(), key) == GGUF_TYPE_STRING,
                    "invalid PHOTON string metadata");
            return std::string(gguf_get_val_str(header.get(), key));
        };
        chunk = uint_value("photon.chunk_size");
        prefix = uint_value("photon.prefix_tokens");
        rank = uint_value("photon.rank");
        prompt_tail = description.value("prompt_tail_tokens", 0);
        retrieval_tokens = description.value("retrieval_tokens", 0);
        tool_context_tokens = description.value("tool_context_tokens", 0);
        active_turn_tokens = description.value("active_turn_tokens", 0);
        require(retrieval_tokens >= 0 && retrieval_tokens <= 64 &&
                    tool_context_tokens >= 0 && tool_context_tokens <= 768 &&
                    active_turn_tokens >= 0 && active_turn_tokens <= 512,
                "invalid bounded PHOTON context support");
        if (prompt_tail != 0) {
            require(prompt_tail >= 1 && prompt_tail < chunk && uint_value("photon.prompt_tail_tokens") == static_cast<uint32_t>(prompt_tail),
                    "invalid learned PHOTON prompt alignment");
        }
        const auto sidecar_architecture = string_value("general.architecture");
        require((sidecar_architecture == "inkling2_photon" || sidecar_architecture == "photon_hiergen") &&
                    string_value("photon.source_sha256") == description.at("source_sha256") &&
                    uint_value("photon.training_steps") == description.at("training_steps") &&
                    uint_value("photon.training_steps") > 0 &&
                    chunk >= groups && chunk <= 2048 && chunk % groups == 0 &&
                    prefix >= 2 && prefix <= 32 && rank >= 1 && rank <= 256 &&
                    chunk == description.at("chunk_size") && prefix == description.at("prefix_tokens"),
                "learned PHOTON metadata does not match the manifest");
        const auto read = [&](const char * name, int columns, int rows = 1) {
            const auto index = gguf_find_tensor(header.get(), name);
            require(index >= 0 && gguf_get_tensor_type(header.get(), index) == GGML_TYPE_F32,
                    "missing learned PHOTON tensor");
            const auto * shape = gguf_get_tensor_ne(header.get(), index);
            require(shape[0] == columns && shape[1] == rows && shape[2] == 1 && shape[3] == 1,
                    "invalid learned PHOTON tensor shape");
            std::vector<float> values(static_cast<size_t>(columns) * rows);
            file.seekg(gguf_get_data_offset(header.get()) + gguf_get_tensor_offset(header.get(), index));
            require(bool(file.read(reinterpret_cast<char *>(values.data()), values.size() * sizeof(float))) &&
                        std::all_of(values.begin(), values.end(), [](float value) { return std::isfinite(value); }),
                    "invalid learned PHOTON tensor data");
            return values;
        };
        chunk_weights = read("photon.chunk_weights", chunk);
        chunk_down = read("photon.chunk_down", groups * width, rank);
        chunk_up = read("photon.chunk_up", rank, width);
        converter_down = read("photon.converter_down", width, rank);
        converter_up = read("photon.converter_up", rank, prefix * width);
        converter_gate = read("photon.converter_gate", width, prefix);
        converter_bias = read("photon.converter_bias", width, prefix);
        nonlinear_mlp = optional_uint_value("photon.nonlinear_mlp", 0) != 0;
        salience_heads = static_cast<int>(optional_uint_value("photon.salience_heads", 1));
        require(salience_heads >= 1 && salience_heads <= 8 && width % salience_heads == 0,
                "invalid learned PHOTON salience head count");
        if (gguf_find_tensor(header.get(), "photon.salience") >= 0) {
            salience = read("photon.salience", width, salience_heads);
        }
        mtp_steps = static_cast<int>(optional_uint_value("photon.mtp_steps", 0));
        mtp_rank = static_cast<int>(optional_uint_value("photon.mtp_rank", static_cast<uint32_t>(rank)));
        require(mtp_steps >= 0 && mtp_steps <= 4, "invalid learned PHOTON MTP step count");
        if (description.contains("mtp_steps")) {
            require(description.at("mtp_steps") == mtp_steps,
                    "learned PHOTON MTP metadata does not match the manifest");
        }
        if (mtp_steps > 0) {
            require(mtp_rank >= 1 && mtp_rank <= 256, "invalid learned PHOTON MTP rank");
            mtp_down = read("photon.mtp_down", 2 * width, mtp_rank);
            mtp_up = read("photon.mtp_up", mtp_rank, mtp_steps * width);
        }
        scale = read("photon.embedding_rms", 1).front();
        require(scale > 0 &&
                    std::abs(std::accumulate(chunk_weights.begin(), chunk_weights.end(), 0.0) - 1.0) < 1e-4 &&
                    std::all_of(chunk_weights.begin(), chunk_weights.end(), [](float value) { return value >= 0; }),
                "invalid learned PHOTON chunk normalization");
        log_chunk_weights.resize(chunk_weights.size());
        for (size_t i = 0; i < chunk_weights.size(); ++i) {
            log_chunk_weights[i] = std::log(std::max(chunk_weights[i], 1.0e-20f));
        }
        salience_scale = scale * std::sqrt(static_cast<float>(width));
        const auto any_nz = [](const std::vector<float> & v) {
            return std::any_of(v.begin(), v.end(), [](float x) { return x != 0.0f; });
        };
        learned_converter = any_nz(chunk_down) || any_nz(chunk_up) ||
                            any_nz(converter_down) || any_nz(converter_up) || any_nz(converter_bias);
    }

    std::vector<float> summarize(Weights & weights, const llama_token * tokens, int count) const {
        require(count > 0 && count <= chunk, "invalid learned PHOTON input chunk");
        const int pad = chunk - count;
        const int group_size = chunk / groups;
        std::vector<float> pooled(static_cast<size_t>(groups) * width, 0.0f);
        std::vector<float> flat_rows(static_cast<size_t>(count) * width);
        for (int i = 0; i < count; ++i) {
            float * row = flat_rows.data() + static_cast<size_t>(i) * width;
            weights.normalized_embedding_into(tokens[i], row);
            float * group = pooled.data() + static_cast<size_t>((pad + i) / group_size) * width;
            for (int j = 0; j < width; ++j) {
                group[j] += row[j] / group_size;
            }
        }
        const bool has_salience = !salience.empty();
        const int heads = has_salience ? salience_heads : 1;
        const int slice = width / heads;
        std::vector<float> logits(count), mean(width, 0.0f);
        for (int h = 0; h < heads; ++h) {
            const float * sal = has_salience ? salience.data() + static_cast<size_t>(h) * width : nullptr;
            float maximum = -std::numeric_limits<float>::infinity();
            for (int i = 0; i < count; ++i) {
                const float * row = flat_rows.data() + static_cast<size_t>(i) * width;
                const float dot = sal ? std::inner_product(sal, sal + width, row, 0.0f) : 0.0f;
                logits[i] = log_chunk_weights[pad + i] + dot / salience_scale;
                maximum = std::max(maximum, logits[i]);
            }
            float sum = 0.0f;
            for (int i = 0; i < count; ++i) {
                const float weight = std::exp(logits[i] - maximum);
                sum += weight;
                const float * row = flat_rows.data() + static_cast<size_t>(i) * width;
                for (int j = h * slice; j < (h + 1) * slice; ++j) {
                    mean[j] += row[j] * weight;
                }
            }
            for (int j = h * slice; j < (h + 1) * slice; ++j) {
                mean[j] /= sum;
            }
        }
        auto hidden = multiply(chunk_down, pooled);
        if (nonlinear_mlp) {
            for (float & v : hidden) {
                v = silu(v);
            }
        }
        const auto delta = multiply(chunk_up, hidden);
        for (int i = 0; i < width; ++i) {
            mean[i] += delta[i];
        }
        return normalize(std::move(mean), scale);
    }

    std::vector<std::vector<float>> condition(std::vector<float> parent) const {
        parent = normalize(std::move(parent), 1.0f);
        auto hidden = multiply(converter_down, parent);
        if (nonlinear_mlp) {
            for (float & v : hidden) {
                v = silu(v);
            }
        }
        const auto expanded = multiply(converter_up, hidden);
        std::vector<std::vector<float>> rows(prefix, std::vector<float>(width));
        for (int i = 0; i < prefix; ++i) {
            for (int j = 0; j < width; ++j) {
                const int k = i * width + j;
                rows[i][j] = scale * (parent[j] * converter_gate[k] + expanded[k] + converter_bias[k]);
            }
        }
        return rows;
    }

    bool has_learned_converter() const {
        return learned_converter;
    }

    bool has_mtp() const {
        return mtp_steps > 0;
    }

    std::vector<float> predict_mtp(const std::vector<float> & hidden,
                                   const std::vector<float> & token_emb,
                                   int steps) const {
        require(steps > 0 && steps <= mtp_steps, "invalid MTP draft step count");
        require(static_cast<int>(hidden.size()) == width &&
                    static_cast<int>(token_emb.size()) == width,
                "invalid MTP input state width");
        const float hidden_rms = std::max(rms(hidden), 1.0e-6f);
        const float emb_rms = std::max(rms(token_emb), 1.0e-6f);
        std::vector<float> input(static_cast<size_t>(2) * width);
        for (int i = 0; i < width; ++i) {
            input[i] = hidden[i] / hidden_rms;
            input[width + i] = token_emb[i] / emb_rms;
        }
        auto latent = multiply(mtp_down, input);
        for (float & value : latent) {
            value = silu(value);
        }
        std::vector<float> states(static_cast<size_t>(steps) * width);
        for (int row = 0; row < steps * width; ++row) {
            states[row] = hidden_rms * std::inner_product(
                latent.begin(), latent.end(),
                mtp_up.begin() + static_cast<size_t>(row) * mtp_rank, 0.0f);
        }
        return states;
    }

    int chunk = 0;
    int prefix = 0;
    int prompt_tail = 0;
    int retrieval_tokens = 0;
    int tool_context_tokens = 0;
    int active_turn_tokens = 0;
    int mtp_steps = 0;
    int mtp_rank = 0;

private:
    static float silu(float x) {
        return x >= 0.0f ? x / (1.0f + std::exp(-x))
                         : (x * std::exp(x)) / (1.0f + std::exp(x));
    }

    static std::vector<float> multiply(const std::vector<float> & matrix, const std::vector<float> & input) {
        std::vector<float> output(matrix.size() / input.size());
        for (size_t i = 0; i < output.size(); ++i) {
            output[i] = std::inner_product(input.begin(), input.end(), matrix.begin() + i * input.size(), 0.0f);
        }
        return output;
    }

    static std::vector<float> normalize(std::vector<float> row, float scale) {
        const float factor = scale / std::max(rms(row), 1.0e-6f);
        for (float & value : row) {
            value *= factor;
        }
        return row;
    }

    static constexpr int groups = 4;
    int width;
    int rank = 0;
    int salience_heads = 1;
    bool nonlinear_mlp = false;
    float scale = 0.0f;
    float salience_scale = 1.0f;
    bool learned_converter = false;
    std::vector<float> chunk_weights, log_chunk_weights, chunk_down, chunk_up, salience;
    std::vector<float> converter_down, converter_up, converter_gate, converter_bias;
    std::vector<float> mtp_down, mtp_up;
};

// Tool schemas belong to the control plane. When explicitly enabled, keep
// the declaration as a small fixed prefix so the locally decoded tool call
// is conditioned on its exact name and argument schema.
static std::vector<llama_token> photon_tool_prefix(const llama_vocab * vocab,
                                                   const std::vector<llama_token> & prompt,
                                                   int archived, int limit) {
    if (archived == 0 || limit == 0) {
        return {};
    }
    constexpr std::string_view declaration = "<|message_system|>tool_declare<|content_xml|>";
    constexpr std::string_view end = "<|end_message|>";
    llama_token start[16], stop;
    const int count = llama_tokenize(vocab, declaration.data(), declaration.size(), start, 16, false, true);
    if (count <= 0 || llama_tokenize(vocab, end.data(), end.size(), &stop, 1, false, true) != 1) {
        return {};
    }
    const auto header_end = prompt.begin() + std::min(archived, count + 2);
    const auto first = std::search(prompt.begin(), header_end, start, start + count);
    if (first == header_end) {
        return {};
    }
    const auto maximum = std::min(prompt.begin() + archived, first + std::min(limit, archived - int(first - prompt.begin())));
    if (maximum - first <= count) {
        return {};
    }
    const auto last = std::find(first + count, maximum, stop);
    return last == maximum ? std::vector<llama_token>{} : std::vector<llama_token>(first, last + 1);
}

struct PhotonTurnState {
    int tail;
    std::vector<llama_token> prefix;
};

// Preserve the active request and latest complete call/result pair when they
// would otherwise be cut by compression. These are original framed tokens,
// with a hard budget. The volatile tool result itself is never fabricated.
static PhotonTurnState photon_turn_state(const llama_vocab * vocab, const std::vector<llama_token> & prompt,
                                          int tail, int chunk, int limit) {
    PhotonTurnState result{tail, {}};
    const int length = static_cast<int>(prompt.size());
    if (limit == 0 || length <= chunk) {
        return result;
    }
    const auto boundary = [&](std::string_view text) {
        llama_token token = LLAMA_TOKEN_NULL;
        if (llama_tokenize(vocab, text.data(), text.size(), &token, 1, false, true) != 1) {
            return LLAMA_TOKEN_NULL;
        }
        return token;
    };
    const auto user = boundary("<|message_user|>");
    const auto model = boundary("<|message_model|>");
    const auto tool = boundary("<|message_tool|>");
    const auto end = boundary("<|end_message|>");
    const auto user_it = user != LLAMA_TOKEN_NULL
        ? std::find(prompt.rbegin(), prompt.rend(), user) : prompt.rend();
    if (user_it != prompt.rend()) {
        const auto request_first = user_it.base() - 1;
        const auto result_it = tool != LLAMA_TOKEN_NULL
            ? std::find(prompt.rbegin(), user_it, tool) : user_it;
        if (result_it == user_it) {
            // Keep the whole latest request when it fits a short local tail.
            const int from_request = static_cast<int>(prompt.end() - request_first);
            if (from_request <= chunk / 2) {
                result.tail = std::max(tail, from_request);
            }
            return result;
        }
        const auto tool_first = result_it.base() - 1;
        const auto call_it = model != LLAMA_TOKEN_NULL
            ? std::find(std::make_reverse_iterator(tool_first),
                        std::make_reverse_iterator(request_first), model)
            : std::make_reverse_iterator(request_first);
        const auto call_first = call_it == std::make_reverse_iterator(request_first) ? tool_first : call_it.base() - 1;
        const auto tool_end = end != LLAMA_TOKEN_NULL
            ? std::find(tool_first, prompt.end(), end) : prompt.end();
        if (tool_end == prompt.end()) {
            return result;
        }
        const int from_call = static_cast<int>(prompt.end() - call_first);
        if (from_call <= chunk / 2) {
            result.tail = from_call;
        }
        const auto archive_end = prompt.end() - result.tail;
        const auto request_end = end != LLAMA_TOKEN_NULL
            ? std::find(request_first, tool_first, end) : tool_first;
        if (request_end != tool_first && request_end < archive_end && request_end + 1 - request_first <= limit / 2) {
            result.prefix.insert(result.prefix.end(), request_first, request_end + 1);
        }
        if (call_first < archive_end && tool_end < archive_end &&
                tool_end + 1 - call_first <= limit - static_cast<int>(result.prefix.size())) {
            result.prefix.insert(result.prefix.end(), call_first, tool_end + 1);
        }
        return result;
    }

    // Generalized turn-state preservation for ChatML, Llama-3, and Gemma templates.
    const auto piece = [&](llama_token tok) {
        char bytes[256];
        const int size = llama_token_to_piece(vocab, tok, bytes, sizeof(bytes), 0, false);
        return size > 0 ? std::string(bytes, size) : std::string{};
    };
    const auto trim_role = [](std::string_view text) {
        while (!text.empty() && (text.front() == ' ' || text.front() == '\t' || text.front() == '\r')) {
            text.remove_prefix(1);
        }
        while (!text.empty() && (text.back() == ' ' || text.back() == '\t' || text.back() == '\r')) {
            text.remove_suffix(1);
        }
        return text;
    };
    struct Turn {
        int start;
        int end;
        std::string role;
    };
    std::vector<Turn> turns;
    const auto collect_newline_turns = [&](std::string_view start_text, std::string_view end_text) {
        const auto start_tok = boundary(start_text);
        if (start_tok == LLAMA_TOKEN_NULL) return false;
        const auto end_tok = boundary(end_text);
        for (int i = 0; i < length; ++i) {
            if (prompt[i] != start_tok) continue;
            std::string header;
            std::string role;
            for (int j = i + 1; j < length && header.size() < 24; ++j) {
                if (llama_vocab_is_control(vocab, prompt[j])) break;
                header += piece(prompt[j]);
                const auto nl = header.find('\n');
                if (nl != std::string::npos) {
                    role = std::string(trim_role(std::string_view(header.data(), nl)));
                    break;
                }
            }
            if (role.empty()) continue;
            int stop = length;
            for (int k = i + 1; k < length; ++k) {
                if (end_tok != LLAMA_TOKEN_NULL && prompt[k] == end_tok) {
                    stop = k + 1;
                    break;
                }
                if (prompt[k] == start_tok) {
                    stop = k;
                    break;
                }
            }
            turns.push_back({i, stop, std::move(role)});
        }
        return !turns.empty();
    };
    const auto collect_llama3_turns = [&]() {
        const auto start_tok = boundary("<|start_header_id|>");
        const auto end_hdr = boundary("<|end_header_id|>");
        if (start_tok == LLAMA_TOKEN_NULL || end_hdr == LLAMA_TOKEN_NULL) return false;
        const auto eot = boundary("<|eot_id|>");
        for (int i = 0; i < length; ++i) {
            if (prompt[i] != start_tok) continue;
            std::string role;
            int header_end = -1;
            for (int j = i + 1; j < std::min(length, i + 16); ++j) {
                if (prompt[j] == end_hdr) {
                    header_end = j;
                    break;
                }
                if (llama_vocab_is_control(vocab, prompt[j])) break;
                role += piece(prompt[j]);
            }
            if (header_end < 0) continue;
            int stop = length;
            for (int k = header_end + 1; k < length; ++k) {
                if (eot != LLAMA_TOKEN_NULL && prompt[k] == eot) {
                    stop = k + 1;
                    break;
                }
                if (prompt[k] == start_tok) {
                    stop = k;
                    break;
                }
            }
            turns.push_back({i, stop, std::string(trim_role(role))});
        }
        return !turns.empty();
    };

    if (!collect_newline_turns("<|im_start|>", "<|im_end|>") &&
        !collect_llama3_turns() &&
        !collect_newline_turns("<start_of_turn>", "<end_of_turn>")) {
        return result;
    }
    int user_idx = -1;
    for (int i = static_cast<int>(turns.size()) - 1; i >= 0; --i) {
        if (turns[i].role == "user") {
            user_idx = i;
            break;
        }
    }
    if (user_idx < 0) {
        return result;
    }
    int tool_idx = -1;
    for (int i = static_cast<int>(turns.size()) - 1; i > user_idx; --i) {
        if (turns[i].role == "tool" || turns[i].role == "ipython") {
            tool_idx = i;
            break;
        }
    }
    if (tool_idx < 0) {
        const int from_request = length - turns[user_idx].start;
        if (from_request <= chunk / 2) {
            result.tail = std::max(tail, from_request);
        }
        return result;
    }
    int call_start = turns[tool_idx].start;
    for (int i = tool_idx - 1; i > user_idx; --i) {
        if (turns[i].role == "assistant" || turns[i].role == "model") {
            call_start = turns[i].start;
            break;
        }
    }
    const int tool_end = turns[tool_idx].end;
    const int from_call = length - call_start;
    if (from_call <= chunk / 2) {
        result.tail = from_call;
    }
    const int archive_end = length - result.tail;
    const auto & req = turns[user_idx];
    if (req.end <= turns[tool_idx].start && req.end <= archive_end && req.end - req.start <= limit / 2) {
        result.prefix.insert(result.prefix.end(), prompt.begin() + req.start, prompt.begin() + req.end);
    }
    if (call_start < archive_end && tool_end <= archive_end &&
        tool_end - call_start <= limit - static_cast<int>(result.prefix.size())) {
        result.prefix.insert(result.prefix.end(), prompt.begin() + call_start, prompt.begin() + tool_end);
    }
    return result;
}

static std::vector<double> softmax_top_p(const std::vector<float> & logits, float temperature, float top_p) {
    require(!logits.empty() && temperature > 0.0f && top_p > 0.0f && top_p <= 1.0f,
            "invalid stochastic sampling distribution parameters");
    const float peak = *std::max_element(logits.begin(), logits.end());
    require(std::isfinite(peak), "model returned a non-finite logit");
    const double inv_temp = 1.0 / static_cast<double>(temperature);
    std::vector<double> probs(logits.size(), 0.0);
    double sum = 0.0;
    for (size_t i = 0; i < logits.size(); ++i) {
        if (std::isfinite(logits[i])) {
            const double weight = std::exp((static_cast<double>(logits[i]) - peak) * inv_temp);
            probs[i] = weight;
            sum += weight;
        }
    }
    require(std::isfinite(sum) && sum > 0.0, "invalid softmax normalizer");
    const double inv_sum = 1.0 / sum;
    for (double & p : probs) {
        p *= inv_sum;
    }
    if (top_p < 1.0f) {
        // Filter negligible tail entries before sorting to avoid O(V log V) sort
        // on large vocabularies; fall back to full sort only if mass is insufficient.
        const double threshold = std::exp(-18.0) * inv_sum;
        std::vector<size_t> order;
        order.reserve(256);
        double filtered_mass = 0.0;
        for (size_t i = 0; i < probs.size(); ++i) {
            if (probs[i] >= threshold) {
                order.push_back(i);
                filtered_mass += probs[i];
            }
        }
        if (filtered_mass < static_cast<double>(top_p)) {
            order.resize(probs.size());
            std::iota(order.begin(), order.end(), 0);
        }
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            return probs[a] > probs[b];
        });
        double kept_sum = 0.0;
        size_t cutoff = 0;
        for (; cutoff < order.size(); ++cutoff) {
            kept_sum += probs[order[cutoff]];
            if (kept_sum >= static_cast<double>(top_p)) {
                ++cutoff;
                break;
            }
        }
        std::vector<double> filtered(probs.size(), 0.0);
        const double inv_kept = 1.0 / kept_sum;
        for (size_t i = 0; i < cutoff; ++i) {
            const size_t idx = order[i];
            filtered[idx] = probs[idx] * inv_kept;
        }
        probs.swap(filtered);
    }
    return probs;
}

static llama_token sample_categorical(const std::vector<double> & probs, std::mt19937_64 & rng) {
    const double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
    double cumulative = 0.0;
    llama_token fallback = 0;
    for (size_t i = 0; i < probs.size(); ++i) {
        if (probs[i] > 0.0) {
            fallback = static_cast<llama_token>(i);
            cumulative += probs[i];
            if (u < cumulative) {
                return fallback;
            }
        }
    }
    return fallback;
}

static llama_token sample_residual(const std::vector<double> & target,
                                   const std::vector<double> & draft,
                                   std::mt19937_64 & rng) {
    std::vector<double> residual(target.size(), 0.0);
    double sum = 0.0;
    for (size_t i = 0; i < target.size(); ++i) {
        const double diff = target[i] - draft[i];
        if (diff > 0.0) {
            residual[i] = diff;
            sum += diff;
        }
    }
    if (!(sum > 0.0)) {
        return sample_categorical(target, rng);
    }
    const double inv_sum = 1.0 / sum;
    for (double & p : residual) {
        p *= inv_sum;
    }
    return sample_categorical(residual, rng);
}

static json hiergen(const LearnedHierarchy & hierarchy, Weights & weights, llama_model * model,
                    const std::vector<llama_token> & prompt, int budget, int threads,
                    llama_sampler * sampler, const TextBoundary & boundary,
                    const TokenObserver & observe, ResponseStarts starts,
                    const std::vector<llama_token> * teacher = nullptr,
                    SamplingParams sampling = {}, RenderedUserSpan rendered = {},
                    bool header_first = false, int inkling_header_begin = -1,
                    bool allow_experimental_teacher_prefix = true, bool compact_kv = false,
                    bool fast_prefill = false, bool enable_mid_tier_pyramid = false,
                    bool enable_query_routing = false) {
    using Clock = std::chrono::steady_clock;
    const auto started = Clock::now();
    const int chunk = hierarchy.chunk;
    const int length = static_cast<int>(prompt.size());
    const auto * vocab = llama_model_get_vocab(model);
    const int ordinary_tail = hierarchy.prompt_tail > 0 ? (length < chunk ? length : hierarchy.prompt_tail)
                                                         : length % chunk;
    const auto tools = photon_tool_prefix(vocab, prompt, length - ordinary_tail, hierarchy.tool_context_tokens);
    const auto turn = photon_turn_state(vocab, prompt, ordinary_tail, chunk,
                                        tools.empty() ? 0 : hierarchy.active_turn_tokens);
    const int tail = turn.tail;
    const int archive = length - tail;
    const int partial = archive % chunk;
    const int complete = (archive + chunk - 1) / chunk;
    // A short prompt can enter compressed mode while the answer is being written.
    // Its first archived block then has the same alignment as a fresh prefill.
    const int transition_tail = complete == 0 && tail + budget >= chunk ? hierarchy.prompt_tail : 0;
    const int rolling_tail = tools.empty() ? hierarchy.prompt_tail : 0;
    // Both sessions request only the last output row, including during batched prefill.
    Session coarse(model, std::max(1, complete + (tail + budget + transition_tail) / chunk),
                   threads, true, 1, 0, compact_kv);
    const int legacy_bound = chunk + hierarchy.prefix + hierarchy.retrieval_tokens
                             + hierarchy.tool_context_tokens + hierarchy.active_turn_tokens;
    const int instruction_budget = rolling_tail ? std::max(rolling_tail, chunk / 2) : 0;
    const int mid_tier_bound = enable_mid_tier_pyramid ? 32 : 0;
    const int bound = std::max(legacy_bound, chunk + rolling_tail + hierarchy.prefix +
                                          instruction_budget + 16 + 4 * hierarchy.retrieval_tokens) +
                      mid_tier_bound;
    const bool use_mtp = hierarchy.has_mtp() && !teacher && (sampler == nullptr || sampling.temperature > 0.0f);
    Session local(model, bound, threads, use_mtp,
                  use_mtp ? static_cast<uint32_t>(hierarchy.mtp_steps + 1) : 1,
                  use_mtp ? hierarchy.mtp_steps : 0, compact_kv);
    coarse.fast_prefill = local.fast_prefill = fast_prefill;
    const auto before_prefill = Clock::now();
    ResponsePrefix response(std::move(starts));
    PromptRecall recall(vocab, prompt, tools.empty() ? hierarchy.retrieval_tokens : 0, rendered);
    const int instruction_start = instruction_budget ? recall.last_instruction_start(instruction_budget) : length;
    const auto user_header = recall.user_header_range();
    const int user_hdr_begin = user_header.first;
    const int user_hdr_end = user_header.second;
    const bool use_latent_prefix = hierarchy.has_learned_converter() ||
                                   (teacher && allow_experimental_teacher_prefix);
    int archived = archive;
    int copied = 0;
    size_t teacher_latent_rows_peak = 0;
    int header_first_rebuilds = 0;
    std::vector<llama_token> header_first_ids;
    int cached_tools_len = 0;
    MidTierPyramidBuffer mid_tier_pyramid(4, 8);
    std::vector<std::vector<float>> cached_coarse_latents;
    SubChunkQuestIndex subchunk_quest(weights.width, 16);
    int quest_chunks_indexed = 0;
    const auto index_chunk_for_quest = [&](const llama_token * chunk_tokens, int token_start, int count) {
        if (!enable_query_routing || count <= 0) return;
        std::vector<float> flat_embs(static_cast<size_t>(count) * static_cast<size_t>(weights.width));
        for (int t = 0; t < count; ++t) {
            weights.normalized_embedding_into(
                chunk_tokens[t], flat_embs.data() + static_cast<size_t>(t) * static_cast<size_t>(weights.width));
        }
        subchunk_quest.add_chunk(quest_chunks_indexed++, token_start, flat_embs.data(), count);
    };
    const auto build_turn_query_emb = [&]() -> std::vector<float> {
        const int q_start = std::max(0, length - std::min(length, 32));
        std::vector<float> q_emb(static_cast<size_t>(weights.width), 0.0f);
        if (q_start >= length) return q_emb;
        std::vector<float> row(static_cast<size_t>(weights.width));
        const float inv_n = 1.0f / static_cast<float>(length - q_start);
        for (int t = q_start; t < length; ++t) {
            weights.normalized_embedding_into(prompt[t], row.data());
            for (int d = 0; d < weights.width; ++d) {
                q_emb[static_cast<size_t>(d)] += row[static_cast<size_t>(d)] * inv_n;
            }
        }
        return q_emb;
    };
    const std::vector<float> turn_query_emb = enable_query_routing ? build_turn_query_emb() : std::vector<float>{};
    const auto apply_parent = [&](bool rollover) {
        // Preserve static tools KV prefix across chunk rollovers instead of wiping & re-prefilling.
        if (rollover && cached_tools_len > 0 && local.discard_after(cached_tools_len)) {
            // Static tools prefix [0, cached_tools_len) remains warm in KV cache.
        } else {
            local.reset();
            cached_tools_len = 0;
            if (!tools.empty()) {
                local.append(tools.data(), tools.size());
                cached_tools_len = static_cast<int>(tools.size());
            }
        }
        const int hdr_stop = std::min(user_hdr_end, archived);
        const bool has_header = hdr_stop > user_hdr_begin;
        bool moved_header = false;
        if (use_latent_prefix) {
            std::vector<float> parent_state = coarse.hidden();
            if (enable_query_routing && !cached_coarse_latents.empty() && !turn_query_emb.empty()) {
                const auto routed = route_coarse_latents_by_query(cached_coarse_latents, turn_query_emb);
                if (routed.routed_latent.size() == parent_state.size()) {
                    for (size_t j = 0; j < parent_state.size(); ++j) {
                        parent_state[j] = 0.7f * parent_state[j] + 0.3f * routed.routed_latent[j];
                    }
                }
            }
            const auto prefix_latents = hierarchy.condition(std::move(parent_state));
            const bool non_zero_prefix = std::any_of(prefix_latents.begin(), prefix_latents.end(),
                [](const std::vector<float> & row) {
                    return std::any_of(row.begin(), row.end(), [](float v) { return v != 0.0f; });
                });
            if (non_zero_prefix) {
                if (header_first && tools.empty() && turn.prefix.empty()) {
                    if (has_header && hdr_stop == user_hdr_end && rendered.end > rendered.begin) {
                        local.append(prompt.data() + user_hdr_begin, hdr_stop - user_hdr_begin);
                        moved_header = true;
                        header_first_ids.assign(prompt.begin() + user_hdr_begin, prompt.begin() + hdr_stop);
                        ++header_first_rebuilds;
                    } else if (inkling_header_begin >= 0 &&
                               inkling_header_begin + 2 <= std::min(archived, instruction_start)) {
                        local.append(prompt.data() + inkling_header_begin, 2);
                        header_first_ids.assign(prompt.begin() + inkling_header_begin,
                                                prompt.begin() + inkling_header_begin + 2);
                        ++header_first_rebuilds;
                    }
                }
                local.prefill_latents(prefix_latents, true, use_mtp);
                if (enable_mid_tier_pyramid && mid_tier_pyramid.size() > 0) {
                    const auto mid_slots = mid_tier_pyramid.flatten_fine_slots();
                    if (!mid_slots.empty()) {
                        local.prefill_latents(mid_slots, true, use_mtp);
                    }
                }
                if (teacher) teacher_latent_rows_peak = std::max(teacher_latent_rows_peak, prefix_latents.size());
            }
        }
        if (!turn.prefix.empty()) {
            local.append(turn.prefix.data(), turn.prefix.size());
        }
        if (has_header && !moved_header) {
            local.append(prompt.data() + user_hdr_begin, hdr_stop - user_hdr_begin);
        }
        const int search_end = std::min(archived, instruction_start);
        const auto recovered = recall.retrieve_records(search_end);
        if (!recovered.empty()) {
            local.append(recovered.data(), recovered.size());
        }
        const int inst_copy_start = std::max(instruction_start, user_hdr_end);
        if (archived > inst_copy_start) {
            local.append(prompt.data() + inst_copy_start, archived - inst_copy_start);
        }
        (void)rollover;
        copied = std::max(copied, static_cast<int>(recovered.size()));
    };

    std::vector<std::vector<float>> latents;
    constexpr int prefill_batch = 128;
    for (int offset = 0, i = 0; offset < archive; ++i) {
        const int count = (i == 0 && partial) ? partial : chunk;
        index_chunk_for_quest(prompt.data() + offset, offset, count);
        if (enable_mid_tier_pyramid) {
            auto mid_entry = mid_tier_pyramid.build_chunk(i, count, [&](int slice_off, int slice_len) {
                return hierarchy.summarize(weights, prompt.data() + offset + slice_off, slice_len);
            });
            MidTierPyramidBuffer::MidTierChunk evicted;
            if (mid_tier_pyramid.push_chunk(std::move(mid_entry), &evicted)) {
                if (enable_query_routing) cached_coarse_latents.push_back(evicted.coarse_slot);
                latents.push_back(std::move(evicted.coarse_slot));
            }
        } else {
            auto summary = hierarchy.summarize(weights, prompt.data() + offset, count);
            if (enable_query_routing) cached_coarse_latents.push_back(summary);
            latents.push_back(std::move(summary));
        }
        offset += count;
        if (i + 1 == complete || latents.size() == prefill_batch) {
            if (!latents.empty()) {
                coarse.prefill_latents(latents, i + 1 == complete);
                latents.clear();
            }
        }
    }
    if (enable_mid_tier_pyramid && coarse.position == 0 && mid_tier_pyramid.size() > 0) {
        // Seed coarse session with the newest mid-tier coarse slot so coarse.hidden() is valid.
        const auto & newest = mid_tier_pyramid.at(static_cast<size_t>(mid_tier_pyramid.size() - 1));
        if (enable_query_routing) cached_coarse_latents.push_back(newest.coarse_slot);
        coarse.step(newest.coarse_slot);
    }
    if (complete > 0) {
        apply_parent(false);
    }
    // The first chunk has no preceding context. It starts directly from the
    // original token embeddings. Later chunks receive only P(prefix) and
    // their own tokens, including during generation.
    std::vector<llama_token> current(prompt.begin() + archive, prompt.end());
    if (!current.empty()) {
        local.append(current.data(), current.size());
    }
    local.synchronize();
    const auto prefilled = Clock::now();
    std::vector<llama_token> tokens;
    bool in_text = true;
    bool stopped = false;
    double teacher_nll = 0;
    int local_peak = local.position;
    int mtp_drafted = 0;
    int mtp_accepted = 0;
    int mtp_verify_batches = 0;
    auto sampled_first = started, sampled_last = started;
    if (!use_mtp) {
        for (int i = 0; i < budget; ++i) {
            const auto vocabulary = llama_vocab_n_tokens(vocab);
            llama_token token;
            if (teacher) {
                token = teacher->at(i);
                const auto logits = local.logits(vocabulary);
                require(token >= 0 && token < vocabulary, "invalid teacher token");
                const double peak = *std::max_element(logits.begin(), logits.end());
                const double mass = std::accumulate(logits.begin(), logits.end(), 0.0,
                    [peak](double sum, float logit) { return sum + std::exp(double(logit) - peak); });
                teacher_nll += peak + std::log(mass) - logits[token];
            } else {
                token = response.sample(local, sampler, vocabulary);
            }
            sampled_last = Clock::now();
            if (!i) {
                sampled_first = sampled_last;
            }
            tokens.push_back(token);
            if (!teacher && (boundary.ends(vocab, token, in_text) || (observe && !observe(tokens)))) {
                stopped = true;
                break;
            }
            if (i + 1 == budget) {
                break;
            }
            current.push_back(token);
            const bool first_transition = coarse.position == 0;
            const int threshold = chunk + (first_transition ? 0 : rolling_tail);
            if (static_cast<int>(current.size()) == threshold) {
                const int consumed = first_transition ? chunk - transition_tail : chunk;
                recall.refresh_on_rollover(current.data(), consumed);
                index_chunk_for_quest(current.data(), archived, consumed);
                if (enable_mid_tier_pyramid) {
                    auto mid_entry = mid_tier_pyramid.build_chunk(complete + quest_chunks_indexed, consumed,
                        [&](int slice_off, int slice_len) {
                            return hierarchy.summarize(weights, current.data() + slice_off, slice_len);
                        });
                    MidTierPyramidBuffer::MidTierChunk evicted;
                    if (mid_tier_pyramid.push_chunk(std::move(mid_entry), &evicted)) {
                        if (enable_query_routing) cached_coarse_latents.push_back(evicted.coarse_slot);
                        coarse.step(evicted.coarse_slot);
                    }
                } else {
                    auto summary = hierarchy.summarize(weights, current.data(), consumed);
                    if (enable_query_routing) cached_coarse_latents.push_back(summary);
                    coarse.step(summary);
                }
                current.erase(current.begin(), current.begin() + consumed);
                archived = std::min(length, archived + consumed);
                apply_parent(true);
                if (!current.empty()) {
                    local.append(current.data(), static_cast<int>(current.size()));
                }
            } else {
                local.step(token);
            }
            local_peak = std::max(local_peak, static_cast<int>(local.position));
        }
    } else {
        const int vocabulary = llama_vocab_n_tokens(vocab);
        const bool stochastic = sampling.temperature > 0.0f;
        std::mt19937_64 rng(sampling.seed);
        bool has_rolled_over = false;
        const auto sample_next = [&]() -> llama_token {
            if (response.active()) {
                return response.sample(local, sampler, vocabulary);
            }
            if (stochastic) {
                const auto p = softmax_top_p(local.logits(vocabulary), sampling.temperature, sampling.top_p);
                return sample_categorical(p, rng);
            }
            return local.sample(nullptr, vocabulary, {});
        };
        const auto greedy_argmax = [](const std::vector<float> & row) -> llama_token {
            const auto best = std::max_element(row.begin(), row.end());
            require(std::isfinite(*best), "model returned a non-finite logit");
            return static_cast<llama_token>(best - row.begin());
        };

        llama_token token = sample_next();
        std::vector<float> pending_hidden = local.hidden();
        sampled_first = sampled_last = Clock::now();
        tokens.push_back(token);
        if (boundary.ends(vocab, token, in_text) || (observe && !observe(tokens))) {
            stopped = true;
        }
        while (!stopped && static_cast<int>(tokens.size()) < budget) {
            current.push_back(token);
            const bool first_transition = coarse.position == 0;
            const int threshold = chunk + (first_transition ? 0 : rolling_tail);
            if (static_cast<int>(current.size()) == threshold) {
                const int consumed = first_transition ? chunk - transition_tail : chunk;
                recall.refresh_on_rollover(current.data(), consumed);
                index_chunk_for_quest(current.data(), archived, consumed);
                if (enable_mid_tier_pyramid) {
                    auto mid_entry = mid_tier_pyramid.build_chunk(complete + quest_chunks_indexed, consumed,
                        [&](int slice_off, int slice_len) {
                            return hierarchy.summarize(weights, current.data() + slice_off, slice_len);
                        });
                    MidTierPyramidBuffer::MidTierChunk evicted;
                    if (mid_tier_pyramid.push_chunk(std::move(mid_entry), &evicted)) {
                        if (enable_query_routing) cached_coarse_latents.push_back(evicted.coarse_slot);
                        coarse.step(evicted.coarse_slot);
                    }
                } else {
                    auto summary = hierarchy.summarize(weights, current.data(), consumed);
                    if (enable_query_routing) cached_coarse_latents.push_back(summary);
                    coarse.step(summary);
                }
                current.erase(current.begin(), current.begin() + consumed);
                archived = std::min(length, archived + consumed);
                has_rolled_over = true;
                apply_parent(true);
                if (!current.empty()) {
                    local.append(current.data(), static_cast<int>(current.size()));
                }
                local_peak = std::max(local_peak, static_cast<int>(local.position));
                token = sample_next();
                pending_hidden = local.hidden();
                sampled_last = Clock::now();
                tokens.push_back(token);
                if (boundary.ends(vocab, token, in_text) || (observe && !observe(tokens))) {
                    stopped = true;
                }
                continue;
            }
            const int remaining_budget = budget - static_cast<int>(tokens.size());
            const int room_before_rollover = threshold - 1 - static_cast<int>(current.size());
            const int room_in_bound = bound - static_cast<int>(local.position) - 1;
            const int k = response.active()
                ? 0
                : std::min({hierarchy.mtp_steps, remaining_budget - 1, room_before_rollover, room_in_bound});
            if (k <= 0) {
                local.step(token);
                local_peak = std::max(local_peak, static_cast<int>(local.position));
                token = sample_next();
                pending_hidden = local.hidden();
                sampled_last = Clock::now();
                tokens.push_back(token);
                if (boundary.ends(vocab, token, in_text) || (observe && !observe(tokens))) {
                    stopped = true;
                }
                continue;
            }

            const auto draft_hiddens = hierarchy.predict_mtp(
                pending_hidden, weights.normalized_embedding(token), k);
            const auto draft_logits = weights.project_logits(draft_hiddens, k, vocabulary, threads);
            std::vector<llama_token> verify_tokens;
            verify_tokens.reserve(static_cast<size_t>(k) + 1);
            verify_tokens.push_back(token);
            std::vector<std::vector<double>> draft_probs;
            if (stochastic) {
                draft_probs.reserve(k);
            }
            for (int j = 0; j < k; ++j) {
                if (stochastic) {
                    auto q = softmax_top_p(draft_logits[j], sampling.temperature, sampling.top_p);
                    verify_tokens.push_back(sample_categorical(q, rng));
                    draft_probs.push_back(std::move(q));
                } else {
                    verify_tokens.push_back(greedy_argmax(draft_logits[j]));
                }
            }

            const llama_pos pos_before = local.position;
            const auto target_logits = local.verify_batch(verify_tokens.data(), k + 1, vocabulary);
            local_peak = std::max(local_peak, static_cast<int>(local.position));
            ++mtp_verify_batches;
            mtp_drafted += k;

            int accepted = 0;
            bool rejected = false;
            llama_token next_token = LLAMA_TOKEN_NULL;
            int next_hidden_index = k;
            for (int j = 0; j < k; ++j) {
                const llama_token draft_tok = verify_tokens[j + 1];
                llama_token verified_tok = LLAMA_TOKEN_NULL;
                bool match = false;
                if (stochastic) {
                    const auto p = softmax_top_p(target_logits[j], sampling.temperature, sampling.top_p);
                    const auto & q = draft_probs[j];
                    const double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
                    if (q[draft_tok] > 0.0 && u * q[draft_tok] <= p[draft_tok]) {
                        verified_tok = draft_tok;
                        match = true;
                    } else {
                        verified_tok = sample_residual(p, q, rng);
                        match = false;
                    }
                } else {
                    verified_tok = greedy_argmax(target_logits[j]);
                    match = (verified_tok == draft_tok);
                }
                sampled_last = Clock::now();
                tokens.push_back(verified_tok);
                if (match) {
                    ++accepted;
                    ++mtp_accepted;
                }
                if (boundary.ends(vocab, verified_tok, in_text) || (observe && !observe(tokens))) {
                    stopped = true;
                    break;
                }
                if (match) {
                    current.push_back(verified_tok);
                } else {
                    rejected = true;
                    next_token = verified_tok;
                    next_hidden_index = j;
                    break;
                }
            }
            if (stopped) {
                break;
            }
            if (rejected) {
                pending_hidden = local.hidden(next_hidden_index);
                const llama_pos keep_pos = pos_before + accepted + 1;
                if (!local.truncate(keep_pos)) {
                    if (coarse.position > 0) {
                        apply_parent(has_rolled_over);
                    } else {
                        local.reset();
                    }
                    if (!current.empty()) {
                        local.append(current.data(), static_cast<int>(current.size()));
                    }
                }
                token = next_token;
            } else {
                if (stochastic) {
                    const auto p = softmax_top_p(target_logits[k], sampling.temperature, sampling.top_p);
                    next_token = sample_categorical(p, rng);
                } else {
                    next_token = greedy_argmax(target_logits[k]);
                }
                sampled_last = Clock::now();
                tokens.push_back(next_token);
                if (boundary.ends(vocab, next_token, in_text) || (observe && !observe(tokens))) {
                    stopped = true;
                    break;
                }
                pending_hidden = local.hidden(k);
                token = next_token;
            }
        }
    }
    require(local_peak <= bound, "PHOTON local span exceeded its configured bound");
    json result = {{"mode", "hiergen"}, {"tokens", tokens}, {"text", detokenize(vocab, tokens)},
            {"prompt_tokens", prompt.size()}, {"stopped", stopped}, {"prefill_chunks", complete},
            {"prefill_seconds", std::chrono::duration<double>(prefilled - before_prefill).count()},
            {"first_seconds", std::chrono::duration<double>(sampled_first - started).count()},
            {"decode_seconds", std::chrono::duration<double>(sampled_last - sampled_first).count()},
            {"total_seconds", std::chrono::duration<double>(Clock::now() - started).count()},
            {"global_positions", coarse.position}, {"max_local_positions", local_peak},
            {"copied_archive_tokens", copied}, {"tool_context_tokens", tools.size()},
            {"active_turn_tokens", turn.prefix.size()}, {"kv_type", compact_kv ? "q8_0" : "f16"}};
    if (use_mtp) {
        result["mtp_drafted"] = mtp_drafted;
        result["mtp_accepted"] = mtp_accepted;
        result["mtp_verify_batches"] = mtp_verify_batches;
    }
    if (rendered.end > rendered.begin)
        result["rendered_user_span_tokens"] = rendered.end - rendered.begin;
    if (header_first) {
        result["header_first_rebuilds"] = header_first_rebuilds;
        result["header_first_ids"] = header_first_ids;
    }
    if (teacher) {
        result["teacher_nll"] = teacher_nll;
        result["teacher_latent_rows_peak"] = teacher_latent_rows_peak;
    }
    return result;
}
#endif // PHOTON_R12_PRIMITIVES_ONLY
