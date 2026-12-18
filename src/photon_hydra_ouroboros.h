#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <limits>
#include <random>
#include <unordered_map>
#include <vector>

#if defined(__AVX512F__)
#include <immintrin.h>
#endif

namespace photon {
namespace hydra_ouroboros {

// =============================================================================
// 1. Hydra Sequentially-Dependent Draft Heads (Ankner et al., 2024)
//    Instead of independent Medusa/MTP heads p(t_{k+1} | h_t), Hydra conditions
//    head k on BOTH the base hidden state h_t AND the embeddings of previously
//    drafted tokens (e(d_1), ..., e(d_{k-1})):
//      z_k = SiLU(W_h^(k) h_t + sum_{i=1}^{k-1} W_e^(k,i) e(d_i) + b^(k))
//      logits_k = U^(k) z_k
//    This captures inter-token conditional dependence at a tiny fraction of a
//    full transformer layer's FLOPs.
//
// 2. Ouroboros Phrase-Level Draft Reuse (Zhao et al., 2024)
//    Whenever speculative verification rejects a draft sequence at position j,
//    the discarded suffix (d_{j+1}, ..., d_gamma) is NOT wasted: it is stored
//    in a compact prefix-keyed Phrase Bank so future steps can draft whole
//    multi-token phrases in O(1) without invoking draft heads!
// =============================================================================

inline float dot_f32_avx512(const float* a, const float* b, int n) {
    int i = 0;
    float sum = 0.0f;
#if defined(__AVX512F__)
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    for (; i + 32 <= n; i += 32) {
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), acc0);
        acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16), acc1);
    }
    acc0 = _mm512_add_ps(acc0, acc1);
    for (; i + 16 <= n; i += 16) {
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), acc0);
    }
    sum = _mm512_reduce_add_ps(acc0);
#endif
    for (; i < n; ++i) sum += a[i] * b[i];
    return sum;
}

inline float silu_f32(float x) {
    return x / (1.0f + std::exp(-x));
}

struct HydraHeadWeights {
    int d_in = 0;      // hidden dimension
    int d_bottleneck = 0;
    int vocab_size = 0;
    // W_h: [d_bottleneck, d_in]
    std::vector<float> W_h;
    // W_e: [d_bottleneck, d_in] applied to mean/sum of prior drafted token embeddings
    std::vector<float> W_e;
    // bias: [d_bottleneck]
    std::vector<float> bias;
    // W_out: [vocab_size, d_bottleneck]
    std::vector<float> W_out;
};

class HydraDraftEngine {
public:
    HydraDraftEngine(int d_model, int vocab_size)
        : d_model_(d_model), vocab_size_(vocab_size) {}

    void add_head(HydraHeadWeights head) {
        heads_.push_back(std::move(head));
    }

    // Sequentially draft `num_steps` tokens conditioned on hidden state h_t and
    // token embedding table E [vocab_size, d_model].
    // Returns drafted token IDs and their per-step normalized probabilities.
    void draft_sequence(
        const float* h_t,
        const float* emb_table,
        int num_steps,
        std::vector<int32_t>& out_tokens,
        std::vector<std::vector<float>>& out_probs) const {
        const int steps = std::min<int>(num_steps, static_cast<int>(heads_.size()));
        out_tokens.clear();
        out_probs.clear();
        out_tokens.reserve(steps);
        out_probs.reserve(steps);

        std::vector<float> prefix_emb(d_model_, 0.0f);
        std::vector<float> hidden;
        std::vector<float> logits(vocab_size_, 0.0f);

        for (int k = 0; k < steps; ++k) {
            const auto& hd = heads_[k];
            hidden.resize(hd.d_bottleneck);

            // z_k = SiLU(W_h h_t + W_e prefix_emb + b)
            for (int r = 0; r < hd.d_bottleneck; ++r) {
                const float* wh_row = hd.W_h.data() + static_cast<size_t>(r) * hd.d_in;
                float val = dot_f32_avx512(wh_row, h_t, hd.d_in) + hd.bias[r];
                if (k > 0) {
                    const float* we_row = hd.W_e.data() + static_cast<size_t>(r) * hd.d_in;
                    val += dot_f32_avx512(we_row, prefix_emb.data(), hd.d_in);
                }
                hidden[r] = silu_f32(val);
            }

            // logits = W_out z_k
            float max_l = -std::numeric_limits<float>::infinity();
            int32_t best_tok = 0;
            for (int v = 0; v < vocab_size_; ++v) {
                const float* wo_row = hd.W_out.data() + static_cast<size_t>(v) * hd.d_bottleneck;
                float lv = dot_f32_avx512(wo_row, hidden.data(), hd.d_bottleneck);
                logits[v] = lv;
                if (lv > max_l) {
                    max_l = lv;
                    best_tok = v;
                }
            }

            // Softmax
            std::vector<float> probs(vocab_size_, 0.0f);
            float denom = 0.0f;
            for (int v = 0; v < vocab_size_; ++v) {
                probs[v] = std::exp(logits[v] - max_l);
                denom += probs[v];
            }
            const float inv = 1.0f / denom;
            for (int v = 0; v < vocab_size_; ++v) probs[v] *= inv;

            out_tokens.push_back(best_tok);
            out_probs.push_back(std::move(probs));

            // Update running prefix embedding sum for sequential conditioning
            const float* e_tok = emb_table + static_cast<size_t>(best_tok) * d_model_;
            for (int d = 0; d < d_model_; ++d) {
                prefix_emb[d] += e_tok[d];
            }
        }
    }

private:
    int d_model_;
    int vocab_size_;
    std::vector<HydraHeadWeights> heads_;
};

// =============================================================================
// Ouroboros Phrase Bank: recycles rejected speculative draft suffixes into
// zero-cost candidate phrases keyed by 1-token or 2-token prefix.
// =============================================================================
class OuroborosPhraseBank {
public:
    explicit OuroborosPhraseBank(size_t max_phrases_per_key = 8, size_t min_phrase_len = 2)
        : max_per_key_(max_phrases_per_key), min_len_(min_phrase_len) {}

    // Harvest any rejected suffix [draft[reject_idx], ..., draft.back()] of length >= min_len_
    void harvest_rejected_suffix(const std::vector<int32_t>& draft, size_t reject_idx) {
        if (reject_idx + min_len_ > draft.size()) return;
        const int32_t key = draft[reject_idx];
        std::vector<int32_t> suffix(draft.begin() + static_cast<ptrdiff_t>(reject_idx + 1), draft.end());
        if (suffix.empty()) return;

        auto& bucket = bank_[key];
        for (auto it = bucket.begin(); it != bucket.end(); ++it) {
            if (*it == suffix) {
                auto entry = std::move(*it);
                bucket.erase(it);
                bucket.push_back(std::move(entry));
                return;
            }
        }
        if (bucket.size() >= max_per_key_) bucket.pop_front();
        bucket.push_back(std::move(suffix));
        ++harvested_count_;
    }

    // Lookup longest / most-recent recycled continuation for `anchor_token`.
    bool lookup_phrase(int32_t anchor_token, std::vector<int32_t>& out_continuation) const {
        auto it = bank_.find(anchor_token);
        if (it == bank_.end() || it->second.empty()) return false;
        out_continuation = it->second.back();
        ++hit_count_;
        return true;
    }

    uint64_t harvested_count() const { return harvested_count_; }
    uint64_t hit_count() const { return hit_count_; }
    size_t num_keys() const { return bank_.size(); }

private:
    size_t max_per_key_;
    size_t min_len_;
    uint64_t harvested_count_ = 0;
    mutable uint64_t hit_count_ = 0;
    std::unordered_map<int32_t, std::deque<std::vector<int32_t>>> bank_;
};

// Lossless speculative rejection verification (Leviathan et al. 2023) integrated
// with automatic Ouroboros suffix harvesting on rejection.
inline std::vector<int32_t> verify_and_harvest_ouroboros(
    const std::vector<int32_t>& draft_tokens,
    const std::vector<std::vector<float>>& draft_probs,
    const std::vector<std::vector<float>>& target_probs, // size == draft_tokens.size() + 1
    OuroborosPhraseBank& phrase_bank,
    std::mt19937& rng) {
    std::uniform_real_distribution<float> uni(0.0f, 1.0f);
    std::vector<int32_t> accepted;
    const size_t gamma = draft_tokens.size();
    accepted.reserve(gamma + 1);

    for (size_t i = 0; i < gamma; ++i) {
        const int32_t tok = draft_tokens[i];
        const float q = std::max(draft_probs[i][tok], 1e-12f);
        const float p = target_probs[i][tok];
        const float alpha = std::min(1.0f, p / q);
        if (uni(rng) <= alpha) {
            accepted.push_back(tok);
        } else {
            // Harvest rejected suffix into Ouroboros Phrase Bank!
            phrase_bank.harvest_rejected_suffix(draft_tokens, i);
            // Sample exact residual token from norm(max(0, p - q))
            const auto& tp = target_probs[i];
            const auto& dp = draft_probs[i];
            double z = 0.0;
            for (size_t v = 0; v < tp.size(); ++v) {
                z += std::max(0.0, static_cast<double>(tp[v]) - static_cast<double>(dp[v]));
            }
            double u = uni(rng) * z;
            double acc = 0.0;
            int32_t sampled = static_cast<int32_t>(tp.size() - 1);
            for (size_t v = 0; v < tp.size(); ++v) {
                acc += std::max(0.0, static_cast<double>(tp[v]) - static_cast<double>(dp[v]));
                if (acc >= u) {
                    sampled = static_cast<int32_t>(v);
                    break;
                }
            }
            accepted.push_back(sampled);
            return accepted;
        }
    }

    // All gamma draft tokens accepted: sample bonus token from target_probs[gamma].
    const auto& bonus_p = target_probs[gamma];
    double u = uni(rng);
    double acc = 0.0;
    int32_t bonus = static_cast<int32_t>(bonus_p.size() - 1);
    for (size_t v = 0; v < bonus_p.size(); ++v) {
        acc += static_cast<double>(bonus_p[v]);
        if (acc >= u) {
            bonus = static_cast<int32_t>(v);
            break;
        }
    }
    accepted.push_back(bonus);
    return accepted;
}

} // namespace hydra_ouroboros
} // namespace photon
