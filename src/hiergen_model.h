#pragma once

#ifdef PHOTON_HIERGEN_ALGO_ONLY
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

using llama_token = int32_t;
#ifndef LLAMA_TOKEN_NULL
static constexpr llama_token LLAMA_TOKEN_NULL = -1;
#endif
static inline void require(bool ok, const char * message) {
    if (!ok) throw std::runtime_error(message);
}
static inline double sum_squares_8acc(const float * data, size_t count) {
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
    double s4 = 0.0, s5 = 0.0, s6 = 0.0, s7 = 0.0;
    const size_t limit = count & ~size_t(7);
    size_t i = 0;
    for (; i < limit; i += 8) {
        const double v0 = data[i + 0]; s0 += v0 * v0;
        const double v1 = data[i + 1]; s1 += v1 * v1;
        const double v2 = data[i + 2]; s2 += v2 * v2;
        const double v3 = data[i + 3]; s3 += v3 * v3;
        const double v4 = data[i + 4]; s4 += v4 * v4;
        const double v5 = data[i + 5]; s5 += v5 * v5;
        const double v6 = data[i + 6]; s6 += v6 * v6;
        const double v7 = data[i + 7]; s7 += v7 * v7;
    }
    double tail = 0.0;
    for (; i < count; ++i) {
        const double v = data[i];
        tail += v * v;
    }
    return ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7)) + tail;
}
static inline float rms(const std::vector<float> & values) {
    const double squares = sum_squares_8acc(values.data(), values.size());
    return static_cast<float>(std::sqrt(squares / values.size()));
}
#endif

// ============================================================================
// Round 8 Algorithmic Modules:
//   1. FrSpecShortlist (FR-Spec vocabulary shortlisting for draft lm_head)
//   2. eagle_residual_step & TokenTreeVerifier (EAGLE chained residual + 12-node tree)
//   3. AdaptiveChunker (entropy/boundary adaptive chunking)
//   4. MultiSlotCoarseReadout (multi-slot P-query coarse attention readout)
//   5. HybridRecallScorer (BM25 + Char-3gram + Dense RRF + Khuller-Moss-Naor)
// ============================================================================

static inline float photon_silu(float x) {
    return x >= 0.0f ? x / (1.0f + std::exp(-x))
                     : (x * std::exp(x)) / (1.0f + std::exp(x));
}

static inline float dot_8acc(const float * a, const float * b, size_t n) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
    const size_t limit = n & ~size_t(7);
    size_t i = 0;
    for (; i < limit; i += 8) {
        s0 += a[i + 0] * b[i + 0];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
        s4 += a[i + 4] * b[i + 4];
        s5 += a[i + 5] * b[i + 5];
        s6 += a[i + 6] * b[i + 6];
        s7 += a[i + 7] * b[i + 7];
    }
    float tail = 0.0f;
    for (; i < n; ++i) {
        tail += a[i] * b[i];
    }
    return ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7)) + tail;
}

// 1. FR-Spec Vocabulary Shortlisting:
// Streams only the V_short (default 8192, typical 8192-16384) frequent rows of
// output.weight during speculative draft projection, cutting draft-head memory
// bandwidth by 91.8-95.9% on 152k-200k vocabularies while mapping indices back
// to full-vocab token IDs for exact lossless target verification.
class FrSpecShortlist {
public:
    static constexpr int kDefaultShortlistSize = 8192;
    static constexpr int kRecommendedMaxShortlistSize = 16384;

    void build_from_frequencies(const std::vector<double> & token_freqs,
                                int shortlist_size = kDefaultShortlistSize) {
        require(!token_freqs.empty(), "FR-Spec token frequency table is empty");
        const int full_v = static_cast<int>(token_freqs.size());
        const int v_short = std::clamp(shortlist_size, 1, full_v);
        std::vector<int> order(static_cast<size_t>(full_v));
        std::iota(order.begin(), order.end(), 0);
        std::partial_sort(order.begin(), order.begin() + v_short, order.end(),
            [&](int a, int b) {
                if (token_freqs[static_cast<size_t>(a)] != token_freqs[static_cast<size_t>(b)]) {
                    return token_freqs[static_cast<size_t>(a)] > token_freqs[static_cast<size_t>(b)];
                }
                return a < b;
            });
        std::vector<llama_token> ids;
        ids.reserve(static_cast<size_t>(v_short));
        for (int i = 0; i < v_short; ++i) {
            ids.push_back(static_cast<llama_token>(order[static_cast<size_t>(i)]));
        }
        build_from_token_ids(ids, full_v);
    }

    void build_from_token_ids(const std::vector<llama_token> & ids, int full_vocab) {
        require(full_vocab > 0 && !ids.empty() && static_cast<int>(ids.size()) <= full_vocab,
                "invalid FR-Spec shortlist specification");
        full_vocab_ = full_vocab;
        short_to_full_ = ids;
        full_to_short_.assign(static_cast<size_t>(full_vocab), -1);
        for (size_t i = 0; i < short_to_full_.size(); ++i) {
            const llama_token tok = short_to_full_[i];
            require(tok >= 0 && tok < full_vocab_, "FR-Spec shortlist token out of range");
            require(full_to_short_[static_cast<size_t>(tok)] < 0, "duplicate token in FR-Spec shortlist");
            full_to_short_[static_cast<size_t>(tok)] = static_cast<int32_t>(i);
        }
        short_weight_.clear();
        short_bias_.clear();
        width_ = 0;
    }

    void pack_weights(const float * full_weight, const float * full_bias, int hidden_width) {
        require(!short_to_full_.empty() && full_weight != nullptr && hidden_width > 0,
                "invalid FR-Spec weight packing inputs");
        width_ = hidden_width;
        const size_t v_short = short_to_full_.size();
        const size_t w = static_cast<size_t>(hidden_width);
        short_weight_.resize(v_short * w);
        for (size_t i = 0; i < v_short; ++i) {
            const size_t full_row = static_cast<size_t>(short_to_full_[i]);
            std::memcpy(short_weight_.data() + i * w,
                        full_weight + full_row * w,
                        w * sizeof(float));
        }
        short_bias_.clear();
        if (full_bias != nullptr) {
            short_bias_.resize(v_short);
            for (size_t i = 0; i < v_short; ++i) {
                short_bias_[i] = full_bias[static_cast<size_t>(short_to_full_[i])];
            }
        }
    }

    void set_packed_weights(std::vector<float> packed_weight,
                            std::vector<float> packed_bias,
                            int hidden_width) {
        require(!short_to_full_.empty() && hidden_width > 0 &&
                    packed_weight.size() == short_to_full_.size() * static_cast<size_t>(hidden_width),
                "FR-Spec packed weight shape mismatch");
        require(packed_bias.empty() || packed_bias.size() == short_to_full_.size(),
                "FR-Spec packed bias shape mismatch");
        width_ = hidden_width;
        short_weight_ = std::move(packed_weight);
        short_bias_ = std::move(packed_bias);
    }

    std::vector<std::vector<float>> project_shortlist(const float * hiddens, int count) const {
        require(ready() && hiddens != nullptr && count > 0, "FR-Spec shortlist not ready for projection");
        const size_t v_short = short_to_full_.size();
        const size_t w = static_cast<size_t>(width_);
        const bool has_bias = !short_bias_.empty();
        std::vector<std::vector<float>> logits(static_cast<size_t>(count), std::vector<float>(v_short));
        for (int b = 0; b < count; ++b) {
            const float * h = hiddens + static_cast<size_t>(b) * w;
            float * out = logits[static_cast<size_t>(b)].data();
            for (size_t r = 0; r < v_short; ++r) {
                const float * w_row = short_weight_.data() + r * w;
                out[r] = dot_8acc(w_row, h, w) + (has_bias ? short_bias_[r] : 0.0f);
            }
        }
        return logits;
    }

    std::vector<std::vector<float>> project_shortlist(const std::vector<float> & hiddens, int count) const {
        require(static_cast<size_t>(count) * static_cast<size_t>(width_) == hiddens.size(),
                "FR-Spec hidden batch size mismatch");
        return project_shortlist(hiddens.data(), count);
    }

    static std::vector<std::vector<float>> project_full_reference(const float * full_weight,
                                                                  const float * full_bias,
                                                                  const float * hiddens,
                                                                  int count,
                                                                  int hidden_width,
                                                                  int full_vocab) {
        require(full_weight != nullptr && hiddens != nullptr && count > 0 && hidden_width > 0 && full_vocab > 0,
                "invalid full reference projection inputs");
        const size_t w = static_cast<size_t>(hidden_width);
        const size_t v = static_cast<size_t>(full_vocab);
        std::vector<std::vector<float>> logits(static_cast<size_t>(count), std::vector<float>(v));
        for (int b = 0; b < count; ++b) {
            const float * h = hiddens + static_cast<size_t>(b) * w;
            float * out = logits[static_cast<size_t>(b)].data();
            for (size_t r = 0; r < v; ++r) {
                const float * w_row = full_weight + r * w;
                out[r] = dot_8acc(w_row, h, w) + (full_bias ? full_bias[r] : 0.0f);
            }
        }
        return logits;
    }

    llama_token to_full_token(int short_idx) const {
        require(short_idx >= 0 && static_cast<size_t>(short_idx) < short_to_full_.size(),
                "FR-Spec shortlist index out of range");
        return short_to_full_[static_cast<size_t>(short_idx)];
    }

    int to_short_index(llama_token full_tok) const {
        if (full_tok < 0 || static_cast<size_t>(full_tok) >= full_to_short_.size()) {
            return -1;
        }
        return full_to_short_[static_cast<size_t>(full_tok)];
    }

    llama_token greedy_token(const std::vector<float> & short_logits) const {
        require(short_logits.size() == short_to_full_.size(), "FR-Spec logit vector size mismatch");
        const auto best = std::max_element(short_logits.begin(), short_logits.end());
        require(std::isfinite(*best), "FR-Spec non-finite draft logit");
        return short_to_full_[static_cast<size_t>(best - short_logits.begin())];
    }

    // Expands a shortlisted draft probability vector to full-vocab support
    // (0.0 outside the shortlist) for exact lossless speculative verification.
    std::vector<double> expand_probs_to_full(const std::vector<double> & short_probs) const {
        require(short_probs.size() == short_to_full_.size(), "FR-Spec probability vector size mismatch");
        std::vector<double> full(static_cast<size_t>(full_vocab_), 0.0);
        for (size_t i = 0; i < short_to_full_.size(); ++i) {
            full[static_cast<size_t>(short_to_full_[i])] = short_probs[i];
        }
        return full;
    }

    bool ready() const { return !short_to_full_.empty() && width_ > 0 && !short_weight_.empty(); }
    int shortlist_size() const { return static_cast<int>(short_to_full_.size()); }
    int full_vocab_size() const { return full_vocab_; }
    int width() const { return width_; }
    const std::vector<llama_token> & ids() const { return short_to_full_; }
    double bandwidth_ratio() const {
        return full_vocab_ > 0 ? static_cast<double>(short_to_full_.size()) / static_cast<double>(full_vocab_) : 1.0;
    }
    double bandwidth_reduction_pct() const { return (1.0 - bandwidth_ratio()) * 100.0; }

private:
    int full_vocab_ = 0;
    int width_ = 0;
    std::vector<llama_token> short_to_full_;
    std::vector<int32_t> full_to_short_;
    std::vector<float> short_weight_;
    std::vector<float> short_bias_;
};

// 2a. EAGLE-style chained residual MTP draft step:
//     h_{t+k} = h_{t+k-1} + f_k(h_{t+k-1}, e(\hat{x}_{t+k-1}))
static inline std::vector<float> eagle_residual_step(const std::vector<float> & prev_hidden,
                                                     const std::vector<float> & prev_token_emb,
                                                     const std::vector<float> & mtp_down,
                                                     const std::vector<float> & mtp_up,
                                                     int rank,
                                                     int step_idx) {
    const size_t width = prev_hidden.size();
    require(width > 0 && prev_token_emb.size() == width && rank > 0 && step_idx >= 0,
            "invalid EAGLE residual step arguments");
    require(mtp_down.size() == static_cast<size_t>(rank) * (2 * width),
            "invalid EAGLE mtp_down shape");
    require(mtp_up.size() >= static_cast<size_t>(step_idx + 1) * width * static_cast<size_t>(rank),
            "invalid EAGLE mtp_up shape");
    const float hidden_rms = std::max(rms(prev_hidden), 1.0e-6f);
    const float emb_rms = std::max(rms(prev_token_emb), 1.0e-6f);
    std::vector<float> input(2 * width);
    const float inv_h = 1.0f / hidden_rms;
    const float inv_e = 1.0f / emb_rms;
    for (size_t i = 0; i < width; ++i) {
        input[i] = prev_hidden[i] * inv_h;
        input[width + i] = prev_token_emb[i] * inv_e;
    }
    std::vector<float> latent(static_cast<size_t>(rank));
    const size_t in_dim = 2 * width;
    for (int r = 0; r < rank; ++r) {
        const float v = dot_8acc(mtp_down.data() + static_cast<size_t>(r) * in_dim, input.data(), in_dim);
        latent[static_cast<size_t>(r)] = photon_silu(v);
    }
    std::vector<float> next_hidden(width);
    const size_t step_row_base = static_cast<size_t>(step_idx) * width;
    for (size_t d = 0; d < width; ++d) {
        const float * up_row = mtp_up.data() + (step_row_base + d) * static_cast<size_t>(rank);
        const float delta = hidden_rms * dot_8acc(up_row, latent.data(), static_cast<size_t>(rank));
        next_hidden[d] = prev_hidden[d] + delta;
    }
    return next_hidden;
}

// 2b. Compact Token-Tree Verifier (default 12-node candidate tree):
// Maintains topological parent pointers and uint32_t causal ancestor bitmasks
// and performs exact greedy or provably lossless multi-branch stochastic verification.
class TokenTreeVerifier {
public:
    static constexpr int kDefaultTreeNodes = 12;
    static constexpr int kMaxTreeNodes = 32;

    struct TreeNode {
        llama_token token = LLAMA_TOKEN_NULL;
        int parent = -1;
        int depth = 0;
        uint32_t ancestor_mask = 0;
        double draft_prob = 0.0;
    };

    struct TreeVerifyResult {
        std::vector<llama_token> accepted_tokens;
        std::vector<int> accepted_nodes;
        llama_token bonus_token = LLAMA_TOKEN_NULL;
        int last_accepted_node = 0;
    };

    void clear() { nodes_.clear(); }

    int add_root(llama_token root_token) {
        nodes_.clear();
        nodes_.push_back({root_token, -1, 0, uint32_t{1}, 1.0});
        return 0;
    }

    int add_child(int parent_idx, llama_token tok, double draft_prob = 0.0) {
        require(!nodes_.empty(), "TokenTreeVerifier has no root");
        require(static_cast<int>(nodes_.size()) < kMaxTreeNodes, "TokenTreeVerifier exceeds 32-node mask limit");
        require(parent_idx >= 0 && parent_idx < static_cast<int>(nodes_.size()),
                "TokenTreeVerifier invalid parent index");
        const int idx = static_cast<int>(nodes_.size());
        const auto & p = nodes_[static_cast<size_t>(parent_idx)];
        const uint32_t mask = p.ancestor_mask | (uint32_t{1} << idx);
        nodes_.push_back({tok, parent_idx, p.depth + 1, mask, draft_prob});
        return idx;
    }

    // Builds the canonical 12-node EAGLE candidate tree (depth 3, branching [3, 2/2/1, 2/1]):
    //   Root 0
    //   ├── 1 -> {4 -> {9, 10}, 5}
    //   ├── 2 -> {6 -> {11}, 7}
    //   └── 3 -> {8}
    void build_default_12_node_topology(llama_token root_token,
                                        const std::array<llama_token, 11> & draft_tokens,
                                        const std::array<double, 11> & draft_probs = {}) {
        static constexpr std::array<int, 11> kParents = {0, 0, 0, 1, 1, 2, 2, 3, 4, 4, 6};
        add_root(root_token);
        for (size_t i = 0; i < 11; ++i) {
            add_child(kParents[i], draft_tokens[i], draft_probs[i]);
        }
    }

    bool validate_topology() const {
        if (nodes_.empty() || static_cast<int>(nodes_.size()) > kMaxTreeNodes) return false;
        if (nodes_[0].parent != -1 || nodes_[0].depth != 0 || nodes_[0].ancestor_mask != uint32_t{1}) {
            return false;
        }
        for (size_t i = 1; i < nodes_.size(); ++i) {
            const int p = nodes_[i].parent;
            if (p < 0 || p >= static_cast<int>(i)) return false;
            if (nodes_[i].depth != nodes_[static_cast<size_t>(p)].depth + 1) return false;
            const uint32_t expected_mask = nodes_[static_cast<size_t>(p)].ancestor_mask | (uint32_t{1} << i);
            if (nodes_[i].ancestor_mask != expected_mask) return false;
        }
        return true;
    }

    TreeVerifyResult verify_greedy(const std::vector<std::vector<float>> & target_logits) const {
        require(validate_topology(), "invalid TokenTreeVerifier topology");
        require(target_logits.size() == nodes_.size(), "target logits count must match tree node count");
        TreeVerifyResult res;
        int cur = 0;
        while (true) {
            const auto & row = target_logits[static_cast<size_t>(cur)];
            require(!row.empty(), "empty target logit row");
            const auto best = std::max_element(row.begin(), row.end());
            require(std::isfinite(*best), "non-finite target logit in tree verification");
            const llama_token target_tok = static_cast<llama_token>(best - row.begin());

            int matched_child = -1;
            for (int i = cur + 1; i < static_cast<int>(nodes_.size()); ++i) {
                if (nodes_[static_cast<size_t>(i)].parent == cur &&
                    nodes_[static_cast<size_t>(i)].token == target_tok) {
                    matched_child = i;
                    break;
                }
            }
            if (matched_child >= 0) {
                res.accepted_nodes.push_back(matched_child);
                res.accepted_tokens.push_back(target_tok);
                cur = matched_child;
            } else {
                res.bonus_token = target_tok;
                res.last_accepted_node = cur;
                break;
            }
        }
        return res;
    }

    // Exact lossless multi-branch stochastic tree verification:
    // At node cur with distinct children C = {c_1..c_m} and draft probs q_{c},
    // accept child c with probability min(p(x_c), q_c); otherwise sample from
    // normalized residual max(0, p(x) - q_C(x)). Total marginal equals p(x) identically.
    TreeVerifyResult verify_stochastic(const std::vector<std::vector<float>> & target_logits,
                                       float temperature,
                                       float top_p,
                                       std::mt19937_64 & rng) const {
        require(validate_topology(), "invalid TokenTreeVerifier topology");
        require(target_logits.size() == nodes_.size(), "target logits count must match tree node count");
        require(temperature > 0.0f && top_p > 0.0f && top_p <= 1.0f, "invalid tree sampling parameters");

        const auto compute_probs = [&](const std::vector<float> & logits) {
            const float peak = *std::max_element(logits.begin(), logits.end());
            require(std::isfinite(peak), "non-finite target logit");
            const double inv_t = 1.0 / static_cast<double>(temperature);
            std::vector<double> p(logits.size(), 0.0);
            double sum = 0.0;
            for (size_t i = 0; i < logits.size(); ++i) {
                if (std::isfinite(logits[i])) {
                    const double w = std::exp((static_cast<double>(logits[i]) - peak) * inv_t);
                    p[i] = w;
                    sum += w;
                }
            }
            const double inv_sum = 1.0 / sum;
            for (double & v : p) v *= inv_sum;
            if (top_p < 1.0f) {
                std::vector<size_t> order(p.size());
                std::iota(order.begin(), order.end(), 0);
                std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return p[a] > p[b]; });
                double kept = 0.0;
                size_t cut = 0;
                for (; cut < order.size(); ++cut) {
                    kept += p[order[cut]];
                    if (kept >= static_cast<double>(top_p)) { ++cut; break; }
                }
                std::vector<double> filt(p.size(), 0.0);
                const double inv_k = 1.0 / kept;
                for (size_t i = 0; i < cut; ++i) filt[order[i]] = p[order[i]] * inv_k;
                p.swap(filt);
            }
            return p;
        };

        const auto sample_dist = [&](const std::vector<double> & dist) -> llama_token {
            const double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
            double cum = 0.0;
            llama_token fallback = 0;
            for (size_t i = 0; i < dist.size(); ++i) {
                if (dist[i] > 0.0) {
                    fallback = static_cast<llama_token>(i);
                    cum += dist[i];
                    if (u < cum) return fallback;
                }
            }
            return fallback;
        };

        TreeVerifyResult res;
        int cur = 0;
        while (true) {
            const auto p = compute_probs(target_logits[static_cast<size_t>(cur)]);
            std::vector<int> children;
            for (int i = cur + 1; i < static_cast<int>(nodes_.size()); ++i) {
                if (nodes_[static_cast<size_t>(i)].parent == cur) {
                    children.push_back(i);
                }
            }
            if (children.empty()) {
                res.bonus_token = sample_dist(p);
                res.last_accepted_node = cur;
                break;
            }
            // Deduplicate sibling token coverage and compute acceptance intervals
            std::vector<double> q_cov(p.size(), 0.0);
            std::vector<double> accept_mass(children.size(), 0.0);
            double total_accept = 0.0;
            for (size_t ci = 0; ci < children.size(); ++ci) {
                const auto & child = nodes_[static_cast<size_t>(children[ci])];
                const llama_token tok = child.token;
                if (tok < 0 || static_cast<size_t>(tok) >= p.size() || child.draft_prob <= 0.0) continue;
                const double avail = std::max(0.0, p[static_cast<size_t>(tok)] - q_cov[static_cast<size_t>(tok)]);
                const double m = std::min(avail, child.draft_prob);
                accept_mass[ci] = m;
                q_cov[static_cast<size_t>(tok)] += m;
                total_accept += m;
            }
            const double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
            int accepted_child = -1;
            if (u < total_accept) {
                double cum = 0.0;
                for (size_t ci = 0; ci < children.size(); ++ci) {
                    cum += accept_mass[ci];
                    if (u < cum) {
                        accepted_child = children[ci];
                        break;
                    }
                }
            }
            if (accepted_child >= 0) {
                res.accepted_nodes.push_back(accepted_child);
                res.accepted_tokens.push_back(nodes_[static_cast<size_t>(accepted_child)].token);
                cur = accepted_child;
            } else {
                std::vector<double> residual(p.size(), 0.0);
                double rsum = 0.0;
                for (size_t i = 0; i < p.size(); ++i) {
                    const double diff = p[i] - q_cov[i];
                    if (diff > 0.0) {
                        residual[i] = diff;
                        rsum += diff;
                    }
                }
                if (rsum > 0.0) {
                    const double inv_r = 1.0 / rsum;
                    for (double & v : residual) v *= inv_r;
                    res.bonus_token = sample_dist(residual);
                } else {
                    res.bonus_token = sample_dist(p);
                }
                res.last_accepted_node = cur;
                break;
            }
        }
        return res;
    }

    const std::vector<TreeNode> & nodes() const { return nodes_; }
    int size() const { return static_cast<int>(nodes_.size()); }

private:
    std::vector<TreeNode> nodes_;
};

// 3. Adaptive Entropy/Boundary Chunking Helper:
// Partitions a token sequence into variable-length chunks in [min_chunk, max_chunk],
// preferring local maxima of surprisal/cosine-shift or structural boundaries.
class AdaptiveChunker {
public:
    struct ChunkSpan {
        int start = 0;
        int end = 0;
        double boundary_score = 0.0;
    };

    static std::vector<double> compute_entropy_proxy(const std::vector<std::vector<float>> & embeddings,
                                                     const std::vector<bool> & structural_breaks = {}) {
        const size_t n = embeddings.size();
        std::vector<double> scores(n, 0.0);
        for (size_t i = 1; i < n; ++i) {
            const auto & prev = embeddings[i - 1];
            const auto & curr = embeddings[i];
            double cosine_shift = 0.0;
            if (prev.size() == curr.size() && !prev.empty()) {
                const double dot = static_cast<double>(dot_8acc(prev.data(), curr.data(), prev.size()));
                const double n1 = std::sqrt(sum_squares_8acc(prev.data(), prev.size()));
                const double n2 = std::sqrt(sum_squares_8acc(curr.data(), curr.size()));
                if (n1 > 1e-12 && n2 > 1e-12) {
                    const double cos_sim = std::clamp(dot / (n1 * n2), -1.0, 1.0);
                    cosine_shift = 0.5 * (1.0 - cos_sim);
                }
            }
            const double struct_bonus = (i < structural_breaks.size() && structural_breaks[i]) ? 0.65 : 0.0;
            scores[i] = cosine_shift + struct_bonus;
        }
        return scores;
    }

    static std::vector<ChunkSpan> partition(int total_tokens,
                                            const std::vector<double> & boundary_scores,
                                            int min_chunk,
                                            int max_chunk,
                                            double threshold = 0.5) {
        require(total_tokens >= 0 && min_chunk > 0 && max_chunk >= min_chunk,
                "invalid AdaptiveChunker parameters");
        std::vector<ChunkSpan> spans;
        int pos = 0;
        while (pos < total_tokens) {
            const int remaining = total_tokens - pos;
            if (remaining <= max_chunk) {
                spans.push_back({pos, total_tokens, 0.0});
                break;
            }
            const int lo = pos + min_chunk;
            const int hi = pos + max_chunk;
            int best_cut = hi;
            double best_score = -1.0;
            for (int cut = lo; cut <= hi; ++cut) {
                const double s = (cut < static_cast<int>(boundary_scores.size()))
                    ? boundary_scores[static_cast<size_t>(cut)] : 0.0;
                if (s >= threshold && s > best_score) {
                    best_score = s;
                    best_cut = cut;
                }
            }
            spans.push_back({pos, best_cut, best_score > 0.0 ? best_score : 0.0});
            pos = best_cut;
        }
        return spans;
    }
};

// 4. Multi-slot P-query Coarse Readout Helper:
// Projects M coarse chunk latents [M x d] into P prefix summary slots [P x d]
// via scaled dot-product cross-attention over P query vectors.
class MultiSlotCoarseReadout {
public:
    MultiSlotCoarseReadout(int num_queries, int width, float output_scale = 1.0f)
        : num_queries_(num_queries), width_(width), output_scale_(output_scale) {
        require(num_queries_ > 0 && width_ > 0 && output_scale_ > 0.0f,
                "invalid MultiSlotCoarseReadout parameters");
        queries_.resize(static_cast<size_t>(num_queries_) * static_cast<size_t>(width_));
        // Deterministic orthogonalized sinusoidal basis queries by default
        constexpr double pi = 3.14159265358979323846;
        for (int p = 0; p < num_queries_; ++p) {
            float * q = queries_.data() + static_cast<size_t>(p) * static_cast<size_t>(width_);
            for (int d = 0; d < width_; ++d) {
                const double angle = pi * (static_cast<double>(p) + 0.5) * (static_cast<double>(d) + 0.5) /
                                     static_cast<double>(width_);
                q[d] = static_cast<float>(std::cos(angle));
            }
            const double norm = std::sqrt(sum_squares_8acc(q, static_cast<size_t>(width_)) / width_);
            if (norm > 1e-6) {
                const float inv = static_cast<float>(1.0 / norm);
                for (int d = 0; d < width_; ++d) q[d] *= inv;
            }
        }
    }

    void set_queries(std::vector<float> flat_queries) {
        require(flat_queries.size() == static_cast<size_t>(num_queries_) * static_cast<size_t>(width_),
                "MultiSlotCoarseReadout query shape mismatch");
        queries_ = std::move(flat_queries);
    }

    std::vector<std::vector<float>> readout(const std::vector<std::vector<float>> & coarse_latents) const {
        require(!coarse_latents.empty(), "MultiSlotCoarseReadout requires at least one coarse latent");
        const size_t m = coarse_latents.size();
        const size_t w = static_cast<size_t>(width_);
        const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(width_));
        std::vector<std::vector<float>> out(static_cast<size_t>(num_queries_), std::vector<float>(w, 0.0f));
        std::vector<float> attn(m);
        for (int p = 0; p < num_queries_; ++p) {
            const float * q = queries_.data() + static_cast<size_t>(p) * w;
            float peak = -std::numeric_limits<float>::infinity();
            for (size_t i = 0; i < m; ++i) {
                require(coarse_latents[i].size() == w, "coarse latent width mismatch");
                const float logit = dot_8acc(q, coarse_latents[i].data(), w) * inv_sqrt_d;
                attn[i] = logit;
                peak = std::max(peak, logit);
            }
            float sum = 0.0f;
            for (size_t i = 0; i < m; ++i) {
                attn[i] = std::exp(attn[i] - peak);
                sum += attn[i];
            }
            const float inv_sum = 1.0f / std::max(sum, 1.0e-12f);
            float * dst = out[static_cast<size_t>(p)].data();
            for (size_t i = 0; i < m; ++i) {
                const float weight = attn[i] * inv_sum;
                const float * src = coarse_latents[i].data();
                for (size_t d = 0; d < w; ++d) {
                    dst[d] += weight * src[d];
                }
            }
            const float cur_rms = std::max(rms(out[static_cast<size_t>(p)]), 1.0e-6f);
            const float scale = output_scale_ / cur_rms;
            for (size_t d = 0; d < w; ++d) dst[d] *= scale;
        }
        return out;
    }

    int num_queries() const { return num_queries_; }
    int width() const { return width_; }

private:
    int num_queries_ = 0;
    int width_ = 0;
    float output_scale_ = 1.0f;
    std::vector<float> queries_;
};

// 5. Standalone Hybrid BM25 + Char-3gram + Dense RRF + Khuller-Moss-Naor Recall Helper:
// Mirrors PromptRecall's upgraded retrieval pipeline for modular composition & verification.
class HybridRecallScorer {
public:
    struct Candidate {
        int id = 0;
        int token_cost = 1;
        std::string text;
        std::vector<float> dense_embedding; // optional
    };

    struct ScoredCandidate {
        int id = 0;
        int token_cost = 1;
        double bm25 = 0.0;
        double char3 = 0.0;
        double dense = 0.0;
        double rrf = 0.0;
        double hybrid_utility = 0.0;
    };

    static std::vector<std::string> tokenize_words(std::string_view text) {
        std::vector<std::string> words;
        std::string cur;
        for (unsigned char c : text) {
            const bool is_word = c >= 128 || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                                 (c >= '0' && c <= '9');
            if (is_word) {
                cur += (c >= 'A' && c <= 'Z') ? char(c + ('a' - 'A')) : char(c);
            } else if (!cur.empty()) {
                if (cur.size() >= 3) words.push_back(std::move(cur));
                cur.clear();
            }
        }
        if (cur.size() >= 3) words.push_back(std::move(cur));
        return words;
    }

    static std::vector<uint32_t> extract_char3(std::string_view text) {
        std::string norm;
        norm.reserve(text.size());
        for (unsigned char c : text) {
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') continue;
            norm += (c >= 'A' && c <= 'Z') ? char(c + ('a' - 'A')) : char(c);
        }
        std::vector<uint32_t> grams;
        if (norm.size() < 3) return grams;
        grams.reserve(norm.size() - 2);
        for (size_t i = 0; i + 2 < norm.size(); ++i) {
            grams.push_back((static_cast<uint32_t>(static_cast<unsigned char>(norm[i])) << 16) |
                            (static_cast<uint32_t>(static_cast<unsigned char>(norm[i + 1])) << 8) |
                            static_cast<uint32_t>(static_cast<unsigned char>(norm[i + 2])));
        }
        std::sort(grams.begin(), grams.end());
        grams.erase(std::unique(grams.begin(), grams.end()), grams.end());
        return grams;
    }

    static double char3_sim(const std::vector<uint32_t> & a, const std::vector<uint32_t> & b) {
        if (a.empty() || b.empty()) return 0.0;
        size_t i = 0, j = 0, inter = 0;
        while (i < a.size() && j < b.size()) {
            if (a[i] == b[j]) { ++inter; ++i; ++j; }
            else if (a[i] < b[j]) ++i;
            else ++j;
        }
        if (inter == 0) return 0.0;
        const double jaccard = static_cast<double>(inter) / static_cast<double>(a.size() + b.size() - inter);
        const double cosine = static_cast<double>(inter) /
                              std::sqrt(static_cast<double>(a.size()) * static_cast<double>(b.size()));
        return 0.5 * (jaccard + cosine);
    }

    static std::vector<ScoredCandidate> score(std::string_view query_text,
                                              const std::vector<Candidate> & candidates,
                                              const std::vector<float> & query_dense = {}) {
        const size_t n = candidates.size();
        std::vector<ScoredCandidate> out(n);
        if (n == 0) return out;
        const auto q_words = tokenize_words(query_text);
        std::unordered_map<std::string, size_t> q_index;
        for (const auto & w : q_words) q_index.try_emplace(w, q_index.size());
        const size_t num_q = q_index.size();
        const auto q_grams = extract_char3(query_text);

        std::vector<std::vector<int>> tfs(n, std::vector<int>(num_q, 0));
        std::vector<int> dfs(num_q, 0);
        std::vector<int> doc_lens(n, 0);
        double total_dl = 0.0;
        for (size_t i = 0; i < n; ++i) {
            out[i].id = candidates[i].id;
            out[i].token_cost = std::max(1, candidates[i].token_cost);
            const auto words = tokenize_words(candidates[i].text);
            doc_lens[i] = std::max(1, static_cast<int>(words.size()));
            total_dl += static_cast<double>(doc_lens[i]);
            for (const auto & w : words) {
                const auto it = q_index.find(w);
                if (it != q_index.end()) {
                    if (tfs[i][it->second] == 0) ++dfs[it->second];
                    ++tfs[i][it->second];
                }
            }
            out[i].char3 = char3_sim(q_grams, extract_char3(candidates[i].text));
            if (!query_dense.empty() && candidates[i].dense_embedding.size() == query_dense.size()) {
                const double dot = static_cast<double>(
                    dot_8acc(query_dense.data(), candidates[i].dense_embedding.data(), query_dense.size()));
                const double n1 = std::sqrt(sum_squares_8acc(query_dense.data(), query_dense.size()));
                const double n2 = std::sqrt(sum_squares_8acc(candidates[i].dense_embedding.data(),
                                                             candidates[i].dense_embedding.size()));
                if (n1 > 1e-12 && n2 > 1e-12) {
                    out[i].dense = std::max(0.0, dot / (n1 * n2));
                }
            }
        }
        constexpr double k1 = 1.2;
        constexpr double b = 0.75;
        const double avgdl = std::max(1.0, total_dl / static_cast<double>(n));
        for (size_t i = 0; i < n; ++i) {
            double bm25 = 0.0;
            for (size_t t = 0; t < num_q; ++t) {
                if (tfs[i][t] <= 0) continue;
                const double idf = std::log(1.0 + (static_cast<double>(n) - dfs[t] + 0.5) / (dfs[t] + 0.5));
                bm25 += idf * (tfs[i][t] * (k1 + 1.0)) /
                        (tfs[i][t] + k1 * (1.0 - b + b * (static_cast<double>(doc_lens[i]) / avgdl)));
            }
            out[i].bm25 = bm25;
        }
        constexpr double k_rrf = 60.0;
        std::vector<size_t> order(n);
        const auto add_rrf = [&](const auto & fn) {
            std::iota(order.begin(), order.end(), 0);
            std::sort(order.begin(), order.end(), [&](size_t l, size_t r) { return fn(out[l]) > fn(out[r]); });
            for (size_t rank = 0; rank < n; ++rank) {
                if (fn(out[order[rank]]) <= 0.0) break;
                out[order[rank]].rrf += 1.0 / (k_rrf + static_cast<double>(rank + 1));
            }
        };
        add_rrf([](const ScoredCandidate & c) { return c.bm25; });
        add_rrf([](const ScoredCandidate & c) { return c.char3; });
        add_rrf([](const ScoredCandidate & c) { return c.dense; });
        for (auto & c : out) {
            c.hybrid_utility = 0.65 * c.bm25 + 3.0 * c.char3 + 2.0 * c.dense + 12.0 * c.rrf;
        }
        return out;
    }

    // Khuller-Moss-Naor budgeted selection: compares greedy-by-density vs best-single-item.
    static std::vector<int> select_kmn_budgeted(const std::vector<ScoredCandidate> & scored,
                                                int token_budget,
                                                int max_items = 3) {
        if (token_budget <= 0 || max_items <= 0 || scored.empty()) return {};
        // Pass A: greedy by utility / token_cost
        std::vector<int> greedy_ids;
        std::vector<bool> used(scored.size(), false);
        int rem = token_budget;
        double greedy_total = 0.0;
        for (int slot = 0; slot < max_items; ++slot) {
            size_t best_idx = scored.size();
            double best_density = 0.0;
            double best_val = 0.0;
            for (size_t i = 0; i < scored.size(); ++i) {
                if (used[i] || scored[i].token_cost > rem || scored[i].hybrid_utility <= 0.0) continue;
                const double dens = scored[i].hybrid_utility / static_cast<double>(scored[i].token_cost);
                if (dens > best_density + 1e-12 ||
                    (std::abs(dens - best_density) <= 1e-12 && scored[i].hybrid_utility > best_val)) {
                    best_density = dens;
                    best_val = scored[i].hybrid_utility;
                    best_idx = i;
                }
            }
            if (best_idx == scored.size()) break;
            used[best_idx] = true;
            rem -= scored[best_idx].token_cost;
            greedy_total += best_val;
            greedy_ids.push_back(scored[best_idx].id);
        }
        // Pass B: best single feasible item
        size_t best_single = scored.size();
        double best_single_val = 0.0;
        for (size_t i = 0; i < scored.size(); ++i) {
            if (scored[i].token_cost <= token_budget && scored[i].hybrid_utility > best_single_val) {
                best_single_val = scored[i].hybrid_utility;
                best_single = i;
            }
        }
        if (best_single != scored.size() && best_single_val > greedy_total + 1e-12) {
            return {scored[best_single].id};
        }
        return greedy_ids;
    }
};

#ifndef PHOTON_HIERGEN_ALGO_ONLY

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

    // Opt-in EAGLE-style chained residual draft step:
    //   h_{t+k} = h_{t+k-1} + f_k(h_{t+k-1}, e(\hat{x}_{t+k-1}))
    std::vector<float> predict_mtp_eagle_step(const std::vector<float> & prev_hidden,
                                              const std::vector<float> & prev_token_emb,
                                              int step_idx) const {
        require(has_mtp() && step_idx >= 0 && step_idx < mtp_steps,
                "invalid EAGLE MTP step index");
        return eagle_residual_step(prev_hidden, prev_token_emb, mtp_down, mtp_up, mtp_rank, step_idx);
    }

    // Opt-in EAGLE-style multi-step chained draft rollout using a caller-supplied
    // token projection/sampling callback (compatible with FrSpecShortlist).
    std::pair<std::vector<std::vector<float>>, std::vector<llama_token>> predict_mtp_eagle_chain(
            const std::vector<float> & root_hidden,
            llama_token root_token,
            Weights & weights,
            int steps,
            const std::function<llama_token(const std::vector<float> &)> & draft_next_token) const {
        require(has_mtp() && steps > 0 && steps <= mtp_steps, "invalid EAGLE chain step count");
        std::vector<std::vector<float>> chain_hiddens;
        std::vector<llama_token> chain_tokens;
        chain_hiddens.reserve(static_cast<size_t>(steps));
        chain_tokens.reserve(static_cast<size_t>(steps));
        std::vector<float> cur_hidden = root_hidden;
        llama_token cur_tok = root_token;
        for (int s = 0; s < steps; ++s) {
            cur_hidden = predict_mtp_eagle_step(cur_hidden, weights.normalized_embedding(cur_tok), s);
            cur_tok = draft_next_token(cur_hidden);
            chain_hiddens.push_back(cur_hidden);
            chain_tokens.push_back(cur_tok);
        }
        return {std::move(chain_hiddens), std::move(chain_tokens)};
    }

    // Opt-in multi-slot P-query coarse readout over accumulated coarse chunk latents.
    std::vector<std::vector<float>> readout_coarse_multislot(
            const std::vector<std::vector<float>> & coarse_latents,
            int num_queries = 0) const {
        const int p = num_queries > 0 ? num_queries : prefix;
        MultiSlotCoarseReadout reader(p, width, scale > 0.0f ? scale : 1.0f);
        return reader.readout(coarse_latents);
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
                    bool fast_prefill = false) {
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
    const int bound = std::max(legacy_bound, chunk + rolling_tail + hierarchy.prefix +
                                          instruction_budget + 16 + 4 * hierarchy.retrieval_tokens);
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
            const auto prefix_latents = hierarchy.condition(coarse.hidden());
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
        latents.push_back(hierarchy.summarize(weights, prompt.data() + offset, count));
        offset += count;
        if (i + 1 == complete || latents.size() == prefill_batch) {
            coarse.prefill_latents(latents, i + 1 == complete);
            latents.clear();
        }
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
                coarse.step(hierarchy.summarize(weights, current.data(), consumed));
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
                coarse.step(hierarchy.summarize(weights, current.data(), consumed));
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

#endif // PHOTON_HIERGEN_ALGO_ONLY
