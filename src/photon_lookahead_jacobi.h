#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <deque>
#include <limits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace photon {
namespace lookahead {

// =============================================================================
// Lookahead Decoding (Fu et al., ICML 2024: "Break the Sequential Dependency
// of LLM Inference Using Lookahead Decoding")
//
// Zero-draft-model, zero-extra-weight parallel decoding via 2D Jacobi fixed-
// point iteration + O(1) n-gram pool harvesting + lossless verification.
//
// Parameters:
//   N : n-gram length (e.g., 4 or 5). Lookahead window has (N - 1) rows.
//   W : lookahead window width (e.g., 5..15).
//   G : maximum number of candidate n-grams verified per step (e.g., 4..15).
//
// In each step, a single target forward pass evaluates:
//   1. Lookahead branch: (N - 1) * W tokens forming a 2D Jacobi trajectory.
//   2. Verification branch: up to G candidate (N-1)-token continuations
//      queried from the n-gram pool keyed by the current last accepted token.
//
// Exact greedy equivalence (and lossless stochastic verification) is
// mathematically guaranteed because every accepted token is verified against
// the exact target model logits at its true causal prefix.
// =============================================================================

struct LookaheadConfig {
    int n_gram = 5;           // N >= 2
    int window_size = 7;      // W >= 1
    int max_verify_grams = 7; // G >= 1
    int max_pool_per_key = 16;
};

struct LookaheadBatch {
    std::vector<int32_t> tokens;
    std::vector<int32_t> pos_ids;
    // Causal attention mask flattened as [num_tokens * num_tokens] (0/1).
    // Note: all tokens also attend to the already-committed KV prefix [0..base_pos-1].
    std::vector<uint8_t> attn_mask;
    int num_lookahead_tokens = 0;
    int num_verify_grams = 0;
    int verify_gram_len = 0; // N - 1
    std::vector<std::vector<int32_t>> candidate_grams; // each length N - 1
};

struct LookaheadStats {
    uint64_t total_steps = 0;
    uint64_t total_tokens_accepted = 0;
    uint64_t total_grams_harvested = 0;
    uint64_t total_grams_verified = 0;
    uint64_t total_verify_hits = 0;

    double mean_tokens_per_step() const {
        return total_steps == 0 ? 0.0
                                : static_cast<double>(total_tokens_accepted) /
                                      static_cast<double>(total_steps);
    }
};

// Compact per-key LRU n-gram pool keyed by first token id.
class LookaheadNgramPool {
public:
    LookaheadNgramPool(int n_gram, int max_per_key)
        : n_gram_(n_gram), max_per_key_(max_per_key) {}

    // Insert an N-gram [t_0, t_1, ..., t_{N-1}] keyed by t_0.
    // Stores the (N-1)-token continuation [t_1, ..., t_{N-1}].
    bool insert(const int32_t* gram) {
        if (n_gram_ < 2) return false;
        const int32_t key = gram[0];
        auto& bucket = pool_[key];
        const int cont_len = n_gram_ - 1;

        // Deduplicate & promote to MRU back.
        for (auto it = bucket.begin(); it != bucket.end(); ++it) {
            if (static_cast<int>(it->size()) == cont_len &&
                std::memcmp(it->data(), gram + 1, cont_len * sizeof(int32_t)) == 0) {
                auto entry = std::move(*it);
                bucket.erase(it);
                bucket.push_back(std::move(entry));
                return false;
            }
        }
        if (static_cast<int>(bucket.size()) >= max_per_key_) {
            bucket.pop_front();
        }
        bucket.emplace_back(gram + 1, gram + n_gram_);
        ++total_inserted_;
        return true;
    }

    // Retrieve up to max_grams most-recent (N-1)-token continuations for `key`.
    std::vector<std::vector<int32_t>> query(int32_t key, int max_grams) const {
        std::vector<std::vector<int32_t>> out;
        auto it = pool_.find(key);
        if (it == pool_.end() || max_grams <= 0) return out;
        const auto& bucket = it->second;
        int count = std::min<int>(static_cast<int>(bucket.size()), max_grams);
        out.reserve(count);
        for (int i = 0; i < count; ++i) {
            out.push_back(bucket[bucket.size() - 1 - i]);
        }
        return out;
    }

    // Seed pool with all contiguous N-grams from a prompt (prompt-lookup synergy).
    void seed_from_prompt(const std::vector<int32_t>& prompt) {
        if (static_cast<int>(prompt.size()) < n_gram_) return;
        for (size_t i = 0; i + static_cast<size_t>(n_gram_) <= prompt.size(); ++i) {
            insert(prompt.data() + i);
        }
    }

    size_t num_keys() const { return pool_.size(); }
    uint64_t total_inserted() const { return total_inserted_; }

private:
    int n_gram_;
    int max_per_key_;
    uint64_t total_inserted_ = 0;
    std::unordered_map<int32_t, std::deque<std::vector<int32_t>>> pool_;
};

// 2D Jacobi Lookahead Window + Fused Verification Batch Builder & Verifier.
class LookaheadDecoder {
public:
    explicit LookaheadDecoder(LookaheadConfig cfg)
        : cfg_(cfg), pool_(cfg.n_gram, cfg.max_pool_per_key) {
        // Window has (N - 1) rows, each of width W.
        const int rows = std::max(1, cfg_.n_gram - 1);
        window_.assign(rows, std::vector<int32_t>(cfg_.window_size, 0));
    }

    void reset(const std::vector<int32_t>& prompt, int32_t pad_token = 0) {
        pool_.seed_from_prompt(prompt);
        const int rows = std::max(1, cfg_.n_gram - 1);
        window_.assign(rows, std::vector<int32_t>(cfg_.window_size, pad_token));
        // Initialize window from trailing prompt tokens when available.
        if (!prompt.empty()) {
            for (int r = 0; r < rows; ++r) {
                for (int w = 0; w < cfg_.window_size; ++w) {
                    size_t idx = (prompt.size() - 1 + r + w) % prompt.size();
                    window_[r][w] = prompt[idx];
                }
            }
        }
        initialized_ = true;
    }

    // Build a single fused forward-pass batch containing:
    //   [0]              : current_token at pos = base_pos
    //   [1 .. L-1]       : lookahead 2D Jacobi window (rows 1..N-2, width W)
    //                      + row 0 columns 1..W-1
    //   [L .. L+G*(N-1)] : verification branch (G candidate continuations, each N-1)
    LookaheadBatch build_step_batch(int32_t current_token, int32_t base_pos) const {
        LookaheadBatch batch;
        const int N = cfg_.n_gram;
        const int W = cfg_.window_size;
        const int rows = std::max(1, N - 1);

        // Query up to G candidate (N-1)-grams starting from current_token.
        batch.candidate_grams = pool_.query(current_token, cfg_.max_verify_grams);
        batch.num_verify_grams = static_cast<int>(batch.candidate_grams.size());
        batch.verify_gram_len = std::max(0, N - 1);

        // Layout of lookahead branch:
        //   Token 0 is current_token at base_pos.
        //   Row 0 has W tokens at positions [base_pos, base_pos+1, ..., base_pos+W-1]
        //     (col 0 is current_token, cols 1..W-1 come from window_[0][1..W-1]).
        //   Row r (1 <= r < rows) has W tokens at positions [base_pos+r .. base_pos+r+W-1].
        const int la_count = rows * W;
        const int ver_count = batch.num_verify_grams * batch.verify_gram_len;
        const int total = la_count + ver_count;

        batch.num_lookahead_tokens = la_count;
        batch.tokens.resize(total);
        batch.pos_ids.resize(total);
        batch.attn_mask.assign(static_cast<size_t>(total) * total, 0);

        // Fill lookahead tokens and position IDs.
        for (int r = 0; r < rows; ++r) {
            for (int w = 0; w < W; ++w) {
                int idx = r * W + w;
                batch.tokens[idx] = (r == 0 && w == 0) ? current_token : window_[r][w];
                batch.pos_ids[idx] = base_pos + r + w;
            }
        }

        // Fill verification tokens: gram g, offset k (0 <= k < N-1) sits at pos = base_pos + 1 + k.
        for (int g = 0; g < batch.num_verify_grams; ++g) {
            for (int k = 0; k < batch.verify_gram_len; ++k) {
                int idx = la_count + g * batch.verify_gram_len + k;
                batch.tokens[idx] = batch.candidate_grams[g][k];
                batch.pos_ids[idx] = base_pos + 1 + k;
            }
        }

        // Build exact 2D causal mask:
        // 1) Lookahead token (r, w) attends to:
        //    - row 0 cols 0..w (same or earlier column in row 0)
        //    - earlier rows r' < r at the SAME column w (vertical Jacobi chain)
        //    - itself
        for (int r = 0; r < rows; ++r) {
            for (int w = 0; w < W; ++w) {
                int q = r * W + w;
                for (int w0 = 0; w0 <= w; ++w0) {
                    batch.attn_mask[static_cast<size_t>(q) * total + w0] = 1;
                }
                for (int rp = 0; rp <= r; ++rp) {
                    int k = rp * W + w;
                    batch.attn_mask[static_cast<size_t>(q) * total + k] = 1;
                }
            }
        }

        // 2) Verification token (g, k) attends to:
        //    - token 0 (current_token at base_pos)
        //    - tokens (g, 0..k) within its own candidate n-gram
        for (int g = 0; g < batch.num_verify_grams; ++g) {
            for (int k = 0; k < batch.verify_gram_len; ++k) {
                int q = la_count + g * batch.verify_gram_len + k;
                batch.attn_mask[static_cast<size_t>(q) * total + 0] = 1;
                for (int kp = 0; kp <= k; ++kp) {
                    int key = la_count + g * batch.verify_gram_len + kp;
                    batch.attn_mask[static_cast<size_t>(q) * total + key] = 1;
                }
            }
        }

        return batch;
    }

    // Given exact greedy target predictions `argmax_tokens` (length == batch.tokens.size())
    // where `argmax_tokens[i]` is argmax_v p_target(v | causal_prefix(i)):
    //   1. Harvest all new N-grams from the updated Jacobi window into the pool.
    //   2. Advance the 2D Jacobi window by one step.
    //   3. Losslessly verify all G candidate n-grams against target argmax and
    //      return the longest exact-match accepted token sequence (length >= 1,
    //      always starting with argmax_tokens[0], guaranteeing exact greedy equivalence!).
    std::vector<int32_t> step_greedy(
        const LookaheadBatch& batch,
        const std::vector<int32_t>& argmax_tokens) {
        const int N = cfg_.n_gram;
        const int W = cfg_.window_size;
        const int rows = std::max(1, N - 1);
        const int la_count = batch.num_lookahead_tokens;

        // 1. Harvest N-grams from vertical Jacobi columns:
        //    For each column w in [0..W-1], the N-gram is:
        //    [window_[0][w], window_[1][w], ..., window_[rows-1][w], argmax_tokens[(rows-1)*W + w]]
        std::vector<int32_t> gram(N);
        for (int w = 0; w < W; ++w) {
            for (int r = 0; r < rows; ++r) {
                gram[r] = batch.tokens[r * W + w];
            }
            gram[N - 1] = argmax_tokens[(rows - 1) * W + w];
            if (pool_.insert(gram.data())) {
                ++stats_.total_grams_harvested;
            }
        }

        // 2. Shift Jacobi window: new row r (0 <= r < rows-1) = old row r+1;
        //    new bottom row (rows-1) = argmax output of old bottom row.
        for (int r = 0; r < rows - 1; ++r) {
            for (int w = 0; w < W; ++w) {
                window_[r][w] = batch.tokens[(r + 1) * W + w];
            }
        }
        for (int w = 0; w < W; ++w) {
            window_[rows - 1][w] = argmax_tokens[(rows - 1) * W + w];
        }

        // 3. Lossless greedy verification:
        //    Token 0's prediction `first_tok = argmax_tokens[0]` is ALWAYS exact.
        const int32_t first_tok = argmax_tokens[0];
        std::vector<int32_t> best_accepted = {first_tok};

        stats_.total_grams_verified += static_cast<uint64_t>(batch.num_verify_grams);
        for (int g = 0; g < batch.num_verify_grams; ++g) {
            const auto& cand = batch.candidate_grams[g];
            if (cand.empty() || cand[0] != first_tok) {
                continue;
            }
            // cand[0] matched first_tok! Check subsequent tokens in cand:
            // At verify slot (g, k), target predicts the token AFTER cand[k].
            std::vector<int32_t> accepted;
            accepted.reserve(static_cast<size_t>(batch.verify_gram_len) + 1);
            accepted.push_back(first_tok);

            for (int k = 0; k < batch.verify_gram_len; ++k) {
                int slot = la_count + g * batch.verify_gram_len + k;
                int32_t target_next = argmax_tokens[slot];
                accepted.push_back(target_next);
                if (k + 1 < batch.verify_gram_len && target_next != cand[k + 1]) {
                    break;
                }
            }
            if (accepted.size() > best_accepted.size()) {
                best_accepted = std::move(accepted);
            }
        }

        if (best_accepted.size() > 1) {
            ++stats_.total_verify_hits;
        }
        ++stats_.total_steps;
        stats_.total_tokens_accepted += static_cast<uint64_t>(best_accepted.size());
        return best_accepted;
    }

    const LookaheadNgramPool& pool() const { return pool_; }
    LookaheadNgramPool& pool() { return pool_; }
    const LookaheadStats& stats() const { return stats_; }

private:
    LookaheadConfig cfg_;
    LookaheadNgramPool pool_;
    std::vector<std::vector<int32_t>> window_;
    LookaheadStats stats_;
    bool initialized_ = false;
};

} // namespace lookahead
} // namespace photon
