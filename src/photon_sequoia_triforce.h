#pragma once

// Frontier Speculative Decoding for PHOTON:
// 1. Sequoia (Chen et al., NeurIPS 2024): Hardware-aware exact O(N^2 D) dynamic
//    programming optimal speculative tree topology + lossless sampling-without-
//    replacement tree verification.
// 2. TriForce (Sun et al., COLM 2024) & MagicDec (Chen et al., ICLR 2025):
//    3-level hierarchical sparse-KV self-speculative decoding (Level 0: suffix /
//    MTP micro-draft -> Level 1: PHOTON coarse-KV self-draft -> Level 2: full-KV
//    target verify) with exact lossless verification and context-length-adaptive
//    optimal draft stride L*(S).

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <queue>
#include <random>
#include <stdexcept>
#include <vector>

namespace photon_spec {

namespace detail {

inline double normalize_distribution(std::vector<double> & probs) {
    double sum = 0.0;
    for (double & v : probs) {
        if (!std::isfinite(v) || v < 0.0) {
            v = 0.0;
        }
        sum += v;
    }
    if (sum > 0.0) {
        const double inv = 1.0 / sum;
        for (double & v : probs) {
            v *= inv;
        }
    }
    return sum;
}

inline int32_t sample_categorical(const std::vector<double> & probs, std::mt19937_64 & rng) {
    const double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
    double cumulative = 0.0;
    int32_t fallback = 0;
    for (size_t i = 0; i < probs.size(); ++i) {
        if (probs[i] > 0.0) {
            fallback = static_cast<int32_t>(i);
            cumulative += probs[i];
            if (u < cumulative) {
                return fallback;
            }
        }
    }
    return fallback;
}

inline int32_t sample_scaled_categorical(const std::vector<double> & unnorm_probs,
                                         double total_mass,
                                         std::mt19937_64 & rng) {
    const double target = std::uniform_real_distribution<double>(0.0, 1.0)(rng) * total_mass;
    double cumulative = 0.0;
    int32_t fallback = 0;
    for (size_t i = 0; i < unnorm_probs.size(); ++i) {
        if (unnorm_probs[i] > 0.0) {
            fallback = static_cast<int32_t>(i);
            cumulative += unnorm_probs[i];
            if (target < cumulative) {
                return fallback;
            }
        }
    }
    return fallback;
}

inline int32_t sample_residual_distribution(const std::vector<double> & target,
                                            const std::vector<double> & draft,
                                            std::mt19937_64 & rng) {
    const size_t n = target.size();
    std::vector<double> residual(n, 0.0);
    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double diff = target[i] - draft[i];
        if (diff > 0.0) {
            residual[i] = diff;
            sum += diff;
        }
    }
    if (!(sum > 1.0e-15)) {
        return sample_categorical(target, rng);
    }
    return sample_scaled_categorical(residual, sum, rng);
}

}  // namespace detail

// ============================================================================
// 1. Sequoia Hardware-Aware Exact DP Tree Optimizer (Chen et al., NeurIPS 2024)
// ============================================================================
class SequoiaTreeOptimizer {
public:
    static constexpr int kMaxBudget = 64;
    static constexpr int kMaxDepth = 12;

    struct TreeTopology {
        int budget = 1;
        int max_depth = 0;
        int requested_depth = 0;
        double expected_tokens = 1.0;
        double verify_latency_ms = 1.0;
        double total_step_latency_ms = 1.0;
        double throughput_tps = 1.0;
        std::vector<int> parent;
        std::vector<int> depth;
        std::vector<int> sibling_rank;
        std::vector<uint64_t> ancestor_mask;

        double evaluate_expected_tokens(const std::vector<double> & p) const {
            const int n = static_cast<int>(parent.size());
            if (n <= 0) {
                return 0.0;
            }
            std::vector<double> val(static_cast<size_t>(n), 1.0);
            for (int u = n - 1; u > 0; --u) {
                const int par = parent[static_cast<size_t>(u)];
                const int rank = sibling_rank[static_cast<size_t>(u)];
                if (par >= 0 && par < u && rank >= 0 && rank < static_cast<int>(p.size())) {
                    val[static_cast<size_t>(par)] += p[static_cast<size_t>(rank)] * val[static_cast<size_t>(u)];
                }
            }
            return val[0];
        }
    };

    SequoiaTreeOptimizer(std::vector<double> positional_accept_probs,
                         int max_budget = kMaxBudget,
                         int max_depth = kMaxDepth)
        : max_budget_(std::clamp(max_budget, 1, kMaxBudget)),
          max_depth_(std::clamp(max_depth, 0, kMaxDepth)) {
        if (positional_accept_probs.empty()) {
            throw std::invalid_argument("positional_accept_probs must be non-empty");
        }
        p_.reserve(positional_accept_probs.size());
        for (double v : positional_accept_probs) {
            if (!std::isfinite(v) || v < 0.0 || v > 1.0) {
                throw std::invalid_argument("positional acceptance probabilities must lie in [0, 1]");
            }
            p_.push_back(v);
        }
        // Ensure p_1 >= p_2 >= ... >= p_k ordering required by positional acceptance.
        std::sort(p_.begin(), p_.end(), std::greater<double>());
        max_branching_ = std::min(static_cast<int>(p_.size()), std::max(1, max_budget_ - 1));
        solve_dp();
    }

    int max_budget() const { return max_budget_; }
    int max_depth() const { return max_depth_; }
    const std::vector<double> & positional_probs() const { return p_; }

    double expected_tokens(int budget, int depth) const {
        const int n = std::clamp(budget, 0, max_budget_);
        const int d = std::clamp(depth, 0, max_depth_);
        return f_at(n, d);
    }

    TreeTopology optimize_for_budget(int budget, int depth) const {
        const int n = std::clamp(budget, 1, max_budget_);
        const int d = std::clamp(depth, 0, max_depth_);
        return reconstruct_tree(n, d, 1.0, 0.0);
    }

    // Hardware-aware (N*, D*) selection maximizing f(N, D) / (t(N) + D_eff * t_draft).
    // latency_table[n] is the verification latency t(n) for tree size n (1 <= n <= N_lim).
    // latency_table must have size >= 2 (index 0 is ignored; index n is t(n)).
    TreeTopology optimize_hardware_aware(const std::vector<double> & latency_table,
                                         int depth_limit = kMaxDepth,
                                         double draft_step_latency_ms = 0.0) const {
        if (latency_table.size() < 2) {
            throw std::invalid_argument("latency_table must have at least 2 entries (index 1..N)");
        }
        const int n_lim = std::min(max_budget_, static_cast<int>(latency_table.size()) - 1);
        const int d_lim = std::clamp(depth_limit, 0, max_depth_);
        if (draft_step_latency_ms < 0.0 || !std::isfinite(draft_step_latency_ms)) {
            throw std::invalid_argument("draft_step_latency_ms must be finite and non-negative");
        }

        int best_n = 1;
        int best_d = 0;
        double best_score = -1.0;

        for (int n = 1; n <= n_lim; ++n) {
            const double t_n = latency_table[static_cast<size_t>(n)];
            if (!std::isfinite(t_n) || t_n <= 0.0) {
                throw std::invalid_argument("latency_table entries for n >= 1 must be positive and finite");
            }
            const int max_d_for_n = std::min(d_lim, n - 1);
            for (int d = 0; d <= max_d_for_n; ++d) {
                // Skip strictly redundant depths that do not improve f(n, d).
                if (d > 0 && f_at(n, d) <= f_at(n, d - 1) + 1.0e-12) {
                    continue;
                }
                const double total_lat = t_n + static_cast<double>(d) * draft_step_latency_ms;
                const double score = f_at(n, d) / total_lat;
                if (score > best_score + 1.0e-12) {
                    best_score = score;
                    best_n = n;
                    best_d = d;
                }
            }
        }
        return reconstruct_tree(best_n, best_d,
                                latency_table[static_cast<size_t>(best_n)],
                                draft_step_latency_ms);
    }

    static TreeTopology make_chain_topology(int budget, const std::vector<double> & p) {
        const int n = std::clamp(budget, 1, kMaxBudget);
        TreeTopology topo;
        topo.budget = n;
        topo.max_depth = n - 1;
        topo.requested_depth = n - 1;
        topo.parent.resize(static_cast<size_t>(n), -1);
        topo.depth.resize(static_cast<size_t>(n), 0);
        topo.sibling_rank.resize(static_cast<size_t>(n), 0);
        topo.ancestor_mask.resize(static_cast<size_t>(n), 0ULL);
        topo.ancestor_mask[0] = 1ULL;
        for (int u = 1; u < n; ++u) {
            topo.parent[static_cast<size_t>(u)] = u - 1;
            topo.depth[static_cast<size_t>(u)] = u;
            topo.sibling_rank[static_cast<size_t>(u)] = 0;
            topo.ancestor_mask[static_cast<size_t>(u)] =
                topo.ancestor_mask[static_cast<size_t>(u - 1)] | (1ULL << u);
        }
        topo.expected_tokens = topo.evaluate_expected_tokens(p);
        return topo;
    }

    static TreeTopology make_kary_tree_topology(int budget, int k, const std::vector<double> & p) {
        const int n = std::clamp(budget, 1, kMaxBudget);
        const int branch = std::max(1, k);
        TreeTopology topo;
        topo.budget = n;
        topo.parent.resize(static_cast<size_t>(n), -1);
        topo.depth.resize(static_cast<size_t>(n), 0);
        topo.sibling_rank.resize(static_cast<size_t>(n), 0);
        topo.ancestor_mask.resize(static_cast<size_t>(n), 0ULL);
        topo.ancestor_mask[0] = 1ULL;
        int max_d = 0;
        for (int u = 1; u < n; ++u) {
            const int par = (u - 1) / branch;
            const int rank = (u - 1) % branch;
            topo.parent[static_cast<size_t>(u)] = par;
            topo.depth[static_cast<size_t>(u)] = topo.depth[static_cast<size_t>(par)] + 1;
            topo.sibling_rank[static_cast<size_t>(u)] = rank;
            topo.ancestor_mask[static_cast<size_t>(u)] =
                topo.ancestor_mask[static_cast<size_t>(par)] | (1ULL << u);
            max_d = std::max(max_d, topo.depth[static_cast<size_t>(u)]);
        }
        topo.max_depth = max_d;
        topo.requested_depth = max_d;
        topo.expected_tokens = topo.evaluate_expected_tokens(p);
        return topo;
    }

    static TreeTopology make_binary_tree_topology(int budget, const std::vector<double> & p) {
        return make_kary_tree_topology(budget, 2, p);
    }

private:
    int max_budget_;
    int max_depth_;
    int max_branching_;
    std::vector<double> p_;
    std::vector<double> f_;
    std::vector<int> best_k_;
    std::vector<int> split_b_;

    size_t f_idx(int n, int d) const {
        return static_cast<size_t>(d) * static_cast<size_t>(max_budget_ + 1) + static_cast<size_t>(n);
    }

    double f_at(int n, int d) const {
        return f_[f_idx(n, d)];
    }

    size_t split_idx(int d, int i, int m) const {
        const size_t stride_m = static_cast<size_t>(max_budget_);
        const size_t stride_i = static_cast<size_t>(max_branching_ + 1) * stride_m;
        return static_cast<size_t>(d) * stride_i + static_cast<size_t>(i) * stride_m + static_cast<size_t>(m);
    }

    void solve_dp() {
        const size_t f_size = static_cast<size_t>(max_depth_ + 1) * static_cast<size_t>(max_budget_ + 1);
        f_.assign(f_size, 0.0);
        best_k_.assign(f_size, 0);

        const size_t split_size = static_cast<size_t>(max_depth_ + 1) *
                                  static_cast<size_t>(max_branching_ + 1) *
                                  static_cast<size_t>(max_budget_);
        split_b_.assign(split_size, 0);

        // Base case d = 0: only root fits (expected accepted tokens = 1 for n >= 1).
        for (int n = 1; n <= max_budget_; ++n) {
            f_[f_idx(n, 0)] = 1.0;
            best_k_[f_idx(n, 0)] = 0;
        }

        const double neg_inf = -std::numeric_limits<double>::infinity();
        std::vector<double> g_prev(static_cast<size_t>(max_budget_), 0.0);
        std::vector<double> g_curr(static_cast<size_t>(max_budget_), neg_inf);

        // Exact O(D * K * N^2) dynamic programming:
        // f(n, d) = 1 + max_{0 <= k <= min(K, n-1)} max_{b_1+...+b_k <= n-1, b_j >= 1} sum_{i=1}^k p_i f(b_i, d-1)
        for (int d = 1; d <= max_depth_; ++d) {
            f_[f_idx(0, d)] = 0.0;
            f_[f_idx(1, d)] = 1.0;
            best_k_[f_idx(1, d)] = 0;

            std::fill(g_prev.begin(), g_prev.end(), 0.0);

            // Track best_g[m] = max_{0 <= k <= K} g[k][m] and argmax k.
            std::vector<double> best_g(static_cast<size_t>(max_budget_), 0.0);
            std::vector<int> best_k_for_m(static_cast<size_t>(max_budget_), 0);

            for (int i = 1; i <= max_branching_; ++i) {
                std::fill(g_curr.begin(), g_curr.end(), neg_inf);
                const double p_i = p_[static_cast<size_t>(i - 1)];
                for (int m = i; m < max_budget_; ++m) {
                    double best_val = neg_inf;
                    int best_b = 1;
                    const int b_hi = m - (i - 1);
                    for (int b = 1; b <= b_hi; ++b) {
                        const double prev = g_prev[static_cast<size_t>(m - b)];
                        if (!std::isfinite(prev)) {
                            continue;
                        }
                        const double cand = prev + p_i * f_[f_idx(b, d - 1)];
                        if (cand > best_val + 1.0e-15) {
                            best_val = cand;
                            best_b = b;
                        }
                    }
                    g_curr[static_cast<size_t>(m)] = best_val;
                    split_b_[split_idx(d, i, m)] = best_b;
                    if (best_val > best_g[static_cast<size_t>(m)] + 1.0e-15) {
                        best_g[static_cast<size_t>(m)] = best_val;
                        best_k_for_m[static_cast<size_t>(m)] = i;
                    }
                }
                g_prev.swap(g_curr);
            }

            for (int n = 2; n <= max_budget_; ++n) {
                const int m = n - 1;
                f_[f_idx(n, d)] = 1.0 + best_g[static_cast<size_t>(m)];
                best_k_[f_idx(n, d)] = best_k_for_m[static_cast<size_t>(m)];
            }
        }
    }

    TreeTopology reconstruct_tree(int budget, int depth,
                                  double verify_latency_ms,
                                  double draft_step_latency_ms) const {
        TreeTopology topo;
        topo.requested_depth = depth;
        topo.parent.push_back(-1);
        topo.depth.push_back(0);
        topo.sibling_rank.push_back(0);
        topo.ancestor_mask.push_back(1ULL);

        struct PendingNode {
            int id;
            int sub_budget;
            int depth_rem;
        };
        std::queue<PendingNode> q;
        q.push({0, budget, depth});

        int actual_max_depth = 0;
        while (!q.empty()) {
            const PendingNode cur = q.front();
            q.pop();
            if (cur.depth_rem <= 0 || cur.sub_budget <= 1) {
                continue;
            }
            const int k = best_k_[f_idx(cur.sub_budget, cur.depth_rem)];
            if (k <= 0) {
                continue;
            }
            std::vector<int> child_budgets(static_cast<size_t>(k), 0);
            int rem = cur.sub_budget - 1;
            for (int i = k; i >= 1; --i) {
                const int b = split_b_[split_idx(cur.depth_rem, i, rem)];
                child_budgets[static_cast<size_t>(i - 1)] = b;
                rem -= b;
            }
            for (int r = 0; r < k; ++r) {
                const int child_id = static_cast<int>(topo.parent.size());
                const int child_depth = topo.depth[static_cast<size_t>(cur.id)] + 1;
                topo.parent.push_back(cur.id);
                topo.depth.push_back(child_depth);
                topo.sibling_rank.push_back(r);
                topo.ancestor_mask.push_back(
                    topo.ancestor_mask[static_cast<size_t>(cur.id)] | (1ULL << child_id));
                actual_max_depth = std::max(actual_max_depth, child_depth);
                q.push({child_id, child_budgets[static_cast<size_t>(r)], cur.depth_rem - 1});
            }
        }

        topo.budget = static_cast<int>(topo.parent.size());
        topo.max_depth = actual_max_depth;
        topo.expected_tokens = f_at(budget, depth);
        topo.verify_latency_ms = verify_latency_ms;
        topo.total_step_latency_ms = verify_latency_ms +
                                     static_cast<double>(actual_max_depth) * draft_step_latency_ms;
        topo.throughput_tps = topo.total_step_latency_ms > 0.0
                                  ? topo.expected_tokens / topo.total_step_latency_ms
                                  : 0.0;
        return topo;
    }
};

// ============================================================================
// 2. Sequoia Lossless Sampling-Without-Replacement Tree Verifier
// ============================================================================
class SequoiaWithoutReplacementVerifier {
public:
    struct SiblingVerifyResult {
        int accepted_child_index = -1;
        int32_t output_token = -1;
        int drafts_checked = 0;
    };

    struct TreeVerifyResult {
        std::vector<int32_t> accepted_tokens;
        std::vector<int> accepted_node_ids;
        int num_draft_accepted = 0;
    };

    // Draw up to k distinct tokens without replacement from draft_probs.
    static std::vector<int32_t> sample_children_without_replacement(
        const std::vector<double> & draft_probs,
        int k,
        std::mt19937_64 & rng) {
        std::vector<int32_t> sampled;
        if (k <= 0 || draft_probs.empty()) {
            return sampled;
        }
        std::vector<double> q = draft_probs;
        double remaining = detail::normalize_distribution(q);
        if (!(remaining > 0.0)) {
            return sampled;
        }
        remaining = 1.0;
        sampled.reserve(static_cast<size_t>(k));
        for (int i = 0; i < k; ++i) {
            if (!(remaining > 1.0e-15)) {
                break;
            }
            const int32_t tok = detail::sample_scaled_categorical(q, remaining, rng);
            sampled.push_back(tok);
            remaining -= q[static_cast<size_t>(tok)];
            q[static_cast<size_t>(tok)] = 0.0;
        }
        return sampled;
    }

    // Exact lossless without-replacement verification (Sequoia Algorithm 2).
    // Given draft_tokens = (x_1, ..., x_k) sampled sequentially without
    // replacement from draft_probs, the returned output_token has EXACT
    // marginal distribution equal to target_probs.
    static SiblingVerifyResult verify_siblings_without_replacement(
        const std::vector<double> & target_probs,
        const std::vector<double> & draft_probs,
        const std::vector<int32_t> & draft_tokens,
        std::mt19937_64 & rng) {
        if (target_probs.empty() || target_probs.size() != draft_probs.size()) {
            throw std::invalid_argument("target_probs and draft_probs must be non-empty and same size");
        }
        std::vector<double> p_cur = target_probs;
        std::vector<double> q_cur = draft_probs;
        detail::normalize_distribution(p_cur);
        detail::normalize_distribution(q_cur);

        double q_rem = 1.0;
        std::uniform_real_distribution<double> uniform01(0.0, 1.0);
        const size_t vocab = p_cur.size();
        std::vector<double> p_next(vocab, 0.0);

        int checked = 0;
        for (size_t i = 0; i < draft_tokens.size(); ++i) {
            const int32_t tok = draft_tokens[i];
            if (tok < 0 || static_cast<size_t>(tok) >= vocab) {
                throw std::invalid_argument("draft token out of vocabulary bounds");
            }
            if (!(q_rem > 1.0e-15)) {
                break;
            }
            ++checked;
            const double q_i_tok = q_cur[static_cast<size_t>(tok)] / q_rem;
            const double p_i_tok = p_cur[static_cast<size_t>(tok)];
            const double alpha = q_i_tok > 0.0 ? std::min(1.0, p_i_tok / q_i_tok) : 0.0;
            if (uniform01(rng) < alpha) {
                return {static_cast<int>(i), tok, checked};
            }

            // Update residual target distribution: p^(i+1) proportional to max(0, p^(i) - q^(i)).
            double residual_sum = 0.0;
            const double inv_q_rem = 1.0 / q_rem;
            for (size_t v = 0; v < vocab; ++v) {
                const double diff = p_cur[v] - q_cur[v] * inv_q_rem;
                if (diff > 0.0) {
                    p_next[v] = diff;
                    residual_sum += diff;
                } else {
                    p_next[v] = 0.0;
                }
            }
            if (residual_sum > 1.0e-15) {
                const double inv_res = 1.0 / residual_sum;
                for (size_t v = 0; v < vocab; ++v) {
                    p_cur[v] = p_next[v] * inv_res;
                }
            }

            // Remove rejected draft token from without-replacement proposal q^(i+1).
            q_rem -= q_cur[static_cast<size_t>(tok)];
            q_cur[static_cast<size_t>(tok)] = 0.0;
        }

        const int32_t bonus = detail::sample_categorical(p_cur, rng);
        return {-1, bonus, checked};
    }

    // Standard independent (with-replacement) multi-sample verification for A/B comparison.
    static SiblingVerifyResult verify_siblings_with_replacement(
        const std::vector<double> & target_probs,
        const std::vector<double> & draft_probs,
        const std::vector<int32_t> & draft_tokens,
        std::mt19937_64 & rng) {
        if (target_probs.empty() || target_probs.size() != draft_probs.size()) {
            throw std::invalid_argument("target_probs and draft_probs must be non-empty and same size");
        }
        std::vector<double> p_cur = target_probs;
        std::vector<double> q = draft_probs;
        detail::normalize_distribution(p_cur);
        detail::normalize_distribution(q);

        std::uniform_real_distribution<double> uniform01(0.0, 1.0);
        const size_t vocab = p_cur.size();
        std::vector<double> p_next(vocab, 0.0);

        int checked = 0;
        for (size_t i = 0; i < draft_tokens.size(); ++i) {
            const int32_t tok = draft_tokens[i];
            if (tok < 0 || static_cast<size_t>(tok) >= vocab) {
                throw std::invalid_argument("draft token out of vocabulary bounds");
            }
            ++checked;
            const double q_tok = q[static_cast<size_t>(tok)];
            const double p_tok = p_cur[static_cast<size_t>(tok)];
            const double alpha = q_tok > 0.0 ? std::min(1.0, p_tok / q_tok) : 0.0;
            if (uniform01(rng) < alpha) {
                return {static_cast<int>(i), tok, checked};
            }
            double residual_sum = 0.0;
            for (size_t v = 0; v < vocab; ++v) {
                const double diff = p_cur[v] - q[v];
                if (diff > 0.0) {
                    p_next[v] = diff;
                    residual_sum += diff;
                } else {
                    p_next[v] = 0.0;
                }
            }
            if (residual_sum > 1.0e-15) {
                const double inv_res = 1.0 / residual_sum;
                for (size_t v = 0; v < vocab; ++v) {
                    p_cur[v] = p_next[v] * inv_res;
                }
            }
        }

        const int32_t bonus = detail::sample_categorical(p_cur, rng);
        return {-1, bonus, checked};
    }

    static SiblingVerifyResult verify_siblings_greedy(
        const std::vector<float> & target_logits,
        const std::vector<int32_t> & draft_tokens) {
        if (target_logits.empty()) {
            throw std::invalid_argument("target_logits must be non-empty");
        }
        const auto best = std::max_element(target_logits.begin(), target_logits.end());
        const int32_t target_tok = static_cast<int32_t>(best - target_logits.begin());
        for (size_t i = 0; i < draft_tokens.size(); ++i) {
            if (draft_tokens[i] == target_tok) {
                return {static_cast<int>(i), target_tok, static_cast<int>(i + 1)};
            }
        }
        return {-1, target_tok, static_cast<int>(draft_tokens.size())};
    }

    // Full multi-level lossless without-replacement tree verification.
    static TreeVerifyResult verify_tree_without_replacement(
        const SequoiaTreeOptimizer::TreeTopology & topology,
        const std::vector<int32_t> & node_tokens,
        const std::vector<std::vector<double>> & target_probs_per_node,
        const std::vector<std::vector<double>> & draft_probs_per_node,
        std::mt19937_64 & rng) {
        const int n = static_cast<int>(topology.parent.size());
        if (n <= 0 ||
            static_cast<int>(node_tokens.size()) != n ||
            static_cast<int>(target_probs_per_node.size()) != n ||
            static_cast<int>(draft_probs_per_node.size()) != n) {
            throw std::invalid_argument("tree verification inputs must match topology size");
        }

        // Build adjacency list ordered by sibling_rank.
        std::vector<std::vector<int>> children(static_cast<size_t>(n));
        for (int u = 1; u < n; ++u) {
            const int par = topology.parent[static_cast<size_t>(u)];
            if (par >= 0 && par < n) {
                children[static_cast<size_t>(par)].push_back(u);
            }
        }
        for (auto & list : children) {
            std::sort(list.begin(), list.end(), [&](int a, int b) {
                return topology.sibling_rank[static_cast<size_t>(a)] <
                       topology.sibling_rank[static_cast<size_t>(b)];
            });
        }

        TreeVerifyResult result;
        result.accepted_node_ids.push_back(0);
        int cur = 0;
        while (true) {
            const auto & kids = children[static_cast<size_t>(cur)];
            if (kids.empty()) {
                std::vector<double> p = target_probs_per_node[static_cast<size_t>(cur)];
                detail::normalize_distribution(p);
                result.accepted_tokens.push_back(detail::sample_categorical(p, rng));
                break;
            }
            std::vector<int32_t> child_tokens;
            child_tokens.reserve(kids.size());
            for (int c : kids) {
                child_tokens.push_back(node_tokens[static_cast<size_t>(c)]);
            }
            const auto step = verify_siblings_without_replacement(
                target_probs_per_node[static_cast<size_t>(cur)],
                draft_probs_per_node[static_cast<size_t>(cur)],
                child_tokens,
                rng);
            result.accepted_tokens.push_back(step.output_token);
            if (step.accepted_child_index >= 0) {
                ++result.num_draft_accepted;
                cur = kids[static_cast<size_t>(step.accepted_child_index)];
                result.accepted_node_ids.push_back(cur);
            } else {
                break;
            }
        }
        return result;
    }
};

// ============================================================================
// 3. TriForce / MagicDec 3-Level Hierarchical Sparse-KV Self-Speculation
//    Level 0: Suffix / MTP micro-draft
//    Level 1: PHOTON coarse-KV self-draft (same weights, O(B_coarse) KV)
//    Level 2: Full-KV target verify (same weights, O(S) KV, parallel batch)
// ============================================================================
struct TriForceConfig {
    int coarse_kv_budget = 1024;
    int max_stride = 32;
    int max_micro_stride = 4;
    double alpha0 = 0.65;  // Level-0 -> Level-1 acceptance rate
    double alpha1 = 0.88;  // Level-1 -> Level-2 acceptance rate
    double ema_decay = 0.90;
    double micro_draft_ms = 0.08;
    double model_weight_read_ms = 6.0;
    double kv_read_ms_per_1k = 0.65;
    double compute_ms_per_token_per_1k = 0.008;
    double coarse_refresh_amortized_ms = 0.0;
};

class TriForceCoarseDraftController {
public:
    struct StridePlan {
        int context_length = 0;
        int optimal_micro_stride = 0;
        int optimal_stride = 0;
        double expected_accepted_l1 = 1.0;
        double amortized_l1_token_ms = 0.0;
        double full_verify_ms = 0.0;
        double ar_baseline_ms = 0.0;
        double cycle_ms = 0.0;
        double ar_tps = 0.0;
        double triforce_tps = 0.0;
        double speedup = 1.0;
    };

    struct LosslessChainResult {
        std::vector<int32_t> tokens;
        int num_accepted = 0;
    };

    explicit TriForceCoarseDraftController(TriForceConfig config = {}) : config_(config) {
        config_.coarse_kv_budget = std::max(1, config_.coarse_kv_budget);
        config_.max_stride = std::clamp(config_.max_stride, 0, 128);
        config_.max_micro_stride = std::clamp(config_.max_micro_stride, 0, 16);
        config_.alpha0 = std::clamp(config_.alpha0, 0.0, 1.0);
        config_.alpha1 = std::clamp(config_.alpha1, 0.0, 1.0);
        config_.ema_decay = std::clamp(config_.ema_decay, 0.0, 0.999);
    }

    const TriForceConfig & config() const { return config_; }

    static double expected_geometric_accepted(int stride, double alpha) {
        if (stride <= 0) {
            return 1.0;
        }
        const double a = std::clamp(alpha, 0.0, 1.0);
        if (a >= 1.0 - 1.0e-12) {
            return static_cast<double>(stride + 1);
        }
        return (1.0 - std::pow(a, static_cast<double>(stride + 1))) / (1.0 - a);
    }

    double level1_step_ms(int batch_tokens) const {
        const double b_k = static_cast<double>(config_.coarse_kv_budget) / 1000.0;
        return config_.model_weight_read_ms +
               config_.kv_read_ms_per_1k * b_k +
               config_.compute_ms_per_token_per_1k * static_cast<double>(std::max(1, batch_tokens)) * b_k;
    }

    double level2_verify_ms(int context_length, int batch_tokens) const {
        const double s_k = static_cast<double>(std::max(1, context_length)) / 1000.0;
        return config_.model_weight_read_ms +
               config_.kv_read_ms_per_1k * s_k +
               config_.compute_ms_per_token_per_1k * static_cast<double>(std::max(1, batch_tokens)) * s_k;
    }

    // Compute optimal Level-0 micro-stride gamma0* and Level-1 coarse-KV draft
    // stride L*(S) maximizing lossless tokens/sec at context length S.
    StridePlan optimize_stride(int context_length) const {
        const int s = std::max(1, context_length);
        const double ar_ms = level2_verify_ms(s, 1);
        const double ar_tps = ar_ms > 0.0 ? (1000.0 / ar_ms) : 0.0;

        // First find optimal Level-0 micro-stride gamma0* minimizing amortized Level-1 token latency.
        int best_gamma0 = 0;
        double best_t1_bar = level1_step_ms(1);
        for (int g0 = 1; g0 <= config_.max_micro_stride; ++g0) {
            const double e0 = expected_geometric_accepted(g0, config_.alpha0);
            const double cycle0_ms = static_cast<double>(g0) * config_.micro_draft_ms +
                                     level1_step_ms(g0 + 1);
            const double t1_bar = cycle0_ms / e0;
            if (t1_bar < best_t1_bar - 1.0e-12) {
                best_t1_bar = t1_bar;
                best_gamma0 = g0;
            }
        }

        // Baseline: L = 0 (direct full-KV autoregressive decoding).
        StridePlan best;
        best.context_length = s;
        best.optimal_micro_stride = best_gamma0;
        best.optimal_stride = 0;
        best.expected_accepted_l1 = 1.0;
        best.amortized_l1_token_ms = best_t1_bar;
        best.full_verify_ms = ar_ms;
        best.ar_baseline_ms = ar_ms;
        best.cycle_ms = ar_ms;
        best.ar_tps = ar_tps;
        best.triforce_tps = ar_tps;
        best.speedup = 1.0;

        for (int L = 1; L <= config_.max_stride; ++L) {
            const double e_acc = expected_geometric_accepted(L, config_.alpha1);
            const double v_ms = level2_verify_ms(s, L + 1);
            const double cyc_ms = static_cast<double>(L) * best_t1_bar +
                                  v_ms + config_.coarse_refresh_amortized_ms;
            if (!(cyc_ms > 0.0)) {
                continue;
            }
            const double tps = 1000.0 * e_acc / cyc_ms;
            if (tps > best.triforce_tps + 1.0e-12) {
                best.optimal_stride = L;
                best.expected_accepted_l1 = e_acc;
                best.full_verify_ms = v_ms;
                best.cycle_ms = cyc_ms;
                best.triforce_tps = tps;
                best.speedup = ar_tps > 0.0 ? (tps / ar_tps) : 1.0;
            }
        }
        return best;
    }

    void observe_level0(int drafted, int accepted) {
        if (drafted > 0) {
            const double rate = std::clamp(static_cast<double>(accepted) / static_cast<double>(drafted), 0.0, 1.0);
            config_.alpha0 = config_.ema_decay * config_.alpha0 + (1.0 - config_.ema_decay) * rate;
        }
    }

    void observe_level1(int drafted, int accepted) {
        if (drafted > 0) {
            const double rate = std::clamp(static_cast<double>(accepted) / static_cast<double>(drafted), 0.0, 1.0);
            config_.alpha1 = config_.ema_decay * config_.alpha1 + (1.0 - config_.ema_decay) * rate;
        }
    }

    // Exact lossless speculative chain verification (Leviathan et al. / Chen et al.).
    // target_probs must contain draft_tokens.size() + 1 distributions (last is bonus position).
    static LosslessChainResult verify_chain_lossless(
        const std::vector<int32_t> & draft_tokens,
        const std::vector<std::vector<double>> & draft_probs,
        const std::vector<std::vector<double>> & target_probs,
        std::mt19937_64 & rng) {
        const size_t L = draft_tokens.size();
        if (draft_probs.size() != L || target_probs.size() != L + 1) {
            throw std::invalid_argument("chain verification requires L draft_probs and L+1 target_probs");
        }
        std::uniform_real_distribution<double> uniform01(0.0, 1.0);
        LosslessChainResult out;
        out.tokens.reserve(L + 1);

        for (size_t j = 0; j < L; ++j) {
            std::vector<double> p = target_probs[j];
            std::vector<double> q = draft_probs[j];
            detail::normalize_distribution(p);
            detail::normalize_distribution(q);
            const int32_t tok = draft_tokens[j];
            if (tok < 0 || static_cast<size_t>(tok) >= p.size() || p.size() != q.size()) {
                throw std::invalid_argument("invalid token or distribution dimensions in chain verify");
            }
            const double q_tok = q[static_cast<size_t>(tok)];
            const double p_tok = p[static_cast<size_t>(tok)];
            if (q_tok > 0.0 && uniform01(rng) * q_tok <= p_tok) {
                out.tokens.push_back(tok);
                ++out.num_accepted;
            } else {
                out.tokens.push_back(detail::sample_residual_distribution(p, q, rng));
                return out;
            }
        }

        // All L drafted tokens accepted: draw exact bonus token from target_probs[L].
        std::vector<double> p_bonus = target_probs[L];
        detail::normalize_distribution(p_bonus);
        out.tokens.push_back(detail::sample_categorical(p_bonus, rng));
        return out;
    }

    // Exact 3-level hierarchical lossless step:
    // Level 0 micro-draft (q0) -> verified against Level 1 coarse-KV (q1) ->
    // verified against Level 2 full-KV target (p2).
    // Returns exact p2-distributed tokens.
    static LosslessChainResult verify_three_level_step(
        const std::vector<int32_t> & l0_draft_tokens,
        const std::vector<std::vector<double>> & l0_probs,
        const std::vector<std::vector<double>> & l1_coarse_probs,
        const std::vector<std::vector<double>> & l2_full_probs,
        std::mt19937_64 & rng) {
        // Step 1: Level 0 -> Level 1 lossless verification produces exact q1-distributed tokens.
        const auto l1_verified = verify_chain_lossless(l0_draft_tokens, l0_probs, l1_coarse_probs, rng);
        const size_t n1 = l1_verified.tokens.size();
        if (l2_full_probs.size() < n1 + 1 || l1_coarse_probs.size() < n1) {
            throw std::invalid_argument("insufficient Level-2 target distributions for Level-1 output");
        }
        std::vector<std::vector<double>> l1_slice(l1_coarse_probs.begin(),
                                                  l1_coarse_probs.begin() + static_cast<std::ptrdiff_t>(n1));
        std::vector<std::vector<double>> l2_slice(l2_full_probs.begin(),
                                                  l2_full_probs.begin() + static_cast<std::ptrdiff_t>(n1 + 1));
        // Step 2: Level 1 -> Level 2 lossless verification produces exact p2-distributed tokens.
        return verify_chain_lossless(l1_verified.tokens, l1_slice, l2_slice, rng);
    }

private:
    TriForceConfig config_;
};

// ============================================================================
// 4. Opt-In Configuration Struct for PHOTON hiergen_model.h Integration
// ============================================================================
struct SequoiaTriForceConfig {
    bool enabled = false;
    int tree_budget = 16;
    int tree_max_depth = 6;
    bool use_without_replacement_verify = true;
    std::vector<double> positional_accept_probs = {0.56, 0.14, 0.07, 0.04, 0.025, 0.015};
    std::vector<double> verify_latency_ms;
    double draft_step_latency_ms = 0.0;
    TriForceConfig triforce;
};

}  // namespace photon_spec
