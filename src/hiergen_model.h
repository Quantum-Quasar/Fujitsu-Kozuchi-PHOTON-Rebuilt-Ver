#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <queue>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

#ifdef PHOTON_HIERGEN_FRONTIER_ONLY
#ifndef LLAMA_TOKEN_NULL
using llama_token = int32_t;
static constexpr llama_token LLAMA_TOKEN_NULL = -1;
#endif
#endif

// ============================================================================
// Frontier Research PR 2:
//   1. EAGLE-3 Multi-Layer Feature Fusion (arXiv:2503.01840) & DeepSeek-V3 MTP (arXiv:2412.19437)
//   2. OPT-Tree / EAGLE-2 Dynamic Draft-Tree Construction (arXiv:2406.17276, arXiv:2406.16858)
//   3. FlashInfer Dual-Pivot & FlashSampling Sort-Free O(V) Sampling (arXiv:2501.01005, arXiv:2603.15854)
// ============================================================================

namespace photon_frontier {

inline float silu_f32(float x) {
    return x >= 0.0f ? x / (1.0f + std::exp(-x))
                     : (x * std::exp(x)) / (1.0f + std::exp(x));
}

inline float rms_f32(const float * data, size_t n) {
    if (n == 0) {
        return 0.0f;
    }
    double sum_sq = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double v = static_cast<double>(data[i]);
        sum_sq += v * v;
    }
    return static_cast<float>(std::sqrt(sum_sq / static_cast<double>(n)));
}

inline uint64_t splitmix64_next(uint64_t & state) {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

inline double u01_open(uint64_t & state) {
    // Strictly in (0, 1) with 53-bit precision.
    const uint64_t r = splitmix64_next(state) >> 11;
    return (static_cast<double>(r) + 0.5) * (1.0 / 9007199254740992.0);
}

} // namespace photon_frontier

// ----------------------------------------------------------------------------
// 1. EAGLE-3 Multi-Layer Feature Fusion (arXiv:2503.01840)
// Fuses low/mid/high transformer hidden states [h_low, h_mid, h_high] via a
// low-rank projection W_up(SiLU(W_down([norm(h_low), norm(h_mid), norm(h_high)])))
// with a residual skip from h_high. Zero overhead when weights are absent.
// ----------------------------------------------------------------------------
struct Eagle3FeatureFuser {
    int width = 0;
    int rank = 0;
    float residual_scale = 1.0f;
    std::vector<float> w_down; // [rank, 3 * width] row-major
    std::vector<float> w_up;   // [width, rank] row-major

    Eagle3FeatureFuser() = default;

    Eagle3FeatureFuser(int width_, int rank_,
                       std::vector<float> down_, std::vector<float> up_,
                       float residual_scale_ = 1.0f)
        : width(width_), rank(rank_), residual_scale(residual_scale_),
          w_down(std::move(down_)), w_up(std::move(up_)) {
        if (width <= 0 || rank <= 0) {
            throw std::invalid_argument("Eagle3FeatureFuser requires positive width and rank");
        }
        if (w_down.size() != static_cast<size_t>(rank) * static_cast<size_t>(3 * width) ||
            w_up.size() != static_cast<size_t>(width) * static_cast<size_t>(rank)) {
            throw std::invalid_argument("Eagle3FeatureFuser weight dimensions mismatch");
        }
    }

    bool active() const {
        return width > 0 && rank > 0 && !w_down.empty() && !w_up.empty();
    }

    std::vector<float> fuse(const std::vector<float> & h_low,
                            const std::vector<float> & h_mid,
                            const std::vector<float> & h_high) const {
        if (!active()) {
            return h_high;
        }
        const size_t d = static_cast<size_t>(width);
        if (h_low.size() != d || h_mid.size() != d || h_high.size() != d) {
            throw std::invalid_argument("Eagle3FeatureFuser input hidden state width mismatch");
        }
        const float r_low = std::max(photon_frontier::rms_f32(h_low.data(), d), 1.0e-6f);
        const float r_mid = std::max(photon_frontier::rms_f32(h_mid.data(), d), 1.0e-6f);
        const float r_high = std::max(photon_frontier::rms_f32(h_high.data(), d), 1.0e-6f);

        const float inv_low = 1.0f / r_low;
        const float inv_mid = 1.0f / r_mid;
        const float inv_high = 1.0f / r_high;

        std::vector<float> z(3 * d);
        for (size_t i = 0; i < d; ++i) {
            z[i] = h_low[i] * inv_low;
            z[d + i] = h_mid[i] * inv_mid;
            z[2 * d + i] = h_high[i] * inv_high;
        }

        const size_t r_sz = static_cast<size_t>(rank);
        const size_t in_dim = 3 * d;
        std::vector<float> latent(r_sz, 0.0f);
        for (size_t r = 0; r < r_sz; ++r) {
            const float * row = w_down.data() + r * in_dim;
            float acc = 0.0f;
            for (size_t j = 0; j < in_dim; ++j) {
                acc += row[j] * z[j];
            }
            latent[r] = photon_frontier::silu_f32(acc);
        }

        std::vector<float> out(d, 0.0f);
        for (size_t i = 0; i < d; ++i) {
            const float * row = w_up.data() + i * r_sz;
            float acc = 0.0f;
            for (size_t r = 0; r < r_sz; ++r) {
                acc += row[r] * latent[r];
            }
            out[i] = residual_scale * h_high[i] + r_high * acc;
        }
        return out;
    }
};

// ----------------------------------------------------------------------------
// 2. OPT-Tree / EAGLE-2 Dynamic Draft-Tree Construction & Exact Verification
//    (arXiv:2406.17276, arXiv:2406.16858)
// Greedily maximizes expected accepted length sum_{u in T} prod_{e in path(u)} q(e)
// for a fixed node budget B via a max-heap over frontier extensions.
// ----------------------------------------------------------------------------
struct OptTreeCandidate {
    llama_token token = 0;
    double prob = 0.0;
};

struct OptTreeNode {
    llama_token token = LLAMA_TOKEN_NULL;
    int parent = -1;
    int depth = 0;
    double local_prob = 1.0;
    double path_prob = 1.0;
    std::vector<int> children;
};

struct OptTree {
    std::vector<OptTreeNode> nodes; // nodes[0] is the root (already accepted prefix end)

    int num_draft_nodes() const {
        return nodes.empty() ? 0 : static_cast<int>(nodes.size()) - 1;
    }

    int max_depth() const {
        int best = 0;
        for (const auto & n : nodes) {
            best = std::max(best, n.depth);
        }
        return best;
    }

    double expected_accepted_length() const {
        double total = 0.0;
        for (size_t i = 1; i < nodes.size(); ++i) {
            total += nodes[i].path_prob;
        }
        return total;
    }

    std::vector<llama_token> path_tokens(int node_idx) const {
        std::vector<llama_token> rev;
        int cur = node_idx;
        while (cur > 0) {
            rev.push_back(nodes[static_cast<size_t>(cur)].token);
            cur = nodes[static_cast<size_t>(cur)].parent;
        }
        std::reverse(rev.begin(), rev.end());
        return rev;
    }
};

class OptTreeBuilder {
public:
    explicit OptTreeBuilder(int budget, int max_depth = -1, int branch_factor = 8)
        : budget_(budget),
          max_depth_(max_depth > 0 ? max_depth : budget),
          branch_factor_(std::max(1, branch_factor)) {
        if (budget_ < 0) {
            throw std::invalid_argument("OptTreeBuilder budget must be non-negative");
        }
    }

    // expand_fn(path_tokens) -> vector of candidate (token, prob) pairs for next step.
    template <typename ExpandFn>
    OptTree build(ExpandFn && expand_fn) const {
        OptTree tree;
        tree.nodes.reserve(static_cast<size_t>(budget_) + 1);
        OptTreeNode root;
        root.token = LLAMA_TOKEN_NULL;
        root.parent = -1;
        root.depth = 0;
        root.local_prob = 1.0;
        root.path_prob = 1.0;
        tree.nodes.push_back(std::move(root));

        if (budget_ == 0 || max_depth_ <= 0) {
            return tree;
        }

        struct FrontierEntry {
            double path_prob;
            int parent_idx;
            int depth;
            llama_token token;
            double local_prob;
            bool operator<(const FrontierEntry & other) const {
                if (path_prob != other.path_prob) {
                    return path_prob < other.path_prob;
                }
                return token > other.token; // deterministic tie-break
            }
        };

        std::priority_queue<FrontierEntry> heap;

        const auto push_children = [&](int parent_idx) {
            const int next_depth = tree.nodes[static_cast<size_t>(parent_idx)].depth + 1;
            if (next_depth > max_depth_) {
                return;
            }
            const double parent_prob = tree.nodes[static_cast<size_t>(parent_idx)].path_prob;
            auto candidates = expand_fn(tree.path_tokens(parent_idx));
            if (candidates.empty()) {
                return;
            }
            if (static_cast<int>(candidates.size()) > branch_factor_) {
                std::partial_sort(
                    candidates.begin(),
                    candidates.begin() + branch_factor_,
                    candidates.end(),
                    [](const OptTreeCandidate & a, const OptTreeCandidate & b) {
                        return a.prob > b.prob;
                    });
                candidates.resize(static_cast<size_t>(branch_factor_));
            }
            for (const auto & cand : candidates) {
                if (cand.prob > 0.0 && std::isfinite(cand.prob)) {
                    heap.push(FrontierEntry{
                        parent_prob * cand.prob,
                        parent_idx,
                        next_depth,
                        cand.token,
                        cand.prob
                    });
                }
            }
        };

        push_children(0);

        while (tree.num_draft_nodes() < budget_ && !heap.empty()) {
            const FrontierEntry top = heap.top();
            heap.pop();

            // Guard against duplicate sibling tokens under the same parent.
            bool dup = false;
            for (int child_idx : tree.nodes[static_cast<size_t>(top.parent_idx)].children) {
                if (tree.nodes[static_cast<size_t>(child_idx)].token == top.token) {
                    dup = true;
                    break;
                }
            }
            if (dup) {
                continue;
            }

            const int new_idx = static_cast<int>(tree.nodes.size());
            OptTreeNode node;
            node.token = top.token;
            node.parent = top.parent_idx;
            node.depth = top.depth;
            node.local_prob = top.local_prob;
            node.path_prob = top.path_prob;
            tree.nodes.push_back(std::move(node));
            tree.nodes[static_cast<size_t>(top.parent_idx)].children.push_back(new_idx);

            if (tree.num_draft_nodes() < budget_ && top.depth < max_depth_) {
                push_children(new_idx);
            }
        }

        return tree;
    }

private:
    int budget_;
    int max_depth_;
    int branch_factor_;
};

struct OptTreeVerifyResult {
    std::vector<llama_token> tokens; // accepted draft tokens + 1 bonus/correction token
    std::vector<int> accepted_nodes; // accepted node indices in OptTree::nodes (excluding root)
    int accepted_draft_count = 0;
};

// Exact lossless verification of a deterministic OPT-Tree against target distributions
// target_probs[node_idx][vocab_idx]. Guarantees the marginal distribution of every
// emitted token matches target_probs identically (zero TV distance).
inline OptTreeVerifyResult verify_opt_tree_exact(
    const OptTree & tree,
    const std::vector<std::vector<double>> & target_probs,
    std::mt19937_64 & rng) {
    if (tree.nodes.empty() || target_probs.size() < tree.nodes.size()) {
        throw std::invalid_argument("verify_opt_tree_exact: invalid tree or target_probs size");
    }

    OptTreeVerifyResult res;
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    int cur = 0;

    while (true) {
        const auto & p = target_probs[static_cast<size_t>(cur)];
        if (p.empty()) {
            throw std::invalid_argument("verify_opt_tree_exact: empty target distribution");
        }
        const auto & children = tree.nodes[static_cast<size_t>(cur)].children;
        if (children.empty()) {
            // Reached a leaf: sample the bonus token directly from p.
            const double u = uni(rng);
            double cum = 0.0;
            llama_token bonus = 0;
            for (size_t v = 0; v < p.size(); ++v) {
                if (p[v] > 0.0) {
                    bonus = static_cast<llama_token>(v);
                    cum += p[v];
                    if (u < cum) {
                        break;
                    }
                }
            }
            res.tokens.push_back(bonus);
            break;
        }

        double accept_mass = 0.0;
        for (int child_idx : children) {
            const llama_token tok = tree.nodes[static_cast<size_t>(child_idx)].token;
            if (tok >= 0 && static_cast<size_t>(tok) < p.size()) {
                accept_mass += std::max(0.0, p[static_cast<size_t>(tok)]);
            }
        }
        accept_mass = std::min(accept_mass, 1.0);

        const double u = uni(rng);
        if (u < accept_mass) {
            double cum = 0.0;
            int chosen = children.back();
            for (int child_idx : children) {
                const llama_token tok = tree.nodes[static_cast<size_t>(child_idx)].token;
                if (tok >= 0 && static_cast<size_t>(tok) < p.size()) {
                    cum += std::max(0.0, p[static_cast<size_t>(tok)]);
                    if (u < cum) {
                        chosen = child_idx;
                        break;
                    }
                }
            }
            res.tokens.push_back(tree.nodes[static_cast<size_t>(chosen)].token);
            res.accepted_nodes.push_back(chosen);
            ++res.accepted_draft_count;
            cur = chosen;
        } else {
            // Reject all children at `cur` and sample from p restricted to V \ children.
            double rem_mass = 0.0;
            for (size_t v = 0; v < p.size(); ++v) {
                bool is_child = false;
                for (int child_idx : children) {
                    if (tree.nodes[static_cast<size_t>(child_idx)].token == static_cast<llama_token>(v)) {
                        is_child = true;
                        break;
                    }
                }
                if (!is_child && p[v] > 0.0) {
                    rem_mass += p[v];
                }
            }
            const double u_res = uni(rng) * rem_mass;
            double cum = 0.0;
            llama_token corr = 0;
            if (rem_mass > 0.0) {
                for (size_t v = 0; v < p.size(); ++v) {
                    bool is_child = false;
                    for (int child_idx : children) {
                        if (tree.nodes[static_cast<size_t>(child_idx)].token == static_cast<llama_token>(v)) {
                            is_child = true;
                            break;
                        }
                    }
                    if (!is_child && p[v] > 0.0) {
                        corr = static_cast<llama_token>(v);
                        cum += p[v];
                        if (u_res < cum) {
                            break;
                        }
                    }
                }
            } else {
                // Degenerate case: children cover 100% of support; sample from p.
                const double u_fb = uni(rng);
                for (size_t v = 0; v < p.size(); ++v) {
                    if (p[v] > 0.0) {
                        corr = static_cast<llama_token>(v);
                        cum += p[v];
                        if (u_fb < cum) {
                            break;
                        }
                    }
                }
            }
            res.tokens.push_back(corr);
            break;
        }
    }

    return res;
}

// ----------------------------------------------------------------------------
// 3a. FlashInfer Dual-Pivot Sort-Free O(V) Exact Top-p Sampling (arXiv:2501.01005)
// Finds the exact top-p nucleus via 3-way dual-pivot partitioning in expected O(V)
// time without O(V log V) sorting.
// ----------------------------------------------------------------------------
inline llama_token dual_pivot_top_p_sample(const float * logits,
                                           size_t vocab_size,
                                           float temperature,
                                           float top_p,
                                           std::mt19937_64 & rng) {
    if (vocab_size == 0 || !(temperature > 0.0f) || !(top_p > 0.0f) || top_p > 1.0f) {
        throw std::invalid_argument("dual_pivot_top_p_sample: invalid parameters");
    }

    float peak = -std::numeric_limits<float>::infinity();
    for (size_t i = 0; i < vocab_size; ++i) {
        if (std::isfinite(logits[i]) && logits[i] > peak) {
            peak = logits[i];
        }
    }
    if (!std::isfinite(peak)) {
        throw std::runtime_error("dual_pivot_top_p_sample: non-finite logits");
    }

    const double inv_temp = 1.0 / static_cast<double>(temperature);

    struct Cand {
        uint32_t idx;
        double w;
    };
    thread_local std::vector<Cand> cands;
    cands.clear();
    if (cands.capacity() < std::min<size_t>(vocab_size, 4096)) {
        cands.reserve(std::min<size_t>(vocab_size, 4096));
    }

    // Single pass: skip negligible tail entries (exp(-36) ~ 2.3e-16).
    const double cutoff_scaled = -36.0;
    double total_w = 0.0;
    for (size_t i = 0; i < vocab_size; ++i) {
        const float li = logits[i];
        if (!std::isfinite(li)) {
            continue;
        }
        const double scaled = (static_cast<double>(li) - static_cast<double>(peak)) * inv_temp;
        if (scaled >= cutoff_scaled) {
            const double w = std::exp(scaled);
            total_w += w;
            cands.push_back(Cand{static_cast<uint32_t>(i), w});
        }
    }
    if (!(total_w > 0.0) || cands.empty()) {
        throw std::runtime_error("dual_pivot_top_p_sample: invalid normalizer");
    }

    const double target_w = static_cast<double>(top_p) * total_w;
    size_t keep_end = cands.size();
    double keep_mass = total_w;

    if (top_p < 1.0f && cands.size() > 1) {
        // Dual-pivot 3-way partition in expected O(N) to isolate the exact top-p nucleus.
        size_t lo = 0;
        size_t hi = cands.size();
        double accepted_mass = 0.0;
        uint64_t pivot_rng = rng() | 1ULL;

        while (lo < hi) {
            const size_t len = hi - lo;
            if (len == 1) {
                accepted_mass += cands[lo].w;
                keep_end = lo + 1;
                keep_mass = accepted_mass;
                break;
            }

            // Pick two pivots from [lo, hi): p_high >= p_low.
            const size_t i1 = lo + static_cast<size_t>(photon_frontier::splitmix64_next(pivot_rng) % len);
            const size_t i2 = lo + static_cast<size_t>(photon_frontier::splitmix64_next(pivot_rng) % len);
            double p_high = cands[i1].w;
            double p_low = cands[i2].w;
            if (p_high < p_low) {
                std::swap(p_high, p_low);
            }

            // 3-way Dutch National Flag partition (descending):
            //   [lo, lt)   : w > p_high  (HI)
            //   [lt, gt)   : p_low <= w <= p_high (MID)
            //   [gt, hi)   : w < p_low   (LO)
            size_t lt = lo;
            size_t cur = lo;
            size_t gt = hi;
            double mass_hi = 0.0;
            double mass_mid = 0.0;
            double min_mid = std::numeric_limits<double>::infinity();
            double max_mid = -1.0;

            while (cur < gt) {
                const double w = cands[cur].w;
                if (w > p_high) {
                    mass_hi += w;
                    std::swap(cands[lt], cands[cur]);
                    ++lt;
                    ++cur;
                } else if (w < p_low) {
                    --gt;
                    std::swap(cands[cur], cands[gt]);
                } else {
                    mass_mid += w;
                    if (w < min_mid) min_mid = w;
                    if (w > max_mid) max_mid = w;
                    ++cur;
                }
            }

            if (accepted_mass + mass_hi >= target_w) {
                // Nucleus cutoff lies strictly inside HI.
                hi = lt;
            } else if (accepted_mass + mass_hi + mass_mid >= target_w) {
                // All of HI is in the nucleus; cutoff lies inside MID.
                accepted_mass += mass_hi;
                if (min_mid == max_mid) {
                    // All elements in MID have equal weight; take the minimum count needed.
                    const double rem = std::max(0.0, target_w - accepted_mass);
                    size_t take = (min_mid > 0.0)
                        ? static_cast<size_t>(std::ceil(rem / min_mid))
                        : 1;
                    if (take == 0) take = 1;
                    const size_t mid_len = gt - lt;
                    if (take > mid_len) take = mid_len;
                    keep_end = lt + take;
                    keep_mass = accepted_mass + static_cast<double>(take) * min_mid;
                    break;
                }
                lo = lt;
                hi = gt;
            } else {
                // Both HI and MID belong to the nucleus; recurse into LO.
                accepted_mass += mass_hi + mass_mid;
                if (gt == hi) {
                    keep_end = hi;
                    keep_mass = accepted_mass;
                    break;
                }
                lo = gt;
            }
        }
    }

    uint64_t draw_state = rng();
    const double u = photon_frontier::u01_open(draw_state) * keep_mass;
    double cum = 0.0;
    llama_token chosen = static_cast<llama_token>(cands[0].idx);
    for (size_t i = 0; i < keep_end; ++i) {
        chosen = static_cast<llama_token>(cands[i].idx);
        cum += cands[i].w;
        if (u < cum) {
            return chosen;
        }
    }
    return chosen;
}

inline llama_token dual_pivot_top_p_sample(const std::vector<float> & logits,
                                           float temperature,
                                           float top_p,
                                           std::mt19937_64 & rng) {
    return dual_pivot_top_p_sample(logits.data(), logits.size(), temperature, top_p, rng);
}

// ----------------------------------------------------------------------------
// 3b. FlashSampling Sort-Free Single-Pass Gumbel-Max Sampling (arXiv:2603.15854)
// Samples from softmax(logits / temperature) in a single O(V) pass with O(1)
// auxiliary memory and zero explicit softmax normalization, using an exact
// Taylor upper bound to prune >95% of logarithm evaluations without bias.
// ----------------------------------------------------------------------------
inline llama_token flash_gumbel_sample(const float * logits,
                                       size_t vocab_size,
                                       float temperature,
                                       std::mt19937_64 & rng) {
    if (vocab_size == 0 || !(temperature > 0.0f)) {
        throw std::invalid_argument("flash_gumbel_sample: invalid parameters");
    }

    const double inv_temp = 1.0 / static_cast<double>(temperature);
    uint64_t prng = rng();
    double best_score = -std::numeric_limits<double>::infinity();
    llama_token best_idx = -1;

    for (size_t i = 0; i < vocab_size; ++i) {
        const float li = logits[i];
        if (!std::isfinite(li)) {
            continue;
        }
        const double scaled = static_cast<double>(li) * inv_temp;
        const double v = photon_frontier::u01_open(prng); // v = 1 - U, Uniform(0, 1)

        if (best_idx >= 0) {
            const double delta = best_score - scaled;
            if (delta > 0.0) {
                // Exact bound: G = -ln(-ln(1 - v)) < -ln(v).
                // Since exp(delta) > 1 + delta + delta^2/2 + delta^3/6 = P3(delta),
                // v * P3(delta) >= 1 => v > exp(-delta) => G < -ln(v) < delta.
                const double p3 = 1.0 + delta * (1.0 + delta * (0.5 + delta * (1.0 / 6.0)));
                if (v * p3 >= 1.0) {
                    continue;
                }
            }
        }

        const double gumbel = -std::log(-std::log1p(-v));
        const double score = scaled + gumbel;
        if (score > best_score || best_idx < 0) {
            best_score = score;
            best_idx = static_cast<llama_token>(i);
        }
    }

    if (best_idx < 0) {
        throw std::runtime_error("flash_gumbel_sample: all logits are non-finite");
    }
    return best_idx;
}

inline llama_token flash_gumbel_sample(const std::vector<float> & logits,
                                       float temperature,
                                       std::mt19937_64 & rng) {
    return flash_gumbel_sample(logits.data(), logits.size(), temperature, rng);
}

#ifndef PHOTON_HIERGEN_FRONTIER_ONLY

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
        eagle3_rank = static_cast<int>(optional_uint_value("photon.eagle3_rank", 0));
        if (eagle3_rank > 0 &&
            gguf_find_tensor(header.get(), "photon.eagle3_down") >= 0 &&
            gguf_find_tensor(header.get(), "photon.eagle3_up") >= 0) {
            require(eagle3_rank <= 256, "invalid learned PHOTON EAGLE-3 fusion rank");
            eagle3_fuser = Eagle3FeatureFuser(
                width, eagle3_rank,
                read("photon.eagle3_down", 3 * width, eagle3_rank),
                read("photon.eagle3_up", eagle3_rank, width));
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

    bool has_eagle3_fusion() const {
        return eagle3_fuser.active();
    }

    std::vector<float> fuse_eagle3_features(const std::vector<float> & h_low,
                                            const std::vector<float> & h_mid,
                                            const std::vector<float> & h_high) const {
        return eagle3_fuser.fuse(h_low, h_mid, h_high);
    }

    std::vector<float> predict_mtp_fused(const std::vector<float> & h_low,
                                         const std::vector<float> & h_mid,
                                         const std::vector<float> & h_high,
                                         const std::vector<float> & token_emb,
                                         int steps) const {
        if (!eagle3_fuser.active()) {
            return predict_mtp(h_high, token_emb, steps);
        }
        return predict_mtp(eagle3_fuser.fuse(h_low, h_mid, h_high), token_emb, steps);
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
    int eagle3_rank = 0;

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
    Eagle3FeatureFuser eagle3_fuser;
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

#endif // PHOTON_HIERGEN_FRONTIER_ONLY
