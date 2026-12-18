#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <queue>
#include <random>
#include <unordered_set>
#include <utility>
#include <vector>

#if defined(__AVX512F__)
#include <immintrin.h>
#endif

namespace photon {
namespace vamana_pkm {

// =============================================================================
// 1. Product-Key Memory (Lample et al., NeurIPS 2019)
//    Decomposes K = C * C keys into Cartesian sub-key spaces:
//      k_{i,j} = [k1_i ; k2_j],  q = [q1 ; q2]
//      <q, k_{i,j}> = <q1, k1_i> + <q2, k2_j>
//    Exact top-k MIPS over K = C^2 keys is found in O(C * d + k^2) = O(sqrt(K) * d)
//    by taking top-k from K1 and top-k from K2, then finding top-k over their
//    k x k Cartesian sum — mathematically 100% EXACT top-k!
//
// 2. DiskANN Vamana alpha-RNG Navigable Graph (Subramanya et al., NeurIPS 2019)
//    Single-layer navigable graph with GreedySearch + RobustPrune(alpha > 1)
//    for logarithmic-hop sub-linear ANN recall over coarse memory chunks.
// =============================================================================

inline float l2_sq_f32(const float* a, const float* b, int d) {
    int i = 0;
    float s = 0.0f;
#if defined(__AVX512F__)
    __m512 acc = _mm512_setzero_ps();
    for (; i + 16 <= d; i += 16) {
        __m512 diff = _mm512_sub_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i));
        acc = _mm512_fmadd_ps(diff, diff, acc);
    }
    s = _mm512_reduce_add_ps(acc);
#endif
    for (; i < d; ++i) {
        float diff = a[i] - b[i];
        s += diff * diff;
    }
    return s;
}

inline float dot_f32(const float* a, const float* b, int d) {
    int i = 0;
    float s = 0.0f;
#if defined(__AVX512F__)
    __m512 acc = _mm512_setzero_ps();
    for (; i + 16 <= d; i += 16) {
        acc = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), acc);
    }
    s = _mm512_reduce_add_ps(acc);
#endif
    for (; i < d; ++i) s += a[i] * b[i];
    return s;
}

// Exact O(sqrt(K) * d + k^2) Product-Key Memory Index
class ProductKeyIndex {
public:
    ProductKeyIndex(int num_subkeys_c, int half_dim)
        : C_(num_subkeys_c), d2_(half_dim),
          K1_(static_cast<size_t>(num_subkeys_c) * half_dim, 0.0f),
          K2_(static_cast<size_t>(num_subkeys_c) * half_dim, 0.0f) {}

    void set_subkeys(const std::vector<float>& K1, const std::vector<float>& K2) {
        K1_ = K1;
        K2_ = K2;
    }

    // Exact top-k inner-product search over all C*C Cartesian keys.
    // Returns pairs of (score, flat_key_id = i * C + j) sorted descending.
    std::vector<std::pair<float, int32_t>> search_exact_topk(const float* q, int k) const {
        const float* q1 = q;
        const float* q2 = q + d2_;
        const int kk = std::min(k, C_);

        std::vector<std::pair<float, int32_t>> s1(C_), s2(C_);
        for (int i = 0; i < C_; ++i) {
            s1[i] = {dot_f32(q1, K1_.data() + static_cast<size_t>(i) * d2_, d2_), i};
            s2[i] = {dot_f32(q2, K2_.data() + static_cast<size_t>(i) * d2_, d2_), i};
        }
        std::partial_sort(s1.begin(), s1.begin() + kk, s1.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        std::partial_sort(s2.begin(), s2.begin() + kk, s2.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });

        std::vector<std::pair<float, int32_t>> cands;
        cands.reserve(static_cast<size_t>(kk) * kk);
        for (int a = 0; a < kk; ++a) {
            for (int b = 0; b < kk; ++b) {
                cands.emplace_back(s1[a].first + s2[b].first, s1[a].second * C_ + s2[b].second);
            }
        }
        std::partial_sort(cands.begin(), cands.begin() + k, cands.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        cands.resize(k);
        return cands;
    }

    int C() const { return C_; }
    int half_dim() const { return d2_; }

private:
    int C_;
    int d2_;
    std::vector<float> K1_;
    std::vector<float> K2_;
};

// DiskANN Vamana alpha-RNG single-layer navigable graph index
class VamanaIndex {
public:
    VamanaIndex(int dim, int max_degree = 24, int build_L = 48, float alpha = 1.2f)
        : dim_(dim), R_(max_degree), L_build_(build_L), alpha_(alpha) {}

    void build(const float* data, int n, uint32_t seed = 42) {
        n_ = n;
        data_.assign(data, data + static_cast<size_t>(n) * dim_);
        adj_.assign(n, {});

        // 1. Find approximate medoid (point closest to centroid)
        std::vector<float> centroid(dim_, 0.0f);
        for (int i = 0; i < n; ++i) {
            const float* v = vec(i);
            for (int d = 0; d < dim_; ++d) centroid[d] += v[d];
        }
        for (int d = 0; d < dim_; ++d) centroid[d] /= std::max(1, n);
        float best_d = std::numeric_limits<float>::infinity();
        medoid_ = 0;
        for (int i = 0; i < n; ++i) {
            float d = l2_sq_f32(vec(i), centroid.data(), dim_);
            if (d < best_d) {
                best_d = d;
                medoid_ = i;
            }
        }

        // 2. Initialize random R-regular graph
        std::mt19937 rng(seed);
        std::uniform_int_distribution<int> ud(0, std::max(0, n - 1));
        for (int i = 0; i < n; ++i) {
            int deg = std::min(R_, n - 1);
            adj_[i].reserve(deg);
            while (static_cast<int>(adj_[i].size()) < deg) {
                int nb = ud(rng);
                if (nb != i && std::find(adj_[i].begin(), adj_[i].end(), nb) == adj_[i].end()) {
                    adj_[i].push_back(nb);
                }
            }
        }

        // 3. Two-pass Vamana construction (alpha=1.0 then alpha=alpha_)
        std::vector<int> perm(n);
        std::iota(perm.begin(), perm.end(), 0);
        for (float pass_alpha : {1.0f, alpha_}) {
            std::shuffle(perm.begin(), perm.end(), rng);
            for (int p : perm) {
                auto [topk, visited] = greedy_search(vec(p), 1, L_build_);
                (void)topk;
                robust_prune(p, visited, pass_alpha);
                for (int nb : adj_[p]) {
                    auto& nb_list = adj_[nb];
                    if (std::find(nb_list.begin(), nb_list.end(), p) == nb_list.end()) {
                        nb_list.push_back(p);
                        if (static_cast<int>(nb_list.size()) > R_) {
                            std::vector<std::pair<float, int>> cands;
                            cands.reserve(nb_list.size());
                            for (int x : nb_list) {
                                cands.emplace_back(l2_sq_f32(vec(nb), vec(x), dim_), x);
                            }
                            robust_prune(nb, cands, pass_alpha);
                        }
                    }
                }
            }
        }
    }

    // Greedy beam search returning top-k (dist_sq, node_id) and all visited candidates.
    std::pair<std::vector<std::pair<float, int>>, std::vector<std::pair<float, int>>>
    greedy_search(const float* query, int k, int L) const {
        L = std::max(L, k);
        std::vector<std::pair<float, int>> L_set;
        std::vector<std::pair<float, int>> visited;
        std::vector<uint8_t> expanded(n_, 0);
        std::vector<uint8_t> in_L(n_, 0);

        float d0 = l2_sq_f32(query, vec(medoid_), dim_);
        L_set.emplace_back(d0, medoid_);
        in_L[medoid_] = 1;

        while (true) {
            int best_idx = -1;
            for (size_t i = 0; i < L_set.size(); ++i) {
                if (!expanded[L_set[i].second]) {
                    best_idx = static_cast<int>(i);
                    break;
                }
            }
            if (best_idx < 0) break;

            int p = L_set[best_idx].second;
            float dp = L_set[best_idx].first;
            expanded[p] = 1;
            visited.emplace_back(dp, p);

            for (int nb : adj_[p]) {
                if (in_L[nb]) continue;
                in_L[nb] = 1;
                float dnb = l2_sq_f32(query, vec(nb), dim_);
                L_set.emplace_back(dnb, nb);
            }
            std::sort(L_set.begin(), L_set.end(),
                      [](const auto& a, const auto& b) { return a.first < b.first; });
            if (static_cast<int>(L_set.size()) > L) {
                L_set.resize(L);
            }
        }

        if (static_cast<int>(L_set.size()) > k) {
            L_set.resize(k);
        }
        return {L_set, visited};
    }

private:
    const float* vec(int idx) const {
        return data_.data() + static_cast<size_t>(idx) * dim_;
    }

    void robust_prune(int p, std::vector<std::pair<float, int>> cands, float alpha) {
        // Add existing neighbors
        for (int nb : adj_[p]) {
            cands.emplace_back(l2_sq_f32(vec(p), vec(nb), dim_), nb);
        }
        std::sort(cands.begin(), cands.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });

        std::vector<int> new_adj;
        new_adj.reserve(R_);
        const float alpha_sq = alpha * alpha;

        for (const auto& [dist_p_cand, cand] : cands) {
            if (cand == p) continue;
            if (std::find(new_adj.begin(), new_adj.end(), cand) != new_adj.end()) continue;
            bool occluded = false;
            for (int chosen : new_adj) {
                float dist_chosen_cand = l2_sq_f32(vec(chosen), vec(cand), dim_);
                if (alpha_sq * dist_chosen_cand <= dist_p_cand) {
                    occluded = true;
                    break;
                }
            }
            if (!occluded) {
                new_adj.push_back(cand);
                if (static_cast<int>(new_adj.size()) >= R_) break;
            }
        }
        adj_[p] = std::move(new_adj);
    }

    int dim_;
    int R_;
    int L_build_;
    float alpha_;
    int n_ = 0;
    int medoid_ = 0;
    std::vector<float> data_;
    std::vector<std::vector<int>> adj_;
};

} // namespace vamana_pkm
} // namespace photon
