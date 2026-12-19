#pragma once

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <utility>
#include <vector>

namespace photon {
namespace h2o_snapkv {

// =============================================================================
// H2O Heavy-Hitter Oracle (Zhang et al., NeurIPS 2023) +
// SnapKV 1D-Pooled Observation-Window Eviction (Li et al., NeurIPS 2024)
//
// Selects a compact KV budget B = B_sink + B_heavy + B_recent in O(L) time
// using std::nth_element (zero O(L log L) full sort!).
// Applying a 1D max/avg pooling kernel of width `pool_k` over the observation-
// window attention scores preserves coherent multi-token semantic spans rather
// than fragmented isolated tokens.
// =============================================================================

inline std::vector<int32_t> select_snapkv_h2o_indices(
    const float* attn_scores, // [L] cumulative or observation-window attention scores
    int32_t L,
    int32_t sink_len,
    int32_t heavy_budget,
    int32_t recent_len,
    int32_t pool_kernel = 5) {
    if (L <= sink_len + heavy_budget + recent_len) {
        std::vector<int32_t> all(L);
        std::iota(all.begin(), all.end(), 0);
        return all;
    }

    const int32_t mid_start = sink_len;
    const int32_t mid_end = L - recent_len;
    const int32_t mid_len = mid_end - mid_start;
    const int32_t half_k = std::max(0, pool_kernel / 2);

    // 1. 1D max-pooling over [mid_start .. mid_end - 1] (SnapKV cluster preservation)
    std::vector<std::pair<float, int32_t>> scored;
    scored.reserve(mid_len);
    for (int32_t i = mid_start; i < mid_end; ++i) {
        float best = attn_scores[i];
        int32_t lo = std::max(mid_start, i - half_k);
        int32_t hi = std::min(mid_end - 1, i + half_k);
        for (int32_t j = lo; j <= hi; ++j) {
            if (attn_scores[j] > best) best = attn_scores[j];
        }
        scored.emplace_back(best, i);
    }

    // 2. O(L) top-heavy_budget selection via std::nth_element
    const int32_t keep_h = std::min(heavy_budget, mid_len);
    std::nth_element(scored.begin(), scored.begin() + keep_h, scored.end(),
                     [](const auto& a, const auto& b) { return a.first > b.first; });
    scored.resize(keep_h);
    std::sort(scored.begin(), scored.end(),
              [](const auto& a, const auto& b) { return a.second < b.second; });

    // 3. Assemble sorted indices: [0..sink_len-1] + heavy + [mid_end..L-1]
    std::vector<int32_t> kept;
    kept.reserve(sink_len + keep_h + recent_len);
    for (int32_t i = 0; i < sink_len; ++i) kept.push_back(i);
    for (const auto& [sc, idx] : scored) {
        (void)sc;
        kept.push_back(idx);
    }
    for (int32_t i = mid_end; i < L; ++i) kept.push_back(i);
    return kept;
}

} // namespace h2o_snapkv
} // namespace photon
