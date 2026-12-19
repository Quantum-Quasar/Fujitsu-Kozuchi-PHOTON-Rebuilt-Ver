#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#if defined(__AVX512F__)
#include <immintrin.h>
#endif

namespace photon {
namespace flashdecode_ring {

// =============================================================================
// FlashDecoding Split-K Parallel Attention + Ring Attention Online LSE Merge
// (Dao et al. 2023; Liu et al., ICLR 2024)
//
// Splits a long KV cache [0..L-1] into S independent shards. Each shard s
// computes its own local online-softmax triple (m_s, l_s, o_s) without
// inter-shard synchronization, and a final O(S * D) log-sum-exp reduction
// merges all shards with EXACT mathematical equivalence to full attention:
//   m   = max_s m_s
//   w_s = l_s * exp(m_s - m)
//   O   = (sum_s w_s * o_s) / (sum_s w_s)
// =============================================================================

struct ShardAttentionState {
    float m = -std::numeric_limits<float>::infinity(); // max logit in shard
    float l = 0.0f;                                    // sum exp(s_i - m)
    std::vector<float> o;                              // normalized local output [D]
};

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

inline ShardAttentionState compute_kv_shard(
    const float* q,
    const float* K_shard,
    const float* V_shard,
    int shard_len,
    int D,
    float inv_sqrt_d) {
    ShardAttentionState st;
    st.o.assign(D, 0.0f);
    if (shard_len <= 0) return st;

    float m = -std::numeric_limits<float>::infinity();
    float l = 0.0f;
    std::vector<float> acc(D, 0.0f);

    for (int t = 0; t < shard_len; ++t) {
        const float* kt = K_shard + static_cast<size_t>(t) * D;
        const float* vt = V_shard + static_cast<size_t>(t) * D;
        float score = dot_f32(q, kt, D) * inv_sqrt_d;

        if (score > m) {
            float rescale = (l > 0.0f) ? std::exp(m - score) : 0.0f;
            for (int d = 0; d < D; ++d) acc[d] = acc[d] * rescale + vt[d];
            l = l * rescale + 1.0f;
            m = score;
        } else {
            float w = std::exp(score - m);
            for (int d = 0; d < D; ++d) acc[d] += w * vt[d];
            l += w;
        }
    }
    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    for (int d = 0; d < D; ++d) st.o[d] = acc[d] * inv_l;
    st.m = m;
    st.l = l;
    return st;
}

// Exact Ring-Attention / FlashDecoding LSE merge across S shards
inline std::vector<float> merge_kv_shards(const std::vector<ShardAttentionState>& shards, int D) {
    float global_m = -std::numeric_limits<float>::infinity();
    for (const auto& s : shards) {
        if (s.l > 0.0f && s.m > global_m) global_m = s.m;
    }
    std::vector<float> out(D, 0.0f);
    double total_w = 0.0;
    for (const auto& s : shards) {
        if (s.l <= 0.0f) continue;
        double w = static_cast<double>(s.l) * std::exp(static_cast<double>(s.m - global_m));
        total_w += w;
        for (int d = 0; d < D; ++d) {
            out[d] += static_cast<float>(w * static_cast<double>(s.o[d]));
        }
    }
    if (total_w > 0.0) {
        float inv = static_cast<float>(1.0 / total_w);
        for (int d = 0; d < D; ++d) out[d] *= inv;
    }
    return out;
}

inline std::vector<float> flashdecoding_splitk_attention(
    const float* q, const float* K, const float* V, int L, int D, int num_splits) {
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(D));
    const int S = std::max(1, std::min(num_splits, L));
    const int base = L / S;
    const int rem = L % S;

    std::vector<ShardAttentionState> shards(S);
    int offset = 0;
    for (int s = 0; s < S; ++s) {
        int len = base + (s < rem ? 1 : 0);
        shards[s] = compute_kv_shard(
            q,
            K + static_cast<size_t>(offset) * D,
            V + static_cast<size_t>(offset) * D,
            len, D, inv_sqrt_d);
        offset += len;
    }
    return merge_kv_shards(shards, D);
}

} // namespace flashdecode_ring
} // namespace photon
