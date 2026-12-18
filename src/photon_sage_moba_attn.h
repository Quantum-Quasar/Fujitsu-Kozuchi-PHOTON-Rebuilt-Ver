#pragma once

// Frontier Attention Algorithms for PHOTON:
// 1. SageAttention / SageAttention2 SmoothK + per-block INT8 QK^T (AVX-512 VNNI
//    _mm512_dpbusd_epi32 + portable scalar fallback) + single-pass online-softmax PV.
//    Mathematical invariance (Zhang et al., 2024/2025):
//      softmax(s * q^T (K - k_bar) + b) == softmax(s * q^T K + b)
//    because subtracting the channel-wise mean key k_bar shifts every logit by
//    the query-only constant -s * q^T k_bar, which cancels identically inside
//    softmax while crushing persistent channel-wise key outliers prior to INT8
//    quantization.
// 2. DeepSeek-NSA (Native Sparse Attention, 2025) & Moonshot-MoBA (Mixture of
//    Block Attention, 2025) three-branch hierarchical block-sparse attention:
//    mean-pooled coarse block gate -> top-k fine blocks + local sliding window,
//    with either NSA gated three-branch combination or MoBA unified sparse
//    online-softmax.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#endif

namespace photon_attn {

enum class AttentionMode {
    DefaultFP32 = 0,
    SmoothKInt8 = 1,
    NsaMoba = 2,
};

struct AttentionConfig {
    AttentionMode mode = AttentionMode::DefaultFP32;
    int kv_block_size = 64;
    bool smooth_k = true;
    int nsa_top_k_blocks = 4;
    int nsa_window_size = 128;
    int nsa_min_seq_len = 256;
    bool moba_unified_sparse = false;
    float gate_cmp = 0.25f;
    float gate_slc = 0.50f;
    float gate_win = 0.25f;
};

namespace detail {

inline int pad64(int dim) {
    return ((dim + 63) / 64) * 64;
}

inline int8_t quantize_sym_i8(float val, float inv_scale) {
    const float scaled = val * inv_scale;
    const int rounded = static_cast<int>(std::lrintf(scaled));
    if (rounded > 127) return 127;
    if (rounded < -127) return -127;
    return static_cast<int8_t>(rounded);
}

#if defined(__AVX512F__)
inline float hsum512_ps(__m512 v) {
    alignas(64) float tmp[16];
    _mm512_store_ps(tmp, v);
    return (tmp[0] + tmp[1] + tmp[2] + tmp[3]) + (tmp[4] + tmp[5] + tmp[6] + tmp[7]) +
           (tmp[8] + tmp[9] + tmp[10] + tmp[11]) + (tmp[12] + tmp[13] + tmp[14] + tmp[15]);
}

inline int32_t hsum512_epi32(__m512i v) {
    alignas(64) int32_t tmp[16];
    _mm512_store_si512(tmp, v);
    return (tmp[0] + tmp[1] + tmp[2] + tmp[3]) + (tmp[4] + tmp[5] + tmp[6] + tmp[7]) +
           (tmp[8] + tmp[9] + tmp[10] + tmp[11]) + (tmp[12] + tmp[13] + tmp[14] + tmp[15]);
}
#endif

inline float dot_fp32(const float * a, const float * b, int dim) {
#if defined(__AVX512F__)
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    int d = 0;
    for (; d + 32 <= dim; d += 32) {
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + d), _mm512_loadu_ps(b + d), acc0);
        acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + d + 16), _mm512_loadu_ps(b + d + 16), acc1);
    }
    acc0 = _mm512_add_ps(acc0, acc1);
    for (; d + 16 <= dim; d += 16) {
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + d), _mm512_loadu_ps(b + d), acc0);
    }
    float sum = hsum512_ps(acc0);
    for (; d < dim; ++d) {
        sum += a[d] * b[d];
    }
    return sum;
#else
    float sum = 0.0f;
    for (int d = 0; d < dim; ++d) {
        sum += a[d] * b[d];
    }
    return sum;
#endif
}

inline void scale_vec_fp32(float * out, int dim, float alpha) {
#if defined(__AVX512F__)
    const __m512 av = _mm512_set1_ps(alpha);
    int d = 0;
    for (; d + 16 <= dim; d += 16) {
        _mm512_storeu_ps(out + d, _mm512_mul_ps(_mm512_loadu_ps(out + d), av));
    }
    for (; d < dim; ++d) {
        out[d] *= alpha;
    }
#else
    for (int d = 0; d < dim; ++d) {
        out[d] *= alpha;
    }
#endif
}

inline void axpy_fp32(float * out, const float * v, int dim, float w) {
#if defined(__AVX512F__)
    const __m512 wv = _mm512_set1_ps(w);
    int d = 0;
    for (; d + 16 <= dim; d += 16) {
        const __m512 ov = _mm512_loadu_ps(out + d);
        const __m512 vv = _mm512_loadu_ps(v + d);
        _mm512_storeu_ps(out + d, _mm512_fmadd_ps(wv, vv, ov));
    }
    for (; d < dim; ++d) {
        out[d] += w * v[d];
    }
#else
    for (int d = 0; d < dim; ++d) {
        out[d] += w * v[d];
    }
#endif
}

// Compute dot(q_i8, k_i8) where q_u8[d] = uint8_t(int(q_i8[d]) + 128).
// Uses AVX-512 VNNI _mm512_dpbusd_epi32 (64 MACs / instruction) with exact
// unsigned-offset correction: dot(q_i8, k_i8) = dot(q_u8, k_i8) - 128 * sum(k_i8).
inline void score_range_i8(const uint8_t * q_u8,
                           const int8_t * k_base,
                           const int32_t * k_row_sum,
                           int count,
                           int d_pad,
                           float combined_scale,
                           const float * logit_bias,
                           float * scores_out) {
#if defined(__AVX512VNNI__) && defined(__AVX512F__) && defined(__AVX512BW__)
    int j = 0;
    for (; j + 4 <= count; j += 4) {
        const int8_t * k0 = k_base + static_cast<size_t>(j + 0) * d_pad;
        const int8_t * k1 = k_base + static_cast<size_t>(j + 1) * d_pad;
        const int8_t * k2 = k_base + static_cast<size_t>(j + 2) * d_pad;
        const int8_t * k3 = k_base + static_cast<size_t>(j + 3) * d_pad;
        __m512i acc0 = _mm512_setzero_si512();
        __m512i acc1 = _mm512_setzero_si512();
        __m512i acc2 = _mm512_setzero_si512();
        __m512i acc3 = _mm512_setzero_si512();
        for (int d = 0; d < d_pad; d += 64) {
            const __m512i qv = _mm512_loadu_si512(q_u8 + d);
            acc0 = _mm512_dpbusd_epi32(acc0, qv, _mm512_loadu_si512(k0 + d));
            acc1 = _mm512_dpbusd_epi32(acc1, qv, _mm512_loadu_si512(k1 + d));
            acc2 = _mm512_dpbusd_epi32(acc2, qv, _mm512_loadu_si512(k2 + d));
            acc3 = _mm512_dpbusd_epi32(acc3, qv, _mm512_loadu_si512(k3 + d));
        }
        const int32_t s0 = hsum512_epi32(acc0) - 128 * k_row_sum[j + 0];
        const int32_t s1 = hsum512_epi32(acc1) - 128 * k_row_sum[j + 1];
        const int32_t s2 = hsum512_epi32(acc2) - 128 * k_row_sum[j + 2];
        const int32_t s3 = hsum512_epi32(acc3) - 128 * k_row_sum[j + 3];
        if (logit_bias) {
            scores_out[j + 0] = static_cast<float>(s0) * combined_scale + logit_bias[j + 0];
            scores_out[j + 1] = static_cast<float>(s1) * combined_scale + logit_bias[j + 1];
            scores_out[j + 2] = static_cast<float>(s2) * combined_scale + logit_bias[j + 2];
            scores_out[j + 3] = static_cast<float>(s3) * combined_scale + logit_bias[j + 3];
        } else {
            scores_out[j + 0] = static_cast<float>(s0) * combined_scale;
            scores_out[j + 1] = static_cast<float>(s1) * combined_scale;
            scores_out[j + 2] = static_cast<float>(s2) * combined_scale;
            scores_out[j + 3] = static_cast<float>(s3) * combined_scale;
        }
    }
    for (; j < count; ++j) {
        const int8_t * kj = k_base + static_cast<size_t>(j) * d_pad;
        __m512i acc = _mm512_setzero_si512();
        for (int d = 0; d < d_pad; d += 64) {
            const __m512i qv = _mm512_loadu_si512(q_u8 + d);
            acc = _mm512_dpbusd_epi32(acc, qv, _mm512_loadu_si512(kj + d));
        }
        const int32_t s = hsum512_epi32(acc) - 128 * k_row_sum[j];
        scores_out[j] = static_cast<float>(s) * combined_scale + (logit_bias ? logit_bias[j] : 0.0f);
    }
#else
    for (int j = 0; j < count; ++j) {
        const int8_t * kj = k_base + static_cast<size_t>(j) * d_pad;
        int32_t acc = 0;
        for (int d = 0; d < d_pad; ++d) {
            acc += static_cast<int32_t>(q_u8[d]) * static_cast<int32_t>(kj[d]);
        }
        const int32_t s = acc - 128 * k_row_sum[j];
        scores_out[j] = static_cast<float>(s) * combined_scale + (logit_bias ? logit_bias[j] : 0.0f);
    }
#endif
}

inline float sigmoid_f(float x) {
    if (x >= 0.0f) {
        return 1.0f / (1.0f + std::exp(-x));
    }
    const float ex = std::exp(x);
    return ex / (1.0f + ex);
}

} // namespace detail

// ============================================================================
// 1. SageAttention / SageAttention2: SmoothK + Per-Block INT8 QK^T + Online Softmax
// ============================================================================
struct SmoothKInt8Attention {
    struct QuantizedKeyCache {
        int seq_len = 0;
        int head_dim = 0;
        int d_pad = 0;
        int block_size = 64;
        bool smoothed = true;
        std::vector<float> k_mean;
        std::vector<int8_t> k_q;
        std::vector<int32_t> k_row_sum;
        std::vector<float> block_scales;

        int num_blocks() const {
            return block_size > 0 ? (seq_len + block_size - 1) / block_size : 0;
        }
    };

    static constexpr bool has_avx512_vnni() {
#if defined(__AVX512VNNI__) && defined(__AVX512F__) && defined(__AVX512BW__)
        return true;
#else
        return false;
#endif
    }

    static QuantizedKeyCache quantize_keys(const float * K,
                                           int seq_len,
                                           int head_dim,
                                           int block_size = 64,
                                           bool smooth_k = true) {
        QuantizedKeyCache cache;
        if (!K || seq_len <= 0 || head_dim <= 0) {
            return cache;
        }
        cache.seq_len = seq_len;
        cache.head_dim = head_dim;
        cache.d_pad = detail::pad64(head_dim);
        cache.block_size = std::max(1, block_size);
        cache.smoothed = smooth_k;
        cache.k_mean.assign(static_cast<size_t>(head_dim), 0.0f);

        if (smooth_k) {
            for (int j = 0; j < seq_len; ++j) {
                const float * kj = K + static_cast<size_t>(j) * head_dim;
                for (int d = 0; d < head_dim; ++d) {
                    cache.k_mean[d] += kj[d];
                }
            }
            const float inv_l = 1.0f / static_cast<float>(seq_len);
            for (int d = 0; d < head_dim; ++d) {
                cache.k_mean[d] *= inv_l;
            }
        }

        const int n_blocks = cache.num_blocks();
        cache.k_q.assign(static_cast<size_t>(seq_len) * cache.d_pad, 0);
        cache.k_row_sum.assign(static_cast<size_t>(seq_len), 0);
        cache.block_scales.assign(static_cast<size_t>(n_blocks), 1.0f);

        for (int b = 0; b < n_blocks; ++b) {
            const int j0 = b * cache.block_size;
            const int j1 = std::min(seq_len, j0 + cache.block_size);
            float absmax = 0.0f;
            for (int j = j0; j < j1; ++j) {
                const float * kj = K + static_cast<size_t>(j) * head_dim;
                for (int d = 0; d < head_dim; ++d) {
                    const float val = smooth_k ? (kj[d] - cache.k_mean[d]) : kj[d];
                    const float av = std::fabs(val);
                    if (av > absmax) absmax = av;
                }
            }
            const float scale = absmax > 1.0e-12f ? (absmax / 127.0f) : 1.0f;
            const float inv_scale = absmax > 1.0e-12f ? (127.0f / absmax) : 0.0f;
            cache.block_scales[b] = scale;

            for (int j = j0; j < j1; ++j) {
                const float * kj = K + static_cast<size_t>(j) * head_dim;
                int8_t * dst = cache.k_q.data() + static_cast<size_t>(j) * cache.d_pad;
                int32_t row_sum = 0;
                for (int d = 0; d < head_dim; ++d) {
                    const float val = smooth_k ? (kj[d] - cache.k_mean[d]) : kj[d];
                    const int8_t qv = detail::quantize_sym_i8(val, inv_scale);
                    dst[d] = qv;
                    row_sum += static_cast<int32_t>(qv);
                }
                cache.k_row_sum[j] = row_sum;
            }
        }
        return cache;
    }

    static float quantize_query_u8(const float * q,
                                   int head_dim,
                                   int d_pad,
                                   std::vector<uint8_t> & q_u8_out) {
        q_u8_out.assign(static_cast<size_t>(d_pad), 128);
        float absmax = 0.0f;
        for (int d = 0; d < head_dim; ++d) {
            const float av = std::fabs(q[d]);
            if (av > absmax) absmax = av;
        }
        const float scale = absmax > 1.0e-12f ? (absmax / 127.0f) : 1.0f;
        const float inv_scale = absmax > 1.0e-12f ? (127.0f / absmax) : 0.0f;
        for (int d = 0; d < head_dim; ++d) {
            const int8_t qi = detail::quantize_sym_i8(q[d], inv_scale);
            q_u8_out[d] = static_cast<uint8_t>(static_cast<int>(qi) + 128);
        }
        return scale;
    }

    static void score_all_keys(const float * q,
                               const QuantizedKeyCache & cache,
                               float attn_scale,
                               float * scores_out,
                               const float * logit_bias = nullptr) {
        if (cache.seq_len <= 0 || cache.head_dim <= 0) return;
        std::vector<uint8_t> q_u8;
        const float q_scale = quantize_query_u8(q, cache.head_dim, cache.d_pad, q_u8);
        const int n_blocks = cache.num_blocks();
        for (int b = 0; b < n_blocks; ++b) {
            const int j0 = b * cache.block_size;
            const int j1 = std::min(cache.seq_len, j0 + cache.block_size);
            const float combined = q_scale * cache.block_scales[b] * attn_scale;
            detail::score_range_i8(
                q_u8.data(),
                cache.k_q.data() + static_cast<size_t>(j0) * cache.d_pad,
                cache.k_row_sum.data() + j0,
                j1 - j0,
                cache.d_pad,
                combined,
                logit_bias ? (logit_bias + j0) : nullptr,
                scores_out + j0);
        }
    }

    // Single-pass tiled online-softmax over a quantized key cache.
    static void attend_cached(const float * q,
                              const QuantizedKeyCache & cache,
                              const float * V,
                              int v_dim,
                              float attn_scale,
                              float * out,
                              const float * logit_bias = nullptr,
                              int v_stride = -1) {
        if (!out || v_dim <= 0) return;
        std::fill(out, out + v_dim, 0.0f);
        if (!q || !V || cache.seq_len <= 0 || cache.head_dim <= 0) return;
        if (v_stride < 0) v_stride = v_dim;

        std::vector<uint8_t> q_u8;
        const float q_scale = quantize_query_u8(q, cache.head_dim, cache.d_pad, q_u8);

        std::vector<float> blk_scores(static_cast<size_t>(cache.block_size));
        float m = -std::numeric_limits<float>::infinity();
        float l = 0.0f;
        const int n_blocks = cache.num_blocks();

        for (int b = 0; b < n_blocks; ++b) {
            const int j0 = b * cache.block_size;
            const int j1 = std::min(cache.seq_len, j0 + cache.block_size);
            const int blk_len = j1 - j0;
            const float combined = q_scale * cache.block_scales[b] * attn_scale;

            detail::score_range_i8(
                q_u8.data(),
                cache.k_q.data() + static_cast<size_t>(j0) * cache.d_pad,
                cache.k_row_sum.data() + j0,
                blk_len,
                cache.d_pad,
                combined,
                logit_bias ? (logit_bias + j0) : nullptr,
                blk_scores.data());

            float blk_max = -std::numeric_limits<float>::infinity();
            for (int i = 0; i < blk_len; ++i) {
                if (blk_scores[i] > blk_max) blk_max = blk_scores[i];
            }
            const float new_m = std::max(m, blk_max);
            if (l > 0.0f && new_m > m) {
                const float alpha = std::exp(m - new_m);
                l *= alpha;
                detail::scale_vec_fp32(out, v_dim, alpha);
            }
            m = new_m;

            for (int i = 0; i < blk_len; ++i) {
                const float w = std::exp(blk_scores[i] - m);
                l += w;
                const float * vj = V + static_cast<size_t>(j0 + i) * v_stride;
                detail::axpy_fp32(out, vj, v_dim, w);
            }
        }

        if (l > 0.0f) {
            detail::scale_vec_fp32(out, v_dim, 1.0f / l);
        }
    }

    // One-shot SmoothK-INT8 attention (quantizes K on the fly).
    static void attend(const float * q,
                       const float * K,
                       const float * V,
                       int seq_len,
                       int head_dim,
                       int v_dim,
                       float attn_scale,
                       float * out,
                       int block_size = 64,
                       bool smooth_k = true,
                       const float * logit_bias = nullptr,
                       int v_stride = -1) {
        const auto cache = quantize_keys(K, seq_len, head_dim, block_size, smooth_k);
        attend_cached(q, cache, V, v_dim, attn_scale, out, logit_bias, v_stride);
    }

    // Exact FP32 single-pass online-softmax attention, with optional SmoothK
    // centering to verify exact mathematical invariance:
    //   max |attend_fp32(..., smooth_k=false) - attend_fp32(..., smooth_k=true)| < 1e-6.
    static void attend_fp32(const float * q,
                            const float * K,
                            const float * V,
                            int seq_len,
                            int head_dim,
                            int v_dim,
                            float attn_scale,
                            float * out,
                            bool smooth_k = false,
                            const float * logit_bias = nullptr,
                            int v_stride = -1,
                            int block_size = 64) {
        if (!out || v_dim <= 0) return;
        std::fill(out, out + v_dim, 0.0f);
        if (!q || !K || !V || seq_len <= 0 || head_dim <= 0) return;
        if (v_stride < 0) v_stride = v_dim;
        block_size = std::max(1, block_size);

        std::vector<float> k_mean;
        std::vector<float> k_centered;
        if (smooth_k) {
            k_mean.assign(static_cast<size_t>(head_dim), 0.0f);
            for (int j = 0; j < seq_len; ++j) {
                const float * kj = K + static_cast<size_t>(j) * head_dim;
                for (int d = 0; d < head_dim; ++d) {
                    k_mean[d] += kj[d];
                }
            }
            const float inv_l = 1.0f / static_cast<float>(seq_len);
            for (int d = 0; d < head_dim; ++d) {
                k_mean[d] *= inv_l;
            }
            k_centered.resize(static_cast<size_t>(head_dim));
        }

        std::vector<float> blk_scores(static_cast<size_t>(block_size));
        float m = -std::numeric_limits<float>::infinity();
        float l = 0.0f;

        for (int j0 = 0; j0 < seq_len; j0 += block_size) {
            const int j1 = std::min(seq_len, j0 + block_size);
            const int blk_len = j1 - j0;
            float blk_max = -std::numeric_limits<float>::infinity();
            for (int i = 0; i < blk_len; ++i) {
                const int j = j0 + i;
                const float * kj = K + static_cast<size_t>(j) * head_dim;
                float dot = 0.0f;
                if (smooth_k) {
                    for (int d = 0; d < head_dim; ++d) {
                        k_centered[d] = kj[d] - k_mean[d];
                    }
                    dot = detail::dot_fp32(q, k_centered.data(), head_dim);
                } else {
                    dot = detail::dot_fp32(q, kj, head_dim);
                }
                const float s = dot * attn_scale + (logit_bias ? logit_bias[j] : 0.0f);
                blk_scores[i] = s;
                if (s > blk_max) blk_max = s;
            }
            const float new_m = std::max(m, blk_max);
            if (l > 0.0f && new_m > m) {
                const float alpha = std::exp(m - new_m);
                l *= alpha;
                detail::scale_vec_fp32(out, v_dim, alpha);
            }
            m = new_m;
            for (int i = 0; i < blk_len; ++i) {
                const float w = std::exp(blk_scores[i] - m);
                l += w;
                const float * vj = V + static_cast<size_t>(j0 + i) * v_stride;
                detail::axpy_fp32(out, vj, v_dim, w);
            }
        }

        if (l > 0.0f) {
            detail::scale_vec_fp32(out, v_dim, 1.0f / l);
        }
    }

    static void attend_batch_cached(const float * Q,
                                    int num_queries,
                                    const QuantizedKeyCache & cache,
                                    const float * V,
                                    int v_dim,
                                    float attn_scale,
                                    float * O_out,
                                    const float * logit_bias = nullptr,
                                    int v_stride = -1) {
        for (int qi = 0; qi < num_queries; ++qi) {
            attend_cached(Q + static_cast<size_t>(qi) * cache.head_dim,
                          cache, V, v_dim, attn_scale,
                          O_out + static_cast<size_t>(qi) * v_dim,
                          logit_bias, v_stride);
        }
    }
};

// ============================================================================
// 2. DeepSeek-NSA (3-Branch Hierarchical) & Moonshot-MoBA (Mixture of Block Attention)
// ============================================================================
struct NsaMobaBlockAttention {
    struct CoarseIndex {
        int seq_len = 0;
        int head_dim = 0;
        int v_dim = 0;
        int v_stride = 0;
        int block_size = 64;
        int num_blocks = 0;
        bool use_int8_scoring = true;
        std::vector<float> coarse_K; // [num_blocks, head_dim]
        std::vector<float> coarse_V; // [num_blocks, v_dim]
        SmoothKInt8Attention::QuantizedKeyCache coarse_k_q;
        SmoothKInt8Attention::QuantizedKeyCache fine_k_q;
    };

    struct BranchGates {
        float g_cmp = 0.25f; // compressed coarse branch
        float g_slc = 0.50f; // selected fine blocks branch
        float g_win = 0.25f; // local sliding window branch
    };

    struct LearnedGateWeights {
        std::vector<float> w_cmp;
        std::vector<float> w_slc;
        std::vector<float> w_win;
        float b_cmp = 0.0f;
        float b_slc = 0.0f;
        float b_win = 0.0f;
        bool normalize = true;

        bool valid(int head_dim) const {
            return static_cast<int>(w_cmp.size()) == head_dim &&
                   static_cast<int>(w_slc.size()) == head_dim &&
                   static_cast<int>(w_win.size()) == head_dim;
        }
    };

    struct AttendStats {
        int coarse_blocks_scored = 0;
        int fine_blocks_selected = 0;
        int fine_tokens_attended = 0;
        int window_tokens_attended = 0;
        std::vector<int> selected_blocks;
        BranchGates effective_gates;
    };

    static CoarseIndex build_index(const float * K,
                                   const float * V,
                                   int seq_len,
                                   int head_dim,
                                   int v_dim,
                                   int block_size = 64,
                                   bool use_int8_scoring = true,
                                   bool smooth_k = true,
                                   int v_stride = -1) {
        CoarseIndex idx;
        if (!K || !V || seq_len <= 0 || head_dim <= 0 || v_dim <= 0) {
            return idx;
        }
        if (v_stride < 0) v_stride = v_dim;
        idx.seq_len = seq_len;
        idx.head_dim = head_dim;
        idx.v_dim = v_dim;
        idx.v_stride = v_stride;
        idx.block_size = std::max(1, block_size);
        idx.num_blocks = (seq_len + idx.block_size - 1) / idx.block_size;
        idx.use_int8_scoring = use_int8_scoring;

        idx.coarse_K.assign(static_cast<size_t>(idx.num_blocks) * head_dim, 0.0f);
        idx.coarse_V.assign(static_cast<size_t>(idx.num_blocks) * v_dim, 0.0f);

        for (int b = 0; b < idx.num_blocks; ++b) {
            const int j0 = b * idx.block_size;
            const int j1 = std::min(seq_len, j0 + idx.block_size);
            const float inv_len = 1.0f / static_cast<float>(j1 - j0);
            float * ck = idx.coarse_K.data() + static_cast<size_t>(b) * head_dim;
            float * cv = idx.coarse_V.data() + static_cast<size_t>(b) * v_dim;
            for (int j = j0; j < j1; ++j) {
                const float * kj = K + static_cast<size_t>(j) * head_dim;
                for (int d = 0; d < head_dim; ++d) {
                    ck[d] += kj[d];
                }
                const float * vj = V + static_cast<size_t>(j) * v_stride;
                for (int d = 0; d < v_dim; ++d) {
                    cv[d] += vj[d];
                }
            }
            detail::scale_vec_fp32(ck, head_dim, inv_len);
            detail::scale_vec_fp32(cv, v_dim, inv_len);
        }

        if (use_int8_scoring) {
            idx.coarse_k_q = SmoothKInt8Attention::quantize_keys(
                idx.coarse_K.data(), idx.num_blocks, head_dim,
                std::min(idx.num_blocks, idx.block_size), smooth_k);
            idx.fine_k_q = SmoothKInt8Attention::quantize_keys(
                K, seq_len, head_dim, idx.block_size, smooth_k);
        }
        return idx;
    }

    // Score a specific subset of token ranges [start, end) via single-pass online softmax.
    static void attend_ranges(const float * q,
                              const CoarseIndex & index,
                              const float * K,
                              const float * V,
                              float attn_scale,
                              const std::vector<std::pair<int, int>> & ranges,
                              const uint8_t * q_u8,
                              float q_scale,
                              float * out,
                              const float * logit_bias = nullptr) {
        const int v_dim = index.v_dim;
        const int v_stride = index.v_stride;
        std::fill(out, out + v_dim, 0.0f);
        if (ranges.empty()) return;

        std::vector<float> buf_scores;
        float m = -std::numeric_limits<float>::infinity();
        float l = 0.0f;

        for (const auto & rg : ranges) {
            const int r0 = std::max(0, rg.first);
            const int r1 = std::min(index.seq_len, rg.second);
            if (r1 <= r0) continue;

            // Process in quantization-block-aligned sub-ranges so each sub-range
            // uses a single block_scale when INT8 scoring is enabled.
            int pos = r0;
            while (pos < r1) {
                const int blk = pos / index.block_size;
                const int blk_end = std::min(r1, (blk + 1) * index.block_size);
                const int len = blk_end - pos;
                if (static_cast<int>(buf_scores.size()) < len) {
                    buf_scores.resize(static_cast<size_t>(len));
                }

                if (index.use_int8_scoring && q_u8 != nullptr) {
                    const float combined = q_scale * index.fine_k_q.block_scales[blk] * attn_scale;
                    detail::score_range_i8(
                        q_u8,
                        index.fine_k_q.k_q.data() + static_cast<size_t>(pos) * index.fine_k_q.d_pad,
                        index.fine_k_q.k_row_sum.data() + pos,
                        len,
                        index.fine_k_q.d_pad,
                        combined,
                        logit_bias ? (logit_bias + pos) : nullptr,
                        buf_scores.data());
                } else {
                    for (int i = 0; i < len; ++i) {
                        const int j = pos + i;
                        const float * kj = K + static_cast<size_t>(j) * index.head_dim;
                        buf_scores[i] = detail::dot_fp32(q, kj, index.head_dim) * attn_scale +
                                        (logit_bias ? logit_bias[j] : 0.0f);
                    }
                }

                float seg_max = -std::numeric_limits<float>::infinity();
                for (int i = 0; i < len; ++i) {
                    if (buf_scores[i] > seg_max) seg_max = buf_scores[i];
                }
                const float new_m = std::max(m, seg_max);
                if (l > 0.0f && new_m > m) {
                    const float alpha = std::exp(m - new_m);
                    l *= alpha;
                    detail::scale_vec_fp32(out, v_dim, alpha);
                }
                m = new_m;
                for (int i = 0; i < len; ++i) {
                    const float w = std::exp(buf_scores[i] - m);
                    l += w;
                    const float * vj = V + static_cast<size_t>(pos + i) * v_stride;
                    detail::axpy_fp32(out, vj, v_dim, w);
                }
                pos = blk_end;
            }
        }

        if (l > 0.0f) {
            detail::scale_vec_fp32(out, v_dim, 1.0f / l);
        }
    }

    // DeepSeek-NSA three-branch hierarchical attention:
    //   out = g_cmp * o_cmp + g_slc * o_slc + g_win * o_win
    static void attend_nsa(const float * q,
                           const CoarseIndex & index,
                           const float * K,
                           const float * V,
                           float attn_scale,
                           int top_k_blocks,
                           int window_size,
                           const BranchGates & fixed_gates,
                           float * out,
                           const LearnedGateWeights * learned_gates = nullptr,
                           const float * logit_bias = nullptr,
                           AttendStats * stats = nullptr) {
        if (!out || index.v_dim <= 0) return;
        std::fill(out, out + index.v_dim, 0.0f);
        if (!q || index.seq_len <= 0 || index.num_blocks <= 0) return;

        // Pre-quantize query once if INT8 scoring is enabled.
        std::vector<uint8_t> q_u8;
        float q_scale = 1.0f;
        if (index.use_int8_scoring) {
            q_scale = SmoothKInt8Attention::quantize_query_u8(
                q, index.head_dim, index.fine_k_q.d_pad, q_u8);
        }

        // Compute optional per-block mean logit bias for coarse scoring.
        std::vector<float> coarse_bias;
        if (logit_bias) {
            coarse_bias.resize(static_cast<size_t>(index.num_blocks), 0.0f);
            for (int b = 0; b < index.num_blocks; ++b) {
                const int j0 = b * index.block_size;
                const int j1 = std::min(index.seq_len, j0 + index.block_size);
                float sum = 0.0f;
                for (int j = j0; j < j1; ++j) sum += logit_bias[j];
                coarse_bias[b] = sum / static_cast<float>(j1 - j0);
            }
        }

        // Branch 1: Compressed coarse block attention.
        std::vector<float> coarse_scores(static_cast<size_t>(index.num_blocks));
        if (index.use_int8_scoring) {
            const int n_cb = index.coarse_k_q.num_blocks();
            for (int cb = 0; cb < n_cb; ++cb) {
                const int b0 = cb * index.coarse_k_q.block_size;
                const int b1 = std::min(index.num_blocks, b0 + index.coarse_k_q.block_size);
                const float combined = q_scale * index.coarse_k_q.block_scales[cb] * attn_scale;
                detail::score_range_i8(
                    q_u8.data(),
                    index.coarse_k_q.k_q.data() + static_cast<size_t>(b0) * index.coarse_k_q.d_pad,
                    index.coarse_k_q.k_row_sum.data() + b0,
                    b1 - b0,
                    index.coarse_k_q.d_pad,
                    combined,
                    logit_bias ? (coarse_bias.data() + b0) : nullptr,
                    coarse_scores.data() + b0);
            }
        } else {
            for (int b = 0; b < index.num_blocks; ++b) {
                const float * ck = index.coarse_K.data() + static_cast<size_t>(b) * index.head_dim;
                coarse_scores[b] = detail::dot_fp32(q, ck, index.head_dim) * attn_scale +
                                   (logit_bias ? coarse_bias[b] : 0.0f);
            }
        }

        float coarse_max = -std::numeric_limits<float>::infinity();
        for (int b = 0; b < index.num_blocks; ++b) {
            if (coarse_scores[b] > coarse_max) coarse_max = coarse_scores[b];
        }
        std::vector<float> o_cmp(static_cast<size_t>(index.v_dim), 0.0f);
        float coarse_l = 0.0f;
        for (int b = 0; b < index.num_blocks; ++b) {
            const float w = std::exp(coarse_scores[b] - coarse_max);
            coarse_l += w;
            const float * cv = index.coarse_V.data() + static_cast<size_t>(b) * index.v_dim;
            detail::axpy_fp32(o_cmp.data(), cv, index.v_dim, w);
        }
        if (coarse_l > 0.0f) {
            detail::scale_vec_fp32(o_cmp.data(), index.v_dim, 1.0f / coarse_l);
        }

        // Top-k coarse block selection.
        const int k_sel = std::clamp(top_k_blocks, 1, index.num_blocks);
        std::vector<int> order(static_cast<size_t>(index.num_blocks));
        std::iota(order.begin(), order.end(), 0);
        if (k_sel < index.num_blocks) {
            std::partial_sort(order.begin(), order.begin() + k_sel, order.end(),
                              [&](int a, int b) { return coarse_scores[a] > coarse_scores[b]; });
            order.resize(static_cast<size_t>(k_sel));
        }
        std::sort(order.begin(), order.end());

        // Branch 2: Fine-grained attention over top-k selected blocks.
        std::vector<std::pair<int, int>> fine_ranges;
        fine_ranges.reserve(order.size());
        int fine_tokens = 0;
        for (int b : order) {
            const int j0 = b * index.block_size;
            const int j1 = std::min(index.seq_len, j0 + index.block_size);
            fine_ranges.emplace_back(j0, j1);
            fine_tokens += (j1 - j0);
        }
        std::vector<float> o_slc(static_cast<size_t>(index.v_dim), 0.0f);
        attend_ranges(q, index, K, V, attn_scale, fine_ranges,
                      index.use_int8_scoring ? q_u8.data() : nullptr, q_scale,
                      o_slc.data(), logit_bias);

        // Branch 3: Local sliding window attention.
        const int win_len = std::clamp(window_size, 0, index.seq_len);
        std::vector<float> o_win(static_cast<size_t>(index.v_dim), 0.0f);
        if (win_len > 0) {
            const std::vector<std::pair<int, int>> win_ranges = {{index.seq_len - win_len, index.seq_len}};
            attend_ranges(q, index, K, V, attn_scale, win_ranges,
                          index.use_int8_scoring ? q_u8.data() : nullptr, q_scale,
                          o_win.data(), logit_bias);
        }

        // Branch gating (learned sigmoid gate or fixed weights).
        BranchGates gates = fixed_gates;
        if (learned_gates && learned_gates->valid(index.head_dim)) {
            gates.g_cmp = detail::sigmoid_f(
                detail::dot_fp32(q, learned_gates->w_cmp.data(), index.head_dim) + learned_gates->b_cmp);
            gates.g_slc = detail::sigmoid_f(
                detail::dot_fp32(q, learned_gates->w_slc.data(), index.head_dim) + learned_gates->b_slc);
            gates.g_win = win_len > 0 ? detail::sigmoid_f(
                detail::dot_fp32(q, learned_gates->w_win.data(), index.head_dim) + learned_gates->b_win) : 0.0f;
            if (learned_gates->normalize) {
                const float gsum = gates.g_cmp + gates.g_slc + gates.g_win;
                if (gsum > 1.0e-12f) {
                    gates.g_cmp /= gsum;
                    gates.g_slc /= gsum;
                    gates.g_win /= gsum;
                }
            }
        } else if (win_len == 0) {
            gates.g_win = 0.0f;
            const float gsum = gates.g_cmp + gates.g_slc;
            if (gsum > 1.0e-12f) {
                gates.g_cmp /= gsum;
                gates.g_slc /= gsum;
            }
        }

        for (int d = 0; d < index.v_dim; ++d) {
            out[d] = gates.g_cmp * o_cmp[d] + gates.g_slc * o_slc[d] + gates.g_win * o_win[d];
        }

        if (stats) {
            stats->coarse_blocks_scored = index.num_blocks;
            stats->fine_blocks_selected = k_sel;
            stats->fine_tokens_attended = fine_tokens;
            stats->window_tokens_attended = win_len;
            stats->selected_blocks = std::move(order);
            stats->effective_gates = gates;
        }
    }

    // Moonshot-MoBA unified sparse block attention:
    // Routes query to top-k coarse blocks union local sliding window (deduplicated)
    // and computes a single exact online-softmax over the active token subset.
    static void attend_moba(const float * q,
                            const CoarseIndex & index,
                            const float * K,
                            const float * V,
                            float attn_scale,
                            int top_k_blocks,
                            int window_size,
                            float * out,
                            const float * logit_bias = nullptr,
                            AttendStats * stats = nullptr) {
        if (!out || index.v_dim <= 0) return;
        std::fill(out, out + index.v_dim, 0.0f);
        if (!q || index.seq_len <= 0 || index.num_blocks <= 0) return;

        std::vector<uint8_t> q_u8;
        float q_scale = 1.0f;
        if (index.use_int8_scoring) {
            q_scale = SmoothKInt8Attention::quantize_query_u8(
                q, index.head_dim, index.fine_k_q.d_pad, q_u8);
        }

        std::vector<float> coarse_bias;
        if (logit_bias) {
            coarse_bias.resize(static_cast<size_t>(index.num_blocks), 0.0f);
            for (int b = 0; b < index.num_blocks; ++b) {
                const int j0 = b * index.block_size;
                const int j1 = std::min(index.seq_len, j0 + index.block_size);
                float sum = 0.0f;
                for (int j = j0; j < j1; ++j) sum += logit_bias[j];
                coarse_bias[b] = sum / static_cast<float>(j1 - j0);
            }
        }

        std::vector<float> coarse_scores(static_cast<size_t>(index.num_blocks));
        if (index.use_int8_scoring) {
            const int n_cb = index.coarse_k_q.num_blocks();
            for (int cb = 0; cb < n_cb; ++cb) {
                const int b0 = cb * index.coarse_k_q.block_size;
                const int b1 = std::min(index.num_blocks, b0 + index.coarse_k_q.block_size);
                const float combined = q_scale * index.coarse_k_q.block_scales[cb] * attn_scale;
                detail::score_range_i8(
                    q_u8.data(),
                    index.coarse_k_q.k_q.data() + static_cast<size_t>(b0) * index.coarse_k_q.d_pad,
                    index.coarse_k_q.k_row_sum.data() + b0,
                    b1 - b0,
                    index.coarse_k_q.d_pad,
                    combined,
                    logit_bias ? (coarse_bias.data() + b0) : nullptr,
                    coarse_scores.data() + b0);
            }
        } else {
            for (int b = 0; b < index.num_blocks; ++b) {
                const float * ck = index.coarse_K.data() + static_cast<size_t>(b) * index.head_dim;
                coarse_scores[b] = detail::dot_fp32(q, ck, index.head_dim) * attn_scale +
                                   (logit_bias ? coarse_bias[b] : 0.0f);
            }
        }

        const int k_sel = std::clamp(top_k_blocks, 1, index.num_blocks);
        std::vector<int> order(static_cast<size_t>(index.num_blocks));
        std::iota(order.begin(), order.end(), 0);
        if (k_sel < index.num_blocks) {
            std::partial_sort(order.begin(), order.begin() + k_sel, order.end(),
                              [&](int a, int b) { return coarse_scores[a] > coarse_scores[b]; });
            order.resize(static_cast<size_t>(k_sel));
        }

        // Union of top-k blocks and local sliding window (deduplicated & merged).
        const int win_len = std::clamp(window_size, 0, index.seq_len);
        const int win_start = index.seq_len - win_len;
        std::vector<std::pair<int, int>> raw_ranges;
        raw_ranges.reserve(order.size() + 1);
        for (int b : order) {
            const int j0 = b * index.block_size;
            const int j1 = std::min(index.seq_len, j0 + index.block_size);
            raw_ranges.emplace_back(j0, j1);
        }
        if (win_len > 0) {
            raw_ranges.emplace_back(win_start, index.seq_len);
        }
        std::sort(raw_ranges.begin(), raw_ranges.end());
        std::vector<std::pair<int, int>> merged;
        for (const auto & rg : raw_ranges) {
            if (!merged.empty() && rg.first <= merged.back().second) {
                merged.back().second = std::max(merged.back().second, rg.second);
            } else {
                merged.push_back(rg);
            }
        }

        attend_ranges(q, index, K, V, attn_scale, merged,
                      index.use_int8_scoring ? q_u8.data() : nullptr, q_scale,
                      out, logit_bias);

        if (stats) {
            int total_tokens = 0;
            for (const auto & rg : merged) total_tokens += (rg.second - rg.first);
            std::sort(order.begin(), order.end());
            stats->coarse_blocks_scored = index.num_blocks;
            stats->fine_blocks_selected = k_sel;
            stats->fine_tokens_attended = total_tokens;
            stats->window_tokens_attended = win_len;
            stats->selected_blocks = std::move(order);
            stats->effective_gates = {0.0f, 1.0f, 0.0f};
        }
    }

    // Unified dispatch helper based on AttentionConfig.
    static void attend_configured(const float * q,
                                  const float * K,
                                  const float * V,
                                  int seq_len,
                                  int head_dim,
                                  int v_dim,
                                  float attn_scale,
                                  const AttentionConfig & cfg,
                                  float * out,
                                  const float * logit_bias = nullptr,
                                  int v_stride = -1) {
        if (cfg.mode == AttentionMode::SmoothKInt8 ||
            (cfg.mode == AttentionMode::NsaMoba && seq_len < cfg.nsa_min_seq_len)) {
            SmoothKInt8Attention::attend(q, K, V, seq_len, head_dim, v_dim, attn_scale,
                                         out, cfg.kv_block_size, cfg.smooth_k, logit_bias, v_stride);
            return;
        }
        if (cfg.mode == AttentionMode::NsaMoba) {
            const auto idx = build_index(K, V, seq_len, head_dim, v_dim,
                                         cfg.kv_block_size, true, cfg.smooth_k, v_stride);
            if (cfg.moba_unified_sparse) {
                attend_moba(q, idx, K, V, attn_scale, cfg.nsa_top_k_blocks,
                            cfg.nsa_window_size, out, logit_bias);
            } else {
                const BranchGates gates{cfg.gate_cmp, cfg.gate_slc, cfg.gate_win};
                attend_nsa(q, idx, K, V, attn_scale, cfg.nsa_top_k_blocks,
                           cfg.nsa_window_size, gates, out, nullptr, logit_bias);
            }
            return;
        }
        SmoothKInt8Attention::attend_fp32(q, K, V, seq_len, head_dim, v_dim, attn_scale,
                                          out, false, logit_bias, v_stride, cfg.kv_block_size);
    }
};

} // namespace photon_attn
