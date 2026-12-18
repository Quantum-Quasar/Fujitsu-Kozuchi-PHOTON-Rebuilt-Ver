#pragma once

// Opt-in DeepSeek-V2/V3 Multi-Head Latent Attention (MLA) Absorbed-Weight Algebra
// with AVX-512 FMA online-softmax decoding directly over compressed latent KV cache.
//
// Mathematical identity (zero KV decompression during decode):
//   q_t^T k_j = (W_h^Q h_t)^T (W_h^UK c_j^KV)
//             = ((W_h^UK)^T W_h^Q h_t)^T c_j^KV
//             = (W_h^{Q,abs} h_t)^T c_j^KV
//             = q_tilde_{t,h}^T c_j^KV
//   o_t = sum_h W_h^O sum_j alpha_{h,j} (W_h^UV c_j^KV)
//       = sum_h (W_h^O W_h^UV) sum_j alpha_{h,j} c_j^KV
//       = sum_h W_h^{O,abs} u_tilde_{t,h}
//
// Purely opt-in, header-only C++17, zero changes to default runtime behavior.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif

namespace photon {
namespace mla {

struct MlaConfig {
    int d_model = 0;       // Input/output hidden dimension
    int n_heads = 0;       // Number of query/attention heads
    int d_head = 0;        // Content (nope) key/query head dimension
    int d_v = 0;           // Value head dimension (defaults to d_head if <= 0)
    int d_c = 0;           // Compressed KV latent dimension (d_c << n_heads * (d_head + d_v))
    int d_rope = 0;        // Decoupled RoPE key/query dimension (must be even, >= 0)
    float softmax_scale = 0.0f;  // If <= 0, auto-computed as 1 / sqrt(d_head + d_rope)

    int effective_d_v() const { return d_v > 0 ? d_v : d_head; }

    float effective_scale() const {
        if (softmax_scale > 0.0f) {
            return softmax_scale;
        }
        const int total_qk = d_head + d_rope;
        return total_qk > 0 ? 1.0f / std::sqrt(static_cast<float>(total_qk)) : 1.0f;
    }

    size_t standard_kv_bytes_per_token() const {
        return static_cast<size_t>(n_heads) *
               static_cast<size_t>(d_head + effective_d_v()) * sizeof(float);
    }

    size_t mla_kv_bytes_per_token() const {
        return static_cast<size_t>(d_c + d_rope) * sizeof(float);
    }

    double kv_compression_ratio() const {
        const size_t mla_bytes = mla_kv_bytes_per_token();
        if (mla_bytes == 0) {
            return 0.0;
        }
        return static_cast<double>(standard_kv_bytes_per_token()) /
               static_cast<double>(mla_bytes);
    }

    void validate() const {
        if (d_model <= 0 || n_heads <= 0 || d_head <= 0 || d_c <= 0) {
            throw std::invalid_argument("MlaConfig: d_model, n_heads, d_head, d_c must be > 0");
        }
        if (d_rope < 0 || (d_rope % 2) != 0) {
            throw std::invalid_argument("MlaConfig: d_rope must be non-negative and even");
        }
        if (effective_d_v() <= 0) {
            throw std::invalid_argument("MlaConfig: effective d_v must be > 0");
        }
    }
};

// Apply standard NeoX/Llama half-split Rotary Position Embedding in-place.
inline void apply_rope_inplace(float * vec, int d_rope, int pos, float theta = 10000.0f) {
    if (d_rope <= 0 || vec == nullptr) {
        return;
    }
    const int half = d_rope / 2;
    const float fpos = static_cast<float>(pos);
    const float inv_d = -2.0f / static_cast<float>(d_rope);
    for (int i = 0; i < half; ++i) {
        const float freq = std::pow(theta, inv_d * static_cast<float>(i));
        const float angle = fpos * freq;
        const float c = std::cos(angle);
        const float s = std::sin(angle);
        const float x0 = vec[i];
        const float x1 = vec[i + half];
        vec[i] = x0 * c - x1 * s;
        vec[i + half] = x0 * s + x1 * c;
    }
}

namespace detail {

#if defined(__AVX512F__)
// Warning-free horizontal sum of 16 FP32 lanes (avoids GCC 12 _mm512_reduce_add_ps
// -Wmaybe-uninitialized inside avx512fintrin.h).
inline float hsum512_ps(__m512 v) {
    alignas(64) float buf[16];
    _mm512_store_ps(buf, v);
    __m256 lo = _mm256_load_ps(buf);
    __m256 hi = _mm256_load_ps(buf + 8);
    __m256 sum256 = _mm256_add_ps(lo, hi);
    __m128 s128 = _mm_add_ps(_mm256_castps256_ps128(sum256), _mm256_extractf128_ps(sum256, 1));
    __m128 shuf = _mm_movehdup_ps(s128);
    __m128 sums = _mm_add_ps(s128, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    sums = _mm_add_ss(sums, shuf);
    return _mm_cvtss_f32(sums);
}
#endif

inline float dot_f32(const float * a, const float * b, int n) {
#if defined(__AVX512F__)
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    int i = 0;
    for (; i + 31 < n; i += 32) {
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), acc0);
        acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16), acc1);
    }
    acc0 = _mm512_add_ps(acc0, acc1);
    for (; i + 15 < n; i += 16) {
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), acc0);
    }
    float sum = hsum512_ps(acc0);
    for (; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
#elif defined(__AVX2__)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 15 < n; i += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    for (; i + 7 < n; i += 8) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
    }
    __m128 hi = _mm256_extractf128_ps(acc0, 1);
    __m128 lo = _mm256_castps256_ps128(acc0);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    float sum = _mm_cvtss_f32(s);
    for (; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
#else
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
#endif
}

// 4-way dot product sharing vector `x` across 4 rows `r0..r3` for L1/register reuse.
inline void dot4_f32(const float * r0, const float * r1, const float * r2, const float * r3,
                     const float * x, int n,
                     float & s0, float & s1, float & s2, float & s3) {
#if defined(__AVX512F__)
    __m512 a0 = _mm512_setzero_ps();
    __m512 a1 = _mm512_setzero_ps();
    __m512 a2 = _mm512_setzero_ps();
    __m512 a3 = _mm512_setzero_ps();
    int i = 0;
    for (; i + 15 < n; i += 16) {
        const __m512 vx = _mm512_loadu_ps(x + i);
        a0 = _mm512_fmadd_ps(_mm512_loadu_ps(r0 + i), vx, a0);
        a1 = _mm512_fmadd_ps(_mm512_loadu_ps(r1 + i), vx, a1);
        a2 = _mm512_fmadd_ps(_mm512_loadu_ps(r2 + i), vx, a2);
        a3 = _mm512_fmadd_ps(_mm512_loadu_ps(r3 + i), vx, a3);
    }
    float t0 = hsum512_ps(a0);
    float t1 = hsum512_ps(a1);
    float t2 = hsum512_ps(a2);
    float t3 = hsum512_ps(a3);
    for (; i < n; ++i) {
        const float xv = x[i];
        t0 += r0[i] * xv;
        t1 += r1[i] * xv;
        t2 += r2[i] * xv;
        t3 += r3[i] * xv;
    }
    s0 = t0;
    s1 = t1;
    s2 = t2;
    s3 = t3;
#else
    s0 = dot_f32(r0, x, n);
    s1 = dot_f32(r1, x, n);
    s2 = dot_f32(r2, x, n);
    s3 = dot_f32(r3, x, n);
#endif
}

// y = A * x where A is [rows, cols] row-major, x is [cols], y is [rows].
inline void gemv_f32(const float * A, const float * x, float * y, int rows, int cols) {
    int r = 0;
    for (; r + 3 < rows; r += 4) {
        dot4_f32(A + static_cast<size_t>(r) * cols,
                 A + static_cast<size_t>(r + 1) * cols,
                 A + static_cast<size_t>(r + 2) * cols,
                 A + static_cast<size_t>(r + 3) * cols,
                 x, cols, y[r], y[r + 1], y[r + 2], y[r + 3]);
    }
    for (; r < rows; ++r) {
        y[r] = dot_f32(A + static_cast<size_t>(r) * cols, x, cols);
    }
}

// y += A * x where A is [rows, cols] row-major, x is [cols], y is [rows].
inline void gemv_add_f32(const float * A, const float * x, float * y, int rows, int cols) {
    int r = 0;
    for (; r + 3 < rows; r += 4) {
        float s0, s1, s2, s3;
        dot4_f32(A + static_cast<size_t>(r) * cols,
                 A + static_cast<size_t>(r + 1) * cols,
                 A + static_cast<size_t>(r + 2) * cols,
                 A + static_cast<size_t>(r + 3) * cols,
                 x, cols, s0, s1, s2, s3);
        y[r] += s0;
        y[r + 1] += s1;
        y[r + 2] += s2;
        y[r + 3] += s3;
    }
    for (; r < rows; ++r) {
        y[r] += dot_f32(A + static_cast<size_t>(r) * cols, x, cols);
    }
}

// dst[i] *= alpha
inline void scale_f32(float * dst, float alpha, int n) {
#if defined(__AVX512F__)
    const __m512 va = _mm512_set1_ps(alpha);
    int i = 0;
    for (; i + 15 < n; i += 16) {
        _mm512_storeu_ps(dst + i, _mm512_mul_ps(_mm512_loadu_ps(dst + i), va));
    }
    for (; i < n; ++i) {
        dst[i] *= alpha;
    }
#elif defined(__AVX2__)
    const __m256 va = _mm256_set1_ps(alpha);
    int i = 0;
    for (; i + 7 < n; i += 8) {
        _mm256_storeu_ps(dst + i, _mm256_mul_ps(_mm256_loadu_ps(dst + i), va));
    }
    for (; i < n; ++i) {
        dst[i] *= alpha;
    }
#else
    for (int i = 0; i < n; ++i) {
        dst[i] *= alpha;
    }
#endif
}

// dst[i] += w * src[i]
inline void axpy_f32(float * dst, const float * src, float w, int n) {
#if defined(__AVX512F__)
    const __m512 vw = _mm512_set1_ps(w);
    int i = 0;
    for (; i + 15 < n; i += 16) {
        __m512 vd = _mm512_loadu_ps(dst + i);
        __m512 vs = _mm512_loadu_ps(src + i);
        _mm512_storeu_ps(dst + i, _mm512_fmadd_ps(vw, vs, vd));
    }
    for (; i < n; ++i) {
        dst[i] += w * src[i];
    }
#elif defined(__AVX2__)
    const __m256 vw = _mm256_set1_ps(w);
    int i = 0;
    for (; i + 7 < n; i += 8) {
        __m256 vd = _mm256_loadu_ps(dst + i);
        __m256 vs = _mm256_loadu_ps(src + i);
        _mm256_storeu_ps(dst + i, _mm256_fmadd_ps(vw, vs, vd));
    }
    for (; i < n; ++i) {
        dst[i] += w * src[i];
    }
#else
    for (int i = 0; i < n; ++i) {
        dst[i] += w * src[i];
    }
#endif
}

// 4-row fused AXPY: dst[i] += w0*s0[i] + w1*s1[i] + w2*s2[i] + w3*s3[i]
inline void axpy4_f32(float * dst,
                      const float * s0, float w0,
                      const float * s1, float w1,
                      const float * s2, float w2,
                      const float * s3, float w3,
                      int n) {
#if defined(__AVX512F__)
    const __m512 vw0 = _mm512_set1_ps(w0);
    const __m512 vw1 = _mm512_set1_ps(w1);
    const __m512 vw2 = _mm512_set1_ps(w2);
    const __m512 vw3 = _mm512_set1_ps(w3);
    int i = 0;
    for (; i + 15 < n; i += 16) {
        __m512 vd = _mm512_loadu_ps(dst + i);
        vd = _mm512_fmadd_ps(vw0, _mm512_loadu_ps(s0 + i), vd);
        vd = _mm512_fmadd_ps(vw1, _mm512_loadu_ps(s1 + i), vd);
        vd = _mm512_fmadd_ps(vw2, _mm512_loadu_ps(s2 + i), vd);
        vd = _mm512_fmadd_ps(vw3, _mm512_loadu_ps(s3 + i), vd);
        _mm512_storeu_ps(dst + i, vd);
    }
    for (; i < n; ++i) {
        dst[i] += w0 * s0[i] + w1 * s1[i] + w2 * s2[i] + w3 * s3[i];
    }
#else
    axpy_f32(dst, s0, w0, n);
    axpy_f32(dst, s1, w1, n);
    axpy_f32(dst, s2, w2, n);
    axpy_f32(dst, s3, w3, n);
#endif
}

}  // namespace detail

// Compact MLA KV cache storing ONLY:
//   - c_kv:   [seq_len, d_c]     shared compressed KV latent vectors
//   - k_rope: [seq_len, d_rope]  shared decoupled RoPE key vectors
// Zero redundant per-head K/V materialization!
class MlaAbsorbedCache {
public:
    MlaAbsorbedCache() = default;

    MlaAbsorbedCache(int max_len, int d_c, int d_rope)
        : max_len_(max_len), d_c_(d_c), d_rope_(d_rope), seq_len_(0) {
        if (max_len <= 0 || d_c <= 0 || d_rope < 0 || (d_rope % 2) != 0) {
            throw std::invalid_argument("MlaAbsorbedCache: invalid cache dimensions");
        }
        c_kv_.resize(static_cast<size_t>(max_len_) * static_cast<size_t>(d_c_), 0.0f);
        if (d_rope_ > 0) {
            k_rope_.resize(static_cast<size_t>(max_len_) * static_cast<size_t>(d_rope_), 0.0f);
        }
    }

    void clear() { seq_len_ = 0; }

    // Append precomputed latent c_t [d_c] and decoupled RoPE key k_r_t [d_rope] (may be null if d_rope==0).
    void append(const float * c_t, const float * k_r_t) {
        if (seq_len_ >= max_len_) {
            throw std::overflow_error("MlaAbsorbedCache: capacity exceeded");
        }
        std::memcpy(c_kv_.data() + static_cast<size_t>(seq_len_) * d_c_,
                    c_t, static_cast<size_t>(d_c_) * sizeof(float));
        if (d_rope_ > 0) {
            if (k_r_t == nullptr) {
                throw std::invalid_argument("MlaAbsorbedCache::append: k_r_t is null while d_rope > 0");
            }
            std::memcpy(k_rope_.data() + static_cast<size_t>(seq_len_) * d_rope_,
                        k_r_t, static_cast<size_t>(d_rope_) * sizeof(float));
        }
        ++seq_len_;
    }

    // Project h_t [d_model] directly into compact latent c_t = W_dkv * h_t and
    // k_r_t = RoPE(W_kr * h_t, pos) with zero K/V materialization.
    void append_from_hidden(const float * h_t,
                            const float * W_dkv,  // [d_c, d_model]
                            const float * W_kr,   // [d_rope, d_model] (nullable if d_rope == 0)
                            int d_model,
                            int pos,
                            bool apply_rope = true,
                            float rope_theta = 10000.0f) {
        if (seq_len_ >= max_len_) {
            throw std::overflow_error("MlaAbsorbedCache: capacity exceeded");
        }
        float * c_dst = c_kv_.data() + static_cast<size_t>(seq_len_) * d_c_;
        detail::gemv_f32(W_dkv, h_t, c_dst, d_c_, d_model);
        if (d_rope_ > 0) {
            if (W_kr == nullptr) {
                throw std::invalid_argument("MlaAbsorbedCache::append_from_hidden: W_kr is null");
            }
            float * kr_dst = k_rope_.data() + static_cast<size_t>(seq_len_) * d_rope_;
            detail::gemv_f32(W_kr, h_t, kr_dst, d_rope_, d_model);
            if (apply_rope) {
                apply_rope_inplace(kr_dst, d_rope_, pos, rope_theta);
            }
        }
        ++seq_len_;
    }

    int seq_len() const { return seq_len_; }
    int max_len() const { return max_len_; }
    int d_c() const { return d_c_; }
    int d_rope() const { return d_rope_; }

    size_t used_bytes() const {
        return static_cast<size_t>(seq_len_) *
               static_cast<size_t>(d_c_ + d_rope_) * sizeof(float);
    }

    size_t capacity_bytes() const {
        return static_cast<size_t>(max_len_) *
               static_cast<size_t>(d_c_ + d_rope_) * sizeof(float);
    }

    const float * c_kv_data() const { return c_kv_.data(); }
    const float * k_rope_data() const { return k_rope_.data(); }

    const float * c_kv_row(int pos) const {
        return c_kv_.data() + static_cast<size_t>(pos) * d_c_;
    }

    const float * k_rope_row(int pos) const {
        return d_rope_ > 0 ? k_rope_.data() + static_cast<size_t>(pos) * d_rope_ : nullptr;
    }

private:
    int max_len_ = 0;
    int d_c_ = 0;
    int d_rope_ = 0;
    int seq_len_ = 0;
    std::vector<float> c_kv_;
    std::vector<float> k_rope_;
};

// Reusable scratch buffers for zero-allocation hot decode steps.
struct MlaDecodeWorkspace {
    std::vector<float> q_abs;      // [n_heads * d_c]
    std::vector<float> q_rope;     // [n_heads * d_rope]
    std::vector<float> u_latent;   // [n_heads * d_c]
    std::vector<float> run_max;    // [n_heads]
    std::vector<float> run_sum;    // [n_heads]
    std::vector<float> tile_scores;// [n_heads * TILE_L]
    std::vector<float> tile_probs; // [TILE_L]

    static constexpr int kTileL = 64;

    void ensure(const MlaConfig & cfg) {
        const size_t nh = static_cast<size_t>(cfg.n_heads);
        const size_t dc = static_cast<size_t>(cfg.d_c);
        const size_t dr = static_cast<size_t>(cfg.d_rope);
        if (q_abs.size() < nh * dc) q_abs.resize(nh * dc);
        if (dr > 0 && q_rope.size() < nh * dr) q_rope.resize(nh * dr);
        if (u_latent.size() < nh * dc) u_latent.resize(nh * dc);
        if (run_max.size() < nh) run_max.resize(nh);
        if (run_sum.size() < nh) run_sum.resize(nh);
        if (tile_scores.size() < nh * kTileL) tile_scores.resize(nh * kTileL);
        if (tile_probs.size() < kTileL) tile_probs.resize(kTileL);
    }
};

// Offline Q-K Weight Absorption:
//   W_Q:   [n_heads, d_head, d_model] (row-major per head)
//   W_UK:  [n_heads, d_head, d_c]     (row-major per head)
//   Returns W_Q_abs: [n_heads, d_c, d_model] where W_h^{Q,abs} = (W_h^{UK})^T * W_h^Q.
inline std::vector<float> absorb_qk_weights(const float * W_Q,
                                            const float * W_UK,
                                            int n_heads,
                                            int d_head,
                                            int d_c,
                                            int d_model) {
    if (n_heads <= 0 || d_head <= 0 || d_c <= 0 || d_model <= 0) {
        throw std::invalid_argument("absorb_qk_weights: invalid dimensions");
    }
    std::vector<float> W_Q_abs(
        static_cast<size_t>(n_heads) * static_cast<size_t>(d_c) * static_cast<size_t>(d_model),
        0.0f);

    const size_t wq_stride = static_cast<size_t>(d_head) * d_model;
    const size_t wuk_stride = static_cast<size_t>(d_head) * d_c;
    const size_t out_stride = static_cast<size_t>(d_c) * d_model;

    for (int h = 0; h < n_heads; ++h) {
        const float * wq_h = W_Q + static_cast<size_t>(h) * wq_stride;
        const float * wuk_h = W_UK + static_cast<size_t>(h) * wuk_stride;
        float * out_h = W_Q_abs.data() + static_cast<size_t>(h) * out_stride;

        // Accumulate outer products over k in [0, d_head):
        // out_h[c, m] = sum_k wuk_h[k, c] * wq_h[k, m]
        for (int k = 0; k < d_head; ++k) {
            const float * wq_row = wq_h + static_cast<size_t>(k) * d_model;
            const float * wuk_row = wuk_h + static_cast<size_t>(k) * d_c;
            for (int c = 0; c < d_c; ++c) {
                detail::axpy_f32(out_h + static_cast<size_t>(c) * d_model,
                                 wq_row, wuk_row[c], d_model);
            }
        }
    }
    return W_Q_abs;
}

// Offline V-O Weight Absorption:
//   W_O:  [d_model, n_heads * d_v] (standard concatenated output projection, row-major)
//   W_UV: [n_heads, d_v, d_c]      (row-major per head)
//   Returns W_O_abs: [n_heads, d_model, d_c] where W_h^{O,abs} = W_h^O * W_h^{UV}.
inline std::vector<float> absorb_vo_weights(const float * W_O,
                                            const float * W_UV,
                                            int n_heads,
                                            int d_model,
                                            int d_v,
                                            int d_c) {
    if (n_heads <= 0 || d_model <= 0 || d_v <= 0 || d_c <= 0) {
        throw std::invalid_argument("absorb_vo_weights: invalid dimensions");
    }
    std::vector<float> W_O_abs(
        static_cast<size_t>(n_heads) * static_cast<size_t>(d_model) * static_cast<size_t>(d_c),
        0.0f);

    const size_t wo_cols = static_cast<size_t>(n_heads) * d_v;
    const size_t wuv_stride = static_cast<size_t>(d_v) * d_c;
    const size_t out_stride = static_cast<size_t>(d_model) * d_c;

    for (int h = 0; h < n_heads; ++h) {
        const float * wuv_h = W_UV + static_cast<size_t>(h) * wuv_stride;
        float * out_h = W_O_abs.data() + static_cast<size_t>(h) * out_stride;

        // out_h[m, c] = sum_v W_O[m, h * d_v + v] * wuv_h[v, c]
        for (int m = 0; m < d_model; ++m) {
            const float * wo_row = W_O + static_cast<size_t>(m) * wo_cols +
                                   static_cast<size_t>(h) * d_v;
            float * out_row = out_h + static_cast<size_t>(m) * d_c;
            for (int v = 0; v < d_v; ++v) {
                detail::axpy_f32(out_row, wuv_h + static_cast<size_t>(v) * d_c, wo_row[v], d_c);
            }
        }
    }
    return W_O_abs;
}

// Absorbed-Weight MLA Decode Step (AVX-512 FMA tiled online softmax).
// Never decompresses c_j^KV into per-head K or V!
inline void mla_absorbed_decode_step(const MlaConfig & cfg,
                                     const float * h_t,       // [d_model]
                                     const float * W_Q_abs,   // [n_heads, d_c, d_model]
                                     const float * W_QR,      // [n_heads, d_rope, d_model] (null if d_rope==0)
                                     const float * W_O_abs,   // [n_heads, d_model, d_c]
                                     const MlaAbsorbedCache & cache,
                                     int pos,
                                     float * out,             // [d_model]
                                     MlaDecodeWorkspace * ws_ptr = nullptr,
                                     bool apply_rope = true,
                                     float rope_theta = 10000.0f) {
    cfg.validate();
    const int L = cache.seq_len();
    if (L <= 0) {
        std::fill(out, out + cfg.d_model, 0.0f);
        return;
    }
    if (cache.d_c() != cfg.d_c || cache.d_rope() != cfg.d_rope) {
        throw std::invalid_argument("mla_absorbed_decode_step: cache dims mismatch MlaConfig");
    }

    MlaDecodeWorkspace local_ws;
    MlaDecodeWorkspace & ws = ws_ptr ? *ws_ptr : local_ws;
    ws.ensure(cfg);

    const int nh = cfg.n_heads;
    const int dc = cfg.d_c;
    const int dr = cfg.d_rope;
    const int dm = cfg.d_model;
    const float scale = cfg.effective_scale();

    // Step 1: Project absorbed content queries q_tilde_h = W_h^{Q,abs} * h_t  [nh, dc]
    detail::gemv_f32(W_Q_abs, h_t, ws.q_abs.data(), nh * dc, dm);

    // Step 2: Project decoupled RoPE queries q_r_h = RoPE(W_h^{QR} * h_t, pos) [nh, dr]
    if (dr > 0) {
        if (W_QR == nullptr) {
            throw std::invalid_argument("mla_absorbed_decode_step: W_QR is null while d_rope > 0");
        }
        detail::gemv_f32(W_QR, h_t, ws.q_rope.data(), nh * dr, dm);
        if (apply_rope) {
            for (int h = 0; h < nh; ++h) {
                apply_rope_inplace(ws.q_rope.data() + static_cast<size_t>(h) * dr,
                                   dr, pos, rope_theta);
            }
        }
    }

    // Step 3: Tiled online-softmax attention directly over shared compressed cache C^KV & K^R
    std::fill(ws.u_latent.begin(), ws.u_latent.begin() + static_cast<size_t>(nh) * dc, 0.0f);
    std::fill(ws.run_max.begin(), ws.run_max.begin() + nh,
              -std::numeric_limits<float>::infinity());
    std::fill(ws.run_sum.begin(), ws.run_sum.begin() + nh, 0.0f);

    const float * c_base = cache.c_kv_data();
    const float * kr_base = cache.k_rope_data();
    constexpr int kTileL = MlaDecodeWorkspace::kTileL;

    for (int t0 = 0; t0 < L; t0 += kTileL) {
        const int t_len = std::min(kTileL, L - t0);

        // Compute logits for all heads across this tile, reusing c_j and k_r_j across 4 heads at a time.
        for (int j = 0; j < t_len; ++j) {
            const float * c_j = c_base + static_cast<size_t>(t0 + j) * dc;
            const float * kr_j = dr > 0 ? kr_base + static_cast<size_t>(t0 + j) * dr : nullptr;

            int h = 0;
            for (; h + 3 < nh; h += 4) {
                float s0, s1, s2, s3;
                detail::dot4_f32(ws.q_abs.data() + static_cast<size_t>(h) * dc,
                                 ws.q_abs.data() + static_cast<size_t>(h + 1) * dc,
                                 ws.q_abs.data() + static_cast<size_t>(h + 2) * dc,
                                 ws.q_abs.data() + static_cast<size_t>(h + 3) * dc,
                                 c_j, dc, s0, s1, s2, s3);
                if (dr > 0) {
                    float r0, r1, r2, r3;
                    detail::dot4_f32(ws.q_rope.data() + static_cast<size_t>(h) * dr,
                                     ws.q_rope.data() + static_cast<size_t>(h + 1) * dr,
                                     ws.q_rope.data() + static_cast<size_t>(h + 2) * dr,
                                     ws.q_rope.data() + static_cast<size_t>(h + 3) * dr,
                                     kr_j, dr, r0, r1, r2, r3);
                    s0 += r0;
                    s1 += r1;
                    s2 += r2;
                    s3 += r3;
                }
                ws.tile_scores[static_cast<size_t>(h) * kTileL + j] = s0 * scale;
                ws.tile_scores[static_cast<size_t>(h + 1) * kTileL + j] = s1 * scale;
                ws.tile_scores[static_cast<size_t>(h + 2) * kTileL + j] = s2 * scale;
                ws.tile_scores[static_cast<size_t>(h + 3) * kTileL + j] = s3 * scale;
            }
            for (; h < nh; ++h) {
                float s = detail::dot_f32(ws.q_abs.data() + static_cast<size_t>(h) * dc, c_j, dc);
                if (dr > 0) {
                    s += detail::dot_f32(ws.q_rope.data() + static_cast<size_t>(h) * dr, kr_j, dr);
                }
                ws.tile_scores[static_cast<size_t>(h) * kTileL + j] = s * scale;
            }
        }

        // Per-head online softmax update & 4-token fused AVX-512 FMA accumulation in latent space
        for (int h = 0; h < nh; ++h) {
            const float * scores = ws.tile_scores.data() + static_cast<size_t>(h) * kTileL;
            float tile_max = scores[0];
            for (int j = 1; j < t_len; ++j) {
                if (scores[j] > tile_max) {
                    tile_max = scores[j];
                }
            }

            const float old_max = ws.run_max[h];
            const float new_max = (tile_max > old_max) ? tile_max : old_max;
            float * u_h = ws.u_latent.data() + static_cast<size_t>(h) * dc;

            if (t0 > 0 && new_max > old_max) {
                const float rescale = std::exp(old_max - new_max);
                ws.run_sum[h] *= rescale;
                detail::scale_f32(u_h, rescale, dc);
            }
            ws.run_max[h] = new_max;

            float tile_sum = 0.0f;
            for (int j = 0; j < t_len; ++j) {
                const float p = std::exp(scores[j] - new_max);
                ws.tile_probs[j] = p;
                tile_sum += p;
            }
            ws.run_sum[h] += tile_sum;

            int j = 0;
            for (; j + 3 < t_len; j += 4) {
                detail::axpy4_f32(u_h,
                                  c_base + static_cast<size_t>(t0 + j) * dc, ws.tile_probs[j],
                                  c_base + static_cast<size_t>(t0 + j + 1) * dc, ws.tile_probs[j + 1],
                                  c_base + static_cast<size_t>(t0 + j + 2) * dc, ws.tile_probs[j + 2],
                                  c_base + static_cast<size_t>(t0 + j + 3) * dc, ws.tile_probs[j + 3],
                                  dc);
            }
            for (; j < t_len; ++j) {
                detail::axpy_f32(u_h, c_base + static_cast<size_t>(t0 + j) * dc,
                                 ws.tile_probs[j], dc);
            }
        }
    }

    // Normalize latent outputs u_tilde_h /= run_sum[h]
    for (int h = 0; h < nh; ++h) {
        const float inv_sum = 1.0f / ws.run_sum[h];
        detail::scale_f32(ws.u_latent.data() + static_cast<size_t>(h) * dc, inv_sum, dc);
    }

    // Step 4: Project absorbed V-O output o_t = sum_h W_h^{O,abs} * u_tilde_h
    std::fill(out, out + dm, 0.0f);
    const size_t wo_abs_stride = static_cast<size_t>(dm) * dc;
    for (int h = 0; h < nh; ++h) {
        detail::gemv_add_f32(W_O_abs + static_cast<size_t>(h) * wo_abs_stride,
                             ws.u_latent.data() + static_cast<size_t>(h) * dc,
                             out, dm, dc);
    }
}

// Naive Full-Decompression MLA Reference Implementation:
// Explicitly decompresses k_{j,h}^C = W_h^{UK} c_j^{KV} and v_{j,h} = W_h^{UV} c_j^{KV}
// for every cached token j and head h, then runs standard two-pass softmax and W_O projection.
// Used to verify mathematical identity (max_abs_err < 1e-5) and benchmark absorbed speedup.
inline void mla_decompressed_decode_step_ref(const MlaConfig & cfg,
                                             const float * h_t,    // [d_model]
                                             const float * W_Q,    // [n_heads, d_head, d_model]
                                             const float * W_UK,   // [n_heads, d_head, d_c]
                                             const float * W_UV,   // [n_heads, d_v, d_c]
                                             const float * W_QR,   // [n_heads, d_rope, d_model]
                                             const float * W_O,    // [d_model, n_heads * d_v]
                                             const MlaAbsorbedCache & cache,
                                             int pos,
                                             float * out,          // [d_model]
                                             bool apply_rope = true,
                                             float rope_theta = 10000.0f) {
    cfg.validate();
    const int L = cache.seq_len();
    if (L <= 0) {
        std::fill(out, out + cfg.d_model, 0.0f);
        return;
    }

    const int nh = cfg.n_heads;
    const int dh = cfg.d_head;
    const int dv = cfg.effective_d_v();
    const int dc = cfg.d_c;
    const int dr = cfg.d_rope;
    const int dm = cfg.d_model;
    const float scale = cfg.effective_scale();

    std::vector<float> q_c(static_cast<size_t>(nh) * dh);
    detail::gemv_f32(W_Q, h_t, q_c.data(), nh * dh, dm);

    std::vector<float> q_r;
    if (dr > 0) {
        q_r.resize(static_cast<size_t>(nh) * dr);
        detail::gemv_f32(W_QR, h_t, q_r.data(), nh * dr, dm);
        if (apply_rope) {
            for (int h = 0; h < nh; ++h) {
                apply_rope_inplace(q_r.data() + static_cast<size_t>(h) * dr, dr, pos, rope_theta);
            }
        }
    }

    std::vector<float> u_concat(static_cast<size_t>(nh) * dv, 0.0f);
    std::vector<float> k_buf(dh);
    std::vector<float> v_buf(dv);
    std::vector<float> scores(L);

    const size_t wuk_stride = static_cast<size_t>(dh) * dc;
    const size_t wuv_stride = static_cast<size_t>(dv) * dc;

    for (int h = 0; h < nh; ++h) {
        const float * q_ch = q_c.data() + static_cast<size_t>(h) * dh;
        const float * q_rh = dr > 0 ? q_r.data() + static_cast<size_t>(h) * dr : nullptr;
        const float * wuk_h = W_UK + static_cast<size_t>(h) * wuk_stride;
        const float * wuv_h = W_UV + static_cast<size_t>(h) * wuv_stride;

        float max_s = -std::numeric_limits<float>::infinity();
        for (int j = 0; j < L; ++j) {
            // Explicitly decompress k_{j,h}^C = W_h^{UK} * c_j^{KV}
            detail::gemv_f32(wuk_h, cache.c_kv_row(j), k_buf.data(), dh, dc);
            float s = detail::dot_f32(q_ch, k_buf.data(), dh);
            if (dr > 0) {
                s += detail::dot_f32(q_rh, cache.k_rope_row(j), dr);
            }
            s *= scale;
            scores[j] = s;
            if (s > max_s) {
                max_s = s;
            }
        }

        double sum_exp = 0.0;
        for (int j = 0; j < L; ++j) {
            scores[j] = std::exp(scores[j] - max_s);
            sum_exp += static_cast<double>(scores[j]);
        }
        const float inv_sum = static_cast<float>(1.0 / sum_exp);

        float * u_h = u_concat.data() + static_cast<size_t>(h) * dv;
        for (int j = 0; j < L; ++j) {
            // Explicitly decompress v_{j,h} = W_h^{UV} * c_j^{KV}
            detail::gemv_f32(wuv_h, cache.c_kv_row(j), v_buf.data(), dv, dc);
            detail::axpy_f32(u_h, v_buf.data(), scores[j] * inv_sum, dv);
        }
    }

    // Standard output projection o_t = W_O * concat_h(u_h)
    detail::gemv_f32(W_O, u_concat.data(), out, dm, nh * dv);
}

// Standard MHA decode reference against materialized full [L, n_heads, d_head/d_v] KV cache
// (for wall-clock & memory-bandwidth comparison against absorbed MLA).
inline void mha_materialized_decode_step_ref(const MlaConfig & cfg,
                                             const float * h_t,          // [d_model]
                                             const float * W_Q,          // [n_heads, d_head, d_model]
                                             const float * W_QR,         // [n_heads, d_rope, d_model]
                                             const float * W_O,          // [d_model, n_heads * d_v]
                                             const float * K_full,       // [n_heads, L, d_head]
                                             const float * V_full,       // [n_heads, L, d_v]
                                             const float * K_rope_full,  // [L, d_rope] (null if d_rope==0)
                                             int L,
                                             int pos,
                                             float * out,
                                             bool apply_rope = true,
                                             float rope_theta = 10000.0f) {
    cfg.validate();
    if (L <= 0) {
        std::fill(out, out + cfg.d_model, 0.0f);
        return;
    }
    const int nh = cfg.n_heads;
    const int dh = cfg.d_head;
    const int dv = cfg.effective_d_v();
    const int dr = cfg.d_rope;
    const int dm = cfg.d_model;
    const float scale = cfg.effective_scale();

    std::vector<float> q_c(static_cast<size_t>(nh) * dh);
    detail::gemv_f32(W_Q, h_t, q_c.data(), nh * dh, dm);

    std::vector<float> q_r;
    if (dr > 0) {
        q_r.resize(static_cast<size_t>(nh) * dr);
        detail::gemv_f32(W_QR, h_t, q_r.data(), nh * dr, dm);
        if (apply_rope) {
            for (int h = 0; h < nh; ++h) {
                apply_rope_inplace(q_r.data() + static_cast<size_t>(h) * dr, dr, pos, rope_theta);
            }
        }
    }

    std::vector<float> u_concat(static_cast<size_t>(nh) * dv, 0.0f);
    std::vector<float> scores(L);
    for (int h = 0; h < nh; ++h) {
        const float * q_ch = q_c.data() + static_cast<size_t>(h) * dh;
        const float * q_rh = dr > 0 ? q_r.data() + static_cast<size_t>(h) * dr : nullptr;
        const float * kh_base = K_full + static_cast<size_t>(h) * L * dh;
        const float * vh_base = V_full + static_cast<size_t>(h) * L * dv;

        float max_s = -std::numeric_limits<float>::infinity();
        for (int j = 0; j < L; ++j) {
            float s = detail::dot_f32(q_ch, kh_base + static_cast<size_t>(j) * dh, dh);
            if (dr > 0) {
                s += detail::dot_f32(q_rh, K_rope_full + static_cast<size_t>(j) * dr, dr);
            }
            s *= scale;
            scores[j] = s;
            if (s > max_s) max_s = s;
        }
        float sum_exp = 0.0f;
        for (int j = 0; j < L; ++j) {
            scores[j] = std::exp(scores[j] - max_s);
            sum_exp += scores[j];
        }
        const float inv_sum = 1.0f / sum_exp;
        float * u_h = u_concat.data() + static_cast<size_t>(h) * dv;
        for (int j = 0; j < L; ++j) {
            detail::axpy_f32(u_h, vh_base + static_cast<size_t>(j) * dv, scores[j] * inv_sum, dv);
        }
    }
    detail::gemv_f32(W_O, u_concat.data(), out, dm, nh * dv);
}

}  // namespace mla
}  // namespace photon
