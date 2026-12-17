#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <thread>
#include <utility>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace photon_vnni {

#if defined(__AVX512VNNI__) && defined(__AVX512F__) && defined(__AVX512BW__)
inline constexpr bool kHasAvx512Vnni = true;
#else
inline constexpr bool kHasAvx512Vnni = false;
#endif

#if defined(__AVX512BF16__) && defined(__AVX512F__)
inline constexpr bool kHasAvx512Bf16 = true;
#else
inline constexpr bool kHasAvx512Bf16 = false;
#endif

#if defined(__AVX512F__)
inline constexpr bool kHasAvx512F = true;
#else
inline constexpr bool kHasAvx512F = false;
#endif

// Reusable caller/thread-local scratchpad so hot-path GEMV / GEMM / LUT / B&B
// calls perform zero heap allocations after warmup.
struct VnniScratchpad {
    std::vector<int8_t> x_q;
    std::vector<float> x_scale;
    std::vector<int32_t> x_bias8;
    std::vector<int8_t> lut_i8;
    std::vector<float> lut_scale;
    std::vector<uint16_t> z_bf16;
    std::vector<float> flatquant_tmp;
    std::vector<float> flatquant_y;
    std::vector<std::pair<int, float>> bnb_candidates;
};

inline VnniScratchpad & default_scratchpad() {
    thread_local VnniScratchpad tls_scratch;
    return tls_scratch;
}

inline int8_t clamp_i8(int32_t v) {
    if (v > 127) return 127;
    if (v < -127) return -127;
    return static_cast<int8_t>(v);
}

inline uint16_t float_to_bf16_rne(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    // Preserve NaN as quiet NaN
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    const uint32_t rounding_bias = 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + rounding_bias) >> 16);
}

inline float bf16_to_float(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// ============================================================================
// 1A. AVX-512 VNNI W4A8 Matrix & GEMV/GEMM (wide-K projections: cols >= rows)
// ============================================================================
//
// Group size = 128 elements -> 64 packed nibble bytes per group:
//   byte b in [0..63]:
//     low  nibble (b & 0x0F): offset-8 unsigned weight u[b]      = q[b] + 8
//     high nibble (b >> 4)  : offset-8 unsigned weight u[64 + b] = q[64 + b] + 8
// A single 512-bit load + mask/shift unpacks all 128 unsigned weights for two
// _mm512_dpbusd_epi32 instructions (64 MACs/instruction).
// Compression vs FP32: 4.0 / (0.5 + 4.0/128) = 7.53x.

struct VnniW4A8Matrix {
    static constexpr int kGroupSize = 128;

    int rows = 0;
    int cols = 0;
    int cols_padded = 0;
    int n_groups = 0;
    std::vector<uint8_t> packed_weights;  // [rows, n_groups, 64]
    std::vector<float> group_scales;      // [rows, n_groups]

    size_t memory_bytes() const {
        return packed_weights.size() * sizeof(uint8_t) +
               group_scales.size() * sizeof(float);
    }

    float compression_ratio() const {
        const size_t fp32_bytes = static_cast<size_t>(rows) * static_cast<size_t>(cols) * sizeof(float);
        const size_t mem = memory_bytes();
        return mem > 0 ? static_cast<float>(fp32_bytes) / static_cast<float>(mem) : 0.0f;
    }

    static VnniW4A8Matrix quantize(const float * weights, int rows, int cols) {
        VnniW4A8Matrix mat;
        mat.rows = rows;
        mat.cols = cols;
        mat.cols_padded = ((cols + kGroupSize - 1) / kGroupSize) * kGroupSize;
        mat.n_groups = mat.cols_padded / kGroupSize;
        mat.packed_weights.assign(
            static_cast<size_t>(rows) * static_cast<size_t>(mat.n_groups) * 64u,
            0x88u);  // u=8 -> q=0 for padded lanes
        mat.group_scales.assign(
            static_cast<size_t>(rows) * static_cast<size_t>(mat.n_groups),
            0.0f);

        for (int r = 0; r < rows; ++r) {
            const float * w_row = weights + static_cast<size_t>(r) * static_cast<size_t>(cols);
            uint8_t * dst_row = mat.packed_weights.data() +
                                static_cast<size_t>(r) * static_cast<size_t>(mat.n_groups) * 64u;
            float * scale_row = mat.group_scales.data() +
                                static_cast<size_t>(r) * static_cast<size_t>(mat.n_groups);

            for (int g = 0; g < mat.n_groups; ++g) {
                const int k0 = g * kGroupSize;
                const int k_end = std::min(k0 + kGroupSize, cols);
                float max_abs = 0.0f;
                for (int k = k0; k < k_end; ++k) {
                    const float a = std::fabs(w_row[k]);
                    if (a > max_abs) max_abs = a;
                }
                float best_scale = max_abs / 7.0f;
                if (max_abs > 0.0f) {
                    double best_err = std::numeric_limits<double>::infinity();
                    constexpr float kAlphas[5] = {0.80f, 0.85f, 0.90f, 0.95f, 1.00f};
                    for (float alpha : kAlphas) {
                        const float cand_scale = (max_abs * alpha) / 7.0f;
                        const float cand_inv = 1.0f / cand_scale;
                        double err = 0.0;
                        for (int k = k0; k < k_end; ++k) {
                            int q = static_cast<int>(std::lrintf(w_row[k] * cand_inv));
                            q = std::max(-7, std::min(7, q));
                            const double d = static_cast<double>(w_row[k]) - static_cast<double>(q) * cand_scale;
                            err += d * d;
                        }
                        if (err < best_err) {
                            best_err = err;
                            best_scale = cand_scale;
                        }
                    }
                }
                const float scale = best_scale;
                scale_row[g] = scale;
                const float inv_scale = scale > 0.0f ? (1.0f / scale) : 0.0f;

                uint8_t * grp_dst = dst_row + static_cast<size_t>(g) * 64u;
                for (int b = 0; b < 64; ++b) {
                    const int idx_lo = k0 + b;
                    const int idx_hi = k0 + 64 + b;
                    int q_lo = 0;
                    int q_hi = 0;
                    if (idx_lo < cols && inv_scale > 0.0f) {
                        q_lo = static_cast<int>(std::lrintf(w_row[idx_lo] * inv_scale));
                        q_lo = std::max(-7, std::min(7, q_lo));
                    }
                    if (idx_hi < cols && inv_scale > 0.0f) {
                        q_hi = static_cast<int>(std::lrintf(w_row[idx_hi] * inv_scale));
                        q_hi = std::max(-7, std::min(7, q_hi));
                    }
                    const uint8_t u_lo = static_cast<uint8_t>(q_lo + 8);
                    const uint8_t u_hi = static_cast<uint8_t>(q_hi + 8);
                    grp_dst[b] = static_cast<uint8_t>((u_hi << 4) | (u_lo & 0x0Fu));
                }
            }
        }
        return mat;
    }
};

inline void quantize_activation_a8_group128(
    const float * x,
    int cols,
    int n_groups,
    int8_t * x_q,
    float * x_scale,
    int32_t * x_bias8) {
    constexpr int G = VnniW4A8Matrix::kGroupSize;
    for (int g = 0; g < n_groups; ++g) {
        const int k0 = g * G;
        const int k_end = std::min(k0 + G, cols);
        float max_abs = 0.0f;
        for (int k = k0; k < k_end; ++k) {
            const float a = std::fabs(x[k]);
            if (a > max_abs) max_abs = a;
        }
        const float scale = max_abs / 127.0f;
        x_scale[g] = scale;
        const float inv_scale = scale > 0.0f ? (1.0f / scale) : 0.0f;

        int32_t sum_q = 0;
        int8_t * dst = x_q + static_cast<size_t>(g) * G;
        for (int b = 0; b < G; ++b) {
            const int k = k0 + b;
            int8_t q = 0;
            if (k < cols && inv_scale > 0.0f) {
                q = clamp_i8(static_cast<int32_t>(std::lrintf(x[k] * inv_scale)));
            }
            dst[b] = q;
            sum_q += static_cast<int32_t>(q);
        }
        x_bias8[g] = sum_q * 8;
    }
}

// Portable scalar W4A8 GEMV (also used for verification & scalar-fallback benchmarks).
inline void vnni_w4a8_gemv_scalar(
    const VnniW4A8Matrix & mat,
    const float * x,
    float * y,
    VnniScratchpad * scratch = nullptr) {
    VnniScratchpad & sp = scratch ? *scratch : default_scratchpad();
    const int n_groups = mat.n_groups;
    const size_t xq_size = static_cast<size_t>(mat.cols_padded);
    if (sp.x_q.size() < xq_size) sp.x_q.resize(xq_size);
    if (sp.x_scale.size() < static_cast<size_t>(n_groups)) sp.x_scale.resize(static_cast<size_t>(n_groups));
    if (sp.x_bias8.size() < static_cast<size_t>(n_groups)) sp.x_bias8.resize(static_cast<size_t>(n_groups));

    quantize_activation_a8_group128(
        x, mat.cols, n_groups, sp.x_q.data(), sp.x_scale.data(), sp.x_bias8.data());

    const int8_t * x_q = sp.x_q.data();
    const float * x_scale = sp.x_scale.data();
    const int32_t * x_bias8 = sp.x_bias8.data();

    for (int r = 0; r < mat.rows; ++r) {
        const uint8_t * w_row = mat.packed_weights.data() +
                                static_cast<size_t>(r) * static_cast<size_t>(n_groups) * 64u;
        const float * s_row = mat.group_scales.data() +
                              static_cast<size_t>(r) * static_cast<size_t>(n_groups);
        float acc_f = 0.0f;
        for (int g = 0; g < n_groups; ++g) {
            const uint8_t * grp = w_row + static_cast<size_t>(g) * 64u;
            const int8_t * x_lo = x_q + static_cast<size_t>(g) * 128u;
            const int8_t * x_hi = x_lo + 64;
            int32_t dot = 0;
            for (int b = 0; b < 64; ++b) {
                const uint8_t p = grp[b];
                dot += static_cast<int32_t>(p & 0x0Fu) * static_cast<int32_t>(x_lo[b]);
                dot += static_cast<int32_t>(p >> 4) * static_cast<int32_t>(x_hi[b]);
            }
            const int32_t centered = dot - x_bias8[g];
            acc_f += (s_row[g] * x_scale[g]) * static_cast<float>(centered);
        }
        y[r] = acc_f;
    }
}

// 4-row unrolled AVX-512 VNNI W4A8 GEMV with portable scalar fallback.
inline void vnni_w4a8_gemv(
    const VnniW4A8Matrix & mat,
    const float * x,
    float * y,
    VnniScratchpad * scratch = nullptr) {
#if defined(__AVX512VNNI__) && defined(__AVX512F__) && defined(__AVX512BW__)
    VnniScratchpad & sp = scratch ? *scratch : default_scratchpad();
    const int n_groups = mat.n_groups;
    const size_t xq_size = static_cast<size_t>(mat.cols_padded);
    if (sp.x_q.size() < xq_size) sp.x_q.resize(xq_size);
    if (sp.x_scale.size() < static_cast<size_t>(n_groups)) sp.x_scale.resize(static_cast<size_t>(n_groups));
    if (sp.x_bias8.size() < static_cast<size_t>(n_groups)) sp.x_bias8.resize(static_cast<size_t>(n_groups));

    quantize_activation_a8_group128(
        x, mat.cols, n_groups, sp.x_q.data(), sp.x_scale.data(), sp.x_bias8.data());

    const int8_t * x_q = sp.x_q.data();
    const float * x_scale = sp.x_scale.data();
    const int32_t * x_bias8 = sp.x_bias8.data();
    const __m512i mask0f = _mm512_set1_epi8(0x0F);
    const size_t row_stride_bytes = static_cast<size_t>(n_groups) * 64u;

    int r = 0;
    for (; r + 3 < mat.rows; r += 4) {
        const uint8_t * w0 = mat.packed_weights.data() + static_cast<size_t>(r + 0) * row_stride_bytes;
        const uint8_t * w1 = mat.packed_weights.data() + static_cast<size_t>(r + 1) * row_stride_bytes;
        const uint8_t * w2 = mat.packed_weights.data() + static_cast<size_t>(r + 2) * row_stride_bytes;
        const uint8_t * w3 = mat.packed_weights.data() + static_cast<size_t>(r + 3) * row_stride_bytes;
        const float * s0 = mat.group_scales.data() + static_cast<size_t>(r + 0) * static_cast<size_t>(n_groups);
        const float * s1 = mat.group_scales.data() + static_cast<size_t>(r + 1) * static_cast<size_t>(n_groups);
        const float * s2 = mat.group_scales.data() + static_cast<size_t>(r + 2) * static_cast<size_t>(n_groups);
        const float * s3 = mat.group_scales.data() + static_cast<size_t>(r + 3) * static_cast<size_t>(n_groups);

        float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;

        for (int g = 0; g < n_groups; ++g) {
            const size_t goff = static_cast<size_t>(g) * 64u;
            if (g + 2 < n_groups) {
                const size_t p_off = static_cast<size_t>(g + 2) * 64u;
                _mm_prefetch(reinterpret_cast<const char *>(w0 + p_off), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char *>(w1 + p_off), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char *>(w2 + p_off), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char *>(w3 + p_off), _MM_HINT_T0);
            }

            const __m512i x_lo = _mm512_loadu_si512(reinterpret_cast<const void *>(x_q + static_cast<size_t>(g) * 128u));
            const __m512i x_hi = _mm512_loadu_si512(reinterpret_cast<const void *>(x_q + static_cast<size_t>(g) * 128u + 64u));
            const int32_t bias = x_bias8[g];
            const float sx = x_scale[g];

            const __m512i p0 = _mm512_loadu_si512(reinterpret_cast<const void *>(w0 + goff));
            const __m512i p1 = _mm512_loadu_si512(reinterpret_cast<const void *>(w1 + goff));
            const __m512i p2 = _mm512_loadu_si512(reinterpret_cast<const void *>(w2 + goff));
            const __m512i p3 = _mm512_loadu_si512(reinterpret_cast<const void *>(w3 + goff));

            __m512i a0 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_and_si512(p0, mask0f), x_lo);
            __m512i a1 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_and_si512(p1, mask0f), x_lo);
            __m512i a2 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_and_si512(p2, mask0f), x_lo);
            __m512i a3 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_and_si512(p3, mask0f), x_lo);

            a0 = _mm512_dpbusd_epi32(a0, _mm512_and_si512(_mm512_srli_epi16(p0, 4), mask0f), x_hi);
            a1 = _mm512_dpbusd_epi32(a1, _mm512_and_si512(_mm512_srli_epi16(p1, 4), mask0f), x_hi);
            a2 = _mm512_dpbusd_epi32(a2, _mm512_and_si512(_mm512_srli_epi16(p2, 4), mask0f), x_hi);
            a3 = _mm512_dpbusd_epi32(a3, _mm512_and_si512(_mm512_srli_epi16(p3, 4), mask0f), x_hi);

            sum0 += (s0[g] * sx) * static_cast<float>(_mm512_reduce_add_epi32(a0) - bias);
            sum1 += (s1[g] * sx) * static_cast<float>(_mm512_reduce_add_epi32(a1) - bias);
            sum2 += (s2[g] * sx) * static_cast<float>(_mm512_reduce_add_epi32(a2) - bias);
            sum3 += (s3[g] * sx) * static_cast<float>(_mm512_reduce_add_epi32(a3) - bias);
        }

        y[r + 0] = sum0;
        y[r + 1] = sum1;
        y[r + 2] = sum2;
        y[r + 3] = sum3;
    }

    for (; r < mat.rows; ++r) {
        const uint8_t * w0 = mat.packed_weights.data() + static_cast<size_t>(r) * row_stride_bytes;
        const float * s0 = mat.group_scales.data() + static_cast<size_t>(r) * static_cast<size_t>(n_groups);
        float sum0 = 0.0f;
        for (int g = 0; g < n_groups; ++g) {
            const __m512i x_lo = _mm512_loadu_si512(reinterpret_cast<const void *>(x_q + static_cast<size_t>(g) * 128u));
            const __m512i x_hi = _mm512_loadu_si512(reinterpret_cast<const void *>(x_q + static_cast<size_t>(g) * 128u + 64u));
            const __m512i p0 = _mm512_loadu_si512(reinterpret_cast<const void *>(w0 + static_cast<size_t>(g) * 64u));
            __m512i a0 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_and_si512(p0, mask0f), x_lo);
            a0 = _mm512_dpbusd_epi32(a0, _mm512_and_si512(_mm512_srli_epi16(p0, 4), mask0f), x_hi);
            sum0 += (s0[g] * x_scale[g]) * static_cast<float>(_mm512_reduce_add_epi32(a0) - x_bias8[g]);
        }
        y[r] = sum0;
    }
#else
    vnni_w4a8_gemv_scalar(mat, x, y, scratch);
#endif
}

// Batched Multi-Vector VNNI W4A8 GEMM (M = 4..16, general M >= 1).
// Amortizes weight nibble loads & unpacking across up to 8 activation vectors
// simultaneously while preserving bit-exact parity (max_diff == 0.0f) vs M
// single-vector vnni_w4a8_gemv calls.
inline void vnni_w4a8_gemm_batch(
    const VnniW4A8Matrix & mat,
    const float * X,  // [M, cols]
    int M,
    float * Y,        // [M, rows]
    VnniScratchpad * scratch = nullptr) {
    if (M <= 0) return;
    if (M == 1) {
        vnni_w4a8_gemv(mat, X, Y, scratch);
        return;
    }

    VnniScratchpad & sp = scratch ? *scratch : default_scratchpad();
    const int n_groups = mat.n_groups;
    const size_t xq_stride = static_cast<size_t>(mat.cols_padded);
    const size_t total_xq = static_cast<size_t>(M) * xq_stride;
    const size_t total_g = static_cast<size_t>(M) * static_cast<size_t>(n_groups);
    if (sp.x_q.size() < total_xq) sp.x_q.resize(total_xq);
    if (sp.x_scale.size() < total_g) sp.x_scale.resize(total_g);
    if (sp.x_bias8.size() < total_g) sp.x_bias8.resize(total_g);

    for (int m = 0; m < M; ++m) {
        quantize_activation_a8_group128(
            X + static_cast<size_t>(m) * static_cast<size_t>(mat.cols),
            mat.cols,
            n_groups,
            sp.x_q.data() + static_cast<size_t>(m) * xq_stride,
            sp.x_scale.data() + static_cast<size_t>(m) * static_cast<size_t>(n_groups),
            sp.x_bias8.data() + static_cast<size_t>(m) * static_cast<size_t>(n_groups));
    }

    const size_t row_stride_bytes = static_cast<size_t>(n_groups) * 64u;

#if defined(__AVX512VNNI__) && defined(__AVX512F__) && defined(__AVX512BW__)
    const __m512i mask0f = _mm512_set1_epi8(0x0F);

    for (int m0 = 0; m0 < M; m0 += 4) {
        const int mb = std::min(4, M - m0);
        int r = 0;
        if (mb == 4) {
            const int8_t * x0_base = sp.x_q.data() + static_cast<size_t>(m0 + 0) * xq_stride;
            const int8_t * x1_base = sp.x_q.data() + static_cast<size_t>(m0 + 1) * xq_stride;
            const int8_t * x2_base = sp.x_q.data() + static_cast<size_t>(m0 + 2) * xq_stride;
            const int8_t * x3_base = sp.x_q.data() + static_cast<size_t>(m0 + 3) * xq_stride;
            const float * sx0 = sp.x_scale.data() + static_cast<size_t>(m0 + 0) * static_cast<size_t>(n_groups);
            const float * sx1 = sp.x_scale.data() + static_cast<size_t>(m0 + 1) * static_cast<size_t>(n_groups);
            const float * sx2 = sp.x_scale.data() + static_cast<size_t>(m0 + 2) * static_cast<size_t>(n_groups);
            const float * sx3 = sp.x_scale.data() + static_cast<size_t>(m0 + 3) * static_cast<size_t>(n_groups);
            const int32_t * b0 = sp.x_bias8.data() + static_cast<size_t>(m0 + 0) * static_cast<size_t>(n_groups);
            const int32_t * b1 = sp.x_bias8.data() + static_cast<size_t>(m0 + 1) * static_cast<size_t>(n_groups);
            const int32_t * b2 = sp.x_bias8.data() + static_cast<size_t>(m0 + 2) * static_cast<size_t>(n_groups);
            const int32_t * b3 = sp.x_bias8.data() + static_cast<size_t>(m0 + 3) * static_cast<size_t>(n_groups);

            for (; r + 1 < mat.rows; r += 2) {
                const uint8_t * wr0 = mat.packed_weights.data() + static_cast<size_t>(r + 0) * row_stride_bytes;
                const uint8_t * wr1 = mat.packed_weights.data() + static_cast<size_t>(r + 1) * row_stride_bytes;
                const float * sr0 = mat.group_scales.data() + static_cast<size_t>(r + 0) * static_cast<size_t>(n_groups);
                const float * sr1 = mat.group_scales.data() + static_cast<size_t>(r + 1) * static_cast<size_t>(n_groups);

                float s00 = 0.0f, s01 = 0.0f, s02 = 0.0f, s03 = 0.0f;
                float s10 = 0.0f, s11 = 0.0f, s12 = 0.0f, s13 = 0.0f;

                for (int g = 0; g < n_groups; ++g) {
                    const size_t goff = static_cast<size_t>(g) * 64u;
                    const size_t xoff = static_cast<size_t>(g) * 128u;
                    if (g + 2 < n_groups) {
                        _mm_prefetch(reinterpret_cast<const char *>(wr0 + static_cast<size_t>(g + 2) * 64u), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char *>(wr1 + static_cast<size_t>(g + 2) * 64u), _MM_HINT_T0);
                    }

                    const __m512i p0 = _mm512_loadu_si512(reinterpret_cast<const void *>(wr0 + goff));
                    const __m512i p1 = _mm512_loadu_si512(reinterpret_cast<const void *>(wr1 + goff));
                    const __m512i w0_lo = _mm512_and_si512(p0, mask0f);
                    const __m512i w0_hi = _mm512_and_si512(_mm512_srli_epi16(p0, 4), mask0f);
                    const __m512i w1_lo = _mm512_and_si512(p1, mask0f);
                    const __m512i w1_hi = _mm512_and_si512(_mm512_srli_epi16(p1, 4), mask0f);

                    const __m512i x0_lo = _mm512_loadu_si512(reinterpret_cast<const void *>(x0_base + xoff));
                    const __m512i x0_hi = _mm512_loadu_si512(reinterpret_cast<const void *>(x0_base + xoff + 64u));
                    const __m512i x1_lo = _mm512_loadu_si512(reinterpret_cast<const void *>(x1_base + xoff));
                    const __m512i x1_hi = _mm512_loadu_si512(reinterpret_cast<const void *>(x1_base + xoff + 64u));
                    const __m512i x2_lo = _mm512_loadu_si512(reinterpret_cast<const void *>(x2_base + xoff));
                    const __m512i x2_hi = _mm512_loadu_si512(reinterpret_cast<const void *>(x2_base + xoff + 64u));
                    const __m512i x3_lo = _mm512_loadu_si512(reinterpret_cast<const void *>(x3_base + xoff));
                    const __m512i x3_hi = _mm512_loadu_si512(reinterpret_cast<const void *>(x3_base + xoff + 64u));

                    __m512i a00 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w0_lo, x0_lo);
                    __m512i a01 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w0_lo, x1_lo);
                    __m512i a02 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w0_lo, x2_lo);
                    __m512i a03 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w0_lo, x3_lo);
                    __m512i a10 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w1_lo, x0_lo);
                    __m512i a11 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w1_lo, x1_lo);
                    __m512i a12 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w1_lo, x2_lo);
                    __m512i a13 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w1_lo, x3_lo);

                    a00 = _mm512_dpbusd_epi32(a00, w0_hi, x0_hi);
                    a01 = _mm512_dpbusd_epi32(a01, w0_hi, x1_hi);
                    a02 = _mm512_dpbusd_epi32(a02, w0_hi, x2_hi);
                    a03 = _mm512_dpbusd_epi32(a03, w0_hi, x3_hi);
                    a10 = _mm512_dpbusd_epi32(a10, w1_hi, x0_hi);
                    a11 = _mm512_dpbusd_epi32(a11, w1_hi, x1_hi);
                    a12 = _mm512_dpbusd_epi32(a12, w1_hi, x2_hi);
                    a13 = _mm512_dpbusd_epi32(a13, w1_hi, x3_hi);

                    const float sw0 = sr0[g];
                    const float sw1 = sr1[g];
                    s00 += (sw0 * sx0[g]) * static_cast<float>(_mm512_reduce_add_epi32(a00) - b0[g]);
                    s01 += (sw0 * sx1[g]) * static_cast<float>(_mm512_reduce_add_epi32(a01) - b1[g]);
                    s02 += (sw0 * sx2[g]) * static_cast<float>(_mm512_reduce_add_epi32(a02) - b2[g]);
                    s03 += (sw0 * sx3[g]) * static_cast<float>(_mm512_reduce_add_epi32(a03) - b3[g]);
                    s10 += (sw1 * sx0[g]) * static_cast<float>(_mm512_reduce_add_epi32(a10) - b0[g]);
                    s11 += (sw1 * sx1[g]) * static_cast<float>(_mm512_reduce_add_epi32(a11) - b1[g]);
                    s12 += (sw1 * sx2[g]) * static_cast<float>(_mm512_reduce_add_epi32(a12) - b2[g]);
                    s13 += (sw1 * sx3[g]) * static_cast<float>(_mm512_reduce_add_epi32(a13) - b3[g]);
                }

                Y[static_cast<size_t>(m0 + 0) * static_cast<size_t>(mat.rows) + static_cast<size_t>(r + 0)] = s00;
                Y[static_cast<size_t>(m0 + 1) * static_cast<size_t>(mat.rows) + static_cast<size_t>(r + 0)] = s01;
                Y[static_cast<size_t>(m0 + 2) * static_cast<size_t>(mat.rows) + static_cast<size_t>(r + 0)] = s02;
                Y[static_cast<size_t>(m0 + 3) * static_cast<size_t>(mat.rows) + static_cast<size_t>(r + 0)] = s03;
                Y[static_cast<size_t>(m0 + 0) * static_cast<size_t>(mat.rows) + static_cast<size_t>(r + 1)] = s10;
                Y[static_cast<size_t>(m0 + 1) * static_cast<size_t>(mat.rows) + static_cast<size_t>(r + 1)] = s11;
                Y[static_cast<size_t>(m0 + 2) * static_cast<size_t>(mat.rows) + static_cast<size_t>(r + 1)] = s12;
                Y[static_cast<size_t>(m0 + 3) * static_cast<size_t>(mat.rows) + static_cast<size_t>(r + 1)] = s13;
            }
        }
        for (; r < mat.rows; ++r) {
            const uint8_t * w_row = mat.packed_weights.data() + static_cast<size_t>(r) * row_stride_bytes;
            const float * s_row = mat.group_scales.data() + static_cast<size_t>(r) * static_cast<size_t>(n_groups);

            float sums[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int g = 0; g < n_groups; ++g) {
                const size_t goff = static_cast<size_t>(g) * 64u;
                const __m512i p = _mm512_loadu_si512(reinterpret_cast<const void *>(w_row + goff));
                const __m512i w_lo = _mm512_and_si512(p, mask0f);
                const __m512i w_hi = _mm512_and_si512(_mm512_srli_epi16(p, 4), mask0f);
                const float sw = s_row[g];

                for (int j = 0; j < mb; ++j) {
                    const int m = m0 + j;
                    const int8_t * xm = sp.x_q.data() + static_cast<size_t>(m) * xq_stride + static_cast<size_t>(g) * 128u;
                    const __m512i x_lo = _mm512_loadu_si512(reinterpret_cast<const void *>(xm));
                    const __m512i x_hi = _mm512_loadu_si512(reinterpret_cast<const void *>(xm + 64));
                    __m512i acc = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w_lo, x_lo);
                    acc = _mm512_dpbusd_epi32(acc, w_hi, x_hi);
                    const int32_t dot = _mm512_reduce_add_epi32(acc) -
                                        sp.x_bias8[static_cast<size_t>(m) * static_cast<size_t>(n_groups) + static_cast<size_t>(g)];
                    const float sx = sp.x_scale[static_cast<size_t>(m) * static_cast<size_t>(n_groups) + static_cast<size_t>(g)];
                    sums[j] += (sw * sx) * static_cast<float>(dot);
                }
            }
            for (int j = 0; j < mb; ++j) {
                Y[static_cast<size_t>(m0 + j) * static_cast<size_t>(mat.rows) + static_cast<size_t>(r)] = sums[j];
            }
        }
    }
#else
    for (int r = 0; r < mat.rows; ++r) {
        const uint8_t * w_row = mat.packed_weights.data() + static_cast<size_t>(r) * row_stride_bytes;
        const float * s_row = mat.group_scales.data() + static_cast<size_t>(r) * static_cast<size_t>(n_groups);
        for (int m = 0; m < M; ++m) {
            Y[static_cast<size_t>(m) * static_cast<size_t>(mat.rows) + static_cast<size_t>(r)] = 0.0f;
        }
        for (int g = 0; g < n_groups; ++g) {
            const uint8_t * grp = w_row + static_cast<size_t>(g) * 64u;
            const float sw = s_row[g];
            for (int m = 0; m < M; ++m) {
                const int8_t * x_lo = sp.x_q.data() + static_cast<size_t>(m) * xq_stride + static_cast<size_t>(g) * 128u;
                const int8_t * x_hi = x_lo + 64;
                int32_t dot = 0;
                for (int b = 0; b < 64; ++b) {
                    const uint8_t p = grp[b];
                    dot += static_cast<int32_t>(p & 0x0Fu) * static_cast<int32_t>(x_lo[b]);
                    dot += static_cast<int32_t>(p >> 4) * static_cast<int32_t>(x_hi[b]);
                }
                const size_t mg = static_cast<size_t>(m) * static_cast<size_t>(n_groups) + static_cast<size_t>(g);
                Y[static_cast<size_t>(m) * static_cast<size_t>(mat.rows) + static_cast<size_t>(r)] +=
                    (sw * sp.x_scale[mg]) * static_cast<float>(dot - sp.x_bias8[mg]);
            }
        }
    }
#endif
}

// ============================================================================
// 1B. Int8 T-MAC LUT-16 Matrix & GEMV/GEMM (tall-narrow projections: rows > cols)
// ============================================================================
//
// Bipolar 4-bit mid-riser quantization:
//   q = 2*u - 15 in {-15, -13, ..., -1, +1, ..., +13, +15}
//   q = sum_{b=0..3} 2^b * (2 * ((u >> b) & 1) - 1)
//
// Layout: 32-row tiles (two 16-row interleaved blocks per 64-byte ZMM load):
//   For tile t (rows r0..r0+31) and 4-col group g:
//     byte (4*rl + b) for rl in [0..15], b in [0..3]:
//       low  nibble: 4-bit LUT index for row (r0 + rl),      bit-plane b
//       high nibble: 4-bit LUT index for row (r0 + 16 + rl), bit-plane b
//
// Inner loop per 32 rows & group g:
//   lut_bcast = _mm512_broadcast_i32x4(lut_i8[g])
//   v_lo = _mm512_shuffle_epi8(lut_bcast, lo)
//   acc_lo = _mm512_dpbusd_epi32(acc_lo, [1,2,4,8], v_lo)  // 16 rows x 4 bit-planes in 1 op!

struct TMacQ4VnniMatrix {
    static constexpr int kGroupSize = 4;
    static constexpr int kRowTile = 32;
    static constexpr int kGroupsPerScaleBlock = 16;  // 64 cols per scale block -> 7.11x compression, cos > 0.996

    int rows = 0;
    int cols = 0;
    int rows_padded = 0;
    int cols_padded = 0;
    int n_groups = 0;
    int n_row_tiles = 0;
    int n_scale_blocks = 0;
    std::vector<uint8_t> packed_indices;  // [n_row_tiles, n_groups, 64]
    std::vector<float> block_scales;      // [n_row_tiles, n_scale_blocks, 32]

    size_t memory_bytes() const {
        return packed_indices.size() * sizeof(uint8_t) +
               block_scales.size() * sizeof(float);
    }

    float compression_ratio() const {
        const size_t fp32_bytes = static_cast<size_t>(rows) * static_cast<size_t>(cols) * sizeof(float);
        const size_t mem = memory_bytes();
        return mem > 0 ? static_cast<float>(fp32_bytes) / static_cast<float>(mem) : 0.0f;
    }

    static TMacQ4VnniMatrix quantize(const float * weights, int rows, int cols) {
        TMacQ4VnniMatrix mat;
        mat.rows = rows;
        mat.cols = cols;
        mat.rows_padded = ((rows + kRowTile - 1) / kRowTile) * kRowTile;
        mat.cols_padded = ((cols + kGroupSize - 1) / kGroupSize) * kGroupSize;
        mat.n_groups = mat.cols_padded / kGroupSize;
        mat.n_row_tiles = mat.rows_padded / kRowTile;
        mat.n_scale_blocks = std::max(1, (mat.n_groups + kGroupsPerScaleBlock - 1) / kGroupsPerScaleBlock);
        mat.packed_indices.assign(
            static_cast<size_t>(mat.n_row_tiles) * static_cast<size_t>(mat.n_groups) * 64u,
            0u);
        mat.block_scales.assign(
            static_cast<size_t>(mat.n_row_tiles) * static_cast<size_t>(mat.n_scale_blocks) * 32u,
            0.0f);

        constexpr int kColsPerScaleBlock = kGroupsPerScaleBlock * kGroupSize;
        std::vector<uint8_t> u_mat(static_cast<size_t>(mat.rows_padded) * static_cast<size_t>(mat.cols_padded), 0u);

        for (int r = 0; r < rows; ++r) {
            const int t = r / kRowTile;
            const int rl_in_tile = r % kRowTile;
            const float * w_row = weights + static_cast<size_t>(r) * static_cast<size_t>(cols);
            uint8_t * u_row = u_mat.data() + static_cast<size_t>(r) * static_cast<size_t>(mat.cols_padded);

            for (int sb = 0; sb < mat.n_scale_blocks; ++sb) {
                const int k0 = sb * kColsPerScaleBlock;
                const int k_end = std::min(k0 + kColsPerScaleBlock, cols);
                float max_abs = 0.0f;
                for (int k = k0; k < k_end; ++k) {
                    const float a = std::fabs(w_row[k]);
                    if (a > max_abs) max_abs = a;
                }
                float best_scale = max_abs / 15.0f;
                if (max_abs > 0.0f) {
                    double best_err = std::numeric_limits<double>::infinity();
                    constexpr float kAlphas[8] = {0.65f, 0.70f, 0.75f, 0.80f, 0.85f, 0.90f, 0.95f, 1.00f};
                    for (float alpha : kAlphas) {
                        const float cand_scale = (max_abs * alpha) / 15.0f;
                        const float cand_inv = 1.0f / cand_scale;
                        double err = 0.0;
                        for (int k = k0; k < k_end; ++k) {
                            int u = static_cast<int>(std::lrintf((w_row[k] * cand_inv + 15.0f) * 0.5f));
                            u = std::max(0, std::min(15, u));
                            const double d = static_cast<double>(w_row[k]) - static_cast<double>(2 * u - 15) * cand_scale;
                            err += d * d;
                        }
                        if (err < best_err) {
                            best_err = err;
                            best_scale = cand_scale;
                        }
                    }
                }
                const float scale = best_scale;
                mat.block_scales[(static_cast<size_t>(t) * static_cast<size_t>(mat.n_scale_blocks) + static_cast<size_t>(sb)) * 32u +
                                 static_cast<size_t>(rl_in_tile)] = scale;
                const float inv_scale = scale > 0.0f ? (1.0f / scale) : 0.0f;

                for (int k = k0; k < k_end; ++k) {
                    int u = 0;
                    if (inv_scale > 0.0f) {
                        u = static_cast<int>(std::lrintf((w_row[k] * inv_scale + 15.0f) * 0.5f));
                        u = std::max(0, std::min(15, u));
                    }
                    u_row[k] = static_cast<uint8_t>(u);
                }
            }
        }

        // Pack into 32-row tiles x n_groups x 64 bytes (16-row low nibble + 16-row high nibble).
        for (int t = 0; t < mat.n_row_tiles; ++t) {
            const int r0 = t * kRowTile;
            uint8_t * tile_dst = mat.packed_indices.data() +
                                 static_cast<size_t>(t) * static_cast<size_t>(mat.n_groups) * 64u;
            for (int g = 0; g < mat.n_groups; ++g) {
                const int k0 = g * kGroupSize;
                uint8_t * grp_dst = tile_dst + static_cast<size_t>(g) * 64u;
                for (int rl = 0; rl < 16; ++rl) {
                    const uint8_t * u_lo_row = u_mat.data() + static_cast<size_t>(r0 + rl) * static_cast<size_t>(mat.cols_padded) + k0;
                    const uint8_t * u_hi_row = u_mat.data() + static_cast<size_t>(r0 + 16 + rl) * static_cast<size_t>(mat.cols_padded) + k0;
                    for (int b = 0; b < 4; ++b) {
                        uint8_t idx_lo = 0;
                        uint8_t idx_hi = 0;
                        for (int s = 0; s < 4; ++s) {
                            idx_lo |= static_cast<uint8_t>(((u_lo_row[s] >> b) & 1u) << s);
                            idx_hi |= static_cast<uint8_t>(((u_hi_row[s] >> b) & 1u) << s);
                        }
                        grp_dst[rl * 4 + b] = static_cast<uint8_t>((idx_hi << 4) | (idx_lo & 0x0Fu));
                    }
                }
            }
        }
        return mat;
    }
};

// Build shared-scale int8 LUT-16 table from activation x[0..cols-1].
// Uses AVX-512 masked-add + _mm512_cvtepi32_epi8 when available, with portable scalar fallback.
inline void build_tmac_lut16_i8_from_max_l1(
    const float * x,
    int cols,
    int n_groups,
    float max_l1,
    int8_t * lut_i8,
    float * out_scale) {
    const float scale = max_l1 / 127.0f;
    *out_scale = scale;
    const float inv_scale = scale > 0.0f ? (1.0f / scale) : 0.0f;

#if defined(__AVX512F__)
    const __m512 v_inv = _mm512_set1_ps(inv_scale);
    const __m512 v_max127 = _mm512_set1_ps(127.0f);
    const __m512 v_min127 = _mm512_set1_ps(-127.0f);
    for (int g = 0; g < n_groups; ++g) {
        const int k0 = g * 4;
        const float a0 = (k0 + 0 < cols) ? x[k0 + 0] : 0.0f;
        const float a1 = (k0 + 1 < cols) ? x[k0 + 1] : 0.0f;
        const float a2 = (k0 + 2 < cols) ? x[k0 + 2] : 0.0f;
        const float a3 = (k0 + 3 < cols) ? x[k0 + 3] : 0.0f;

        const __m512 va0_p = _mm512_set1_ps(a0);
        const __m512 va0_n = _mm512_set1_ps(-a0);
        const __m512 va1 = _mm512_set1_ps(a1);
        const __m512 va2 = _mm512_set1_ps(a2);
        const __m512 va3 = _mm512_set1_ps(a3);

        __m512 lut = _mm512_mask_blend_ps(0xAAAAu, va0_n, va0_p);
        lut = _mm512_mask_add_ps(_mm512_sub_ps(lut, va1), 0xCCCCu, lut, va1);
        lut = _mm512_mask_add_ps(_mm512_sub_ps(lut, va2), 0xF0F0u, lut, va2);
        lut = _mm512_mask_add_ps(_mm512_sub_ps(lut, va3), 0xFF00u, lut, va3);

        const __m512 scaled = _mm512_mul_ps(lut, v_inv);
        const __m512 clamped = _mm512_max_ps(v_min127, _mm512_min_ps(v_max127, scaled));
        const __m512i i32 = _mm512_cvtps_epi32(clamped);
        const __m128i i8 = _mm512_cvtepi32_epi8(i32);
        _mm_storeu_si128(reinterpret_cast<__m128i *>(lut_i8 + static_cast<size_t>(g) * 16u), i8);
    }
#else
    for (int g = 0; g < n_groups; ++g) {
        const int k0 = g * 4;
        const float a0 = (k0 + 0 < cols) ? x[k0 + 0] : 0.0f;
        const float a1 = (k0 + 1 < cols) ? x[k0 + 1] : 0.0f;
        const float a2 = (k0 + 2 < cols) ? x[k0 + 2] : 0.0f;
        const float a3 = (k0 + 3 < cols) ? x[k0 + 3] : 0.0f;
        int8_t * dst = lut_i8 + static_cast<size_t>(g) * 16u;
        for (int idx = 0; idx < 16; ++idx) {
            const float s = ((idx & 1) ? a0 : -a0) +
                            ((idx & 2) ? a1 : -a1) +
                            ((idx & 4) ? a2 : -a2) +
                            ((idx & 8) ? a3 : -a3);
            dst[idx] = clamp_i8(static_cast<int32_t>(std::lrintf(s * inv_scale)));
        }
    }
#endif
}

inline void build_tmac_lut16_i8(
    const float * x,
    int cols,
    int n_groups,
    int8_t * lut_i8,
    float * out_scale) {
    float max_l1 = 0.0f;
    for (int g = 0; g < n_groups; ++g) {
        const int k0 = g * 4;
        const float l1 =
            ((k0 + 0 < cols) ? std::fabs(x[k0 + 0]) : 0.0f) +
            ((k0 + 1 < cols) ? std::fabs(x[k0 + 1]) : 0.0f) +
            ((k0 + 2 < cols) ? std::fabs(x[k0 + 2]) : 0.0f) +
            ((k0 + 3 < cols) ? std::fabs(x[k0 + 3]) : 0.0f);
        if (l1 > max_l1) max_l1 = l1;
    }
    build_tmac_lut16_i8_from_max_l1(x, cols, n_groups, max_l1, lut_i8, out_scale);
}

inline void tmac_q4_vnni_gemv_scalar(
    const TMacQ4VnniMatrix & mat,
    const float * x,
    float * y,
    VnniScratchpad * scratch = nullptr) {
    VnniScratchpad & sp = scratch ? *scratch : default_scratchpad();
    const size_t lut_bytes = static_cast<size_t>(mat.n_groups) * 16u;
    if (sp.lut_i8.size() < lut_bytes) sp.lut_i8.resize(lut_bytes);
    float lut_scale = 0.0f;
    build_tmac_lut16_i8(x, mat.cols, mat.n_groups, sp.lut_i8.data(), &lut_scale);

    const int8_t * lut = sp.lut_i8.data();
    constexpr int kBitWeights[4] = {1, 2, 4, 8};

    for (int t = 0; t < mat.n_row_tiles; ++t) {
        const int r0 = t * TMacQ4VnniMatrix::kRowTile;
        const uint8_t * tile_ptr = mat.packed_indices.data() +
                                   static_cast<size_t>(t) * static_cast<size_t>(mat.n_groups) * 64u;
        float out[32] = {};
        for (int sb = 0; sb < mat.n_scale_blocks; ++sb) {
            const int g0 = sb * TMacQ4VnniMatrix::kGroupsPerScaleBlock;
            const int g_end = std::min(g0 + TMacQ4VnniMatrix::kGroupsPerScaleBlock, mat.n_groups);
            int32_t acc[32] = {};
            for (int g = g0; g < g_end; ++g) {
                const uint8_t * grp = tile_ptr + static_cast<size_t>(g) * 64u;
                const int8_t * lut_g = lut + static_cast<size_t>(g) * 16u;
                for (int rl = 0; rl < 16; ++rl) {
                    for (int b = 0; b < 4; ++b) {
                        const uint8_t p = grp[rl * 4 + b];
                        acc[rl] += kBitWeights[b] * static_cast<int32_t>(lut_g[p & 0x0Fu]);
                        acc[16 + rl] += kBitWeights[b] * static_cast<int32_t>(lut_g[p >> 4]);
                    }
                }
            }
            const float * s_blk = mat.block_scales.data() +
                                  (static_cast<size_t>(t) * static_cast<size_t>(mat.n_scale_blocks) + static_cast<size_t>(sb)) * 32u;
            for (int rl = 0; rl < 32; ++rl) {
                out[rl] += static_cast<float>(acc[rl]) * (s_blk[rl] * lut_scale);
            }
        }
        const int r_lim = std::min(32, mat.rows - r0);
        for (int rl = 0; rl < r_lim; ++rl) {
            y[r0 + rl] = out[rl];
        }
    }
}

inline void tmac_q4_vnni_gemv(
    const TMacQ4VnniMatrix & mat,
    const float * x,
    float * y,
    VnniScratchpad * scratch = nullptr) {
#if defined(__AVX512VNNI__) && defined(__AVX512F__) && defined(__AVX512BW__)
    VnniScratchpad & sp = scratch ? *scratch : default_scratchpad();
    const size_t lut_bytes = static_cast<size_t>(mat.n_groups) * 16u;
    if (sp.lut_i8.size() < lut_bytes) sp.lut_i8.resize(lut_bytes);
    float lut_scale = 0.0f;
    build_tmac_lut16_i8(x, mat.cols, mat.n_groups, sp.lut_i8.data(), &lut_scale);

    const int8_t * lut = sp.lut_i8.data();
    const __m512i mask0f = _mm512_set1_epi8(0x0F);
    const __m512i bit_weights = _mm512_set1_epi32(0x08040201);  // bytes [1, 2, 4, 8]
    const __m512 v_lut_scale = _mm512_set1_ps(lut_scale);

    for (int t = 0; t < mat.n_row_tiles; ++t) {
        const int r0 = t * TMacQ4VnniMatrix::kRowTile;
        const uint8_t * tile_ptr = mat.packed_indices.data() +
                                   static_cast<size_t>(t) * static_cast<size_t>(mat.n_groups) * 64u;
        __m512 out_lo = _mm512_setzero_ps();
        __m512 out_hi = _mm512_setzero_ps();

        for (int sb = 0; sb < mat.n_scale_blocks; ++sb) {
            const int g0 = sb * TMacQ4VnniMatrix::kGroupsPerScaleBlock;
            const int g_end = std::min(g0 + TMacQ4VnniMatrix::kGroupsPerScaleBlock, mat.n_groups);
            __m512i acc_lo = _mm512_setzero_si512();
            __m512i acc_hi = _mm512_setzero_si512();

            for (int g = g0; g < g_end; ++g) {
                const __m128i lut128 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(lut + static_cast<size_t>(g) * 16u));
                const __m512i lut_bcast = _mm512_broadcast_i32x4(lut128);
                const __m512i packed = _mm512_loadu_si512(reinterpret_cast<const void *>(tile_ptr + static_cast<size_t>(g) * 64u));

                const __m512i lo = _mm512_and_si512(packed, mask0f);
                const __m512i hi = _mm512_and_si512(_mm512_srli_epi16(packed, 4), mask0f);

                acc_lo = _mm512_dpbusd_epi32(acc_lo, bit_weights, _mm512_shuffle_epi8(lut_bcast, lo));
                acc_hi = _mm512_dpbusd_epi32(acc_hi, bit_weights, _mm512_shuffle_epi8(lut_bcast, hi));
            }

            const float * s_blk = mat.block_scales.data() +
                                  (static_cast<size_t>(t) * static_cast<size_t>(mat.n_scale_blocks) + static_cast<size_t>(sb)) * 32u;
            const __m512 s_lo = _mm512_mul_ps(_mm512_loadu_ps(s_blk), v_lut_scale);
            const __m512 s_hi = _mm512_mul_ps(_mm512_loadu_ps(s_blk + 16), v_lut_scale);
            out_lo = _mm512_add_ps(out_lo, _mm512_mul_ps(_mm512_cvtepi32_ps(acc_lo), s_lo));
            out_hi = _mm512_add_ps(out_hi, _mm512_mul_ps(_mm512_cvtepi32_ps(acc_hi), s_hi));
        }

        if (r0 + 32 <= mat.rows) {
            _mm512_storeu_ps(y + r0, out_lo);
            _mm512_storeu_ps(y + r0 + 16, out_hi);
        } else {
            alignas(64) float tmp[32];
            _mm512_store_ps(tmp, out_lo);
            _mm512_store_ps(tmp + 16, out_hi);
            const int rem = mat.rows - r0;
            std::memcpy(y + r0, tmp, static_cast<size_t>(rem) * sizeof(float));
        }
    }
#else
    tmac_q4_vnni_gemv_scalar(mat, x, y, scratch);
#endif
}

// Batched Multi-Vector T-MAC LUT-16 GEMM (M = 4..16, general M >= 1).
// Amortizes 32-row nibble loads & unpacking across up to 8 activation vectors
// in 16 ZMM accumulators, guaranteeing bit-exact parity (max_diff == 0.0f) vs M
// single-vector tmac_q4_vnni_gemv calls.
inline void tmac_q4_vnni_gemm_batch(
    const TMacQ4VnniMatrix & mat,
    const float * X,  // [M, cols]
    int M,
    float * Y,        // [M, rows]
    VnniScratchpad * scratch = nullptr) {
    if (M <= 0) return;
    if (M == 1) {
        tmac_q4_vnni_gemv(mat, X, Y, scratch);
        return;
    }

    VnniScratchpad & sp = scratch ? *scratch : default_scratchpad();
    const size_t lut_stride = static_cast<size_t>(mat.n_groups) * 16u;
    const size_t total_lut = static_cast<size_t>(M) * lut_stride;
    if (sp.lut_i8.size() < total_lut) sp.lut_i8.resize(total_lut);
    if (sp.lut_scale.size() < static_cast<size_t>(M)) sp.lut_scale.resize(static_cast<size_t>(M));

    for (int m = 0; m < M; ++m) {
        build_tmac_lut16_i8(
            X + static_cast<size_t>(m) * static_cast<size_t>(mat.cols),
            mat.cols,
            mat.n_groups,
            sp.lut_i8.data() + static_cast<size_t>(m) * lut_stride,
            &sp.lut_scale[static_cast<size_t>(m)]);
    }

#if defined(__AVX512VNNI__) && defined(__AVX512F__) && defined(__AVX512BW__)
    const __m512i mask0f = _mm512_set1_epi8(0x0F);
    const __m512i bit_weights = _mm512_set1_epi32(0x08040201);

    for (int m0 = 0; m0 < M; m0 += 8) {
        const int mb = std::min(8, M - m0);
        for (int t = 0; t < mat.n_row_tiles; ++t) {
            const int r0 = t * TMacQ4VnniMatrix::kRowTile;
            const uint8_t * tile_ptr = mat.packed_indices.data() +
                                       static_cast<size_t>(t) * static_cast<size_t>(mat.n_groups) * 64u;

            __m512 out_lo[8];
            __m512 out_hi[8];
            for (int j = 0; j < mb; ++j) {
                out_lo[j] = _mm512_setzero_ps();
                out_hi[j] = _mm512_setzero_ps();
            }

            for (int sb = 0; sb < mat.n_scale_blocks; ++sb) {
                const int g0 = sb * TMacQ4VnniMatrix::kGroupsPerScaleBlock;
                const int g_end = std::min(g0 + TMacQ4VnniMatrix::kGroupsPerScaleBlock, mat.n_groups);

                __m512i acc_lo[8];
                __m512i acc_hi[8];
                for (int j = 0; j < mb; ++j) {
                    acc_lo[j] = _mm512_setzero_si512();
                    acc_hi[j] = _mm512_setzero_si512();
                }

                for (int g = g0; g < g_end; ++g) {
                    const __m512i packed = _mm512_loadu_si512(reinterpret_cast<const void *>(tile_ptr + static_cast<size_t>(g) * 64u));
                    const __m512i lo = _mm512_and_si512(packed, mask0f);
                    const __m512i hi = _mm512_and_si512(_mm512_srli_epi16(packed, 4), mask0f);

                    for (int j = 0; j < mb; ++j) {
                        const int8_t * lut_m = sp.lut_i8.data() +
                                               static_cast<size_t>(m0 + j) * lut_stride +
                                               static_cast<size_t>(g) * 16u;
                        const __m512i lut_bcast = _mm512_broadcast_i32x4(
                            _mm_loadu_si128(reinterpret_cast<const __m128i *>(lut_m)));
                        acc_lo[j] = _mm512_dpbusd_epi32(acc_lo[j], bit_weights, _mm512_shuffle_epi8(lut_bcast, lo));
                        acc_hi[j] = _mm512_dpbusd_epi32(acc_hi[j], bit_weights, _mm512_shuffle_epi8(lut_bcast, hi));
                    }
                }

                const float * s_blk = mat.block_scales.data() +
                                      (static_cast<size_t>(t) * static_cast<size_t>(mat.n_scale_blocks) + static_cast<size_t>(sb)) * 32u;
                const __m512 r_lo = _mm512_loadu_ps(s_blk);
                const __m512 r_hi = _mm512_loadu_ps(s_blk + 16);
                for (int j = 0; j < mb; ++j) {
                    const __m512 v_ls = _mm512_set1_ps(sp.lut_scale[static_cast<size_t>(m0 + j)]);
                    out_lo[j] = _mm512_add_ps(out_lo[j], _mm512_mul_ps(_mm512_cvtepi32_ps(acc_lo[j]), _mm512_mul_ps(r_lo, v_ls)));
                    out_hi[j] = _mm512_add_ps(out_hi[j], _mm512_mul_ps(_mm512_cvtepi32_ps(acc_hi[j]), _mm512_mul_ps(r_hi, v_ls)));
                }
            }

            for (int j = 0; j < mb; ++j) {
                float * y_dst = Y + static_cast<size_t>(m0 + j) * static_cast<size_t>(mat.rows) + r0;
                if (r0 + 32 <= mat.rows) {
                    _mm512_storeu_ps(y_dst, out_lo[j]);
                    _mm512_storeu_ps(y_dst + 16, out_hi[j]);
                } else {
                    alignas(64) float tmp[32];
                    _mm512_store_ps(tmp, out_lo[j]);
                    _mm512_store_ps(tmp + 16, out_hi[j]);
                    std::memcpy(y_dst, tmp, static_cast<size_t>(mat.rows - r0) * sizeof(float));
                }
            }
        }
    }
#else
    constexpr int kBitWeights[4] = {1, 2, 4, 8};
    for (int t = 0; t < mat.n_row_tiles; ++t) {
        const int r0 = t * TMacQ4VnniMatrix::kRowTile;
        const uint8_t * tile_ptr = mat.packed_indices.data() +
                                   static_cast<size_t>(t) * static_cast<size_t>(mat.n_groups) * 64u;
        const int r_lim = std::min(32, mat.rows - r0);
        for (int m = 0; m < M; ++m) {
            const int8_t * lut = sp.lut_i8.data() + static_cast<size_t>(m) * lut_stride;
            const float ls = sp.lut_scale[static_cast<size_t>(m)];
            float out[32] = {};
            for (int sb = 0; sb < mat.n_scale_blocks; ++sb) {
                const int g0 = sb * TMacQ4VnniMatrix::kGroupsPerScaleBlock;
                const int g_end = std::min(g0 + TMacQ4VnniMatrix::kGroupsPerScaleBlock, mat.n_groups);
                int32_t acc[32] = {};
                for (int g = g0; g < g_end; ++g) {
                    const uint8_t * grp = tile_ptr + static_cast<size_t>(g) * 64u;
                    const int8_t * lut_g = lut + static_cast<size_t>(g) * 16u;
                    for (int rl = 0; rl < 16; ++rl) {
                        for (int b = 0; b < 4; ++b) {
                            const uint8_t p = grp[rl * 4 + b];
                            acc[rl] += kBitWeights[b] * static_cast<int32_t>(lut_g[p & 0x0Fu]);
                            acc[16 + rl] += kBitWeights[b] * static_cast<int32_t>(lut_g[p >> 4]);
                        }
                    }
                }
                const float * s_blk = mat.block_scales.data() +
                                      (static_cast<size_t>(t) * static_cast<size_t>(mat.n_scale_blocks) + static_cast<size_t>(sb)) * 32u;
                for (int rl = 0; rl < 32; ++rl) {
                    out[rl] += static_cast<float>(acc[rl]) * (s_blk[rl] * ls);
                }
            }
            float * y_dst = Y + static_cast<size_t>(m) * static_cast<size_t>(mat.rows) + r0;
            for (int rl = 0; rl < r_lim; ++rl) {
                y_dst[rl] = out[rl];
            }
        }
    }
#endif
}

// ============================================================================
// 1C. ShapeDispatchedLowBitMatrix
// ============================================================================
// Auto-selects VnniW4A8Matrix for wide-K projections (cols >= rows) and
// TMacQ4VnniMatrix for tall-narrow projections (rows > cols).

class ShapeDispatchedLowBitMatrix {
public:
    enum class Mode {
        VnniW4A8,
        TMacQ4Vnni
    };

    static ShapeDispatchedLowBitMatrix quantize(const float * weights, int rows, int cols) {
        ShapeDispatchedLowBitMatrix out;
        if (cols >= rows) {
            out.mode_ = Mode::VnniW4A8;
            out.vnni_ = VnniW4A8Matrix::quantize(weights, rows, cols);
        } else {
            out.mode_ = Mode::TMacQ4Vnni;
            out.tmac_ = TMacQ4VnniMatrix::quantize(weights, rows, cols);
        }
        return out;
    }

    Mode mode() const { return mode_; }
    int rows() const { return mode_ == Mode::VnniW4A8 ? vnni_.rows : tmac_.rows; }
    int cols() const { return mode_ == Mode::VnniW4A8 ? vnni_.cols : tmac_.cols; }

    size_t memory_bytes() const {
        return mode_ == Mode::VnniW4A8 ? vnni_.memory_bytes() : tmac_.memory_bytes();
    }

    float compression_ratio() const {
        return mode_ == Mode::VnniW4A8 ? vnni_.compression_ratio() : tmac_.compression_ratio();
    }

    void gemv(const float * x, float * y, VnniScratchpad * scratch = nullptr) const {
        if (mode_ == Mode::VnniW4A8) {
            vnni_w4a8_gemv(vnni_, x, y, scratch);
        } else {
            tmac_q4_vnni_gemv(tmac_, x, y, scratch);
        }
    }

    void gemm_batch(const float * X, int M, float * Y, VnniScratchpad * scratch = nullptr) const {
        if (mode_ == Mode::VnniW4A8) {
            vnni_w4a8_gemm_batch(vnni_, X, M, Y, scratch);
        } else {
            tmac_q4_vnni_gemm_batch(tmac_, X, M, Y, scratch);
        }
    }

    const VnniW4A8Matrix & vnni_matrix() const { return vnni_; }
    const TMacQ4VnniMatrix & tmac_matrix() const { return tmac_; }

private:
    Mode mode_ = Mode::VnniW4A8;
    VnniW4A8Matrix vnni_;
    TMacQ4VnniMatrix tmac_;
};

// ============================================================================
// 3. Fused 4-Row FlatQuant-Kronecker + SIMD Int8 LUT-16 Construction
// ============================================================================
//
// Computes y = (P_L \otimes P_R) x  <=>  Y = P_L * X * P_R^T (X is d_L x d_R)
// inside L1d stack buffers (for K = d_L * d_R <= 4096) with 4-row unrolled
// Kronecker contraction and fuses masked-add SIMD Int8 LUT-16 generation
// directly without intermediate activation heap allocation or DRAM writeback.

inline void flatquant_fused_kronecker_lut16_i8(
    const float * x,       // [d_L * d_R]
    const float * P_L,     // [d_L, d_L] row-major
    const float * P_R,     // [d_R, d_R] row-major
    int d_L,
    int d_R,
    int8_t * lut_i8,       // [((d_L * d_R + 3) / 4) * 16]
    float * out_lut_scale,
    VnniScratchpad * scratch = nullptr) {
    const int K = d_L * d_R;
    const int n_groups = (K + 3) / 4;
    if (K <= 0) {
        *out_lut_scale = 0.0f;
        return;
    }

    // L1d stack buffers for K <= 4096 (2 * 16 KB = 32 KB <= 48 KB Sapphire Rapids L1d).
    constexpr int kStackCap = 4096;
    alignas(64) float stack_T[kStackCap];
    alignas(64) float stack_Y[kStackCap];
    float * T = stack_T;
    float * Y = stack_Y;
    if (K > kStackCap) {
        VnniScratchpad & sp = scratch ? *scratch : default_scratchpad();
        if (sp.flatquant_tmp.size() < static_cast<size_t>(K)) sp.flatquant_tmp.resize(static_cast<size_t>(K));
        if (sp.flatquant_y.size() < static_cast<size_t>(K)) sp.flatquant_y.resize(static_cast<size_t>(K));
        T = sp.flatquant_tmp.data();
        Y = sp.flatquant_y.data();
    }

    // Step 1: T = X * P_R^T  -> T[a, j] = dot(X[a, :], P_R[j, :])
    // 4-row unrolled over a (rows of X).
    int a = 0;
#if defined(__AVX512F__)
    for (; a + 3 < d_L; a += 4) {
        const float * x0 = x + static_cast<size_t>(a + 0) * static_cast<size_t>(d_R);
        const float * x1 = x + static_cast<size_t>(a + 1) * static_cast<size_t>(d_R);
        const float * x2 = x + static_cast<size_t>(a + 2) * static_cast<size_t>(d_R);
        const float * x3 = x + static_cast<size_t>(a + 3) * static_cast<size_t>(d_R);
        float * t0 = T + static_cast<size_t>(a + 0) * static_cast<size_t>(d_R);
        float * t1 = T + static_cast<size_t>(a + 1) * static_cast<size_t>(d_R);
        float * t2 = T + static_cast<size_t>(a + 2) * static_cast<size_t>(d_R);
        float * t3 = T + static_cast<size_t>(a + 3) * static_cast<size_t>(d_R);

        for (int j = 0; j < d_R; ++j) {
            const float * pr = P_R + static_cast<size_t>(j) * static_cast<size_t>(d_R);
            __m512 v0 = _mm512_setzero_ps();
            __m512 v1 = _mm512_setzero_ps();
            __m512 v2 = _mm512_setzero_ps();
            __m512 v3 = _mm512_setzero_ps();
            int b = 0;
            for (; b + 15 < d_R; b += 16) {
                const __m512 vp = _mm512_loadu_ps(pr + b);
                v0 = _mm512_fmadd_ps(_mm512_loadu_ps(x0 + b), vp, v0);
                v1 = _mm512_fmadd_ps(_mm512_loadu_ps(x1 + b), vp, v1);
                v2 = _mm512_fmadd_ps(_mm512_loadu_ps(x2 + b), vp, v2);
                v3 = _mm512_fmadd_ps(_mm512_loadu_ps(x3 + b), vp, v3);
            }
            float s0 = _mm512_reduce_add_ps(v0);
            float s1 = _mm512_reduce_add_ps(v1);
            float s2 = _mm512_reduce_add_ps(v2);
            float s3 = _mm512_reduce_add_ps(v3);
            for (; b < d_R; ++b) {
                const float p = pr[b];
                s0 += x0[b] * p;
                s1 += x1[b] * p;
                s2 += x2[b] * p;
                s3 += x3[b] * p;
            }
            t0[j] = s0;
            t1[j] = s1;
            t2[j] = s2;
            t3[j] = s3;
        }
    }
#endif
    for (; a < d_L; ++a) {
        const float * xa = x + static_cast<size_t>(a) * static_cast<size_t>(d_R);
        float * ta = T + static_cast<size_t>(a) * static_cast<size_t>(d_R);
        for (int j = 0; j < d_R; ++j) {
            const float * pr = P_R + static_cast<size_t>(j) * static_cast<size_t>(d_R);
            float s = 0.0f;
            for (int b = 0; b < d_R; ++b) {
                s += xa[b] * pr[b];
            }
            ta[j] = s;
        }
    }

    // Step 2: 4-row tiled Y = P_L * T in L1d stack buffer + fused max group L1 norm.
    float max_l1 = 0.0f;
    int i = 0;
#if defined(__AVX512F__)
    for (; i + 3 < d_L; i += 4) {
        const float * pl0 = P_L + static_cast<size_t>(i + 0) * static_cast<size_t>(d_L);
        const float * pl1 = P_L + static_cast<size_t>(i + 1) * static_cast<size_t>(d_L);
        const float * pl2 = P_L + static_cast<size_t>(i + 2) * static_cast<size_t>(d_L);
        const float * pl3 = P_L + static_cast<size_t>(i + 3) * static_cast<size_t>(d_L);
        float * y0 = Y + static_cast<size_t>(i + 0) * static_cast<size_t>(d_R);
        float * y1 = Y + static_cast<size_t>(i + 1) * static_cast<size_t>(d_R);
        float * y2 = Y + static_cast<size_t>(i + 2) * static_cast<size_t>(d_R);
        float * y3 = Y + static_cast<size_t>(i + 3) * static_cast<size_t>(d_R);

        int j = 0;
        for (; j + 15 < d_R; j += 16) {
            __m512 acc0 = _mm512_setzero_ps();
            __m512 acc1 = _mm512_setzero_ps();
            __m512 acc2 = _mm512_setzero_ps();
            __m512 acc3 = _mm512_setzero_ps();
            for (int k = 0; k < d_L; ++k) {
                const __m512 vt = _mm512_loadu_ps(T + static_cast<size_t>(k) * static_cast<size_t>(d_R) + j);
                acc0 = _mm512_fmadd_ps(_mm512_set1_ps(pl0[k]), vt, acc0);
                acc1 = _mm512_fmadd_ps(_mm512_set1_ps(pl1[k]), vt, acc1);
                acc2 = _mm512_fmadd_ps(_mm512_set1_ps(pl2[k]), vt, acc2);
                acc3 = _mm512_fmadd_ps(_mm512_set1_ps(pl3[k]), vt, acc3);
            }
            _mm512_storeu_ps(y0 + j, acc0);
            _mm512_storeu_ps(y1 + j, acc1);
            _mm512_storeu_ps(y2 + j, acc2);
            _mm512_storeu_ps(y3 + j, acc3);
        }
        for (; j < d_R; ++j) {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            for (int k = 0; k < d_L; ++k) {
                const float tv = T[static_cast<size_t>(k) * static_cast<size_t>(d_R) + j];
                s0 += pl0[k] * tv;
                s1 += pl1[k] * tv;
                s2 += pl2[k] * tv;
                s3 += pl3[k] * tv;
            }
            y0[j] = s0;
            y1[j] = s1;
            y2[j] = s2;
            y3[j] = s3;
        }
        // Fused max-L1 scan over the 4 hot rows when d_R is a multiple of 4.
        if ((d_R & 3) == 0) {
            const float * rows4[4] = {y0, y1, y2, y3};
            for (int r = 0; r < 4; ++r) {
                const float * yr = rows4[r];
                for (int c = 0; c < d_R; c += 4) {
                    const float l1 = std::fabs(yr[c]) + std::fabs(yr[c + 1]) +
                                     std::fabs(yr[c + 2]) + std::fabs(yr[c + 3]);
                    if (l1 > max_l1) max_l1 = l1;
                }
            }
        }
    }
#endif
    for (; i < d_L; ++i) {
        const float * pli = P_L + static_cast<size_t>(i) * static_cast<size_t>(d_L);
        float * yi = Y + static_cast<size_t>(i) * static_cast<size_t>(d_R);
        for (int j = 0; j < d_R; ++j) {
            float s = 0.0f;
            for (int k = 0; k < d_L; ++k) {
                s += pli[k] * T[static_cast<size_t>(k) * static_cast<size_t>(d_R) + j];
            }
            yi[j] = s;
        }
        if ((d_R & 3) == 0) {
            for (int c = 0; c < d_R; c += 4) {
                const float l1 = std::fabs(yi[c]) + std::fabs(yi[c + 1]) +
                                 std::fabs(yi[c + 2]) + std::fabs(yi[c + 3]);
                if (l1 > max_l1) max_l1 = l1;
            }
        }
    }

    if ((d_R & 3) != 0) {
        for (int g = 0; g < n_groups; ++g) {
            const int k0 = g * 4;
            const float l1 =
                ((k0 + 0 < K) ? std::fabs(Y[k0 + 0]) : 0.0f) +
                ((k0 + 1 < K) ? std::fabs(Y[k0 + 1]) : 0.0f) +
                ((k0 + 2 < K) ? std::fabs(Y[k0 + 2]) : 0.0f) +
                ((k0 + 3 < K) ? std::fabs(Y[k0 + 3]) : 0.0f);
            if (l1 > max_l1) max_l1 = l1;
        }
    }

    // Step 3: Masked-add SIMD Int8 LUT-16 generation directly from hot L1d Y.
    build_tmac_lut16_i8_from_max_l1(Y, K, n_groups, max_l1, lut_i8, out_lut_scale);
}

// Reference unfused 2-step FlatQuant-Kronecker + scalar Int8 LUT-16 (for parity & speedup verification).
inline void flatquant_unfused_kronecker_lut16_i8(
    const float * x,
    const float * P_L,
    const float * P_R,
    int d_L,
    int d_R,
    int8_t * lut_i8,
    float * out_lut_scale) {
    const int K = d_L * d_R;
    const int n_groups = (K + 3) / 4;
    if (K <= 0) {
        *out_lut_scale = 0.0f;
        return;
    }
    std::vector<float> T(static_cast<size_t>(K), 0.0f);
    std::vector<float> Y(static_cast<size_t>(K), 0.0f);
    for (int a = 0; a < d_L; ++a) {
        for (int j = 0; j < d_R; ++j) {
            float s = 0.0f;
            for (int b = 0; b < d_R; ++b) {
                s += x[static_cast<size_t>(a) * static_cast<size_t>(d_R) + b] *
                     P_R[static_cast<size_t>(j) * static_cast<size_t>(d_R) + b];
            }
            T[static_cast<size_t>(a) * static_cast<size_t>(d_R) + j] = s;
        }
    }
    for (int i = 0; i < d_L; ++i) {
        for (int j = 0; j < d_R; ++j) {
            float s = 0.0f;
            for (int k = 0; k < d_L; ++k) {
                s += P_L[static_cast<size_t>(i) * static_cast<size_t>(d_L) + k] *
                     T[static_cast<size_t>(k) * static_cast<size_t>(d_R) + j];
            }
            Y[static_cast<size_t>(i) * static_cast<size_t>(d_R) + j] = s;
        }
    }
    float max_l1 = 0.0f;
    for (int g = 0; g < n_groups; ++g) {
        const int k0 = g * 4;
        const float l1 =
            ((k0 + 0 < K) ? std::fabs(Y[k0 + 0]) : 0.0f) +
            ((k0 + 1 < K) ? std::fabs(Y[k0 + 1]) : 0.0f) +
            ((k0 + 2 < K) ? std::fabs(Y[k0 + 2]) : 0.0f) +
            ((k0 + 3 < K) ? std::fabs(Y[k0 + 3]) : 0.0f);
        if (l1 > max_l1) max_l1 = l1;
    }
    const float scale = max_l1 / 127.0f;
    *out_lut_scale = scale;
    const float inv_scale = scale > 0.0f ? (1.0f / scale) : 0.0f;
    for (int g = 0; g < n_groups; ++g) {
        const int k0 = g * 4;
        const float a0 = (k0 + 0 < K) ? Y[k0 + 0] : 0.0f;
        const float a1 = (k0 + 1 < K) ? Y[k0 + 1] : 0.0f;
        const float a2 = (k0 + 2 < K) ? Y[k0 + 2] : 0.0f;
        const float a3 = (k0 + 3 < K) ? Y[k0 + 3] : 0.0f;
        int8_t * dst = lut_i8 + static_cast<size_t>(g) * 16u;
        for (int idx = 0; idx < 16; ++idx) {
            const float s = ((idx & 1) ? a0 : -a0) +
                            ((idx & 2) ? a1 : -a1) +
                            ((idx & 4) ? a2 : -a2) +
                            ((idx & 8) ? a3 : -a3);
            dst[idx] = clamp_i8(static_cast<int32_t>(std::lrintf(s * inv_scale)));
        }
    }
}

// ============================================================================
// 4. BF16 (_mm512_dpbf16_ps) + Software Prefetch + Exact Residual-Guard
//    Bf16ConeBnBIndex for 100% Exact Vocabulary Argmax
// ============================================================================
//
// Stores [V, r] in BF16 (2x memory reduction vs FP32).
// Tight BF16 rounding bound:
//   |dot(m_i, z) - dot(bf16(m_i), bf16(z))| <= eps_bf16 * ||m_i||_2 * ||z||_2
// where eps_bf16 = 2^-7 * 1.01 (covering both operand roundings + FP32 accum).
// Any row whose upper bound exceeds the running best lower bound is verified in
// exact FP32, guaranteeing 100% exact argmax (0 errors).

inline float fp32_dot(const float * a, const float * b, int n) {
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
    float sum = _mm512_reduce_add_ps(acc0);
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

struct ArgmaxResult {
    int best_index = -1;
    float best_score = -std::numeric_limits<float>::infinity();
    int candidates_checked = 0;
    int total_rows = 0;
};

inline ArgmaxResult fp32_exact_argmax(
    const float * weights_fp32,
    int V,
    int D,
    const float * z_fp32) {
    ArgmaxResult res;
    res.total_rows = V;
    res.candidates_checked = V;
    for (int i = 0; i < V; ++i) {
        const float s = fp32_dot(weights_fp32 + static_cast<size_t>(i) * static_cast<size_t>(D), z_fp32, D);
        if (s > res.best_score) {
            res.best_score = s;
            res.best_index = i;
        }
    }
    return res;
}

class Bf16ConeBnBIndex {
public:
    // Tight BF16 rounding bound: 2^-7 with 1% safety margin for (1 + 2^-8) + FP32 accum.
    static constexpr float kBf16Eps = (1.0f / 128.0f) * 1.01f;

    int V = 0;
    int r = 0;
    int r_padded = 0;  // multiple of 32 for _mm512_dpbf16_ps (32 BF16s per ZMM)
    std::vector<uint16_t> data_bf16;      // [V, r_padded]
    std::vector<float> row_norms;         // [V]
    std::vector<float> residual_norms;    // optional [V]

    size_t memory_bytes() const {
        return data_bf16.size() * sizeof(uint16_t) +
               row_norms.size() * sizeof(float) +
               residual_norms.size() * sizeof(float);
    }

    float compression_ratio_vs_fp32() const {
        const size_t fp32_bytes = static_cast<size_t>(V) * static_cast<size_t>(r) * sizeof(float);
        const size_t mem = memory_bytes();
        return mem > 0 ? static_cast<float>(fp32_bytes) / static_cast<float>(mem) : 0.0f;
    }

    static Bf16ConeBnBIndex build(
        const float * weights_fp32,
        int V,
        int r,
        const float * residual_norms_in = nullptr) {
        Bf16ConeBnBIndex idx;
        idx.V = V;
        idx.r = r;
        idx.r_padded = ((r + 31) / 32) * 32;
        idx.data_bf16.assign(static_cast<size_t>(V) * static_cast<size_t>(idx.r_padded), 0u);
        idx.row_norms.resize(static_cast<size_t>(V), 0.0f);
        if (residual_norms_in != nullptr) {
            idx.residual_norms.assign(residual_norms_in, residual_norms_in + V);
        }

        for (int i = 0; i < V; ++i) {
            const float * src = weights_fp32 + static_cast<size_t>(i) * static_cast<size_t>(r);
            uint16_t * dst = idx.data_bf16.data() + static_cast<size_t>(i) * static_cast<size_t>(idx.r_padded);
            double norm_sq = 0.0;
            int k = 0;
#if defined(__AVX512BF16__) && defined(__AVX512F__)
            __m512 v_norm = _mm512_setzero_ps();
            for (; k + 31 < r; k += 32) {
                const __m512 f0 = _mm512_loadu_ps(src + k);
                const __m512 f1 = _mm512_loadu_ps(src + k + 16);
                v_norm = _mm512_fmadd_ps(f0, f0, v_norm);
                v_norm = _mm512_fmadd_ps(f1, f1, v_norm);
                const __m512bh bh = _mm512_cvtne2ps_pbh(f1, f0);
                _mm512_storeu_si512(reinterpret_cast<void *>(dst + k), reinterpret_cast<const __m512i &>(bh));
            }
            norm_sq = static_cast<double>(_mm512_reduce_add_ps(v_norm));
#endif
            for (; k < r; ++k) {
                const float v = src[k];
                norm_sq += static_cast<double>(v) * static_cast<double>(v);
                dst[k] = float_to_bf16_rne(v);
            }
            idx.row_norms[static_cast<size_t>(i)] = static_cast<float>(std::sqrt(norm_sq));
        }
        return idx;
    }

    ArgmaxResult argmax(
        const float * z_fp32,
        const float * exact_weights_fp32 = nullptr,
        int exact_dim = 0,
        const float * exact_z_fp32 = nullptr,
        float z_residual_norm = 0.0f,
        int num_threads = 1,
        VnniScratchpad * scratch = nullptr) const {
        ArgmaxResult res;
        res.total_rows = V;
        if (V <= 0 || r <= 0) return res;

        VnniScratchpad & sp = scratch ? *scratch : default_scratchpad();
        if (sp.z_bf16.size() < static_cast<size_t>(r_padded)) {
            sp.z_bf16.resize(static_cast<size_t>(r_padded), 0u);
        }
        std::fill(sp.z_bf16.begin(), sp.z_bf16.begin() + r_padded, static_cast<uint16_t>(0u));

        double norm_z_sq = 0.0;
        for (int k = 0; k < r; ++k) {
            const float v = z_fp32[k];
            norm_z_sq += static_cast<double>(v) * static_cast<double>(v);
            sp.z_bf16[static_cast<size_t>(k)] = float_to_bf16_rne(v);
        }
        const float norm_z = static_cast<float>(std::sqrt(norm_z_sq));
        const float eps_nz = kBf16Eps * norm_z;
        const bool has_res = !residual_norms.empty() && z_residual_norm > 0.0f;

        const uint16_t * z_ptr = sp.z_bf16.data();

        auto scan_range = [&](int start, int end,
                              float & local_best_lb,
                              std::vector<std::pair<int, float>> & local_cands) {
            local_best_lb = -std::numeric_limits<float>::infinity();
            local_cands.clear();
            const size_t stride = static_cast<size_t>(r_padded);

            int i = start;
#if defined(__AVX512BF16__) && defined(__AVX512F__)
            for (; i + 3 < end; i += 4) {
                if (i + 12 < end) {
                    const uint16_t * pf_base = data_bf16.data() + static_cast<size_t>(i + 8) * stride;
                    _mm_prefetch(reinterpret_cast<const char *>(pf_base + 0 * stride), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char *>(pf_base + 1 * stride), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char *>(pf_base + 2 * stride), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char *>(pf_base + 3 * stride), _MM_HINT_T0);
                }

                const uint16_t * m0 = data_bf16.data() + static_cast<size_t>(i + 0) * stride;
                const uint16_t * m1 = data_bf16.data() + static_cast<size_t>(i + 1) * stride;
                const uint16_t * m2 = data_bf16.data() + static_cast<size_t>(i + 2) * stride;
                const uint16_t * m3 = data_bf16.data() + static_cast<size_t>(i + 3) * stride;

                __m512 a0 = _mm512_setzero_ps();
                __m512 a1 = _mm512_setzero_ps();
                __m512 a2 = _mm512_setzero_ps();
                __m512 a3 = _mm512_setzero_ps();

                for (int k = 0; k < r_padded; k += 32) {
                    const __m512i zi = _mm512_loadu_si512(reinterpret_cast<const void *>(z_ptr + k));
                    const __m512bh zb = reinterpret_cast<const __m512bh &>(zi);
                    const __m512i b0i = _mm512_loadu_si512(reinterpret_cast<const void *>(m0 + k));
                    const __m512i b1i = _mm512_loadu_si512(reinterpret_cast<const void *>(m1 + k));
                    const __m512i b2i = _mm512_loadu_si512(reinterpret_cast<const void *>(m2 + k));
                    const __m512i b3i = _mm512_loadu_si512(reinterpret_cast<const void *>(m3 + k));

                    a0 = _mm512_dpbf16_ps(a0, reinterpret_cast<const __m512bh &>(b0i), zb);
                    a1 = _mm512_dpbf16_ps(a1, reinterpret_cast<const __m512bh &>(b1i), zb);
                    a2 = _mm512_dpbf16_ps(a2, reinterpret_cast<const __m512bh &>(b2i), zb);
                    a3 = _mm512_dpbf16_ps(a3, reinterpret_cast<const __m512bh &>(b3i), zb);
                }

                const float scores[4] = {
                    _mm512_reduce_add_ps(a0),
                    _mm512_reduce_add_ps(a1),
                    _mm512_reduce_add_ps(a2),
                    _mm512_reduce_add_ps(a3)
                };

                for (int u = 0; u < 4; ++u) {
                    const int row = i + u;
                    const float margin = eps_nz * row_norms[static_cast<size_t>(row)] +
                                         (has_res ? residual_norms[static_cast<size_t>(row)] * z_residual_norm : 0.0f);
                    const float lb = scores[u] - margin;
                    const float ub = scores[u] + margin;
                    if (lb > local_best_lb) local_best_lb = lb;
                    if (ub >= local_best_lb) {
                        local_cands.emplace_back(row, ub);
                    }
                }
            }
#endif
            for (; i < end; ++i) {
                const uint16_t * mi = data_bf16.data() + static_cast<size_t>(i) * stride;
                float s = 0.0f;
                for (int k = 0; k < r; ++k) {
                    s += bf16_to_float(mi[k]) * bf16_to_float(z_ptr[k]);
                }
                const float margin = eps_nz * row_norms[static_cast<size_t>(i)] +
                                     (has_res ? residual_norms[static_cast<size_t>(i)] * z_residual_norm : 0.0f);
                const float lb = s - margin;
                const float ub = s + margin;
                if (lb > local_best_lb) local_best_lb = lb;
                if (ub >= local_best_lb) {
                    local_cands.emplace_back(i, ub);
                }
            }
        };

        float global_best_lb = -std::numeric_limits<float>::infinity();
        std::vector<std::pair<int, float>> & all_cands = sp.bnb_candidates;
        all_cands.clear();

        if (num_threads > 1 && V >= 4096) {
            const int n_t = std::min(num_threads, V / 1024);
            std::vector<std::thread> workers;
            workers.reserve(static_cast<size_t>(n_t));
            std::vector<float> lbs(static_cast<size_t>(n_t), -std::numeric_limits<float>::infinity());
            std::vector<std::vector<std::pair<int, float>>> tcands(static_cast<size_t>(n_t));

            const int chunk = (V + n_t - 1) / n_t;
            for (int t = 1; t < n_t; ++t) {
                const int s = t * chunk;
                const int e = std::min(V, s + chunk);
                workers.emplace_back([&, t, s, e]() {
                    scan_range(s, e, lbs[static_cast<size_t>(t)], tcands[static_cast<size_t>(t)]);
                });
            }
            scan_range(0, std::min(V, chunk), lbs[0], tcands[0]);
            for (auto & w : workers) w.join();
            for (int t = 0; t < n_t; ++t) {
                if (lbs[static_cast<size_t>(t)] > global_best_lb) {
                    global_best_lb = lbs[static_cast<size_t>(t)];
                }
            }
            for (int t = 0; t < n_t; ++t) {
                for (const auto & kv : tcands[static_cast<size_t>(t)]) {
                    if (kv.second >= global_best_lb) {
                        all_cands.push_back(kv);
                    }
                }
            }
        } else {
            scan_range(0, V, global_best_lb, all_cands);
        }

        // Phase 2: Exact FP32 tie-break & residual-guard verification on survivors.
        const int eval_dim = (exact_weights_fp32 != nullptr && exact_dim > 0) ? exact_dim : r;
        const float * eval_z = (exact_z_fp32 != nullptr) ? exact_z_fp32 : z_fp32;

        int checked = 0;
        for (const auto & kv : all_cands) {
            if (kv.second < global_best_lb) continue;
            const int row = kv.first;
            float exact_score = 0.0f;
            if (exact_weights_fp32 != nullptr) {
                exact_score = fp32_dot(
                    exact_weights_fp32 + static_cast<size_t>(row) * static_cast<size_t>(eval_dim),
                    eval_z,
                    eval_dim);
            } else {
                const uint16_t * mi = data_bf16.data() + static_cast<size_t>(row) * static_cast<size_t>(r_padded);
                for (int k = 0; k < r; ++k) {
                    exact_score += bf16_to_float(mi[k]) * z_fp32[k];
                }
            }
            ++checked;
            if (exact_score > res.best_score ||
                (exact_score == res.best_score && (res.best_index < 0 || row < res.best_index))) {
                res.best_score = exact_score;
                res.best_index = row;
            }
        }
        res.candidates_checked = checked;
        return res;
    }
};

}  // namespace photon_vnni
