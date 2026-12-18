#pragma once

// Opt-in Liger-Kernel / Apple Cut-Cross-Entropy cache-resident chunked
// Linear + Cross-Entropy + Distillation KL header-only C++17 kernels.
//
// Features:
//  - Zero [N, V] logit matrix materialization: working set is strictly bounded
//    to token_block * vocab_chunk * sizeof(float) (default 32 * 1024 * 4 = 128 KiB,
//    resident in L2 cache even for V = 131072..262144).
//  - Exact Milakov-Gimelshein online log-sum-exp in fp64 accumulators.
//  - AVX-512 FMA (__AVX512F__) 4x4 register-blocked dot-product micro-kernel
//    and 4-way unrolled AXPY gradient accumulation, with portable scalar fallback.
//  - Optional Apple CCE gradient filtering (skip Pass-2 vocab chunks whose max
//    probability contribution is < grad_filter_eps and contain no target token).

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#ifdef __AVX512F__
#include <immintrin.h>
#endif

namespace photon {
namespace fused_ce {

struct Config {
    int vocab_chunk = 1024;       // Vocabulary tile C
    int token_block = 32;         // Token tile N_b (N_b * C * 4B fits in L2)
    int ignore_index = -100;      // Ignored target label
    bool mean_reduction = true;   // true = mean over valid tokens, false = sum
    float grad_filter_eps = 0.0f; // Apple CCE threshold (0 = exact full vocab)
};

struct Stats {
    std::size_t peak_logit_buffer_bytes = 0;
    int chunks_total = 0;
    int chunks_skipped = 0;
    bool used_avx512 = false;
};

namespace detail {

inline bool has_avx512() noexcept {
#ifdef __AVX512F__
    return true;
#else
    return false;
#endif
}

#ifdef __AVX512F__
inline float hsum512_ps(__m512 v) noexcept {
    // Warning-free AVX-512F horizontal sum (avoids GCC 12 bug 105593 in _mm512_reduce_add_ps).
    alignas(64) float lanes[16];
    _mm512_store_ps(lanes, v);
    __m256 lo = _mm256_load_ps(lanes);
    __m256 hi = _mm256_load_ps(lanes + 8);
    __m256 s8 = _mm256_add_ps(lo, hi);
    __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(s8), _mm256_extractf128_ps(s8, 1));
    __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    __m128 s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
    return _mm_cvtss_f32(s1);
}
#endif

inline float dot_f32(const float * a, const float * b, int d) noexcept {
#ifdef __AVX512F__
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    int k = 0;
    for (; k + 32 <= d; k += 32) {
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + k), _mm512_loadu_ps(b + k), acc0);
        acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + k + 16), _mm512_loadu_ps(b + k + 16), acc1);
    }
    acc0 = _mm512_add_ps(acc0, acc1);
    for (; k + 16 <= d; k += 16) {
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + k), _mm512_loadu_ps(b + k), acc0);
    }
    float sum = hsum512_ps(acc0);
    for (; k < d; ++k) {
        sum += a[k] * b[k];
    }
    return sum;
#else
    float sum = 0.0f;
    for (int k = 0; k < d; ++k) {
        sum += a[k] * b[k];
    }
    return sum;
#endif
}

// 4x4 register-blocked dot products: out[r * stride + c] = dot(H[r], W[c]) + bias[c]
// Uses 16 ZMM accumulators under AVX-512F for 4x cache-line reuse on H and W.
inline void dot_4x4_f32(
    const float * h0, const float * h1, const float * h2, const float * h3,
    const float * w0, const float * w1, const float * w2, const float * w3,
    int d,
    const float * bias4,
    float * out0, float * out1, float * out2, float * out3
) noexcept {
#ifdef __AVX512F__
    __m512 c00 = _mm512_setzero_ps(), c01 = _mm512_setzero_ps(), c02 = _mm512_setzero_ps(), c03 = _mm512_setzero_ps();
    __m512 c10 = _mm512_setzero_ps(), c11 = _mm512_setzero_ps(), c12 = _mm512_setzero_ps(), c13 = _mm512_setzero_ps();
    __m512 c20 = _mm512_setzero_ps(), c21 = _mm512_setzero_ps(), c22 = _mm512_setzero_ps(), c23 = _mm512_setzero_ps();
    __m512 c30 = _mm512_setzero_ps(), c31 = _mm512_setzero_ps(), c32 = _mm512_setzero_ps(), c33 = _mm512_setzero_ps();

    int k = 0;
    for (; k + 16 <= d; k += 16) {
        __m512 vh0 = _mm512_loadu_ps(h0 + k);
        __m512 vh1 = _mm512_loadu_ps(h1 + k);
        __m512 vh2 = _mm512_loadu_ps(h2 + k);
        __m512 vh3 = _mm512_loadu_ps(h3 + k);

        __m512 vw0 = _mm512_loadu_ps(w0 + k);
        __m512 vw1 = _mm512_loadu_ps(w1 + k);
        __m512 vw2 = _mm512_loadu_ps(w2 + k);
        __m512 vw3 = _mm512_loadu_ps(w3 + k);

        c00 = _mm512_fmadd_ps(vh0, vw0, c00);
        c01 = _mm512_fmadd_ps(vh0, vw1, c01);
        c02 = _mm512_fmadd_ps(vh0, vw2, c02);
        c03 = _mm512_fmadd_ps(vh0, vw3, c03);

        c10 = _mm512_fmadd_ps(vh1, vw0, c10);
        c11 = _mm512_fmadd_ps(vh1, vw1, c11);
        c12 = _mm512_fmadd_ps(vh1, vw2, c12);
        c13 = _mm512_fmadd_ps(vh1, vw3, c13);

        c20 = _mm512_fmadd_ps(vh2, vw0, c20);
        c21 = _mm512_fmadd_ps(vh2, vw1, c21);
        c22 = _mm512_fmadd_ps(vh2, vw2, c22);
        c23 = _mm512_fmadd_ps(vh2, vw3, c23);

        c30 = _mm512_fmadd_ps(vh3, vw0, c30);
        c31 = _mm512_fmadd_ps(vh3, vw1, c31);
        c32 = _mm512_fmadd_ps(vh3, vw2, c32);
        c33 = _mm512_fmadd_ps(vh3, vw3, c33);
    }

    float r00 = hsum512_ps(c00), r01 = hsum512_ps(c01), r02 = hsum512_ps(c02), r03 = hsum512_ps(c03);
    float r10 = hsum512_ps(c10), r11 = hsum512_ps(c11), r12 = hsum512_ps(c12), r13 = hsum512_ps(c13);
    float r20 = hsum512_ps(c20), r21 = hsum512_ps(c21), r22 = hsum512_ps(c22), r23 = hsum512_ps(c23);
    float r30 = hsum512_ps(c30), r31 = hsum512_ps(c31), r32 = hsum512_ps(c32), r33 = hsum512_ps(c33);

    for (; k < d; ++k) {
        const float a0 = h0[k], a1 = h1[k], a2 = h2[k], a3 = h3[k];
        const float b0 = w0[k], b1 = w1[k], b2 = w2[k], b3 = w3[k];
        r00 += a0 * b0; r01 += a0 * b1; r02 += a0 * b2; r03 += a0 * b3;
        r10 += a1 * b0; r11 += a1 * b1; r12 += a1 * b2; r13 += a1 * b3;
        r20 += a2 * b0; r21 += a2 * b1; r22 += a2 * b2; r23 += a2 * b3;
        r30 += a3 * b0; r31 += a3 * b1; r32 += a3 * b2; r33 += a3 * b3;
    }

    const float bv0 = bias4 ? bias4[0] : 0.0f;
    const float bv1 = bias4 ? bias4[1] : 0.0f;
    const float bv2 = bias4 ? bias4[2] : 0.0f;
    const float bv3 = bias4 ? bias4[3] : 0.0f;

    out0[0] = r00 + bv0; out0[1] = r01 + bv1; out0[2] = r02 + bv2; out0[3] = r03 + bv3;
    out1[0] = r10 + bv0; out1[1] = r11 + bv1; out1[2] = r12 + bv2; out1[3] = r13 + bv3;
    out2[0] = r20 + bv0; out2[1] = r21 + bv1; out2[2] = r22 + bv2; out2[3] = r23 + bv3;
    out3[0] = r30 + bv0; out3[1] = r31 + bv1; out3[2] = r32 + bv2; out3[3] = r33 + bv3;
#else
    float r[4][4] = {};
    const float * hs[4] = {h0, h1, h2, h3};
    const float * ws[4] = {w0, w1, w2, w3};
    for (int k = 0; k < d; ++k) {
        for (int i = 0; i < 4; ++i) {
            const float a = hs[i][k];
            for (int j = 0; j < 4; ++j) {
                r[i][j] += a * ws[j][k];
            }
        }
    }
    float * outs[4] = {out0, out1, out2, out3};
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            outs[i][j] = r[i][j] + (bias4 ? bias4[j] : 0.0f);
        }
    }
#endif
}

inline void gemm_nt_f32(
    const float * H,   // [nb, d]
    const float * W,   // [vc, d]
    const float * bias,// [vc] or nullptr
    float * Z,         // [nb, vc]
    int nb,
    int vc,
    int d
) noexcept {
    int i = 0;
    for (; i + 4 <= nb; i += 4) {
        const float * h0 = H + static_cast<std::size_t>(i + 0) * d;
        const float * h1 = H + static_cast<std::size_t>(i + 1) * d;
        const float * h2 = H + static_cast<std::size_t>(i + 2) * d;
        const float * h3 = H + static_cast<std::size_t>(i + 3) * d;
        float * z0 = Z + static_cast<std::size_t>(i + 0) * vc;
        float * z1 = Z + static_cast<std::size_t>(i + 1) * vc;
        float * z2 = Z + static_cast<std::size_t>(i + 2) * vc;
        float * z3 = Z + static_cast<std::size_t>(i + 3) * vc;

        int j = 0;
        for (; j + 4 <= vc; j += 4) {
            dot_4x4_f32(
                h0, h1, h2, h3,
                W + static_cast<std::size_t>(j + 0) * d,
                W + static_cast<std::size_t>(j + 1) * d,
                W + static_cast<std::size_t>(j + 2) * d,
                W + static_cast<std::size_t>(j + 3) * d,
                d,
                bias ? (bias + j) : nullptr,
                z0 + j, z1 + j, z2 + j, z3 + j
            );
        }
        for (; j < vc; ++j) {
            const float * wj = W + static_cast<std::size_t>(j) * d;
            const float bj = bias ? bias[j] : 0.0f;
            z0[j] = dot_f32(h0, wj, d) + bj;
            z1[j] = dot_f32(h1, wj, d) + bj;
            z2[j] = dot_f32(h2, wj, d) + bj;
            z3[j] = dot_f32(h3, wj, d) + bj;
        }
    }
    for (; i < nb; ++i) {
        const float * hi = H + static_cast<std::size_t>(i) * d;
        float * zi = Z + static_cast<std::size_t>(i) * vc;
        for (int j = 0; j < vc; ++j) {
            const float * wj = W + static_cast<std::size_t>(j) * d;
            zi[j] = dot_f32(hi, wj, d) + (bias ? bias[j] : 0.0f);
        }
    }
}

inline void axpy_f32(float * dst, const float * src, float alpha, int d) noexcept {
    if (alpha == 0.0f) return;
#ifdef __AVX512F__
    const __m512 va = _mm512_set1_ps(alpha);
    int k = 0;
    for (; k + 32 <= d; k += 32) {
        __m512 d0 = _mm512_loadu_ps(dst + k);
        __m512 d1 = _mm512_loadu_ps(dst + k + 16);
        d0 = _mm512_fmadd_ps(va, _mm512_loadu_ps(src + k), d0);
        d1 = _mm512_fmadd_ps(va, _mm512_loadu_ps(src + k + 16), d1);
        _mm512_storeu_ps(dst + k, d0);
        _mm512_storeu_ps(dst + k + 16, d1);
    }
    for (; k + 16 <= d; k += 16) {
        __m512 d0 = _mm512_loadu_ps(dst + k);
        d0 = _mm512_fmadd_ps(va, _mm512_loadu_ps(src + k), d0);
        _mm512_storeu_ps(dst + k, d0);
    }
    for (; k < d; ++k) {
        dst[k] += alpha * src[k];
    }
#else
    for (int k = 0; k < d; ++k) {
        dst[k] += alpha * src[k];
    }
#endif
}

// 4-way fused AXPY: dst += a0*s0 + a1*s1 + a2*s2 + a3*s3 in one pass over dst.
inline void axpy4_f32(
    float * dst,
    const float * s0, const float * s1, const float * s2, const float * s3,
    float a0, float a1, float a2, float a3,
    int d
) noexcept {
#ifdef __AVX512F__
    const __m512 va0 = _mm512_set1_ps(a0);
    const __m512 va1 = _mm512_set1_ps(a1);
    const __m512 va2 = _mm512_set1_ps(a2);
    const __m512 va3 = _mm512_set1_ps(a3);
    int k = 0;
    for (; k + 16 <= d; k += 16) {
        __m512 acc = _mm512_loadu_ps(dst + k);
        acc = _mm512_fmadd_ps(va0, _mm512_loadu_ps(s0 + k), acc);
        acc = _mm512_fmadd_ps(va1, _mm512_loadu_ps(s1 + k), acc);
        acc = _mm512_fmadd_ps(va2, _mm512_loadu_ps(s2 + k), acc);
        acc = _mm512_fmadd_ps(va3, _mm512_loadu_ps(s3 + k), acc);
        _mm512_storeu_ps(dst + k, acc);
    }
    for (; k < d; ++k) {
        dst[k] += a0 * s0[k] + a1 * s1[k] + a2 * s2[k] + a3 * s3[k];
    }
#else
    for (int k = 0; k < d; ++k) {
        dst[k] += a0 * s0[k] + a1 * s1[k] + a2 * s2[k] + a3 * s3[k];
    }
#endif
}

inline void accumulate_dh_f32(
    float * dH,        // [nb, d]
    const float * dZ,  // [nb, vc]
    const float * W,   // [vc, d]
    int nb,
    int vc,
    int d
) noexcept {
    for (int i = 0; i < nb; ++i) {
        float * dhi = dH + static_cast<std::size_t>(i) * d;
        const float * dzi = dZ + static_cast<std::size_t>(i) * vc;
        int j = 0;
        for (; j + 4 <= vc; j += 4) {
            axpy4_f32(
                dhi,
                W + static_cast<std::size_t>(j + 0) * d,
                W + static_cast<std::size_t>(j + 1) * d,
                W + static_cast<std::size_t>(j + 2) * d,
                W + static_cast<std::size_t>(j + 3) * d,
                dzi[j + 0], dzi[j + 1], dzi[j + 2], dzi[j + 3],
                d
            );
        }
        for (; j < vc; ++j) {
            axpy_f32(dhi, W + static_cast<std::size_t>(j) * d, dzi[j], d);
        }
    }
}

inline void accumulate_dw_f32(
    float * dW,        // [vc, d]
    const float * dZ,  // [nb, vc]
    const float * H,   // [nb, d]
    int nb,
    int vc,
    int d
) noexcept {
    for (int j = 0; j < vc; ++j) {
        float * dwj = dW + static_cast<std::size_t>(j) * d;
        int i = 0;
        for (; i + 4 <= nb; i += 4) {
            axpy4_f32(
                dwj,
                H + static_cast<std::size_t>(i + 0) * d,
                H + static_cast<std::size_t>(i + 1) * d,
                H + static_cast<std::size_t>(i + 2) * d,
                H + static_cast<std::size_t>(i + 3) * d,
                dZ[static_cast<std::size_t>(i + 0) * vc + j],
                dZ[static_cast<std::size_t>(i + 1) * vc + j],
                dZ[static_cast<std::size_t>(i + 2) * vc + j],
                dZ[static_cast<std::size_t>(i + 3) * vc + j],
                d
            );
        }
        for (; i < nb; ++i) {
            axpy_f32(dwj, H + static_cast<std::size_t>(i) * d, dZ[static_cast<std::size_t>(i) * vc + j], d);
        }
    }
}

} // namespace detail

// Cache-resident chunked online-LSE Linear + Cross-Entropy forward + backward.
// Pass grad_h = nullptr, grad_w = nullptr, grad_b = nullptr for 1-pass forward-only.
inline double fused_chunked_ce_forward_backward(
    const float * H,          // [N, D]
    const float * W,          // [V, D]
    const float * bias,       // [V] or nullptr
    const int32_t * targets,  // [N]
    int N,
    int D,
    int V,
    float * grad_h,           // [N, D] or nullptr
    float * grad_w,           // [V, D] or nullptr
    float * grad_b,           // [V] or nullptr
    const Config & cfg = Config{},
    Stats * out_stats = nullptr
) {
    Stats stats;
    stats.used_avx512 = detail::has_avx512();

    if (grad_h != nullptr && N > 0 && D > 0) {
        std::memset(grad_h, 0, static_cast<std::size_t>(N) * D * sizeof(float));
    }
    if (grad_w != nullptr && V > 0 && D > 0) {
        std::memset(grad_w, 0, static_cast<std::size_t>(V) * D * sizeof(float));
    }
    if (grad_b != nullptr && V > 0) {
        std::memset(grad_b, 0, static_cast<std::size_t>(V) * sizeof(float));
    }

    if (N <= 0 || D <= 0 || V <= 0) {
        if (out_stats) *out_stats = stats;
        return 0.0;
    }

    int n_valid = 0;
    for (int i = 0; i < N; ++i) {
        if (targets[i] != cfg.ignore_index) {
            ++n_valid;
        }
    }
    if (n_valid == 0) {
        if (out_stats) *out_stats = stats;
        return 0.0;
    }

    const int eff_nb = std::max(1, std::min(cfg.token_block, N));
    const int eff_vc = std::max(1, std::min(cfg.vocab_chunk, V));
    const int n_vchunks = (V + eff_vc - 1) / eff_vc;
    const bool need_backward = (grad_h != nullptr) || (grad_w != nullptr) || (grad_b != nullptr);
    const float upstream_val = cfg.mean_reduction ? (1.0f / static_cast<float>(n_valid)) : 1.0f;

    // Single L2-resident logit tile reused across all token blocks and vocab chunks.
    std::vector<float> z_tile(static_cast<std::size_t>(eff_nb) * eff_vc);
    stats.peak_logit_buffer_bytes = z_tile.size() * sizeof(float);

    std::vector<double> running_max(eff_nb);
    std::vector<double> running_sum(eff_nb);
    std::vector<double> target_logit(eff_nb);
    std::vector<double> lse_block(eff_nb);
    std::vector<double> chunk_maxes;
    std::vector<uint8_t> chunk_has_target;
    if (need_backward && cfg.grad_filter_eps > 0.0f) {
        chunk_maxes.resize(static_cast<std::size_t>(n_vchunks) * eff_nb);
        chunk_has_target.resize(static_cast<std::size_t>(n_vchunks));
    }

    double total_loss = 0.0;

    for (int n0 = 0; n0 < N; n0 += eff_nb) {
        const int nb = std::min(eff_nb, N - n0);
        const float * H_blk = H + static_cast<std::size_t>(n0) * D;

        std::fill(running_max.begin(), running_max.begin() + nb, -std::numeric_limits<double>::infinity());
        std::fill(running_sum.begin(), running_sum.begin() + nb, 0.0);
        std::fill(target_logit.begin(), target_logit.begin() + nb, 0.0);
        if (!chunk_has_target.empty()) {
            std::fill(chunk_has_target.begin(), chunk_has_target.end(), uint8_t{0});
        }

        // Pass 1: Online LSE + target logit extraction
        for (int c_idx = 0; c_idx < n_vchunks; ++c_idx) {
            const int v0 = c_idx * eff_vc;
            const int vc = std::min(eff_vc, V - v0);
            const float * W_c = W + static_cast<std::size_t>(v0) * D;
            const float * b_c = bias ? (bias + v0) : nullptr;

            detail::gemm_nt_f32(H_blk, W_c, b_c, z_tile.data(), nb, vc, D);

            for (int i = 0; i < nb; ++i) {
                const float * zi = z_tile.data() + static_cast<std::size_t>(i) * vc;
                const int32_t yi = targets[n0 + i];
                if (yi != cfg.ignore_index && yi >= v0 && yi < v0 + vc) {
                    target_logit[i] = static_cast<double>(zi[yi - v0]);
                    if (!chunk_has_target.empty()) {
                        chunk_has_target[c_idx] = 1;
                    }
                }
                float cmax_f = zi[0];
                for (int j = 1; j < vc; ++j) {
                    if (zi[j] > cmax_f) cmax_f = zi[j];
                }
                const double cmax = static_cast<double>(cmax_f);
                if (!chunk_maxes.empty()) {
                    chunk_maxes[static_cast<std::size_t>(c_idx) * eff_nb + i] = cmax;
                }
                const double old_max = running_max[i];
                const double new_max = (cmax > old_max) ? cmax : old_max;
                const double scale = std::isfinite(old_max) ? std::exp(old_max - new_max) : 0.0;
                double csum = 0.0;
                for (int j = 0; j < vc; ++j) {
                    csum += std::exp(static_cast<double>(zi[j]) - new_max);
                }
                running_sum[i] = running_sum[i] * scale + csum;
                running_max[i] = new_max;
            }
        }

        for (int i = 0; i < nb; ++i) {
            lse_block[i] = running_max[i] + std::log(running_sum[i]);
            if (targets[n0 + i] != cfg.ignore_index) {
                total_loss += (lse_block[i] - target_logit[i]);
            }
        }

        stats.chunks_total += n_vchunks;
        if (!need_backward) {
            continue;
        }

        // Pass 2: Recompute tile in L2, form dZ in-place, accumulate dH / dW / db
        float * dH_blk = grad_h ? (grad_h + static_cast<std::size_t>(n0) * D) : nullptr;
        for (int c_idx = 0; c_idx < n_vchunks; ++c_idx) {
            const int v0 = c_idx * eff_vc;
            const int vc = std::min(eff_vc, V - v0);

            // Apple CCE gradient filtering
            if (cfg.grad_filter_eps > 0.0f && !chunk_has_target[c_idx]) {
                double max_prob = 0.0;
                for (int i = 0; i < nb; ++i) {
                    if (targets[n0 + i] == cfg.ignore_index) continue;
                    const double p = std::exp(chunk_maxes[static_cast<std::size_t>(c_idx) * eff_nb + i] - lse_block[i]);
                    if (p > max_prob) max_prob = p;
                }
                if (max_prob < static_cast<double>(cfg.grad_filter_eps)) {
                    ++stats.chunks_skipped;
                    continue;
                }
            }

            const float * W_c = W + static_cast<std::size_t>(v0) * D;
            const float * b_c = bias ? (bias + v0) : nullptr;
            detail::gemm_nt_f32(H_blk, W_c, b_c, z_tile.data(), nb, vc, D);

            for (int i = 0; i < nb; ++i) {
                float * zi = z_tile.data() + static_cast<std::size_t>(i) * vc;
                const int32_t yi = targets[n0 + i];
                if (yi == cfg.ignore_index) {
                    std::memset(zi, 0, static_cast<std::size_t>(vc) * sizeof(float));
                    continue;
                }
                const double lsei = lse_block[i];
                for (int j = 0; j < vc; ++j) {
                    double p = std::exp(static_cast<double>(zi[j]) - lsei);
                    if (v0 + j == yi) p -= 1.0;
                    zi[j] = static_cast<float>(p * upstream_val);
                }
            }

            if (dH_blk != nullptr) {
                detail::accumulate_dh_f32(dH_blk, z_tile.data(), W_c, nb, vc, D);
            }
            if (grad_w != nullptr) {
                detail::accumulate_dw_f32(grad_w + static_cast<std::size_t>(v0) * D, z_tile.data(), H_blk, nb, vc, D);
            }
            if (grad_b != nullptr) {
                float * db_c = grad_b + v0;
                for (int i = 0; i < nb; ++i) {
                    const float * zi = z_tile.data() + static_cast<std::size_t>(i) * vc;
                    for (int j = 0; j < vc; ++j) {
                        db_c[j] += zi[j];
                    }
                }
            }
        }
    }

    if (out_stats) *out_stats = stats;
    return cfg.mean_reduction ? (total_loss / static_cast<double>(n_valid)) : total_loss;
}

// 1-pass forward-only convenience wrapper (zero [N, V] allocation, single W scan).
inline double fused_chunked_ce_forward(
    const float * H,
    const float * W,
    const float * bias,
    const int32_t * targets,
    int N,
    int D,
    int V,
    const Config & cfg = Config{},
    Stats * out_stats = nullptr
) {
    return fused_chunked_ce_forward_backward(
        H, W, bias, targets, N, D, V, nullptr, nullptr, nullptr, cfg, out_stats
    );
}

// Cache-resident chunked online-LSE Distillation KL D_KL(p_T || p_S) forward + backward.
inline double fused_chunked_kl_forward_backward(
    const float * H_teacher,  // [N, D]
    const float * H_student,  // [N, D]
    const float * W,          // [V, D]
    const float * bias,       // [V] or nullptr
    int N,
    int D,
    int V,
    float * grad_h_student,   // [N, D] or nullptr
    float * grad_w,           // [V, D] or nullptr
    float * grad_b,           // [V] or nullptr
    const Config & cfg = Config{},
    Stats * out_stats = nullptr
) {
    Stats stats;
    stats.used_avx512 = detail::has_avx512();

    if (grad_h_student != nullptr && N > 0 && D > 0) {
        std::memset(grad_h_student, 0, static_cast<std::size_t>(N) * D * sizeof(float));
    }
    if (grad_w != nullptr && V > 0 && D > 0) {
        std::memset(grad_w, 0, static_cast<std::size_t>(V) * D * sizeof(float));
    }
    if (grad_b != nullptr && V > 0) {
        std::memset(grad_b, 0, static_cast<std::size_t>(V) * sizeof(float));
    }

    if (N <= 0 || D <= 0 || V <= 0) {
        if (out_stats) *out_stats = stats;
        return 0.0;
    }

    const int eff_nb = std::max(1, std::min(cfg.token_block, N));
    const int eff_vc = std::max(1, std::min(cfg.vocab_chunk, V));
    const int n_vchunks = (V + eff_vc - 1) / eff_vc;
    const bool need_backward = (grad_h_student != nullptr) || (grad_w != nullptr) || (grad_b != nullptr);
    const float upstream_val = cfg.mean_reduction ? (1.0f / static_cast<float>(N)) : 1.0f;

    std::vector<float> zt_tile(static_cast<std::size_t>(eff_nb) * eff_vc);
    std::vector<float> zs_tile(static_cast<std::size_t>(eff_nb) * eff_vc);
    stats.peak_logit_buffer_bytes = (zt_tile.size() + zs_tile.size()) * sizeof(float);

    std::vector<double> mt(eff_nb), st(eff_nb), lse_t(eff_nb);
    std::vector<double> ms(eff_nb), ss(eff_nb), lse_s(eff_nb);
    std::vector<double> cmax_t, cmax_s;
    if (cfg.grad_filter_eps > 0.0f) {
        cmax_t.resize(static_cast<std::size_t>(n_vchunks) * eff_nb);
        cmax_s.resize(static_cast<std::size_t>(n_vchunks) * eff_nb);
    }

    double total_kl = 0.0;

    for (int n0 = 0; n0 < N; n0 += eff_nb) {
        const int nb = std::min(eff_nb, N - n0);
        const float * Ht_blk = H_teacher + static_cast<std::size_t>(n0) * D;
        const float * Hs_blk = H_student + static_cast<std::size_t>(n0) * D;

        std::fill(mt.begin(), mt.begin() + nb, -std::numeric_limits<double>::infinity());
        std::fill(st.begin(), st.begin() + nb, 0.0);
        std::fill(ms.begin(), ms.begin() + nb, -std::numeric_limits<double>::infinity());
        std::fill(ss.begin(), ss.begin() + nb, 0.0);

        // Pass 1: Online LSE for teacher and student
        for (int c_idx = 0; c_idx < n_vchunks; ++c_idx) {
            const int v0 = c_idx * eff_vc;
            const int vc = std::min(eff_vc, V - v0);
            const float * W_c = W + static_cast<std::size_t>(v0) * D;
            const float * b_c = bias ? (bias + v0) : nullptr;

            detail::gemm_nt_f32(Ht_blk, W_c, b_c, zt_tile.data(), nb, vc, D);
            detail::gemm_nt_f32(Hs_blk, W_c, b_c, zs_tile.data(), nb, vc, D);

            for (int i = 0; i < nb; ++i) {
                const float * zti = zt_tile.data() + static_cast<std::size_t>(i) * vc;
                const float * zsi = zs_tile.data() + static_cast<std::size_t>(i) * vc;
                float cmt_f = zti[0], cms_f = zsi[0];
                for (int j = 1; j < vc; ++j) {
                    if (zti[j] > cmt_f) cmt_f = zti[j];
                    if (zsi[j] > cms_f) cms_f = zsi[j];
                }
                const double cmt = static_cast<double>(cmt_f);
                const double cms = static_cast<double>(cms_f);
                if (!cmax_t.empty()) {
                    cmax_t[static_cast<std::size_t>(c_idx) * eff_nb + i] = cmt;
                    cmax_s[static_cast<std::size_t>(c_idx) * eff_nb + i] = cms;
                }
                const double nmt = (cmt > mt[i]) ? cmt : mt[i];
                const double nms = (cms > ms[i]) ? cms : ms[i];
                const double sct = std::isfinite(mt[i]) ? std::exp(mt[i] - nmt) : 0.0;
                const double scs = std::isfinite(ms[i]) ? std::exp(ms[i] - nms) : 0.0;
                double sum_t = 0.0, sum_s = 0.0;
                for (int j = 0; j < vc; ++j) {
                    sum_t += std::exp(static_cast<double>(zti[j]) - nmt);
                    sum_s += std::exp(static_cast<double>(zsi[j]) - nms);
                }
                st[i] = st[i] * sct + sum_t;
                mt[i] = nmt;
                ss[i] = ss[i] * scs + sum_s;
                ms[i] = nms;
            }
        }

        for (int i = 0; i < nb; ++i) {
            lse_t[i] = mt[i] + std::log(st[i]);
            lse_s[i] = ms[i] + std::log(ss[i]);
        }

        stats.chunks_total += n_vchunks;
        float * dH_blk = grad_h_student ? (grad_h_student + static_cast<std::size_t>(n0) * D) : nullptr;

        // Pass 2: Accumulate KL and stream student gradients
        for (int c_idx = 0; c_idx < n_vchunks; ++c_idx) {
            const int v0 = c_idx * eff_vc;
            const int vc = std::min(eff_vc, V - v0);

            if (cfg.grad_filter_eps > 0.0f) {
                double max_p = 0.0;
                for (int i = 0; i < nb; ++i) {
                    const double pt = std::exp(cmax_t[static_cast<std::size_t>(c_idx) * eff_nb + i] - lse_t[i]);
                    const double ps = std::exp(cmax_s[static_cast<std::size_t>(c_idx) * eff_nb + i] - lse_s[i]);
                    if (pt > max_p) max_p = pt;
                    if (ps > max_p) max_p = ps;
                }
                if (max_p < static_cast<double>(cfg.grad_filter_eps)) {
                    ++stats.chunks_skipped;
                    continue;
                }
            }

            const float * W_c = W + static_cast<std::size_t>(v0) * D;
            const float * b_c = bias ? (bias + v0) : nullptr;
            detail::gemm_nt_f32(Ht_blk, W_c, b_c, zt_tile.data(), nb, vc, D);
            detail::gemm_nt_f32(Hs_blk, W_c, b_c, zs_tile.data(), nb, vc, D);

            for (int i = 0; i < nb; ++i) {
                const float * zti = zt_tile.data() + static_cast<std::size_t>(i) * vc;
                float * zsi = zs_tile.data() + static_cast<std::size_t>(i) * vc;
                const double lt = lse_t[i];
                const double ls = lse_s[i];
                for (int j = 0; j < vc; ++j) {
                    const double log_pt = static_cast<double>(zti[j]) - lt;
                    const double log_ps = static_cast<double>(zsi[j]) - ls;
                    const double pt = std::exp(log_pt);
                    const double ps = std::exp(log_ps);
                    total_kl += pt * (log_pt - log_ps);
                    zsi[j] = static_cast<float>((ps - pt) * upstream_val);
                }
            }

            if (need_backward) {
                if (dH_blk != nullptr) {
                    detail::accumulate_dh_f32(dH_blk, zs_tile.data(), W_c, nb, vc, D);
                }
                if (grad_w != nullptr) {
                    detail::accumulate_dw_f32(grad_w + static_cast<std::size_t>(v0) * D, zs_tile.data(), Hs_blk, nb, vc, D);
                }
                if (grad_b != nullptr) {
                    float * db_c = grad_b + v0;
                    for (int i = 0; i < nb; ++i) {
                        const float * zsi = zs_tile.data() + static_cast<std::size_t>(i) * vc;
                        for (int j = 0; j < vc; ++j) {
                            db_c[j] += zsi[j];
                        }
                    }
                }
            }
        }
    }

    if (out_stats) *out_stats = stats;
    return cfg.mean_reduction ? (total_kl / static_cast<double>(N)) : total_kl;
}

// Reference materialized [N, V] Linear + CE using the EXACT same AVX-512
// primitives, for apples-to-apples accuracy and cache-locality benchmarking.
inline double reference_materialized_ce_forward_backward(
    const float * H,
    const float * W,
    const float * bias,
    const int32_t * targets,
    int N,
    int D,
    int V,
    float * grad_h,
    float * grad_w,
    float * grad_b,
    const Config & cfg = Config{},
    std::size_t * out_logit_bytes = nullptr
) {
    if (grad_h != nullptr && N > 0 && D > 0) {
        std::memset(grad_h, 0, static_cast<std::size_t>(N) * D * sizeof(float));
    }
    if (grad_w != nullptr && V > 0 && D > 0) {
        std::memset(grad_w, 0, static_cast<std::size_t>(V) * D * sizeof(float));
    }
    if (grad_b != nullptr && V > 0) {
        std::memset(grad_b, 0, static_cast<std::size_t>(V) * sizeof(float));
    }
    if (N <= 0 || D <= 0 || V <= 0) {
        if (out_logit_bytes) *out_logit_bytes = 0;
        return 0.0;
    }

    int n_valid = 0;
    for (int i = 0; i < N; ++i) {
        if (targets[i] != cfg.ignore_index) ++n_valid;
    }
    if (n_valid == 0) {
        if (out_logit_bytes) *out_logit_bytes = 0;
        return 0.0;
    }

    std::vector<float> logits(static_cast<std::size_t>(N) * V);
    if (out_logit_bytes) *out_logit_bytes = logits.size() * sizeof(float);

    detail::gemm_nt_f32(H, W, bias, logits.data(), N, V, D);

    const float upstream_val = cfg.mean_reduction ? (1.0f / static_cast<float>(n_valid)) : 1.0f;
    double total_loss = 0.0;

    for (int i = 0; i < N; ++i) {
        float * zi = logits.data() + static_cast<std::size_t>(i) * V;
        const int32_t yi = targets[i];
        if (yi == cfg.ignore_index) {
            std::memset(zi, 0, static_cast<std::size_t>(V) * sizeof(float));
            continue;
        }
        float max_v = zi[0];
        for (int j = 1; j < V; ++j) {
            if (zi[j] > max_v) max_v = zi[j];
        }
        double sum_exp = 0.0;
        for (int j = 0; j < V; ++j) {
            sum_exp += std::exp(static_cast<double>(zi[j]) - static_cast<double>(max_v));
        }
        const double lse = static_cast<double>(max_v) + std::log(sum_exp);
        total_loss += (lse - static_cast<double>(zi[yi]));
        if (grad_h != nullptr || grad_w != nullptr || grad_b != nullptr) {
            for (int j = 0; j < V; ++j) {
                double p = std::exp(static_cast<double>(zi[j]) - lse);
                if (j == yi) p -= 1.0;
                zi[j] = static_cast<float>(p * upstream_val);
            }
        }
    }

    if (grad_h != nullptr) {
        detail::accumulate_dh_f32(grad_h, logits.data(), W, N, V, D);
    }
    if (grad_w != nullptr) {
        detail::accumulate_dw_f32(grad_w, logits.data(), H, N, V, D);
    }
    if (grad_b != nullptr) {
        for (int i = 0; i < N; ++i) {
            const float * zi = logits.data() + static_cast<std::size_t>(i) * V;
            for (int j = 0; j < V; ++j) {
                grad_b[j] += zi[j];
            }
        }
    }

    return cfg.mean_reduction ? (total_loss / static_cast<double>(n_valid)) : total_loss;
}

} // namespace fused_ce
} // namespace photon
