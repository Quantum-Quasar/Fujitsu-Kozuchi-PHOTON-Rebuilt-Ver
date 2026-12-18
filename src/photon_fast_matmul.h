#pragma once

// Fast Bilinear Matrix Multiplication for PHOTON:
//   1. Karstadt-Schwartz (SPAA 2017 / JACM 2020) Alternative-Basis Strassen:
//      Reduces the recursive bilinear addition constant from 18 (Strassen) and
//      15 (Winograd) down to 12 (3 in U_phi, 3 in V_psi, 6 in W_nu), lowering
//      the leading arithmetic coefficient from 7*n^log2(7) to 5*n^log2(7).
//      For PHOTON's static weight matrices (chunk_down/up, converter_down/up,
//      mtp_down/up), psi(W) is precomputed ONCE offline at load time, paying
//      ZERO online weight basis-transform cost during inference.
//   2. Winograd (1971) 7-mult / 15-add Strassen GEMM.
//   3. Exact reduced-multiplication bilinear tiles (2x2 KS/Winograd 7-mult,
//      3x3 Laderman 23-mult, 4x4 2-level KS 49-mult over R).
//   4. Cache- and register-blocked AVX-512 FMA (8x32) leaf micro-kernel with
//      AVX2 FMA (6x16) and portable scalar (4x4) fallbacks.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(__AVX512F__) || (defined(__AVX2__) && defined(__FMA__))
#include <immintrin.h>
#endif

namespace photon {
namespace fast_matmul {

// ============================================================================
// Architecture & Micro-Kernel Configuration
// ============================================================================

inline constexpr const char * active_isa_name() noexcept {
#if defined(__AVX512F__)
    return "avx512f";
#elif defined(__AVX2__) && defined(__FMA__)
    return "avx2_fma";
#else
    return "scalar";
#endif
}

struct OpCounts {
    uint64_t mul_ops = 0;
    uint64_t add_ops = 0;
    uint64_t basis_ops = 0;

    uint64_t total_ops() const noexcept { return mul_ops + add_ops + basis_ops; }
};

inline OpCounts schoolbook_ops(size_t M, size_t N, size_t K) noexcept {
    OpCounts c;
    c.mul_ops = static_cast<uint64_t>(M) * N * K;
    c.add_ops = static_cast<uint64_t>(M) * N * (K > 0 ? K - 1 : 0);
    return c;
}

inline OpCounts strassen_ops(size_t M, size_t N, size_t K, int depth) noexcept {
    if (depth <= 0) {
        return schoolbook_ops(M, N, K);
    }
    const size_t mh = (M + 1) / 2;
    const size_t nh = (N + 1) / 2;
    const size_t kh = (K + 1) / 2;
    const OpCounts sub = strassen_ops(mh, nh, kh, depth - 1);
    OpCounts c;
    c.mul_ops = 7 * sub.mul_ops;
    // Standard Strassen: 5 adds on A (mh*kh), 5 adds on B (kh*nh), 8 adds on C (mh*nh) = 18
    c.add_ops = 7 * sub.add_ops + 5ULL * mh * kh + 5ULL * kh * nh + 8ULL * mh * nh;
    return c;
}

inline OpCounts winograd_ops(size_t M, size_t N, size_t K, int depth) noexcept {
    if (depth <= 0) {
        return schoolbook_ops(M, N, K);
    }
    const size_t mh = (M + 1) / 2;
    const size_t nh = (N + 1) / 2;
    const size_t kh = (K + 1) / 2;
    const OpCounts sub = winograd_ops(mh, nh, kh, depth - 1);
    OpCounts c;
    c.mul_ops = 7 * sub.mul_ops;
    // Winograd: 4 adds on A, 4 adds on B, 7 adds on C = 15
    c.add_ops = 7 * sub.add_ops + 4ULL * mh * kh + 4ULL * kh * nh + 7ULL * mh * nh;
    return c;
}

inline OpCounts karstadt_schwartz_ops(size_t M, size_t N, size_t K, int depth,
                                      bool static_weight_pretransformed = true,
                                      bool preencoded_l1 = false) noexcept {
    if (depth <= 0) {
        return schoolbook_ops(M, N, K);
    }
    // Online basis transform cost: phi(A) = 3 adds/level, nu^{-1}(C) = 3 adds/level,
    // psi(B) = 0 online when pretransformed offline (3 adds/level otherwise).
    uint64_t basis_online = 0;
    size_t cur_m = M, cur_n = N, cur_k = K;
    for (int d = 0; d < depth; ++d) {
        const size_t mh = (cur_m + 1) / 2;
        const size_t nh = (cur_n + 1) / 2;
        const size_t kh = (cur_k + 1) / 2;
        const uint64_t blocks = 1ULL << (2 * d);
        basis_online += blocks * (3ULL * mh * kh + 3ULL * mh * nh);
        if (!static_weight_pretransformed) {
            basis_online += blocks * (3ULL * kh * nh);
        }
        cur_m = mh;
        cur_n = nh;
        cur_k = kh;
    }

    auto rec = [&](auto && self, size_t m, size_t n, size_t k, int d) -> OpCounts {
        if (d <= 0) {
            return schoolbook_ops(m, n, k);
        }
        const size_t mh = (m + 1) / 2;
        const size_t nh = (n + 1) / 2;
        const size_t kh = (k + 1) / 2;
        const OpCounts sub = self(self, mh, nh, kh, d - 1);
        OpCounts out;
        out.mul_ops = 7 * sub.mul_ops;
        // Karstadt-Schwartz core: U_phi = 3 adds, V_psi = 3 adds (0 if preencoded_l1 at d==1), W_nu = 6 adds
        const uint64_t v_adds = (preencoded_l1 && d == 1) ? 0ULL : 3ULL * kh * nh;
        out.add_ops = 7 * sub.add_ops + 3ULL * mh * kh + v_adds + 6ULL * mh * nh;
        return out;
    };

    OpCounts total = rec(rec, M, N, K, depth);
    total.basis_ops = basis_online;
    return total;
}

// ============================================================================
// Vectorized Row-Major Matrix Add / Sub / Linear Combination Primitives
// ============================================================================

inline void vec_add(const float * a, const float * b, float * dst, size_t n) noexcept {
    size_t i = 0;
#if defined(__AVX512F__)
    for (; i + 16 <= n; i += 16) {
        _mm512_storeu_ps(dst + i, _mm512_add_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i)));
    }
#elif defined(__AVX2__) && defined(__FMA__)
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(dst + i, _mm256_add_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
    }
#endif
    for (; i < n; ++i) {
        dst[i] = a[i] + b[i];
    }
}

inline void vec_sub(const float * a, const float * b, float * dst, size_t n) noexcept {
    size_t i = 0;
#if defined(__AVX512F__)
    for (; i + 16 <= n; i += 16) {
        _mm512_storeu_ps(dst + i, _mm512_sub_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i)));
    }
#elif defined(__AVX2__) && defined(__FMA__)
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(dst + i, _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
    }
#endif
    for (; i < n; ++i) {
        dst[i] = a[i] - b[i];
    }
}

inline void vec_ks_c0(const float * m0, const float * m3, const float * m4, const float * m6,
                      float * dst, size_t n) noexcept {
    // dst = m0 + m3 - m4 + m6
    size_t i = 0;
#if defined(__AVX512F__)
    for (; i + 16 <= n; i += 16) {
        __m512 v = _mm512_add_ps(_mm512_loadu_ps(m0 + i), _mm512_loadu_ps(m3 + i));
        v = _mm512_sub_ps(v, _mm512_loadu_ps(m4 + i));
        v = _mm512_add_ps(v, _mm512_loadu_ps(m6 + i));
        _mm512_storeu_ps(dst + i, v);
    }
#elif defined(__AVX2__) && defined(__FMA__)
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_add_ps(_mm256_loadu_ps(m0 + i), _mm256_loadu_ps(m3 + i));
        v = _mm256_sub_ps(v, _mm256_loadu_ps(m4 + i));
        v = _mm256_add_ps(v, _mm256_loadu_ps(m6 + i));
        _mm256_storeu_ps(dst + i, v);
    }
#endif
    for (; i < n; ++i) {
        dst[i] = m0[i] + m3[i] - m4[i] + m6[i];
    }
}

inline void vec_ks_nu_inv_c11(const float * c00, const float * c10, const float * c01,
                              float * c11, size_t n) noexcept {
    // c11 = c00 - c10 + c01 + c11  (in-place on c11 = C_tilde_3)
    size_t i = 0;
#if defined(__AVX512F__)
    for (; i + 16 <= n; i += 16) {
        __m512 v = _mm512_sub_ps(_mm512_loadu_ps(c00 + i), _mm512_loadu_ps(c10 + i));
        v = _mm512_add_ps(v, _mm512_loadu_ps(c01 + i));
        v = _mm512_add_ps(v, _mm512_loadu_ps(c11 + i));
        _mm512_storeu_ps(c11 + i, v);
    }
#elif defined(__AVX2__) && defined(__FMA__)
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_sub_ps(_mm256_loadu_ps(c00 + i), _mm256_loadu_ps(c10 + i));
        v = _mm256_add_ps(v, _mm256_loadu_ps(c01 + i));
        v = _mm256_add_ps(v, _mm256_loadu_ps(c11 + i));
        _mm256_storeu_ps(c11 + i, v);
    }
#endif
    for (; i < n; ++i) {
        c11[i] = c00[i] - c10[i] + c01[i] + c11[i];
    }
}

inline void mat_add(const float * A, size_t lda, const float * B, size_t ldb,
                    float * C, size_t ldc, size_t rows, size_t cols) noexcept {
    for (size_t i = 0; i < rows; ++i) {
        vec_add(A + i * lda, B + i * ldb, C + i * ldc, cols);
    }
}

inline void mat_sub(const float * A, size_t lda, const float * B, size_t ldb,
                    float * C, size_t ldc, size_t rows, size_t cols) noexcept {
    for (size_t i = 0; i < rows; ++i) {
        vec_sub(A + i * lda, B + i * ldb, C + i * ldc, cols);
    }
}

inline void mat_copy(const float * src, size_t lds, float * dst, size_t ldd,
                     size_t rows, size_t cols) noexcept {
    for (size_t i = 0; i < rows; ++i) {
        std::memcpy(dst + i * ldd, src + i * lds, cols * sizeof(float));
    }
}

// ============================================================================
// Reference Naive GEMM (for verification & baseline comparison)
// ============================================================================

inline void naive_gemm(const float * A, size_t lda,
                       const float * B, size_t ldb,
                       float * C, size_t ldc,
                       size_t M, size_t N, size_t K) noexcept {
    for (size_t i = 0; i < M; ++i) {
        float * ci = C + i * ldc;
        std::memset(ci, 0, N * sizeof(float));
        const float * ai = A + i * lda;
        for (size_t k = 0; k < K; ++k) {
            const float aik = ai[k];
            const float * bk = B + k * ldb;
            for (size_t j = 0; j < N; ++j) {
                ci[j] += aik * bk[j];
            }
        }
    }
}

// ============================================================================
// High-Performance Cache- & Register-Blocked Leaf GEMM
// (AVX-512 FMA 8x32, AVX2 FMA 6x16, Portable Scalar 4x4)
// ============================================================================

namespace detail {

#if defined(__AVX512F__)
constexpr size_t kMR = 8;
constexpr size_t kNR = 32;
constexpr size_t kMC = 128;
constexpr size_t kNC = 256;
constexpr size_t kKC = 256;
#elif defined(__AVX2__) && defined(__FMA__)
constexpr size_t kMR = 6;
constexpr size_t kNR = 16;
constexpr size_t kMC = 96;
constexpr size_t kNC = 192;
constexpr size_t kKC = 256;
#else
constexpr size_t kMR = 4;
constexpr size_t kNR = 4;
constexpr size_t kMC = 64;
constexpr size_t kNC = 64;
constexpr size_t kKC = 128;
#endif

// Pack an mc x kc block of A into MR-row micro-panels (each panel is kc * MR).
inline void pack_a_block(const float * A, size_t lda, float * dst,
                         size_t mc, size_t kc) noexcept {
    size_t i = 0;
    for (; i + kMR <= mc; i += kMR) {
        for (size_t k = 0; k < kc; ++k) {
            for (size_t r = 0; r < kMR; ++r) {
                *dst++ = A[(i + r) * lda + k];
            }
        }
    }
    if (i < mc) {
        const size_t rem = mc - i;
        for (size_t k = 0; k < kc; ++k) {
            for (size_t r = 0; r < rem; ++r) {
                *dst++ = A[(i + r) * lda + k];
            }
            for (size_t r = rem; r < kMR; ++r) {
                *dst++ = 0.0f;
            }
        }
    }
}

// Pack a kc x nc block of B into NR-col micro-panels (each panel is kc * NR).
inline void pack_b_block(const float * B, size_t ldb, float * dst,
                         size_t kc, size_t nc) noexcept {
    size_t j = 0;
    for (; j + kNR <= nc; j += kNR) {
        for (size_t k = 0; k < kc; ++k) {
            std::memcpy(dst, B + k * ldb + j, kNR * sizeof(float));
            dst += kNR;
        }
    }
    if (j < nc) {
        const size_t rem = nc - j;
        for (size_t k = 0; k < kc; ++k) {
            std::memcpy(dst, B + k * ldb + j, rem * sizeof(float));
            std::memset(dst + rem, 0, (kNR - rem) * sizeof(float));
            dst += kNR;
        }
    }
}

#if defined(__AVX512F__)
// 8x32 AVX-512 FMA micro-kernel: accumulates packed_a (kc x 8) * packed_b (kc x 32)
// into C (mr x nr) where mr <= 8, nr <= 32.
inline void microkernel_8x32(const float * __restrict pa,
                             const float * __restrict pb,
                             float * __restrict C, size_t ldc,
                             size_t kc, size_t mr, size_t nr,
                             bool accumulate) noexcept {
    __m512 c00 = _mm512_setzero_ps(), c01 = _mm512_setzero_ps();
    __m512 c10 = _mm512_setzero_ps(), c11 = _mm512_setzero_ps();
    __m512 c20 = _mm512_setzero_ps(), c21 = _mm512_setzero_ps();
    __m512 c30 = _mm512_setzero_ps(), c31 = _mm512_setzero_ps();
    __m512 c40 = _mm512_setzero_ps(), c41 = _mm512_setzero_ps();
    __m512 c50 = _mm512_setzero_ps(), c51 = _mm512_setzero_ps();
    __m512 c60 = _mm512_setzero_ps(), c61 = _mm512_setzero_ps();
    __m512 c70 = _mm512_setzero_ps(), c71 = _mm512_setzero_ps();

    for (size_t k = 0; k < kc; ++k) {
        const __m512 b0 = _mm512_loadu_ps(pb);
        const __m512 b1 = _mm512_loadu_ps(pb + 16);
        pb += 32;

        __m512 a0 = _mm512_set1_ps(pa[0]);
        c00 = _mm512_fmadd_ps(a0, b0, c00);
        c01 = _mm512_fmadd_ps(a0, b1, c01);

        __m512 a1 = _mm512_set1_ps(pa[1]);
        c10 = _mm512_fmadd_ps(a1, b0, c10);
        c11 = _mm512_fmadd_ps(a1, b1, c11);

        __m512 a2 = _mm512_set1_ps(pa[2]);
        c20 = _mm512_fmadd_ps(a2, b0, c20);
        c21 = _mm512_fmadd_ps(a2, b1, c21);

        __m512 a3 = _mm512_set1_ps(pa[3]);
        c30 = _mm512_fmadd_ps(a3, b0, c30);
        c31 = _mm512_fmadd_ps(a3, b1, c31);

        __m512 a4 = _mm512_set1_ps(pa[4]);
        c40 = _mm512_fmadd_ps(a4, b0, c40);
        c41 = _mm512_fmadd_ps(a4, b1, c41);

        __m512 a5 = _mm512_set1_ps(pa[5]);
        c50 = _mm512_fmadd_ps(a5, b0, c50);
        c51 = _mm512_fmadd_ps(a5, b1, c51);

        __m512 a6 = _mm512_set1_ps(pa[6]);
        c60 = _mm512_fmadd_ps(a6, b0, c60);
        c61 = _mm512_fmadd_ps(a6, b1, c61);

        __m512 a7 = _mm512_set1_ps(pa[7]);
        c70 = _mm512_fmadd_ps(a7, b0, c70);
        c71 = _mm512_fmadd_ps(a7, b1, c71);

        pa += 8;
    }

    if (mr == 8 && nr == 32) {
        if (accumulate) {
            _mm512_storeu_ps(C + 0 * ldc,      _mm512_add_ps(_mm512_loadu_ps(C + 0 * ldc),      c00));
            _mm512_storeu_ps(C + 0 * ldc + 16, _mm512_add_ps(_mm512_loadu_ps(C + 0 * ldc + 16), c01));
            _mm512_storeu_ps(C + 1 * ldc,      _mm512_add_ps(_mm512_loadu_ps(C + 1 * ldc),      c10));
            _mm512_storeu_ps(C + 1 * ldc + 16, _mm512_add_ps(_mm512_loadu_ps(C + 1 * ldc + 16), c11));
            _mm512_storeu_ps(C + 2 * ldc,      _mm512_add_ps(_mm512_loadu_ps(C + 2 * ldc),      c20));
            _mm512_storeu_ps(C + 2 * ldc + 16, _mm512_add_ps(_mm512_loadu_ps(C + 2 * ldc + 16), c21));
            _mm512_storeu_ps(C + 3 * ldc,      _mm512_add_ps(_mm512_loadu_ps(C + 3 * ldc),      c30));
            _mm512_storeu_ps(C + 3 * ldc + 16, _mm512_add_ps(_mm512_loadu_ps(C + 3 * ldc + 16), c31));
            _mm512_storeu_ps(C + 4 * ldc,      _mm512_add_ps(_mm512_loadu_ps(C + 4 * ldc),      c40));
            _mm512_storeu_ps(C + 4 * ldc + 16, _mm512_add_ps(_mm512_loadu_ps(C + 4 * ldc + 16), c41));
            _mm512_storeu_ps(C + 5 * ldc,      _mm512_add_ps(_mm512_loadu_ps(C + 5 * ldc),      c50));
            _mm512_storeu_ps(C + 5 * ldc + 16, _mm512_add_ps(_mm512_loadu_ps(C + 5 * ldc + 16), c51));
            _mm512_storeu_ps(C + 6 * ldc,      _mm512_add_ps(_mm512_loadu_ps(C + 6 * ldc),      c60));
            _mm512_storeu_ps(C + 6 * ldc + 16, _mm512_add_ps(_mm512_loadu_ps(C + 6 * ldc + 16), c61));
            _mm512_storeu_ps(C + 7 * ldc,      _mm512_add_ps(_mm512_loadu_ps(C + 7 * ldc),      c70));
            _mm512_storeu_ps(C + 7 * ldc + 16, _mm512_add_ps(_mm512_loadu_ps(C + 7 * ldc + 16), c71));
        } else {
            _mm512_storeu_ps(C + 0 * ldc,      c00); _mm512_storeu_ps(C + 0 * ldc + 16, c01);
            _mm512_storeu_ps(C + 1 * ldc,      c10); _mm512_storeu_ps(C + 1 * ldc + 16, c11);
            _mm512_storeu_ps(C + 2 * ldc,      c20); _mm512_storeu_ps(C + 2 * ldc + 16, c21);
            _mm512_storeu_ps(C + 3 * ldc,      c30); _mm512_storeu_ps(C + 3 * ldc + 16, c31);
            _mm512_storeu_ps(C + 4 * ldc,      c40); _mm512_storeu_ps(C + 4 * ldc + 16, c41);
            _mm512_storeu_ps(C + 5 * ldc,      c50); _mm512_storeu_ps(C + 5 * ldc + 16, c51);
            _mm512_storeu_ps(C + 6 * ldc,      c60); _mm512_storeu_ps(C + 6 * ldc + 16, c61);
            _mm512_storeu_ps(C + 7 * ldc,      c70); _mm512_storeu_ps(C + 7 * ldc + 16, c71);
        }
        return;
    }

    alignas(64) float tmp[8][32];
    _mm512_store_ps(tmp[0], c00); _mm512_store_ps(tmp[0] + 16, c01);
    _mm512_store_ps(tmp[1], c10); _mm512_store_ps(tmp[1] + 16, c11);
    _mm512_store_ps(tmp[2], c20); _mm512_store_ps(tmp[2] + 16, c21);
    _mm512_store_ps(tmp[3], c30); _mm512_store_ps(tmp[3] + 16, c31);
    _mm512_store_ps(tmp[4], c40); _mm512_store_ps(tmp[4] + 16, c41);
    _mm512_store_ps(tmp[5], c50); _mm512_store_ps(tmp[5] + 16, c51);
    _mm512_store_ps(tmp[6], c60); _mm512_store_ps(tmp[6] + 16, c61);
    _mm512_store_ps(tmp[7], c70); _mm512_store_ps(tmp[7] + 16, c71);
    for (size_t r = 0; r < mr; ++r) {
        float * row = C + r * ldc;
        if (accumulate) {
            for (size_t c = 0; c < nr; ++c) row[c] += tmp[r][c];
        } else {
            std::memcpy(row, tmp[r], nr * sizeof(float));
        }
    }
}
#elif defined(__AVX2__) && defined(__FMA__)
inline void microkernel_6x16(const float * __restrict pa,
                             const float * __restrict pb,
                             float * __restrict C, size_t ldc,
                             size_t kc, size_t mr, size_t nr,
                             bool accumulate) noexcept {
    __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
    __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
    __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps();
    __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps();
    __m256 c40 = _mm256_setzero_ps(), c41 = _mm256_setzero_ps();
    __m256 c50 = _mm256_setzero_ps(), c51 = _mm256_setzero_ps();

    for (size_t k = 0; k < kc; ++k) {
        const __m256 b0 = _mm256_loadu_ps(pb);
        const __m256 b1 = _mm256_loadu_ps(pb + 8);
        pb += 16;

        __m256 a0 = _mm256_broadcast_ss(pa + 0);
        c00 = _mm256_fmadd_ps(a0, b0, c00); c01 = _mm256_fmadd_ps(a0, b1, c01);
        __m256 a1 = _mm256_broadcast_ss(pa + 1);
        c10 = _mm256_fmadd_ps(a1, b0, c10); c11 = _mm256_fmadd_ps(a1, b1, c11);
        __m256 a2 = _mm256_broadcast_ss(pa + 2);
        c20 = _mm256_fmadd_ps(a2, b0, c20); c21 = _mm256_fmadd_ps(a2, b1, c21);
        __m256 a3 = _mm256_broadcast_ss(pa + 3);
        c30 = _mm256_fmadd_ps(a3, b0, c30); c31 = _mm256_fmadd_ps(a3, b1, c31);
        __m256 a4 = _mm256_broadcast_ss(pa + 4);
        c40 = _mm256_fmadd_ps(a4, b0, c40); c41 = _mm256_fmadd_ps(a4, b1, c41);
        __m256 a5 = _mm256_broadcast_ss(pa + 5);
        c50 = _mm256_fmadd_ps(a5, b0, c50); c51 = _mm256_fmadd_ps(a5, b1, c51);
        pa += 6;
    }

    alignas(32) float tmp[6][16];
    _mm256_store_ps(tmp[0], c00); _mm256_store_ps(tmp[0] + 8, c01);
    _mm256_store_ps(tmp[1], c10); _mm256_store_ps(tmp[1] + 8, c11);
    _mm256_store_ps(tmp[2], c20); _mm256_store_ps(tmp[2] + 8, c21);
    _mm256_store_ps(tmp[3], c30); _mm256_store_ps(tmp[3] + 8, c31);
    _mm256_store_ps(tmp[4], c40); _mm256_store_ps(tmp[4] + 8, c41);
    _mm256_store_ps(tmp[5], c50); _mm256_store_ps(tmp[5] + 8, c51);
    for (size_t r = 0; r < mr; ++r) {
        float * row = C + r * ldc;
        if (accumulate) {
            for (size_t c = 0; c < nr; ++c) row[c] += tmp[r][c];
        } else {
            std::memcpy(row, tmp[r], nr * sizeof(float));
        }
    }
}
#else
inline void microkernel_4x4(const float * pa, const float * pb,
                            float * C, size_t ldc,
                            size_t kc, size_t mr, size_t nr,
                            bool accumulate) noexcept {
    float acc[4][4] = {{0.0f}};
    for (size_t k = 0; k < kc; ++k) {
        const float b0 = pb[0], b1 = pb[1], b2 = pb[2], b3 = pb[3];
        pb += 4;
        for (size_t r = 0; r < 4; ++r) {
            const float ar = pa[r];
            acc[r][0] += ar * b0;
            acc[r][1] += ar * b1;
            acc[r][2] += ar * b2;
            acc[r][3] += ar * b3;
        }
        pa += 4;
    }
    for (size_t r = 0; r < mr; ++r) {
        float * row = C + r * ldc;
        if (accumulate) {
            for (size_t c = 0; c < nr; ++c) row[c] += acc[r][c];
        } else {
            for (size_t c = 0; c < nr; ++c) row[c] = acc[r][c];
        }
    }
}
#endif

inline void dispatch_microkernel(const float * pa, const float * pb,
                                 float * C, size_t ldc,
                                 size_t kc, size_t mr, size_t nr,
                                 bool accumulate) noexcept {
#if defined(__AVX512F__)
    microkernel_8x32(pa, pb, C, ldc, kc, mr, nr, accumulate);
#elif defined(__AVX2__) && defined(__FMA__)
    microkernel_6x16(pa, pb, C, ldc, kc, mr, nr, accumulate);
#else
    microkernel_4x4(pa, pb, C, ldc, kc, mr, nr, accumulate);
#endif
}

struct PackScratch {
    std::vector<float> a_buf;
    std::vector<float> b_buf;

    void ensure(size_t mc, size_t nc, size_t kc) {
        const size_t a_need = ((mc + kMR - 1) / kMR) * kMR * kc;
        const size_t b_need = ((nc + kNR - 1) / kNR) * kNR * kc;
        if (a_buf.size() < a_need) a_buf.resize(a_need);
        if (b_buf.size() < b_need) b_buf.resize(b_need);
    }
};

// Pre-packed B matrix in BLIS (jc, pc, jr) panel order for zero-pack leaf GEMM.
struct PrepackedB {
    size_t K = 0;
    size_t N = 0;
    std::vector<float> data;
    std::vector<size_t> block_offsets;  // indexed by [jc_idx * n_kc + pc_idx]
    size_t n_kc = 0;
    size_t n_nc = 0;

    void pack(const float * B, size_t ldb, size_t k_dim, size_t n_dim) {
        K = k_dim;
        N = n_dim;
        n_nc = (N + kNC - 1) / kNC;
        n_kc = (K + kKC - 1) / kKC;
        block_offsets.assign(n_nc * n_kc, 0);
        size_t total = 0;
        for (size_t jc_i = 0; jc_i < n_nc; ++jc_i) {
            const size_t j0 = jc_i * kNC;
            const size_t nc = std::min(kNC, N - j0);
            const size_t nc_pad = ((nc + kNR - 1) / kNR) * kNR;
            for (size_t pc_i = 0; pc_i < n_kc; ++pc_i) {
                const size_t k0 = pc_i * kKC;
                const size_t kc = std::min(kKC, K - k0);
                block_offsets[jc_i * n_kc + pc_i] = total;
                total += nc_pad * kc;
            }
        }
        data.resize(total);
        for (size_t jc_i = 0; jc_i < n_nc; ++jc_i) {
            const size_t j0 = jc_i * kNC;
            const size_t nc = std::min(kNC, N - j0);
            for (size_t pc_i = 0; pc_i < n_kc; ++pc_i) {
                const size_t k0 = pc_i * kKC;
                const size_t kc = std::min(kKC, K - k0);
                pack_b_block(B + k0 * ldb + j0, ldb,
                             data.data() + block_offsets[jc_i * n_kc + pc_i], kc, nc);
            }
        }
    }
};

inline void leaf_gemm_impl(const float * A, size_t lda,
                           const float * B, size_t ldb,
                           float * C, size_t ldc,
                           size_t M, size_t N, size_t K,
                           PackScratch & scratch) {
    if (M == 0 || N == 0) return;
    if (K == 0) {
        for (size_t i = 0; i < M; ++i) std::memset(C + i * ldc, 0, N * sizeof(float));
        return;
    }
    scratch.ensure(std::min(M, kMC), std::min(N, kNC), std::min(K, kKC));

    for (size_t j0 = 0; j0 < N; j0 += kNC) {
        const size_t nc = std::min(kNC, N - j0);
        for (size_t k0 = 0; k0 < K; k0 += kKC) {
            const size_t kc = std::min(kKC, K - k0);
            const bool accum = (k0 > 0);
            pack_b_block(B + k0 * ldb + j0, ldb, scratch.b_buf.data(), kc, nc);

            for (size_t i0 = 0; i0 < M; i0 += kMC) {
                const size_t mc = std::min(kMC, M - i0);
                pack_a_block(A + i0 * lda + k0, lda, scratch.a_buf.data(), mc, kc);

                size_t j_panel = 0;
                for (size_t jr = 0; jr < nc; jr += kNR, ++j_panel) {
                    const size_t nr = std::min(kNR, nc - jr);
                    const float * pb = scratch.b_buf.data() + j_panel * kNR * kc;
                    size_t i_panel = 0;
                    for (size_t ir = 0; ir < mc; ir += kMR, ++i_panel) {
                        const size_t mr = std::min(kMR, mc - ir);
                        const float * pa = scratch.a_buf.data() + i_panel * kMR * kc;
                        dispatch_microkernel(pa, pb, C + (i0 + ir) * ldc + (j0 + jr),
                                             ldc, kc, mr, nr, accum);
                    }
                }
            }
        }
    }
}

inline void leaf_gemm_prepacked_b(const float * A, size_t lda,
                                  const PrepackedB & B_packed,
                                  float * C, size_t ldc,
                                  size_t M,
                                  PackScratch & scratch) {
    const size_t N = B_packed.N;
    const size_t K = B_packed.K;
    if (M == 0 || N == 0) return;
    if (K == 0) {
        for (size_t i = 0; i < M; ++i) std::memset(C + i * ldc, 0, N * sizeof(float));
        return;
    }
    scratch.ensure(std::min(M, kMC), 0, std::min(K, kKC));

    for (size_t jc_i = 0; jc_i < B_packed.n_nc; ++jc_i) {
        const size_t j0 = jc_i * kNC;
        const size_t nc = std::min(kNC, N - j0);
        for (size_t pc_i = 0; pc_i < B_packed.n_kc; ++pc_i) {
            const size_t k0 = pc_i * kKC;
            const size_t kc = std::min(kKC, K - k0);
            const bool accum = (k0 > 0);
            const float * pb_base = B_packed.data.data() + B_packed.block_offsets[jc_i * B_packed.n_kc + pc_i];

            for (size_t i0 = 0; i0 < M; i0 += kMC) {
                const size_t mc = std::min(kMC, M - i0);
                pack_a_block(A + i0 * lda + k0, lda, scratch.a_buf.data(), mc, kc);

                size_t j_panel = 0;
                for (size_t jr = 0; jr < nc; jr += kNR, ++j_panel) {
                    const size_t nr = std::min(kNR, nc - jr);
                    const float * pb = pb_base + j_panel * kNR * kc;
                    size_t i_panel = 0;
                    for (size_t ir = 0; ir < mc; ir += kMR, ++i_panel) {
                        const size_t mr = std::min(kMR, mc - ir);
                        const float * pa = scratch.a_buf.data() + i_panel * kMR * kc;
                        dispatch_microkernel(pa, pb, C + (i0 + ir) * ldc + (j0 + jr),
                                             ldc, kc, mr, nr, accum);
                    }
                }
            }
        }
    }
}

}  // namespace detail

inline void blocked_gemm(const float * A, size_t lda,
                         const float * B, size_t ldb,
                         float * C, size_t ldc,
                         size_t M, size_t N, size_t K) {
    detail::PackScratch scratch;
    detail::leaf_gemm_impl(A, lda, B, ldb, C, ldc, M, N, K, scratch);
}

// ============================================================================
// Karstadt-Schwartz (2017/2020) Alternative-Basis Transform Primitives
//
// Exact verified invertible integer basis transformations (det = +-1):
//   phi(A):     [ A00+A11, A10+A11, A11, A01-A11 ]   (3 adds/level)
//   psi(B):     [ B00+B11, B00, B10-B00, B00+B01 ]   (3 adds/level, OFFLINE!)
//   nu^{-1}(C): [ C0, C2, C1, C0-C1+C2+C3 ]          (3 adds/level, IN-PLACE!)
//
// Exact verified 12-addition bilinear core in alternative basis:
//   U_phi (3 adds): [ A0, A1, A0-A2, A2, A0+A3, A1-A0, A3 ]
//   V_psi (3 adds): [ B0, B1, B3-B0, B2, B0-B1, B3, B0+B2 ]
//   W_nu  (6 adds):
//     Ct0 = M0 + M3 - M4 + M6
//     Ct1 = M1 + M3
//     Ct2 = M2 + M4
//     Ct3 = M5 - M6
// ============================================================================

namespace detail {

// Recursive basis transform phi^(depth)(src) -> dst (out-of-place, supports arbitrary depth >= 1).
// Dimensions rows and cols must be divisible by (1 << depth).
inline void ks_phi_recursive(const float * src, size_t lds,
                             float * dst, size_t ldd,
                             size_t rows, size_t cols, int depth,
                             std::vector<float> & tmp_buf) {
    if (depth <= 0) {
        if (src != dst || lds != ldd) {
            mat_copy(src, lds, dst, ldd, rows, cols);
        }
        return;
    }
    const size_t rh = rows / 2;
    const size_t ch = cols / 2;
    const float * a00 = src;
    const float * a01 = src + ch;
    const float * a10 = src + rh * lds;
    const float * a11 = src + rh * lds + ch;

    float * d00 = dst;
    float * d01 = dst + ch;
    float * d10 = dst + rh * ldd;
    float * d11 = dst + rh * ldd + ch;

    // Quadrant layout matches row-major [0, 1; 2, 3]:
    //   d00 = A00 + A11  (At0)
    //   d01 = A10 + A11  (At1)
    //   d10 = A11        (At2)
    //   d11 = A01 - A11  (At3)
    if (depth == 1) {
        mat_add(a00, lds, a11, lds, d00, ldd, rh, ch);
        mat_add(a10, lds, a11, lds, d01, ldd, rh, ch);
        mat_copy(a11, lds, d10, ldd, rh, ch);
        mat_sub(a01, lds, a11, lds, d11, ldd, rh, ch);
        return;
    }

    // For depth >= 2, apply outer phi into tmp_buf, then recurse on each quadrant into dst.
    const size_t q_elems = rh * ch;
    if (tmp_buf.size() < 4 * q_elems) {
        tmp_buf.resize(4 * q_elems);
    }
    float * t0 = tmp_buf.data();
    float * t1 = t0 + q_elems;
    float * t2 = t1 + q_elems;
    float * t3 = t2 + q_elems;
    mat_add(a00, lds, a11, lds, t0, ch, rh, ch);
    mat_add(a10, lds, a11, lds, t1, ch, rh, ch);
    mat_copy(a11, lds, t2, ch, rh, ch);
    mat_sub(a01, lds, a11, lds, t3, ch, rh, ch);

    std::vector<float> child_tmp;
    ks_phi_recursive(t0, ch, d00, ldd, rh, ch, depth - 1, child_tmp);
    ks_phi_recursive(t1, ch, d01, ldd, rh, ch, depth - 1, child_tmp);
    ks_phi_recursive(t2, ch, d10, ldd, rh, ch, depth - 1, child_tmp);
    ks_phi_recursive(t3, ch, d11, ldd, rh, ch, depth - 1, child_tmp);
}

// Recursive basis transform psi^(depth)(src) -> dst (run OFFLINE on static weights!).
inline void ks_psi_recursive(const float * src, size_t lds,
                             float * dst, size_t ldd,
                             size_t rows, size_t cols, int depth) {
    if (depth <= 0) {
        if (src != dst || lds != ldd) {
            mat_copy(src, lds, dst, ldd, rows, cols);
        }
        return;
    }
    const size_t rh = rows / 2;
    const size_t ch = cols / 2;
    const float * b00 = src;
    const float * b01 = src + ch;
    const float * b10 = src + rh * lds;
    const float * b11 = src + rh * lds + ch;

    float * d00 = dst;
    float * d01 = dst + ch;
    float * d10 = dst + rh * ldd;
    float * d11 = dst + rh * ldd + ch;

    //   d00 = B00 + B11  (Bt0)
    //   d01 = B00        (Bt1)
    //   d10 = B10 - B00  (Bt2)
    //   d11 = B00 + B01  (Bt3)
    if (depth == 1) {
        mat_add(b00, lds, b11, lds, d00, ldd, rh, ch);
        mat_copy(b00, lds, d01, ldd, rh, ch);
        mat_sub(b10, lds, b00, lds, d10, ldd, rh, ch);
        mat_add(b00, lds, b01, lds, d11, ldd, rh, ch);
        return;
    }

    const size_t q_elems = rh * ch;
    std::vector<float> tmp(4 * q_elems);
    float * t0 = tmp.data();
    float * t1 = t0 + q_elems;
    float * t2 = t1 + q_elems;
    float * t3 = t2 + q_elems;
    mat_add(b00, lds, b11, lds, t0, ch, rh, ch);
    mat_copy(b00, lds, t1, ch, rh, ch);
    mat_sub(b10, lds, b00, lds, t2, ch, rh, ch);
    mat_add(b00, lds, b01, lds, t3, ch, rh, ch);

    ks_psi_recursive(t0, ch, d00, ldd, rh, ch, depth - 1);
    ks_psi_recursive(t1, ch, d01, ldd, rh, ch, depth - 1);
    ks_psi_recursive(t2, ch, d10, ldd, rh, ch, depth - 1);
    ks_psi_recursive(t3, ch, d11, ldd, rh, ch, depth - 1);
}

// In-place inverse output basis transform nu^{-1}(C) (bottom-up for depth >= 1).
// Note: nu^{-1} maps [Ct0, Ct1, Ct2, Ct3] -> [C00=Ct0, C01=Ct2, C10=Ct1, C11=Ct0-Ct1+Ct2+Ct3].
// Because W_nu writes Ct0 into C00, Ct2 into C01, Ct1 into C10, and Ct3 into C11,
// we only need to apply the 3-add C11 = C00 - C10 + C01 + C11 in-place!
inline void ks_nu_inv_inplace(float * C, size_t ldc, size_t rows, size_t cols, int depth) noexcept {
    if (depth <= 0) return;
    const size_t rh = rows / 2;
    const size_t ch = cols / 2;
    float * c00 = C;
    float * c01 = C + ch;
    float * c10 = C + rh * ldc;
    float * c11 = C + rh * ldc + ch;

    if (depth > 1) {
        ks_nu_inv_inplace(c00, ldc, rh, ch, depth - 1);
        ks_nu_inv_inplace(c01, ldc, rh, ch, depth - 1);
        ks_nu_inv_inplace(c10, ldc, rh, ch, depth - 1);
        ks_nu_inv_inplace(c11, ldc, rh, ch, depth - 1);
    }

    for (size_t i = 0; i < rh; ++i) {
        vec_ks_nu_inv_c11(c00 + i * ldc, c10 + i * ldc, c01 + i * ldc, c11 + i * ldc, ch);
    }
}

// Recursive 12-addition Karstadt-Schwartz core on already basis-transformed
// At = phi^(depth)(A) and Bt = psi^(depth)(B), writing permuted Ct directly
// into C quadrants (C00=Ct0, C01=Ct2, C10=Ct1, C11=Ct3) so nu^{-1} is pure in-place!
inline void ks_core_recursive(const float * At, size_t lda,
                              const float * Bt, size_t ldb,
                              float * C, size_t ldc,
                              size_t M, size_t N, size_t K,
                              int depth,
                              PackScratch & scratch,
                              std::vector<float> & ws, size_t ws_offset) {
    if (depth <= 0) {
        leaf_gemm_impl(At, lda, Bt, ldb, C, ldc, M, N, K, scratch);
        return;
    }
    const size_t mh = M / 2;
    const size_t nh = N / 2;
    const size_t kh = K / 2;

    const float * a0 = At;
    const float * a1 = At + kh;
    const float * a2 = At + mh * lda;
    const float * a3 = At + mh * lda + kh;

    const float * b0 = Bt;
    const float * b1 = Bt + nh;
    const float * b2 = Bt + kh * ldb;
    const float * b3 = Bt + kh * ldb + nh;

    const size_t sa_sz = mh * kh;
    const size_t sb_sz = kh * nh;
    const size_t m_sz = mh * nh;
    // Workspace slice needed at this level: S_tmp (sa_sz), T_tmp (sb_sz), and 7 M_i (7*m_sz)
    // Wait: we can reuse M buffers to need only 4 M temporaries, or 7 for clarity.
    // Let's use 4 M temporaries + 1 S_tmp + 1 T_tmp to stay L2/L3 cache friendly!
    // Wait: let's check dependencies of W_nu:
    //   C00 (Ct0) = M0 + M3 - M4 + M6
    //   C10 (Ct1) = M1 + M3
    //   C01 (Ct2) = M2 + M4
    //   C11 (Ct3) = M5 - M6
    // With C's 4 quadrants as storage + only 3 M temporaries (m3, m4, m6):
    //   M0 -> C00
    //   M1 -> C10
    //   M2 -> C01
    //   M3 -> tmp_m3  => C10 += tmp_m3; C00 += tmp_m3
    //   M4 -> tmp_m4  => C01 += tmp_m4; C00 -= tmp_m4
    //   M5 -> C11
    //   M6 -> tmp_m6  => C00 += tmp_m6; C11 -= tmp_m6
    // ONLY 1 M-temporary needed at a time!! (tmp_m reused for M3, M4, M6!)
    // Total workspace per level = sa_sz + sb_sz + m_sz !! (Huge L2 cache win!)
    const size_t level_need = sa_sz + sb_sz + m_sz;
    if (ws.size() < ws_offset + level_need) {
        ws.resize(ws_offset + level_need);
    }
    const size_t child_offset = ws_offset + level_need;

    float * c00 = C;
    float * c01 = C + nh;
    float * c10 = C + mh * ldc;
    float * c11 = C + mh * ldc + nh;

    // M0 = a0 * b0 -> c00
    ks_core_recursive(a0, lda, b0, ldb, c00, ldc, mh, nh, kh, depth - 1, scratch, ws, child_offset);

    // M1 = a1 * b1 -> c10
    ks_core_recursive(a1, lda, b1, ldb, c10, ldc, mh, nh, kh, depth - 1, scratch, ws, child_offset);

    // M2 = (a0 - a2) * (b3 - b0) -> c01
    {
        float * sa = ws.data() + ws_offset;
        float * sb = sa + sa_sz;
        mat_sub(a0, lda, a2, lda, sa, kh, mh, kh);
        mat_sub(b3, ldb, b0, ldb, sb, nh, kh, nh);
        ks_core_recursive(sa, kh, sb, nh, c01, ldc, mh, nh, kh, depth - 1, scratch, ws, child_offset);
    }

    // M3 = a2 * b2 -> tmp_m; then c00 += tmp_m, c10 += tmp_m
    {
        float * tmp_m = ws.data() + ws_offset + sa_sz + sb_sz;
        ks_core_recursive(a2, lda, b2, ldb, tmp_m, nh, mh, nh, kh, depth - 1, scratch, ws, child_offset);
        tmp_m = ws.data() + ws_offset + sa_sz + sb_sz;  // re-read after possible child resize
        mat_add(c00, ldc, tmp_m, nh, c00, ldc, mh, nh);
        mat_add(c10, ldc, tmp_m, nh, c10, ldc, mh, nh);
    }

    // M4 = (a0 + a3) * (b0 - b1) -> tmp_m; then c01 += tmp_m, c00 -= tmp_m
    {
        float * sa = ws.data() + ws_offset;
        float * sb = sa + sa_sz;
        float * tmp_m = sb + sb_sz;
        mat_add(a0, lda, a3, lda, sa, kh, mh, kh);
        mat_sub(b0, ldb, b1, ldb, sb, nh, kh, nh);
        ks_core_recursive(sa, kh, sb, nh, tmp_m, nh, mh, nh, kh, depth - 1, scratch, ws, child_offset);
        tmp_m = ws.data() + ws_offset + sa_sz + sb_sz;
        mat_add(c01, ldc, tmp_m, nh, c01, ldc, mh, nh);
        mat_sub(c00, ldc, tmp_m, nh, c00, ldc, mh, nh);
    }

    // M5 = (a1 - a0) * b3 -> c11
    {
        float * sa = ws.data() + ws_offset;
        mat_sub(a1, lda, a0, lda, sa, kh, mh, kh);
        ks_core_recursive(sa, kh, b3, ldb, c11, ldc, mh, nh, kh, depth - 1, scratch, ws, child_offset);
    }

    // M6 = a3 * (b0 + b2) -> tmp_m; then c00 += tmp_m, c11 -= tmp_m
    {
        float * sb = ws.data() + ws_offset + sa_sz;
        float * tmp_m = sb + sb_sz;
        mat_add(b0, ldb, b2, ldb, sb, nh, kh, nh);
        ks_core_recursive(a3, lda, sb, nh, tmp_m, nh, mh, nh, kh, depth - 1, scratch, ws, child_offset);
        tmp_m = ws.data() + ws_offset + sa_sz + sb_sz;
        mat_add(c00, ldc, tmp_m, nh, c00, ldc, mh, nh);
        mat_sub(c11, ldc, tmp_m, nh, c11, ldc, mh, nh);
    }
}

}  // namespace detail

// ============================================================================
// KarstadtSchwartzMatrix: Static Weight Matrix Pre-Transformed Offline
// ============================================================================

struct KarstadtSchwartzWorkspace {
    std::vector<float> a_pad;
    std::vector<float> a_tilde;
    std::vector<float> c_pad;
    std::vector<float> phi_tmp;
    std::vector<float> rec_ws;
    detail::PackScratch pack_scratch;
};

class KarstadtSchwartzMatrix {
public:
    KarstadtSchwartzMatrix() = default;

    // Construct from row-major B[K x N].
    //   depth: 0 (blocked leaf only), 1 (1-level KS), 2 (2-level KS), or -1 (auto).
    //   preencode_level1: if true and depth == 1, precomputes & packs all 7 V_psi(psi(B))
    //                     operands offline (1.75x weight memory, ZERO online weight ops/packing).
    static KarstadtSchwartzMatrix from_row_major(const float * B, size_t K, size_t N,
                                                 int depth = -1,
                                                 size_t leaf_threshold = 128,
                                                 bool preencode_level1 = true) {
        KarstadtSchwartzMatrix mat;
        mat.init_impl(B, K, N, /*transposed=*/false, depth, leaf_threshold, preencode_level1);
        return mat;
    }

    // Construct from row-major W[N x K] representing linear layer Y = X * W^T
    // (PHOTON's native layout for chunk_down, chunk_up, converter_down/up, mtp_down/up).
    static KarstadtSchwartzMatrix from_row_major_transposed(const float * W, size_t N, size_t K,
                                                            int depth = -1,
                                                            size_t leaf_threshold = 128,
                                                            bool preencode_level1 = true) {
        KarstadtSchwartzMatrix mat;
        mat.init_impl(W, K, N, /*transposed=*/true, depth, leaf_threshold, preencode_level1);
        return mat;
    }

    size_t rows() const noexcept { return K_; }
    size_t cols() const noexcept { return N_; }
    int depth() const noexcept { return depth_; }
    bool is_preencoded_level1() const noexcept { return preencoded_l1_; }
    bool empty() const noexcept { return K_ == 0 || N_ == 0; }

    // Compute C[M x N] = A[M x K] * B[K x N] using pre-transformed static weight B.
    void gemm(const float * A, size_t lda, float * C, size_t ldc, size_t M,
              KarstadtSchwartzWorkspace & ws) const {
        if (M == 0 || N_ == 0) return;
        if (K_ == 0) {
            for (size_t i = 0; i < M; ++i) std::memset(C + i * ldc, 0, N_ * sizeof(float));
            return;
        }

        // Fall back to direct pre-packed leaf GEMM when M is small or depth == 0.
        if (depth_ == 0 || M < (1ULL << depth_) * 32) {
            detail::leaf_gemm_prepacked_b(A, lda, b_leaf_packed_, C, ldc, M, ws.pack_scratch);
            return;
        }

        const size_t align = size_t(1) << depth_;
        const size_t mp = ((M + align - 1) / align) * align;
        const size_t kp = K_pad_;
        const size_t np = N_pad_;

        // Copy & zero-pad A if needed.
        const float * a_src = A;
        size_t a_lds = lda;
        if (mp != M || kp != K_) {
            ws.a_pad.assign(mp * kp, 0.0f);
            for (size_t i = 0; i < M; ++i) {
                std::memcpy(ws.a_pad.data() + i * kp, A + i * lda, K_ * sizeof(float));
            }
            a_src = ws.a_pad.data();
            a_lds = kp;
        }

        float * c_dst = C;
        size_t c_ldc = ldc;
        const bool need_c_pad = (mp != M || np != N_);
        if (need_c_pad) {
            ws.c_pad.resize(mp * np);
            c_dst = ws.c_pad.data();
            c_ldc = np;
        }

        if (depth_ == 1 && preencoded_l1_) {
            // Fast 1-level static-weight Karstadt-Schwartz:
            // All 7 right-hand operands T0..T6 = V_psi(psi(B)) are ALREADY precomputed
            // and packed into AVX-512 panels offline!
            const size_t mh = mp / 2;
            const size_t nh = np / 2;
            const size_t kh = kp / 2;

            // Compute At = phi(A) into ws.a_tilde (3 quadrant adds)
            ws.a_tilde.resize(mp * kp);
            detail::ks_phi_recursive(a_src, a_lds, ws.a_tilde.data(), kp, mp, kp, 1, ws.phi_tmp);

            const float * a0 = ws.a_tilde.data();
            const float * a1 = a0 + kh;
            const float * a2 = a0 + mh * kp;
            const float * a3 = a2 + kh;

            const size_t sa_sz = mh * kh;
            const size_t m_sz = mh * nh;
            if (ws.rec_ws.size() < sa_sz + m_sz) {
                ws.rec_ws.resize(sa_sz + m_sz);
            }
            float * sa = ws.rec_ws.data();
            float * tmp_m = sa + sa_sz;

            float * c00 = c_dst;
            float * c01 = c_dst + nh;
            float * c10 = c_dst + mh * c_ldc;
            float * c11 = c_dst + mh * c_ldc + nh;

            // M0 = a0 * T0 -> c00
            detail::leaf_gemm_prepacked_b(a0, kp, b_l1_packed_[0], c00, c_ldc, mh, ws.pack_scratch);
            // M1 = a1 * T1 -> c10
            detail::leaf_gemm_prepacked_b(a1, kp, b_l1_packed_[1], c10, c_ldc, mh, ws.pack_scratch);
            // M2 = (a0 - a2) * T2 -> c01
            mat_sub(a0, kp, a2, kp, sa, kh, mh, kh);
            detail::leaf_gemm_prepacked_b(sa, kh, b_l1_packed_[2], c01, c_ldc, mh, ws.pack_scratch);
            // M3 = a2 * T3 -> tmp_m; c00 += tmp_m; c10 += tmp_m
            detail::leaf_gemm_prepacked_b(a2, kp, b_l1_packed_[3], tmp_m, nh, mh, ws.pack_scratch);
            mat_add(c00, c_ldc, tmp_m, nh, c00, c_ldc, mh, nh);
            mat_add(c10, c_ldc, tmp_m, nh, c10, c_ldc, mh, nh);
            // M4 = (a0 + a3) * T4 -> tmp_m; c01 += tmp_m; c00 -= tmp_m
            mat_add(a0, kp, a3, kp, sa, kh, mh, kh);
            detail::leaf_gemm_prepacked_b(sa, kh, b_l1_packed_[4], tmp_m, nh, mh, ws.pack_scratch);
            mat_add(c01, c_ldc, tmp_m, nh, c01, c_ldc, mh, nh);
            mat_sub(c00, c_ldc, tmp_m, nh, c00, c_ldc, mh, nh);
            // M5 = (a1 - a0) * T5 -> c11
            mat_sub(a1, kp, a0, kp, sa, kh, mh, kh);
            detail::leaf_gemm_prepacked_b(sa, kh, b_l1_packed_[5], c11, c_ldc, mh, ws.pack_scratch);
            // M6 = a3 * T6 -> tmp_m; c00 += tmp_m; c11 -= tmp_m
            detail::leaf_gemm_prepacked_b(a3, kp, b_l1_packed_[6], tmp_m, nh, mh, ws.pack_scratch);
            mat_add(c00, c_ldc, tmp_m, nh, c00, c_ldc, mh, nh);
            mat_sub(c11, c_ldc, tmp_m, nh, c11, c_ldc, mh, nh);

            // In-place nu^{-1}(C): 3 quadrant adds!
            detail::ks_nu_inv_inplace(c_dst, c_ldc, mp, np, 1);
        } else {
            // General 1-level or 2-level Karstadt-Schwartz using offline psi^(depth)(B) (1.0x weight memory).
            ws.a_tilde.resize(mp * kp);
            detail::ks_phi_recursive(a_src, a_lds, ws.a_tilde.data(), kp, mp, kp, depth_, ws.phi_tmp);
            detail::ks_core_recursive(ws.a_tilde.data(), kp,
                                      b_tilde_.data(), np,
                                      c_dst, c_ldc,
                                      mp, np, kp,
                                      depth_, ws.pack_scratch, ws.rec_ws, 0);
            detail::ks_nu_inv_inplace(c_dst, c_ldc, mp, np, depth_);
        }

        if (need_c_pad) {
            for (size_t i = 0; i < M; ++i) {
                std::memcpy(C + i * ldc, c_dst + i * c_ldc, N_ * sizeof(float));
            }
        }
    }

    // Convenience overload with internal workspace.
    void gemm(const float * A, size_t lda, float * C, size_t ldc, size_t M) const {
        KarstadtSchwartzWorkspace ws;
        gemm(A, lda, C, ldc, M, ws);
    }

private:
    void init_impl(const float * src, size_t K, size_t N, bool transposed,
                   int depth, size_t leaf_threshold, bool preencode_level1) {
        K_ = K;
        N_ = N;
        if (K == 0 || N == 0) {
            depth_ = 0;
            return;
        }
        // Build contiguous row-major B[K x N]
        std::vector<float> b_raw(K * N);
        if (!transposed) {
            std::memcpy(b_raw.data(), src, K * N * sizeof(float));
        } else {
            for (size_t n = 0; n < N; ++n) {
                const float * w_row = src + n * K;
                for (size_t k = 0; k < K; ++k) {
                    b_raw[k * N + n] = w_row[k];
                }
            }
        }
        // Always pre-pack B for small-M fallback
        b_leaf_packed_.pack(b_raw.data(), N, K, N);

        if (depth < 0) {
            const size_t min_kn = std::min(K, N);
            if (min_kn >= 4 * leaf_threshold) {
                depth_ = 2;
            } else if (min_kn >= 2 * leaf_threshold) {
                depth_ = 1;
            } else {
                depth_ = 0;
            }
        } else {
            depth_ = std::max(0, std::min(depth, 2));
        }
        if (depth_ == 0) {
            return;
        }

        const size_t align = size_t(1) << depth_;
        K_pad_ = ((K + align - 1) / align) * align;
        N_pad_ = ((N + align - 1) / align) * align;

        std::vector<float> b_pad(K_pad_ * N_pad_, 0.0f);
        for (size_t k = 0; k < K; ++k) {
            std::memcpy(b_pad.data() + k * N_pad_, b_raw.data() + k * N, N * sizeof(float));
        }

        // Offline basis transform: Bt = psi^(depth)(B)  [PAID ONCE AT LOAD TIME!]
        b_tilde_.resize(K_pad_ * N_pad_);
        detail::ks_psi_recursive(b_pad.data(), N_pad_, b_tilde_.data(), N_pad_, K_pad_, N_pad_, depth_);

        preencoded_l1_ = (depth_ == 1 && preencode_level1);
        if (preencoded_l1_) {
            const size_t kh = K_pad_ / 2;
            const size_t nh = N_pad_ / 2;
            const float * b0 = b_tilde_.data();
            const float * b1 = b0 + nh;
            const float * b2 = b0 + kh * N_pad_;
            const float * b3 = b2 + nh;

            std::vector<float> tmp(kh * nh);
            // V_psi: [b0, b1, b3-b0, b2, b0-b1, b3, b0+b2]
            b_l1_packed_[0].pack(b0, N_pad_, kh, nh);
            b_l1_packed_[1].pack(b1, N_pad_, kh, nh);
            mat_sub(b3, N_pad_, b0, N_pad_, tmp.data(), nh, kh, nh);
            b_l1_packed_[2].pack(tmp.data(), nh, kh, nh);
            b_l1_packed_[3].pack(b2, N_pad_, kh, nh);
            mat_sub(b0, N_pad_, b1, N_pad_, tmp.data(), nh, kh, nh);
            b_l1_packed_[4].pack(tmp.data(), nh, kh, nh);
            b_l1_packed_[5].pack(b3, N_pad_, kh, nh);
            mat_add(b0, N_pad_, b2, N_pad_, tmp.data(), nh, kh, nh);
            b_l1_packed_[6].pack(tmp.data(), nh, kh, nh);
        }
    }

    size_t K_ = 0;
    size_t N_ = 0;
    size_t K_pad_ = 0;
    size_t N_pad_ = 0;
    int depth_ = 0;
    bool preencoded_l1_ = false;
    std::vector<float> b_tilde_;
    detail::PrepackedB b_leaf_packed_;
    std::array<detail::PrepackedB, 7> b_l1_packed_;
};

// ============================================================================
// WinogradStrassenGemm: Exact 7-Mult, 15-Add Strassen-Winograd GEMM
// ============================================================================

class WinogradStrassenGemm {
public:
    static void gemm(const float * A, size_t lda,
                     const float * B, size_t ldb,
                     float * C, size_t ldc,
                     size_t M, size_t N, size_t K,
                     int depth = -1, size_t leaf_threshold = 128) {
        if (M == 0 || N == 0) return;
        if (K == 0) {
            for (size_t i = 0; i < M; ++i) std::memset(C + i * ldc, 0, N * sizeof(float));
            return;
        }
        int d = depth;
        if (d < 0) {
            const size_t min_d = std::min({M, N, K});
            if (min_d >= 4 * leaf_threshold) d = 2;
            else if (min_d >= 2 * leaf_threshold) d = 1;
            else d = 0;
        }
        d = std::max(0, std::min(d, 3));
        detail::PackScratch scratch;
        if (d == 0) {
            detail::leaf_gemm_impl(A, lda, B, ldb, C, ldc, M, N, K, scratch);
            return;
        }

        const size_t align = size_t(1) << d;
        const size_t mp = ((M + align - 1) / align) * align;
        const size_t np = ((N + align - 1) / align) * align;
        const size_t kp = ((K + align - 1) / align) * align;

        const bool pad_a = (mp != M || kp != K);
        const bool pad_b = (kp != K || np != N);
        const bool pad_c = (mp != M || np != N);

        std::vector<float> a_buf, b_buf, c_buf;
        const float * a_ptr = A;
        size_t a_ld = lda;
        if (pad_a) {
            a_buf.assign(mp * kp, 0.0f);
            for (size_t i = 0; i < M; ++i) std::memcpy(a_buf.data() + i * kp, A + i * lda, K * sizeof(float));
            a_ptr = a_buf.data();
            a_ld = kp;
        }
        const float * b_ptr = B;
        size_t b_ld = ldb;
        if (pad_b) {
            b_buf.assign(kp * np, 0.0f);
            for (size_t k = 0; k < K; ++k) std::memcpy(b_buf.data() + k * np, B + k * ldb, N * sizeof(float));
            b_ptr = b_buf.data();
            b_ld = np;
        }
        float * c_ptr = C;
        size_t c_ld = ldc;
        if (pad_c) {
            c_buf.resize(mp * np);
            c_ptr = c_buf.data();
            c_ld = np;
        }

        winograd_rec(a_ptr, a_ld, b_ptr, b_ld, c_ptr, c_ld, mp, np, kp, d, scratch);

        if (pad_c) {
            for (size_t i = 0; i < M; ++i) std::memcpy(C + i * ldc, c_ptr + i * c_ld, N * sizeof(float));
        }
    }

private:
    static void winograd_rec(const float * A, size_t lda,
                             const float * B, size_t ldb,
                             float * C, size_t ldc,
                             size_t M, size_t N, size_t K,
                             int depth, detail::PackScratch & scratch) {
        if (depth <= 0) {
            detail::leaf_gemm_impl(A, lda, B, ldb, C, ldc, M, N, K, scratch);
            return;
        }
        const size_t mh = M / 2;
        const size_t nh = N / 2;
        const size_t kh = K / 2;

        const float * a00 = A;
        const float * a01 = A + kh;
        const float * a10 = A + mh * lda;
        const float * a11 = A + mh * lda + kh;

        const float * b00 = B;
        const float * b01 = B + nh;
        const float * b10 = B + kh * ldb;
        const float * b11 = B + kh * ldb + nh;

        // 4 additions on A
        std::vector<float> s1(mh * kh), s2(mh * kh), s3(mh * kh), s4(mh * kh);
        mat_add(a10, lda, a11, lda, s1.data(), kh, mh, kh);         // S1 = A10 + A11
        mat_sub(s1.data(), kh, a00, lda, s2.data(), kh, mh, kh);    // S2 = S1 - A00
        mat_sub(a00, lda, a10, lda, s3.data(), kh, mh, kh);         // S3 = A00 - A10
        mat_sub(a01, lda, s2.data(), kh, s4.data(), kh, mh, kh);    // S4 = A01 - S2

        // 4 additions on B
        std::vector<float> t1(kh * nh), t2(kh * nh), t3(kh * nh), t4(kh * nh);
        mat_sub(b01, ldb, b00, ldb, t1.data(), nh, kh, nh);         // T1 = B01 - B00
        mat_sub(b11, ldb, t1.data(), nh, t2.data(), nh, kh, nh);    // T2 = B11 - T1
        mat_sub(b11, ldb, b01, ldb, t3.data(), nh, kh, nh);         // T3 = B11 - B01
        mat_sub(t2.data(), nh, b10, ldb, t4.data(), nh, kh, nh);    // T4 = T2 - B10

        // 7 multiplications
        std::vector<float> m1(mh * nh), m2(mh * nh), m3(mh * nh), m4(mh * nh);
        std::vector<float> m5(mh * nh), m6(mh * nh), m7(mh * nh);
        winograd_rec(a00, lda, b00, ldb, m1.data(), nh, mh, nh, kh, depth - 1, scratch);
        winograd_rec(a01, lda, b10, ldb, m2.data(), nh, mh, nh, kh, depth - 1, scratch);
        winograd_rec(s4.data(), kh, b11, ldb, m3.data(), nh, mh, nh, kh, depth - 1, scratch);
        winograd_rec(a11, lda, t4.data(), nh, m4.data(), nh, mh, nh, kh, depth - 1, scratch);
        winograd_rec(s1.data(), kh, t1.data(), nh, m5.data(), nh, mh, nh, kh, depth - 1, scratch);
        winograd_rec(s2.data(), kh, t2.data(), nh, m6.data(), nh, mh, nh, kh, depth - 1, scratch);
        winograd_rec(s3.data(), kh, t3.data(), nh, m7.data(), nh, mh, nh, kh, depth - 1, scratch);

        // 7 additions on C
        float * c00 = C;
        float * c01 = C + nh;
        float * c10 = C + mh * ldc;
        float * c11 = C + mh * ldc + nh;

        std::vector<float> u2(mh * nh), u3(mh * nh), u4(mh * nh);
        mat_add(m1.data(), nh, m2.data(), nh, c00, ldc, mh, nh);        // C00 = U1 = M1 + M2
        mat_add(m1.data(), nh, m6.data(), nh, u2.data(), nh, mh, nh);   // U2 = M1 + M6
        mat_add(u2.data(), nh, m7.data(), nh, u3.data(), nh, mh, nh);   // U3 = U2 + M7
        mat_add(u2.data(), nh, m5.data(), nh, u4.data(), nh, mh, nh);   // U4 = U2 + M5
        mat_add(u4.data(), nh, m3.data(), nh, c01, ldc, mh, nh);        // C01 = U5 = U4 + M3
        mat_sub(u3.data(), nh, m4.data(), nh, c10, ldc, mh, nh);        // C10 = U6 = U3 - M4
        mat_add(u3.data(), nh, m5.data(), nh, c11, ldc, mh, nh);        // C11 = U7 = U3 + M5
    }
};

// ============================================================================
// BilinearTileGemm: Exact Reduced-Multiplication Small-Tile Verifiers
// ============================================================================

struct BilinearTileGemm {
    // Exact 2x2 Karstadt-Schwartz (7 scalar mults, 12 core adds + basis transforms)
    static void matmul_2x2_karstadt_schwartz(const float A[4], const float B[4], float C[4]) noexcept {
        // phi(A)
        const float a0 = A[0] + A[3];
        const float a1 = A[2] + A[3];
        const float a2 = A[3];
        const float a3 = A[1] - A[3];
        // psi(B)
        const float b0 = B[0] + B[3];
        const float b1 = B[0];
        const float b2 = B[2] - B[0];
        const float b3 = B[0] + B[1];
        // 7 multiplications with 3 U_phi adds + 3 V_psi adds
        const float m0 = a0 * b0;
        const float m1 = a1 * b1;
        const float m2 = (a0 - a2) * (b3 - b0);
        const float m3 = a2 * b2;
        const float m4 = (a0 + a3) * (b0 - b1);
        const float m5 = (a1 - a0) * b3;
        const float m6 = a3 * (b0 + b2);
        // W_nu (6 adds)
        const float ct0 = m0 + m3 - m4 + m6;
        const float ct1 = m1 + m3;
        const float ct2 = m2 + m4;
        const float ct3 = m5 - m6;
        // nu^{-1}(Ct) (3 adds)
        C[0] = ct0;
        C[1] = ct2;
        C[2] = ct1;
        C[3] = ct0 - ct1 + ct2 + ct3;
    }

    // Exact 2x2 Winograd (7 scalar mults, 15 adds)
    static void matmul_2x2_winograd(const float A[4], const float B[4], float C[4]) noexcept {
        const float s1 = A[2] + A[3];
        const float s2 = s1 - A[0];
        const float s3 = A[0] - A[2];
        const float s4 = A[1] - s2;
        const float t1 = B[1] - B[0];
        const float t2 = B[3] - t1;
        const float t3 = B[3] - B[1];
        const float t4 = t2 - B[2];
        const float m1 = A[0] * B[0];
        const float m2 = A[1] * B[2];
        const float m3 = s4 * B[3];
        const float m4 = A[3] * t4;
        const float m5 = s1 * t1;
        const float m6 = s2 * t2;
        const float m7 = s3 * t3;
        const float u2 = m1 + m6;
        const float u3 = u2 + m7;
        const float u4 = u2 + m5;
        C[0] = m1 + m2;
        C[1] = u4 + m3;
        C[2] = u3 - m4;
        C[3] = u3 + m5;
    }

    // Exact 3x3 Laderman (1976): 23 scalar multiplications (vs 27 schoolbook)
    static void matmul_3x3_laderman(const float A[9], const float B[9], float C[9]) noexcept {
        const float a11 = A[0], a12 = A[1], a13 = A[2];
        const float a21 = A[3], a22 = A[4], a23 = A[5];
        const float a31 = A[6], a32 = A[7], a33 = A[8];
        const float b11 = B[0], b12 = B[1], b13 = B[2];
        const float b21 = B[3], b22 = B[4], b23 = B[5];
        const float b31 = B[6], b32 = B[7], b33 = B[8];

        const float m1  = (a11 + a12 + a13 - a21 - a22 - a32 - a33) * b22;
        const float m2  = (a11 - a21) * (-b12 + b22);
        const float m3  = a22 * (-b11 + b12 + b21 - b22 - b23 - b31 + b33);
        const float m4  = (-a11 + a21 + a22) * (b11 - b12 + b22);
        const float m5  = (a21 + a22) * (-b11 + b12);
        const float m6  = a11 * b11;
        const float m7  = (-a11 + a31 + a32) * (b11 - b13 + b23);
        const float m8  = (-a11 + a31) * (b13 - b23);
        const float m9  = (a31 + a32) * (-b11 + b13);
        const float m10 = (a11 + a12 + a13 - a22 - a23 - a31 - a32) * b23;
        const float m11 = a32 * (-b11 + b13 + b21 - b22 - b23 - b31 + b32);
        const float m12 = (-a13 + a32 + a33) * (b22 + b31 - b32);
        const float m13 = (a13 - a33) * (b22 - b32);
        const float m14 = a13 * b31;
        const float m15 = (a32 + a33) * (-b31 + b32);
        const float m16 = (-a13 + a22 + a23) * (b23 + b31 - b33);
        const float m17 = (a13 - a23) * (b23 - b33);
        const float m18 = (a22 + a23) * (-b31 + b33);
        const float m19 = a12 * b21;
        const float m20 = a23 * b32;
        const float m21 = a21 * b13;
        const float m22 = a31 * b12;
        const float m23 = a33 * b33;

        C[0] = m6 + m14 + m19;
        C[1] = m1 + m4 + m5 + m6 + m12 + m14 + m15;
        C[2] = m6 + m7 + m9 + m10 + m14 + m16 + m18;
        C[3] = m2 + m3 + m4 + m6 + m14 + m16 + m17;
        C[4] = m2 + m4 + m5 + m6 + m20;
        C[5] = m14 + m16 + m17 + m18 + m21;
        C[6] = m6 + m7 + m8 + m11 + m12 + m13 + m14;
        C[7] = m12 + m13 + m14 + m15 + m22;
        C[8] = m6 + m7 + m8 + m9 + m23;
    }

    // Exact 4x4 2-level Karstadt-Schwartz: 49 scalar multiplications over R
    // (vs 64 schoolbook = 23.4% fewer mults; lower leading constant than
    // AlphaEvolve/Dumas-Pernet-Sedoglavic 48-mult rational schemes for practical sizes).
    static void matmul_4x4_karstadt_schwartz(const float A[16], const float B[16], float C[16]) noexcept {
        float At[16], Bt[16];
        std::vector<float> tmp;
        detail::ks_phi_recursive(A, 4, At, 4, 4, 4, 2, tmp);
        detail::ks_psi_recursive(B, 4, Bt, 4, 4, 4, 2);

        auto tile_add = [](const float * x, size_t ldx, const float * y, size_t ldy,
                           float * z, size_t ldz, size_t h) noexcept {
            for (size_t i = 0; i < h; ++i)
                for (size_t j = 0; j < h; ++j)
                    z[i * ldz + j] = x[i * ldx + j] + y[i * ldy + j];
        };
        auto tile_sub = [](const float * x, size_t ldx, const float * y, size_t ldy,
                           float * z, size_t ldz, size_t h) noexcept {
            for (size_t i = 0; i < h; ++i)
                for (size_t j = 0; j < h; ++j)
                    z[i * ldz + j] = x[i * ldx + j] - y[i * ldy + j];
        };

        // Execute 2-level KS core down to scalar products (49 mults total)
        auto scalar_mul = [&](const float * a, size_t lda, const float * b, size_t ldb,
                              float * c, size_t ldc, auto && self, int d) -> void {
            if (d == 0) {
                c[0] = a[0] * b[0];
                return;
            }
            const size_t h = size_t(1) << (d - 1);
            const float * a0 = a;
            const float * a1 = a + h;
            const float * a2 = a + h * lda;
            const float * a3 = a + h * lda + h;
            const float * b0 = b;
            const float * b1 = b + h;
            const float * b2 = b + h * ldb;
            const float * b3 = b + h * ldb + h;
            float * c00 = c;
            float * c01 = c + h;
            float * c10 = c + h * ldc;
            float * c11 = c + h * ldc + h;

            float sa[4], sb[4], tm[4];
            self(a0, lda, b0, ldb, c00, ldc, self, d - 1);
            self(a1, lda, b1, ldb, c10, ldc, self, d - 1);
            tile_sub(a0, lda, a2, lda, sa, h, h);
            tile_sub(b3, ldb, b0, ldb, sb, h, h);
            self(sa, h, sb, h, c01, ldc, self, d - 1);
            self(a2, lda, b2, ldb, tm, h, self, d - 1);
            tile_add(c00, ldc, tm, h, c00, ldc, h);
            tile_add(c10, ldc, tm, h, c10, ldc, h);
            tile_add(a0, lda, a3, lda, sa, h, h);
            tile_sub(b0, ldb, b1, ldb, sb, h, h);
            self(sa, h, sb, h, tm, h, self, d - 1);
            tile_add(c01, ldc, tm, h, c01, ldc, h);
            tile_sub(c00, ldc, tm, h, c00, ldc, h);
            tile_sub(a1, lda, a0, lda, sa, h, h);
            self(sa, h, b3, ldb, c11, ldc, self, d - 1);
            tile_add(b0, ldb, b2, ldb, sb, h, h);
            self(a3, lda, sb, h, tm, h, self, d - 1);
            tile_add(c00, ldc, tm, h, c00, ldc, h);
            tile_sub(c11, ldc, tm, h, c11, ldc, h);
        };
        scalar_mul(At, 4, Bt, 4, C, 4, scalar_mul, 2);
        detail::ks_nu_inv_inplace(C, 4, 4, 4, 2);
    }
};

}  // namespace fast_matmul
}  // namespace photon
