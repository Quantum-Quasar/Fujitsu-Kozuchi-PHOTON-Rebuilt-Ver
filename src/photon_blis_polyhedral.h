#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(__AVX512F__)
#include <immintrin.h>
#endif

namespace photon {
namespace blis_polyhedral {

// =============================================================================
// Analytical BLIS/GotoBLAS Polyhedral Cache-Blocking Tile Solver +
// AVX-512 6x16 Register-Blocked GEMM Microkernel
//
// Solves cache-capacity-constrained tile dimensions (Mc, Kc, Nc) analytically
// from hardware L1D / L2 / L3 cache sizes so that:
//   - B panel (Kc x Nr) stays resident in L1D
//   - A panel (Mc x Kc) stays resident in L2
//   - B macro-panel (Kc x Nc) stays resident in L3
// minimizing memory-traffic bytes/FLOP for PHOTON's rectangular sidecar shapes.
// =============================================================================

struct BlisTilePlan {
    int Mr = 6;
    int Nr = 16;
    int Mc = 96;
    int Kc = 256;
    int Nc = 512;
    double est_arithmetic_intensity = 0.0; // FLOPs per byte from DRAM/L3
};

inline BlisTilePlan solve_blis_tiles(
    int l1d_bytes = 48 * 1024,
    int l2_bytes = 1024 * 1024,
    int l3_bytes = 16 * 1024 * 1024) {
    BlisTilePlan p;
    p.Mr = 6;
    p.Nr = 16;
    // Keep Kc * Nr * 4 bytes <= 50% of L1D
    int kc_raw = (l1d_bytes / 2) / (p.Nr * 4);
    p.Kc = std::max(64, std::min(512, (kc_raw / 16) * 16));
    // Keep Mc * Kc * 4 bytes <= 50% of L2
    int mc_raw = (l2_bytes / 2) / (p.Kc * 4);
    p.Mc = std::max(p.Mr, std::min(512, (mc_raw / p.Mr) * p.Mr));
    // Keep Kc * Nc * 4 bytes <= 50% of L3
    int nc_raw = (l3_bytes / 2) / (p.Kc * 4);
    p.Nc = std::max(p.Nr, std::min(2048, (nc_raw / p.Nr) * p.Nr));

    // Operational intensity: 2*Mc*Kc*Nc / (4*(Mc*Kc + Kc*Nc + Mc*Nc))
    double flops = 2.0 * p.Mc * p.Kc * p.Nc;
    double bytes = 4.0 * (static_cast<double>(p.Mc) * p.Kc +
                          static_cast<double>(p.Kc) * p.Nc +
                          static_cast<double>(p.Mc) * p.Nc);
    p.est_arithmetic_intensity = flops / bytes;
    return p;
}

// 6x16 AVX-512 FMA register-blocked microkernel: C[6, 16] += A[6, K] * B[K, 16]
inline void microkernel_6x16_avx512(
    int K, const float* A, int lda, const float* B, int ldb, float* C, int ldc) {
#if defined(__AVX512F__)
    __m512 c0 = _mm512_loadu_ps(C + 0 * ldc);
    __m512 c1 = _mm512_loadu_ps(C + 1 * ldc);
    __m512 c2 = _mm512_loadu_ps(C + 2 * ldc);
    __m512 c3 = _mm512_loadu_ps(C + 3 * ldc);
    __m512 c4 = _mm512_loadu_ps(C + 4 * ldc);
    __m512 c5 = _mm512_loadu_ps(C + 5 * ldc);

    for (int k = 0; k < K; ++k) {
        __m512 vb = _mm512_loadu_ps(B + static_cast<size_t>(k) * ldb);
        c0 = _mm512_fmadd_ps(_mm512_set1_ps(A[0 * lda + k]), vb, c0);
        c1 = _mm512_fmadd_ps(_mm512_set1_ps(A[1 * lda + k]), vb, c1);
        c2 = _mm512_fmadd_ps(_mm512_set1_ps(A[2 * lda + k]), vb, c2);
        c3 = _mm512_fmadd_ps(_mm512_set1_ps(A[3 * lda + k]), vb, c3);
        c4 = _mm512_fmadd_ps(_mm512_set1_ps(A[4 * lda + k]), vb, c4);
        c5 = _mm512_fmadd_ps(_mm512_set1_ps(A[5 * lda + k]), vb, c5);
    }
    _mm512_storeu_ps(C + 0 * ldc, c0);
    _mm512_storeu_ps(C + 1 * ldc, c1);
    _mm512_storeu_ps(C + 2 * ldc, c2);
    _mm512_storeu_ps(C + 3 * ldc, c3);
    _mm512_storeu_ps(C + 4 * ldc, c4);
    _mm512_storeu_ps(C + 5 * ldc, c5);
#else
    for (int i = 0; i < 6; ++i) {
        for (int k = 0; k < K; ++k) {
            float a = A[i * lda + k];
            for (int j = 0; j < 16; ++j) {
                C[i * ldc + j] += a * B[k * ldb + j];
            }
        }
    }
#endif
}

inline void blis_gemm_f32(
    int M, int N, int K, const float* A, const float* B, float* C, const BlisTilePlan& plan) {
    std::fill(C, C + static_cast<size_t>(M) * N, 0.0f);
    for (int jc = 0; jc < N; jc += plan.Nc) {
        int nb = std::min(plan.Nc, N - jc);
        for (int pc = 0; pc < K; pc += plan.Kc) {
            int kb = std::min(plan.Kc, K - pc);
            for (int ic = 0; ic < M; ic += plan.Mc) {
                int mb = std::min(plan.Mc, M - ic);
                for (int ir = 0; ir < mb; ir += 6) {
                    int mr = std::min(6, mb - ir);
                    for (int jr = 0; jr < nb; jr += 16) {
                        int nr = std::min(16, nb - jr);
                        if (mr == 6 && nr == 16) {
                            microkernel_6x16_avx512(
                                kb,
                                A + static_cast<size_t>(ic + ir) * K + pc, K,
                                B + static_cast<size_t>(pc) * N + (jc + jr), N,
                                C + static_cast<size_t>(ic + ir) * N + (jc + jr), N);
                        } else {
                            for (int i = 0; i < mr; ++i) {
                                for (int k = 0; k < kb; ++k) {
                                    float a = A[static_cast<size_t>(ic + ir + i) * K + (pc + k)];
                                    for (int j = 0; j < nr; ++j) {
                                        C[static_cast<size_t>(ic + ir + i) * N + (jc + jr + j)] +=
                                            a * B[static_cast<size_t>(pc + k) * N + (jc + jr + j)];
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

} // namespace blis_polyhedral
} // namespace photon
