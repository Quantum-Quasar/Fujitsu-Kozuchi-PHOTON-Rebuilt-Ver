#pragma once

#include <cmath>
#include <cstdint>
#include <vector>

#if defined(__AVX512F__)
#include <immintrin.h>
#endif

namespace photon {
namespace fused_rmsnorm_swiglu {

// =============================================================================
// Single-Pass Fused AVX-512 RMSNorm + SwiGLU FFN Kernel
// Eliminates intermediate normalized activation buffer traffic by computing:
//   inv_rms = 1 / sqrt(mean(x^2) + eps)
//   y_j = SiLU(inv_rms * <W_gate_folded[j], x>) * (inv_rms * <W_up_folded[j], x>)
// where W_gate_folded = W_gate * diag(gamma) and W_up_folded = W_up * diag(gamma)
// are folded once offline! Zero intermediate [d_in] normalized buffer writes!
// =============================================================================

inline float sum_sq_f32(const float* x, int n) {
    int i = 0;
    float s = 0.0f;
#if defined(__AVX512F__)
    __m512 acc = _mm512_setzero_ps();
    for (; i + 16 <= n; i += 16) {
        __m512 vx = _mm512_loadu_ps(x + i);
        acc = _mm512_fmadd_ps(vx, vx, acc);
    }
    s = _mm512_reduce_add_ps(acc);
#endif
    for (; i < n; ++i) s += x[i] * x[i];
    return s;
}

inline void dual_dot_f32(
    const float* a, const float* b, const float* x, int n, float& out_a, float& out_b) {
    int i = 0;
    float sa = 0.0f, sb = 0.0f;
#if defined(__AVX512F__)
    __m512 acc_a = _mm512_setzero_ps();
    __m512 acc_b = _mm512_setzero_ps();
    for (; i + 16 <= n; i += 16) {
        __m512 vx = _mm512_loadu_ps(x + i);
        acc_a = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), vx, acc_a);
        acc_b = _mm512_fmadd_ps(_mm512_loadu_ps(b + i), vx, acc_b);
    }
    sa = _mm512_reduce_add_ps(acc_a);
    sb = _mm512_reduce_add_ps(acc_b);
#endif
    for (; i < n; ++i) {
        sa += a[i] * x[i];
        sb += b[i] * x[i];
    }
    out_a = sa;
    out_b = sb;
}

inline void fused_rmsnorm_swiglu_f32(
    const float* x,                // [d_in]
    const float* W_gate_folded,    // [d_ff, d_in] (pre-multiplied by gamma)
    const float* W_up_folded,      // [d_ff, d_in] (pre-multiplied by gamma)
    float* y,                      // [d_ff]
    int d_in,
    int d_ff,
    float eps = 1e-6f) {
    const float mean_sq = sum_sq_f32(x, d_in) / static_cast<float>(d_in);
    const float inv_rms = 1.0f / std::sqrt(mean_sq + eps);

    for (int j = 0; j < d_ff; ++j) {
        float g = 0.0f, u = 0.0f;
        dual_dot_f32(
            W_gate_folded + static_cast<size_t>(j) * d_in,
            W_up_folded + static_cast<size_t>(j) * d_in,
            x, d_in, g, u);
        g *= inv_rms;
        u *= inv_rms;
        float silu_g = g / (1.0f + std::exp(-g));
        y[j] = silu_g * u;
    }
}

} // namespace fused_rmsnorm_swiglu
} // namespace photon
