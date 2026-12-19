#pragma once

#include <cmath>
#include <cstdint>

#if defined(__AVX512F__)
#include <immintrin.h>
#endif

namespace photon {
namespace fwht {

// =============================================================================
// In-Place AVX-512 Fast Walsh-Hadamard Transform (FWHT) — O(d log d)
// Exact orthogonal involution (H * H = I) with zero extra memory allocation.
// Used in QuIP# / QuaRot / SpinQuant to incoherence-process activations &
// weights in O(d log d) additions/subtractions instead of O(d^2) dense matmul!
// =============================================================================

inline void fwht_inplace_f32(float* x, int n, bool normalize = true) {
    // Stage len = 1, 2, 4, 8 (scalar / small-stride butterflies)
    for (int len = 1; len < n && len < 16; len <<= 1) {
        const int step = len << 1;
        for (int i = 0; i < n; i += step) {
            for (int j = 0; j < len; ++j) {
                float u = x[i + j];
                float v = x[i + j + len];
                x[i + j] = u + v;
                x[i + j + len] = u - v;
            }
        }
    }
    // Stage len >= 16: AVX-512 vectorized butterflies (16 floats / cycle)
    for (int len = 16; len < n; len <<= 1) {
        const int step = len << 1;
        for (int i = 0; i < n; i += step) {
            int j = 0;
#if defined(__AVX512F__)
            for (; j + 16 <= len; j += 16) {
                __m512 u = _mm512_loadu_ps(x + i + j);
                __m512 v = _mm512_loadu_ps(x + i + j + len);
                _mm512_storeu_ps(x + i + j, _mm512_add_ps(u, v));
                _mm512_storeu_ps(x + i + j + len, _mm512_sub_ps(u, v));
            }
#endif
            for (; j < len; ++j) {
                float u = x[i + j];
                float v = x[i + j + len];
                x[i + j] = u + v;
                x[i + j + len] = u - v;
            }
        }
    }
    if (normalize) {
        const float inv = 1.0f / std::sqrt(static_cast<float>(n));
        int i = 0;
#if defined(__AVX512F__)
        __m512 vinv = _mm512_set1_ps(inv);
        for (; i + 16 <= n; i += 16) {
            _mm512_storeu_ps(x + i, _mm512_mul_ps(_mm512_loadu_ps(x + i), vinv));
        }
#endif
        for (; i < n; ++i) x[i] *= inv;
    }
}

} // namespace fwht
} // namespace photon
