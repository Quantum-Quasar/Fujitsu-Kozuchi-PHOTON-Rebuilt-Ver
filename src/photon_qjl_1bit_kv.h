#pragma once

#include <cmath>
#include <cstdint>
#include <vector>

#if defined(__AVX512F__)
#include <immintrin.h>
#endif

namespace photon {
namespace qjl_kv {

// =============================================================================
// QJL: 1-Bit Quantized Johnson-Lindenstrauss Transform for KV Cache
// (Zandieh et al., AAAI 2025: "QJL: 1-Bit Quantized JL Transform for KV Cache
//  Quantization with Zero Overhead")
//
// Compresses each D-dim key vector k into a single D-bit sign sketch
//   s_k = sign(S * k) in {-1, +1}^D  (packed into D/64 uint64_t words!)
// plus a single scalar norm ||k||_2 (ZERO per-block quantization constants!).
//
// Asymmetric Unbiased Inner-Product Estimator:
//   E[ sqrt(pi/2) * (||k||_2 / D) * <S*q, sign(S*k)> ] == <q, k>   (EXACT!)
// =============================================================================

struct QjlKey1Bit {
    float norm_k;
    std::vector<uint64_t> sign_bits; // bit i = 1 iff (S*k)_i >= 0
};

inline QjlKey1Bit qjl_quantize_key(const float* k, const float* S_proj, int D) {
    QjlKey1Bit out;
    double n2 = 0.0;
    for (int i = 0; i < D; ++i) n2 += static_cast<double>(k[i]) * k[i];
    out.norm_k = static_cast<float>(std::sqrt(n2));

    const int n_words = (D + 63) / 64;
    out.sign_bits.assign(n_words, 0ULL);

    for (int r = 0; r < D; ++r) {
        const float* sr = S_proj + static_cast<size_t>(r) * D;
        float acc = 0.0f;
        for (int c = 0; c < D; ++c) acc += sr[c] * k[c];
        if (acc >= 0.0f) {
            out.sign_bits[r >> 6] |= (1ULL << (r & 63));
        }
    }
    return out;
}

// Project query q once: q_proj = S * q
inline std::vector<float> qjl_project_query(const float* q, const float* S_proj, int D) {
    std::vector<float> qp(D, 0.0f);
    for (int r = 0; r < D; ++r) {
        const float* sr = S_proj + static_cast<size_t>(r) * D;
        float acc = 0.0f;
        for (int c = 0; c < D; ++c) acc += sr[c] * q[c];
        qp[r] = acc;
    }
    return qp;
}

// Asymmetric unbiased inner-product estimate <q, k> using 1-bit sign sketch of k
inline float qjl_estimate_dot(const float* q_proj, const QjlKey1Bit& qk, int D) {
    constexpr float SQRT_PI_OVER_2 = 1.2533141373155001f;
    float signed_sum = 0.0f;
    const int n_words = (D + 63) / 64;

    for (int w = 0; w < n_words; ++w) {
        uint64_t bits = qk.sign_bits[w];
        const int base = w * 64;
        const int lim = std::min(64, D - base);
#if defined(__AVX512F__)
        int i = 0;
        __m512 acc = _mm512_setzero_ps();
        __m512 neg_zero = _mm512_set1_ps(-0.0f);
        for (; i + 16 <= lim; i += 16) {
            __mmask16 pos_mask = static_cast<__mmask16>((bits >> i) & 0xFFFFU);
            __m512 vq = _mm512_loadu_ps(q_proj + base + i);
            // Flip sign bit where pos_mask == 0
            __m512 signed_vq = _mm512_mask_xor_ps(vq, static_cast<__mmask16>(~pos_mask), vq, neg_zero);
            acc = _mm512_add_ps(acc, signed_vq);
        }
        signed_sum += _mm512_reduce_add_ps(acc);
        for (; i < lim; ++i) {
            float v = q_proj[base + i];
            signed_sum += ((bits >> i) & 1ULL) ? v : -v;
        }
#else
        for (int i = 0; i < lim; ++i) {
            float v = q_proj[base + i];
            signed_sum += ((bits >> i) & 1ULL) ? v : -v;
        }
#endif
    }
    return (SQRT_PI_OVER_2 * qk.norm_k / static_cast<float>(D)) * signed_sum;
}

} // namespace qjl_kv
} // namespace photon
