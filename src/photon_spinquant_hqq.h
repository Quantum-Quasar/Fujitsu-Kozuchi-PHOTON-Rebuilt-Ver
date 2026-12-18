#pragma once

#include <cstdint>
#include <vector>

#if defined(__AVX512F__)
#include <immintrin.h>
#endif

namespace photon {
namespace spinquant_hqq {

// =============================================================================
// Packed 4-bit HQQ Group Block (64 weights -> 32 bytes + scale + zero)
// Dequantized value: w_i = (q_i - zero) * scale
// Dot product algebra:
//   <w, x> = scale * (sum_i q_i * x_i - zero * sum_i x_i)
// Eliminates per-element subtraction in the inner loop!
// =============================================================================

struct HqqBlock4 {
    float scale;
    float zero;
    uint8_t packed[32]; // 64 4-bit unsigned nibbles [0..15]
};

inline void pack_hqq_block4(const int32_t* q64, float scale, float zero, HqqBlock4& out) {
    out.scale = scale;
    out.zero = zero;
    for (int i = 0; i < 32; ++i) {
        uint8_t lo = static_cast<uint8_t>(q64[2 * i] & 0xF);
        uint8_t hi = static_cast<uint8_t>(q64[2 * i + 1] & 0xF);
        out.packed[i] = static_cast<uint8_t>(lo | (hi << 4));
    }
}

inline float hqq4_dot_f32(const HqqBlock4* blocks, const float* x, int num_blocks) {
    float total = 0.0f;
    for (int b = 0; b < num_blocks; ++b) {
        const auto& blk = blocks[b];
        const float* xb = x + b * 64;
        float sum_qx = 0.0f;
        float sum_x = 0.0f;

#if defined(__AVX512F__)
        __m512 v_qx = _mm512_setzero_ps();
        __m512 v_x = _mm512_setzero_ps();
        // Process 16 weights at a time (8 packed bytes -> 16 nibbles)
        alignas(64) float q_buf[16];
        for (int g = 0; g < 4; ++g) {
            for (int k = 0; k < 8; ++k) {
                uint8_t byte = blk.packed[g * 8 + k];
                q_buf[2 * k]     = static_cast<float>(byte & 0xF);
                q_buf[2 * k + 1] = static_cast<float>(byte >> 4);
            }
            __m512 vq = _mm512_load_ps(q_buf);
            __m512 vx = _mm512_loadu_ps(xb + g * 16);
            v_qx = _mm512_fmadd_ps(vq, vx, v_qx);
            v_x  = _mm512_add_ps(v_x, vx);
        }
        sum_qx = _mm512_reduce_add_ps(v_qx);
        sum_x  = _mm512_reduce_add_ps(v_x);
#else
        for (int i = 0; i < 32; ++i) {
            uint8_t byte = blk.packed[i];
            float q0 = static_cast<float>(byte & 0xF);
            float q1 = static_cast<float>(byte >> 4);
            float x0 = xb[2 * i];
            float x1 = xb[2 * i + 1];
            sum_qx += q0 * x0 + q1 * x1;
            sum_x  += x0 + x1;
        }
#endif
        total += blk.scale * (sum_qx - blk.zero * sum_x);
    }
    return total;
}

} // namespace spinquant_hqq
} // namespace photon
