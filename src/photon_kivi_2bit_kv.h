#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace photon {
namespace kivi_kv {

// =============================================================================
// KIVI: Tuning-Free Asymmetric 2-Bit KV Cache Quantization (Liu et al., ICML 2024)
//
// Exploits the empirical asymmetry of Transformer KV caches:
//   - Keys exhibit persistent channel-wise outliers -> quantize PER-CHANNEL
//     across groups of G tokens into packed 2-bit codes [0..3] (4 tokens/byte).
//   - Values have no consistent channel outliers -> quantize PER-TOKEN
//     across the head dimension D into packed 2-bit codes (4 dims/byte).
//   - Recent residual buffer R (< G tokens) stays in full fp32 until full.
// Achieves ~7.5x-8x KV memory compression vs fp16 with zero calibration data!
// =============================================================================

struct KiviKeyGroup2Bit {
    int group_len = 0; // <= 32
    int head_dim = 0;
    // Per-channel scale & zero [head_dim]
    std::vector<float> scale;
    std::vector<float> zero;
    // Packed 2-bit codes: layout [head_dim, (group_len + 3)/4]
    std::vector<uint8_t> packed;
};

struct KiviValToken2Bit {
    float scale = 0.0f;
    float zero = 0.0f;
    std::vector<uint8_t> packed; // (head_dim + 3)/4 bytes
};

// Quantize a group of G key vectors [G, D] per-channel into 2-bit codes
inline KiviKeyGroup2Bit kivi_quantize_keys_per_channel(const float* K, int G, int D) {
    KiviKeyGroup2Bit out;
    out.group_len = G;
    out.head_dim = D;
    out.scale.resize(D);
    out.zero.resize(D);
    const int bytes_per_ch = (G + 3) / 4;
    out.packed.assign(static_cast<size_t>(D) * bytes_per_ch, 0);

    for (int d = 0; d < D; ++d) {
        float mn = std::numeric_limits<float>::infinity();
        float mx = -std::numeric_limits<float>::infinity();
        for (int t = 0; t < G; ++t) {
            float v = K[static_cast<size_t>(t) * D + d];
            if (v < mn) mn = v;
            if (v > mx) mx = v;
        }
        float sc = std::max(mx - mn, 1e-8f) / 3.0f;
        out.scale[d] = sc;
        out.zero[d] = mn;
        float inv_sc = 1.0f / sc;
        uint8_t* dst = out.packed.data() + static_cast<size_t>(d) * bytes_per_ch;
        for (int t = 0; t < G; ++t) {
            float v = K[static_cast<size_t>(t) * D + d];
            int q = std::clamp(static_cast<int>(std::lround((v - mn) * inv_sc)), 0, 3);
            dst[t >> 2] |= static_cast<uint8_t>(q << ((t & 3) * 2));
        }
    }
    return out;
}

// Compute attention scores <q, K_t> for all t in [0..G-1] directly from 2-bit per-channel K
inline void kivi_key_group_scores(
    const float* q, const KiviKeyGroup2Bit& kg, float* out_scores) {
    const int G = kg.group_len;
    const int D = kg.head_dim;
    const int bytes_per_ch = (G + 3) / 4;

    // Constant base term sum_d q[d] * zero[d] is shared across ALL G tokens!
    float base_dot = 0.0f;
    for (int d = 0; d < D; ++d) base_dot += q[d] * kg.zero[d];
    std::fill(out_scores, out_scores + G, base_dot);

    for (int d = 0; d < D; ++d) {
        const float qs = q[d] * kg.scale[d];
        const uint8_t* src = kg.packed.data() + static_cast<size_t>(d) * bytes_per_ch;
        for (int t = 0; t < G; ++t) {
            uint8_t q2 = (src[t >> 2] >> ((t & 3) * 2)) & 3U;
            out_scores[t] += qs * static_cast<float>(q2);
        }
    }
}

// Quantize a single value vector v [D] per-token into 2-bit codes
inline KiviValToken2Bit kivi_quantize_val_per_token(const float* v, int D) {
    KiviValToken2Bit out;
    float mn = v[0], mx = v[0];
    for (int d = 1; d < D; ++d) {
        if (v[d] < mn) mn = v[d];
        if (v[d] > mx) mx = v[d];
    }
    out.scale = std::max(mx - mn, 1e-8f) / 3.0f;
    out.zero = mn;
    float inv_sc = 1.0f / out.scale;
    out.packed.assign((D + 3) / 4, 0);
    for (int d = 0; d < D; ++d) {
        int q = std::clamp(static_cast<int>(std::lround((v[d] - mn) * inv_sc)), 0, 3);
        out.packed[d >> 2] |= static_cast<uint8_t>(q << ((d & 3) * 2));
    }
    return out;
}

inline void kivi_dequant_val_axpy(float weight, const KiviValToken2Bit& vt, float* acc, int D) {
    const float ws = weight * vt.scale;
    const float wz = weight * vt.zero;
    for (int d = 0; d < D; ++d) {
        uint8_t q2 = (vt.packed[d >> 2] >> ((d & 3) * 2)) & 3U;
        acc[d] += wz + ws * static_cast<float>(q2);
    }
}

} // namespace kivi_kv
} // namespace photon
