#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace photon {
namespace yarn_rope {

// =============================================================================
// YaRN: Efficient Context Window Extension of LLMs (Peng et al., ICLR 2024)
//
// Exact ramp-interpolated per-frequency RoPE wavelength scaling + analytical
// attention temperature scaling:
//   - High-frequency dims (wavelength < L_orig / beta_fast): keep unscaled (extrapolate)
//   - Low-frequency dims  (wavelength > L_orig / beta_slow): scale by 1/s (interpolate)
//   - Mid-frequency dims: smooth linear ramp gamma(r) in [0, 1]
//   - Attention temperature: sqrt(1/t) = 0.1 * ln(s) + 1.0  (applied to Q, K)
// =============================================================================

struct YarnParams {
    int head_dim = 128;
    float base_theta = 10000.0f;
    float scale_factor = 4.0f; // s = L_target / L_orig >= 1.0
    int orig_max_pos = 4096;
    float beta_fast = 32.0f;
    float beta_slow = 1.0f;
};

struct YarnSchedule {
    std::vector<float> inv_freq; // [head_dim / 2]
    float mscale = 1.0f;         // attention temperature multiplier
};

inline YarnSchedule build_yarn_schedule(const YarnParams& p) {
    constexpr float TWO_PI = 6.2831853071795864769f;
    const int half = p.head_dim / 2;
    YarnSchedule sch;
    sch.inv_freq.resize(half);

    // YaRN mscale = 0.1 * ln(s) + 1.0 (for s > 1)
    sch.mscale = (p.scale_factor <= 1.0f) ? 1.0f : (0.1f * std::log(p.scale_factor) + 1.0f);

    for (int i = 0; i < half; ++i) {
        float freq_extrap = std::pow(p.base_theta, -2.0f * static_cast<float>(i) / static_cast<float>(p.head_dim));
        float freq_interp = freq_extrap / std::max(p.scale_factor, 1.0f);
        float wavelength = TWO_PI / freq_extrap;
        float r = static_cast<float>(p.orig_max_pos) / wavelength;
        // Ramp gamma(r) = clamp((r - beta_slow) / (beta_fast - beta_slow), 0, 1)
        float gamma = std::clamp((r - p.beta_slow) / std::max(p.beta_fast - p.beta_slow, 1e-6f), 0.0f, 1.0f);
        sch.inv_freq[i] = (1.0f - gamma) * freq_interp + gamma * freq_extrap;
    }
    return sch;
}

// Apply YaRN-RoPE in-place to a vector x [head_dim] at position `pos` (with mscale)
inline void apply_yarn_rope_inplace(float* x, int pos, const YarnSchedule& sch, bool apply_mscale = true) {
    const int half = static_cast<int>(sch.inv_freq.size());
    const float ms = apply_mscale ? sch.mscale : 1.0f;
    for (int i = 0; i < half; ++i) {
        float angle = static_cast<float>(pos) * sch.inv_freq[i];
        float c = std::cos(angle);
        float s = std::sin(angle);
        float x0 = x[2 * i] * ms;
        float x1 = x[2 * i + 1] * ms;
        x[2 * i]     = x0 * c - x1 * s;
        x[2 * i + 1] = x0 * s + x1 * c;
    }
}

} // namespace yarn_rope
} // namespace photon
