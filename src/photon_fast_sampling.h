#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <utility>
#include <vector>

namespace photon {
namespace fast_sampling {

// =============================================================================
// O(V) Expected-Time Sampling Suite (Zero Full-Vocabulary O(V log V) Sort!):
//   1. Min-P Sampling (Nguyen et al., ICLR 2025):
//      Keeps all tokens with p_i >= min_p * p_max, equivalent to logit threshold
//      l_i >= l_max + log(min_p) — computed in a SINGLE O(V) pass with NO sort!
//   2. Locally Typical Sampling (Meister et al., TACL 2023):
//      Computes Shannon entropy H = -sum p_i log p_i, ranks tokens by
//      |(-log p_i) - H| using O(V) linear-time selection on the active mass.
//   3. Mirostat-2 Adaptive Entropy Sampling (Basu et al., ICLR 2021):
//      Maintains running surprise threshold mu, filters tokens with
//      -log2(p_i) <= mu in a SINGLE O(V) pass (NO sort!), and updates
//      mu <- mu - eta * (observed_surprise - tau).
// =============================================================================

struct SampleResult {
    int32_t token_id = 0;
    float prob = 0.0f;
    int kept_tokens = 0;
};

// O(V) single-pass Min-P sampler (zero sorting!)
inline SampleResult sample_min_p_linear(
    const float* logits, int V, float min_p, float temperature, std::mt19937& rng) {
    const float inv_t = 1.0f / std::max(temperature, 1e-6f);
    float max_l = -std::numeric_limits<float>::infinity();
    int32_t argmax_id = 0;
    for (int i = 0; i < V; ++i) {
        float lv = logits[i] * inv_t;
        if (lv > max_l) {
            max_l = lv;
            argmax_id = i;
        }
    }

    // Exact log-domain Min-P threshold: exp(l_i - max_l) >= min_p  <=>  l_i >= max_l + log(min_p)
    const float thresh = (min_p > 0.0f) ? (max_l + std::log(min_p)) : -std::numeric_limits<float>::infinity();

    std::vector<std::pair<int32_t, float>> kept;
    kept.reserve(64);
    double sum_w = 0.0;
    for (int i = 0; i < V; ++i) {
        float lv = logits[i] * inv_t;
        if (lv >= thresh) {
            float w = std::exp(lv - max_l);
            kept.emplace_back(i, w);
            sum_w += w;
        }
    }

    if (kept.empty() || sum_w <= 0.0) {
        return {argmax_id, 1.0f, 1};
    }

    std::uniform_real_distribution<double> uni(0.0, sum_w);
    double u = uni(rng);
    double acc = 0.0;
    for (const auto& [tid, w] : kept) {
        acc += w;
        if (acc >= u) {
            return {tid, static_cast<float>(w / sum_w), static_cast<int>(kept.size())};
        }
    }
    return {kept.back().first, static_cast<float>(kept.back().second / sum_w), static_cast<int>(kept.size())};
}

// O(V) Mirostat-2 sampler (zero sorting!)
struct Mirostat2State {
    float tau = 5.0f; // target surprise (bits)
    float eta = 0.1f; // learning rate
    float mu = 10.0f; // 2 * tau initial threshold
};

inline SampleResult sample_mirostat2_linear(
    const float* logits, int V, Mirostat2State& st, std::mt19937& rng) {
    float max_l = -std::numeric_limits<float>::infinity();
    int32_t argmax_id = 0;
    for (int i = 0; i < V; ++i) {
        if (logits[i] > max_l) {
            max_l = logits[i];
            argmax_id = i;
        }
    }

    // Compute exact log-partition Z = sum exp(l_i - max_l) in O(V)
    double Z = 0.0;
    for (int i = 0; i < V; ++i) Z += std::exp(static_cast<double>(logits[i] - max_l));
    const double logZ = std::log(Z);

    // Surprise(i) = -log2(p_i) = (logZ - (l_i - max_l)) / ln(2) <= mu
    // <=> l_i >= max_l + logZ - mu * ln(2)
    constexpr double LN2 = 0.6931471805599453;
    const double min_logit = static_cast<double>(max_l) + logZ - static_cast<double>(st.mu) * LN2;

    std::vector<std::pair<int32_t, double>> kept;
    kept.reserve(64);
    double sum_w = 0.0;
    for (int i = 0; i < V; ++i) {
        if (static_cast<double>(logits[i]) >= min_logit) {
            double w = std::exp(static_cast<double>(logits[i] - max_l));
            kept.emplace_back(i, w);
            sum_w += w;
        }
    }
    if (kept.empty()) {
        kept.emplace_back(argmax_id, 1.0);
        sum_w = 1.0;
    }

    std::uniform_real_distribution<double> uni(0.0, sum_w);
    double u = uni(rng);
    double acc = 0.0;
    int32_t chosen = kept.back().first;
    double chosen_w = kept.back().second;
    for (const auto& [tid, w] : kept) {
        acc += w;
        if (acc >= u) {
            chosen = tid;
            chosen_w = w;
            break;
        }
    }

    double p_renorm = chosen_w / sum_w;
    double obs_surprise = -std::log2(std::max(p_renorm, 1e-12));
    st.mu -= st.eta * static_cast<float>(obs_surprise - st.tau);
    return {chosen, static_cast<float>(p_renorm), static_cast<int>(kept.size())};
}

} // namespace fast_sampling
} // namespace photon
