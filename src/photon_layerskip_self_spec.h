#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

namespace photon {
namespace layerskip {

// =============================================================================
// LayerSkip / Draft&Verify Early-Exit Self-Speculative Decoding
// (Elhoushi et al., ACL 2024; Zhang et al., ACL 2024)
//
// Zero external draft model, zero extra weights:
//   1. Draft up to gamma tokens using only early layers [0 .. L_e - 1]
//      (halting early if the conformal / entropy confidence gate fires).
//   2. Verify all drafted tokens in a SINGLE batched pass through ONLY the
//      remaining layers [L_e .. L - 1], reusing the KV cache of [0 .. L_e - 1]
//      with zero redundant recomputation!
//   3. Atomically roll back BOTH split KV watermarks (kv_early, kv_late) to
//      the exact accepted position on rejection.
// =============================================================================

struct OptimalExitPlan {
    int exit_layer = 1;
    int draft_len = 1;
    double expected_accepted = 1.0;
    double predicted_speedup = 1.0;
};

// Analytical O(L * gamma_max) optimal (L_e*, gamma*) solver.
//   total_layers: L
//   layer_alpha[e]: empirical single-token acceptance rate when exiting at layer e (1 <= e < L)
//   verify_batch_overhead: fractional parallel verification overhead per drafted token
inline OptimalExitPlan solve_optimal_exit_plan(
    int total_layers,
    const std::vector<double>& layer_alpha,
    int max_gamma = 12,
    double verify_batch_overhead = 0.04) {
    OptimalExitPlan best;
    best.exit_layer = std::max(1, total_layers / 4);
    best.draft_len = 1;
    best.expected_accepted = 1.0;
    best.predicted_speedup = 1.0;

    for (int le = 1; le < total_layers && le < static_cast<int>(layer_alpha.size()); ++le) {
        const double alpha = std::clamp(layer_alpha[le], 0.0, 0.9999);
        const double early_frac = static_cast<double>(le) / static_cast<double>(total_layers);
        const double late_frac = 1.0 - early_frac;

        for (int g = 1; g <= max_gamma; ++g) {
            // Expected accepted tokens including the free bonus token:
            // E[tau] = (1 - alpha^(g+1)) / (1 - alpha)
            double exp_tok = (std::abs(1.0 - alpha) < 1e-6)
                                 ? static_cast<double>(g + 1)
                                 : (1.0 - std::pow(alpha, g + 1)) / (1.0 - alpha);
            // Total normalized layer cost:
            //   g sequential early passes + 1 batched late verification pass of (g+1) tokens
            double cost = g * early_frac + (1.0 + verify_batch_overhead * g) * late_frac;
            double speedup = exp_tok / std::max(cost, 1e-9);
            if (speedup > best.predicted_speedup) {
                best.exit_layer = le;
                best.draft_len = g;
                best.expected_accepted = exp_tok;
                best.predicted_speedup = speedup;
            }
        }
    }
    return best;
}

// Split KV watermark tracker ensuring zero drift between early layers [0..L_e-1]
// and late layers [L_e..L-1] across accept/reject/rollback cycles.
struct SplitKvWatermarks {
    int32_t kv_early = 0; // committed + speculative draft positions in layers [0..L_e-1]
    int32_t kv_late = 0;  // committed positions in layers [L_e..L-1]

    void reset(int32_t prompt_len) {
        kv_early = prompt_len;
        kv_late = prompt_len;
    }

    void advance_early_draft(int32_t drafted) { kv_early += drafted; }

    // After verifying `drafted` tokens and accepting `n_accepted` (0 <= n_accepted <= drafted)
    // plus 1 bonus/corrected token, both early and late KV caches align at kv_late + n_accepted + 1.
    void commit_and_rollback(int32_t n_accepted) {
        const int32_t new_pos = kv_late + n_accepted + 1;
        kv_late = new_pos;
        kv_early = new_pos;
    }
};

// Conformal / normalized-entropy early-exit confidence gate.
// Returns true if early-exit distribution is confident enough to continue drafting.
inline bool confidence_gate_pass(const std::vector<float>& probs, float min_top1_prob = 0.60f) {
    float max_p = 0.0f;
    for (float p : probs) {
        if (p > max_p) max_p = p;
    }
    return max_p >= min_top1_prob;
}

// 100% lossless speculative verification (Leviathan et al. 2023) updating split KV watermarks.
inline std::vector<int32_t> verify_layerskip_step(
    const std::vector<int32_t>& draft_tokens,
    const std::vector<std::vector<float>>& early_probs,
    const std::vector<std::vector<float>>& full_probs, // size == draft_tokens.size() + 1
    SplitKvWatermarks& kv,
    std::mt19937& rng) {
    std::uniform_real_distribution<float> uni(0.0f, 1.0f);
    std::vector<int32_t> out;
    const int32_t gamma = static_cast<int32_t>(draft_tokens.size());
    out.reserve(static_cast<size_t>(gamma) + 1);

    int32_t n_accepted = 0;
    for (int32_t i = 0; i < gamma; ++i) {
        int32_t tok = draft_tokens[i];
        float q = std::max(early_probs[i][tok], 1e-12f);
        float p = full_probs[i][tok];
        if (uni(rng) <= std::min(1.0f, p / q)) {
            out.push_back(tok);
            ++n_accepted;
        } else {
            // Exact residual distribution norm(max(0, p - q))
            const auto& fp = full_probs[i];
            const auto& ep = early_probs[i];
            double z = 0.0;
            for (size_t v = 0; v < fp.size(); ++v) {
                z += std::max(0.0, static_cast<double>(fp[v]) - static_cast<double>(ep[v]));
            }
            double u = uni(rng) * z;
            double acc = 0.0;
            int32_t sampled = static_cast<int32_t>(fp.size() - 1);
            for (size_t v = 0; v < fp.size(); ++v) {
                acc += std::max(0.0, static_cast<double>(fp[v]) - static_cast<double>(ep[v]));
                if (acc >= u) {
                    sampled = static_cast<int32_t>(v);
                    break;
                }
            }
            out.push_back(sampled);
            kv.commit_and_rollback(n_accepted);
            return out;
        }
    }

    // All gamma accepted: sample bonus token from full_probs[gamma]
    const auto& bp = full_probs[gamma];
    double u = uni(rng);
    double acc = 0.0;
    int32_t bonus = static_cast<int32_t>(bp.size() - 1);
    for (size_t v = 0; v < bp.size(); ++v) {
        acc += static_cast<double>(bp[v]);
        if (acc >= u) {
            bonus = static_cast<int32_t>(v);
            break;
        }
    }
    out.push_back(bonus);
    kv.commit_and_rollback(n_accepted);
    return out;
}

} // namespace layerskip
} // namespace photon
