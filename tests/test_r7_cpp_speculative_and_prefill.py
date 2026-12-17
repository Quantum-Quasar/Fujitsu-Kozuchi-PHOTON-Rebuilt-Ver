"""Tests and CPU microbenchmarks for Track 1 C++ speculative & prefill hotpaths."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
HIERGEN_H = REPO_ROOT / "src" / "hiergen_model.h"
CONVERT_CPP = REPO_ROOT / "src" / "convert_unlock.cpp"
LLAMA_ROOT = Path("/working_dir/c_409c5edb8a8ed505/llama.cpp")

HARNESS_CPP = r"""
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

using llama_token = int32_t;

static void require(bool ok, const char * msg) {
    if (!ok) throw std::runtime_error(msg);
}

static inline float dot_f32(const float * a, const float * b, size_t n) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    const size_t n4 = n & ~size_t(3);
    size_t i = 0;
    for (; i < n4; i += 4) {
        s0 += a[i]     * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
    }
    float sum = (s0 + s1) + (s2 + s3);
    for (; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

// Baseline dense softmax_top_p (full exp + O(V log V) sort)
static std::vector<double> baseline_softmax_top_p(const std::vector<float> & logits,
                                                  float temperature, float top_p, float min_p = 0.0f) {
    const float peak = *std::max_element(logits.begin(), logits.end());
    const double inv_temp = 1.0 / static_cast<double>(temperature);
    std::vector<double> probs(logits.size(), 0.0);
    double sum = 0.0;
    for (size_t i = 0; i < logits.size(); ++i) {
        if (std::isfinite(logits[i])) {
            const double w = std::exp((static_cast<double>(logits[i]) - peak) * inv_temp);
            probs[i] = w;
            sum += w;
        }
    }
    const double inv_sum = 1.0 / sum;
    for (double & p : probs) p *= inv_sum;
    if (min_p > 0.0f) {
        const double p_max = *std::max_element(probs.begin(), probs.end());
        const double p_cut = static_cast<double>(min_p) * p_max;
        double kept = 0.0;
        for (double & p : probs) {
            if (p < p_cut) p = 0.0;
            else kept += p;
        }
        const double inv_k = 1.0 / kept;
        for (double & p : probs) p *= inv_k;
    }
    if (top_p < 1.0f) {
        std::vector<size_t> order(probs.size());
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            return probs[a] > probs[b] || (probs[a] == probs[b] && a < b);
        });
        double kept_sum = 0.0;
        size_t cutoff = 0;
        for (; cutoff < order.size(); ++cutoff) {
            kept_sum += probs[order[cutoff]];
            if (kept_sum >= static_cast<double>(top_p)) {
                ++cutoff;
                break;
            }
        }
        std::vector<double> filtered(probs.size(), 0.0);
        const double inv_kept = 1.0 / kept_sum;
        for (size_t i = 0; i < cutoff; ++i) {
            filtered[order[i]] = probs[order[i]] * inv_kept;
        }
        probs.swap(filtered);
    }
    return probs;
}

struct SparseProbs {
    std::vector<std::pair<llama_token, double>> entries;
    double prob(llama_token tok) const {
        for (const auto & kv : entries) {
            if (kv.first == tok) return kv.second;
        }
        return 0.0;
    }
};

static SparseProbs softmax_top_p_sparse(const std::vector<float> & logits, float temperature,
                                        float top_p, float min_p = 0.0f) {
    const float peak = *std::max_element(logits.begin(), logits.end());
    const double inv_temp = 1.0 / static_cast<double>(temperature);
    const bool use_min_p = min_p > 0.0f;
    const float prefilter_cutoff = use_min_p
        ? static_cast<float>(static_cast<double>(peak) + static_cast<double>(temperature) * std::log(static_cast<double>(min_p)))
        : (top_p < 1.0f ? static_cast<float>(static_cast<double>(peak) - 18.0 * static_cast<double>(temperature))
                        : -std::numeric_limits<float>::infinity());

    std::vector<std::pair<llama_token, double>> cand;
    cand.reserve(std::min<size_t>(logits.size(), 512));
    double kept_sum = 0.0;
    double tail_sum = 0.0;
    for (size_t i = 0; i < logits.size(); ++i) {
        const float z = logits[i];
        if (!std::isfinite(z)) continue;
        if (z >= prefilter_cutoff) {
            const double w = std::exp((static_cast<double>(z) - peak) * inv_temp);
            cand.emplace_back(static_cast<llama_token>(i), w);
            kept_sum += w;
        } else if (!use_min_p) {
            if (static_cast<double>(z) >= static_cast<double>(peak) - 36.0 * static_cast<double>(temperature)) {
                tail_sum += std::exp((static_cast<double>(z) - peak) * inv_temp);
            }
        }
    }
    double total_sum = use_min_p ? kept_sum : (kept_sum + tail_sum);
    if (!use_min_p && top_p < 1.0f && kept_sum < static_cast<double>(top_p) * total_sum) {
        cand.clear();
        cand.reserve(logits.size());
        total_sum = 0.0;
        for (size_t i = 0; i < logits.size(); ++i) {
            if (std::isfinite(logits[i])) {
                const double w = std::exp((static_cast<double>(logits[i]) - peak) * inv_temp);
                cand.emplace_back(static_cast<llama_token>(i), w);
                total_sum += w;
            }
        }
        kept_sum = total_sum;
    }
    if (top_p < 1.0f && cand.size() > 1) {
        const double target_mass = static_cast<double>(top_p) * (use_min_p ? kept_sum : total_sum);
        size_t lo = 0, hi = cand.size();
        double acc = 0.0;
        size_t cutoff = cand.size();
        while (lo < hi) {
            const size_t mid = lo + (hi - lo) / 2;
            std::nth_element(cand.begin() + static_cast<std::ptrdiff_t>(lo),
                             cand.begin() + static_cast<std::ptrdiff_t>(mid),
                             cand.begin() + static_cast<std::ptrdiff_t>(hi),
                             [](const auto & a, const auto & b) {
                                 return a.second > b.second || (a.second == b.second && a.first < b.first);
                             });
            double left_sum = 0.0;
            for (size_t i = lo; i <= mid; ++i) left_sum += cand[i].second;
            if (acc + left_sum >= target_mass) {
                if (acc + left_sum - cand[mid].second < target_mass) {
                    cutoff = mid + 1;
                    kept_sum = acc + left_sum;
                    break;
                }
                hi = mid;
            } else {
                acc += left_sum;
                lo = mid + 1;
            }
        }
        if (cutoff < cand.size()) cand.resize(cutoff);
    }
    const double inv_norm = 1.0 / kept_sum;
    for (auto & kv : cand) kv.second *= inv_norm;
    return {std::move(cand)};
}

static llama_token sample_categorical_sparse(const SparseProbs & probs, std::mt19937_64 & rng) {
    const double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
    double cumulative = 0.0;
    llama_token fallback = probs.entries.back().first;
    for (const auto & kv : probs.entries) {
        if (kv.second > 0.0) {
            fallback = kv.first;
            cumulative += kv.second;
            if (u < cumulative) return fallback;
        }
    }
    return fallback;
}

static llama_token sample_dirac_residual_sparse(const SparseProbs & target,
                                                llama_token rejected_tok,
                                                std::mt19937_64 & rng) {
    double sum = 0.0;
    for (const auto & kv : target.entries) {
        if (kv.first != rejected_tok && kv.second > 0.0) sum += kv.second;
    }
    if (!(sum > 0.0)) return sample_categorical_sparse(target, rng);
    const double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng) * sum;
    double cumulative = 0.0;
    llama_token fallback = target.entries.back().first;
    for (const auto & kv : target.entries) {
        if (kv.first != rejected_tok && kv.second > 0.0) {
            fallback = kv.first;
            cumulative += kv.second;
            if (u < cumulative) return fallback;
        }
    }
    return fallback;
}

static llama_token baseline_sample_residual(const std::vector<double> & target,
                                            const std::vector<double> & draft,
                                            std::mt19937_64 & rng) {
    std::vector<double> residual(target.size(), 0.0);
    double sum = 0.0;
    for (size_t i = 0; i < target.size(); ++i) {
        const double diff = target[i] - draft[i];
        if (diff > 0.0) {
            residual[i] = diff;
            sum += diff;
        }
    }
    const double inv_sum = 1.0 / sum;
    for (double & p : residual) p *= inv_sum;
    const double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
    double cum = 0.0;
    llama_token fb = 0;
    for (size_t i = 0; i < residual.size(); ++i) {
        if (residual[i] > 0.0) {
            fb = static_cast<llama_token>(i);
            cum += residual[i];
            if (u < cum) return fb;
        }
    }
    return fb;
}

static llama_token sample_residual_sparse(const SparseProbs & target,
                                          const SparseProbs & draft,
                                          std::mt19937_64 & rng) {
    std::vector<std::pair<llama_token, double>> residual;
    residual.reserve(target.entries.size());
    double sum = 0.0;
    for (const auto & kv : target.entries) {
        const double diff = kv.second - draft.prob(kv.first);
        if (diff > 0.0) {
            residual.emplace_back(kv.first, diff);
            sum += diff;
        }
    }
    if (!(sum > 0.0)) return sample_categorical_sparse(target, rng);
    const double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng) * sum;
    double cumulative = 0.0;
    llama_token fallback = residual.back().first;
    for (const auto & kv : residual) {
        fallback = kv.first;
        cumulative += kv.second;
        if (u < cumulative) return fallback;
    }
    return fallback;
}

class PromptLookupDraft {
public:
    static std::vector<llama_token> lookup(const std::vector<llama_token> & history,
                                           int max_draft, int max_ngram = 4, int min_ngram = 2,
                                           int max_window = 4096) {
        const int n = static_cast<int>(history.size());
        if (max_draft <= 0 || n < min_ngram + 1) return {};
        const int start_floor = std::max(0, n - max_window);
        const int hi_n = std::min(max_ngram, n - 1);
        for (int gram = hi_n; gram >= min_ngram; --gram) {
            const int needle_start = n - gram;
            const llama_token last_tok = history[static_cast<size_t>(n - 1)];
            for (int pos = needle_start - 1; pos >= start_floor; --pos) {
                if (history[static_cast<size_t>(pos + gram - 1)] != last_tok) continue;
                bool match = true;
                for (int k = 0; k < gram - 1; ++k) {
                    if (history[static_cast<size_t>(pos + k)] !=
                        history[static_cast<size_t>(needle_start + k)]) {
                        match = false;
                        break;
                    }
                }
                if (match) {
                    const int cont_start = pos + gram;
                    const int avail = std::min(max_draft, n - cont_start);
                    if (avail > 0) {
                        return std::vector<llama_token>(
                            history.begin() + cont_start,
                            history.begin() + cont_start + avail);
                    }
                }
            }
        }
        return {};
    }
};

static llama_token baseline_greedy_allowed(std::vector<float> & logits,
                                           const std::vector<llama_token> & allowed) {
    std::vector<float> scores;
    scores.reserve(allowed.size());
    for (const auto t : allowed) scores.push_back(logits[static_cast<size_t>(t)]);
    std::fill(logits.begin(), logits.end(), -std::numeric_limits<float>::infinity());
    for (size_t i = 0; i < allowed.size(); ++i) logits[static_cast<size_t>(allowed[i])] = scores[i];
    const auto best = std::max_element(logits.begin(), logits.end());
    return static_cast<llama_token>(best - logits.begin());
}

static llama_token fast_greedy_allowed(const std::vector<float> & logits,
                                       const std::vector<llama_token> & allowed) {
    llama_token best_token = allowed.front();
    float best_score = logits[static_cast<size_t>(best_token)];
    for (size_t i = 1; i < allowed.size(); ++i) {
        const llama_token tok = allowed[i];
        const float score = logits[static_cast<size_t>(tok)];
        if (score > best_score || (score == best_score && tok < best_token)) {
            best_score = score;
            best_token = tok;
        }
    }
    return best_token;
}

int main() {
    using Clock = std::chrono::steady_clock;
    std::mt19937_64 rng(42);
    std::normal_distribution<float> norm(0.0f, 1.5f);

    // 1. Test & benchmark Min-p + O(V) quickselect Top-p
    constexpr size_t V = 200058;
    std::vector<float> logits(V);
    for (size_t i = 0; i < V; ++i) logits[i] = norm(rng);
    // Inject a realistic peaked head
    for (int i = 0; i < 16; ++i) logits[static_cast<size_t>(i * 97)] = 10.0f - 0.35f * i;

    const auto ref_top_p = baseline_softmax_top_p(logits, 0.8f, 0.9f, 0.0f);
    const auto fast_top_p = softmax_top_p_sparse(logits, 0.8f, 0.9f, 0.0f);
    double max_err_top_p = 0.0;
    std::vector<double> fast_dense(V, 0.0);
    for (const auto & kv : fast_top_p.entries) fast_dense[static_cast<size_t>(kv.first)] = kv.second;
    for (size_t i = 0; i < V; ++i) max_err_top_p = std::max(max_err_top_p, std::abs(ref_top_p[i] - fast_dense[i]));
    require(max_err_top_p < 1e-9, "top_p quickselect mismatch");

    const auto ref_min_p = baseline_softmax_top_p(logits, 0.8f, 0.95f, 0.05f);
    const auto fast_min_p = softmax_top_p_sparse(logits, 0.8f, 0.95f, 0.05f);
    double max_err_min_p = 0.0;
    std::fill(fast_dense.begin(), fast_dense.end(), 0.0);
    for (const auto & kv : fast_min_p.entries) fast_dense[static_cast<size_t>(kv.first)] = kv.second;
    for (size_t i = 0; i < V; ++i) max_err_min_p = std::max(max_err_min_p, std::abs(ref_min_p[i] - fast_dense[i]));
    require(max_err_min_p < 1e-6, "min_p + top_p mismatch");

    // Benchmark sampling
    constexpr int sample_iters = 20;
    volatile double sink = 0.0;
    auto t0 = Clock::now();
    for (int it = 0; it < sample_iters; ++it) {
        auto p = baseline_softmax_top_p(logits, 0.8f, 0.95f, 0.05f);
        sink += p[0];
    }
    const double base_sample_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count() / sample_iters;
    t0 = Clock::now();
    for (int it = 0; it < sample_iters; ++it) {
        auto p = softmax_top_p_sparse(logits, 0.8f, 0.95f, 0.05f);
        sink += p.entries.front().second;
    }
    const double fast_sample_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count() / sample_iters;

    // 2. Benchmark sparse sample_residual vs dense sample_residual
    std::vector<float> logits2 = logits;
    logits2[0] += 0.4f;
    const auto base_p = baseline_softmax_top_p(logits, 0.8f, 0.9f, 0.05f);
    const auto base_q = baseline_softmax_top_p(logits2, 0.8f, 0.9f, 0.05f);
    const auto sp_p = softmax_top_p_sparse(logits, 0.8f, 0.9f, 0.05f);
    const auto sp_q = softmax_top_p_sparse(logits2, 0.8f, 0.9f, 0.05f);
    constexpr int res_iters = 200;
    t0 = Clock::now();
    for (int it = 0; it < res_iters; ++it) sink += baseline_sample_residual(base_p, base_q, rng);
    const double base_res_us = std::chrono::duration<double, std::micro>(Clock::now() - t0).count() / res_iters;
    t0 = Clock::now();
    for (int it = 0; it < res_iters; ++it) sink += sample_residual_sparse(sp_p, sp_q, rng);
    const double fast_res_us = std::chrono::duration<double, std::micro>(Clock::now() - t0).count() / res_iters;

    // 3. Test & benchmark O(|allowed|) greedy Session::sample
    const std::vector<llama_token> allowed = {15, 3, 99999, 42, 7};
    std::vector<float> logits_copy = logits;
    // Test tie-breaking: smallest token id must win
    logits_copy[3] = 50.0f;
    logits_copy[15] = 50.0f;
    const llama_token fast_tok = fast_greedy_allowed(logits_copy, allowed);
    const llama_token base_tok = baseline_greedy_allowed(logits_copy, allowed);
    require(fast_tok == base_tok && fast_tok == 3, "greedy allowed tie-breaking mismatch");
    logits_copy = logits;
    constexpr int allow_iters = 500;
    t0 = Clock::now();
    for (int it = 0; it < allow_iters; ++it) {
        auto tmp = logits;
        sink += baseline_greedy_allowed(tmp, allowed);
    }
    const double base_allow_us = std::chrono::duration<double, std::micro>(Clock::now() - t0).count() / allow_iters;
    t0 = Clock::now();
    for (int it = 0; it < allow_iters; ++it) {
        sink += fast_greedy_allowed(logits, allowed);
    }
    const double fast_allow_us = std::chrono::duration<double, std::micro>(Clock::now() - t0).count() / allow_iters;

    // 4. Test PLD n-gram lookup + exact Dirac verification Monte Carlo
    const std::vector<llama_token> hist = {10, 20, 30, 40, 50, 60, 10, 20, 30, 77, 88, 10, 20, 30};
    const auto pld_draft = PromptLookupDraft::lookup(hist, 4, 4, 2);
    // Most recent match of [10, 20, 30] is at index 6 -> continuation [77, 88, 10, 20]
    require(pld_draft.size() == 4 && pld_draft[0] == 77 && pld_draft[1] == 88 &&
            pld_draft[2] == 10 && pld_draft[3] == 20, "PLD most-recent n-gram lookup mismatch");
    const std::vector<llama_token> no_match = {1, 2, 3, 4, 5, 6};
    require(PromptLookupDraft::lookup(no_match, 4).empty(), "PLD false positive");

    // Exact Dirac verification: P(emit x) must equal p(x) for all x
    SparseProbs target_dist{{{0, 0.45}, {1, 0.30}, {2, 0.15}, {3, 0.10}}};
    const llama_token draft_tok = 1;
    std::array<int, 4> counts{};
    constexpr int mc_trials = 200000;
    for (int t = 0; t < mc_trials; ++t) {
        const double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
        llama_token emitted;
        if (u <= target_dist.prob(draft_tok)) {
            emitted = draft_tok;
        } else {
            emitted = sample_dirac_residual_sparse(target_dist, draft_tok, rng);
        }
        ++counts[static_cast<size_t>(emitted)];
    }
    double pld_tvd = 0.0;
    for (int i = 0; i < 4; ++i) {
        const double emp = static_cast<double>(counts[static_cast<size_t>(i)]) / mc_trials;
        pld_tvd += 0.5 * std::abs(emp - target_dist.prob(i));
    }
    require(pld_tvd < 0.01, "PLD Dirac verification distribution mismatch");

    // 5. Fused low-rank MTP head equivalence & speedup
    constexpr size_t V_mtp = 32768;
    constexpr size_t D = 1024;
    constexpr size_t R = 32;
    std::vector<float> W_out(V_mtp * D);
    std::vector<float> U(D * R);
    std::vector<float> bias(V_mtp);
    std::vector<float> z(R);
    for (float & x : W_out) x = norm(rng) * 0.05f;
    for (float & x : U) x = norm(rng) * 0.1f;
    for (float & x : bias) x = norm(rng) * 0.1f;
    for (float & x : z) x = norm(rng);
    const float hidden_rms = 1.37f;

    // Precompute M = W_out @ U (V_mtp x R)
    std::vector<float> M(V_mtp * R, 0.0f);
    for (size_t v = 0; v < V_mtp; ++v) {
        const float * w_row = W_out.data() + v * D;
        float * m_row = M.data() + v * R;
        for (size_t d = 0; d < D; ++d) {
            const float w = w_row[d];
            const float * u_row = U.data() + d * R;
            for (size_t r = 0; r < R; ++r) m_row[r] += w * u_row[r];
        }
    }
    std::vector<float> logits_unfused(V_mtp);
    std::vector<float> logits_fused(V_mtp);
    t0 = Clock::now();
    std::vector<float> h(D);
    for (size_t d = 0; d < D; ++d) h[d] = hidden_rms * dot_f32(U.data() + d * R, z.data(), R);
    for (size_t v = 0; v < V_mtp; ++v) logits_unfused[v] = dot_f32(W_out.data() + v * D, h.data(), D) + bias[v];
    const double unfused_mtp_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();

    t0 = Clock::now();
    for (size_t v = 0; v < V_mtp; ++v) logits_fused[v] = hidden_rms * dot_f32(M.data() + v * R, z.data(), R) + bias[v];
    const double fused_mtp_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();

    float max_mtp_err = 0.0f;
    for (size_t v = 0; v < V_mtp; ++v) max_mtp_err = std::max(max_mtp_err, std::abs(logits_unfused[v] - logits_fused[v]));
    require(max_mtp_err < 1e-3f, "fused MTP head numerical mismatch");

    // 6. Single-pass L1d summarize + dot_f32 equivalence & speedup
    constexpr int chunk = 256;
    constexpr int width = 2304;
    constexpr int heads = 4;
    constexpr int slice = width / heads;
    std::vector<float> emb_table(static_cast<size_t>(chunk) * width);
    std::vector<float> salience(static_cast<size_t>(heads) * width);
    std::vector<float> log_w(chunk);
    for (float & x : emb_table) x = norm(rng);
    for (float & x : salience) x = norm(rng) * 0.1f;
    for (int i = 0; i < chunk; ++i) log_w[static_cast<size_t>(i)] = -std::log(static_cast<float>(chunk));
    const float sal_scale = std::sqrt(static_cast<float>(width));

    // Baseline 2-pass flat_rows summarize
    std::vector<float> ref_mean(width, 0.0f);
    t0 = Clock::now();
    {
        std::vector<float> flat_rows(static_cast<size_t>(chunk) * width);
        for (int i = 0; i < chunk; ++i) {
            std::copy_n(emb_table.data() + static_cast<size_t>(i) * width, width,
                        flat_rows.data() + static_cast<size_t>(i) * width);
        }
        std::vector<float> lgt(chunk);
        for (int h_idx = 0; h_idx < heads; ++h_idx) {
            const float * sal = salience.data() + static_cast<size_t>(h_idx) * width;
            float maximum = -std::numeric_limits<float>::infinity();
            for (int i = 0; i < chunk; ++i) {
                const float * row = flat_rows.data() + static_cast<size_t>(i) * width;
                const float d = std::inner_product(sal, sal + width, row, 0.0f);
                lgt[static_cast<size_t>(i)] = log_w[static_cast<size_t>(i)] + d / sal_scale;
                maximum = std::max(maximum, lgt[static_cast<size_t>(i)]);
            }
            float sum = 0.0f;
            for (int i = 0; i < chunk; ++i) {
                const float w = std::exp(lgt[static_cast<size_t>(i)] - maximum);
                sum += w;
                const float * row = flat_rows.data() + static_cast<size_t>(i) * width;
                for (int j = h_idx * slice; j < (h_idx + 1) * slice; ++j) ref_mean[static_cast<size_t>(j)] += row[j] * w;
            }
            for (int j = h_idx * slice; j < (h_idx + 1) * slice; ++j) ref_mean[static_cast<size_t>(j)] /= sum;
        }
    }
    const double base_sum_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();

    // Single-pass L1d online-softmax summarize with dot_f32
    std::vector<float> fast_mean(width, 0.0f);
    t0 = Clock::now();
    {
        std::vector<float> row(width);
        std::array<float, 8> hmax{}, hsum{};
        for (int h_idx = 0; h_idx < heads; ++h_idx) {
            hmax[static_cast<size_t>(h_idx)] = -std::numeric_limits<float>::infinity();
            hsum[static_cast<size_t>(h_idx)] = 0.0f;
        }
        const float inv_sal = 1.0f / sal_scale;
        for (int i = 0; i < chunk; ++i) {
            std::copy_n(emb_table.data() + static_cast<size_t>(i) * width, width, row.data());
            const float bl = log_w[static_cast<size_t>(i)];
            for (int h_idx = 0; h_idx < heads; ++h_idx) {
                const float * sal = salience.data() + static_cast<size_t>(h_idx) * width;
                const float lgt = bl + dot_f32(sal, row.data(), width) * inv_sal;
                const size_t hs = static_cast<size_t>(h_idx);
                const int j0 = h_idx * slice, j1 = j0 + slice;
                float w = 1.0f;
                if (lgt > hmax[hs]) {
                    const float rescale = hsum[hs] > 0.0f ? std::exp(hmax[hs] - lgt) : 0.0f;
                    if (rescale != 0.0f) {
                        for (int j = j0; j < j1; ++j) fast_mean[static_cast<size_t>(j)] *= rescale;
                    }
                    hsum[hs] = hsum[hs] * rescale + 1.0f;
                    hmax[hs] = lgt;
                } else {
                    w = std::exp(lgt - hmax[hs]);
                    hsum[hs] += w;
                }
                for (int j = j0; j < j1; ++j) fast_mean[static_cast<size_t>(j)] += row[static_cast<size_t>(j)] * w;
            }
        }
        for (int h_idx = 0; h_idx < heads; ++h_idx) {
            const float inv_s = 1.0f / hsum[static_cast<size_t>(h_idx)];
            for (int j = h_idx * slice; j < (h_idx + 1) * slice; ++j) fast_mean[static_cast<size_t>(j)] *= inv_s;
        }
    }
    const double fast_sum_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();

    float max_sum_err = 0.0f;
    for (int j = 0; j < width; ++j) {
        max_sum_err = std::max(max_sum_err, std::abs(ref_mean[static_cast<size_t>(j)] - fast_mean[static_cast<size_t>(j)]));
    }
    require(max_sum_err < 1e-4f, "single-pass summarize mismatch");

    std::cout << "{"
              << "\"max_err_top_p\":" << max_err_top_p
              << ",\"max_err_min_p\":" << max_err_min_p
              << ",\"base_sample_ms\":" << base_sample_ms
              << ",\"fast_sample_ms\":" << fast_sample_ms
              << ",\"sample_speedup\":" << (base_sample_ms / std::max(fast_sample_ms, 1e-9))
              << ",\"base_res_us\":" << base_res_us
              << ",\"fast_res_us\":" << fast_res_us
              << ",\"residual_speedup\":" << (base_res_us / std::max(fast_res_us, 1e-9))
              << ",\"base_allow_us\":" << base_allow_us
              << ",\"fast_allow_us\":" << fast_allow_us
              << ",\"allowed_speedup\":" << (base_allow_us / std::max(fast_allow_us, 1e-9))
              << ",\"pld_tvd\":" << pld_tvd
              << ",\"max_mtp_err\":" << max_mtp_err
              << ",\"unfused_mtp_ms\":" << unfused_mtp_ms
              << ",\"fused_mtp_ms\":" << fused_mtp_ms
              << ",\"mtp_speedup\":" << (unfused_mtp_ms / std::max(fused_mtp_ms, 1e-9))
              << ",\"max_sum_err\":" << max_sum_err
              << ",\"base_sum_ms\":" << base_sum_ms
              << ",\"fast_sum_ms\":" << fast_sum_ms
              << ",\"summarize_speedup\":" << (base_sum_ms / std::max(fast_sum_ms, 1e-9))
              << "}\n";
    (void)sink;
    return 0;
}
"""


def test_structural_invariants():
    hiergen_src = HIERGEN_H.read_text(encoding="utf-8")
    convert_src = CONVERT_CPP.read_text(encoding="utf-8")

    # 1. Skip dead coarse session when !use_latent_prefix
    assert "std::unique_ptr<Session> coarse;" in hiergen_src
    assert "if (use_latent_prefix) {\n        coarse = std::make_unique<Session>(" in hiergen_src
    assert "int coarse_positions = 0;" in hiergen_src
    assert '{"global_positions", coarse_positions}' in hiergen_src

    # 2. Skip lm_head on encoder-only sessions & intermediate prefill chunks
    assert "encoder_only_pooled = encoder_only && embeddings && !use_projected_hidden;" in convert_src
    assert "LLAMA_POOLING_TYPE_LAST : LLAMA_POOLING_TYPE_NONE" in convert_src
    assert "evaluate(length - 1, false);" in convert_src
    assert "evaluate(length - 1, is_last_chunk && need_logits);" in convert_src

    # 3. Fused low-rank MTP head + Prompt-Lookup Decoding (PLD)
    assert "project_mtp_fused(" in convert_src
    assert "build_fused_mtp_heads(" in convert_src
    assert "predict_mtp_latent(" in hiergen_src
    assert "class PromptLookupDraft" in hiergen_src
    assert "sample_dirac_residual_sparse(" in hiergen_src
    assert "int pld_max_draft = 0" in hiergen_src

    # 4. Zero-sort Min-p + O(V) quickselect Top-p + sparse sample_residual + O(|allowed|) greedy sample
    assert "softmax_top_p_sparse(" in hiergen_src
    assert "std::nth_element(" in hiergen_src
    assert "sample_residual_sparse(" in hiergen_src
    assert "O(|allowed|) greedy argmax" in convert_src

    # 5. Memory-bandwidth & idle-time hotpaths
    assert "capture_last_n" in convert_src
    assert "dot_f32(" in convert_src
    assert "has_chunk_mlp" in hiergen_src
    assert "resolve_batch_threads(" in convert_src
    assert "params.n_threads_batch = resolve_batch_threads(" in convert_src
    assert "poll_cancelled(" in convert_src
    assert "::poll(&pfd, 1, 0)" in convert_src
    assert "max_initial_room = 8192" in convert_src


def test_cpp_micro_harness_correctness_and_speedups():
    with tempfile.TemporaryDirectory() as tmpdir:
        src_file = Path(tmpdir) / "harness.cpp"
        bin_file = Path(tmpdir) / "harness"
        src_file.write_text(HARNESS_CPP, encoding="utf-8")
        compile_res = subprocess.run(
            ["g++", "-std=c++17", "-O3", "-Wall", "-Wextra", str(src_file), "-o", str(bin_file)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert compile_res.returncode == 0, f"Harness compile failed:\n{compile_res.stderr}"
        assert compile_res.stderr.strip() == "", f"Harness warnings:\n{compile_res.stderr}"

        run_res = subprocess.run([str(bin_file)], capture_output=True, text=True, check=False)
        assert run_res.returncode == 0, f"Harness run failed:\n{run_res.stderr}"
        metrics = json.loads(run_res.stdout.strip())
        print("BENCH_METRICS:", json.dumps(metrics))

        assert metrics["max_err_top_p"] < 1e-9
        assert metrics["max_err_min_p"] < 1e-6
        assert metrics["sample_speedup"] > 2.0
        assert metrics["residual_speedup"] > 2.0
        assert metrics["allowed_speedup"] > 10.0
        assert metrics["pld_tvd"] < 0.01
        assert metrics["max_mtp_err"] < 1e-3
        assert metrics["mtp_speedup"] > 5.0
        assert metrics["max_sum_err"] < 1e-4


@pytest.mark.skipif(not (LLAMA_ROOT / "include" / "llama.h").exists(), reason="llama.cpp headers not present")
def test_convert_unlock_zero_warning_compile():
    with tempfile.TemporaryDirectory() as tmpdir:
        obj_file = Path(tmpdir) / "convert_unlock.o"
        res = subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-Wall",
                "-Wextra",
                "-c",
                "-I",
                str(LLAMA_ROOT / "include"),
                "-I",
                str(LLAMA_ROOT / "ggml" / "include"),
                "-I",
                str(LLAMA_ROOT / "vendor"),
                str(CONVERT_CPP),
                "-o",
                str(obj_file),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, f"Compile failed:\n{res.stderr}"
        assert res.stderr.strip() == "", f"Unexpected compiler warnings:\n{res.stderr}"
