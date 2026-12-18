#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

#if defined(__AVX512F__)
#include <immintrin.h>
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#endif
#endif

namespace photon {
namespace kv {

// ============================================================================
// Portable IEEE-754 binary16 helpers (for PolarQuant block radii)
// ============================================================================

inline uint16_t float_to_fp16(float f) noexcept {
    if (!(f > 0.0f)) {
        return 0;
    }
    if (f >= 65504.0f) {
        return 0x7BFFu;  // max finite positive fp16
    }
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    const uint32_t exp = (bits >> 23) & 0xFFu;
    const uint32_t mant = bits & 0x7FFFFFu;
    if (exp < 103u) {
        return 0;  // underflow to +0
    }
    if (exp < 113u) {
        // Subnormal fp16
        const uint32_t shift = 113u - exp;
        const uint32_t m = (0x800000u | mant) >> (shift + 13u);
        return static_cast<uint16_t>(m);
    }
    const uint32_t h_exp = exp - 112u;
    // Round to nearest even
    const uint32_t round_bit = (mant >> 12) & 1u;
    const uint32_t sticky = (mant & 0xFFFu) != 0u ? 1u : 0u;
    uint32_t h_mant = mant >> 13;
    if (round_bit && (sticky || (h_mant & 1u))) {
        ++h_mant;
    }
    return static_cast<uint16_t>((h_exp << 10) + h_mant);
}

inline float fp16_to_float(uint16_t h) noexcept {
#if defined(__F16C__) || defined(__AVX512F__)
    return _cvtsh_ss(h);
#else
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x3FFu;
    uint32_t bits = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            // Subnormal
            uint32_t m = mant;
            uint32_t e = 113u;
            while ((m & 0x400u) == 0u) {
                m <<= 1;
                --e;
            }
            m &= 0x3FFu;
            bits = sign | (e << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
#endif
}

// ============================================================================
// 1. Expected Attention KV Evictor (Devoto et al., NVIDIA kvpress 2024/2025)
//
// Models future queries as q ~ N(mu_q, Sigma_q) estimated online via Welford
// from prefill queries (zero future-token peeking), and scores cached key k_i
// via the exact closed-form Gaussian log-MGF:
//
//   log E_q[exp(q^T k_i / sqrt(d))] = (mu_q^T k_i) / sqrt(d)
//                                   + (1 / (2 d)) * (k_i^T Sigma_q k_i)
//
// followed by softmax normalization and ||v_i||_2 value-norm weighting:
//
//   score_i = (softmax(log_mgf)_i + eps) * ||v_i||_2
//
// with sink-token and optional recent-window protection.
// ============================================================================

enum class CovarianceMode : uint8_t {
    Full = 0,
    Diagonal = 1,
};

struct ExpectedAttentionConfig {
    size_t head_dim = 128;
    CovarianceMode cov_mode = CovarianceMode::Full;
    size_t sink_tokens = 4;
    size_t recent_tokens = 0;
    float value_norm_epsilon = 0.0f;  // Devoto et al.: 0.0 for NIAH, 0.02 for RULER
    float cov_shrinkage = 0.0f;       // Optional isotropic shrinkage lambda * I
};

class ExpectedAttentionEvictor {
public:
    explicit ExpectedAttentionEvictor(const ExpectedAttentionConfig & cfg = {})
        : cfg_(cfg),
          mean_(cfg.head_dim, 0.0),
          m2_diag_(cfg.head_dim, 0.0),
          m2_full_(cfg.cov_mode == CovarianceMode::Full ? cfg.head_dim * cfg.head_dim : 0, 0.0),
          mean_f_(cfg.head_dim, 0.0f),
          cov_diag_f_(cfg.head_dim, 0.0f),
          cov_full_f_(cfg.cov_mode == CovarianceMode::Full ? cfg.head_dim * cfg.head_dim : 0, 0.0f),
          delta_buf_(cfg.head_dim, 0.0),
          delta2_buf_(cfg.head_dim, 0.0) {
        if (cfg_.head_dim == 0) {
            throw std::invalid_argument("ExpectedAttentionEvictor: head_dim must be > 0");
        }
    }

    void reset() noexcept {
        count_ = 0;
        stats_dirty_ = true;
        std::fill(mean_.begin(), mean_.end(), 0.0);
        std::fill(m2_diag_.begin(), m2_diag_.end(), 0.0);
        std::fill(m2_full_.begin(), m2_full_.end(), 0.0);
    }

    // Streaming Welford update for a single prefill query q in R^d.
    void observe_query(const float * q) noexcept {
        const size_t d = cfg_.head_dim;
        ++count_;
        const double inv_n = 1.0 / static_cast<double>(count_);
        for (size_t i = 0; i < d; ++i) {
            const double x = static_cast<double>(q[i]);
            const double delta = x - mean_[i];
            delta_buf_[i] = delta;
            mean_[i] += delta * inv_n;
            const double delta2 = x - mean_[i];
            delta2_buf_[i] = delta2;
            m2_diag_[i] += delta * delta2;
        }
        if (cfg_.cov_mode == CovarianceMode::Full) {
            for (size_t i = 0; i < d; ++i) {
                const double di = delta_buf_[i];
                double * row = m2_full_.data() + i * d;
                for (size_t j = 0; j < d; ++j) {
                    row[j] += di * delta2_buf_[j];
                }
            }
        }
        stats_dirty_ = true;
    }

    // Batch streaming Welford update for num_queries contiguous [num_queries, d] rows.
    void observe_queries(const float * queries, size_t num_queries) noexcept {
        const size_t d = cfg_.head_dim;
        for (size_t t = 0; t < num_queries; ++t) {
            observe_query(queries + t * d);
        }
    }

    size_t query_count() const noexcept { return count_; }
    size_t head_dim() const noexcept { return cfg_.head_dim; }
    const ExpectedAttentionConfig & config() const noexcept { return cfg_; }

    const std::vector<float> & mean() const noexcept {
        materialize_stats();
        return mean_f_;
    }

    const std::vector<float> & covariance_diag() const noexcept {
        materialize_stats();
        return cov_diag_f_;
    }

    const std::vector<float> & covariance_full() const noexcept {
        materialize_stats();
        return cov_full_f_;
    }

    // Exact closed-form log-MGF:
    //   log_mgf[i] = (mu_q^T k_i) / sqrt(d) + (1 / (2*d)) * (k_i^T Sigma_q k_i)
    void compute_log_mgf_scalar(const float * keys, size_t num_keys, float * out_log_mgf) const noexcept {
        materialize_stats();
        const size_t d = cfg_.head_dim;
        const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(d));
        const float inv_2d = 0.5f / static_cast<float>(d);
        const float * mu = mean_f_.data();

        if (cfg_.cov_mode == CovarianceMode::Diagonal) {
            const float * var = cov_diag_f_.data();
            for (size_t n = 0; n < num_keys; ++n) {
                const float * k = keys + n * d;
                float linear = 0.0f;
                float quad = 0.0f;
                for (size_t j = 0; j < d; ++j) {
                    const float kj = k[j];
                    linear += mu[j] * kj;
                    quad += var[j] * kj * kj;
                }
                out_log_mgf[n] = linear * inv_sqrt_d + quad * inv_2d;
            }
            return;
        }

        const float * cov = cov_full_f_.data();
        for (size_t n = 0; n < num_keys; ++n) {
            const float * k = keys + n * d;
            float linear = 0.0f;
            float quad = 0.0f;
            for (size_t i = 0; i < d; ++i) {
                const float ki = k[i];
                linear += mu[i] * ki;
                const float * cov_row = cov + i * d;
                float row_dot = 0.0f;
                for (size_t j = 0; j < d; ++j) {
                    row_dot += cov_row[j] * k[j];
                }
                quad += ki * row_dot;
            }
            out_log_mgf[n] = linear * inv_sqrt_d + quad * inv_2d;
        }
    }

    void compute_log_mgf(const float * keys, size_t num_keys, float * out_log_mgf) const noexcept {
#if defined(__AVX512F__)
        materialize_stats();
        const size_t d = cfg_.head_dim;
        const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(d));
        const float inv_2d = 0.5f / static_cast<float>(d);
        const float * mu = mean_f_.data();

        if (cfg_.cov_mode == CovarianceMode::Diagonal) {
            const float * var = cov_diag_f_.data();
            for (size_t n = 0; n < num_keys; ++n) {
                const float * k = keys + n * d;
                __m512 acc_lin = _mm512_setzero_ps();
                __m512 acc_quad = _mm512_setzero_ps();
                size_t j = 0;
                for (; j + 16 <= d; j += 16) {
                    const __m512 vk = _mm512_loadu_ps(k + j);
                    const __m512 vmu = _mm512_loadu_ps(mu + j);
                    const __m512 vvar = _mm512_loadu_ps(var + j);
                    acc_lin = _mm512_fmadd_ps(vmu, vk, acc_lin);
                    acc_quad = _mm512_fmadd_ps(vvar, _mm512_mul_ps(vk, vk), acc_quad);
                }
                float linear = _mm512_reduce_add_ps(acc_lin);
                float quad = _mm512_reduce_add_ps(acc_quad);
                for (; j < d; ++j) {
                    const float kj = k[j];
                    linear += mu[j] * kj;
                    quad += var[j] * kj * kj;
                }
                out_log_mgf[n] = linear * inv_sqrt_d + quad * inv_2d;
            }
            return;
        }

        const float * cov = cov_full_f_.data();
        for (size_t n = 0; n < num_keys; ++n) {
            const float * k = keys + n * d;
            __m512 acc_lin = _mm512_setzero_ps();
            size_t j = 0;
            for (; j + 16 <= d; j += 16) {
                acc_lin = _mm512_fmadd_ps(_mm512_loadu_ps(mu + j), _mm512_loadu_ps(k + j), acc_lin);
            }
            float linear = _mm512_reduce_add_ps(acc_lin);
            for (; j < d; ++j) {
                linear += mu[j] * k[j];
            }

            float quad = 0.0f;
            for (size_t i = 0; i < d; ++i) {
                const float ki = k[i];
                const float * cov_row = cov + i * d;
                __m512 acc_row = _mm512_setzero_ps();
                size_t col = 0;
                for (; col + 16 <= d; col += 16) {
                    acc_row = _mm512_fmadd_ps(_mm512_loadu_ps(cov_row + col), _mm512_loadu_ps(k + col), acc_row);
                }
                float row_dot = _mm512_reduce_add_ps(acc_row);
                for (; col < d; ++col) {
                    row_dot += cov_row[col] * k[col];
                }
                quad += ki * row_dot;
            }
            out_log_mgf[n] = linear * inv_sqrt_d + quad * inv_2d;
        }
#else
        compute_log_mgf_scalar(keys, num_keys, out_log_mgf);
#endif
    }

    // Full Expected Attention importance score:
    //   score_i = (softmax(log_mgf)_i + value_norm_epsilon) * ||v_i||_2
    // If values == nullptr, uses unit value norm (1.0f).
    void score_tokens(const float * keys, const float * values, size_t num_tokens,
                      float * out_scores) const noexcept {
        if (num_tokens == 0) {
            return;
        }
        compute_log_mgf(keys, num_tokens, out_scores);

        float max_l = out_scores[0];
        for (size_t i = 1; i < num_tokens; ++i) {
            if (out_scores[i] > max_l) {
                max_l = out_scores[i];
            }
        }
        double denom = 0.0;
        for (size_t i = 0; i < num_tokens; ++i) {
            const float e = std::exp(out_scores[i] - max_l);
            out_scores[i] = e;
            denom += static_cast<double>(e);
        }
        const float inv_denom = denom > 0.0 ? static_cast<float>(1.0 / denom) : 0.0f;
        const float eps = cfg_.value_norm_epsilon;
        const size_t d = cfg_.head_dim;

        for (size_t i = 0; i < num_tokens; ++i) {
            const float prob = out_scores[i] * inv_denom;
            float v_norm = 1.0f;
            if (values != nullptr) {
                v_norm = l2_norm(values + i * d, d);
            }
            out_scores[i] = (prob + eps) * v_norm;
        }
    }

    // Selects up to keep_budget token indices in ascending chronological order.
    // Protects [0, sink_tokens) and [num_tokens - recent_tokens, num_tokens).
    std::vector<size_t> select_kept_indices(const float * keys, const float * values,
                                            size_t num_tokens, size_t keep_budget) const {
        if (keep_budget >= num_tokens) {
            std::vector<size_t> all(num_tokens);
            std::iota(all.begin(), all.end(), size_t{0});
            return all;
        }
        if (keep_budget == 0) {
            return {};
        }

        std::vector<float> scores(num_tokens, 0.0f);
        score_tokens(keys, values, num_tokens, scores.data());

        const size_t sink = std::min(cfg_.sink_tokens, num_tokens);
        const size_t recent_start =
            cfg_.recent_tokens >= num_tokens ? 0 : (num_tokens - cfg_.recent_tokens);

        // Give protected sink and recent tokens +infinity priority.
        const float inf = std::numeric_limits<float>::infinity();
        for (size_t i = 0; i < sink; ++i) {
            scores[i] = inf;
        }
        for (size_t i = recent_start; i < num_tokens; ++i) {
            scores[i] = inf;
        }

        std::vector<size_t> order(num_tokens);
        std::iota(order.begin(), order.end(), size_t{0});
        std::nth_element(
            order.begin(), order.begin() + static_cast<std::ptrdiff_t>(keep_budget), order.end(),
            [&](size_t a, size_t b) {
                if (scores[a] != scores[b]) {
                    return scores[a] > scores[b];
                }
                return a < b;
            });
        order.resize(keep_budget);
        std::sort(order.begin(), order.end());
        return order;
    }

private:
    static float l2_norm(const float * v, size_t d) noexcept {
#if defined(__AVX512F__)
        __m512 acc = _mm512_setzero_ps();
        size_t j = 0;
        for (; j + 16 <= d; j += 16) {
            const __m512 vv = _mm512_loadu_ps(v + j);
            acc = _mm512_fmadd_ps(vv, vv, acc);
        }
        float sum = _mm512_reduce_add_ps(acc);
        for (; j < d; ++j) {
            sum += v[j] * v[j];
        }
        return std::sqrt(sum);
#else
        float sum = 0.0f;
        for (size_t j = 0; j < d; ++j) {
            sum += v[j] * v[j];
        }
        return std::sqrt(sum);
#endif
    }

    void materialize_stats() const noexcept {
        if (!stats_dirty_) {
            return;
        }
        const size_t d = cfg_.head_dim;
        for (size_t i = 0; i < d; ++i) {
            mean_f_[i] = static_cast<float>(mean_[i]);
        }
        const double inv_dof = count_ > 1 ? (1.0 / static_cast<double>(count_ - 1)) : 0.0;
        const float shrink = cfg_.cov_shrinkage;
        for (size_t i = 0; i < d; ++i) {
            const double var = std::max(0.0, m2_diag_[i] * inv_dof);
            cov_diag_f_[i] = static_cast<float>(var) + shrink;
        }
        if (cfg_.cov_mode == CovarianceMode::Full) {
            for (size_t i = 0; i < d; ++i) {
                for (size_t j = 0; j < d; ++j) {
                    const double sym = 0.5 * (m2_full_[i * d + j] + m2_full_[j * d + i]) * inv_dof;
                    cov_full_f_[i * d + j] = static_cast<float>(sym) + (i == j ? shrink : 0.0f);
                }
            }
        }
        stats_dirty_ = false;
    }

    ExpectedAttentionConfig cfg_;
    size_t count_ = 0;
    mutable bool stats_dirty_ = true;

    std::vector<double> mean_;
    std::vector<double> m2_diag_;
    std::vector<double> m2_full_;

    mutable std::vector<float> mean_f_;
    mutable std::vector<float> cov_diag_f_;
    mutable std::vector<float> cov_full_f_;

    std::vector<double> delta_buf_;
    std::vector<double> delta2_buf_;
};

// ============================================================================
// 2. PolarQuant Polar-Coordinate KV Quantizer (Han et al. 2025, arXiv:2502.02617)
//
// Applies deterministic random orthogonal preconditioning (2-round randomized
// Walsh-Hadamard transform, P^T P = I) so every 32-dim block transforms via
// 5-level recursive 2D polar coordinates into:
//   - Level 1 (16 angles, 4-bit): uniform on [-pi, pi)
//   - Level 2 (8 angles,  3-bit): PDF ~ sin^1(2*theta) on [0, pi/2]
//   - Level 3 (4 angles,  3-bit): PDF ~ sin^3(2*theta) on [0, pi/2]
//   - Level 4 (2 angles,  3-bit): PDF ~ sin^7(2*theta) on [0, pi/2]
//   - Level 5 (1 angle,   3-bit): PDF ~ sin^15(2*theta) on [0, pi/2]
//   - 1 FP16 block radius R = ||y_block||_2
//
// Total storage: 16 bytes per 32 coordinates = 4.00 bits/coord (cache-line aligned):
//   - 4.000x compression vs FP16 (64 B -> 16 B)
//   - 8.000x compression vs FP32 (128 B -> 16 B)
//   - ZERO per-block scale / zero-point metadata overhead!
//   - Exact analytical Lloyd-Max codebooks -> E[cos] = 0.99069
//   - Exact analytical unbiasedness scaling (1 / gamma = 1.009399)
//   - Fast LUT-based AVX-512 in-register _mm512_permutexvar_ps inner product
// ============================================================================

struct PolarQuantConfig {
    size_t head_dim = 128;      // Must be a positive multiple of 32
    uint64_t seed = 0x504F4C4152514E54ULL;  // "POLARQNT"
    bool unbiased_dot = true;   // Divide dot products by analytical gamma = prod E[cos(dtheta_l)]
};

namespace detail {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kTwoPi = 6.28318530717958647692f;
constexpr size_t kPolarBlockElems = 32;
constexpr size_t kPolarBlockBytes = 16;

// Analytical Lloyd-Max optimal centroids on [0, pi/2] for PDF ~ sin^(2^(l-1)-1)(2*theta):
//   L2 (sin^1,  3-bit, 8 bins): E[cos] = 0.998682
//   L3 (sin^3,  3-bit, 8 bins): E[cos] = 0.999141
//   L4 (sin^7,  3-bit, 8 bins): E[cos] = 0.999514
//   L5 (sin^15, 3-bit, 8 bins): E[cos] = 0.999743
//   L1 (uniform [-pi, pi), 4-bit, 16 bins): E[cos] = sin(pi/16)/(pi/16) = 0.993587
//   Combined analytical shrinkage gamma = 0.990688, inv_gamma = 1.009399
constexpr float kPolarAnalyticalGamma = 0.990688f;
constexpr float kPolarInvGamma = 1.009399f;

struct PolarCodebooks {
    alignas(64) float cos_l1[16];
    alignas(64) float sin_l1[16];

    alignas(64) float cos_l2[16];  // 8 entries padded to 16 for ZMM permute
    alignas(64) float sin_l2[16];
    float bounds_l2[7];

    alignas(32) float cos_l3[8];   // 8 entries for 3-bit YMM permute
    alignas(32) float sin_l3[8];
    float bounds_l3[7];

    float cos_l4[8];
    float sin_l4[8];
    float bounds_l4[7];

    float cos_l5[8];
    float sin_l5[8];
    float bounds_l5[7];

    PolarCodebooks() noexcept {
        // Level 1: 16 uniform bins on [-pi, pi), bin centers at -pi + (k + 0.5) * (2*pi/16)
        constexpr float step1 = kTwoPi / 16.0f;
        for (int k = 0; k < 16; ++k) {
            const float a = -kPi + (static_cast<float>(k) + 0.5f) * step1;
            cos_l1[k] = std::cos(a);
            sin_l1[k] = std::sin(a);
        }

        constexpr float c2[8] = {
            0.1886034f, 0.3802544f, 0.5485094f, 0.7073425f,
            0.8634538f, 1.0222869f, 1.1905419f, 1.3821929f
        };
        for (int k = 0; k < 8; ++k) {
            cos_l2[k] = std::cos(c2[k]);
            sin_l2[k] = std::sin(c2[k]);
            cos_l2[k + 8] = cos_l2[k];
            sin_l2[k + 8] = sin_l2[k];
        }
        for (int k = 0; k < 7; ++k) {
            bounds_l2[k] = 0.5f * (c2[k] + c2[k + 1]);
        }

        constexpr float c3[8] = {
            0.3077755f, 0.4735037f, 0.6063279f, 0.7268439f,
            0.8439525f, 0.9644685f, 1.0972926f, 1.2630209f
        };
        for (int k = 0; k < 8; ++k) {
            cos_l3[k] = std::cos(c3[k]);
            sin_l3[k] = std::sin(c3[k]);
        }
        for (int k = 0; k < 7; ++k) {
            bounds_l3[k] = 0.5f * (c3[k] + c3[k + 1]);
        }

        constexpr float c4[8] = {
            0.4259772f, 0.5558772f, 0.6549388f, 0.7428624f,
            0.8277455f, 0.9157112f, 1.0148604f, 1.1448191f
        };
        for (int k = 0; k < 8; ++k) {
            cos_l4[k] = std::cos(c4[k]);
            sin_l4[k] = std::sin(c4[k]);
        }
        for (int k = 0; k < 7; ++k) {
            bounds_l4[k] = 0.5f * (c4[k] + c4[k + 1]);
        }

        constexpr float c5[8] = {
            0.5237164f, 0.6202199f, 0.6920327f, 0.7550177f,
            0.8155905f, 0.8785764f, 0.9503919f, 1.0469180f
        };
        for (int k = 0; k < 8; ++k) {
            cos_l5[k] = std::cos(c5[k]);
            sin_l5[k] = std::sin(c5[k]);
        }
        for (int k = 0; k < 7; ++k) {
            bounds_l5[k] = 0.5f * (c5[k] + c5[k + 1]);
        }
    }
};

inline const PolarCodebooks & polar_codebooks() noexcept {
    static const PolarCodebooks cb;
    return cb;
}

inline uint8_t quantize_l1(float angle) noexcept {
    // Map [-pi, pi) -> [0, 15]
    constexpr float inv_step = 16.0f / kTwoPi;
    int idx = static_cast<int>(std::floor((angle + kPi) * inv_step));
    if (idx < 0) {
        idx = 0;
    } else if (idx > 15) {
        idx = 15;
    }
    return static_cast<uint8_t>(idx);
}

inline uint8_t quantize_4bin(float angle, const float bounds[3]) noexcept {
    uint8_t idx = (angle >= bounds[1]) ? 2u : 0u;
    idx += (angle >= bounds[idx]) ? 1u : 0u;
    return idx;
}

inline uint8_t quantize_8bin(float angle, const float bounds[7]) noexcept {
    uint8_t idx = 0;
    if (angle >= bounds[3]) {
        idx = 4;
    }
    if (angle >= bounds[idx + 1]) {
        idx += 2;
    }
    if (angle >= bounds[idx]) {
        idx += 1;
    }
    return idx;
}

inline uint64_t splitmix64(uint64_t & state) noexcept {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

inline void fwht_inplace(float * data, size_t n) noexcept {
    for (size_t len = 1; len < n; len <<= 1) {
        const size_t step = len << 1;
        for (size_t i = 0; i < n; i += step) {
            for (size_t j = 0; j < len; ++j) {
                const float u = data[i + j];
                const float v = data[i + j + len];
                data[i + j] = u + v;
                data[i + j + len] = u - v;
            }
        }
    }
}

}  // namespace detail

class PolarQuantKV {
public:
    explicit PolarQuantKV(const PolarQuantConfig & cfg = {})
        : cfg_(cfg),
          blocks_per_token_(cfg.head_dim / detail::kPolarBlockElems),
          bytes_per_token_(blocks_per_token_ * detail::kPolarBlockBytes),
          signs1_(cfg.head_dim),
          signs2_(cfg.head_dim) {
        if (cfg_.head_dim == 0 || (cfg_.head_dim % detail::kPolarBlockElems) != 0) {
            throw std::invalid_argument("PolarQuantKV: head_dim must be a positive multiple of 32");
        }
        // Largest power-of-2 block size dividing head_dim (e.g. 128 for 128, 64 for 64, 32 for 96)
        fwht_block_ = cfg_.head_dim & (~cfg_.head_dim + 1u);
        inv_fwht_norm_ = 1.0f / static_cast<float>(fwht_block_);

        uint64_t st = cfg_.seed;
        for (size_t i = 0; i < cfg_.head_dim; ++i) {
            const uint64_t r = detail::splitmix64(st);
            signs1_[i] = (r & 1ULL) ? 1.0f : -1.0f;
            signs2_[i] = (r & 2ULL) ? 1.0f : -1.0f;
        }
        // Keep 4 trailing guard bytes so 32-bit loads on the final block never over-read.
        storage_.assign(4, 0);
    }

    size_t head_dim() const noexcept { return cfg_.head_dim; }
    size_t num_tokens() const noexcept { return num_tokens_; }
    size_t bytes_per_token() const noexcept { return bytes_per_token_; }
    size_t blocks_per_token() const noexcept { return blocks_per_token_; }
    size_t compressed_bytes() const noexcept { return num_tokens_ * bytes_per_token_; }
    size_t metadata_bytes() const noexcept { return 0; }  // Zero per-block scale/zero-point headers

    double compression_ratio_vs_fp16() const noexcept {
        return static_cast<double>(cfg_.head_dim * 2u) / static_cast<double>(bytes_per_token_);
    }

    double compression_ratio_vs_fp32() const noexcept {
        return static_cast<double>(cfg_.head_dim * 4u) / static_cast<double>(bytes_per_token_);
    }

    void clear() noexcept {
        num_tokens_ = 0;
        storage_.assign(4, 0);
    }

    void reserve(size_t max_tokens) {
        storage_.reserve(max_tokens * bytes_per_token_ + 4);
    }

    // Orthogonal random preconditioning y = P(x), with P^T P = I.
    void precondition(const float * in, float * out) const noexcept {
        const size_t d = cfg_.head_dim;
        for (size_t i = 0; i < d; ++i) {
            out[i] = in[i] * signs1_[i];
        }
        for (size_t off = 0; off < d; off += fwht_block_) {
            detail::fwht_inplace(out + off, fwht_block_);
        }
        for (size_t i = 0; i < d; ++i) {
            out[i] *= signs2_[i];
        }
        for (size_t off = 0; off < d; off += fwht_block_) {
            detail::fwht_inplace(out + off, fwht_block_);
        }
        for (size_t i = 0; i < d; ++i) {
            out[i] *= inv_fwht_norm_;
        }
    }

    // Inverse orthogonal preconditioning x = P^T(y).
    void unprecondition(const float * in, float * out) const noexcept {
        const size_t d = cfg_.head_dim;
        std::memcpy(out, in, d * sizeof(float));
        for (size_t off = 0; off < d; off += fwht_block_) {
            detail::fwht_inplace(out + off, fwht_block_);
        }
        for (size_t i = 0; i < d; ++i) {
            out[i] *= signs2_[i];
        }
        for (size_t off = 0; off < d; off += fwht_block_) {
            detail::fwht_inplace(out + off, fwht_block_);
        }
        for (size_t i = 0; i < d; ++i) {
            out[i] *= signs1_[i] * inv_fwht_norm_;
        }
    }

    // Quantize and append one token vector x in R^d.
    void append(const float * vec) {
        std::vector<float> rot(cfg_.head_dim);
        precondition(vec, rot.data());
        const size_t old_payload = num_tokens_ * bytes_per_token_;
        storage_.resize(old_payload + bytes_per_token_ + 4, 0);
        uint8_t * dst = storage_.data() + old_payload;
        for (size_t b = 0; b < blocks_per_token_; ++b) {
            encode_block32(rot.data() + b * detail::kPolarBlockElems,
                           dst + b * detail::kPolarBlockBytes);
        }
        ++num_tokens_;
    }

    // Batch append num_vecs contiguous [num_vecs, d] rows.
    void append_batch(const float * vecs, size_t num_vecs) {
        if (num_vecs == 0) {
            return;
        }
        const size_t old_payload = num_tokens_ * bytes_per_token_;
        storage_.resize(old_payload + num_vecs * bytes_per_token_ + 4, 0);
        std::vector<float> rot(cfg_.head_dim);
        for (size_t t = 0; t < num_vecs; ++t) {
            precondition(vecs + t * cfg_.head_dim, rot.data());
            uint8_t * dst = storage_.data() + old_payload + t * bytes_per_token_;
            for (size_t b = 0; b < blocks_per_token_; ++b) {
                encode_block32(rot.data() + b * detail::kPolarBlockElems,
                               dst + b * detail::kPolarBlockBytes);
            }
        }
        num_tokens_ += num_vecs;
    }

    // Dequantize token idx back into Cartesian space R^d.
    void dequantize(size_t idx, float * out) const {
        if (idx >= num_tokens_) {
            throw std::out_of_range("PolarQuantKV::dequantize: index out of range");
        }
        std::vector<float> rot(cfg_.head_dim);
        const uint8_t * src = storage_.data() + idx * bytes_per_token_;
        for (size_t b = 0; b < blocks_per_token_; ++b) {
            decode_block32(src + b * detail::kPolarBlockBytes,
                           rot.data() + b * detail::kPolarBlockElems);
        }
        unprecondition(rot.data(), out);
    }

    // Portable scalar LUT-based inner product over all cached tokens: out_dots[t] ~= <query, k_t>.
    void batch_dot_scalar(const float * query, float * out_dots) const {
        if (num_tokens_ == 0) {
            return;
        }
        std::vector<float> q_rot(cfg_.head_dim);
        precondition(query, q_rot.data());
        const float scale = cfg_.unbiased_dot ? detail::kPolarInvGamma : 1.0f;
        const size_t n_blocks = blocks_per_token_;
        const size_t stride = bytes_per_token_;
        const uint8_t * base = storage_.data();

        for (size_t t = 0; t < num_tokens_; ++t) {
            const uint8_t * tok_ptr = base + t * stride;
            float sum = 0.0f;
            for (size_t b = 0; b < n_blocks; ++b) {
                sum += dot_block32_scalar(q_rot.data() + b * detail::kPolarBlockElems,
                                          tok_ptr + b * detail::kPolarBlockBytes);
            }
            out_dots[t] = sum * scale;
        }
    }

    // AVX-512 LUT-based inner product (with automatic scalar fallback on non-AVX-512 CPUs).
    void batch_dot(const float * query, float * out_dots) const {
#if defined(__AVX512F__)
        if (num_tokens_ == 0) {
            return;
        }
        const size_t d = cfg_.head_dim;
        const size_t half_d = d / 2;
        std::vector<float> q_rot(d);
        precondition(query, q_rot.data());

        // Pre-deinterleave rotated query once into even/odd lanes and pre-scale by unbiasedness factor.
        const float scale = cfg_.unbiased_dot ? detail::kPolarInvGamma : 1.0f;
        std::vector<float> q_even(half_d);
        std::vector<float> q_odd(half_d);
        for (size_t i = 0; i < half_d; ++i) {
            q_even[i] = q_rot[2 * i] * scale;
            q_odd[i] = q_rot[2 * i + 1] * scale;
        }

        const auto & cb = detail::polar_codebooks();
        const __m512 v_cos1 = _mm512_loadu_ps(cb.cos_l1);
        const __m512 v_sin1 = _mm512_loadu_ps(cb.sin_l1);
        const __m512 v_cos2 = _mm512_loadu_ps(cb.cos_l2);
        const __m512 v_sin2 = _mm512_loadu_ps(cb.sin_l2);
        const __m256 v_cos3 = _mm256_loadu_ps(cb.cos_l3);
        const __m256 v_sin3 = _mm256_loadu_ps(cb.sin_l3);

        // Permute indices to interleave 8-element even/odd vectors into 16 lanes:
        // lane 2k gets src_a[k], lane 2k+1 gets src_b[k]
        const __m512i kInterleave16 = _mm512_setr_epi32(
            0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
        const __m256i kInterleave8 = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        const __m512i kNibbleMask = _mm512_set1_epi32(0x0F);
        const __m512i k3BitMask = _mm512_set1_epi32(0x07);
        const __m512i kL2Shifts = _mm512_setr_epi32(
            0, 3, 6, 9, 12, 15, 18, 21, 0, 3, 6, 9, 12, 15, 18, 21);
        const __m256i kL3Shifts = _mm256_setr_epi32(0, 3, 6, 9, 0, 3, 6, 9);
        const __m256i k3BitMask256 = _mm256_set1_epi32(0x07);

        const size_t n_blocks = blocks_per_token_;
        const size_t stride = bytes_per_token_;
        const uint8_t * base = storage_.data();

        for (size_t t = 0; t < num_tokens_; ++t) {
            const uint8_t * tok_ptr = base + t * stride;
            __m512 total_acc = _mm512_setzero_ps();

            for (size_t b = 0; b < n_blocks; ++b) {
                const uint8_t * blk = tok_ptr + b * detail::kPolarBlockBytes;

                // --- Level 1: unpack 16 x 4-bit nibbles from blk[0..7] ---
                uint64_t l1_raw = 0;
                std::memcpy(&l1_raw, blk, sizeof(l1_raw));
                const __m128i v_bytes = _mm_cvtsi64_si128(static_cast<long long>(l1_raw));
                const __m128i v_lo_b = _mm_and_si128(v_bytes, _mm_set1_epi8(0x0F));
                const __m128i v_hi_b = _mm_and_si128(_mm_srli_epi16(v_bytes, 4), _mm_set1_epi8(0x0F));
                const __m128i v_interleaved_b = _mm_unpacklo_epi8(v_lo_b, v_hi_b);
                const __m512i idx1 = _mm512_and_si512(_mm512_cvtepu8_epi32(v_interleaved_b), kNibbleMask);

                const __m512 c1 = _mm512_permutexvar_ps(idx1, v_cos1);
                const __m512 s1 = _mm512_permutexvar_ps(idx1, v_sin1);
                const __m512 qe = _mm512_loadu_ps(q_even.data() + b * 16);
                const __m512 qo = _mm512_loadu_ps(q_odd.data() + b * 16);
                const __m512 pair_dot = _mm512_fmadd_ps(qe, c1, _mm512_mul_ps(qo, s1));

                // --- Levels 3, 4, 5 packed in blk[11..13] (21 bits) + FP16 radius in blk[14..15] ---
                uint16_t r_fp16 = 0;
                std::memcpy(&r_fp16, blk + 14, sizeof(r_fp16));
                const float R = fp16_to_float(r_fp16);

                uint32_t l345_raw = 0;
                std::memcpy(&l345_raw, blk + 11, sizeof(l345_raw));
                const uint8_t i4_0 = static_cast<uint8_t>((l345_raw >> 12) & 0x07u);
                const uint8_t i4_1 = static_cast<uint8_t>((l345_raw >> 15) & 0x07u);
                const uint8_t i5 = static_cast<uint8_t>((l345_raw >> 18) & 0x07u);

                const float r4_0 = R * cb.cos_l5[i5];
                const float r4_1 = R * cb.sin_l5[i5];

                const __m256 r3_in = _mm256_setr_ps(
                    r4_0 * cb.cos_l4[i4_0], r4_0 * cb.sin_l4[i4_0],
                    r4_1 * cb.cos_l4[i4_1], r4_1 * cb.sin_l4[i4_1],
                    0.0f, 0.0f, 0.0f, 0.0f);

                // --- Level 3: 4 x 3-bit angles (bits 0..11) -> 8 radii ---
                const __m256i l3_bits = _mm256_set1_epi32(static_cast<int>(l345_raw & 0xFFFu));
                const __m256i idx3 = _mm256_and_si256(_mm256_srlv_epi32(l3_bits, kL3Shifts), k3BitMask256);
                const __m256 c3 = _mm256_permutevar8x32_ps(v_cos3, idx3);
                const __m256 s3 = _mm256_permutevar8x32_ps(v_sin3, idx3);
                const __m256 r2_even = _mm256_mul_ps(r3_in, c3);
                const __m256 r2_odd = _mm256_mul_ps(r3_in, s3);
                // Pack 4 even (lanes 0..3) and 4 odd (lanes 0..3) into 8 interleaved radii:
                const __m256 r2_packed = _mm256_permute2f128_ps(r2_even, r2_odd, 0x20);
                const __m256 r2_8 = _mm256_permutevar8x32_ps(r2_packed, kInterleave8);

                // --- Level 2: 8 x 3-bit angles in blk[8..10] -> 16 radii ---
                uint32_t l2_raw = 0;
                std::memcpy(&l2_raw, blk + 8, sizeof(l2_raw));
                const __m512i l2_bits = _mm512_set1_epi32(static_cast<int>(l2_raw & 0xFFFFFFu));
                const __m512i idx2 = _mm512_and_si512(_mm512_srlv_epi32(l2_bits, kL2Shifts), k3BitMask);
                const __m512 c2 = _mm512_permutexvar_ps(idx2, v_cos2);
                const __m512 s2 = _mm512_permutexvar_ps(idx2, v_sin2);

                const __m512 r2_512 = _mm512_castps256_ps512(r2_8);
                const __m512 w_even = _mm512_mul_ps(r2_512, c2);
                const __m512 w_odd = _mm512_mul_ps(r2_512, s2);
                const __m512 w_16 = _mm512_permutex2var_ps(w_even, kInterleave16, w_odd);

                total_acc = _mm512_fmadd_ps(w_16, pair_dot, total_acc);
            }
            out_dots[t] = _mm512_reduce_add_ps(total_acc);
        }
#else
        batch_dot_scalar(query, out_dots);
#endif
    }

    static bool has_avx512() noexcept {
#if defined(__AVX512F__)
        return true;
#else
        return false;
#endif
    }

private:
    static void encode_block32(const float * y, uint8_t * dst) noexcept {
        const auto & cb = detail::polar_codebooks();

        float r1[16];
        uint8_t idx1[16];
        for (int j = 0; j < 16; ++j) {
            const float a = y[2 * j];
            const float b = y[2 * j + 1];
            r1[j] = std::hypot(a, b);
            idx1[j] = detail::quantize_l1(std::atan2(b, a));
        }

        float r2[8];
        uint8_t idx2[8];
        for (int j = 0; j < 8; ++j) {
            const float a = r1[2 * j];
            const float b = r1[2 * j + 1];
            r2[j] = std::hypot(a, b);
            idx2[j] = detail::quantize_8bin(std::atan2(b, a), cb.bounds_l2);
        }

        float r3[4];
        uint8_t idx3[4];
        for (int j = 0; j < 4; ++j) {
            const float a = r2[2 * j];
            const float b = r2[2 * j + 1];
            r3[j] = std::hypot(a, b);
            idx3[j] = detail::quantize_8bin(std::atan2(b, a), cb.bounds_l3);
        }

        float r4[2];
        uint8_t idx4[2];
        for (int j = 0; j < 2; ++j) {
            const float a = r3[2 * j];
            const float b = r3[2 * j + 1];
            r4[j] = std::hypot(a, b);
            idx4[j] = detail::quantize_8bin(std::atan2(b, a), cb.bounds_l4);
        }

        const float R = std::hypot(r4[0], r4[1]);
        const uint8_t idx5 = detail::quantize_8bin(std::atan2(r4[1], r4[0]), cb.bounds_l5);

        // Pack Level 1: 16 x 4-bit into dst[0..7]
        for (int j = 0; j < 8; ++j) {
            dst[j] = static_cast<uint8_t>((idx1[2 * j] & 0x0Fu) | ((idx1[2 * j + 1] & 0x0Fu) << 4));
        }

        // Pack Level 2: 8 x 3-bit = 24 bits into dst[8..10]
        uint32_t l2_pack = 0;
        for (int j = 0; j < 8; ++j) {
            l2_pack |= static_cast<uint32_t>(idx2[j] & 0x07u) << (3 * j);
        }
        dst[8] = static_cast<uint8_t>(l2_pack & 0xFFu);
        dst[9] = static_cast<uint8_t>((l2_pack >> 8) & 0xFFu);
        dst[10] = static_cast<uint8_t>((l2_pack >> 16) & 0xFFu);

        // Pack Level 3 (4 x 3-bit) + Level 4 (2 x 3-bit) + Level 5 (1 x 3-bit) = 21 bits into dst[11..13]
        const uint32_t l345_pack =
            (static_cast<uint32_t>(idx3[0] & 0x07u) << 0) |
            (static_cast<uint32_t>(idx3[1] & 0x07u) << 3) |
            (static_cast<uint32_t>(idx3[2] & 0x07u) << 6) |
            (static_cast<uint32_t>(idx3[3] & 0x07u) << 9) |
            (static_cast<uint32_t>(idx4[0] & 0x07u) << 12) |
            (static_cast<uint32_t>(idx4[1] & 0x07u) << 15) |
            (static_cast<uint32_t>(idx5 & 0x07u) << 18);
        dst[11] = static_cast<uint8_t>(l345_pack & 0xFFu);
        dst[12] = static_cast<uint8_t>((l345_pack >> 8) & 0xFFu);
        dst[13] = static_cast<uint8_t>((l345_pack >> 16) & 0xFFu);

        // Pack FP16 block radius R into dst[14..15]
        const uint16_t r_fp16 = float_to_fp16(R);
        std::memcpy(dst + 14, &r_fp16, sizeof(r_fp16));
    }

    static void decode_block32(const uint8_t * blk, float * out) noexcept {
        const auto & cb = detail::polar_codebooks();

        uint16_t r_fp16 = 0;
        std::memcpy(&r_fp16, blk + 14, sizeof(r_fp16));
        const float R = fp16_to_float(r_fp16);

        const uint32_t l345 = static_cast<uint32_t>(blk[11]) |
                              (static_cast<uint32_t>(blk[12]) << 8) |
                              (static_cast<uint32_t>(blk[13]) << 16);
        const uint8_t i4_0 = static_cast<uint8_t>((l345 >> 12) & 0x07u);
        const uint8_t i4_1 = static_cast<uint8_t>((l345 >> 15) & 0x07u);
        const uint8_t i5 = static_cast<uint8_t>((l345 >> 18) & 0x07u);

        const float r4_0 = R * cb.cos_l5[i5];
        const float r4_1 = R * cb.sin_l5[i5];

        const float r3[4] = {
            r4_0 * cb.cos_l4[i4_0], r4_0 * cb.sin_l4[i4_0],
            r4_1 * cb.cos_l4[i4_1], r4_1 * cb.sin_l4[i4_1]
        };

        float r2[8];
        for (int j = 0; j < 4; ++j) {
            const uint8_t i3 = static_cast<uint8_t>((l345 >> (3 * j)) & 0x07u);
            r2[2 * j] = r3[j] * cb.cos_l3[i3];
            r2[2 * j + 1] = r3[j] * cb.sin_l3[i3];
        }

        const uint32_t l2_pack = static_cast<uint32_t>(blk[8]) |
                                 (static_cast<uint32_t>(blk[9]) << 8) |
                                 (static_cast<uint32_t>(blk[10]) << 16);
        float r1[16];
        for (int j = 0; j < 8; ++j) {
            const uint8_t i2 = static_cast<uint8_t>((l2_pack >> (3 * j)) & 0x07u);
            r1[2 * j] = r2[j] * cb.cos_l2[i2];
            r1[2 * j + 1] = r2[j] * cb.sin_l2[i2];
        }

        for (int j = 0; j < 8; ++j) {
            const uint8_t b = blk[j];
            const uint8_t i1_lo = b & 0x0Fu;
            const uint8_t i1_hi = (b >> 4) & 0x0Fu;
            out[4 * j + 0] = r1[2 * j + 0] * cb.cos_l1[i1_lo];
            out[4 * j + 1] = r1[2 * j + 0] * cb.sin_l1[i1_lo];
            out[4 * j + 2] = r1[2 * j + 1] * cb.cos_l1[i1_hi];
            out[4 * j + 3] = r1[2 * j + 1] * cb.sin_l1[i1_hi];
        }
    }

    static float dot_block32_scalar(const float * q_rot, const uint8_t * blk) noexcept {
        const auto & cb = detail::polar_codebooks();

        uint16_t r_fp16 = 0;
        std::memcpy(&r_fp16, blk + 14, sizeof(r_fp16));
        const float R = fp16_to_float(r_fp16);

        const uint32_t l345 = static_cast<uint32_t>(blk[11]) |
                              (static_cast<uint32_t>(blk[12]) << 8) |
                              (static_cast<uint32_t>(blk[13]) << 16);
        const uint8_t i4_0 = static_cast<uint8_t>((l345 >> 12) & 0x07u);
        const uint8_t i4_1 = static_cast<uint8_t>((l345 >> 15) & 0x07u);
        const uint8_t i5 = static_cast<uint8_t>((l345 >> 18) & 0x07u);

        const float r4_0 = R * cb.cos_l5[i5];
        const float r4_1 = R * cb.sin_l5[i5];

        const float r3[4] = {
            r4_0 * cb.cos_l4[i4_0], r4_0 * cb.sin_l4[i4_0],
            r4_1 * cb.cos_l4[i4_1], r4_1 * cb.sin_l4[i4_1]
        };

        float r2[8];
        for (int j = 0; j < 4; ++j) {
            const uint8_t i3 = static_cast<uint8_t>((l345 >> (3 * j)) & 0x07u);
            r2[2 * j] = r3[j] * cb.cos_l3[i3];
            r2[2 * j + 1] = r3[j] * cb.sin_l3[i3];
        }

        const uint32_t l2_pack = static_cast<uint32_t>(blk[8]) |
                                 (static_cast<uint32_t>(blk[9]) << 8) |
                                 (static_cast<uint32_t>(blk[10]) << 16);
        float acc = 0.0f;
        for (int j = 0; j < 8; ++j) {
            const uint8_t i2 = static_cast<uint8_t>((l2_pack >> (3 * j)) & 0x07u);
            const float w0 = r2[j] * cb.cos_l2[i2];
            const float w1 = r2[j] * cb.sin_l2[i2];
            const uint8_t b = blk[j];
            const uint8_t i1_lo = b & 0x0Fu;
            const uint8_t i1_hi = (b >> 4) & 0x0Fu;
            acc += w0 * (q_rot[4 * j + 0] * cb.cos_l1[i1_lo] +
                         q_rot[4 * j + 1] * cb.sin_l1[i1_lo]);
            acc += w1 * (q_rot[4 * j + 2] * cb.cos_l1[i1_hi] +
                         q_rot[4 * j + 3] * cb.sin_l1[i1_hi]);
        }
        return acc;
    }

    PolarQuantConfig cfg_;
    size_t blocks_per_token_ = 0;
    size_t bytes_per_token_ = 0;
    size_t fwht_block_ = 32;
    float inv_fwht_norm_ = 1.0f / 32.0f;
    size_t num_tokens_ = 0;
    std::vector<float> signs1_;
    std::vector<float> signs2_;
    std::vector<uint8_t> storage_;
};

// ============================================================================
// Opt-in runtime hook config for PHOTON hiergen integration
// ============================================================================

struct ExpectedPolarKvOptions {
    bool enable_expected_attention = false;
    bool enable_polar_quant = false;
    ExpectedAttentionConfig expected_attention = {};
    PolarQuantConfig polar_quant = {};
};

}  // namespace kv
}  // namespace photon

#if defined(__AVX512F__) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif
