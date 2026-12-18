#pragma once

// Training-free dynamic activation & channel sparsity kernels for PHOTON sidecar MLPs.
//
// Cross-project synthesis of:
//  - TEAL (Liu et al., ICLR 2025, arXiv:2408.14690): training-free magnitude-based
//    activation thresholding with empirical quantile calibration.
//  - PowerInfer / PowerInfer-2 (Song et al., SOSP 2024, arXiv:2312.12456 / 2406.06282):
//    power-law hot/cold neuron partitioning for L1/L2 cache locality + lightweight
//    online low-rank gate skipping cold `down` rows.
//  - CATS / GRIFFIN: magnitude and column-norm weighted column-skipping for SiLU MLPs.
//
// Header-only C++17 with AVX-512 (4-column unrolled active-list AXPY), AVX2+FMA, and
// portable scalar fallbacks. Zero external dependencies beyond the C++17 standard library.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif

namespace photon_sparsity {

struct SparsityStats {
    size_t total_channels = 0;
    size_t active_channels = 0;
    size_t skipped_channels = 0;
    size_t down_rows_evaluated = 0;
    size_t down_rows_skipped = 0;

    double sparsity_ratio() const {
        return total_channels == 0
            ? 0.0
            : static_cast<double>(skipped_channels) / static_cast<double>(total_channels);
    }

    double down_skip_ratio() const {
        return total_channels == 0
            ? 0.0
            : static_cast<double>(down_rows_skipped) / static_cast<double>(total_channels);
    }
};

struct DynamicSparsityConfig {
    float target_sparsity = 0.0f;          // Target TEAL activation sparsity s in [0, 1).
    float hot_fraction = 0.25f;            // Fraction of channels kept in contiguous hot partition.
    int predictor_rank = 8;                // Low-rank sketch dimension for cold-channel gating.
    float predictor_margin = 0.45f;        // Conservative threshold multiplier for cold-channel gate.
    bool use_column_norm_weighting = false;// CATS/Wanda-style |a_j| * ||W_up[:, j]||_2 weighting.
    bool skip_cold_down = false;           // PowerInfer-style cold down-row skipping via sketch gate.
};

namespace detail {

inline float silu_scalar(float x) {
    return x >= 0.0f ? x / (1.0f + std::exp(-x))
                     : (x * std::exp(x)) / (1.0f + std::exp(x));
}

inline uint64_t splitmix64_next(uint64_t & state) {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

// 64-byte aligned float buffer for cache-line and AVX-512 aligned column storage.
class AlignedFloatBuffer {
public:
    AlignedFloatBuffer() = default;
    ~AlignedFloatBuffer() { release(); }

    AlignedFloatBuffer(const AlignedFloatBuffer & other) {
        if (other.size_ > 0) {
            resize(other.size_);
            std::memcpy(data_, other.data_, size_ * sizeof(float));
        }
    }

    AlignedFloatBuffer & operator=(const AlignedFloatBuffer & other) {
        if (this != &other) {
            release();
            if (other.size_ > 0) {
                resize(other.size_);
                std::memcpy(data_, other.data_, size_ * sizeof(float));
            }
        }
        return *this;
    }

    AlignedFloatBuffer(AlignedFloatBuffer && other) noexcept
        : data_(other.data_), size_(other.size_) {
        other.data_ = nullptr;
        other.size_ = 0;
    }

    AlignedFloatBuffer & operator=(AlignedFloatBuffer && other) noexcept {
        if (this != &other) {
            release();
            data_ = other.data_;
            size_ = other.size_;
            other.data_ = nullptr;
            other.size_ = 0;
        }
        return *this;
    }

    void resize(size_t count) {
        release();
        if (count == 0) {
            return;
        }
        constexpr size_t kAlign = 64;
        const size_t bytes = ((count * sizeof(float) + kAlign - 1) / kAlign) * kAlign;
#if defined(_MSC_VER)
        void * ptr = _aligned_malloc(bytes, kAlign);
#else
        void * ptr = nullptr;
        if (posix_memalign(&ptr, kAlign, bytes) != 0) {
            ptr = nullptr;
        }
#endif
        if (!ptr) {
            throw std::bad_alloc();
        }
        data_ = static_cast<float *>(ptr);
        size_ = count;
        std::memset(data_, 0, bytes);
    }

    void clear() { release(); }
    bool empty() const { return size_ == 0; }
    size_t size() const { return size_; }
    float * data() { return data_; }
    const float * data() const { return data_; }

private:
    void release() {
        if (data_) {
#if defined(_MSC_VER)
            _aligned_free(data_);
#else
            std::free(data_);
#endif
            data_ = nullptr;
            size_ = 0;
        }
    }

    float * data_ = nullptr;
    size_t size_ = 0;
};

inline float dot_f32(const float * a, const float * b, size_t n) {
    size_t i = 0;
#if defined(__AVX512F__)
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    for (; i + 32 <= n; i += 32) {
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), acc0);
        acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16), acc1);
    }
    acc0 = _mm512_add_ps(acc0, acc1);
    for (; i + 16 <= n; i += 16) {
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), acc0);
    }
    alignas(64) float lanes[16];
    _mm512_store_ps(lanes, acc0);
    float sum = ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3])) +
                ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7])) +
                ((lanes[8] + lanes[9]) + (lanes[10] + lanes[11])) +
                ((lanes[12] + lanes[13]) + (lanes[14] + lanes[15]));
#elif defined(__AVX2__) && defined(__FMA__)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    for (; i + 16 <= n; i += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    for (; i + 8 <= n; i += 8) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
    }
    __m128 lo = _mm256_castps256_ps128(acc0);
    __m128 hi = _mm256_extractf128_ps(acc0, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    float sum = _mm_cvtss_f32(s);
#else
    float sum = 0.0f;
#endif
    for (; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

// 4-column unrolled AXPY: y[0..m) += v0*c0 + v1*c1 + v2*c2 + v3*c3.
// Columns c0..c3 are 64-byte aligned.
inline void axpy4_f32(float * y, size_t m,
                      const float * c0, float v0,
                      const float * c1, float v1,
                      const float * c2, float v2,
                      const float * c3, float v3) {
    size_t i = 0;
#if defined(__AVX512F__)
    const __m512 bv0 = _mm512_set1_ps(v0);
    const __m512 bv1 = _mm512_set1_ps(v1);
    const __m512 bv2 = _mm512_set1_ps(v2);
    const __m512 bv3 = _mm512_set1_ps(v3);
    for (; i + 32 <= m; i += 32) {
        __m512 y0 = _mm512_loadu_ps(y + i);
        __m512 y1 = _mm512_loadu_ps(y + i + 16);
        y0 = _mm512_fmadd_ps(bv0, _mm512_load_ps(c0 + i), y0);
        y1 = _mm512_fmadd_ps(bv0, _mm512_load_ps(c0 + i + 16), y1);
        y0 = _mm512_fmadd_ps(bv1, _mm512_load_ps(c1 + i), y0);
        y1 = _mm512_fmadd_ps(bv1, _mm512_load_ps(c1 + i + 16), y1);
        y0 = _mm512_fmadd_ps(bv2, _mm512_load_ps(c2 + i), y0);
        y1 = _mm512_fmadd_ps(bv2, _mm512_load_ps(c2 + i + 16), y1);
        y0 = _mm512_fmadd_ps(bv3, _mm512_load_ps(c3 + i), y0);
        y1 = _mm512_fmadd_ps(bv3, _mm512_load_ps(c3 + i + 16), y1);
        _mm512_storeu_ps(y + i, y0);
        _mm512_storeu_ps(y + i + 16, y1);
    }
    for (; i + 16 <= m; i += 16) {
        __m512 y0 = _mm512_loadu_ps(y + i);
        y0 = _mm512_fmadd_ps(bv0, _mm512_load_ps(c0 + i), y0);
        y0 = _mm512_fmadd_ps(bv1, _mm512_load_ps(c1 + i), y0);
        y0 = _mm512_fmadd_ps(bv2, _mm512_load_ps(c2 + i), y0);
        y0 = _mm512_fmadd_ps(bv3, _mm512_load_ps(c3 + i), y0);
        _mm512_storeu_ps(y + i, y0);
    }
#elif defined(__AVX2__) && defined(__FMA__)
    const __m256 bv0 = _mm256_set1_ps(v0);
    const __m256 bv1 = _mm256_set1_ps(v1);
    const __m256 bv2 = _mm256_set1_ps(v2);
    const __m256 bv3 = _mm256_set1_ps(v3);
    for (; i + 16 <= m; i += 16) {
        __m256 y0 = _mm256_loadu_ps(y + i);
        __m256 y1 = _mm256_loadu_ps(y + i + 8);
        y0 = _mm256_fmadd_ps(bv0, _mm256_load_ps(c0 + i), y0);
        y1 = _mm256_fmadd_ps(bv0, _mm256_load_ps(c0 + i + 8), y1);
        y0 = _mm256_fmadd_ps(bv1, _mm256_load_ps(c1 + i), y0);
        y1 = _mm256_fmadd_ps(bv1, _mm256_load_ps(c1 + i + 8), y1);
        y0 = _mm256_fmadd_ps(bv2, _mm256_load_ps(c2 + i), y0);
        y1 = _mm256_fmadd_ps(bv2, _mm256_load_ps(c2 + i + 8), y1);
        y0 = _mm256_fmadd_ps(bv3, _mm256_load_ps(c3 + i), y0);
        y1 = _mm256_fmadd_ps(bv3, _mm256_load_ps(c3 + i + 8), y1);
        _mm256_storeu_ps(y + i, y0);
        _mm256_storeu_ps(y + i + 8, y1);
    }
    for (; i + 8 <= m; i += 8) {
        __m256 y0 = _mm256_loadu_ps(y + i);
        y0 = _mm256_fmadd_ps(bv0, _mm256_load_ps(c0 + i), y0);
        y0 = _mm256_fmadd_ps(bv1, _mm256_load_ps(c1 + i), y0);
        y0 = _mm256_fmadd_ps(bv2, _mm256_load_ps(c2 + i), y0);
        y0 = _mm256_fmadd_ps(bv3, _mm256_load_ps(c3 + i), y0);
        _mm256_storeu_ps(y + i, y0);
    }
#endif
    for (; i < m; ++i) {
        y[i] += v0 * c0[i] + v1 * c1[i] + v2 * c2[i] + v3 * c3[i];
    }
}

inline void axpy2_f32(float * y, size_t m,
                      const float * c0, float v0,
                      const float * c1, float v1) {
    size_t i = 0;
#if defined(__AVX512F__)
    const __m512 bv0 = _mm512_set1_ps(v0);
    const __m512 bv1 = _mm512_set1_ps(v1);
    for (; i + 16 <= m; i += 16) {
        __m512 y0 = _mm512_loadu_ps(y + i);
        y0 = _mm512_fmadd_ps(bv0, _mm512_load_ps(c0 + i), y0);
        y0 = _mm512_fmadd_ps(bv1, _mm512_load_ps(c1 + i), y0);
        _mm512_storeu_ps(y + i, y0);
    }
#elif defined(__AVX2__) && defined(__FMA__)
    const __m256 bv0 = _mm256_set1_ps(v0);
    const __m256 bv1 = _mm256_set1_ps(v1);
    for (; i + 8 <= m; i += 8) {
        __m256 y0 = _mm256_loadu_ps(y + i);
        y0 = _mm256_fmadd_ps(bv0, _mm256_load_ps(c0 + i), y0);
        y0 = _mm256_fmadd_ps(bv1, _mm256_load_ps(c1 + i), y0);
        _mm256_storeu_ps(y + i, y0);
    }
#endif
    for (; i < m; ++i) {
        y[i] += v0 * c0[i] + v1 * c1[i];
    }
}

inline void axpy1_f32(float * y, size_t m, const float * c0, float v0) {
    size_t i = 0;
#if defined(__AVX512F__)
    const __m512 bv0 = _mm512_set1_ps(v0);
    for (; i + 16 <= m; i += 16) {
        __m512 y0 = _mm512_loadu_ps(y + i);
        y0 = _mm512_fmadd_ps(bv0, _mm512_load_ps(c0 + i), y0);
        _mm512_storeu_ps(y + i, y0);
    }
#elif defined(__AVX2__) && defined(__FMA__)
    const __m256 bv0 = _mm256_set1_ps(v0);
    for (; i + 8 <= m; i += 8) {
        __m256 y0 = _mm256_loadu_ps(y + i);
        y0 = _mm256_fmadd_ps(bv0, _mm256_load_ps(c0 + i), y0);
        _mm256_storeu_ps(y + i, y0);
    }
#endif
    for (; i < m; ++i) {
        y[i] += v0 * c0[i];
    }
}

inline void scale_f32(float * y, size_t m, float alpha) {
    size_t i = 0;
#if defined(__AVX512F__)
    const __m512 va = _mm512_set1_ps(alpha);
    for (; i + 16 <= m; i += 16) {
        _mm512_storeu_ps(y + i, _mm512_mul_ps(_mm512_loadu_ps(y + i), va));
    }
#elif defined(__AVX2__)
    const __m256 va = _mm256_set1_ps(alpha);
    for (; i + 8 <= m; i += 8) {
        _mm256_storeu_ps(y + i, _mm256_mul_ps(_mm256_loadu_ps(y + i), va));
    }
#endif
    for (; i < m; ++i) {
        y[i] *= alpha;
    }
}

inline const char * active_simd_isa() {
#if defined(__AVX512F__)
    return "AVX-512";
#elif defined(__AVX2__) && defined(__FMA__)
    return "AVX2+FMA";
#else
    return "scalar";
#endif
}

}  // namespace detail

// ============================================================================
// 1. TealThresholdCalibrator
// ============================================================================
// Streaming empirical quantile estimator for training-free TEAL activation
// thresholds. Collects |a_j| magnitudes per channel using exact storage up to
// `max_samples_per_channel` and deterministic Algorithm R reservoir sampling
// thereafter.
class TealThresholdCalibrator {
public:
    explicit TealThresholdCalibrator(size_t rank,
                                     size_t max_samples_per_channel = 4096,
                                     uint64_t seed = 0x5445414cULL)
        : rank_(rank),
          max_samples_(std::max<size_t>(1, max_samples_per_channel)),
          rng_state_(seed),
          reservoirs_(rank),
          sum_abs_(rank, 0.0) {
        for (auto & r : reservoirs_) {
            r.reserve(std::min<size_t>(max_samples_, 256));
        }
    }

    void reset() {
        observed_ = 0;
        for (auto & r : reservoirs_) {
            r.clear();
        }
        std::fill(sum_abs_.begin(), sum_abs_.end(), 0.0);
    }

    void observe(const float * activations, size_t n) {
        if (n != rank_) {
            throw std::invalid_argument("TealThresholdCalibrator::observe: activation width mismatch");
        }
        ++observed_;
        for (size_t j = 0; j < rank_; ++j) {
            const float mag = std::fabs(activations[j]);
            sum_abs_[j] += static_cast<double>(mag);
            auto & buf = reservoirs_[j];
            if (buf.size() < max_samples_) {
                buf.push_back(mag);
            } else {
                const uint64_t idx = detail::splitmix64_next(rng_state_) % observed_;
                if (idx < max_samples_) {
                    buf[static_cast<size_t>(idx)] = mag;
                }
            }
        }
    }

    void observe(const std::vector<float> & activations) {
        observe(activations.data(), activations.size());
    }

    // Per-channel TEAL thresholds tau_j such that approximately `target_sparsity`
    // of observed activations in channel j satisfy |a_j| < tau_j.
    std::vector<float> compute_thresholds(float target_sparsity) const {
        std::vector<float> tau(rank_, 0.0f);
        if (target_sparsity <= 0.0f || observed_ == 0) {
            return tau;
        }
        const float clamped = std::min(target_sparsity, 1.0f);
        for (size_t j = 0; j < rank_; ++j) {
            if (reservoirs_[j].empty()) {
                continue;
            }
            std::vector<float> scratch = reservoirs_[j];
            if (clamped >= 1.0f) {
                const float mx = *std::max_element(scratch.begin(), scratch.end());
                tau[j] = std::nextafter(mx, std::numeric_limits<float>::infinity());
                continue;
            }
            const size_t k = std::min(
                scratch.size() - 1,
                static_cast<size_t>(std::floor(static_cast<double>(clamped) *
                                               static_cast<double>(scratch.size()))));
            std::nth_element(scratch.begin(), scratch.begin() + static_cast<std::ptrdiff_t>(k), scratch.end());
            tau[j] = scratch[k];
        }
        return tau;
    }

    // Uniform (global) TEAL threshold across all channels.
    float compute_global_threshold(float target_sparsity) const {
        if (target_sparsity <= 0.0f || observed_ == 0 || rank_ == 0) {
            return 0.0f;
        }
        std::vector<float> all;
        size_t total = 0;
        for (const auto & r : reservoirs_) {
            total += r.size();
        }
        if (total == 0) {
            return 0.0f;
        }
        all.reserve(total);
        for (const auto & r : reservoirs_) {
            all.insert(all.end(), r.begin(), r.end());
        }
        if (target_sparsity >= 1.0f) {
            const float mx = *std::max_element(all.begin(), all.end());
            return std::nextafter(mx, std::numeric_limits<float>::infinity());
        }
        const size_t k = std::min(
            all.size() - 1,
            static_cast<size_t>(std::floor(static_cast<double>(target_sparsity) *
                                           static_cast<double>(all.size()))));
        std::nth_element(all.begin(), all.begin() + static_cast<std::ptrdiff_t>(k), all.end());
        return all[k];
    }

    // CATS / Wanda-style column-norm weighted global threshold mapped back to per-channel
    // activation thresholds tau_j = tau_weighted / ||W_up[:, j]||_2.
    std::vector<float> compute_weighted_thresholds(float target_sparsity,
                                                   const std::vector<float> & col_norms) const {
        if (col_norms.size() != rank_) {
            throw std::invalid_argument("TealThresholdCalibrator::compute_weighted_thresholds: norm size mismatch");
        }
        std::vector<float> tau(rank_, 0.0f);
        if (target_sparsity <= 0.0f || observed_ == 0 || rank_ == 0) {
            return tau;
        }
        std::vector<float> weighted;
        size_t total = 0;
        for (const auto & r : reservoirs_) {
            total += r.size();
        }
        if (total == 0) {
            return tau;
        }
        weighted.reserve(total);
        for (size_t j = 0; j < rank_; ++j) {
            const float norm = col_norms[j];
            for (float mag : reservoirs_[j]) {
                weighted.push_back(mag * norm);
            }
        }
        float tau_w = 0.0f;
        if (target_sparsity >= 1.0f) {
            const float mx = *std::max_element(weighted.begin(), weighted.end());
            tau_w = std::nextafter(mx, std::numeric_limits<float>::infinity());
        } else {
            const size_t k = std::min(
                weighted.size() - 1,
                static_cast<size_t>(std::floor(static_cast<double>(target_sparsity) *
                                               static_cast<double>(weighted.size()))));
            std::nth_element(weighted.begin(), weighted.begin() + static_cast<std::ptrdiff_t>(k), weighted.end());
            tau_w = weighted[k];
        }
        for (size_t j = 0; j < rank_; ++j) {
            tau[j] = col_norms[j] > 1.0e-12f ? (tau_w / col_norms[j]) : std::numeric_limits<float>::infinity();
        }
        return tau;
    }

    // Mean |a_j| per channel (useful as a zero-threshold hotness score).
    std::vector<float> channel_mean_abs() const {
        std::vector<float> out(rank_, 0.0f);
        if (observed_ == 0) {
            return out;
        }
        const double inv = 1.0 / static_cast<double>(observed_);
        for (size_t j = 0; j < rank_; ++j) {
            out[j] = static_cast<float>(sum_abs_[j] * inv);
        }
        return out;
    }

    // Empirical activation frequency P(|a_j| >= tau_j) per channel for PowerInfer hot/cold split.
    std::vector<float> channel_hotness(const std::vector<float> & thresholds) const {
        if (thresholds.size() != rank_) {
            throw std::invalid_argument("TealThresholdCalibrator::channel_hotness: threshold size mismatch");
        }
        std::vector<float> freq(rank_, 0.0f);
        for (size_t j = 0; j < rank_; ++j) {
            const auto & buf = reservoirs_[j];
            if (buf.empty()) {
                continue;
            }
            size_t active = 0;
            const float tj = thresholds[j];
            for (float mag : buf) {
                if (mag > 0.0f && mag >= tj) {
                    ++active;
                }
            }
            freq[j] = static_cast<float>(active) / static_cast<float>(buf.size());
        }
        return freq;
    }

    size_t rank() const { return rank_; }
    size_t samples_observed() const { return observed_; }

private:
    size_t rank_ = 0;
    size_t max_samples_ = 4096;
    uint64_t rng_state_ = 0x5445414cULL;
    size_t observed_ = 0;
    std::vector<std::vector<float>> reservoirs_;
    std::vector<double> sum_abs_;
};

// ============================================================================
// 2. ColumnSkipSparseUpMatrix
// ============================================================================
// Contiguous column-major [rank, M] representation of W_up (originally stored
// row-major [M, rank] in PHOTON GGUF sidecars). Each column is 64-byte aligned
// so skipping channel j omits an entire O(M) memory read + FMA pass with zero
// scatter/gather overhead.
class ColumnSkipSparseUpMatrix {
public:
    ColumnSkipSparseUpMatrix() = default;

    // Construct from row-major W_up of shape [out_dim, rank].
    ColumnSkipSparseUpMatrix(const float * row_major_up, size_t out_dim, size_t rank) {
        load_row_major(row_major_up, out_dim, rank);
    }

    void load_row_major(const float * row_major_up, size_t out_dim, size_t rank) {
        out_dim_ = out_dim;
        rank_ = rank;
        // Pad column stride to 16 floats (64 bytes) for aligned AVX-512 loads.
        col_stride_ = ((out_dim + 15) / 16) * 16;
        cols_.resize(rank_ * col_stride_);
        col_norms_.assign(rank_, 0.0f);
        if (out_dim_ == 0 || rank_ == 0) {
            return;
        }
        float * dst = cols_.data();
        for (size_t j = 0; j < rank_; ++j) {
            float * col = dst + j * col_stride_;
            double norm_sq = 0.0;
            for (size_t i = 0; i < out_dim_; ++i) {
                const float w = row_major_up[i * rank_ + j];
                col[i] = w;
                norm_sq += static_cast<double>(w) * static_cast<double>(w);
            }
            col_norms_[j] = static_cast<float>(std::sqrt(norm_sq));
        }
    }

    // Load from already-permuted column-major data (or reorder columns by `perm`).
    void load_row_major_permuted(const float * row_major_up,
                                 size_t out_dim,
                                 size_t rank,
                                 const std::vector<size_t> & perm) {
        if (perm.size() != rank) {
            throw std::invalid_argument("ColumnSkipSparseUpMatrix::load_row_major_permuted: perm size mismatch");
        }
        out_dim_ = out_dim;
        rank_ = rank;
        col_stride_ = ((out_dim + 15) / 16) * 16;
        cols_.resize(rank_ * col_stride_);
        col_norms_.assign(rank_, 0.0f);
        if (out_dim_ == 0 || rank_ == 0) {
            return;
        }
        float * dst = cols_.data();
        for (size_t new_j = 0; new_j < rank_; ++new_j) {
            const size_t orig_j = perm[new_j];
            float * col = dst + new_j * col_stride_;
            double norm_sq = 0.0;
            for (size_t i = 0; i < out_dim_; ++i) {
                const float w = row_major_up[i * rank_ + orig_j];
                col[i] = w;
                norm_sq += static_cast<double>(w) * static_cast<double>(w);
            }
            col_norms_[new_j] = static_cast<float>(std::sqrt(norm_sq));
        }
    }

    // Sparse column-skip GEMV: out[0..m_out) = W_up[0..m_out, :] @ active(a).
    // Channels with a[j] == 0 or |a[j]| < tau[j] are skipped completely.
    // Pass tau == nullptr for exact zero-skip (lossless parity with dense GEMV).
    SparsityStats gemv_sparse(const float * a,
                              const float * tau,
                              float * out,
                              size_t m_out = 0,
                              float output_scale = 1.0f) const {
        const size_t m = (m_out == 0 || m_out > out_dim_) ? out_dim_ : m_out;
        SparsityStats stats;
        stats.total_channels = rank_;
        if (m == 0) {
            return stats;
        }
        std::memset(out, 0, m * sizeof(float));
        if (rank_ == 0) {
            return stats;
        }

        // Stack-allocated active list for typical PHOTON ranks (<= 256), heap fallback otherwise.
        constexpr size_t kStackCap = 256;
        size_t stack_idx[kStackCap];
        float stack_val[kStackCap];
        std::vector<size_t> heap_idx;
        std::vector<float> heap_val;
        size_t * active_idx = stack_idx;
        float * active_val = stack_val;
        if (rank_ > kStackCap) {
            heap_idx.resize(rank_);
            heap_val.resize(rank_);
            active_idx = heap_idx.data();
            active_val = heap_val.data();
        }

        size_t n_active = 0;
        if (tau != nullptr) {
            for (size_t j = 0; j < rank_; ++j) {
                const float v = a[j];
                if (v != 0.0f && std::fabs(v) >= tau[j]) {
                    active_idx[n_active] = j;
                    active_val[n_active] = v;
                    ++n_active;
                }
            }
        } else {
            for (size_t j = 0; j < rank_; ++j) {
                const float v = a[j];
                if (v != 0.0f) {
                    active_idx[n_active] = j;
                    active_val[n_active] = v;
                    ++n_active;
                }
            }
        }

        stats.active_channels = n_active;
        stats.skipped_channels = rank_ - n_active;

        execute_active_axpy(active_idx, active_val, n_active, out, m, output_scale);
        return stats;
    }

    // Sparse column-skip GEMV with a uniform scalar threshold `uniform_tau`.
    SparsityStats gemv_sparse_uniform(const float * a,
                                      float uniform_tau,
                                      float * out,
                                      size_t m_out = 0,
                                      float output_scale = 1.0f) const {
        const size_t m = (m_out == 0 || m_out > out_dim_) ? out_dim_ : m_out;
        SparsityStats stats;
        stats.total_channels = rank_;
        if (m == 0) {
            return stats;
        }
        std::memset(out, 0, m * sizeof(float));
        if (rank_ == 0) {
            return stats;
        }

        constexpr size_t kStackCap = 256;
        size_t stack_idx[kStackCap];
        float stack_val[kStackCap];
        std::vector<size_t> heap_idx;
        std::vector<float> heap_val;
        size_t * active_idx = stack_idx;
        float * active_val = stack_val;
        if (rank_ > kStackCap) {
            heap_idx.resize(rank_);
            heap_val.resize(rank_);
            active_idx = heap_idx.data();
            active_val = heap_val.data();
        }

        size_t n_active = 0;
        if (uniform_tau > 0.0f) {
            for (size_t j = 0; j < rank_; ++j) {
                const float v = a[j];
                if (std::fabs(v) >= uniform_tau) {
                    active_idx[n_active] = j;
                    active_val[n_active] = v;
                    ++n_active;
                }
            }
        } else {
            for (size_t j = 0; j < rank_; ++j) {
                const float v = a[j];
                if (v != 0.0f) {
                    active_idx[n_active] = j;
                    active_val[n_active] = v;
                    ++n_active;
                }
            }
        }

        stats.active_channels = n_active;
        stats.skipped_channels = rank_ - n_active;

        execute_active_axpy(active_idx, active_val, n_active, out, m, output_scale);
        return stats;
    }

    // Execute directly from a pre-filtered active channel list (used by HotColdNeuronPartitioner).
    void gemv_from_active_list(const size_t * active_idx,
                               const float * active_val,
                               size_t n_active,
                               float * out,
                               size_t m_out = 0,
                               float output_scale = 1.0f) const {
        const size_t m = (m_out == 0 || m_out > out_dim_) ? out_dim_ : m_out;
        if (m == 0) {
            return;
        }
        std::memset(out, 0, m * sizeof(float));
        execute_active_axpy(active_idx, active_val, n_active, out, m, output_scale);
    }

    // Dense SIMD baseline (processes all columns with the same 4-col AVX-512 AXPY kernel
    // for fair apples-to-apples SIMD benchmarking against sparse column-skip).
    void gemv_dense(const float * a, float * out, size_t m_out = 0, float output_scale = 1.0f) const {
        const size_t m = (m_out == 0 || m_out > out_dim_) ? out_dim_ : m_out;
        if (m == 0) {
            return;
        }
        std::memset(out, 0, m * sizeof(float));
        if (rank_ == 0) {
            return;
        }
        const float * base = cols_.data();
        size_t j = 0;
        for (; j + 4 <= rank_; j += 4) {
            detail::axpy4_f32(out, m,
                              base + (j + 0) * col_stride_, a[j + 0],
                              base + (j + 1) * col_stride_, a[j + 1],
                              base + (j + 2) * col_stride_, a[j + 2],
                              base + (j + 3) * col_stride_, a[j + 3]);
        }
        if (j + 2 <= rank_) {
            detail::axpy2_f32(out, m,
                              base + (j + 0) * col_stride_, a[j + 0],
                              base + (j + 1) * col_stride_, a[j + 1]);
            j += 2;
        }
        if (j < rank_) {
            detail::axpy1_f32(out, m, base + j * col_stride_, a[j]);
        }
        if (output_scale != 1.0f) {
            detail::scale_f32(out, m, output_scale);
        }
    }

    bool empty() const { return out_dim_ == 0 || rank_ == 0; }
    size_t out_dim() const { return out_dim_; }
    size_t rank() const { return rank_; }
    size_t col_stride() const { return col_stride_; }
    const std::vector<float> & col_norms() const { return col_norms_; }

private:
    void execute_active_axpy(const size_t * active_idx,
                             const float * active_val,
                             size_t n_active,
                             float * out,
                             size_t m,
                             float output_scale) const {
        const float * base = cols_.data();
        size_t k = 0;
        for (; k + 4 <= n_active; k += 4) {
            detail::axpy4_f32(out, m,
                              base + active_idx[k + 0] * col_stride_, active_val[k + 0],
                              base + active_idx[k + 1] * col_stride_, active_val[k + 1],
                              base + active_idx[k + 2] * col_stride_, active_val[k + 2],
                              base + active_idx[k + 3] * col_stride_, active_val[k + 3]);
        }
        if (k + 2 <= n_active) {
            detail::axpy2_f32(out, m,
                              base + active_idx[k + 0] * col_stride_, active_val[k + 0],
                              base + active_idx[k + 1] * col_stride_, active_val[k + 1]);
            k += 2;
        }
        if (k < n_active) {
            detail::axpy1_f32(out, m,
                              base + active_idx[k] * col_stride_, active_val[k]);
        }
        if (output_scale != 1.0f && n_active > 0) {
            detail::scale_f32(out, m, output_scale);
        }
    }

    size_t out_dim_ = 0;
    size_t rank_ = 0;
    size_t col_stride_ = 0;
    detail::AlignedFloatBuffer cols_;
    std::vector<float> col_norms_;
};

// ============================================================================
// 3. HotColdNeuronPartitioner
// ============================================================================
// PowerInfer-style hot/cold channel partitioner + training-free low-rank online
// predictor for PHOTON's two-layer bottleneck MLP:
//   y = W_up @ act(W_down @ x)
//
// 1. Permutes intermediate channels [0..r) so the `n_hot` hottest channels sit
//    contiguously at [0, n_hot) in both W_down_perm and W_up_perm (L1/L2 locality).
// 2. Builds a compact rank-p orthonormal sketch (U_p, V_p) of W_down_cold via
//    training-free randomized subspace iteration (3 power iterations).
// 3. At inference time:
//    - Hot channels [0, n_hot): always evaluate exact W_down row, apply SiLU (if
//      enabled), and filter by TEAL threshold tau_j.
//    - Cold channels [n_hot, r): if `skip_cold_down` is enabled and tau_j > 0,
//      evaluate cheap low-rank score s = U_p @ (V_p^T @ x) in O(p * (K + n_cold));
//      skip exact W_down_cold row whenever |act(s_j)| < margin * tau_j.
//    - Active hot + active cold channels feed directly into ColumnSkipSparseUpMatrix.
class HotColdNeuronPartitioner {
public:
    HotColdNeuronPartitioner() = default;

    // Build partitioner from row-major W_down [rank, in_dim] and row-major W_up [out_dim, rank].
    // `hotness_scores` (length `rank`, optional): higher score = hotter channel.
    // If empty, defaults to channel importance ||W_down[j,:]||_2 * ||W_up[:,j]||_2.
    void build(const float * row_major_down,
               size_t in_dim,
               const float * row_major_up,
               size_t out_dim,
               size_t rank,
               bool apply_silu,
               const std::vector<float> & hotness_scores = {},
               const std::vector<float> & per_channel_tau = {},
               const DynamicSparsityConfig & cfg = {}) {
        in_dim_ = in_dim;
        out_dim_ = out_dim;
        rank_ = rank;
        apply_silu_ = apply_silu;
        cfg_ = cfg;

        if (rank_ == 0 || in_dim_ == 0 || out_dim_ == 0) {
            return;
        }

        // Determine hot/cold permutation (descending hotness).
        std::vector<float> scores(rank_, 0.0f);
        if (hotness_scores.size() == rank_) {
            scores = hotness_scores;
        } else {
            for (size_t j = 0; j < rank_; ++j) {
                const float * drow = row_major_down + j * in_dim_;
                const float dn = std::sqrt(detail::dot_f32(drow, drow, in_dim_));
                double un_sq = 0.0;
                for (size_t i = 0; i < out_dim_; ++i) {
                    const float w = row_major_up[i * rank_ + j];
                    un_sq += static_cast<double>(w) * static_cast<double>(w);
                }
                scores[j] = dn * static_cast<float>(std::sqrt(un_sq));
            }
        }

        perm_.resize(rank_);
        std::iota(perm_.begin(), perm_.end(), 0);
        std::stable_sort(perm_.begin(), perm_.end(), [&](size_t a, size_t b) {
            return scores[a] > scores[b];
        });

        inv_perm_.resize(rank_);
        for (size_t new_j = 0; new_j < rank_; ++new_j) {
            inv_perm_[perm_[new_j]] = new_j;
        }

        const float clamped_hot = std::max(0.0f, std::min(1.0f, cfg_.hot_fraction));
        n_hot_ = static_cast<size_t>(std::round(clamped_hot * static_cast<float>(rank_)));
        if (n_hot_ > rank_) {
            n_hot_ = rank_;
        }

        // Permute W_down rows so hot channels [0, n_hot_) are contiguous.
        down_perm_.resize(rank_ * in_dim_);
        for (size_t new_j = 0; new_j < rank_; ++new_j) {
            const size_t orig_j = perm_[new_j];
            std::memcpy(down_perm_.data() + new_j * in_dim_,
                        row_major_down + orig_j * in_dim_,
                        in_dim_ * sizeof(float));
        }

        // Permute W_up columns into aligned column-major layout.
        up_sparse_.load_row_major_permuted(row_major_up, out_dim_, rank_, perm_);

        // Permute per-channel thresholds (default 0 => lossless exact zero-skip).
        set_thresholds(per_channel_tau);

        // Build lightweight low-rank predictor sketch for cold down rows [n_hot_, rank_).
        build_cold_predictor();
    }

    // Update thresholds (in ORIGINAL unpermuted channel order) without rebuilding weights.
    void set_thresholds(const std::vector<float> & orig_tau) {
        tau_perm_.assign(rank_, 0.0f);
        if (orig_tau.size() == rank_) {
            for (size_t new_j = 0; new_j < rank_; ++new_j) {
                tau_perm_[new_j] = std::max(0.0f, orig_tau[perm_[new_j]]);
            }
        }
    }

    void set_uniform_threshold(float uniform_tau) {
        tau_perm_.assign(rank_, std::max(0.0f, uniform_tau));
    }

    void set_skip_cold_down(bool enable, float margin = -1.0f) {
        cfg_.skip_cold_down = enable;
        if (margin >= 0.0f) {
            cfg_.predictor_margin = margin;
        }
    }

    // Forward pass: out[0..m_out) = output_scale * W_up[0..m_out, :] @ act(W_down @ x).
    SparsityStats forward(const float * x,
                          float * out,
                          size_t m_out = 0,
                          float output_scale = 1.0f) const {
        const size_t m = (m_out == 0 || m_out > out_dim_) ? out_dim_ : m_out;
        SparsityStats stats;
        stats.total_channels = rank_;
        if (m == 0 || rank_ == 0) {
            return stats;
        }

        constexpr size_t kStackCap = 256;
        size_t stack_idx[kStackCap];
        float stack_val[kStackCap];
        std::vector<size_t> heap_idx;
        std::vector<float> heap_val;
        size_t * active_idx = stack_idx;
        float * active_val = stack_val;
        if (rank_ > kStackCap) {
            heap_idx.resize(rank_);
            heap_val.resize(rank_);
            active_idx = heap_idx.data();
            active_val = heap_val.data();
        }

        size_t n_active = 0;
        size_t down_eval = 0;
        size_t down_skip = 0;

        // 1. Hot channels [0, n_hot_): always compute exact down projection.
        for (size_t j = 0; j < n_hot_; ++j) {
            const float * drow = down_perm_.data() + j * in_dim_;
            float h = detail::dot_f32(drow, x, in_dim_);
            ++down_eval;
            if (apply_silu_) {
                h = detail::silu_scalar(h);
            }
            if (h != 0.0f && std::fabs(h) >= tau_perm_[j]) {
                active_idx[n_active] = j;
                active_val[n_active] = h;
                ++n_active;
            }
        }

        // 2. Cold channels [n_hot_, rank_): optional low-rank online predictor gate.
        const size_t n_cold = rank_ - n_hot_;
        const bool use_predictor = cfg_.skip_cold_down && n_cold > 0 && pred_rank_ > 0;
        if (use_predictor) {
            // Project x into predictor subspace: z = V_p^T @ x, shape [pred_rank_].
            constexpr size_t kPredStack = 32;
            float z_stack[kPredStack];
            std::vector<float> z_heap;
            float * z = z_stack;
            if (pred_rank_ > kPredStack) {
                z_heap.resize(pred_rank_);
                z = z_heap.data();
            }
            for (size_t p = 0; p < pred_rank_; ++p) {
                z[p] = detail::dot_f32(pred_v_.data() + p * in_dim_, x, in_dim_);
            }
            const float margin = std::max(0.0f, cfg_.predictor_margin);
            for (size_t c = 0; c < n_cold; ++c) {
                const size_t j = n_hot_ + c;
                const float tj = tau_perm_[j];
                if (tj > 0.0f) {
                    const float * urow = pred_u_.data() + c * pred_rank_;
                    float pred_h = 0.0f;
                    for (size_t p = 0; p < pred_rank_; ++p) {
                        pred_h += urow[p] * z[p];
                    }
                    if (apply_silu_) {
                        pred_h = detail::silu_scalar(pred_h);
                    }
                    if (std::fabs(pred_h) < margin * tj) {
                        ++down_skip;
                        continue;
                    }
                }
                const float * drow = down_perm_.data() + j * in_dim_;
                float h = detail::dot_f32(drow, x, in_dim_);
                ++down_eval;
                if (apply_silu_) {
                    h = detail::silu_scalar(h);
                }
                if (h != 0.0f && std::fabs(h) >= tj) {
                    active_idx[n_active] = j;
                    active_val[n_active] = h;
                    ++n_active;
                }
            }
        } else {
            for (size_t j = n_hot_; j < rank_; ++j) {
                const float * drow = down_perm_.data() + j * in_dim_;
                float h = detail::dot_f32(drow, x, in_dim_);
                ++down_eval;
                if (apply_silu_) {
                    h = detail::silu_scalar(h);
                }
                if (h != 0.0f && std::fabs(h) >= tau_perm_[j]) {
                    active_idx[n_active] = j;
                    active_val[n_active] = h;
                    ++n_active;
                }
            }
        }

        up_sparse_.gemv_from_active_list(active_idx, active_val, n_active, out, m, output_scale);

        stats.active_channels = n_active;
        stats.skipped_channels = rank_ - n_active;
        stats.down_rows_evaluated = down_eval;
        stats.down_rows_skipped = down_skip;
        return stats;
    }

    bool empty() const { return rank_ == 0 || in_dim_ == 0 || out_dim_ == 0; }
    size_t rank() const { return rank_; }
    size_t n_hot() const { return n_hot_; }
    size_t n_cold() const { return rank_ - n_hot_; }
    size_t predictor_rank() const { return pred_rank_; }
    const std::vector<size_t> & permutation() const { return perm_; }
    const ColumnSkipSparseUpMatrix & up_matrix() const { return up_sparse_; }

private:
    // Training-free randomized subspace iteration (3 power iterations) producing
    // W_down_cold [n_cold, in_dim] ~= U_p [n_cold, p] @ V_p^T [p, in_dim].
    void build_cold_predictor() {
        const size_t n_cold = rank_ - n_hot_;
        pred_u_.clear();
        pred_v_.clear();
        pred_rank_ = 0;
        if (n_cold == 0 || cfg_.predictor_rank <= 0 || in_dim_ == 0) {
            return;
        }
        const size_t p = std::min<size_t>(
            static_cast<size_t>(cfg_.predictor_rank),
            std::min(n_cold, in_dim_));
        if (p == 0) {
            return;
        }

        // Initialize V [p, in_dim] with deterministic pseudo-random unit vectors.
        std::vector<float> V(p * in_dim_, 0.0f);
        uint64_t rng = 0x504f574552494e46ULL ^ (static_cast<uint64_t>(n_cold) << 16) ^ in_dim_;
        for (size_t k = 0; k < p; ++k) {
            float * vk = V.data() + k * in_dim_;
            for (size_t d = 0; d < in_dim_; ++d) {
                const uint64_t r = detail::splitmix64_next(rng);
                vk[d] = (static_cast<float>(r & 0xFFFFFFULL) / 8388608.0f) - 1.0f;
            }
        }

        const auto orthonormalize_rows = [](std::vector<float> & M, size_t rows, size_t cols) {
            for (size_t i = 0; i < rows; ++i) {
                float * ri = M.data() + i * cols;
                for (size_t prev = 0; prev < i; ++prev) {
                    const float * rp = M.data() + prev * cols;
                    const float proj = detail::dot_f32(ri, rp, cols);
                    for (size_t c = 0; c < cols; ++c) {
                        ri[c] -= proj * rp[c];
                    }
                }
                const float norm = std::sqrt(detail::dot_f32(ri, ri, cols));
                if (norm > 1.0e-12f) {
                    const float inv = 1.0f / norm;
                    for (size_t c = 0; c < cols; ++c) {
                        ri[c] *= inv;
                    }
                } else {
                    std::fill(ri, ri + cols, 0.0f);
                }
            }
        };

        orthonormalize_rows(V, p, in_dim_);

        std::vector<float> U(n_cold * p, 0.0f);
        const float * Wc = down_perm_.data() + n_hot_ * in_dim_;

        // 3 subspace power iterations: U = W_c V^T, V = U^T W_c, orthonormalize V.
        constexpr int kPowerIters = 3;
        for (int iter = 0; iter < kPowerIters; ++iter) {
            for (size_t c = 0; c < n_cold; ++c) {
                const float * wrow = Wc + c * in_dim_;
                float * urow = U.data() + c * p;
                for (size_t k = 0; k < p; ++k) {
                    urow[k] = detail::dot_f32(wrow, V.data() + k * in_dim_, in_dim_);
                }
            }
            if (iter + 1 < kPowerIters) {
                std::fill(V.begin(), V.end(), 0.0f);
                for (size_t c = 0; c < n_cold; ++c) {
                    const float * wrow = Wc + c * in_dim_;
                    const float * urow = U.data() + c * p;
                    for (size_t k = 0; k < p; ++k) {
                        const float uk = urow[k];
                        float * vk = V.data() + k * in_dim_;
                        for (size_t d = 0; d < in_dim_; ++d) {
                            vk[d] += uk * wrow[d];
                        }
                    }
                }
                orthonormalize_rows(V, p, in_dim_);
            }
        }

        pred_rank_ = p;
        pred_u_ = std::move(U);
        pred_v_ = std::move(V);
    }

    size_t in_dim_ = 0;
    size_t out_dim_ = 0;
    size_t rank_ = 0;
    size_t n_hot_ = 0;
    size_t pred_rank_ = 0;
    bool apply_silu_ = true;
    DynamicSparsityConfig cfg_{};
    std::vector<size_t> perm_;
    std::vector<size_t> inv_perm_;
    std::vector<float> down_perm_;
    std::vector<float> tau_perm_;
    std::vector<float> pred_u_;  // [n_cold, pred_rank_]
    std::vector<float> pred_v_;  // [pred_rank_, in_dim_]
    ColumnSkipSparseUpMatrix up_sparse_;
};

}  // namespace photon_sparsity
