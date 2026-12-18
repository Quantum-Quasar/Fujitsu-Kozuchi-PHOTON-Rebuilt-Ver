#pragma once

// Frontier Retrieval & MIPS Algorithms for PHOTON:
//   1. RaBitQ (Gao & Long, SIGMOD 2024; Extended RaBitQ 2025):
//      Randomized orthogonal rotation (3-round signed FWHT) + 1-bit sign
//      quantization (~30x compression vs FP32) with an exact unbiased
//      inner-product estimator, provable O(1/sqrt(D)) error bound, and
//      4-bit asymmetric bit-plane AVX-512 VPOPCNTDQ / portable scalar scan.
//   2. ScaNN Anisotropic Vector Quantization (Guo et al., ICML 2020):
//      Score-aware anisotropic product quantization weighting parallel
//      quantization error eta_parallel >> eta_orthogonal for MIPS, with
//      exact coordinate-descent assignment, closed-form SPD centroid update,
//      and fast ADC lookup-table scanning.
//
// Pure header-only C++17 with AVX-512 VPOPCNTDQ / AVX2 fast paths and
// portable scalar fallbacks. Zero external dependencies.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif

namespace photon_recall {

// ---------------------------------------------------------------------------
// Portable IEEE-754 binary16 (FP16) conversion helpers (round-to-nearest-even)
// ---------------------------------------------------------------------------
inline uint16_t f32_to_f16(float value) noexcept {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const uint32_t exp = (bits >> 23) & 0xFFu;
    uint32_t mant = bits & 0x007FFFFFu;

    if (exp == 0xFFu) {
        // Inf or NaN
        return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    const int new_exp = static_cast<int>(exp) - 127 + 15;
    if (new_exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7BFFu);  // clamp to max finite fp16
    }
    if (new_exp <= 0) {
        if (new_exp < -10) {
            return static_cast<uint16_t>(sign);
        }
        mant = (mant | 0x00800000u) >> (1 - new_exp);
        // Round to nearest even
        const uint32_t round_bit = 0x00001000u;
        if ((mant & round_bit) && ((mant & (round_bit - 1u)) || (mant & (round_bit << 1)))) {
            mant += round_bit << 1;
        }
        return static_cast<uint16_t>(sign | (mant >> 13));
    }
    // Normalized: round to nearest even at bit 12
    const uint32_t round_bit = 0x00001000u;
    if ((mant & round_bit) && ((mant & (round_bit - 1u)) || (mant & (round_bit << 1)))) {
        mant += round_bit << 1;
        if (mant & 0x00800000u) {
            mant = 0;
            if (new_exp + 1 >= 31) {
                return static_cast<uint16_t>(sign | 0x7BFFu);
            }
            return static_cast<uint16_t>(sign | static_cast<uint32_t>((new_exp + 1) << 10));
        }
    }
    return static_cast<uint16_t>(sign | static_cast<uint32_t>(new_exp << 10) | (mant >> 13));
}

inline float f16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x0400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

// ---------------------------------------------------------------------------
// Portable popcount & FP32 dot product helpers
// ---------------------------------------------------------------------------
inline uint32_t popcnt64(uint64_t x) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    return static_cast<uint32_t>(__builtin_popcountll(x));
#else
    x = x - ((x >> 1) & 0x5555555555555555ULL);
    x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL);
    return static_cast<uint32_t>((((x + (x >> 4)) & 0x0F0F0F0F0F0F0F0FULL) * 0x0101010101010101ULL) >> 56);
#endif
}

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#endif
inline float dot_f32(const float * a, const float * b, size_t n) noexcept {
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
    float sum = _mm512_reduce_add_ps(acc0);
#elif defined(__AVX2__) && defined(__FMA__)
    __m256 acc = _mm256_setzero_ps();
    for (; i + 8 <= n; i += 8) {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc);
    }
    __m128 lo = _mm256_castps256_ps128(acc);
    __m128 hi = _mm256_extractf128_ps(acc, 1);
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
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif

inline size_t next_pow2_min64(size_t d) noexcept {
    size_t p = 64;
    while (p < d) {
        p <<= 1;
    }
    return p;
}

// ---------------------------------------------------------------------------
// Fast Randomized Orthogonal Rotation (3-round Signed Walsh-Hadamard Transform)
// P = H * D_3 * H * D_2 * H * D_1, where H is normalized Hadamard (H^T H = I)
// and D_k = diag(+-1). Strictly orthogonal: P^T P = I, O(D log D) time,
// O(D / 8) bytes memory.
// ---------------------------------------------------------------------------
class RandomizedHadamardRotation {
public:
    static constexpr int kRounds = 3;

    RandomizedHadamardRotation() = default;

    void init(size_t dim, uint64_t seed) {
        dim_ = dim;
        padded_dim_ = next_pow2_min64(dim);
        words_ = padded_dim_ / 64;
        inv_sqrt_pad_ = 1.0f / std::sqrt(static_cast<float>(padded_dim_));
        std::mt19937_64 rng(seed);
        for (int r = 0; r < kRounds; ++r) {
            signs_[r].resize(words_);
            for (size_t w = 0; w < words_; ++w) {
                signs_[r][w] = rng();
            }
        }
    }

    size_t dim() const noexcept { return dim_; }
    size_t padded_dim() const noexcept { return padded_dim_; }
    size_t words() const noexcept { return words_; }

    size_t memory_bytes() const noexcept {
        return static_cast<size_t>(kRounds) * words_ * sizeof(uint64_t);
    }

    // Computes out = P * in (with zero-padding from dim_ to padded_dim_).
    // out must have length padded_dim_.
    void forward(const float * in, float * out) const noexcept {
        for (size_t i = 0; i < dim_; ++i) {
            out[i] = in[i];
        }
        for (size_t i = dim_; i < padded_dim_; ++i) {
            out[i] = 0.0f;
        }
        for (int r = 0; r < kRounds; ++r) {
            apply_signs(out, signs_[r]);
            fwht_inplace(out, padded_dim_, inv_sqrt_pad_);
        }
    }

    // Computes out = P^T * in (in-place or out-of-place, length padded_dim_).
    void inverse(const float * in, float * out) const noexcept {
        if (in != out) {
            std::memcpy(out, in, padded_dim_ * sizeof(float));
        }
        for (int r = kRounds - 1; r >= 0; --r) {
            fwht_inplace(out, padded_dim_, inv_sqrt_pad_);
            apply_signs(out, signs_[r]);
        }
    }

private:
    static void apply_signs(float * v, const std::vector<uint64_t> & mask) noexcept {
        const size_t n_words = mask.size();
        for (size_t w = 0; w < n_words; ++w) {
            uint64_t bits = mask[w];
            float * base = v + w * 64;
            for (size_t b = 0; b < 64; ++b) {
                if ((bits >> b) & 1ULL) {
                    base[b] = -base[b];
                }
            }
        }
    }

    static void fwht_inplace(float * v, size_t n, float scale) noexcept {
        for (size_t len = 1; len < n; len <<= 1) {
            const size_t step = len << 1;
            for (size_t i = 0; i < n; i += step) {
                for (size_t j = 0; j < len; ++j) {
                    const float a = v[i + j];
                    const float b = v[i + j + len];
                    v[i + j] = a + b;
                    v[i + j + len] = a - b;
                }
            }
        }
        for (size_t i = 0; i < n; ++i) {
            v[i] *= scale;
        }
    }

    size_t dim_ = 0;
    size_t padded_dim_ = 0;
    size_t words_ = 0;
    float inv_sqrt_pad_ = 1.0f;
    std::vector<uint64_t> signs_[kRounds];
};

// ---------------------------------------------------------------------------
// 1. RaBitQRecallIndex (Gao & Long, SIGMOD 2024; Extended RaBitQ 2025)
//
// Each D-dimensional vector o_r is centered by optional centroid c, normalized
// to unit vector o = (o_r - c) / ||o_r - c||, rotated via orthogonal P to
// y = P o, and quantized to 1-bit code x_b[i] = (y[i] >= 0 ? 1 : 0),
// representing hypercube vertex x_bar[i] = (2 * x_b[i] - 1) / sqrt(D_pad).
//
// Unbiased inner product estimator:
//   est(<o, q>) = <x_bar, P q> / <x_bar, P o>
//   est(<o_r, q_r>) = (<o_r, c> - ||c||^2) + <q_r, c>
//                     + ||o_r - c|| * ||q_r - c|| * est(<o, q>)
//
// Theoretical probabilistic error bound (Theorem 3.2, SIGMOD 2024):
//   |est(<o_r, q_r>) - <o_r, q_r>|
//     <= ||o_r - c|| * ||q_r - c|| * sqrt((1 - <x_bar, y>^2) / <x_bar, y>^2)
//        * t / sqrt(D_pad - 1)
//   with probability >= 1 - 2 * exp(-t^2 / 2).
//
// Per-vector storage for D = 256 (uncentered):
//   32 B (1-bit code) + 2 B (fp16 f_rescale) + 1 B (u8 err_sin) = 35 B/vec
//   -> 29.26x compression vs 1024 B FP32 (32.0x code-only).
// ---------------------------------------------------------------------------
class RaBitQRecallIndex {
public:
    struct Estimate {
        float score = 0.0f;
        float error_bound = 0.0f;
    };

    struct SearchResult {
        uint32_t id = 0;
        float score = 0.0f;
    };

    struct BoundedSearchStats {
        std::vector<SearchResult> results;
        size_t reranked = 0;
        size_t pruned = 0;
    };

    struct QueryState {
        std::vector<float> z;  // rotated unit query P q (length padded_dim)
        float rq = 0.0f;
        float g_add = 0.0f;
        float sum_z = 0.0f;
        float two_delta = 0.0f;
        float two_vl = 0.0f;
        std::vector<uint64_t> q_planes[4];  // 4-bit asymmetric bit-planes
    };

    RaBitQRecallIndex() = default;

    void init(size_t dim, uint64_t seed = 0x526142697451ULL, bool use_centroid = false) {
        if (dim == 0) {
            throw std::invalid_argument("RaBitQRecallIndex: dim must be > 0");
        }
        dim_ = dim;
        use_centroid_ = use_centroid;
        rotation_.init(dim, seed);
        padded_dim_ = rotation_.padded_dim();
        words_ = rotation_.words();
        sqrt_pad_ = std::sqrt(static_cast<float>(padded_dim_));
        inv_sqrt_pad_ = 1.0f / sqrt_pad_;
        err_dim_factor_ = std::sqrt(static_cast<float>(padded_dim_) / static_cast<float>(padded_dim_ - 1));

        clear();
    }

    void clear() {
        count_ = 0;
        global_rescale_scale_ = 1.0f;
        global_add_scale_ = 1.0f;
        centroid_.assign(use_centroid_ ? dim_ : 0, 0.0f);
        centroid_norm_sq_ = 0.0f;
        codes_.clear();
        f_rescale_fp16_.clear();
        err_sin_u8_.clear();
        f_add_fp16_.clear();
    }

    // Batch-build from contiguous row-major FP32 matrix (n x dim).
    void build(const float * data, size_t n) {
        if (dim_ == 0) {
            throw std::logic_error("RaBitQRecallIndex: call init() before build()");
        }
        clear();
        if (n == 0) {
            return;
        }
        if (use_centroid_) {
            centroid_.assign(dim_, 0.0f);
            for (size_t i = 0; i < n; ++i) {
                const float * row = data + i * dim_;
                for (size_t d = 0; d < dim_; ++d) {
                    centroid_[d] += row[d];
                }
            }
            const float inv_n = 1.0f / static_cast<float>(n);
            centroid_norm_sq_ = 0.0f;
            for (size_t d = 0; d < dim_; ++d) {
                centroid_[d] *= inv_n;
                centroid_norm_sq_ += centroid_[d] * centroid_[d];
            }
        }

        // First pass: encode binary codes and compute exact FP32 factors.
        codes_.assign(n * words_, 0ULL);
        err_sin_u8_.resize(n);
        std::vector<float> tmp_rescale(n, 0.0f);
        std::vector<float> tmp_add(use_centroid_ ? n : 0, 0.0f);
        std::vector<float> residual(dim_);
        std::vector<float> rotated(padded_dim_);

        float max_abs_rescale = 0.0f;
        float max_abs_add = 0.0f;

        for (size_t i = 0; i < n; ++i) {
            const float * row = data + i * dim_;
            float norm_sq = 0.0f;
            if (use_centroid_) {
                float dot_c = 0.0f;
                for (size_t d = 0; d < dim_; ++d) {
                    dot_c += row[d] * centroid_[d];
                    const float r = row[d] - centroid_[d];
                    residual[d] = r;
                    norm_sq += r * r;
                }
                const float f_add = dot_c - centroid_norm_sq_;
                tmp_add[i] = f_add;
                max_abs_add = std::max(max_abs_add, std::abs(f_add));
            } else {
                for (size_t d = 0; d < dim_; ++d) {
                    const float r = row[d];
                    residual[d] = r;
                    norm_sq += r * r;
                }
            }

            const float ro = std::sqrt(norm_sq);
            if (ro <= 1e-12f) {
                tmp_rescale[i] = 0.0f;
                err_sin_u8_[i] = 0;
                continue;
            }
            const float inv_ro = 1.0f / ro;
            for (size_t d = 0; d < dim_; ++d) {
                residual[d] *= inv_ro;
            }
            rotation_.forward(residual.data(), rotated.data());

            uint64_t * dst_code = codes_.data() + i * words_;
            float l1_norm = 0.0f;
            for (size_t w = 0; w < words_; ++w) {
                uint64_t word = 0ULL;
                const float * seg = rotated.data() + w * 64;
                for (size_t b = 0; b < 64; ++b) {
                    const float val = seg[b];
                    if (val >= 0.0f) {
                        word |= (1ULL << b);
                        l1_norm += val;
                    } else {
                        l1_norm -= val;
                    }
                }
                dst_code[w] = word;
            }
            const float ip_xo = std::max(l1_norm * inv_sqrt_pad_, 1e-6f);
            const float f_rescale = ro / (ip_xo * sqrt_pad_);
            tmp_rescale[i] = f_rescale;
            max_abs_rescale = std::max(max_abs_rescale, std::abs(f_rescale));

            const float sin_sq = std::max(0.0f, 1.0f - ip_xo * ip_xo);
            const float sin_val = std::sqrt(sin_sq);
            const int q_sin = static_cast<int>(std::ceil(sin_val * 255.0f));
            err_sin_u8_[i] = static_cast<uint8_t>(std::min(255, std::max(0, q_sin)));
        }

        // Pack per-vector factors into FP16 with global scale for full FP32 range.
        global_rescale_scale_ = (max_abs_rescale > 1e-12f) ? (max_abs_rescale / 16384.0f) : 1.0f;
        const float inv_rescale_scale = 1.0f / global_rescale_scale_;
        f_rescale_fp16_.resize(n);
        for (size_t i = 0; i < n; ++i) {
            f_rescale_fp16_[i] = f32_to_f16(tmp_rescale[i] * inv_rescale_scale);
        }

        if (use_centroid_) {
            global_add_scale_ = (max_abs_add > 1e-12f) ? (max_abs_add / 16384.0f) : 1.0f;
            const float inv_add_scale = 1.0f / global_add_scale_;
            f_add_fp16_.resize(n);
            for (size_t i = 0; i < n; ++i) {
                f_add_fp16_[i] = f32_to_f16(tmp_add[i] * inv_add_scale);
            }
        }
        count_ = n;
    }

    // Streaming insert (used by PHOTON coarse chunk rollover hook).
    size_t add(const float * vec) {
        if (dim_ == 0) {
            throw std::logic_error("RaBitQRecallIndex: call init() before add()");
        }
        const size_t id = count_;
        codes_.resize((count_ + 1) * words_, 0ULL);
        std::vector<float> residual(dim_);
        std::vector<float> rotated(padded_dim_);
        float norm_sq = 0.0f;
        for (size_t d = 0; d < dim_; ++d) {
            const float r = use_centroid_ ? (vec[d] - centroid_[d]) : vec[d];
            residual[d] = r;
            norm_sq += r * r;
        }
        const float ro = std::sqrt(norm_sq);
        float f_rescale = 0.0f;
        uint8_t err_sin = 0;
        if (ro > 1e-12f) {
            const float inv_ro = 1.0f / ro;
            for (size_t d = 0; d < dim_; ++d) {
                residual[d] *= inv_ro;
            }
            rotation_.forward(residual.data(), rotated.data());
            uint64_t * dst = codes_.data() + id * words_;
            float l1_norm = 0.0f;
            for (size_t w = 0; w < words_; ++w) {
                uint64_t word = 0ULL;
                const float * seg = rotated.data() + w * 64;
                for (size_t b = 0; b < 64; ++b) {
                    const float val = seg[b];
                    if (val >= 0.0f) {
                        word |= (1ULL << b);
                        l1_norm += val;
                    } else {
                        l1_norm -= val;
                    }
                }
                dst[w] = word;
            }
            const float ip_xo = std::max(l1_norm * inv_sqrt_pad_, 1e-6f);
            f_rescale = ro / (ip_xo * sqrt_pad_);
            const float sin_val = std::sqrt(std::max(0.0f, 1.0f - ip_xo * ip_xo));
            err_sin = static_cast<uint8_t>(std::min(255, std::max(0, static_cast<int>(std::ceil(sin_val * 255.0f)))));
        }
        // Rescale fp16 table if needed to avoid overflow.
        if (std::abs(f_rescale) > 32768.0f * global_rescale_scale_) {
            const float new_scale = std::abs(f_rescale) / 16384.0f;
            const float ratio = global_rescale_scale_ / new_scale;
            for (uint16_t & h : f_rescale_fp16_) {
                h = f32_to_f16(f16_to_f32(h) * ratio);
            }
            global_rescale_scale_ = new_scale;
        }
        f_rescale_fp16_.push_back(f32_to_f16(f_rescale / global_rescale_scale_));
        err_sin_u8_.push_back(err_sin);
        if (use_centroid_) {
            float dot_c = 0.0f;
            for (size_t d = 0; d < dim_; ++d) {
                dot_c += vec[d] * centroid_[d];
            }
            f_add_fp16_.push_back(f32_to_f16((dot_c - centroid_norm_sq_) / global_add_scale_));
        }
        ++count_;
        return id;
    }

    size_t size() const noexcept { return count_; }
    size_t dim() const noexcept { return dim_; }
    size_t padded_dim() const noexcept { return padded_dim_; }
    size_t words_per_vec() const noexcept { return words_; }

    size_t memory_bytes() const noexcept {
        return codes_.size() * sizeof(uint64_t)
             + f_rescale_fp16_.size() * sizeof(uint16_t)
             + err_sin_u8_.size() * sizeof(uint8_t)
             + f_add_fp16_.size() * sizeof(uint16_t)
             + centroid_.size() * sizeof(float)
             + rotation_.memory_bytes();
    }

    double compression_ratio() const noexcept {
        const size_t mem = memory_bytes();
        if (mem == 0 || count_ == 0) {
            return 0.0;
        }
        return static_cast<double>(count_ * dim_ * sizeof(float)) / static_cast<double>(mem);
    }

    // Prepares rotated query and 4-bit asymmetric bit-planes for fast scanning.
    QueryState prepare_query(const float * query) const {
        QueryState qs;
        qs.z.resize(padded_dim_);
        std::vector<float> q_res(dim_);
        float norm_sq = 0.0f;
        if (use_centroid_) {
            float dot_c = 0.0f;
            for (size_t d = 0; d < dim_; ++d) {
                dot_c += query[d] * centroid_[d];
                const float r = query[d] - centroid_[d];
                q_res[d] = r;
                norm_sq += r * r;
            }
            qs.g_add = dot_c;
        } else {
            qs.g_add = 0.0f;
            for (size_t d = 0; d < dim_; ++d) {
                const float r = query[d];
                q_res[d] = r;
                norm_sq += r * r;
            }
        }
        qs.rq = std::sqrt(norm_sq);
        if (qs.rq <= 1e-12f) {
            std::fill(qs.z.begin(), qs.z.end(), 0.0f);
            for (int b = 0; b < 4; ++b) {
                qs.q_planes[b].assign(words_, 0ULL);
            }
            return qs;
        }
        const float inv_rq = 1.0f / qs.rq;
        for (size_t d = 0; d < dim_; ++d) {
            q_res[d] *= inv_rq;
        }
        rotation_.forward(q_res.data(), qs.z.data());

        float vl = qs.z[0];
        float vu = qs.z[0];
        float sum_z = 0.0f;
        for (size_t i = 0; i < padded_dim_; ++i) {
            const float v = qs.z[i];
            vl = std::min(vl, v);
            vu = std::max(vu, v);
            sum_z += v;
        }
        qs.sum_z = sum_z;
        const float range = vu - vl;
        const float delta = (range > 1e-12f) ? (range / 15.0f) : 1.0f;
        const float inv_delta = (range > 1e-12f) ? (15.0f / range) : 0.0f;
        qs.two_delta = 2.0f * delta;
        qs.two_vl = 2.0f * vl;

        for (int p = 0; p < 4; ++p) {
            qs.q_planes[p].assign(words_, 0ULL);
        }
        for (size_t w = 0; w < words_; ++w) {
            uint64_t p0 = 0, p1 = 0, p2 = 0, p3 = 0;
            const float * seg = qs.z.data() + w * 64;
            for (size_t b = 0; b < 64; ++b) {
                int qv = static_cast<int>(std::lround((seg[b] - vl) * inv_delta));
                qv = std::min(15, std::max(0, qv));
                const uint64_t bit = 1ULL << b;
                if (qv & 1) p0 |= bit;
                if (qv & 2) p1 |= bit;
                if (qv & 4) p2 |= bit;
                if (qv & 8) p3 |= bit;
            }
            qs.q_planes[0][w] = p0;
            qs.q_planes[1][w] = p1;
            qs.q_planes[2][w] = p2;
            qs.q_planes[3][w] = p3;
        }
        return qs;
    }

    // Exact FP32-query unbiased estimator + theoretical error bound for a single id.
    Estimate estimate_single(size_t id, const QueryState & qs, float t = 2.0f) const noexcept {
        const uint64_t * code = codes_.data() + id * words_;
        float dot_xb_z = 0.0f;
        for (size_t w = 0; w < words_; ++w) {
            uint64_t bits = code[w];
            const float * seg = qs.z.data() + w * 64;
            while (bits) {
#if defined(__GNUC__) || defined(__clang__)
                const unsigned b = static_cast<unsigned>(__builtin_ctzll(bits));
#else
                unsigned b = 0;
                while (((bits >> b) & 1ULL) == 0ULL) ++b;
#endif
                dot_xb_z += seg[b];
                bits &= bits - 1ULL;
            }
        }
        const float f_rescale = f16_to_f32(f_rescale_fp16_[id]) * global_rescale_scale_;
        const float f_add = use_centroid_ ? (f16_to_f32(f_add_fp16_[id]) * global_add_scale_) : 0.0f;
        const float score = f_add + qs.g_add + f_rescale * qs.rq * (2.0f * dot_xb_z - qs.sum_z);
        const float sin_theta = static_cast<float>(err_sin_u8_[id]) * (1.0f / 255.0f);
        const float bound = f_rescale * qs.rq * err_dim_factor_ * sin_theta * t;
        return {score, bound};
    }

    Estimate estimate_single(size_t id, const float * query, float t = 2.0f) const {
        const QueryState qs = prepare_query(query);
        return estimate_single(id, qs, t);
    }

    // Fast 4-bit asymmetric bit-plane scan over all N indexed vectors.
    // Uses AVX-512 VPOPCNTDQ (2x256-bit vectors per ZMM when padded_dim == 256)
    // with general AVX-512 and portable scalar fallbacks.
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#endif
    void scan_all_4bit(const QueryState & qs, float * out_scores) const noexcept {
        const size_t n = count_;
        const float rq_scale = qs.rq * global_rescale_scale_;
        const float two_delta = qs.two_delta;
        const float two_vl = qs.two_vl;
        const float sum_z = qs.sum_z;
        const float g_add = qs.g_add;
        const bool has_c = use_centroid_;
        const float add_scale = global_add_scale_;
        const uint64_t * codes = codes_.data();
        const uint16_t * rescales = f_rescale_fp16_.data();
        const uint16_t * adds = has_c ? f_add_fp16_.data() : nullptr;

        const uint64_t * qp0 = qs.q_planes[0].data();
        const uint64_t * qp1 = qs.q_planes[1].data();
        const uint64_t * qp2 = qs.q_planes[2].data();
        const uint64_t * qp3 = qs.q_planes[3].data();

        size_t i = 0;

#if defined(__AVX512F__) && defined(__AVX512VPOPCNTDQ__)
        if (words_ == 4) {
            // Ultra-fast AVX-512 VPOPCNTDQ + F16C path for D in (128, 256]:
            // Processes 8 vectors (4 ZMM loads = 256 bytes) per iteration with
            // hardware FP16->FP32 conversion and vectorized score FMA.
            const __m512i vqp0 = _mm512_broadcast_i64x4(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(qp0)));
            const __m512i vqp1 = _mm512_broadcast_i64x4(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(qp1)));
            const __m512i vqp2 = _mm512_broadcast_i64x4(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(qp2)));
            const __m512i vqp3 = _mm512_broadcast_i64x4(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(qp3)));
            const __m256 v_two_delta = _mm256_set1_ps(two_delta);
            const __m256 v_two_vl = _mm256_set1_ps(two_vl);
            const __m256 v_neg_sum_z = _mm256_set1_ps(-sum_z);
            const __m256 v_rq_scale = _mm256_set1_ps(rq_scale);
            const __m256 v_add_scale = _mm256_set1_ps(add_scale);
            const __m256 v_g_add = _mm256_set1_ps(g_add);

            auto pop4_pair = [&](const uint64_t * ptr, int32_t & d0, int32_t & d1, int32_t & p0, int32_t & p1) {
                const __m512i vx = _mm512_loadu_si512(reinterpret_cast<const void *>(ptr));
                const __m512i c0 = _mm512_popcnt_epi64(_mm512_and_si512(vx, vqp0));
                const __m512i c1 = _mm512_popcnt_epi64(_mm512_and_si512(vx, vqp1));
                const __m512i c2 = _mm512_popcnt_epi64(_mm512_and_si512(vx, vqp2));
                const __m512i c3 = _mm512_popcnt_epi64(_mm512_and_si512(vx, vqp3));
                const __m512i cx = _mm512_popcnt_epi64(vx);

                __m512i acc = _mm512_add_epi64(c0, _mm512_slli_epi64(c1, 1));
                acc = _mm512_add_epi64(acc, _mm512_slli_epi64(c2, 2));
                acc = _mm512_add_epi64(acc, _mm512_slli_epi64(c3, 3));

                // Horizontal sum of each 256-bit half (4 x uint64 -> 1 x int32)
                const __m256i a_lo = _mm512_castsi512_si256(acc);
                const __m256i a_hi = _mm512_extracti64x4_epi64(acc, 1);
                const __m128i a_lo_s = _mm_add_epi64(_mm256_castsi256_si128(a_lo), _mm256_extracti128_si256(a_lo, 1));
                const __m128i a_hi_s = _mm_add_epi64(_mm256_castsi256_si128(a_hi), _mm256_extracti128_si256(a_hi, 1));
                d0 = static_cast<int32_t>(_mm_cvtsi128_si64(a_lo_s) + _mm_extract_epi64(a_lo_s, 1));
                d1 = static_cast<int32_t>(_mm_cvtsi128_si64(a_hi_s) + _mm_extract_epi64(a_hi_s, 1));

                const __m256i x_lo = _mm512_castsi512_si256(cx);
                const __m256i x_hi = _mm512_extracti64x4_epi64(cx, 1);
                const __m128i x_lo_s = _mm_add_epi64(_mm256_castsi256_si128(x_lo), _mm256_extracti128_si256(x_lo, 1));
                const __m128i x_hi_s = _mm_add_epi64(_mm256_castsi256_si128(x_hi), _mm256_extracti128_si256(x_hi, 1));
                p0 = static_cast<int32_t>(_mm_cvtsi128_si64(x_lo_s) + _mm_extract_epi64(x_lo_s, 1));
                p1 = static_cast<int32_t>(_mm_cvtsi128_si64(x_hi_s) + _mm_extract_epi64(x_hi_s, 1));
            };

            alignas(32) int32_t dots[8];
            alignas(32) int32_t pops[8];
            for (; i + 8 <= n; i += 8) {
                pop4_pair(codes + (i + 0) * 4, dots[0], dots[1], pops[0], pops[1]);
                pop4_pair(codes + (i + 2) * 4, dots[2], dots[3], pops[2], pops[3]);
                pop4_pair(codes + (i + 4) * 4, dots[4], dots[5], pops[4], pops[5]);
                pop4_pair(codes + (i + 6) * 4, dots[6], dots[7], pops[6], pops[7]);

                const __m256 v_dots = _mm256_cvtepi32_ps(_mm256_load_si256(reinterpret_cast<const __m256i *>(dots)));
                const __m256 v_pops = _mm256_cvtepi32_ps(_mm256_load_si256(reinterpret_cast<const __m256i *>(pops)));
                const __m256 v_ip = _mm256_fmadd_ps(v_two_delta, v_dots, _mm256_fmadd_ps(v_two_vl, v_pops, v_neg_sum_z));
                const __m256 v_resc = _mm256_mul_ps(
                    _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(rescales + i))),
                    v_rq_scale);
                __m256 v_score = _mm256_mul_ps(v_resc, v_ip);
                if (has_c) {
                    const __m256 v_a = _mm256_fmadd_ps(
                        _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(adds + i))),
                        v_add_scale, v_g_add);
                    v_score = _mm256_add_ps(v_score, v_a);
                }
                _mm256_storeu_ps(out_scores + i, v_score);
            }
        } else if (words_ >= 8 && (words_ % 8) == 0) {
            for (; i < n; ++i) {
                const uint64_t * cptr = codes + i * words_;
                __m512i acc_tot = _mm512_setzero_si512();
                __m512i pop_tot = _mm512_setzero_si512();
                for (size_t w = 0; w < words_; w += 8) {
                    const __m512i vx = _mm512_loadu_si512(reinterpret_cast<const void *>(cptr + w));
                    const __m512i v0 = _mm512_loadu_si512(reinterpret_cast<const void *>(qp0 + w));
                    const __m512i v1 = _mm512_loadu_si512(reinterpret_cast<const void *>(qp1 + w));
                    const __m512i v2 = _mm512_loadu_si512(reinterpret_cast<const void *>(qp2 + w));
                    const __m512i v3 = _mm512_loadu_si512(reinterpret_cast<const void *>(qp3 + w));

                    const __m512i c0 = _mm512_popcnt_epi64(_mm512_and_si512(vx, v0));
                    const __m512i c1 = _mm512_popcnt_epi64(_mm512_and_si512(vx, v1));
                    const __m512i c2 = _mm512_popcnt_epi64(_mm512_and_si512(vx, v2));
                    const __m512i c3 = _mm512_popcnt_epi64(_mm512_and_si512(vx, v3));
                    pop_tot = _mm512_add_epi64(pop_tot, _mm512_popcnt_epi64(vx));

                    __m512i acc = _mm512_add_epi64(c0, _mm512_slli_epi64(c1, 1));
                    acc = _mm512_add_epi64(acc, _mm512_slli_epi64(c2, 2));
                    acc = _mm512_add_epi64(acc, _mm512_slli_epi64(c3, 3));
                    acc_tot = _mm512_add_epi64(acc_tot, acc);
                }
                const uint64_t dot_q = static_cast<uint64_t>(_mm512_reduce_add_epi64(acc_tot));
                const uint64_t pop_x = static_cast<uint64_t>(_mm512_reduce_add_epi64(pop_tot));
                const float r = f16_to_f32(rescales[i]) * rq_scale;
                const float a = has_c ? (f16_to_f32(adds[i]) * add_scale + g_add) : 0.0f;
                out_scores[i] = a + r * (two_delta * static_cast<float>(dot_q) + two_vl * static_cast<float>(pop_x) - sum_z);
            }
        }
#endif

        // Portable scalar loop (handles tail and non-AVX-512 builds)
        for (; i < n; ++i) {
            const uint64_t * cptr = codes + i * words_;
            uint32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0, px = 0;
            for (size_t w = 0; w < words_; ++w) {
                const uint64_t x = cptr[w];
                s0 += popcnt64(x & qp0[w]);
                s1 += popcnt64(x & qp1[w]);
                s2 += popcnt64(x & qp2[w]);
                s3 += popcnt64(x & qp3[w]);
                px += popcnt64(x);
            }
            const uint32_t dot_q = s0 + (s1 << 1) + (s2 << 2) + (s3 << 3);
            const float r = f16_to_f32(rescales[i]) * rq_scale;
            const float a = has_c ? (f16_to_f32(adds[i]) * add_scale + g_add) : 0.0f;
            out_scores[i] = a + r * (two_delta * static_cast<float>(dot_q) + two_vl * static_cast<float>(px) - sum_z);
        }
    }
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif

    // Approximate top-k without raw vectors (e.g., compressed coarse chunk recall).
    std::vector<SearchResult> search_approx(const float * query, size_t k) const {
        if (count_ == 0 || k == 0) {
            return {};
        }
        const size_t kk = std::min(k, count_);
        const QueryState qs = prepare_query(query);
        std::vector<float> scores(count_);
        scan_all_4bit(qs, scores.data());

        std::vector<uint32_t> idx(count_);
        std::iota(idx.begin(), idx.end(), 0u);
        std::nth_element(idx.begin(), idx.begin() + static_cast<std::ptrdiff_t>(kk), idx.end(),
                         [&](uint32_t a, uint32_t b) { return scores[a] > scores[b]; });
        std::sort(idx.begin(), idx.begin() + static_cast<std::ptrdiff_t>(kk),
                  [&](uint32_t a, uint32_t b) { return scores[a] > scores[b]; });

        std::vector<SearchResult> out;
        out.reserve(kk);
        for (size_t i = 0; i < kk; ++i) {
            out.push_back({idx[i], scores[idx[i]]});
        }
        return out;
    }

    // Two-stage search: fast 4-bit asymmetric RaBitQ scan + exact FP32 rerank
    // of top rerank_k candidates.
    std::vector<SearchResult> search_with_rerank(const float * query, size_t k, size_t rerank_k,
                                                 const float * raw_data) const {
        if (count_ == 0 || k == 0) {
            return {};
        }
        const size_t kk = std::min(k, count_);
        const size_t rr = std::min(std::max(kk, rerank_k), count_);
        const QueryState qs = prepare_query(query);
        std::vector<float> scores(count_);
        scan_all_4bit(qs, scores.data());

        std::vector<uint32_t> idx(count_);
        std::iota(idx.begin(), idx.end(), 0u);
        if (rr < count_) {
            std::nth_element(idx.begin(), idx.begin() + static_cast<std::ptrdiff_t>(rr), idx.end(),
                             [&](uint32_t a, uint32_t b) { return scores[a] > scores[b]; });
        }

        std::vector<SearchResult> cand;
        cand.reserve(rr);
        for (size_t i = 0; i < rr; ++i) {
            const uint32_t id = idx[i];
            const float exact = dot_f32(raw_data + static_cast<size_t>(id) * dim_, query, dim_);
            cand.push_back({id, exact});
        }
        std::partial_sort(cand.begin(), cand.begin() + static_cast<std::ptrdiff_t>(kk), cand.end(),
                          [](const SearchResult & a, const SearchResult & b) { return a.score > b.score; });
        cand.resize(kk);
        return cand;
    }

    // Error-bounded candidate pruning search:
    // Uses RaBitQ upper bound (est + t * err_bound) to provably skip FP32
    // reranking for any vector whose upper bound falls below the current k-th
    // largest exact inner product.
    BoundedSearchStats search_error_bounded(const float * query, size_t k, const float * raw_data,
                                            float bound_t = 2.5f) const {
        BoundedSearchStats stats;
        if (count_ == 0 || k == 0) {
            return stats;
        }
        const size_t kk = std::min(k, count_);
        const QueryState qs = prepare_query(query);
        std::vector<float> scores(count_);
        scan_all_4bit(qs, scores.data());

        const float rq_scale = qs.rq * global_rescale_scale_;
        const float err_mult = rq_scale * err_dim_factor_ * (1.0f / 255.0f) * bound_t;

        // Compute upper bounds and sort candidate order by descending estimate.
        std::vector<float> upper_bounds(count_);
        for (size_t i = 0; i < count_; ++i) {
            const float eb = f16_to_f32(f_rescale_fp16_[i]) * err_mult * static_cast<float>(err_sin_u8_[i]);
            upper_bounds[i] = scores[i] + eb;
        }

        // Maintain top-k exact min-heap (smallest score at front).
        std::vector<SearchResult> heap;
        heap.reserve(kk + 1);
        auto min_cmp = [](const SearchResult & a, const SearchResult & b) { return a.score > b.score; };

        // First seed heap by evaluating top-kk estimated candidates.
        std::vector<uint32_t> order(count_);
        std::iota(order.begin(), order.end(), 0u);
        std::nth_element(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(kk), order.end(),
                         [&](uint32_t a, uint32_t b) { return scores[a] > scores[b]; });

        for (size_t idx = 0; idx < kk; ++idx) {
            const uint32_t id = order[idx];
            const float exact = dot_f32(raw_data + static_cast<size_t>(id) * dim_, query, dim_);
            heap.push_back({id, exact});
            ++stats.reranked;
        }
        std::make_heap(heap.begin(), heap.end(), min_cmp);
        float threshold = heap.front().score;

        // Scan remaining candidates: prune whenever upper_bound < threshold.
        for (size_t idx = kk; idx < count_; ++idx) {
            const uint32_t id = order[idx];
            if (upper_bounds[id] < threshold) {
                ++stats.pruned;
                continue;
            }
            const float exact = dot_f32(raw_data + static_cast<size_t>(id) * dim_, query, dim_);
            ++stats.reranked;
            if (exact > threshold) {
                std::pop_heap(heap.begin(), heap.end(), min_cmp);
                heap.back() = {id, exact};
                std::push_heap(heap.begin(), heap.end(), min_cmp);
                threshold = heap.front().score;
            }
        }

        std::sort(heap.begin(), heap.end(),
                  [](const SearchResult & a, const SearchResult & b) { return a.score > b.score; });
        stats.results = std::move(heap);
        return stats;
    }

private:
    size_t dim_ = 0;
    size_t padded_dim_ = 0;
    size_t words_ = 0;
    size_t count_ = 0;
    bool use_centroid_ = false;
    float sqrt_pad_ = 1.0f;
    float inv_sqrt_pad_ = 1.0f;
    float err_dim_factor_ = 1.0f;
    float global_rescale_scale_ = 1.0f;
    float global_add_scale_ = 1.0f;
    float centroid_norm_sq_ = 0.0f;
    std::vector<float> centroid_;
    RandomizedHadamardRotation rotation_;
    std::vector<uint64_t> codes_;
    std::vector<uint16_t> f_rescale_fp16_;
    std::vector<uint8_t> err_sin_u8_;
    std::vector<uint16_t> f_add_fp16_;
};

// ---------------------------------------------------------------------------
// 2. ScaNNAnisotropicPQ (Guo et al., ICML 2020, Google Research)
//
// Score-aware anisotropic loss for MIPS with inner-product threshold T:
//   l(x, x_hat) = eta_parallel * ||r_parallel||^2 + ||r_orthogonal||^2
// where:
//   eta_parallel(T, ||x||) = (D - 1) * (T / ||x||)^2 / (1 - (T / ||x||)^2)
//   (equals 1.0 when T <= 0, recovering standard isotropic L2 PQ).
//
// Trains M subspace codebooks of K centroids via coupled coordinate-descent
// assignment and exact closed-form SPD Cholesky centroid updates, then
// scans with a fast M x K ADC lookup table.
// ---------------------------------------------------------------------------
class ScaNNAnisotropicPQ {
public:
    struct Config {
        size_t dim = 0;
        size_t num_subspaces = 16;   // M (must divide dim)
        size_t num_centroids = 16;   // K (<= 256)
        float anisotropic_threshold = 0.2f;  // T; 0.0f = isotropic PQ
        size_t max_iters = 15;
        uint64_t seed = 0x5363614E4EULL;
    };

    struct SearchResult {
        uint32_t id = 0;
        float score = 0.0f;
    };

    ScaNNAnisotropicPQ() = default;

    // Exact high-dimensional limit of ScaNN Theorem 3.4 / Eq. (3).
    static float compute_eta(float norm, float threshold, size_t dim) noexcept {
        if (threshold <= 0.0f || norm <= 1e-12f || dim <= 1) {
            return 1.0f;
        }
        const float r = std::min(0.95f, threshold / norm);
        const float r2 = r * r;
        const float eta = static_cast<float>(dim - 1) * r2 / (1.0f - r2);
        return std::max(1.0f, eta);
    }

    void train_and_encode(const Config & cfg, const float * data, size_t n) {
        if (cfg.dim == 0 || cfg.num_subspaces == 0 || (cfg.dim % cfg.num_subspaces) != 0) {
            throw std::invalid_argument("ScaNNAnisotropicPQ: dim must be divisible by num_subspaces");
        }
        if (cfg.num_centroids == 0 || cfg.num_centroids > 256) {
            throw std::invalid_argument("ScaNNAnisotropicPQ: num_centroids must be in [1, 256]");
        }
        cfg_ = cfg;
        sub_dim_ = cfg.dim / cfg.num_subspaces;
        count_ = n;
        const size_t M = cfg.num_subspaces;
        const size_t K = cfg.num_centroids;
        const size_t ds = sub_dim_;

        codebooks_.assign(M * K * ds, 0.0f);
        codes_.assign(n * M, 0u);
        if (n == 0) {
            return;
        }

        // Precompute per-vector norms and anisotropic excess penalty alpha_i = (eta_i - 1) / ||x_i||^2.
        std::vector<float> alpha(n, 0.0f);
        std::vector<float> sub_norm_sq(n * M, 0.0f);
        for (size_t i = 0; i < n; ++i) {
            const float * x = data + i * cfg.dim;
            float n2 = 0.0f;
            for (size_t m = 0; m < M; ++m) {
                const float * xm = x + m * ds;
                float sn2 = 0.0f;
                for (size_t d = 0; d < ds; ++d) {
                    sn2 += xm[d] * xm[d];
                }
                sub_norm_sq[i * M + m] = sn2;
                n2 += sn2;
            }
            const float norm = std::sqrt(n2);
            const float eta = compute_eta(norm, cfg.anisotropic_threshold, cfg.dim);
            alpha[i] = (n2 > 1e-12f && eta > 1.0f) ? ((eta - 1.0f) / n2) : 0.0f;
        }

        // Initialize centroids per subspace via deterministic random sampling.
        std::mt19937_64 rng(cfg.seed);
        std::vector<size_t> perm(n);
        std::iota(perm.begin(), perm.end(), 0);
        for (size_t m = 0; m < M; ++m) {
            for (size_t k = 0; k < K; ++k) {
                const size_t pick = (k < n) ? (k + (rng() % (n - k))) : (rng() % n);
                if (k < n) {
                    std::swap(perm[k], perm[pick]);
                }
                const size_t src_idx = perm[k % n];
                const float * src = data + src_idx * cfg.dim + m * ds;
                float * dst = codebook_ptr(m, k);
                std::memcpy(dst, src, ds * sizeof(float));
            }
        }

        // Initial nearest-centroid assignment & parallel residual s_i = <x_i - x_hat_i, x_i>.
        std::vector<float> s_par(n, 0.0f);
        for (size_t i = 0; i < n; ++i) {
            const float * x = data + i * cfg.dim;
            float s_total = 0.0f;
            for (size_t m = 0; m < M; ++m) {
                const float * xm = x + m * ds;
                float best_dist = std::numeric_limits<float>::infinity();
                uint8_t best_k = 0;
                float best_dot_cx = 0.0f;
                for (size_t k = 0; k < K; ++k) {
                    const float * c = codebook_ptr(m, k);
                    float dist = 0.0f;
                    float dot_cx = 0.0f;
                    for (size_t d = 0; d < ds; ++d) {
                        const float diff = xm[d] - c[d];
                        dist += diff * diff;
                        dot_cx += c[d] * xm[d];
                    }
                    if (dist < best_dist) {
                        best_dist = dist;
                        best_k = static_cast<uint8_t>(k);
                        best_dot_cx = dot_cx;
                    }
                }
                codes_[i * M + m] = best_k;
                s_total += sub_norm_sq[i * M + m] - best_dot_cx;
            }
            s_par[i] = s_total;
        }

        const bool is_aniso = (cfg.anisotropic_threshold > 0.0f);
        std::vector<double> A_mat(K * ds * ds);
        std::vector<double> b_vec(K * ds);
        std::vector<size_t> counts(K);

        // Coordinate-descent E-step + exact closed-form SPD M-step.
        for (size_t iter = 0; iter < cfg.max_iters; ++iter) {
            for (size_t m = 0; m < M; ++m) {
                // E-step for subspace m
                for (size_t i = 0; i < n; ++i) {
                    const float * xm = data + i * cfg.dim + m * ds;
                    const uint8_t old_k = codes_[i * M + m];
                    const float * old_c = codebook_ptr(m, old_k);
                    float old_dot = 0.0f;
                    for (size_t d = 0; d < ds; ++d) {
                        old_dot += old_c[d] * xm[d];
                    }
                    const float sn2 = sub_norm_sq[i * M + m];
                    const float s_minus_m = s_par[i] - (sn2 - old_dot);
                    const float ai = alpha[i];

                    float best_loss = std::numeric_limits<float>::infinity();
                    uint8_t best_k = old_k;
                    float best_s_m = sn2 - old_dot;

                    for (size_t k = 0; k < K; ++k) {
                        const float * c = codebook_ptr(m, k);
                        float dist2 = 0.0f;
                        float dot_cx = 0.0f;
                        for (size_t d = 0; d < ds; ++d) {
                            const float diff = xm[d] - c[d];
                            dist2 += diff * diff;
                            dot_cx += c[d] * xm[d];
                        }
                        const float s_m = sn2 - dot_cx;
                        const float s_new = s_minus_m + s_m;
                        const float loss = dist2 + ai * s_new * s_new;
                        if (loss < best_loss) {
                            best_loss = loss;
                            best_k = static_cast<uint8_t>(k);
                            best_s_m = s_m;
                        }
                    }
                    codes_[i * M + m] = best_k;
                    s_par[i] = s_minus_m + best_s_m;
                }

                // M-step for subspace m
                std::fill(counts.begin(), counts.end(), 0u);
                std::fill(b_vec.begin(), b_vec.end(), 0.0);
                if (is_aniso) {
                    std::fill(A_mat.begin(), A_mat.end(), 0.0);
                    for (size_t i = 0; i < n; ++i) {
                        const uint8_t k = codes_[i * M + m];
                        const float * xm = data + i * cfg.dim + m * ds;
                        const float * ck = codebook_ptr(m, k);
                        float old_dot = 0.0f;
                        for (size_t d = 0; d < ds; ++d) {
                            old_dot += ck[d] * xm[d];
                        }
                        const float sn2 = sub_norm_sq[i * M + m];
                        const float s_minus_m = s_par[i] - (sn2 - old_dot);
                        const double ai = static_cast<double>(alpha[i]);
                        const double rhs_scale = 1.0 + ai * static_cast<double>(s_minus_m + sn2);

                        ++counts[k];
                        double * Ak = A_mat.data() + static_cast<size_t>(k) * ds * ds;
                        double * bk = b_vec.data() + static_cast<size_t>(k) * ds;
                        for (size_t r = 0; r < ds; ++r) {
                            const double xr = static_cast<double>(xm[r]);
                            bk[r] += rhs_scale * xr;
                            Ak[r * ds + r] += 1.0;
                            if (ai > 0.0) {
                                const double air = ai * xr;
                                for (size_t c = r; c < ds; ++c) {
                                    Ak[r * ds + c] += air * static_cast<double>(xm[c]);
                                }
                            }
                        }
                    }
                    std::vector<double> sol(ds);
                    for (size_t k = 0; k < K; ++k) {
                        if (counts[k] == 0) {
                            continue;
                        }
                        double * Ak = A_mat.data() + k * ds * ds;
                        // Mirror upper triangle to lower and add tiny ridge for SPD stability.
                        for (size_t r = 0; r < ds; ++r) {
                            Ak[r * ds + r] += 1e-6;
                            for (size_t c = r + 1; c < ds; ++c) {
                                Ak[c * ds + r] = Ak[r * ds + c];
                            }
                        }
                        if (solve_spd_cholesky(Ak, b_vec.data() + k * ds, sol.data(), ds)) {
                            float * dst = codebook_ptr(m, k);
                            for (size_t d = 0; d < ds; ++d) {
                                dst[d] = static_cast<float>(sol[d]);
                            }
                        }
                    }
                    // Refresh s_par after centroid updates in subspace m.
                    for (size_t i = 0; i < n; ++i) {
                        const float * x = data + i * cfg.dim;
                        float s_total = 0.0f;
                        for (size_t sm = 0; sm < M; ++sm) {
                            const float * xm = x + sm * ds;
                            const float * c = codebook_ptr(sm, codes_[i * M + sm]);
                            float dot_cx = 0.0f;
                            for (size_t d = 0; d < ds; ++d) {
                                dot_cx += c[d] * xm[d];
                            }
                            s_total += sub_norm_sq[i * M + sm] - dot_cx;
                        }
                        s_par[i] = s_total;
                    }
                } else {
                    for (size_t i = 0; i < n; ++i) {
                        const uint8_t k = codes_[i * M + m];
                        const float * xm = data + i * cfg.dim + m * ds;
                        ++counts[k];
                        double * bk = b_vec.data() + static_cast<size_t>(k) * ds;
                        for (size_t d = 0; d < ds; ++d) {
                            bk[d] += static_cast<double>(xm[d]);
                        }
                    }
                    for (size_t k = 0; k < K; ++k) {
                        if (counts[k] == 0) {
                            continue;
                        }
                        const double inv_cnt = 1.0 / static_cast<double>(counts[k]);
                        const double * bk = b_vec.data() + k * ds;
                        float * dst = codebook_ptr(m, k);
                        for (size_t d = 0; d < ds; ++d) {
                            dst[d] = static_cast<float>(bk[d] * inv_cnt);
                        }
                    }
                }
            }
        }
    }

    // Fast ADC lookup-table MIPS search over all N encoded vectors.
    std::vector<SearchResult> search(const float * query, size_t k) const {
        if (count_ == 0 || k == 0) {
            return {};
        }
        const size_t kk = std::min(k, count_);
        const size_t M = cfg_.num_subspaces;
        const size_t K = cfg_.num_centroids;
        const size_t ds = sub_dim_;

        // Build M x K inner-product lookup table.
        std::vector<float> lut(M * K);
        for (size_t m = 0; m < M; ++m) {
            const float * qm = query + m * ds;
            float * lut_m = lut.data() + m * K;
            for (size_t c = 0; c < K; ++c) {
                const float * cb = codebook_ptr(m, c);
                float dot = 0.0f;
                for (size_t d = 0; d < ds; ++d) {
                    dot += qm[d] * cb[d];
                }
                lut_m[c] = dot;
            }
        }

        // Accumulate LUT scores with 4-way subspace unrolling.
        std::vector<float> scores(count_);
        const uint8_t * code_ptr = codes_.data();
        for (size_t i = 0; i < count_; ++i) {
            const uint8_t * ci = code_ptr + i * M;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            size_t m = 0;
            for (; m + 4 <= M; m += 4) {
                s0 += lut[(m + 0) * K + ci[m + 0]];
                s1 += lut[(m + 1) * K + ci[m + 1]];
                s2 += lut[(m + 2) * K + ci[m + 2]];
                s3 += lut[(m + 3) * K + ci[m + 3]];
            }
            float total = (s0 + s1) + (s2 + s3);
            for (; m < M; ++m) {
                total += lut[m * K + ci[m]];
            }
            scores[i] = total;
        }

        std::vector<uint32_t> idx(count_);
        std::iota(idx.begin(), idx.end(), 0u);
        std::nth_element(idx.begin(), idx.begin() + static_cast<std::ptrdiff_t>(kk), idx.end(),
                         [&](uint32_t a, uint32_t b) { return scores[a] > scores[b]; });
        std::sort(idx.begin(), idx.begin() + static_cast<std::ptrdiff_t>(kk),
                  [&](uint32_t a, uint32_t b) { return scores[a] > scores[b]; });

        std::vector<SearchResult> out;
        out.reserve(kk);
        for (size_t i = 0; i < kk; ++i) {
            out.push_back({idx[i], scores[idx[i]]});
        }
        return out;
    }

    size_t size() const noexcept { return count_; }
    size_t bits_per_vector() const noexcept {
        size_t bits = 0;
        size_t v = cfg_.num_centroids > 1 ? (cfg_.num_centroids - 1) : 1;
        while (v > 0) {
            ++bits;
            v >>= 1;
        }
        return cfg_.num_subspaces * bits;
    }

private:
    float * codebook_ptr(size_t m, size_t k) noexcept {
        return codebooks_.data() + (m * cfg_.num_centroids + k) * sub_dim_;
    }

    const float * codebook_ptr(size_t m, size_t k) const noexcept {
        return codebooks_.data() + (m * cfg_.num_centroids + k) * sub_dim_;
    }

    // Solves SPD system A x = b in-place using Cholesky factorization (A = L L^T).
    static bool solve_spd_cholesky(double * A, const double * b, double * x, size_t n) noexcept {
        for (size_t i = 0; i < n; ++i) {
            for (size_t j = 0; j <= i; ++j) {
                double sum = A[i * n + j];
                for (size_t k = 0; k < j; ++k) {
                    sum -= A[i * n + k] * A[j * n + k];
                }
                if (i == j) {
                    if (sum <= 1e-15) {
                        return false;
                    }
                    A[i * n + j] = std::sqrt(sum);
                } else {
                    A[i * n + j] = sum / A[j * n + j];
                }
            }
        }
        // Forward substitution: L y = b
        for (size_t i = 0; i < n; ++i) {
            double sum = b[i];
            for (size_t k = 0; k < i; ++k) {
                sum -= A[i * n + k] * x[k];
            }
            x[i] = sum / A[i * n + i];
        }
        // Back substitution: L^T x = y
        for (size_t i = n; i-- > 0;) {
            double sum = x[i];
            for (size_t k = i + 1; k < n; ++k) {
                sum -= A[k * n + i] * x[k];
            }
            x[i] = sum / A[i * n + i];
        }
        return true;
    }

    Config cfg_{};
    size_t sub_dim_ = 0;
    size_t count_ = 0;
    std::vector<float> codebooks_;
    std::vector<uint8_t> codes_;
};

}  // namespace photon_recall
