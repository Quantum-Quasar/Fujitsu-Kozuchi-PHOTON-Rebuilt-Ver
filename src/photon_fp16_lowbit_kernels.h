#pragma once

// Round 14 PR 1: Native AVX-512 FP16 Sidecar Suite, 2:4 Wanda Sparse FP16
// (vpexpandw / vpermi2w), and Hybrid 16x 2-Plane Binary FP16 + BitNet TL1
// LUT-9 Kernels for Fujitsu-Kozuchi PHOTON LearnedHierarchy.
//
// 100% header-only C++17, zero external dependencies, guarded with
// __AVX512FP16__ / __AVX512VBMI2__ / __AVX512BW__ / __AVX512F__ and complete
// portable scalar fallbacks.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>
#include <utility>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace photon_fp16 {

// ---------------------------------------------------------------------------
// 64-byte aligned contiguous buffer (C++17 aligned new/delete, zero deps)
// ---------------------------------------------------------------------------
template <typename T>
class AlignedBuffer {
public:
    AlignedBuffer() = default;
    explicit AlignedBuffer(size_t count, T init = T{}) { assign(count, init); }
    ~AlignedBuffer() { release(); }

    AlignedBuffer(const AlignedBuffer & other) {
        if (other.size_ > 0) {
            allocate(other.size_);
            std::memcpy(data_, other.data_, other.size_ * sizeof(T));
        }
    }

    AlignedBuffer & operator=(const AlignedBuffer & other) {
        if (this != &other) {
            release();
            if (other.size_ > 0) {
                allocate(other.size_);
                std::memcpy(data_, other.data_, other.size_ * sizeof(T));
            }
        }
        return *this;
    }

    AlignedBuffer(AlignedBuffer && other) noexcept
        : data_(other.data_), size_(other.size_) {
        other.data_ = nullptr;
        other.size_ = 0;
    }

    AlignedBuffer & operator=(AlignedBuffer && other) noexcept {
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
        if (count == size_) return;
        release();
        if (count > 0) {
            allocate(count);
        }
    }

    void assign(size_t count, T init = T{}) {
        resize(count);
        if (count > 0) {
            std::fill(data_, data_ + size_, init);
        }
    }

    void clear() { release(); }
    T * data() noexcept { return data_; }
    const T * data() const noexcept { return data_; }
    size_t size() const noexcept { return size_; }
    bool empty() const noexcept { return size_ == 0; }
    T & operator[](size_t i) noexcept { return data_[i]; }
    const T & operator[](size_t i) const noexcept { return data_[i]; }

private:
    void allocate(size_t count) {
        const size_t bytes = ((count * sizeof(T) + 63u) / 64u) * 64u;
        data_ = static_cast<T *>(::operator new(bytes, std::align_val_t{64}));
        size_ = count;
    }

    void release() noexcept {
        if (data_ != nullptr) {
            ::operator delete(data_, std::align_val_t{64});
            data_ = nullptr;
            size_ = 0;
        }
    }

    T * data_ = nullptr;
    size_t size_ = 0;
};

// ---------------------------------------------------------------------------
// IEEE 754 binary16 <-> float32 conversion helpers (portable + SIMD)
// ---------------------------------------------------------------------------
inline uint16_t f32_to_f16_bits(float value) {
#if defined(__F16C__)
    return static_cast<uint16_t>(_cvtss_sh(value, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
#else
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x007FFFFFu;

    if (exp <= 0) {
        if (exp < -10) {
            return static_cast<uint16_t>(sign);
        }
        mant |= 0x00800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - exp);
        const uint32_t half_lsb = 1u << (shift - 1);
        const uint32_t rounded = mant + half_lsb - 1u + ((mant >> shift) & 1u);
        return static_cast<uint16_t>(sign | (rounded >> shift));
    }
    if (exp >= 31) {
        if (exp == 128 + 15 && mant != 0) {
            return static_cast<uint16_t>(sign | 0x7E00u | (mant >> 13));
        }
        return static_cast<uint16_t>(sign | 0x7BFFu);  // clamp to max finite FP16
    }
    const uint32_t rounded = mant + 0x00000FFFu + ((mant >> 13) & 1u);
    if (rounded & 0x00800000u) {
        ++exp;
        if (exp >= 31) {
            return static_cast<uint16_t>(sign | 0x7BFFu);
        }
        return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10));
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (rounded >> 13));
#endif
}

inline float f16_bits_to_f32(uint16_t h) {
#if defined(__F16C__)
    return _cvtsh_ss(h);
#else
    const uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            exp = 127 - 14;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            out = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float res = 0.0f;
    std::memcpy(&res, &out, sizeof(res));
    return res;
#endif
}

inline void f32_to_f16_vec(const float * src, uint16_t * dst, int n, int padded_n) {
    int i = 0;
#if defined(__AVX512F__)
    for (; i + 16 <= n; i += 16) {
        __m512 v = _mm512_loadu_ps(src + i);
        __m256i h = _mm512_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst + i), h);
    }
#endif
    for (; i < n; ++i) {
        dst[i] = f32_to_f16_bits(src[i]);
    }
    for (; i < padded_n; ++i) {
        dst[i] = 0;
    }
}

#if defined(__AVX512FP16__)
inline _Float16 bits_to_fp16(uint16_t bits) {
    _Float16 val;
    std::memcpy(&val, &bits, sizeof(val));
    return val;
}

inline float hsum_fp16_to_fp32(__m512h v) {
    __m512i vi = _mm512_castph_si512(v);
    __m256i lo_i = _mm512_castsi512_si256(vi);
    __m256i hi_i = _mm512_extracti64x4_epi64(vi, 1);
    __m512 lo_f = _mm512_cvtph_ps(lo_i);
    __m512 hi_f = _mm512_cvtph_ps(hi_i);
    return _mm512_reduce_add_ps(_mm512_add_ps(lo_f, hi_f));
}

inline __m512h cvt_2x_ps_to_ph(__m512 f0, __m512 f1) {
    __m256i h0 = _mm512_cvtps_ph(f0, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256i h1 = _mm512_cvtps_ph(f1, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512i combined = _mm512_inserti64x4(_mm512_castsi256_si512(h0), h1, 1);
    return _mm512_castsi512_ph(combined);
}
#endif

// ===========================================================================
// 1. Native AVX-512 FP16 Sidecar Suite
// ===========================================================================

// Row-major FP16 matrix padded to 32-element (64-byte) rows for short-wide
// GEMV (chunk_down, converter_down, mtp_down).
struct Fp16RowMatrix {
    int rows = 0;
    int cols = 0;
    int stride = 0;  // multiple of 32
    AlignedBuffer<uint16_t> data;

    void pack(const float * src, int m, int k) {
        rows = m;
        cols = k;
        stride = ((k + 31) / 32) * 32;
        data.assign(static_cast<size_t>(rows) * stride, 0);
        for (int r = 0; r < rows; ++r) {
            f32_to_f16_vec(src + static_cast<size_t>(r) * cols,
                           data.data() + static_cast<size_t>(r) * stride,
                           cols, stride);
        }
    }

    size_t bytes() const noexcept { return data.size() * sizeof(uint16_t); }
    bool empty() const noexcept { return rows == 0 || cols == 0; }
};

// 4-row unrolled AVX-512 FP16 GEMV (32 FP16/ZMM, FP32 horizontal reduction).
inline void fp16_gemv_row_f16x(const Fp16RowMatrix & mat,
                               const uint16_t * x_f16,
                               float * y) {
    const int M = mat.rows;
    const int stride = mat.stride;
    const uint16_t * W = mat.data.data();

#if defined(__AVX512FP16__)
    int r = 0;
    for (; r + 3 < M; r += 4) {
        const uint16_t * w0 = W + static_cast<size_t>(r + 0) * stride;
        const uint16_t * w1 = W + static_cast<size_t>(r + 1) * stride;
        const uint16_t * w2 = W + static_cast<size_t>(r + 2) * stride;
        const uint16_t * w3 = W + static_cast<size_t>(r + 3) * stride;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        for (int k_base = 0; k_base < stride; k_base += 512) {
            const int k_end = std::min(stride, k_base + 512);
            __m512h acc0 = _mm512_setzero_ph();
            __m512h acc1 = _mm512_setzero_ph();
            __m512h acc2 = _mm512_setzero_ph();
            __m512h acc3 = _mm512_setzero_ph();
            for (int k = k_base; k < k_end; k += 32) {
                __m512h xv = _mm512_loadu_ph(x_f16 + k);
                acc0 = _mm512_fmadd_ph(_mm512_load_ph(w0 + k), xv, acc0);
                acc1 = _mm512_fmadd_ph(_mm512_load_ph(w1 + k), xv, acc1);
                acc2 = _mm512_fmadd_ph(_mm512_load_ph(w2 + k), xv, acc2);
                acc3 = _mm512_fmadd_ph(_mm512_load_ph(w3 + k), xv, acc3);
            }
            s0 += hsum_fp16_to_fp32(acc0);
            s1 += hsum_fp16_to_fp32(acc1);
            s2 += hsum_fp16_to_fp32(acc2);
            s3 += hsum_fp16_to_fp32(acc3);
        }
        y[r + 0] = s0;
        y[r + 1] = s1;
        y[r + 2] = s2;
        y[r + 3] = s3;
    }
    for (; r < M; ++r) {
        const uint16_t * wr = W + static_cast<size_t>(r) * stride;
        __m512h acc = _mm512_setzero_ph();
        for (int k = 0; k < stride; k += 32) {
            __m512h xv = _mm512_loadu_ph(x_f16 + k);
            acc = _mm512_fmadd_ph(_mm512_load_ph(wr + k), xv, acc);
        }
        y[r] = hsum_fp16_to_fp32(acc);
    }
#else
    for (int r = 0; r < M; ++r) {
        const uint16_t * wr = W + static_cast<size_t>(r) * stride;
        float sum = 0.0f;
        for (int k = 0; k < mat.cols; ++k) {
            sum += f16_bits_to_f32(wr[k]) * f16_bits_to_f32(x_f16[k]);
        }
        y[r] = sum;
    }
#endif
}

inline void fp16_gemv_row(const Fp16RowMatrix & mat,
                          const float * x,
                          float * y) {
    if (mat.empty()) return;
    thread_local AlignedBuffer<uint16_t> x_buf;
    if (static_cast<int>(x_buf.size()) < mat.stride) {
        x_buf.resize(static_cast<size_t>(mat.stride));
    }
    f32_to_f16_vec(x, x_buf.data(), mat.cols, mat.stride);
    fp16_gemv_row_f16x(mat, x_buf.data(), y);
}

// Column-major FP16 matrix [K, M_padded] for tall-skinny GEMV (chunk_up,
// converter_up, mtp_up) using zero-reduction 4x32-row AXPY.
struct Fp16ColMatrix {
    int rows = 0;
    int cols = 0;
    int m_padded = 0;  // multiple of 32
    AlignedBuffer<uint16_t> data;

    void pack(const float * src_row_major, int m, int k) {
        rows = m;
        cols = k;
        m_padded = ((m + 31) / 32) * 32;
        data.assign(static_cast<size_t>(cols) * m_padded, 0);
        for (int r = 0; r < rows; ++r) {
            const float * row_ptr = src_row_major + static_cast<size_t>(r) * cols;
            for (int c = 0; c < cols; ++c) {
                data[static_cast<size_t>(c) * m_padded + r] = f32_to_f16_bits(row_ptr[c]);
            }
        }
    }

    size_t bytes() const noexcept { return data.size() * sizeof(uint16_t); }
    bool empty() const noexcept { return rows == 0 || cols == 0; }
};

inline void fp16_gemv_col_axpy_rows(const Fp16ColMatrix & mat,
                                    const float * x,
                                    float * y,
                                    int active_rows,
                                    float scale = 1.0f,
                                    bool accumulate = false) {
    if (mat.empty() || active_rows <= 0) return;
    const int M = std::min(active_rows, mat.rows);
    const int K = mat.cols;
    const int Mp = mat.m_padded;
    const uint16_t * W = mat.data.data();

#if defined(__AVX512FP16__)
    thread_local AlignedBuffer<uint16_t> x_buf;
    if (static_cast<int>(x_buf.size()) < K) {
        x_buf.resize(static_cast<size_t>(K));
    }
    f32_to_f16_vec(x, x_buf.data(), K, K);
    const uint16_t * xf = x_buf.data();
    const __m512 vscale = _mm512_set1_ps(scale);

    const auto store_chunk32 = [&](int r, __m512h acc) {
        __m512i vi = _mm512_castph_si512(acc);
        __m512 f0 = _mm512_mul_ps(_mm512_cvtph_ps(_mm512_castsi512_si256(vi)), vscale);
        __m512 f1 = _mm512_mul_ps(_mm512_cvtph_ps(_mm512_extracti64x4_epi64(vi, 1)), vscale);
        if (r + 32 <= M) {
            if (accumulate) {
                f0 = _mm512_add_ps(f0, _mm512_loadu_ps(y + r));
                f1 = _mm512_add_ps(f1, _mm512_loadu_ps(y + r + 16));
            }
            _mm512_storeu_ps(y + r, f0);
            _mm512_storeu_ps(y + r + 16, f1);
        } else {
            alignas(64) float tmp[32];
            _mm512_store_ps(tmp, f0);
            _mm512_store_ps(tmp + 16, f1);
            const int rem = M - r;
            if (accumulate) {
                for (int j = 0; j < rem; ++j) y[r + j] += tmp[j];
            } else {
                for (int j = 0; j < rem; ++j) y[r + j] = tmp[j];
            }
        }
    };

    int r = 0;
    for (; r + 128 <= M; r += 128) {
        __m512h acc0 = _mm512_setzero_ph();
        __m512h acc1 = _mm512_setzero_ph();
        __m512h acc2 = _mm512_setzero_ph();
        __m512h acc3 = _mm512_setzero_ph();
        for (int k = 0; k < K; ++k) {
            const uint16_t * col = W + static_cast<size_t>(k) * Mp + r;
            __m512h xk = _mm512_set1_ph(bits_to_fp16(xf[k]));
            acc0 = _mm512_fmadd_ph(_mm512_load_ph(col + 0), xk, acc0);
            acc1 = _mm512_fmadd_ph(_mm512_load_ph(col + 32), xk, acc1);
            acc2 = _mm512_fmadd_ph(_mm512_load_ph(col + 64), xk, acc2);
            acc3 = _mm512_fmadd_ph(_mm512_load_ph(col + 96), xk, acc3);
        }
        store_chunk32(r + 0, acc0);
        store_chunk32(r + 32, acc1);
        store_chunk32(r + 64, acc2);
        store_chunk32(r + 96, acc3);
    }
    for (; r < M; r += 32) {
        __m512h acc = _mm512_setzero_ph();
        for (int k = 0; k < K; ++k) {
            const uint16_t * col = W + static_cast<size_t>(k) * Mp + r;
            __m512h xk = _mm512_set1_ph(bits_to_fp16(xf[k]));
            acc = _mm512_fmadd_ph(_mm512_load_ph(col), xk, acc);
        }
        store_chunk32(r, acc);
    }
#else
    if (!accumulate) {
        std::fill(y, y + M, 0.0f);
    }
    for (int k = 0; k < K; ++k) {
        const float xk = x[k] * scale;
        const uint16_t * col = W + static_cast<size_t>(k) * Mp;
        for (int r = 0; r < M; ++r) {
            y[r] += f16_bits_to_f32(col[r]) * xk;
        }
    }
#endif
}

inline void fp16_gemv_col_axpy(const Fp16ColMatrix & mat,
                               const float * x,
                               float * y,
                               float scale = 1.0f,
                               bool accumulate = false) {
    fp16_gemv_col_axpy_rows(mat, x, y, mat.rows, scale, accumulate);
}

// Fused RMSNorm + SiLU using degree-4 minimax exp(-|z|) with _mm512_scalef_ph
// and _mm512_rcp_ph (32 FP16 elements/iter on Sapphire Rapids).
inline void fp16_rmsnorm_silu(const float * x,
                              float * y,
                              int n,
                              float scale = 1.0f,
                              float eps = 1.0e-6f) {
    if (n <= 0) return;

    // Pass 1: RMS in FP32 for exact dynamic range.
    float sum_sq = 0.0f;
    int i = 0;
#if defined(__AVX512F__)
    __m512 vacc = _mm512_setzero_ps();
    for (; i + 16 <= n; i += 16) {
        __m512 vx = _mm512_loadu_ps(x + i);
        vacc = _mm512_fmadd_ps(vx, vx, vacc);
    }
    sum_sq = _mm512_reduce_add_ps(vacc);
#endif
    for (; i < n; ++i) {
        sum_sq += x[i] * x[i];
    }
    const float inv_rms = scale / std::max(std::sqrt(sum_sq / static_cast<float>(n)), eps);

    // Pass 2: Fused scale + SiLU.
    int j = 0;
#if defined(__AVX512FP16__)
    const __m512 vinv = _mm512_set1_ps(inv_rms);
    const __m512h vzero = _mm512_setzero_ph();
    const __m512h vone = _mm512_set1_ph(static_cast<_Float16>(1.0f));
    const __m512h vmin_u = _mm512_set1_ph(static_cast<_Float16>(-11.0f));
    const __m512h vlog2e = _mm512_set1_ph(static_cast<_Float16>(1.44269504f));
    const __m512h vln2 = _mm512_set1_ph(static_cast<_Float16>(0.69314718f));
    // Degree-4 minimax polynomial for exp(r) on [-ln(2)/2, ln(2)/2]:
    const __m512h vc1 = _mm512_set1_ph(static_cast<_Float16>(1.0f));
    const __m512h vc2 = _mm512_set1_ph(static_cast<_Float16>(0.5f));
    const __m512h vc3 = _mm512_set1_ph(static_cast<_Float16>(0.16666667f));
    const __m512h vc4 = _mm512_set1_ph(static_cast<_Float16>(0.04166667f));

    for (; j + 32 <= n; j += 32) {
        __m512 f0 = _mm512_mul_ps(_mm512_loadu_ps(x + j), vinv);
        __m512 f1 = _mm512_mul_ps(_mm512_loadu_ps(x + j + 16), vinv);
        __m512h z = cvt_2x_ps_to_ph(f0, f1);

        // u = max(-|z|, -11.0) <= 0  (overflow-free in FP16)
        __m512h neg_abs_z = _mm512_castsi512_ph(
            _mm512_or_si512(_mm512_castph_si512(z), _mm512_set1_epi16(static_cast<short>(0x8000))));
        __m512h u = _mm512_max_ph(neg_abs_z, vmin_u);

        // Range reduction: u = k * ln(2) + r
        __m512h k = _mm512_roundscale_ph(_mm512_mul_ph(u, vlog2e),
                                         _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        __m512h r = _mm512_fnmadd_ph(k, vln2, u);

        // Degree-4 Horner evaluation + 2^k via scalef_ph
        __m512h p = _mm512_fmadd_ph(r, vc4, vc3);
        p = _mm512_fmadd_ph(r, p, vc2);
        p = _mm512_fmadd_ph(r, p, vc1);
        p = _mm512_fmadd_ph(r, p, vone);
        __m512h e = _mm512_scalef_ph(p, k);

        // silu(z) = (z >= 0 ? z : z * e) * rcp(1 + e)
        __mmask32 neg_mask = _mm512_cmp_ph_mask(z, vzero, _CMP_LT_OQ);
        __m512h num = _mm512_mask_mul_ph(z, neg_mask, z, e);
        __m512h inv_denom = _mm512_rcp_ph(_mm512_add_ph(vone, e));
        __m512h out = _mm512_mul_ph(num, inv_denom);

        __m512i out_i = _mm512_castph_si512(out);
        _mm512_storeu_ps(y + j, _mm512_cvtph_ps(_mm512_castsi512_si256(out_i)));
        _mm512_storeu_ps(y + j + 16, _mm512_cvtph_ps(_mm512_extracti64x4_epi64(out_i, 1)));
    }
#endif
    for (; j < n; ++j) {
        const float z = x[j] * inv_rms;
        y[j] = z >= 0.0f ? z / (1.0f + std::exp(-z))
                         : (z * std::exp(z)) / (1.0f + std::exp(z));
    }
}

// Multi-head salience dot products + weighted pooling in AVX-512 FP16.
inline void fp16_salience_pool(const float * flat_rows,
                               const uint16_t * salience_f16,  // nullptr if no salience
                               const float * log_chunk_weights,
                               int count,
                               int width,
                               int heads,
                               int pad,
                               float salience_scale,
                               float * mean_out) {
    const int slice = width / heads;
    std::fill(mean_out, mean_out + width, 0.0f);

    const int width_pad = ((width + 31) / 32) * 32;
    thread_local AlignedBuffer<uint16_t> rows_f16;
    if (salience_f16 != nullptr) {
        const size_t need = static_cast<size_t>(count) * width_pad;
        if (rows_f16.size() < need) {
            rows_f16.resize(need);
        }
        for (int i = 0; i < count; ++i) {
            f32_to_f16_vec(flat_rows + static_cast<size_t>(i) * width,
                           rows_f16.data() + static_cast<size_t>(i) * width_pad,
                           width, width_pad);
        }
    }

    std::vector<float> logits(static_cast<size_t>(count));
    std::vector<float> weights(static_cast<size_t>(count));
    const float inv_sal_scale = 1.0f / salience_scale;

    for (int h = 0; h < heads; ++h) {
        const uint16_t * sal_h = salience_f16 ? (salience_f16 + static_cast<size_t>(h) * width_pad) : nullptr;
        float maximum = -std::numeric_limits<float>::infinity();
        for (int i = 0; i < count; ++i) {
            float dot = 0.0f;
            if (sal_h != nullptr) {
                const uint16_t * row_h = rows_f16.data() + static_cast<size_t>(i) * width_pad;
#if defined(__AVX512FP16__)
                __m512h acc = _mm512_setzero_ph();
                for (int k = 0; k < width_pad; k += 32) {
                    acc = _mm512_fmadd_ph(_mm512_load_ph(sal_h + k), _mm512_load_ph(row_h + k), acc);
                }
                dot = hsum_fp16_to_fp32(acc);
#else
                for (int k = 0; k < width; ++k) {
                    dot += f16_bits_to_f32(sal_h[k]) * f16_bits_to_f32(row_h[k]);
                }
#endif
            }
            const float l = log_chunk_weights[pad + i] + dot * inv_sal_scale;
            logits[static_cast<size_t>(i)] = l;
            if (l > maximum) maximum = l;
        }

        float sum = 0.0f;
        for (int i = 0; i < count; ++i) {
            const float w = std::exp(logits[static_cast<size_t>(i)] - maximum);
            weights[static_cast<size_t>(i)] = w;
            sum += w;
        }
        const float inv_sum = 1.0f / sum;
        for (int i = 0; i < count; ++i) {
            weights[static_cast<size_t>(i)] *= inv_sum;
        }

        const int j_begin = h * slice;
        const int j_end = j_begin + slice;
        for (int i = 0; i < count; ++i) {
            const float wi = weights[static_cast<size_t>(i)];
            const float * row = flat_rows + static_cast<size_t>(i) * width;
            int j = j_begin;
#if defined(__AVX512F__)
            __m512 vw = _mm512_set1_ps(wi);
            for (; j + 16 <= j_end; j += 16) {
                __m512 m = _mm512_loadu_ps(mean_out + j);
                __m512 r = _mm512_loadu_ps(row + j);
                _mm512_storeu_ps(mean_out + j, _mm512_fmadd_ps(r, vw, m));
            }
#endif
            for (; j < j_end; ++j) {
                mean_out[j] += row[j] * wi;
            }
        }
    }
}

// ===========================================================================
// 2. 2:4 Semi-Structured Wanda Sparse FP16 (vpexpandw & vpermi2w)
// ===========================================================================

// Wanda 2:4 pruning helper: for every group of 4 columns, keep the top-2 by
// |W_ij| * ||X_j||_2 (or |W_ij| if act_norms == nullptr), zeroing the other 2.
inline std::vector<float> wanda_prune_2to4(const float * src,
                                           int rows,
                                           int cols,
                                           const float * act_norms = nullptr) {
    std::vector<float> pruned(static_cast<size_t>(rows) * cols, 0.0f);
    for (int r = 0; r < rows; ++r) {
        const float * srow = src + static_cast<size_t>(r) * cols;
        float * drow = pruned.data() + static_cast<size_t>(r) * cols;
        for (int g = 0; g < cols; g += 4) {
            const int g_len = std::min(4, cols - g);
            if (g_len <= 2) {
                for (int c = 0; c < g_len; ++c) drow[g + c] = srow[g + c];
                continue;
            }
            float scores[4] = {-1.0f, -1.0f, -1.0f, -1.0f};
            for (int c = 0; c < g_len; ++c) {
                const float an = act_norms ? act_norms[g + c] : 1.0f;
                scores[c] = std::abs(srow[g + c]) * an;
            }
            int best0 = 0;
            for (int c = 1; c < g_len; ++c) {
                if (scores[c] > scores[best0]) best0 = c;
            }
            int best1 = (best0 == 0) ? 1 : 0;
            for (int c = 0; c < g_len; ++c) {
                if (c != best0 && scores[c] > scores[best1]) best1 = c;
            }
            drow[g + best0] = srow[g + best0];
            drow[g + best1] = srow[g + best1];
        }
    }
    return pruned;
}

// 2:4 Sparse FP16 using AVX-512VBMI2 _mm512_maskz_expandloadu_epi16 +
// _mm512_fmadd_ph. Each 32-element block stores 16 FP16 non-zeros (32 B) +
// 1 uint32_t bitmask (4 B) = 36 B / 32 weights -> 3.556x compression vs FP32.
struct Sparse24ExpandFP16 {
    int rows = 0;
    int cols = 0;
    int k_padded = 0;     // multiple of 32
    int num_blocks = 0;   // k_padded / 32
    AlignedBuffer<uint16_t> values;  // [rows * num_blocks * 16]
    AlignedBuffer<uint32_t> masks;   // [rows * num_blocks]

    void pack_wanda(const float * src, int m, int k, const float * act_norms = nullptr) {
        rows = m;
        cols = k;
        k_padded = ((k + 31) / 32) * 32;
        num_blocks = k_padded / 32;
        values.assign(static_cast<size_t>(rows) * num_blocks * 16, 0);
        masks.assign(static_cast<size_t>(rows) * num_blocks, 0);

        for (int r = 0; r < rows; ++r) {
            const float * srow = src + static_cast<size_t>(r) * cols;
            for (int b = 0; b < num_blocks; ++b) {
                uint32_t mask = 0;
                uint16_t * vdst = values.data() + (static_cast<size_t>(r) * num_blocks + b) * 16;
                int vidx = 0;
                for (int g = 0; g < 8; ++g) {
                    const int base = b * 32 + g * 4;
                    float scores[4] = {-1.0f, -1.0f, -1.0f, -1.0f};
                    float wvals[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    for (int c = 0; c < 4; ++c) {
                        const int col = base + c;
                        if (col < cols) {
                            wvals[c] = srow[col];
                            const float an = act_norms ? act_norms[col] : 1.0f;
                            scores[c] = std::abs(wvals[c]) * an;
                        }
                    }
                    int best0 = 0;
                    for (int c = 1; c < 4; ++c) {
                        if (scores[c] > scores[best0]) best0 = c;
                    }
                    int best1 = (best0 == 0) ? 1 : 0;
                    for (int c = 0; c < 4; ++c) {
                        if (c != best0 && scores[c] > scores[best1]) best1 = c;
                    }
                    if (best0 > best1) std::swap(best0, best1);
                    mask |= (1u << (g * 4 + best0));
                    mask |= (1u << (g * 4 + best1));
                    vdst[vidx++] = f32_to_f16_bits(wvals[best0]);
                    vdst[vidx++] = f32_to_f16_bits(wvals[best1]);
                }
                masks[static_cast<size_t>(r) * num_blocks + b] = mask;
            }
        }
    }

    void gemv(const float * x, float * y) const {
        if (rows == 0 || cols == 0) return;
        thread_local AlignedBuffer<uint16_t> x_buf;
        if (static_cast<int>(x_buf.size()) < k_padded) {
            x_buf.resize(static_cast<size_t>(k_padded));
        }
        f32_to_f16_vec(x, x_buf.data(), cols, k_padded);
        const uint16_t * xf = x_buf.data();

#if defined(__AVX512FP16__) && defined(__AVX512VBMI2__)
        int r = 0;
        for (; r + 3 < rows; r += 4) {
            const uint16_t * v0 = values.data() + static_cast<size_t>(r + 0) * num_blocks * 16;
            const uint16_t * v1 = values.data() + static_cast<size_t>(r + 1) * num_blocks * 16;
            const uint16_t * v2 = values.data() + static_cast<size_t>(r + 2) * num_blocks * 16;
            const uint16_t * v3 = values.data() + static_cast<size_t>(r + 3) * num_blocks * 16;
            const uint32_t * m0 = masks.data() + static_cast<size_t>(r + 0) * num_blocks;
            const uint32_t * m1 = masks.data() + static_cast<size_t>(r + 1) * num_blocks;
            const uint32_t * m2 = masks.data() + static_cast<size_t>(r + 2) * num_blocks;
            const uint32_t * m3 = masks.data() + static_cast<size_t>(r + 3) * num_blocks;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            for (int b_base = 0; b_base < num_blocks; b_base += 16) {
                const int b_end = std::min(num_blocks, b_base + 16);
                __m512h acc0 = _mm512_setzero_ph();
                __m512h acc1 = _mm512_setzero_ph();
                __m512h acc2 = _mm512_setzero_ph();
                __m512h acc3 = _mm512_setzero_ph();
                for (int b = b_base; b < b_end; ++b) {
                    __m512h xv = _mm512_load_ph(xf + b * 32);
                    __m512h w0 = _mm512_castsi512_ph(_mm512_maskz_expandloadu_epi16(static_cast<__mmask32>(m0[b]), v0 + b * 16));
                    __m512h w1 = _mm512_castsi512_ph(_mm512_maskz_expandloadu_epi16(static_cast<__mmask32>(m1[b]), v1 + b * 16));
                    __m512h w2 = _mm512_castsi512_ph(_mm512_maskz_expandloadu_epi16(static_cast<__mmask32>(m2[b]), v2 + b * 16));
                    __m512h w3 = _mm512_castsi512_ph(_mm512_maskz_expandloadu_epi16(static_cast<__mmask32>(m3[b]), v3 + b * 16));
                    acc0 = _mm512_fmadd_ph(w0, xv, acc0);
                    acc1 = _mm512_fmadd_ph(w1, xv, acc1);
                    acc2 = _mm512_fmadd_ph(w2, xv, acc2);
                    acc3 = _mm512_fmadd_ph(w3, xv, acc3);
                }
                s0 += hsum_fp16_to_fp32(acc0);
                s1 += hsum_fp16_to_fp32(acc1);
                s2 += hsum_fp16_to_fp32(acc2);
                s3 += hsum_fp16_to_fp32(acc3);
            }
            y[r + 0] = s0;
            y[r + 1] = s1;
            y[r + 2] = s2;
            y[r + 3] = s3;
        }
        for (; r < rows; ++r) {
            const uint16_t * vr = values.data() + static_cast<size_t>(r) * num_blocks * 16;
            const uint32_t * mr = masks.data() + static_cast<size_t>(r) * num_blocks;
            __m512h acc = _mm512_setzero_ph();
            for (int b = 0; b < num_blocks; ++b) {
                __m512h xv = _mm512_load_ph(xf + b * 32);
                __m512h wr = _mm512_castsi512_ph(_mm512_maskz_expandloadu_epi16(static_cast<__mmask32>(mr[b]), vr + b * 16));
                acc = _mm512_fmadd_ph(wr, xv, acc);
            }
            y[r] = hsum_fp16_to_fp32(acc);
        }
#else
        for (int r = 0; r < rows; ++r) {
            float sum = 0.0f;
            for (int b = 0; b < num_blocks; ++b) {
                uint32_t mask = masks[static_cast<size_t>(r) * num_blocks + b];
                const uint16_t * vp = values.data() + (static_cast<size_t>(r) * num_blocks + b) * 16;
                int vidx = 0;
                for (int bit = 0; bit < 32; ++bit) {
                    if (mask & (1u << bit)) {
                        const int col = b * 32 + bit;
                        if (col < cols) {
                            sum += f16_bits_to_f32(vp[vidx]) * f16_bits_to_f32(xf[col]);
                        }
                        ++vidx;
                    }
                }
            }
            y[r] = sum;
        }
#endif
    }

    size_t bytes() const noexcept {
        return values.size() * sizeof(uint16_t) + masks.size() * sizeof(uint32_t);
    }
    double compression_vs_fp32() const noexcept {
        const size_t b = bytes();
        if (b == 0) return 0.0;
        return static_cast<double>(static_cast<size_t>(rows) * cols * sizeof(float)) / static_cast<double>(b);
    }
    bool empty() const noexcept { return rows == 0 || cols == 0; }
};

// 2:4 Sparse FP16 using AVX-512BW _mm512_permutex2var_epi16 (half-FMA):
// Each 64-element block stores 32 FP16 non-zeros (64 B) + 1 uint64_t bitmask
// (8 B) = 72 B / 64 weights -> 3.556x compression vs FP32.
struct Sparse24PermFP16 {
    int rows = 0;
    int cols = 0;
    int k_padded = 0;     // multiple of 64
    int num_blocks = 0;   // k_padded / 64
    AlignedBuffer<uint16_t> values;  // [rows * num_blocks * 32]
    AlignedBuffer<uint64_t> masks;   // [rows * num_blocks]

    void pack_wanda(const float * src, int m, int k, const float * act_norms = nullptr) {
        rows = m;
        cols = k;
        k_padded = ((k + 63) / 64) * 64;
        num_blocks = k_padded / 64;
        values.assign(static_cast<size_t>(rows) * num_blocks * 32, 0);
        masks.assign(static_cast<size_t>(rows) * num_blocks, 0);

        for (int r = 0; r < rows; ++r) {
            const float * srow = src + static_cast<size_t>(r) * cols;
            for (int b = 0; b < num_blocks; ++b) {
                uint64_t mask = 0;
                uint16_t * vdst = values.data() + (static_cast<size_t>(r) * num_blocks + b) * 32;
                int vidx = 0;
                for (int g = 0; g < 16; ++g) {
                    const int base = b * 64 + g * 4;
                    float scores[4] = {-1.0f, -1.0f, -1.0f, -1.0f};
                    float wvals[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    for (int c = 0; c < 4; ++c) {
                        const int col = base + c;
                        if (col < cols) {
                            wvals[c] = srow[col];
                            const float an = act_norms ? act_norms[col] : 1.0f;
                            scores[c] = std::abs(wvals[c]) * an;
                        }
                    }
                    int best0 = 0;
                    for (int c = 1; c < 4; ++c) {
                        if (scores[c] > scores[best0]) best0 = c;
                    }
                    int best1 = (best0 == 0) ? 1 : 0;
                    for (int c = 0; c < 4; ++c) {
                        if (c != best0 && scores[c] > scores[best1]) best1 = c;
                    }
                    if (best0 > best1) std::swap(best0, best1);
                    mask |= (1ULL << (g * 4 + best0));
                    mask |= (1ULL << (g * 4 + best1));
                    vdst[vidx++] = f32_to_f16_bits(wvals[best0]);
                    vdst[vidx++] = f32_to_f16_bits(wvals[best1]);
                }
                masks[static_cast<size_t>(r) * num_blocks + b] = mask;
            }
        }
    }

    void gemv(const float * x, float * y) const {
        if (rows == 0 || cols == 0) return;
        thread_local AlignedBuffer<uint16_t> x_buf;
        if (static_cast<int>(x_buf.size()) < k_padded) {
            x_buf.resize(static_cast<size_t>(k_padded));
        }
        f32_to_f16_vec(x, x_buf.data(), cols, k_padded);
        const uint16_t * xf = x_buf.data();

#if defined(__AVX512FP16__) && defined(__AVX512VBMI2__) && defined(__AVX512BW__)
        alignas(64) static constexpr uint16_t kIdxLo[32] = {
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
            16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31
        };
        alignas(64) static constexpr uint16_t kIdxHi[32] = {
            32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47,
            48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63
        };
        const __m512i idx_lo = _mm512_load_si512(kIdxLo);
        const __m512i idx_hi = _mm512_load_si512(kIdxHi);

        const auto gather_x = [&](uint64_t mask, __m512i x_lo, __m512i x_hi) -> __m512h {
            const __mmask32 m_lo = static_cast<__mmask32>(mask & 0xFFFFFFFFULL);
            const __mmask32 m_hi = static_cast<__mmask32>(mask >> 32);
            __m256i p_lo = _mm512_castsi512_si256(_mm512_maskz_compress_epi16(m_lo, idx_lo));
            __m256i p_hi = _mm512_castsi512_si256(_mm512_maskz_compress_epi16(m_hi, idx_hi));
            __m512i perm = _mm512_inserti64x4(_mm512_castsi256_si512(p_lo), p_hi, 1);
            return _mm512_castsi512_ph(_mm512_permutex2var_epi16(x_lo, perm, x_hi));
        };

        int r = 0;
        for (; r + 3 < rows; r += 4) {
            const uint16_t * v0 = values.data() + static_cast<size_t>(r + 0) * num_blocks * 32;
            const uint16_t * v1 = values.data() + static_cast<size_t>(r + 1) * num_blocks * 32;
            const uint16_t * v2 = values.data() + static_cast<size_t>(r + 2) * num_blocks * 32;
            const uint16_t * v3 = values.data() + static_cast<size_t>(r + 3) * num_blocks * 32;
            const uint64_t * m0 = masks.data() + static_cast<size_t>(r + 0) * num_blocks;
            const uint64_t * m1 = masks.data() + static_cast<size_t>(r + 1) * num_blocks;
            const uint64_t * m2 = masks.data() + static_cast<size_t>(r + 2) * num_blocks;
            const uint64_t * m3 = masks.data() + static_cast<size_t>(r + 3) * num_blocks;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            for (int b_base = 0; b_base < num_blocks; b_base += 8) {
                const int b_end = std::min(num_blocks, b_base + 8);
                __m512h acc0 = _mm512_setzero_ph();
                __m512h acc1 = _mm512_setzero_ph();
                __m512h acc2 = _mm512_setzero_ph();
                __m512h acc3 = _mm512_setzero_ph();
                for (int b = b_base; b < b_end; ++b) {
                    __m512i x_lo = _mm512_load_si512(xf + b * 64);
                    __m512i x_hi = _mm512_load_si512(xf + b * 64 + 32);
                    acc0 = _mm512_fmadd_ph(_mm512_load_ph(v0 + b * 32), gather_x(m0[b], x_lo, x_hi), acc0);
                    acc1 = _mm512_fmadd_ph(_mm512_load_ph(v1 + b * 32), gather_x(m1[b], x_lo, x_hi), acc1);
                    acc2 = _mm512_fmadd_ph(_mm512_load_ph(v2 + b * 32), gather_x(m2[b], x_lo, x_hi), acc2);
                    acc3 = _mm512_fmadd_ph(_mm512_load_ph(v3 + b * 32), gather_x(m3[b], x_lo, x_hi), acc3);
                }
                s0 += hsum_fp16_to_fp32(acc0);
                s1 += hsum_fp16_to_fp32(acc1);
                s2 += hsum_fp16_to_fp32(acc2);
                s3 += hsum_fp16_to_fp32(acc3);
            }
            y[r + 0] = s0;
            y[r + 1] = s1;
            y[r + 2] = s2;
            y[r + 3] = s3;
        }
        for (; r < rows; ++r) {
            const uint16_t * vr = values.data() + static_cast<size_t>(r) * num_blocks * 32;
            const uint64_t * mr = masks.data() + static_cast<size_t>(r) * num_blocks;
            __m512h acc = _mm512_setzero_ph();
            for (int b = 0; b < num_blocks; ++b) {
                __m512i x_lo = _mm512_load_si512(xf + b * 64);
                __m512i x_hi = _mm512_load_si512(xf + b * 64 + 32);
                acc = _mm512_fmadd_ph(_mm512_load_ph(vr + b * 32), gather_x(mr[b], x_lo, x_hi), acc);
            }
            y[r] = hsum_fp16_to_fp32(acc);
        }
#else
        for (int r = 0; r < rows; ++r) {
            float sum = 0.0f;
            for (int b = 0; b < num_blocks; ++b) {
                uint64_t mask = masks[static_cast<size_t>(r) * num_blocks + b];
                const uint16_t * vp = values.data() + (static_cast<size_t>(r) * num_blocks + b) * 32;
                int vidx = 0;
                for (int bit = 0; bit < 64; ++bit) {
                    if (mask & (1ULL << bit)) {
                        const int col = b * 64 + bit;
                        if (col < cols) {
                            sum += f16_bits_to_f32(vp[vidx]) * f16_bits_to_f32(xf[col]);
                        }
                        ++vidx;
                    }
                }
            }
            y[r] = sum;
        }
#endif
    }

    size_t bytes() const noexcept {
        return values.size() * sizeof(uint16_t) + masks.size() * sizeof(uint64_t);
    }
    double compression_vs_fp32() const noexcept {
        const size_t b = bytes();
        if (b == 0) return 0.0;
        return static_cast<double>(static_cast<size_t>(rows) * cols * sizeof(float)) / static_cast<double>(b);
    }
    bool empty() const noexcept { return rows == 0 || cols == 0; }
};

// ===========================================================================
// 3. Hybrid 16x Ultra-Compact Kernels
// ===========================================================================

// Orthogonal block-256 Fast Walsh-Hadamard Transform (H_256 / 16).
// Symmetric & orthogonal: fwht(fwht(x)) == x, <fwht(x), fwht(y)> == <x, y>.
inline void fwht_256_avx512(float * data, int n) {
    const int num_blocks = n / 256;
    constexpr float kInvSqrt256 = 0.0625f;

#if defined(__AVX512F__)
    const __m512 vscale = _mm512_set1_ps(kInvSqrt256);
    for (int b = 0; b < num_blocks; ++b) {
        float * blk = data + static_cast<size_t>(b) * 256;
        __m512 v[16];
        for (int i = 0; i < 16; ++i) {
            __m512 x = _mm512_loadu_ps(blk + i * 16);
            // Stride 1
            __m512 t = _mm512_permute_ps(x, 0xB1);
            x = _mm512_mask_sub_ps(_mm512_add_ps(x, t), 0xAAAA, t, x);
            // Stride 2
            t = _mm512_permute_ps(x, 0x4E);
            x = _mm512_mask_sub_ps(_mm512_add_ps(x, t), 0xCCCC, t, x);
            // Stride 4
            t = _mm512_shuffle_f32x4(x, x, 0xB1);
            x = _mm512_mask_sub_ps(_mm512_add_ps(x, t), 0xF0F0, t, x);
            // Stride 8
            t = _mm512_shuffle_f32x4(x, x, 0x4E);
            x = _mm512_mask_sub_ps(_mm512_add_ps(x, t), 0xFF00, t, x);
            v[i] = x;
        }
        // Strides 16, 32, 64, 128 across the 16 ZMM registers
        for (int stride = 1; stride < 16; stride <<= 1) {
            for (int base = 0; base < 16; base += (stride << 1)) {
                for (int j = 0; j < stride; ++j) {
                    __m512 a = v[base + j];
                    __m512 c = v[base + j + stride];
                    v[base + j] = _mm512_add_ps(a, c);
                    v[base + j + stride] = _mm512_sub_ps(a, c);
                }
            }
        }
        for (int i = 0; i < 16; ++i) {
            _mm512_storeu_ps(blk + i * 16, _mm512_mul_ps(v[i], vscale));
        }
    }
#else
    for (int b = 0; b < num_blocks; ++b) {
        float * blk = data + static_cast<size_t>(b) * 256;
        for (int stride = 1; stride < 256; stride <<= 1) {
            for (int base = 0; base < 256; base += (stride << 1)) {
                for (int j = 0; j < stride; ++j) {
                    const float a = blk[base + j];
                    const float c = blk[base + j + stride];
                    blk[base + j] = a + c;
                    blk[base + j + stride] = a - c;
                }
            }
        }
        for (int i = 0; i < 256; ++i) {
            blk[i] *= kInvSqrt256;
        }
    }
#endif
}

// 2-Plane Residual Binary FP16 Matrix: W ~= a1 * S1 + a2 * S2 (S1, S2 in {-1, +1}).
// 2.0 bits/weight = 16x compression vs FP32.
// GEMV uses zero multiplies in the inner loop: sum_x - 2 * _mm512_mask_add_ph.
struct BinaryResidual2PlaneFP16 {
    int rows = 0;
    int cols = 0;
    int k_padded = 0;    // multiple of 32
    int num_blocks = 0;  // k_padded / 32
    bool use_fwht = false;
    AlignedBuffer<uint32_t> s1_neg_masks;  // [rows * num_blocks], bit=1 iff S1 == -1
    AlignedBuffer<uint32_t> s2_neg_masks;  // [rows * num_blocks], bit=1 iff S2 == -1
    std::vector<float> a1;
    std::vector<float> a2;

    void pack(const float * src, int m, int k, bool enable_fwht = true) {
        rows = m;
        cols = k;
        k_padded = ((k + 31) / 32) * 32;
        num_blocks = k_padded / 32;
        use_fwht = enable_fwht && (k >= 256);
        s1_neg_masks.assign(static_cast<size_t>(rows) * num_blocks, 0);
        s2_neg_masks.assign(static_cast<size_t>(rows) * num_blocks, 0);
        a1.assign(static_cast<size_t>(rows), 0.0f);
        a2.assign(static_cast<size_t>(rows), 0.0f);

        std::vector<float> wrow(static_cast<size_t>(cols));
        std::vector<int8_t> s1(static_cast<size_t>(cols));
        std::vector<int8_t> s2(static_cast<size_t>(cols));

        for (int r = 0; r < rows; ++r) {
            std::memcpy(wrow.data(), src + static_cast<size_t>(r) * cols,
                        static_cast<size_t>(cols) * sizeof(float));
            if (use_fwht) {
                fwht_256_avx512(wrow.data(), cols);
            }

            // Plane 1: S1 = sign(w), alpha1 = mean(|w|)
            double sum_abs1 = 0.0;
            for (int c = 0; c < cols; ++c) {
                s1[static_cast<size_t>(c)] = (wrow[static_cast<size_t>(c)] >= 0.0f) ? 1 : -1;
                sum_abs1 += std::abs(wrow[static_cast<size_t>(c)]);
            }
            double alpha1 = sum_abs1 / static_cast<double>(cols);

            // Plane 2: S2 = sign(w - alpha1 * S1), alpha2 = mean(|res|)
            double sum_abs2 = 0.0;
            for (int c = 0; c < cols; ++c) {
                const double res = static_cast<double>(wrow[static_cast<size_t>(c)]) -
                                   alpha1 * static_cast<double>(s1[static_cast<size_t>(c)]);
                s2[static_cast<size_t>(c)] = (res >= 0.0) ? 1 : -1;
                sum_abs2 += std::abs(res);
            }
            double alpha2 = sum_abs2 / static_cast<double>(cols);

            // Exact 2x2 least-squares refinement of (alpha1, alpha2) for fixed (S1, S2).
            double d12 = 0.0, b1 = 0.0, b2 = 0.0;
            for (int c = 0; c < cols; ++c) {
                const double sv1 = static_cast<double>(s1[static_cast<size_t>(c)]);
                const double sv2 = static_cast<double>(s2[static_cast<size_t>(c)]);
                const double wv = static_cast<double>(wrow[static_cast<size_t>(c)]);
                d12 += sv1 * sv2;
                b1 += wv * sv1;
                b2 += wv * sv2;
            }
            const double d = static_cast<double>(cols);
            const double det = d * d - d12 * d12;
            if (det > 1.0e-6) {
                alpha1 = (d * b1 - d12 * b2) / det;
                alpha2 = (d * b2 - d12 * b1) / det;
            }

            a1[static_cast<size_t>(r)] = static_cast<float>(alpha1);
            a2[static_cast<size_t>(r)] = static_cast<float>(alpha2);

            for (int b = 0; b < num_blocks; ++b) {
                uint32_t m1 = 0;
                uint32_t m2 = 0;
                for (int bit = 0; bit < 32; ++bit) {
                    const int col = b * 32 + bit;
                    if (col < cols) {
                        if (s1[static_cast<size_t>(col)] < 0) m1 |= (1u << bit);
                        if (s2[static_cast<size_t>(col)] < 0) m2 |= (1u << bit);
                    }
                }
                s1_neg_masks[static_cast<size_t>(r) * num_blocks + b] = m1;
                s2_neg_masks[static_cast<size_t>(r) * num_blocks + b] = m2;
            }
        }
    }

    void gemv(const float * x, float * y) const {
        if (rows == 0 || cols == 0) return;
        thread_local std::vector<float> x_rot;
        const float * x_src = x;
        if (use_fwht) {
            x_rot.assign(x, x + cols);
            fwht_256_avx512(x_rot.data(), cols);
            x_src = x_rot.data();
        }

        thread_local AlignedBuffer<uint16_t> x_buf;
        if (static_cast<int>(x_buf.size()) < k_padded) {
            x_buf.resize(static_cast<size_t>(k_padded));
        }
        f32_to_f16_vec(x_src, x_buf.data(), cols, k_padded);
        const uint16_t * xf = x_buf.data();

        // Compute sum_x in FP32 over the exact FP16-quantized activations so
        // (sum_x - 2 * neg_sum) matches sign-weighted sums cleanly.
        float sum_x = 0.0f;
#if defined(__AVX512FP16__)
        __m512h vsum = _mm512_setzero_ph();
        for (int b = 0; b < num_blocks; ++b) {
            vsum = _mm512_add_ph(vsum, _mm512_load_ph(xf + b * 32));
        }
        sum_x = hsum_fp16_to_fp32(vsum);

        int r = 0;
        for (; r + 3 < rows; r += 4) {
            const uint32_t * m1_0 = s1_neg_masks.data() + static_cast<size_t>(r + 0) * num_blocks;
            const uint32_t * m2_0 = s2_neg_masks.data() + static_cast<size_t>(r + 0) * num_blocks;
            const uint32_t * m1_1 = s1_neg_masks.data() + static_cast<size_t>(r + 1) * num_blocks;
            const uint32_t * m2_1 = s2_neg_masks.data() + static_cast<size_t>(r + 1) * num_blocks;
            const uint32_t * m1_2 = s1_neg_masks.data() + static_cast<size_t>(r + 2) * num_blocks;
            const uint32_t * m2_2 = s2_neg_masks.data() + static_cast<size_t>(r + 2) * num_blocks;
            const uint32_t * m1_3 = s1_neg_masks.data() + static_cast<size_t>(r + 3) * num_blocks;
            const uint32_t * m2_3 = s2_neg_masks.data() + static_cast<size_t>(r + 3) * num_blocks;

            __m512h n1_0 = _mm512_setzero_ph(), n2_0 = _mm512_setzero_ph();
            __m512h n1_1 = _mm512_setzero_ph(), n2_1 = _mm512_setzero_ph();
            __m512h n1_2 = _mm512_setzero_ph(), n2_2 = _mm512_setzero_ph();
            __m512h n1_3 = _mm512_setzero_ph(), n2_3 = _mm512_setzero_ph();

            for (int b = 0; b < num_blocks; ++b) {
                __m512h xv = _mm512_load_ph(xf + b * 32);
                n1_0 = _mm512_mask_add_ph(n1_0, static_cast<__mmask32>(m1_0[b]), n1_0, xv);
                n2_0 = _mm512_mask_add_ph(n2_0, static_cast<__mmask32>(m2_0[b]), n2_0, xv);
                n1_1 = _mm512_mask_add_ph(n1_1, static_cast<__mmask32>(m1_1[b]), n1_1, xv);
                n2_1 = _mm512_mask_add_ph(n2_1, static_cast<__mmask32>(m2_1[b]), n2_1, xv);
                n1_2 = _mm512_mask_add_ph(n1_2, static_cast<__mmask32>(m1_2[b]), n1_2, xv);
                n2_2 = _mm512_mask_add_ph(n2_2, static_cast<__mmask32>(m2_2[b]), n2_2, xv);
                n1_3 = _mm512_mask_add_ph(n1_3, static_cast<__mmask32>(m1_3[b]), n1_3, xv);
                n2_3 = _mm512_mask_add_ph(n2_3, static_cast<__mmask32>(m2_3[b]), n2_3, xv);
            }
            y[r + 0] = a1[r + 0] * (sum_x - 2.0f * hsum_fp16_to_fp32(n1_0)) +
                       a2[r + 0] * (sum_x - 2.0f * hsum_fp16_to_fp32(n2_0));
            y[r + 1] = a1[r + 1] * (sum_x - 2.0f * hsum_fp16_to_fp32(n1_1)) +
                       a2[r + 1] * (sum_x - 2.0f * hsum_fp16_to_fp32(n2_1));
            y[r + 2] = a1[r + 2] * (sum_x - 2.0f * hsum_fp16_to_fp32(n1_2)) +
                       a2[r + 2] * (sum_x - 2.0f * hsum_fp16_to_fp32(n2_2));
            y[r + 3] = a1[r + 3] * (sum_x - 2.0f * hsum_fp16_to_fp32(n1_3)) +
                       a2[r + 3] * (sum_x - 2.0f * hsum_fp16_to_fp32(n2_3));
        }
        for (; r < rows; ++r) {
            const uint32_t * m1 = s1_neg_masks.data() + static_cast<size_t>(r) * num_blocks;
            const uint32_t * m2 = s2_neg_masks.data() + static_cast<size_t>(r) * num_blocks;
            __m512h n1 = _mm512_setzero_ph();
            __m512h n2 = _mm512_setzero_ph();
            for (int b = 0; b < num_blocks; ++b) {
                __m512h xv = _mm512_load_ph(xf + b * 32);
                n1 = _mm512_mask_add_ph(n1, static_cast<__mmask32>(m1[b]), n1, xv);
                n2 = _mm512_mask_add_ph(n2, static_cast<__mmask32>(m2[b]), n2, xv);
            }
            y[r] = a1[r] * (sum_x - 2.0f * hsum_fp16_to_fp32(n1)) +
                   a2[r] * (sum_x - 2.0f * hsum_fp16_to_fp32(n2));
        }
#else
        for (int c = 0; c < cols; ++c) {
            sum_x += f16_bits_to_f32(xf[c]);
        }
        for (int r = 0; r < rows; ++r) {
            float neg1 = 0.0f;
            float neg2 = 0.0f;
            for (int b = 0; b < num_blocks; ++b) {
                const uint32_t m1 = s1_neg_masks[static_cast<size_t>(r) * num_blocks + b];
                const uint32_t m2 = s2_neg_masks[static_cast<size_t>(r) * num_blocks + b];
                for (int bit = 0; bit < 32; ++bit) {
                    const int col = b * 32 + bit;
                    if (col < cols) {
                        const float xv = f16_bits_to_f32(xf[col]);
                        if (m1 & (1u << bit)) neg1 += xv;
                        if (m2 & (1u << bit)) neg2 += xv;
                    }
                }
            }
            y[r] = a1[r] * (sum_x - 2.0f * neg1) + a2[r] * (sum_x - 2.0f * neg2);
        }
#endif
    }

    size_t payload_bytes() const noexcept {
        return (s1_neg_masks.size() + s2_neg_masks.size()) * sizeof(uint32_t);
    }
    size_t bytes() const noexcept {
        return payload_bytes() + (a1.size() + a2.size()) * sizeof(float);
    }
    double compression_vs_fp32() const noexcept {
        const size_t b = payload_bytes();
        if (b == 0) return 0.0;
        return static_cast<double>(static_cast<size_t>(rows) * cols * sizeof(float)) / static_cast<double>(b);
    }
    bool empty() const noexcept { return rows == 0 || cols == 0; }
};

// BitNet.cpp TL1 2-trit pshufb LUT-9 Matrix (64 rows per ZMM via
// _mm512_broadcast_i32x4 + _mm512_shuffle_epi8).
// Packs 2 trits -> 4-bit code in [0..8], 2 codes (4 trits) per byte = 2.0 bpw
// = 16x compression vs FP32. Ideal for tall-skinny *_up projections.
struct TernaryTL1LUT9Matrix {
    int rows = 0;
    int cols = 0;
    int m_padded = 0;     // multiple of 64
    int num_row_blks = 0; // m_padded / 64
    int k_groups = 0;     // (cols + 3) / 4 (each group = 2 pairs = 4 cols)
    // Layout: [num_row_blks][k_groups][64 bytes]
    // byte = (code_pair0 & 0x0F) | ((code_pair1 & 0x0F) << 4)
    AlignedBuffer<uint8_t> packed;
    std::vector<float> row_scales;

    static inline uint8_t encode_pair(int8_t t0, int8_t t1) {
        return static_cast<uint8_t>((t0 + 1) * 3 + (t1 + 1));  // 0..8
    }

    void pack(const float * src_row_major, int m, int k) {
        rows = m;
        cols = k;
        m_padded = ((m + 63) / 64) * 64;
        num_row_blks = m_padded / 64;
        k_groups = (k + 3) / 4;
        packed.assign(static_cast<size_t>(num_row_blks) * k_groups * 64, 0x44u);  // (0,0) code = 4
        row_scales.assign(static_cast<size_t>(m_padded), 0.0f);

        for (int r = 0; r < rows; ++r) {
            const float * srow = src_row_major + static_cast<size_t>(r) * cols;
            double sum_abs = 0.0;
            for (int c = 0; c < cols; ++c) {
                sum_abs += std::abs(srow[c]);
            }
            const float gamma = static_cast<float>(sum_abs / static_cast<double>(cols));
            row_scales[static_cast<size_t>(r)] = gamma;
            const float inv_gamma = (gamma > 1.0e-12f) ? (1.0f / gamma) : 0.0f;

            const int rb = r / 64;
            const int lane = r % 64;
            const auto quant_trit = [&](int col) -> int8_t {
                if (col >= cols || inv_gamma == 0.0f) return 0;
                const float v = srow[col] * inv_gamma;
                if (v >= 0.5f) return 1;
                if (v <= -0.5f) return -1;
                return 0;
            };

            for (int g = 0; g < k_groups; ++g) {
                const int c0 = g * 4;
                const uint8_t lo = encode_pair(quant_trit(c0 + 0), quant_trit(c0 + 1));
                const uint8_t hi = encode_pair(quant_trit(c0 + 2), quant_trit(c0 + 3));
                packed[(static_cast<size_t>(rb) * k_groups + g) * 64 + lane] =
                    static_cast<uint8_t>(lo | (hi << 4));
            }
        }
    }

    // Extract decoded ternary trit in {-1, 0, +1} for verification/reference.
    int8_t get_trit(int r, int c) const {
        if (r < 0 || r >= rows || c < 0 || c >= cols) return 0;
        const int rb = r / 64;
        const int lane = r % 64;
        const int g = c / 4;
        const uint8_t byte = packed[(static_cast<size_t>(rb) * k_groups + g) * 64 + lane];
        const int pair_in_group = (c % 4) / 2;
        const uint8_t code = (pair_in_group == 0) ? (byte & 0x0Fu) : ((byte >> 4) & 0x0Fu);
        const int t0 = static_cast<int>(code / 3) - 1;
        const int t1 = static_cast<int>(code % 3) - 1;
        return static_cast<int8_t>((c % 2 == 0) ? t0 : t1);
    }

    void gemv_rows(const float * x,
                   float * y,
                   int active_rows,
                   float scale = 1.0f,
                   bool accumulate = false) const {
        if (rows == 0 || cols == 0 || active_rows <= 0) return;
        const int M = std::min(active_rows, rows);
        const int active_blks = (M + 63) / 64;
        const int k_pad4 = k_groups * 4;

        // Quantize activations to int8 in [-63, +63] so qx0 + qx1 fits in
        // signed int8 [-126, +126] without saturation.
        float max_abs = 0.0f;
        for (int c = 0; c < cols; ++c) {
            const float a = std::abs(x[c]);
            if (a > max_abs) max_abs = a;
        }
        if (max_abs == 0.0f) {
            if (!accumulate) std::fill(y, y + M, 0.0f);
            return;
        }
        const float x_scale = max_abs / 63.0f;
        const float inv_x_scale = 63.0f / max_abs;

        thread_local std::vector<int8_t> qx;
        qx.assign(static_cast<size_t>(k_pad4), 0);
        for (int c = 0; c < cols; ++c) {
            const int q = static_cast<int>(std::lrintf(x[c] * inv_x_scale));
            qx[static_cast<size_t>(c)] = static_cast<int8_t>(std::max(-63, std::min(63, q)));
        }

        // Build 16-byte LUT-9 table for each activation pair (qx[2p], qx[2p+1]).
        const int num_pairs = k_groups * 2;
        thread_local AlignedBuffer<int8_t> luts;
        if (static_cast<int>(luts.size()) < num_pairs * 16) {
            luts.resize(static_cast<size_t>(num_pairs) * 16);
        }
        for (int p = 0; p < num_pairs; ++p) {
            const int8_t a = qx[static_cast<size_t>(2 * p)];
            const int8_t b = qx[static_cast<size_t>(2 * p + 1)];
            int8_t * lut = luts.data() + static_cast<size_t>(p) * 16;
            lut[0] = static_cast<int8_t>(-a - b);
            lut[1] = static_cast<int8_t>(-a);
            lut[2] = static_cast<int8_t>(-a + b);
            lut[3] = static_cast<int8_t>(-b);
            lut[4] = 0;
            lut[5] = b;
            lut[6] = static_cast<int8_t>(a - b);
            lut[7] = a;
            lut[8] = static_cast<int8_t>(a + b);
            for (int t = 9; t < 16; ++t) lut[t] = 0;
        }

        const float combined_x_scale = x_scale * scale;

#if defined(__AVX512BW__)
        const __m512i mask_0f = _mm512_set1_epi8(0x0F);
        const __m512 vxscale = _mm512_set1_ps(combined_x_scale);

        for (int rb = 0; rb < active_blks; ++rb) {
            const uint8_t * blk_ptr = packed.data() + static_cast<size_t>(rb) * k_groups * 64;
            __m512i acc32_0 = _mm512_setzero_si512();
            __m512i acc32_1 = _mm512_setzero_si512();
            __m512i acc32_2 = _mm512_setzero_si512();
            __m512i acc32_3 = _mm512_setzero_si512();

            // Flush int16 -> int32 every 64 groups (128 pairs -> max |sum| = 128*126 = 16128 < 32767).
            for (int g_base = 0; g_base < k_groups; g_base += 64) {
                const int g_end = std::min(k_groups, g_base + 64);
                __m512i acc16_lo = _mm512_setzero_si512();  // rows 0..31
                __m512i acc16_hi = _mm512_setzero_si512();  // rows 32..63

                for (int g = g_base; g < g_end; ++g) {
                    __m512i p = _mm512_load_si512(blk_ptr + static_cast<size_t>(g) * 64);
                    __m512i idx0 = _mm512_and_si512(p, mask_0f);
                    __m512i idx1 = _mm512_and_si512(_mm512_srli_epi16(p, 4), mask_0f);

                    __m128i l0_128 = _mm_load_si128(
                        reinterpret_cast<const __m128i *>(luts.data() + static_cast<size_t>(2 * g) * 16));
                    __m128i l1_128 = _mm_load_si128(
                        reinterpret_cast<const __m128i *>(luts.data() + static_cast<size_t>(2 * g + 1) * 16));
                    __m512i lut0 = _mm512_broadcast_i32x4(l0_128);
                    __m512i lut1 = _mm512_broadcast_i32x4(l1_128);

                    __m512i v0 = _mm512_shuffle_epi8(lut0, idx0);
                    __m512i v1 = _mm512_shuffle_epi8(lut1, idx1);

                    __m512i v0_lo = _mm512_cvtepi8_epi16(_mm512_castsi512_si256(v0));
                    __m512i v0_hi = _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64(v0, 1));
                    __m512i v1_lo = _mm512_cvtepi8_epi16(_mm512_castsi512_si256(v1));
                    __m512i v1_hi = _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64(v1, 1));

                    acc16_lo = _mm512_add_epi16(acc16_lo, _mm512_add_epi16(v0_lo, v1_lo));
                    acc16_hi = _mm512_add_epi16(acc16_hi, _mm512_add_epi16(v0_hi, v1_hi));
                }

                acc32_0 = _mm512_add_epi32(acc32_0, _mm512_cvtepi16_epi32(_mm512_castsi512_si256(acc16_lo)));
                acc32_1 = _mm512_add_epi32(acc32_1, _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(acc16_lo, 1)));
                acc32_2 = _mm512_add_epi32(acc32_2, _mm512_cvtepi16_epi32(_mm512_castsi512_si256(acc16_hi)));
                acc32_3 = _mm512_add_epi32(acc32_3, _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(acc16_hi, 1)));
            }

            const int r_base = rb * 64;
            const float * rs = row_scales.data() + r_base;
            __m512 f0 = _mm512_mul_ps(_mm512_cvtepi32_ps(acc32_0), _mm512_mul_ps(_mm512_loadu_ps(rs + 0), vxscale));
            __m512 f1 = _mm512_mul_ps(_mm512_cvtepi32_ps(acc32_1), _mm512_mul_ps(_mm512_loadu_ps(rs + 16), vxscale));
            __m512 f2 = _mm512_mul_ps(_mm512_cvtepi32_ps(acc32_2), _mm512_mul_ps(_mm512_loadu_ps(rs + 32), vxscale));
            __m512 f3 = _mm512_mul_ps(_mm512_cvtepi32_ps(acc32_3), _mm512_mul_ps(_mm512_loadu_ps(rs + 48), vxscale));

            if (r_base + 64 <= M) {
                if (accumulate) {
                    f0 = _mm512_add_ps(f0, _mm512_loadu_ps(y + r_base + 0));
                    f1 = _mm512_add_ps(f1, _mm512_loadu_ps(y + r_base + 16));
                    f2 = _mm512_add_ps(f2, _mm512_loadu_ps(y + r_base + 32));
                    f3 = _mm512_add_ps(f3, _mm512_loadu_ps(y + r_base + 48));
                }
                _mm512_storeu_ps(y + r_base + 0, f0);
                _mm512_storeu_ps(y + r_base + 16, f1);
                _mm512_storeu_ps(y + r_base + 32, f2);
                _mm512_storeu_ps(y + r_base + 48, f3);
            } else {
                alignas(64) float tmp[64];
                _mm512_store_ps(tmp + 0, f0);
                _mm512_store_ps(tmp + 16, f1);
                _mm512_store_ps(tmp + 32, f2);
                _mm512_store_ps(tmp + 48, f3);
                const int rem = M - r_base;
                if (accumulate) {
                    for (int j = 0; j < rem; ++j) y[r_base + j] += tmp[j];
                } else {
                    for (int j = 0; j < rem; ++j) y[r_base + j] = tmp[j];
                }
            }
        }
#else
        for (int rb = 0; rb < active_blks; ++rb) {
            const uint8_t * blk_ptr = packed.data() + static_cast<size_t>(rb) * k_groups * 64;
            int32_t acc[64] = {0};
            for (int g = 0; g < k_groups; ++g) {
                const uint8_t * p = blk_ptr + static_cast<size_t>(g) * 64;
                const int8_t * lut0 = luts.data() + static_cast<size_t>(2 * g) * 16;
                const int8_t * lut1 = luts.data() + static_cast<size_t>(2 * g + 1) * 16;
                for (int lane = 0; lane < 64; ++lane) {
                    const uint8_t b = p[lane];
                    acc[lane] += static_cast<int32_t>(lut0[b & 0x0Fu]) +
                                 static_cast<int32_t>(lut1[(b >> 4) & 0x0Fu]);
                }
            }
            const int r_base = rb * 64;
            const int rem = std::min(64, M - r_base);
            for (int j = 0; j < rem; ++j) {
                const float val = static_cast<float>(acc[j]) * row_scales[static_cast<size_t>(r_base + j)] * combined_x_scale;
                if (accumulate) {
                    y[r_base + j] += val;
                } else {
                    y[r_base + j] = val;
                }
            }
        }
#endif
    }

    void gemv(const float * x, float * y, float scale = 1.0f, bool accumulate = false) const {
        gemv_rows(x, y, rows, scale, accumulate);
    }

    size_t payload_bytes() const noexcept { return packed.size(); }
    size_t bytes() const noexcept {
        return packed.size() + row_scales.size() * sizeof(float);
    }
    double compression_vs_fp32() const noexcept {
        const size_t b = payload_bytes();
        if (b == 0) return 0.0;
        return static_cast<double>(static_cast<size_t>(rows) * cols * sizeof(float)) / static_cast<double>(b);
    }
    bool empty() const noexcept { return rows == 0 || cols == 0; }
};

}  // namespace photon_fp16
