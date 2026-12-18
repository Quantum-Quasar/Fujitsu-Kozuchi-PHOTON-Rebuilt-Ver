#pragma once

// E8-Lattice (QuIP# E8P) and Lookup-Free Bitshift Trellis (QTIP) 2-bit Vector
// Quantization kernels with Randomized Hadamard Incoherence and AVX-512 / scalar
// fused dequant-dot GEMV.
//
// References:
//  - Conway & Sloane (1982), "Fast Quantizing and Decoding Algorithms for
//    Lattice Quantizers and Codes", IEEE Trans. Info. Theory (O(8) E8 CVP).
//  - Tseng et al. (2024), "QuIP#: Even Better LLM Quantization with Hadamard
//    Incoherence and Lattice Codebooks", ICML 2024 (E8P 2-bit codebook + RHT).
//  - Tseng et al. (2024), "QTIP: Quantization with Trellises and Incoherence
//    Processing", NeurIPS 2024 Spotlight (bitshift trellis + lookup-free decode).
//  - ik_llama.cpp IQ2_KS / IQK multi-row fused dequant-dot GEMV design.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

#if defined(__AVX512F__)
#include <immintrin.h>
#endif

// GCC 12 emits spurious -Wmaybe-uninitialized inside its own avx512fintrin.h
// wrappers (which pass _mm512_undefined_*() to masked builtins with mask -1).
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#endif

namespace photon {
namespace vq {

// ============================================================================
// 1. Exact E8 Nearest-Lattice-Point Quantizer (Conway-Sloane O(8) Algorithm)
// ============================================================================
//
// The E8 lattice is the union of two cosets:
//   E8 = D8 U (D8 + 0.5 * 1)
// where D8 = { z in Z^8 : sum(z_i) is even }.
//
// Given any x in R^8, nearest_d8(x) rounds each coordinate to the nearest
// integer and, if the coordinate sum is odd, flips the single coordinate with
// largest rounding error |x_i - round(x_i)| to its second-nearest integer.
// Comparing ||x - nearest_d8(x)||^2 against ||x - (nearest_d8(x - 0.5) + 0.5)||^2
// yields the exact closest lattice point in E8 in O(8) operations.

inline float nearest_d8_8(const float x[8], float out[8]) noexcept {
    int32_t z[8];
    int32_t sum = 0;
    int worst_idx = 0;
    float worst_abs_err = -1.0f;
    float worst_signed_err = 0.0f;

    for (int i = 0; i < 8; ++i) {
        const float r = std::nearbyint(x[i]);
        const int32_t zi = static_cast<int32_t>(r);
        z[i] = zi;
        sum += zi;
        const float err = x[i] - r;
        const float aerr = std::fabs(err);
        if (aerr > worst_abs_err) {
            worst_abs_err = aerr;
            worst_signed_err = err;
            worst_idx = i;
        }
    }

    if (sum & 1) {
        z[worst_idx] += (worst_signed_err >= 0.0f) ? 1 : -1;
    }

    float dist2 = 0.0f;
    for (int i = 0; i < 8; ++i) {
        out[i] = static_cast<float>(z[i]);
        const float d = x[i] - out[i];
        dist2 += d * d;
    }
    return dist2;
}

inline void e8_quantize_vec(const float x[8], float out[8]) noexcept {
    float p0[8];
    float p1[8];
    float shifted[8];
    for (int i = 0; i < 8; ++i) {
        shifted[i] = x[i] - 0.5f;
    }

    const float d0 = nearest_d8_8(x, p0);
    const float d1 = nearest_d8_8(shifted, p1);
    if (d0 <= d1) {
        for (int i = 0; i < 8; ++i) {
            out[i] = p0[i];
        }
    } else {
        for (int i = 0; i < 8; ++i) {
            out[i] = p1[i] + 0.5f;
        }
    }
}

inline bool is_valid_e8_point(const float q[8], float tol = 1e-5f) noexcept {
    int32_t doubled[8];
    int32_t parity0 = 0;
    int32_t sum_doubled = 0;
    for (int i = 0; i < 8; ++i) {
        const float d = q[i] * 2.0f;
        const float r = std::nearbyint(d);
        if (std::fabs(d - r) > tol) {
            return false;
        }
        doubled[i] = static_cast<int32_t>(r);
        if (i == 0) {
            parity0 = doubled[0] & 1;
        } else if ((doubled[i] & 1) != parity0) {
            return false;  // must be all-integer or all-half-integer
        }
        sum_doubled += doubled[i];
    }
    // sum(q_i) must be an even integer <=> sum(2*q_i) == 0 (mod 4)
    return (sum_doubled & 3) == 0;
}

// ============================================================================
// 2. Randomized Hadamard Incoherence Transform (FWHT + Random Sign Flips)
// ============================================================================
//
// Orthogonal block-diagonal Walsh-Hadamard transform with deterministic
// SplitMix64 sign vectors:
//   RHT(x) = H * diag(s) * x,  where H^T H = I and s_i in {-1, +1}.
//   RHT^{-1}(y) = diag(s) * H * y  (since H is symmetric & orthogonal).
//
// For any dimension n, decomposes n greedily into power-of-2 blocks (for
// power-of-2 n, a single full n-point FWHT; for arbitrary n, every block is
// strictly orthogonal so H^T H = I_n holds exactly for all n >= 1).

inline uint64_t splitmix64(uint64_t & state) noexcept {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

inline std::vector<float> make_rht_signs(int n, uint64_t seed) {
    std::vector<float> signs(static_cast<size_t>(n));
    uint64_t state = seed ^ 0xA5A5A5A55A5A5A5AULL;
    for (int i = 0; i < n; ++i) {
        signs[static_cast<size_t>(i)] = (splitmix64(state) & 1ULL) ? 1.0f : -1.0f;
    }
    return signs;
}

inline void fwht_pow2_inplace(float * data, int len) noexcept {
    if (len <= 1) {
        return;
    }
    for (int stride = 1; stride < len; stride <<= 1) {
        const int step = stride << 1;
#if defined(__AVX512F__)
        if (stride >= 16) {
            for (int base = 0; base < len; base += step) {
                for (int i = 0; i < stride; i += 16) {
                    __m512 a = _mm512_loadu_ps(data + base + i);
                    __m512 b = _mm512_loadu_ps(data + base + stride + i);
                    _mm512_storeu_ps(data + base + i, _mm512_add_ps(a, b));
                    _mm512_storeu_ps(data + base + stride + i, _mm512_sub_ps(a, b));
                }
            }
            continue;
        }
#endif
        for (int base = 0; base < len; base += step) {
            for (int i = 0; i < stride; ++i) {
                const float a = data[base + i];
                const float b = data[base + stride + i];
                data[base + i] = a + b;
                data[base + stride + i] = a - b;
            }
        }
    }
    const float inv_sqrt = 1.0f / std::sqrt(static_cast<float>(len));
#if defined(__AVX512F__)
    if (len >= 16) {
        const __m512 vscale = _mm512_set1_ps(inv_sqrt);
        for (int i = 0; i < len; i += 16) {
            __m512 v = _mm512_loadu_ps(data + i);
            _mm512_storeu_ps(data + i, _mm512_mul_ps(v, vscale));
        }
        return;
    }
#endif
    for (int i = 0; i < len; ++i) {
        data[i] *= inv_sqrt;
    }
}

// Block-orthogonal FWHT for arbitrary n >= 1 (exact single FWHT when n is a power of 2).
inline void fwht_orthogonal_inplace(float * data, int n) noexcept {
    int offset = 0;
    while (offset < n) {
        const int rem = n - offset;
        int blk = 1;
        while ((blk << 1) <= rem) {
            blk <<= 1;
        }
        fwht_pow2_inplace(data + offset, blk);
        offset += blk;
    }
}

// Forward RHT: y = H * diag(signs) * x
inline void rht_forward_inplace(float * data, int n, const float * signs) noexcept {
    for (int i = 0; i < n; ++i) {
        data[i] *= signs[i];
    }
    fwht_orthogonal_inplace(data, n);
}

// Inverse RHT: x = diag(signs) * H * y
inline void rht_inverse_inplace(float * data, int n, const float * signs) noexcept {
    fwht_orthogonal_inplace(data, n);
    for (int i = 0; i < n; ++i) {
        data[i] *= signs[i];
    }
}

// Two-sided Hadamard incoherence transform: W_rot = H_L * W * H_R^T
// where W is row-major [rows x cols], H_L applies rht_forward to columns,
// and H_R applies rht_forward to rows.
inline void hadamard_rotate_matrix(const float * W, int rows, int cols,
                                   const float * signs_L, const float * signs_R,
                                   std::vector<float> & W_rot) {
    W_rot.assign(W, W + static_cast<size_t>(rows) * static_cast<size_t>(cols));
    if (signs_R) {
        for (int r = 0; r < rows; ++r) {
            rht_forward_inplace(W_rot.data() + static_cast<size_t>(r) * static_cast<size_t>(cols),
                                cols, signs_R);
        }
    }
    if (signs_L) {
        std::vector<float> col_buf(static_cast<size_t>(rows));
        for (int c = 0; c < cols; ++c) {
            for (int r = 0; r < rows; ++r) {
                col_buf[static_cast<size_t>(r)] =
                    W_rot[static_cast<size_t>(r) * static_cast<size_t>(cols) + static_cast<size_t>(c)];
            }
            rht_forward_inplace(col_buf.data(), rows, signs_L);
            for (int r = 0; r < rows; ++r) {
                W_rot[static_cast<size_t>(r) * static_cast<size_t>(cols) + static_cast<size_t>(c)] =
                    col_buf[static_cast<size_t>(r)];
            }
        }
    }
}

// ============================================================================
// 3. QuIP# E8P 2-Bit Lattice Codebook Tables (L1-Resident)
// ============================================================================
//
// E8P represents 2^16 = 65,536 points of the shifted E8 lattice (E8 + 0.25*1)
// in 16 bits per 8 weights (exact 2.00 bpw):
//   - bits [0..7]  : abs_idx in [0, 255] -> 8 half-integer magnitudes in {0.5, 1.5, 2.5, 3.5}
//   - bits [8..14] : sign_lo in [0, 127] -> sign flips for coords 0..6
//                    coord 7 sign flip is uniquely fixed by D8+0.5 parity
//   - bit  [15]    : shift_bit in {0, 1} -> 0: -0.25, 1: +0.25
//
// Since (D8 + 0.5) - 0.25 = D8 + 0.25 and (D8 + 0.5) + 0.25 = (D8 + 0.5) + 0.25,
// their union is identically E8 + 0.25*1!

struct alignas(64) E8PCodebookTables {
    alignas(64) float abs_f32[256][8];
    alignas(64) uint8_t abs_parity[256];   // required parity of 8-bit sign mask
    alignas(64) uint8_t parity7[128];      // popcount(sign_lo) & 1

    E8PCodebookTables() {
        for (int s = 0; s < 128; ++s) {
            int p = 0;
            for (int b = 0; b < 7; ++b) {
                p ^= ((s >> b) & 1);
            }
            parity7[s] = static_cast<uint8_t>(p);
        }

        // Enumerate all 8D magnitude patterns from {0.5, 1.5, 2.5} with small L2 norm
        // (spherical shaping for Gaussian / Hadamard-rotated weights).
        struct Pattern {
            uint8_t doubled[8];  // values in {1, 3, 5}
            int norm2_x4;        // sum(doubled[i]^2)
        };
        std::vector<Pattern> cands;
        cands.reserve(512);

        // Norm^2 * 4 = 8: {1^8} (1 pattern)
        {
            Pattern p{{1, 1, 1, 1, 1, 1, 1, 1}, 8};
            cands.push_back(p);
        }
        // Norm^2 * 4 = 16: {3, 1^7} (8 patterns)
        for (int i = 0; i < 8; ++i) {
            Pattern p{{1, 1, 1, 1, 1, 1, 1, 1}, 16};
            p.doubled[i] = 3;
            cands.push_back(p);
        }
        // Norm^2 * 4 = 24: {3^2, 1^6} (28 patterns)
        for (int i = 0; i < 8; ++i) {
            for (int j = i + 1; j < 8; ++j) {
                Pattern p{{1, 1, 1, 1, 1, 1, 1, 1}, 24};
                p.doubled[i] = 3;
                p.doubled[j] = 3;
                cands.push_back(p);
            }
        }
        // Norm^2 * 4 = 32: {5, 1^7} (8 patterns) and {3^3, 1^5} (56 patterns)
        for (int i = 0; i < 8; ++i) {
            Pattern p{{1, 1, 1, 1, 1, 1, 1, 1}, 32};
            p.doubled[i] = 5;
            cands.push_back(p);
        }
        for (int i = 0; i < 8; ++i) {
            for (int j = i + 1; j < 8; ++j) {
                for (int k = j + 1; k < 8; ++k) {
                    Pattern p{{1, 1, 1, 1, 1, 1, 1, 1}, 32};
                    p.doubled[i] = 3;
                    p.doubled[j] = 3;
                    p.doubled[k] = 3;
                    cands.push_back(p);
                }
            }
        }
        // Norm^2 * 4 = 40: {5, 3, 1^6} (56 patterns) and {3^4, 1^4} (70 patterns)
        for (int i = 0; i < 8; ++i) {
            for (int j = 0; j < 8; ++j) {
                if (i == j) continue;
                Pattern p{{1, 1, 1, 1, 1, 1, 1, 1}, 40};
                p.doubled[i] = 5;
                p.doubled[j] = 3;
                cands.push_back(p);
            }
        }
        for (int i = 0; i < 8; ++i) {
            for (int j = i + 1; j < 8; ++j) {
                for (int k = j + 1; k < 8; ++k) {
                    for (int l = k + 1; l < 8; ++l) {
                        Pattern p{{1, 1, 1, 1, 1, 1, 1, 1}, 40};
                        p.doubled[i] = 3;
                        p.doubled[j] = 3;
                        p.doubled[k] = 3;
                        p.doubled[l] = 3;
                        cands.push_back(p);
                    }
                }
            }
        }
        // Remaining 29 patterns from Norm^2 * 4 = 48: {5^2, 1^6} (28 patterns) + 1 from {3^5, 1^3}.
        for (int i = 0; i < 8; ++i) {
            for (int j = i + 1; j < 8; ++j) {
                Pattern p{{1, 1, 1, 1, 1, 1, 1, 1}, 48};
                p.doubled[i] = 5;
                p.doubled[j] = 5;
                cands.push_back(p);
            }
        }
        for (int i = 0; i < 8 && cands.size() < 256; ++i) {
            for (int j = i + 1; j < 8 && cands.size() < 256; ++j) {
                for (int k = j + 1; k < 8 && cands.size() < 256; ++k) {
                    Pattern p{{3, 3, 3, 3, 3, 3, 3, 3}, 48};
                    p.doubled[i] = 1;
                    p.doubled[j] = 1;
                    p.doubled[k] = 1;
                    cands.push_back(p);
                }
            }
        }

        for (int idx = 0; idx < 256; ++idx) {
            int sum_d = 0;
            for (int i = 0; i < 8; ++i) {
                abs_f32[idx][i] = 0.5f * static_cast<float>(cands[static_cast<size_t>(idx)].doubled[i]);
                sum_d += cands[static_cast<size_t>(idx)].doubled[i];
            }
            // sum(s_i * d_i) == 0 (mod 4) <=> parity(neg_count) == ((sum_d >> 1) & 1)
            abs_parity[idx] = static_cast<uint8_t>((sum_d >> 1) & 1);
        }
    }

    inline uint8_t full_sign_mask(uint16_t code) const noexcept {
        const uint8_t abs_idx = static_cast<uint8_t>(code & 0xFFu);
        const uint8_t sign_lo = static_cast<uint8_t>((code >> 8) & 0x7Fu);
        const uint8_t sign_hi = static_cast<uint8_t>(abs_parity[abs_idx] ^ parity7[sign_lo]);
        return static_cast<uint8_t>(sign_lo | (sign_hi << 7));
    }

    inline void decode_block(uint16_t code, float out[8]) const noexcept {
        const uint8_t abs_idx = static_cast<uint8_t>(code & 0xFFu);
        const uint8_t smask = full_sign_mask(code);
        const float shift = (code & 0x8000u) ? 0.25f : -0.25f;
        const float * mag = abs_f32[abs_idx];
        for (int i = 0; i < 8; ++i) {
            const float val = ((smask >> i) & 1u) ? -mag[i] : mag[i];
            out[i] = val + shift;
        }
    }

    // Exact nearest-codeword encoder across all 65,536 E8P lattice points.
    inline uint16_t encode_block(const float v[8], float * out_err2 = nullptr) const noexcept {
        float best_err = std::numeric_limits<float>::infinity();
        uint16_t best_code = 0;

        for (int shift_bit = 0; shift_bit < 2; ++shift_bit) {
            const float shift = shift_bit ? 0.25f : -0.25f;
            float u_abs[8];
            uint8_t base_sign = 0;
            int base_parity = 0;
            for (int i = 0; i < 8; ++i) {
                const float ui = v[i] - shift;
                if (ui < 0.0f) {
                    base_sign |= static_cast<uint8_t>(1u << i);
                    base_parity ^= 1;
                    u_abs[i] = -ui;
                } else {
                    u_abs[i] = ui;
                }
            }

            for (int idx = 0; idx < 256; ++idx) {
                const float * mag = abs_f32[idx];
                float err = 0.0f;
                for (int i = 0; i < 8; ++i) {
                    const float d = u_abs[i] - mag[i];
                    err += d * d;
                }
                uint8_t smask = base_sign;
                if (base_parity != abs_parity[idx]) {
                    // Must flip one sign: flipping coord k adds 4 * u_abs[k] * mag[k]
                    int best_k = 0;
                    float best_pen = u_abs[0] * mag[0];
                    for (int k = 1; k < 8; ++k) {
                        const float pen = u_abs[k] * mag[k];
                        if (pen < best_pen) {
                            best_pen = pen;
                            best_k = k;
                        }
                    }
                    err += 4.0f * best_pen;
                    smask ^= static_cast<uint8_t>(1u << best_k);
                }
                if (err < best_err) {
                    best_err = err;
                    best_code = static_cast<uint16_t>(
                        static_cast<uint16_t>(idx) |
                        (static_cast<uint16_t>(smask & 0x7Fu) << 8) |
                        (static_cast<uint16_t>(shift_bit) << 15));
                }
            }
        }
        if (out_err2) {
            *out_err2 = best_err;
        }
        return best_code;
    }
};

inline const E8PCodebookTables & e8p_tables() noexcept {
    static const E8PCodebookTables tables;
    return tables;
}

// ============================================================================
// 4. E8LatticeMatrix: 2-Bit Packed E8-Lattice Weight Matrix + AVX-512 GEMV
// ============================================================================

class E8LatticeMatrix {
public:
    E8LatticeMatrix() = default;

    // Quantize row-major FP32 matrix W [rows x cols] into 2-bit E8P codes.
    // Optional Randomized Hadamard Incoherence (W_rot = H_L * W * H_R^T).
    static E8LatticeMatrix quantize(const float * W, int rows, int cols,
                                    bool use_hadamard = true,
                                    uint64_t seed = 0x453850484F544F4EULL,
                                    int scale_iters = 2) {
        if (rows <= 0 || cols <= 0) {
            throw std::invalid_argument("E8LatticeMatrix::quantize requires positive dimensions");
        }
        E8LatticeMatrix mat;
        mat.rows_ = rows;
        mat.cols_ = cols;
        mat.padded_cols_ = ((cols + 7) / 8) * 8;
        mat.blocks_per_row_ = mat.padded_cols_ / 8;
        mat.use_hadamard_ = use_hadamard;
        mat.codes_.resize(static_cast<size_t>(rows) * static_cast<size_t>(mat.blocks_per_row_));
        mat.row_scales_.resize(static_cast<size_t>(rows), 0.0f);

        std::vector<float> work;
        const float * src = W;
        if (use_hadamard) {
            mat.signs_R_ = make_rht_signs(cols, seed ^ 0x1111111111111111ULL);
            mat.signs_L_ = make_rht_signs(rows, seed ^ 0x2222222222222222ULL);
            hadamard_rotate_matrix(W, rows, cols, mat.signs_L_.data(), mat.signs_R_.data(), work);
            src = work.data();
        }

        const auto & tbl = e8p_tables();
        std::vector<float> scaled_row(static_cast<size_t>(mat.padded_cols_), 0.0f);

        for (int r = 0; r < rows; ++r) {
            const float * wrow = src + static_cast<size_t>(r) * static_cast<size_t>(cols);
            double sum_sq = 0.0;
            for (int c = 0; c < cols; ++c) {
                sum_sq += static_cast<double>(wrow[c]) * static_cast<double>(wrow[c]);
            }
            const float rms = static_cast<float>(std::sqrt(sum_sq / static_cast<double>(cols)));
            if (rms < 1e-12f) {
                mat.row_scales_[static_cast<size_t>(r)] = 0.0f;
                continue;
            }

            float scale = rms * 0.96f;
            uint16_t * row_codes = mat.codes_.data() +
                                   static_cast<size_t>(r) * static_cast<size_t>(mat.blocks_per_row_);

            for (int iter = 0; iter < std::max(1, scale_iters); ++iter) {
                const float inv_scale = 1.0f / std::max(scale, 1e-12f);
                for (int c = 0; c < cols; ++c) {
                    scaled_row[static_cast<size_t>(c)] = wrow[c] * inv_scale;
                }
                for (int c = cols; c < mat.padded_cols_; ++c) {
                    scaled_row[static_cast<size_t>(c)] = 0.0f;
                }

                double dot_wq = 0.0;
                double dot_qq = 0.0;
                for (int b = 0; b < mat.blocks_per_row_; ++b) {
                    const uint16_t code = tbl.encode_block(scaled_row.data() + b * 8);
                    row_codes[b] = code;
                    float dec[8];
                    tbl.decode_block(code, dec);
                    const int c_end = std::min(8, cols - b * 8);
                    for (int i = 0; i < c_end; ++i) {
                        const double wv = wrow[b * 8 + i];
                        const double qv = dec[i];
                        dot_wq += wv * qv;
                        dot_qq += qv * qv;
                    }
                }
                if (dot_qq > 1e-12) {
                    scale = static_cast<float>(dot_wq / dot_qq);
                }
            }
            mat.row_scales_[static_cast<size_t>(r)] = scale;
        }
        return mat;
    }

    // Dequantize full matrix back to FP32 [rows x cols] (reversing Hadamard if enabled).
    std::vector<float> dequantize() const {
        const auto & tbl = e8p_tables();
        std::vector<float> out(static_cast<size_t>(rows_) * static_cast<size_t>(cols_), 0.0f);
        for (int r = 0; r < rows_; ++r) {
            const float scale = row_scales_[static_cast<size_t>(r)];
            const uint16_t * row_codes =
                codes_.data() + static_cast<size_t>(r) * static_cast<size_t>(blocks_per_row_);
            float * dst = out.data() + static_cast<size_t>(r) * static_cast<size_t>(cols_);
            for (int b = 0; b < blocks_per_row_; ++b) {
                float dec[8];
                tbl.decode_block(row_codes[b], dec);
                const int c_end = std::min(8, cols_ - b * 8);
                for (int i = 0; i < c_end; ++i) {
                    dst[b * 8 + i] = dec[i] * scale;
                }
            }
        }
        if (use_hadamard_) {
            for (int r = 0; r < rows_; ++r) {
                rht_inverse_inplace(out.data() + static_cast<size_t>(r) * static_cast<size_t>(cols_),
                                    cols_, signs_R_.data());
            }
            std::vector<float> col_buf(static_cast<size_t>(rows_));
            for (int c = 0; c < cols_; ++c) {
                for (int r = 0; r < rows_; ++r) {
                    col_buf[static_cast<size_t>(r)] =
                        out[static_cast<size_t>(r) * static_cast<size_t>(cols_) + static_cast<size_t>(c)];
                }
                rht_inverse_inplace(col_buf.data(), rows_, signs_L_.data());
                for (int r = 0; r < rows_; ++r) {
                    out[static_cast<size_t>(r) * static_cast<size_t>(cols_) + static_cast<size_t>(c)] =
                        col_buf[static_cast<size_t>(r)];
                }
            }
        }
        return out;
    }

    // Portable scalar fused dequant-dot GEMV: y = W * x.
    void gemv_scalar(const float * x, float * y) const {
        std::vector<float> x_buf(static_cast<size_t>(padded_cols_), 0.0f);
        std::memcpy(x_buf.data(), x, static_cast<size_t>(cols_) * sizeof(float));
        if (use_hadamard_) {
            rht_forward_inplace(x_buf.data(), cols_, signs_R_.data());
        }

        const auto & tbl = e8p_tables();
        for (int r = 0; r < rows_; ++r) {
            const uint16_t * row_codes =
                codes_.data() + static_cast<size_t>(r) * static_cast<size_t>(blocks_per_row_);
            float acc = 0.0f;
            for (int b = 0; b < blocks_per_row_; ++b) {
                float dec[8];
                tbl.decode_block(row_codes[b], dec);
                const float * xb = x_buf.data() + b * 8;
                for (int i = 0; i < 8; ++i) {
                    acc += dec[i] * xb[i];
                }
            }
            y[r] = acc * row_scales_[static_cast<size_t>(r)];
        }
        if (use_hadamard_) {
            rht_inverse_inplace(y, rows_, signs_L_.data());
        }
    }

    // AVX-512 4-row-unrolled fused dequant-dot GEMV (falls back to scalar if no AVX-512).
    void gemv_avx512(const float * x, float * y) const {
#if defined(__AVX512F__)
        std::vector<float> x_buf(static_cast<size_t>(padded_cols_), 0.0f);
        std::memcpy(x_buf.data(), x, static_cast<size_t>(cols_) * sizeof(float));
        if (use_hadamard_) {
            rht_forward_inplace(x_buf.data(), cols_, signs_R_.data());
        }

        const auto & tbl = e8p_tables();
        const int nblk = blocks_per_row_;
        const float * xp = x_buf.data();

        // Precompute +/- quarter-sum of each 8-element x block for branchless shift accumulation.
        std::vector<float> x_qpm(static_cast<size_t>(nblk) * 2);
        for (int b = 0; b < nblk; ++b) {
            const float * xb = xp + b * 8;
            const float q = 0.25f * ((xb[0] + xb[1]) + (xb[2] + xb[3]) + (xb[4] + xb[5]) + (xb[6] + xb[7]));
            x_qpm[static_cast<size_t>(b) * 2 + 0] = -q;
            x_qpm[static_cast<size_t>(b) * 2 + 1] = +q;
        }

#if defined(__AVX512VL__)
        // AVX-512VL 8-wide path: zero cross-lane vinsertf32x8 overhead, 1 load + 1 masked xor + 1 FMA.
        const __m256 sign_bit256 = _mm256_castsi256_ps(_mm256_set1_epi32(static_cast<int>(0x80000000u)));
        auto hsum256 = [](__m256 v) noexcept -> float {
            __m128 lo = _mm256_castps256_ps128(v);
            __m128 hi = _mm256_extractf128_ps(v, 1);
            __m128 s = _mm_add_ps(lo, hi);
            s = _mm_add_ps(s, _mm_movehl_ps(s, s));
            s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
            return _mm_cvtss_f32(s);
        };
        auto decode_one = [&](uint16_t code, float & sh_acc, const float * qpm) noexcept -> __m256 {
            const uint8_t idx = static_cast<uint8_t>(code & 0xFFu);
            const uint8_t slo = static_cast<uint8_t>((code >> 8) & 0x7Fu);
            const __mmask8 kmask = static_cast<__mmask8>(
                slo | ((tbl.abs_parity[idx] ^ tbl.parity7[slo]) << 7));
            __m256 vabs = _mm256_load_ps(tbl.abs_f32[idx]);
            sh_acc += qpm[code >> 15];
            return _mm256_mask_xor_ps(vabs, kmask, vabs, sign_bit256);
        };

        int r = 0;
        for (; r + 4 <= rows_; r += 4) {
            const uint16_t * c0 = codes_.data() + static_cast<size_t>(r + 0) * static_cast<size_t>(nblk);
            const uint16_t * c1 = codes_.data() + static_cast<size_t>(r + 1) * static_cast<size_t>(nblk);
            const uint16_t * c2 = codes_.data() + static_cast<size_t>(r + 2) * static_cast<size_t>(nblk);
            const uint16_t * c3 = codes_.data() + static_cast<size_t>(r + 3) * static_cast<size_t>(nblk);

            __m256 acc0 = _mm256_setzero_ps();
            __m256 acc1 = _mm256_setzero_ps();
            __m256 acc2 = _mm256_setzero_ps();
            __m256 acc3 = _mm256_setzero_ps();
            float sh0 = 0.0f, sh1 = 0.0f, sh2 = 0.0f, sh3 = 0.0f;

            for (int b = 0; b < nblk; ++b) {
                __m256 vx = _mm256_loadu_ps(xp + b * 8);
                const float * qpm = x_qpm.data() + static_cast<size_t>(b) * 2;
                acc0 = _mm256_fmadd_ps(decode_one(c0[b], sh0, qpm), vx, acc0);
                acc1 = _mm256_fmadd_ps(decode_one(c1[b], sh1, qpm), vx, acc1);
                acc2 = _mm256_fmadd_ps(decode_one(c2[b], sh2, qpm), vx, acc2);
                acc3 = _mm256_fmadd_ps(decode_one(c3[b], sh3, qpm), vx, acc3);
            }

            y[r + 0] = (hsum256(acc0) + sh0) * row_scales_[static_cast<size_t>(r + 0)];
            y[r + 1] = (hsum256(acc1) + sh1) * row_scales_[static_cast<size_t>(r + 1)];
            y[r + 2] = (hsum256(acc2) + sh2) * row_scales_[static_cast<size_t>(r + 2)];
            y[r + 3] = (hsum256(acc3) + sh3) * row_scales_[static_cast<size_t>(r + 3)];
        }
        for (; r < rows_; ++r) {
            const uint16_t * cr = codes_.data() + static_cast<size_t>(r) * static_cast<size_t>(nblk);
            __m256 acc = _mm256_setzero_ps();
            float sh = 0.0f;
            for (int b = 0; b < nblk; ++b) {
                __m256 vx = _mm256_loadu_ps(xp + b * 8);
                const float * qpm = x_qpm.data() + static_cast<size_t>(b) * 2;
                acc = _mm256_fmadd_ps(decode_one(cr[b], sh, qpm), vx, acc);
            }
            y[r] = (hsum256(acc) + sh) * row_scales_[static_cast<size_t>(r)];
        }
#else
        const int nblk2 = nblk & ~1;
        const __m512 sign_bit = _mm512_castsi512_ps(_mm512_set1_epi32(static_cast<int>(0x80000000u)));
        auto decode_pair_f32 = [&](uint16_t c0, uint16_t c1, float & shift_acc, int b) -> __m512 {
            const uint8_t i0 = static_cast<uint8_t>(c0 & 0xFFu);
            const uint8_t i1 = static_cast<uint8_t>(c1 & 0xFFu);
            const uint8_t s0 = tbl.full_sign_mask(c0);
            const uint8_t s1 = tbl.full_sign_mask(c1);
            const __mmask16 kmask = static_cast<__mmask16>(
                static_cast<uint16_t>(s0) | (static_cast<uint16_t>(s1) << 8));
            __m256 lo = _mm256_load_ps(tbl.abs_f32[i0]);
            __m256 hi = _mm256_load_ps(tbl.abs_f32[i1]);
            __m512 vabs = _mm512_insertf32x8(_mm512_castps256_ps512(lo), hi, 1);
            __m512 vsigned = _mm512_mask_xor_ps(vabs, kmask, vabs, sign_bit);
            shift_acc += x_qpm[static_cast<size_t>(b) * 2 + (c0 >> 15)];
            shift_acc += x_qpm[static_cast<size_t>(b + 1) * 2 + (c1 >> 15)];
            return vsigned;
        };

        for (int r = 0; r < rows_; ++r) {
            const uint16_t * cr = codes_.data() + static_cast<size_t>(r) * static_cast<size_t>(nblk);
            __m512 acc = _mm512_setzero_ps();
            float sh = 0.0f;
            for (int b = 0; b < nblk2; b += 2) {
                __m512 vx = _mm512_loadu_ps(xp + b * 8);
                acc = _mm512_fmadd_ps(decode_pair_f32(cr[b], cr[b + 1], sh, b), vx, acc);
            }
            float s = _mm512_reduce_add_ps(acc) + sh;
            if (nblk2 < nblk) {
                float dec[8];
                tbl.decode_block(cr[nblk2], dec);
                const float * xb = xp + nblk2 * 8;
                for (int i = 0; i < 8; ++i) {
                    s += dec[i] * xb[i];
                }
            }
            y[r] = s * row_scales_[static_cast<size_t>(r)];
        }
#endif

        if (use_hadamard_) {
            rht_inverse_inplace(y, rows_, signs_L_.data());
        }
#else
        gemv_scalar(x, y);
#endif
    }

    void gemv(const float * x, float * y) const {
#if defined(__AVX512F__)
        gemv_avx512(x, y);
#else
        gemv_scalar(x, y);
#endif
    }

    std::vector<float> gemv(const std::vector<float> & x) const {
        std::vector<float> y(static_cast<size_t>(rows_), 0.0f);
        gemv(x.data(), y.data());
        return y;
    }

    int rows() const noexcept { return rows_; }
    int cols() const noexcept { return cols_; }
    bool uses_hadamard() const noexcept { return use_hadamard_; }
    bool empty() const noexcept { return codes_.empty(); }
    size_t weight_bytes() const noexcept { return codes_.size() * sizeof(uint16_t); }
    size_t total_bytes() const noexcept {
        return weight_bytes() + row_scales_.size() * sizeof(float);
    }
    double bits_per_weight() const noexcept {
        return rows_ > 0 && cols_ > 0
                   ? (8.0 * static_cast<double>(weight_bytes())) /
                         (static_cast<double>(rows_) * static_cast<double>(cols_))
                   : 0.0;
    }

private:
    int rows_ = 0;
    int cols_ = 0;
    int padded_cols_ = 0;
    int blocks_per_row_ = 0;
    bool use_hadamard_ = false;
    std::vector<uint16_t> codes_;
    std::vector<float> row_scales_;
    std::vector<float> signs_L_;
    std::vector<float> signs_R_;
};

// ============================================================================
// 5. QTIP-Style Lookup-Free Bitshift Trellis Quantizer (Trellis2BitMatrix)
// ============================================================================
//
// Shift-register trellis with L=8 bits (256 states), K=2 bits/weight, V=1:
//   State transition: s_t = (s_{t-1} >> 2) | (u_t << 6),  u_t in {0, 1, 2, 3}
//   Initial state:    s_{-1} = 0
//
// Because each new 2-bit symbol enters at bits [6..7] and shifts right by 2,
// storing symbol u_t at bit offset (6 + 2*t) of a little-endian bitstream makes
// the state at index t simply:
//   s_t = (bitstream >> (2 * t)) & 0xFF
// allowing 100% parallel, branchless 16-wide AVX-512 decoding!
//
// Lookup-free reconstruction (QTIP 3INST/1MAD style):
//   h = ((s * 0x9E3779B1u) ^ ((s * 0x85EBCA6Bu) >> 5)) * 0xC2B2AE35u
//   Irwin-Hall(4) Gaussian approx from the 4 bytes of h:
//   q(s) = ((b0 + b1 + b2 + b3) - 510) / 147.80054f  ~ N(0, 1)

inline float trellis_decode_state_scalar(uint32_t state) noexcept {
    const uint32_t s = state & 0xFFu;
    const uint32_t h1 = (s * 0x9E3779B1u) ^ ((s * 0x85EBCA6Bu) >> 5);
    const uint32_t h = h1 * 0xC2B2AE35u;
    const uint32_t sum = (h & 0xFFu) + ((h >> 8) & 0xFFu) +
                         ((h >> 16) & 0xFFu) + ((h >> 24) & 0xFFu);
    return (static_cast<float>(sum) - 510.0f) * (1.0f / 147.80054f);
}

#if defined(__AVX512F__)
inline __m512 trellis_decode_state_avx512(__m512i states) noexcept {
    const __m512i c1 = _mm512_set1_epi32(static_cast<int>(0x9E3779B1u));
    const __m512i c2 = _mm512_set1_epi32(static_cast<int>(0x85EBCA6Bu));
    const __m512i c3 = _mm512_set1_epi32(static_cast<int>(0xC2B2AE35u));
    const __m512i mask_ff = _mm512_set1_epi32(0xFF);
    const __m512i s = _mm512_and_si512(states, mask_ff);

    const __m512i t1 = _mm512_mullo_epi32(s, c1);
    const __m512i t2 = _mm512_srli_epi32(_mm512_mullo_epi32(s, c2), 5);
    const __m512i h = _mm512_mullo_epi32(_mm512_xor_si512(t1, t2), c3);

    const __m512i b0 = _mm512_and_si512(h, mask_ff);
    const __m512i b1 = _mm512_and_si512(_mm512_srli_epi32(h, 8), mask_ff);
    const __m512i b2 = _mm512_and_si512(_mm512_srli_epi32(h, 16), mask_ff);
    const __m512i b3 = _mm512_srli_epi32(h, 24);
    const __m512i sum = _mm512_add_epi32(_mm512_add_epi32(b0, b1), _mm512_add_epi32(b2, b3));

    const __m512 vmean = _mm512_set1_ps(510.0f);
    const __m512 vinv_std = _mm512_set1_ps(1.0f / 147.80054f);
    return _mm512_mul_ps(_mm512_sub_ps(_mm512_cvtepi32_ps(sum), vmean), vinv_std);
}
#endif

class Trellis2BitMatrix {
public:
    static constexpr int kStateBits = 8;
    static constexpr int kNumStates = 1 << kStateBits;  // 256 states

    Trellis2BitMatrix() = default;

    // Quantize row-major FP32 matrix W [rows x cols] using Viterbi trellis coding
    // over the 256-state bitshift trellis with lookup-free Gaussian codewords.
    static Trellis2BitMatrix quantize(const float * W, int rows, int cols,
                                      bool use_hadamard = true,
                                      uint64_t seed = 0x515449505452454CULL,
                                      int scale_iters = 2) {
        if (rows <= 0 || cols <= 0) {
            throw std::invalid_argument("Trellis2BitMatrix::quantize requires positive dimensions");
        }
        Trellis2BitMatrix mat;
        mat.rows_ = rows;
        mat.cols_ = cols;
        // Pad to multiple of 16 weights (32 bits = 1 uint32_t word) + 1 trailing pad word
        // so sliding 8-bit window loads (6-bit lead-in + 2*t) never read out of bounds.
        mat.padded_cols_ = ((cols + 15) / 16) * 16;
        mat.words_per_row_ = (mat.padded_cols_ / 16) + 1;
        mat.use_hadamard_ = use_hadamard;
        mat.bitstream_.assign(
            static_cast<size_t>(rows) * static_cast<size_t>(mat.words_per_row_), 0u);
        mat.row_scales_.assign(static_cast<size_t>(rows), 0.0f);

        std::vector<float> work;
        const float * src = W;
        if (use_hadamard) {
            mat.signs_R_ = make_rht_signs(cols, seed ^ 0x3333333333333333ULL);
            mat.signs_L_ = make_rht_signs(rows, seed ^ 0x4444444444444444ULL);
            hadamard_rotate_matrix(W, rows, cols, mat.signs_L_.data(), mat.signs_R_.data(), work);
            src = work.data();
        }

        std::array<float, kNumStates> state_val;
        for (int s = 0; s < kNumStates; ++s) {
            state_val[static_cast<size_t>(s)] = trellis_decode_state_scalar(static_cast<uint32_t>(s));
        }

        std::array<float, kNumStates> dp_prev;
        std::array<float, kNumStates> dp_curr;
        std::vector<uint8_t> backptr(static_cast<size_t>(cols) * static_cast<size_t>(kNumStates));
        std::vector<uint8_t> symbols(static_cast<size_t>(cols));

        for (int r = 0; r < rows; ++r) {
            const float * wrow = src + static_cast<size_t>(r) * static_cast<size_t>(cols);
            double sum_sq = 0.0;
            for (int c = 0; c < cols; ++c) {
                sum_sq += static_cast<double>(wrow[c]) * static_cast<double>(wrow[c]);
            }
            const float rms = static_cast<float>(std::sqrt(sum_sq / static_cast<double>(cols)));
            if (rms < 1e-12f) {
                mat.row_scales_[static_cast<size_t>(r)] = 0.0f;
                continue;
            }

            float scale = rms;
            for (int iter = 0; iter < std::max(1, scale_iters); ++iter) {
                const float inv_scale = 1.0f / std::max(scale, 1e-12f);

                dp_prev.fill(std::numeric_limits<float>::infinity());
                dp_prev[0] = 0.0f;

                for (int t = 0; t < cols; ++t) {
                    const float target = wrow[t] * inv_scale;
                    uint8_t * bp_t = backptr.data() +
                                     static_cast<size_t>(t) * static_cast<size_t>(kNumStates);
                    for (int s_next = 0; s_next < kNumStates; ++s_next) {
                        const int base_prev = (s_next & 0x3F) << 2;
                        float best_cost = dp_prev[static_cast<size_t>(base_prev + 0)];
                        uint8_t best_prev = static_cast<uint8_t>(base_prev + 0);
                        for (int low2 = 1; low2 < 4; ++low2) {
                            const float cand = dp_prev[static_cast<size_t>(base_prev + low2)];
                            if (cand < best_cost) {
                                best_cost = cand;
                                best_prev = static_cast<uint8_t>(base_prev + low2);
                            }
                        }
                        const float diff = target - state_val[static_cast<size_t>(s_next)];
                        dp_curr[static_cast<size_t>(s_next)] = best_cost + diff * diff;
                        bp_t[s_next] = best_prev;
                    }
                    dp_prev.swap(dp_curr);
                }

                int best_state = 0;
                float best_total = dp_prev[0];
                for (int s = 1; s < kNumStates; ++s) {
                    if (dp_prev[static_cast<size_t>(s)] < best_total) {
                        best_total = dp_prev[static_cast<size_t>(s)];
                        best_state = s;
                    }
                }
                int cur = best_state;
                for (int t = cols - 1; t >= 0; --t) {
                    symbols[static_cast<size_t>(t)] = static_cast<uint8_t>((cur >> 6) & 3);
                    cur = backptr[static_cast<size_t>(t) * static_cast<size_t>(kNumStates) +
                                  static_cast<size_t>(cur)];
                }

                double dot_wq = 0.0;
                double dot_qq = 0.0;
                uint32_t st = 0;
                for (int t = 0; t < cols; ++t) {
                    st = ((st >> 2) | (static_cast<uint32_t>(symbols[static_cast<size_t>(t)]) << 6)) & 0xFFu;
                    const double qv = state_val[st];
                    dot_wq += static_cast<double>(wrow[t]) * qv;
                    dot_qq += qv * qv;
                }
                if (dot_qq > 1e-12) {
                    scale = static_cast<float>(dot_wq / dot_qq);
                }
            }

            uint32_t * row_words =
                mat.bitstream_.data() + static_cast<size_t>(r) * static_cast<size_t>(mat.words_per_row_);
            std::memset(row_words, 0, static_cast<size_t>(mat.words_per_row_) * sizeof(uint32_t));
            for (int t = 0; t < cols; ++t) {
                const uint32_t bit_pos = 6u + 2u * static_cast<uint32_t>(t);
                const uint32_t word_idx = bit_pos >> 5;
                const uint32_t bit_off = bit_pos & 31u;
                row_words[word_idx] |= (static_cast<uint32_t>(symbols[static_cast<size_t>(t)]) << bit_off);
            }
            mat.row_scales_[static_cast<size_t>(r)] = scale;
        }
        return mat;
    }

    // Dequantize full matrix back to FP32 [rows x cols].
    std::vector<float> dequantize() const {
        std::vector<float> out(static_cast<size_t>(rows_) * static_cast<size_t>(cols_), 0.0f);
        for (int r = 0; r < rows_; ++r) {
            const float scale = row_scales_[static_cast<size_t>(r)];
            const uint32_t * rw =
                bitstream_.data() + static_cast<size_t>(r) * static_cast<size_t>(words_per_row_);
            float * dst = out.data() + static_cast<size_t>(r) * static_cast<size_t>(cols_);
            for (int t = 0; t < cols_; ++t) {
                const uint32_t bit_pos = 2u * static_cast<uint32_t>(t);
                const uint32_t widx = bit_pos >> 5;
                const uint32_t boff = bit_pos & 31u;
                const uint64_t pair = static_cast<uint64_t>(rw[widx]) |
                                      (static_cast<uint64_t>(rw[widx + 1]) << 32);
                const uint32_t state = static_cast<uint32_t>((pair >> boff) & 0xFFu);
                dst[t] = trellis_decode_state_scalar(state) * scale;
            }
        }
        if (use_hadamard_) {
            for (int r = 0; r < rows_; ++r) {
                rht_inverse_inplace(out.data() + static_cast<size_t>(r) * static_cast<size_t>(cols_),
                                    cols_, signs_R_.data());
            }
            std::vector<float> col_buf(static_cast<size_t>(rows_));
            for (int c = 0; c < cols_; ++c) {
                for (int r = 0; r < rows_; ++r) {
                    col_buf[static_cast<size_t>(r)] =
                        out[static_cast<size_t>(r) * static_cast<size_t>(cols_) + static_cast<size_t>(c)];
                }
                rht_inverse_inplace(col_buf.data(), rows_, signs_L_.data());
                for (int r = 0; r < rows_; ++r) {
                    out[static_cast<size_t>(r) * static_cast<size_t>(cols_) + static_cast<size_t>(c)] =
                        col_buf[static_cast<size_t>(r)];
                }
            }
        }
        return out;
    }

    // Portable scalar lookup-free decode-dot GEMV: y = W * x.
    void gemv_scalar(const float * x, float * y) const {
        std::vector<float> x_buf(static_cast<size_t>(padded_cols_), 0.0f);
        std::memcpy(x_buf.data(), x, static_cast<size_t>(cols_) * sizeof(float));
        if (use_hadamard_) {
            rht_forward_inplace(x_buf.data(), cols_, signs_R_.data());
        }

        for (int r = 0; r < rows_; ++r) {
            const uint32_t * rw =
                bitstream_.data() + static_cast<size_t>(r) * static_cast<size_t>(words_per_row_);
            float acc = 0.0f;
            for (int t = 0; t < cols_; ++t) {
                const uint32_t bit_pos = 2u * static_cast<uint32_t>(t);
                const uint32_t widx = bit_pos >> 5;
                const uint32_t boff = bit_pos & 31u;
                const uint64_t pair = static_cast<uint64_t>(rw[widx]) |
                                      (static_cast<uint64_t>(rw[widx + 1]) << 32);
                const uint32_t state = static_cast<uint32_t>((pair >> boff) & 0xFFu);
                acc += trellis_decode_state_scalar(state) * x_buf[static_cast<size_t>(t)];
            }
            y[r] = acc * row_scales_[static_cast<size_t>(r)];
        }
        if (use_hadamard_) {
            rht_inverse_inplace(y, rows_, signs_L_.data());
        }
    }

    // Branchless AVX-512 lookup-free decode-dot GEMV (16 weights per vector, 4-row unrolled).
    void gemv_avx512(const float * x, float * y) const {
#if defined(__AVX512F__)
        std::vector<float> x_buf(static_cast<size_t>(padded_cols_), 0.0f);
        std::memcpy(x_buf.data(), x, static_cast<size_t>(cols_) * sizeof(float));
        if (use_hadamard_) {
            rht_forward_inplace(x_buf.data(), cols_, signs_R_.data());
        }

        const int nvec = padded_cols_ / 16;
        const float * xp = x_buf.data();

        const __m512i sh_lo = _mm512_setr_epi32(
            0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
        const __m512i sh_hi = _mm512_setr_epi32(
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 6, 4, 2);
        const __mmask16 hi_mask = 0xE000u;  // lanes 13, 14, 15

        auto decode16 = [&](const uint32_t * rw, int w) -> __m512 {
            const __m512i vlo = _mm512_set1_epi32(static_cast<int>(rw[w]));
            const __m512i vhi = _mm512_set1_epi32(static_cast<int>(rw[w + 1]));
            const __m512i lo_part = _mm512_srlv_epi32(vlo, sh_lo);
            const __m512i hi_part = _mm512_maskz_sllv_epi32(hi_mask, vhi, sh_hi);
            const __m512i states = _mm512_or_si512(lo_part, hi_part);
            return trellis_decode_state_avx512(states);
        };

        int r = 0;
        for (; r + 4 <= rows_; r += 4) {
            const uint32_t * rw0 = bitstream_.data() + static_cast<size_t>(r + 0) * static_cast<size_t>(words_per_row_);
            const uint32_t * rw1 = bitstream_.data() + static_cast<size_t>(r + 1) * static_cast<size_t>(words_per_row_);
            const uint32_t * rw2 = bitstream_.data() + static_cast<size_t>(r + 2) * static_cast<size_t>(words_per_row_);
            const uint32_t * rw3 = bitstream_.data() + static_cast<size_t>(r + 3) * static_cast<size_t>(words_per_row_);

            __m512 acc0 = _mm512_setzero_ps();
            __m512 acc1 = _mm512_setzero_ps();
            __m512 acc2 = _mm512_setzero_ps();
            __m512 acc3 = _mm512_setzero_ps();

            for (int w = 0; w < nvec; ++w) {
                __m512 vx = _mm512_loadu_ps(xp + w * 16);
                acc0 = _mm512_fmadd_ps(decode16(rw0, w), vx, acc0);
                acc1 = _mm512_fmadd_ps(decode16(rw1, w), vx, acc1);
                acc2 = _mm512_fmadd_ps(decode16(rw2, w), vx, acc2);
                acc3 = _mm512_fmadd_ps(decode16(rw3, w), vx, acc3);
            }

            y[r + 0] = _mm512_reduce_add_ps(acc0) * row_scales_[static_cast<size_t>(r + 0)];
            y[r + 1] = _mm512_reduce_add_ps(acc1) * row_scales_[static_cast<size_t>(r + 1)];
            y[r + 2] = _mm512_reduce_add_ps(acc2) * row_scales_[static_cast<size_t>(r + 2)];
            y[r + 3] = _mm512_reduce_add_ps(acc3) * row_scales_[static_cast<size_t>(r + 3)];
        }

        for (; r < rows_; ++r) {
            const uint32_t * rw = bitstream_.data() + static_cast<size_t>(r) * static_cast<size_t>(words_per_row_);
            __m512 acc = _mm512_setzero_ps();
            for (int w = 0; w < nvec; ++w) {
                __m512 vx = _mm512_loadu_ps(xp + w * 16);
                acc = _mm512_fmadd_ps(decode16(rw, w), vx, acc);
            }
            y[r] = _mm512_reduce_add_ps(acc) * row_scales_[static_cast<size_t>(r)];
        }

        if (use_hadamard_) {
            rht_inverse_inplace(y, rows_, signs_L_.data());
        }
#else
        gemv_scalar(x, y);
#endif
    }

    void gemv(const float * x, float * y) const {
#if defined(__AVX512F__)
        gemv_avx512(x, y);
#else
        gemv_scalar(x, y);
#endif
    }

    std::vector<float> gemv(const std::vector<float> & x) const {
        std::vector<float> y(static_cast<size_t>(rows_), 0.0f);
        gemv(x.data(), y.data());
        return y;
    }

    int rows() const noexcept { return rows_; }
    int cols() const noexcept { return cols_; }
    bool uses_hadamard() const noexcept { return use_hadamard_; }
    bool empty() const noexcept { return bitstream_.empty(); }
    size_t weight_bytes() const noexcept {
        return static_cast<size_t>(rows_) * static_cast<size_t>(padded_cols_ / 4);
    }
    size_t total_bytes() const noexcept {
        return bitstream_.size() * sizeof(uint32_t) + row_scales_.size() * sizeof(float);
    }
    double bits_per_weight() const noexcept {
        return rows_ > 0 && cols_ > 0
                   ? (8.0 * static_cast<double>(weight_bytes())) /
                         (static_cast<double>(rows_) * static_cast<double>(cols_))
                   : 0.0;
    }

private:
    int rows_ = 0;
    int cols_ = 0;
    int padded_cols_ = 0;
    int words_per_row_ = 0;
    bool use_hadamard_ = false;
    std::vector<uint32_t> bitstream_;
    std::vector<float> row_scales_;
    std::vector<float> signs_L_;
    std::vector<float> signs_R_;
};

// ============================================================================
// 6. Scalar 2-Bit Baseline Quantizer (for Quantitative Sphere-Packing Comparison)
// ============================================================================
// Symmetric per-row uniform 2-bit quantizer {-1.5, -0.5, +0.5, +1.5} * scale
// with closed-form optimal scale refinement (exact 2.0 bpw).

inline std::vector<float> scalar_2bit_quantize_dequant(const float * W, int rows, int cols,
                                                       int scale_iters = 2) {
    std::vector<float> out(static_cast<size_t>(rows) * static_cast<size_t>(cols), 0.0f);
    static constexpr float levels[4] = {-1.5f, -0.5f, 0.5f, 1.5f};

    for (int r = 0; r < rows; ++r) {
        const float * wrow = W + static_cast<size_t>(r) * static_cast<size_t>(cols);
        float * dst = out.data() + static_cast<size_t>(r) * static_cast<size_t>(cols);
        double sum_sq = 0.0;
        for (int c = 0; c < cols; ++c) {
            sum_sq += static_cast<double>(wrow[c]) * static_cast<double>(wrow[c]);
        }
        const float rms = static_cast<float>(std::sqrt(sum_sq / static_cast<double>(cols)));
        if (rms < 1e-12f) {
            continue;
        }
        float scale = rms * 0.9957f;  // optimal uniform 2-bit step for N(0,1)
        for (int iter = 0; iter < std::max(1, scale_iters); ++iter) {
            const float inv = 1.0f / std::max(scale, 1e-12f);
            double dot_wq = 0.0;
            double dot_qq = 0.0;
            for (int c = 0; c < cols; ++c) {
                const float v = wrow[c] * inv;
                int idx = 0;
                if (v >= 1.0f) {
                    idx = 3;
                } else if (v >= 0.0f) {
                    idx = 2;
                } else if (v >= -1.0f) {
                    idx = 1;
                } else {
                    idx = 0;
                }
                const float q = levels[idx];
                dst[c] = q;
                dot_wq += static_cast<double>(wrow[c]) * static_cast<double>(q);
                dot_qq += static_cast<double>(q) * static_cast<double>(q);
            }
            if (dot_qq > 1e-12) {
                scale = static_cast<float>(dot_wq / dot_qq);
            }
        }
        for (int c = 0; c < cols; ++c) {
            dst[c] *= scale;
        }
    }
    return out;
}

}  // namespace vq
}  // namespace photon

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif
