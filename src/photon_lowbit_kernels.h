#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__AVX512F__) || defined(__AVX2__))
#include <immintrin.h>
#endif

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#endif

namespace photon_lowbit {

// ============================================================================
// 1. T-MAC 4-Bit LUT-Based Mixed-Precision GEMV
//    Reference: Wei et al., "T-MAC: CPU Renaissance via Table Lookup for
//    Low-Bit LLM Deployment on Edge", EuroSys 2025 (arXiv:2407.00088).
//
//    Packs row-major FP32 weights (rows x cols) into 16-row tiles of 4-bit
//    bit-plane nibble indices (g = 4 consecutive weights per 4-bit LUT index,
//    yielding a 16-entry activation LUT per 4-activation group).
//    - AVX-512 fast path: exact FP32 16-entry LUT in a single ZMM register via
//      _mm512_permutexvar_ps (zero inner-loop multiplications).
//    - AVX2 fast path: 16-entry int8 LUT via _mm256_shuffle_epi8 (pshufb).
//    - Portable scalar fallback for all other architectures.
// ============================================================================

struct TMacQ4Matrix {
    static constexpr int kRowTile = 16;
    static constexpr int kLutGroup = 4;

    int rows = 0;
    int cols = 0;
    int padded_rows = 0;
    int padded_cols = 0;
    int group_size = 32;
    bool symmetric = false;

    // Bit-plane packed nibble indices:
    // Layout: [num_row_tiles][num_qblocks][groups_per_qblock][4 bit-planes][8 bytes]
    // Within each 8-byte bit-plane slice, byte i (0..7) stores:
    //   low  nibble (bits 0..3): 4-bit LUT index for tile row i
    //   high nibble (bits 4..7): 4-bit LUT index for tile row i + 8
    std::vector<uint8_t> packed_planes;

    // Per-qblock scales (and zero-points when asymmetric), laid out as:
    // [num_row_tiles][num_qblocks][16] for contiguous SIMD loads.
    std::vector<float> scales;
    std::vector<float> zero_points;

    bool empty() const {
        return rows == 0 || cols == 0 || packed_planes.empty();
    }

    size_t memory_bytes() const {
        return packed_planes.size() * sizeof(uint8_t) +
               scales.size() * sizeof(float) +
               zero_points.size() * sizeof(float);
    }

    static TMacQ4Matrix quantize_from_fp32(const float * weights,
                                           int rows,
                                           int cols,
                                           bool symmetric = false,
                                           int group_size = 32) {
        TMacQ4Matrix mat;
        if (rows <= 0 || cols <= 0 || weights == nullptr) {
            return mat;
        }
        if (group_size < kLutGroup) {
            group_size = kLutGroup;
        }
        group_size = ((group_size + kLutGroup - 1) / kLutGroup) * kLutGroup;

        mat.rows = rows;
        mat.cols = cols;
        mat.group_size = group_size;
        mat.symmetric = symmetric;
        mat.padded_rows = ((rows + kRowTile - 1) / kRowTile) * kRowTile;
        mat.padded_cols = ((cols + group_size - 1) / group_size) * group_size;

        const int num_row_tiles = mat.padded_rows / kRowTile;
        const int num_qblocks = mat.padded_cols / group_size;
        const int groups_per_qblock = group_size / kLutGroup;

        const size_t total_qblock_slots =
            static_cast<size_t>(num_row_tiles) * static_cast<size_t>(num_qblocks) * kRowTile;
        mat.scales.assign(total_qblock_slots, 0.0f);
        if (!symmetric) {
            mat.zero_points.assign(total_qblock_slots, 0.0f);
        }

        const size_t plane_bytes_per_kg = 4u * 8u; // 4 bit-planes x 8 bytes (16 nibbles)
        const size_t total_plane_bytes =
            static_cast<size_t>(num_row_tiles) *
            static_cast<size_t>(num_qblocks) *
            static_cast<size_t>(groups_per_qblock) *
            plane_bytes_per_kg;
        mat.packed_planes.assign(total_plane_bytes, 0u);

        std::vector<uint8_t> q_tile(static_cast<size_t>(kRowTile) * static_cast<size_t>(group_size), 0u);

        for (int rt = 0; rt < num_row_tiles; ++rt) {
            const int row_base = rt * kRowTile;
            for (int qb = 0; qb < num_qblocks; ++qb) {
                const int col_base = qb * group_size;
                const size_t meta_offset =
                    (static_cast<size_t>(rt) * static_cast<size_t>(num_qblocks) + static_cast<size_t>(qb)) *
                    static_cast<size_t>(kRowTile);

                // Quantize 16 rows x group_size weights for this (rt, qb) block.
                for (int tr = 0; tr < kRowTile; ++tr) {
                    const int r = row_base + tr;
                    uint8_t * q_row = q_tile.data() + static_cast<size_t>(tr) * static_cast<size_t>(group_size);
                    if (r >= rows) {
                        mat.scales[meta_offset + static_cast<size_t>(tr)] = 0.0f;
                        if (!symmetric) {
                            mat.zero_points[meta_offset + static_cast<size_t>(tr)] = 0.0f;
                        }
                        std::fill(q_row, q_row + group_size, symmetric ? uint8_t(8) : uint8_t(0));
                        continue;
                    }
                    const float * src = weights + static_cast<size_t>(r) * static_cast<size_t>(cols);
                    const int valid_k = std::min(group_size, cols - col_base);

                    if (symmetric) {
                        float max_abs = 0.0f;
                        for (int k = 0; k < valid_k; ++k) {
                            max_abs = std::max(max_abs, std::fabs(src[col_base + k]));
                        }
                        const float scale = max_abs > 0.0f ? (max_abs / 7.0f) : 0.0f;
                        mat.scales[meta_offset + static_cast<size_t>(tr)] = scale;
                        const float inv_scale = scale > 0.0f ? (1.0f / scale) : 0.0f;
                        for (int k = 0; k < valid_k; ++k) {
                            int q = static_cast<int>(std::lround(src[col_base + k] * inv_scale));
                            q = std::max(-7, std::min(7, q));
                            q_row[k] = static_cast<uint8_t>(q + 8);
                        }
                        for (int k = valid_k; k < group_size; ++k) {
                            q_row[k] = 8u; // zero weight in offset-8 representation
                        }
                    } else {
                        float w_min = std::numeric_limits<float>::infinity();
                        float w_max = -std::numeric_limits<float>::infinity();
                        for (int k = 0; k < valid_k; ++k) {
                            const float v = src[col_base + k];
                            w_min = std::min(w_min, v);
                            w_max = std::max(w_max, v);
                        }
                        if (valid_k < group_size) {
                            w_min = std::min(w_min, 0.0f);
                            w_max = std::max(w_max, 0.0f);
                        }
                        const float span = w_max - w_min;
                        const float scale = span > 0.0f ? (span / 15.0f) : 0.0f;
                        const float zp = scale > 0.0f ? (-w_min / scale) : 0.0f;
                        mat.scales[meta_offset + static_cast<size_t>(tr)] = scale;
                        mat.zero_points[meta_offset + static_cast<size_t>(tr)] = zp;
                        const float inv_scale = scale > 0.0f ? (1.0f / scale) : 0.0f;
                        for (int k = 0; k < valid_k; ++k) {
                            int q = static_cast<int>(std::lround((src[col_base + k] - w_min) * inv_scale));
                            q = std::max(0, std::min(15, q));
                            q_row[k] = static_cast<uint8_t>(q);
                        }
                        const uint8_t zero_q = static_cast<uint8_t>(
                            std::max(0, std::min(15, static_cast<int>(std::lround(zp)))));
                        for (int k = valid_k; k < group_size; ++k) {
                            q_row[k] = zero_q;
                        }
                    }
                }

                // Pack 16 rows x group_size quantized nibbles into bit-plane LUT indices.
                const size_t qb_plane_base =
                    (static_cast<size_t>(rt) * static_cast<size_t>(num_qblocks) + static_cast<size_t>(qb)) *
                    static_cast<size_t>(groups_per_qblock) * plane_bytes_per_kg;

                for (int kg = 0; kg < groups_per_qblock; ++kg) {
                    const int k0 = kg * kLutGroup;
                    uint8_t * dst = mat.packed_planes.data() + qb_plane_base +
                                    static_cast<size_t>(kg) * plane_bytes_per_kg;
                    for (int p = 0; p < 4; ++p) {
                        uint8_t * plane_dst = dst + static_cast<size_t>(p) * 8u;
                        for (int i = 0; i < 8; ++i) {
                            const uint8_t * r_lo = q_tile.data() + static_cast<size_t>(i) * static_cast<size_t>(group_size) + k0;
                            const uint8_t * r_hi = q_tile.data() + static_cast<size_t>(i + 8) * static_cast<size_t>(group_size) + k0;
                            const uint8_t idx_lo = static_cast<uint8_t>(
                                (((r_lo[0] >> p) & 1u) << 0u) |
                                (((r_lo[1] >> p) & 1u) << 1u) |
                                (((r_lo[2] >> p) & 1u) << 2u) |
                                (((r_lo[3] >> p) & 1u) << 3u));
                            const uint8_t idx_hi = static_cast<uint8_t>(
                                (((r_hi[0] >> p) & 1u) << 0u) |
                                (((r_hi[1] >> p) & 1u) << 1u) |
                                (((r_hi[2] >> p) & 1u) << 2u) |
                                (((r_hi[3] >> p) & 1u) << 3u));
                            plane_dst[i] = static_cast<uint8_t>(idx_lo | (idx_hi << 4u));
                        }
                    }
                }
            }
        }
        return mat;
    }
};

inline void build_tmac_lut16(float x0, float x1, float x2, float x3, float lut[16]) {
    lut[0]  = 0.0f;
    lut[1]  = x0;
    lut[2]  = x1;
    lut[3]  = x0 + x1;
    lut[4]  = x2;
    lut[5]  = x0 + x2;
    lut[6]  = x1 + x2;
    lut[7]  = lut[3] + x2;
    lut[8]  = x3;
    lut[9]  = x0 + x3;
    lut[10] = x1 + x3;
    lut[11] = lut[3] + x3;
    lut[12] = x2 + x3;
    lut[13] = lut[5] + x3;
    lut[14] = lut[6] + x3;
    lut[15] = lut[7] + x3;
}

inline void tmac_q4_gemv(const TMacQ4Matrix & mat,
                         const float * x,
                         float * out,
                         int max_rows = -1) {
    if (mat.empty() || x == nullptr || out == nullptr) {
        return;
    }
    const int target_rows = (max_rows > 0 && max_rows < mat.rows) ? max_rows : mat.rows;
    const int num_row_tiles = (target_rows + TMacQ4Matrix::kRowTile - 1) / TMacQ4Matrix::kRowTile;
    const int num_qblocks = mat.padded_cols / mat.group_size;
    const int groups_per_qblock = mat.group_size / TMacQ4Matrix::kLutGroup;
    const int total_k_groups = num_qblocks * groups_per_qblock;

    // Step 1: Precompute 16-entry FP32 activation LUTs for all 4-activation groups (O(K)).
    alignas(64) std::vector<float> luts(static_cast<size_t>(total_k_groups) * 16u);
    std::vector<float> qblock_x_sum(static_cast<size_t>(num_qblocks), 0.0f);

    for (int qb = 0; qb < num_qblocks; ++qb) {
        float qb_sum = 0.0f;
        for (int kg = 0; kg < groups_per_qblock; ++kg) {
            const int g_idx = qb * groups_per_qblock + kg;
            const int k0 = g_idx * 4;
            const float x0 = (k0 + 0 < mat.cols) ? x[k0 + 0] : 0.0f;
            const float x1 = (k0 + 1 < mat.cols) ? x[k0 + 1] : 0.0f;
            const float x2 = (k0 + 2 < mat.cols) ? x[k0 + 2] : 0.0f;
            const float x3 = (k0 + 3 < mat.cols) ? x[k0 + 3] : 0.0f;
            float * lut = luts.data() + static_cast<size_t>(g_idx) * 16u;
            build_tmac_lut16(x0, x1, x2, x3, lut);
            qb_sum += lut[15];
        }
        qblock_x_sum[static_cast<size_t>(qb)] = qb_sum;
    }

    const size_t plane_bytes_per_kg = 32u;

#if (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX512F__)
    // AVX-512 fast path: 16-entry FP32 LUT in one ZMM register, 16 output rows in parallel.
    const __m128i mask_0f = _mm_set1_epi8(0x0F);
    const __m512 c2 = _mm512_set1_ps(2.0f);
    const __m512 c4 = _mm512_set1_ps(4.0f);
    const __m512 c8 = _mm512_set1_ps(8.0f);

    auto unpack_16_nibbles = [&](const uint8_t * ptr) -> __m512i {
        const __m128i raw = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(ptr));
        const __m128i lo = _mm_and_si128(raw, mask_0f);
        const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask_0f);
        const __m128i idx16 = _mm_unpacklo_epi64(lo, hi);
        return _mm512_cvtepu8_epi32(idx16);
    };

    for (int rt = 0; rt < num_row_tiles; ++rt) {
        __m512 y_acc = _mm512_setzero_ps();
        for (int qb = 0; qb < num_qblocks; ++qb) {
            __m512 b0 = _mm512_setzero_ps();
            __m512 b1 = _mm512_setzero_ps();
            __m512 b2 = _mm512_setzero_ps();
            __m512 b3 = _mm512_setzero_ps();

            const size_t qb_plane_base =
                (static_cast<size_t>(rt) * static_cast<size_t>(num_qblocks) + static_cast<size_t>(qb)) *
                static_cast<size_t>(groups_per_qblock) * plane_bytes_per_kg;
            const uint8_t * plane_ptr = mat.packed_planes.data() + qb_plane_base;
            const float * lut_ptr = luts.data() + static_cast<size_t>(qb * groups_per_qblock) * 16u;

            for (int kg = 0; kg < groups_per_qblock; ++kg) {
                const __m512 lut_v = _mm512_loadu_ps(lut_ptr + static_cast<size_t>(kg) * 16u);
                const uint8_t * p = plane_ptr + static_cast<size_t>(kg) * plane_bytes_per_kg;
                b0 = _mm512_add_ps(b0, _mm512_permutexvar_ps(unpack_16_nibbles(p + 0),  lut_v));
                b1 = _mm512_add_ps(b1, _mm512_permutexvar_ps(unpack_16_nibbles(p + 8),  lut_v));
                b2 = _mm512_add_ps(b2, _mm512_permutexvar_ps(unpack_16_nibbles(p + 16), lut_v));
                b3 = _mm512_add_ps(b3, _mm512_permutexvar_ps(unpack_16_nibbles(p + 24), lut_v));
            }

            // Combine bit-planes once per quantization block: b0 + 2*b1 + 4*b2 + 8*b3 - zp * x_sum
            __m512 qsum = _mm512_fmadd_ps(c2, b1, b0);
            qsum = _mm512_fmadd_ps(c4, b2, qsum);
            qsum = _mm512_fmadd_ps(c8, b3, qsum);

            const size_t meta_offset =
                (static_cast<size_t>(rt) * static_cast<size_t>(num_qblocks) + static_cast<size_t>(qb)) *
                static_cast<size_t>(TMacQ4Matrix::kRowTile);
            const __m512 scale_v = _mm512_loadu_ps(mat.scales.data() + meta_offset);
            const __m512 zp_v = mat.symmetric
                ? c8
                : _mm512_loadu_ps(mat.zero_points.data() + meta_offset);
            const __m512 xsum_v = _mm512_set1_ps(qblock_x_sum[static_cast<size_t>(qb)]);
            qsum = _mm512_fnmadd_ps(zp_v, xsum_v, qsum);
            y_acc = _mm512_fmadd_ps(scale_v, qsum, y_acc);
        }

        alignas(64) float tmp[16];
        _mm512_store_ps(tmp, y_acc);
        const int row_base = rt * TMacQ4Matrix::kRowTile;
        const int valid_r = std::min(TMacQ4Matrix::kRowTile, target_rows - row_base);
        for (int tr = 0; tr < valid_r; ++tr) {
            out[row_base + tr] = tmp[tr];
        }
    }

#elif (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX2__)
    // AVX2 fast path: quantize each 16-entry LUT to int8 and gather with _mm256_shuffle_epi8 (pshufb).
    std::vector<int8_t> luts_i8(static_cast<size_t>(total_k_groups) * 16u, 0);
    std::vector<float> lut_scales(static_cast<size_t>(total_k_groups), 0.0f);
    for (int g = 0; g < total_k_groups; ++g) {
        const float * lut = luts.data() + static_cast<size_t>(g) * 16u;
        float max_abs = 0.0f;
        for (int e = 0; e < 16; ++e) {
            max_abs = std::max(max_abs, std::fabs(lut[e]));
        }
        const float s = max_abs > 0.0f ? (max_abs / 127.0f) : 0.0f;
        lut_scales[static_cast<size_t>(g)] = s;
        const float inv_s = s > 0.0f ? (1.0f / s) : 0.0f;
        int8_t * dst = luts_i8.data() + static_cast<size_t>(g) * 16u;
        for (int e = 0; e < 16; ++e) {
            int q = static_cast<int>(std::lround(lut[e] * inv_s));
            dst[e] = static_cast<int8_t>(std::max(-127, std::min(127, q)));
        }
    }

    const __m128i mask_0f = _mm_set1_epi8(0x0F);
    auto unpack_16_nibbles_128 = [&](const uint8_t * ptr) -> __m128i {
        const __m128i raw = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(ptr));
        const __m128i lo = _mm_and_si128(raw, mask_0f);
        const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask_0f);
        return _mm_unpacklo_epi64(lo, hi);
    };

    for (int rt = 0; rt < num_row_tiles; ++rt) {
        __m256 y_lo = _mm256_setzero_ps();
        __m256 y_hi = _mm256_setzero_ps();
        for (int qb = 0; qb < num_qblocks; ++qb) {
            __m256 q_lo = _mm256_setzero_ps();
            __m256 q_hi = _mm256_setzero_ps();

            const size_t qb_plane_base =
                (static_cast<size_t>(rt) * static_cast<size_t>(num_qblocks) + static_cast<size_t>(qb)) *
                static_cast<size_t>(groups_per_qblock) * plane_bytes_per_kg;
            const uint8_t * plane_ptr = mat.packed_planes.data() + qb_plane_base;

            for (int kg = 0; kg < groups_per_qblock; ++kg) {
                const int g_idx = qb * groups_per_qblock + kg;
                const __m128i lut128 = _mm_loadu_si128(
                    reinterpret_cast<const __m128i *>(luts_i8.data() + static_cast<size_t>(g_idx) * 16u));
                const __m256i lut256 = _mm256_broadcastsi128_si256(lut128);
                const uint8_t * p = plane_ptr + static_cast<size_t>(kg) * plane_bytes_per_kg;

                // Pack planes (0,1) and (2,3) into 256-bit vectors for pshufb.
                const __m256i idx01 = _mm256_set_m128i(unpack_16_nibbles_128(p + 8), unpack_16_nibbles_128(p + 0));
                const __m256i idx23 = _mm256_set_m128i(unpack_16_nibbles_128(p + 24), unpack_16_nibbles_128(p + 16));
                const __m256i res01 = _mm256_shuffle_epi8(lut256, idx01);
                const __m256i res23 = _mm256_shuffle_epi8(lut256, idx23);

                const __m128i r0 = _mm256_castsi256_si128(res01);
                const __m128i r1 = _mm256_extracti128_si256(res01, 1);
                const __m128i r2 = _mm256_castsi256_si128(res23);
                const __m128i r3 = _mm256_extracti128_si256(res23, 1);

                // Sign-extend to int16 and combine: r0 + 2*r1 + 4*r2 + 8*r3
                const __m256i w0 = _mm256_cvtepi8_epi16(r0);
                const __m256i w1 = _mm256_slli_epi16(_mm256_cvtepi8_epi16(r1), 1);
                const __m256i w2 = _mm256_slli_epi16(_mm256_cvtepi8_epi16(r2), 2);
                const __m256i w3 = _mm256_slli_epi16(_mm256_cvtepi8_epi16(r3), 3);
                const __m256i sum16 = _mm256_add_epi16(_mm256_add_epi16(w0, w1), _mm256_add_epi16(w2, w3));

                const __m256 ls = _mm256_set1_ps(lut_scales[static_cast<size_t>(g_idx)]);
                const __m256 f_lo = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(sum16)));
                const __m256 f_hi = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(sum16, 1)));
                q_lo = _mm256_fmadd_ps(ls, f_lo, q_lo);
                q_hi = _mm256_fmadd_ps(ls, f_hi, q_hi);
            }

            const size_t meta_offset =
                (static_cast<size_t>(rt) * static_cast<size_t>(num_qblocks) + static_cast<size_t>(qb)) *
                static_cast<size_t>(TMacQ4Matrix::kRowTile);
            const __m256 s_lo = _mm256_loadu_ps(mat.scales.data() + meta_offset);
            const __m256 s_hi = _mm256_loadu_ps(mat.scales.data() + meta_offset + 8);
            const __m256 zp_lo = mat.symmetric ? _mm256_set1_ps(8.0f) : _mm256_loadu_ps(mat.zero_points.data() + meta_offset);
            const __m256 zp_hi = mat.symmetric ? _mm256_set1_ps(8.0f) : _mm256_loadu_ps(mat.zero_points.data() + meta_offset + 8);
            const __m256 xsum = _mm256_set1_ps(qblock_x_sum[static_cast<size_t>(qb)]);
            q_lo = _mm256_fnmadd_ps(zp_lo, xsum, q_lo);
            q_hi = _mm256_fnmadd_ps(zp_hi, xsum, q_hi);
            y_lo = _mm256_fmadd_ps(s_lo, q_lo, y_lo);
            y_hi = _mm256_fmadd_ps(s_hi, q_hi, y_hi);
        }

        alignas(32) float tmp[16];
        _mm256_store_ps(tmp, y_lo);
        _mm256_store_ps(tmp + 8, y_hi);
        const int row_base = rt * TMacQ4Matrix::kRowTile;
        const int valid_r = std::min(TMacQ4Matrix::kRowTile, target_rows - row_base);
        for (int tr = 0; tr < valid_r; ++tr) {
            out[row_base + tr] = tmp[tr];
        }
    }

#else
    // Portable scalar LUT fallback.
    for (int rt = 0; rt < num_row_tiles; ++rt) {
        float y_acc[TMacQ4Matrix::kRowTile] = {};
        for (int qb = 0; qb < num_qblocks; ++qb) {
            float b0[16] = {}, b1[16] = {}, b2[16] = {}, b3[16] = {};
            const size_t qb_plane_base =
                (static_cast<size_t>(rt) * static_cast<size_t>(num_qblocks) + static_cast<size_t>(qb)) *
                static_cast<size_t>(groups_per_qblock) * plane_bytes_per_kg;
            const uint8_t * plane_ptr = mat.packed_planes.data() + qb_plane_base;
            const float * lut_ptr = luts.data() + static_cast<size_t>(qb * groups_per_qblock) * 16u;

            for (int kg = 0; kg < groups_per_qblock; ++kg) {
                const float * lut = lut_ptr + static_cast<size_t>(kg) * 16u;
                const uint8_t * p = plane_ptr + static_cast<size_t>(kg) * plane_bytes_per_kg;
                for (int i = 0; i < 8; ++i) {
                    const uint8_t c0 = p[0 + i];
                    const uint8_t c1 = p[8 + i];
                    const uint8_t c2 = p[16 + i];
                    const uint8_t c3 = p[24 + i];
                    b0[i]     += lut[c0 & 0x0Fu];
                    b0[i + 8] += lut[c0 >> 4u];
                    b1[i]     += lut[c1 & 0x0Fu];
                    b1[i + 8] += lut[c1 >> 4u];
                    b2[i]     += lut[c2 & 0x0Fu];
                    b2[i + 8] += lut[c2 >> 4u];
                    b3[i]     += lut[c3 & 0x0Fu];
                    b3[i + 8] += lut[c3 >> 4u];
                }
            }
            const size_t meta_offset =
                (static_cast<size_t>(rt) * static_cast<size_t>(num_qblocks) + static_cast<size_t>(qb)) *
                static_cast<size_t>(TMacQ4Matrix::kRowTile);
            const float xsum = qblock_x_sum[static_cast<size_t>(qb)];
            for (int tr = 0; tr < TMacQ4Matrix::kRowTile; ++tr) {
                const float zp = mat.symmetric ? 8.0f : mat.zero_points[meta_offset + static_cast<size_t>(tr)];
                const float qsum = b0[tr] + 2.0f * b1[tr] + 4.0f * b2[tr] + 8.0f * b3[tr] - zp * xsum;
                y_acc[tr] += mat.scales[meta_offset + static_cast<size_t>(tr)] * qsum;
            }
        }
        const int row_base = rt * TMacQ4Matrix::kRowTile;
        const int valid_r = std::min(TMacQ4Matrix::kRowTile, target_rows - row_base);
        for (int tr = 0; tr < valid_r; ++tr) {
            out[row_base + tr] = y_acc[tr];
        }
    }
#endif
}

inline std::vector<float> tmac_q4_gemv(const TMacQ4Matrix & mat,
                                       const std::vector<float> & x,
                                       int max_rows = -1) {
    const int target_rows = (max_rows > 0 && max_rows < mat.rows) ? max_rows : mat.rows;
    std::vector<float> out(static_cast<size_t>(target_rows), 0.0f);
    tmac_q4_gemv(mat, x.data(), out.data(), target_rows);
    return out;
}

// ============================================================================
// 2. FlatQuant Kronecker-Factored Affine Outlier Smoothing
//    Reference: Sun et al., "FlatQuant: Flatness Matters for LLM Quantization",
//    ICML 2025 (arXiv:2410.09426).
//
//    Applies Kronecker-factored transform (P_L \otimes P_R) in O(d_L^2 d_R + d_L d_R^2)
//    instead of O(D^2), preserving exact matmul invariance:
//      (X P)(P^{-1} W) = X W
//    where for row-major mat(x) of shape (d_L, d_R):
//      Activation row:  mat(x_tilde) = P_L^T * mat(x) * P_R
//      Weight row:      mat(w_tilde) = P_L^{-1} * mat(w) * (P_R^{-1})^T
// ============================================================================

inline void flatquant_kronecker_apply(const float * in,
                                      float * out,
                                      int d_l,
                                      int d_r,
                                      const float * p_l,
                                      const float * p_r,
                                      bool transpose_left = true,
                                      bool transpose_right = false) {
    if (d_l <= 0 || d_r <= 0 || !in || !out || !p_l || !p_r) {
        return;
    }
    // Temporary buffer T = L_op * mat(in), shape (d_l, d_r).
    std::vector<float> tmp(static_cast<size_t>(d_l) * static_cast<size_t>(d_r), 0.0f);

    // Step 1: tmp[i, j] = sum_a L_op[i, a] * in[a, j]
    for (int i = 0; i < d_l; ++i) {
        float * t_row = tmp.data() + static_cast<size_t>(i) * static_cast<size_t>(d_r);
        for (int a = 0; a < d_l; ++a) {
            const float l_val = transpose_left
                ? p_l[static_cast<size_t>(a) * static_cast<size_t>(d_l) + static_cast<size_t>(i)]
                : p_l[static_cast<size_t>(i) * static_cast<size_t>(d_l) + static_cast<size_t>(a)];
            const float * in_row = in + static_cast<size_t>(a) * static_cast<size_t>(d_r);
            int j = 0;
#if (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX512F__)
            const __m512 lv = _mm512_set1_ps(l_val);
            for (; j + 16 <= d_r; j += 16) {
                __m512 tv = _mm512_loadu_ps(t_row + j);
                __m512 iv = _mm512_loadu_ps(in_row + j);
                _mm512_storeu_ps(t_row + j, _mm512_fmadd_ps(lv, iv, tv));
            }
#elif (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX2__)
            const __m256 lv = _mm256_set1_ps(l_val);
            for (; j + 8 <= d_r; j += 8) {
                __m256 tv = _mm256_loadu_ps(t_row + j);
                __m256 iv = _mm256_loadu_ps(in_row + j);
                _mm256_storeu_ps(t_row + j, _mm256_fmadd_ps(lv, iv, tv));
            }
#endif
            for (; j < d_r; ++j) {
                t_row[j] += l_val * in_row[j];
            }
        }
    }

    // Step 2: out[i, j] = sum_b tmp[i, b] * R_op[b, j]
    for (int i = 0; i < d_l; ++i) {
        const float * t_row = tmp.data() + static_cast<size_t>(i) * static_cast<size_t>(d_r);
        float * out_row = out + static_cast<size_t>(i) * static_cast<size_t>(d_r);
        if (!transpose_right) {
            std::fill(out_row, out_row + d_r, 0.0f);
            for (int b = 0; b < d_r; ++b) {
                const float tb = t_row[b];
                const float * r_row = p_r + static_cast<size_t>(b) * static_cast<size_t>(d_r);
                int j = 0;
#if (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX512F__)
                const __m512 tv = _mm512_set1_ps(tb);
                for (; j + 16 <= d_r; j += 16) {
                    __m512 ov = _mm512_loadu_ps(out_row + j);
                    __m512 rv = _mm512_loadu_ps(r_row + j);
                    _mm512_storeu_ps(out_row + j, _mm512_fmadd_ps(tv, rv, ov));
                }
#elif (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX2__)
                const __m256 tv = _mm256_set1_ps(tb);
                for (; j + 8 <= d_r; j += 8) {
                    __m256 ov = _mm256_loadu_ps(out_row + j);
                    __m256 rv = _mm256_loadu_ps(r_row + j);
                    _mm256_storeu_ps(out_row + j, _mm256_fmadd_ps(tv, rv, ov));
                }
#endif
                for (; j < d_r; ++j) {
                    out_row[j] += tb * r_row[j];
                }
            }
        } else {
            // R_op = P_R^T => out[i, j] = sum_b tmp[i, b] * P_R[j, b]
            for (int j = 0; j < d_r; ++j) {
                const float * r_row = p_r + static_cast<size_t>(j) * static_cast<size_t>(d_r);
                float acc = 0.0f;
                int b = 0;
#if (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX512F__)
                __m512 av = _mm512_setzero_ps();
                for (; b + 16 <= d_r; b += 16) {
                    av = _mm512_fmadd_ps(_mm512_loadu_ps(t_row + b), _mm512_loadu_ps(r_row + b), av);
                }
                acc = _mm512_reduce_add_ps(av);
#endif
                for (; b < d_r; ++b) {
                    acc += t_row[b] * r_row[b];
                }
                out_row[j] = acc;
            }
        }
    }
}

struct FlatQuantKroneckerTransform {
    int d_l = 0;
    int d_r = 0;
    std::vector<float> p_l;     // d_l x d_l
    std::vector<float> p_r;     // d_r x d_r
    std::vector<float> p_l_inv; // d_l x d_l
    std::vector<float> p_r_inv; // d_r x d_r

    void apply_activation(const float * x, float * out) const {
        // x_tilde^T = x^T (P_L \otimes P_R)  <=>  mat(x_tilde) = P_L^T * mat(x) * P_R
        flatquant_kronecker_apply(x, out, d_l, d_r, p_l.data(), p_r.data(), true, false);
    }

    void apply_weight_row(const float * w, float * out) const {
        // w_tilde = (P_L^{-1} \otimes P_R^{-1}) w  <=>  mat(w_tilde) = P_L^{-1} * mat(w) * (P_R^{-1})^T
        flatquant_kronecker_apply(w, out, d_l, d_r, p_l_inv.data(), p_r_inv.data(), false, true);
    }
};

// ============================================================================
// 3. MARLIN-Style Interleaved 4-Bit Packing (arXiv:2408.11743) &
//    QServe W4A8 Progressive Group-to-Channel Quantization (MLSys 2025,
//    arXiv:2405.04532).
//
//    - marlin_pack_u32 / marlin_unpack_u32: packs 8 signed int4 weights [-8, 7]
//      into a single uint32_t using MARLIN's interleaved nibble permutation
//      [0, 4, 1, 5, 2, 6, 3, 7] so even/odd halfword bitfields unpack in
//      parallel without bank conflicts.
//    - qserve_w4a8_quantize_group / qserve_w4a8_gemv: two-level progressive
//      scaling with per-group int4 weights + per-group uint8 scales +
//      per-channel FP32 scale + per-token int8 activation with exact scale
//      fusion at the channel epilogue.
// ============================================================================

inline uint32_t marlin_pack_u32(const int8_t w[8]) {
    // Interleaved order [w0, w4, w1, w5, w2, w6, w3, w7] with offset-8 unsigned nibbles.
    static constexpr int kOrder[8] = {0, 4, 1, 5, 2, 6, 3, 7};
    uint32_t packed = 0u;
    for (int i = 0; i < 8; ++i) {
        const int clamped = std::max(-8, std::min(7, static_cast<int>(w[kOrder[i]])));
        const uint32_t nib = static_cast<uint32_t>(clamped + 8) & 0xFu;
        packed |= (nib << static_cast<uint32_t>(i * 4));
    }
    return packed;
}

inline void marlin_unpack_u32(uint32_t packed, int8_t out[8]) {
    static constexpr int kOrder[8] = {0, 4, 1, 5, 2, 6, 3, 7};
    for (int i = 0; i < 8; ++i) {
        const uint32_t nib = (packed >> static_cast<uint32_t>(i * 4)) & 0xFu;
        out[kOrder[i]] = static_cast<int8_t>(static_cast<int>(nib) - 8);
    }
}

struct QServeW4A8Group {
    uint8_t s_group_int8 = 0; // Level-2 integer group scale in [0, 127]
    std::vector<uint32_t> marlin_words; // group_size / 8 MARLIN-packed uint32 words
};

struct QServeW4A8Matrix {
    int rows = 0;
    int cols = 0;
    int padded_cols = 0;
    int group_size = 64;
    int num_groups = 0;

    // Level-1 per-channel FP32 scale: s_channel[r] = max_g(s_raw[r,g]) / 127.0
    std::vector<float> channel_scales;
    // Level-2 per-group uint8 integer scales: [rows * num_groups]
    std::vector<uint8_t> group_scales_u8;
    // MARLIN-packed 4-bit weights: [rows * (padded_cols / 8)]
    std::vector<uint32_t> marlin_weights;

    size_t memory_bytes() const {
        return channel_scales.size() * sizeof(float) +
               group_scales_u8.size() * sizeof(uint8_t) +
               marlin_weights.size() * sizeof(uint32_t);
    }
};

// Quantize a single group of `count` weights into MARLIN-packed int4 + Level-2 uint8 scale
// given the channel-level FP32 scale `channel_scale`.
inline void qserve_w4a8_quantize_group(const float * weights,
                                       int count,
                                       int group_size,
                                       float channel_scale,
                                       uint8_t & out_group_scale_u8,
                                       uint32_t * out_marlin_words) {
    float max_abs = 0.0f;
    for (int k = 0; k < count; ++k) {
        max_abs = std::max(max_abs, std::fabs(weights[k]));
    }
    const float raw_group_scale = max_abs > 0.0f ? (max_abs / 7.0f) : 0.0f;
    int s_u8 = 0;
    if (channel_scale > 0.0f && raw_group_scale > 0.0f) {
        s_u8 = static_cast<int>(std::lround(raw_group_scale / channel_scale));
        s_u8 = std::max(1, std::min(127, s_u8));
    }
    out_group_scale_u8 = static_cast<uint8_t>(s_u8);

    const float eff_scale = channel_scale * static_cast<float>(s_u8);
    const float inv_eff = eff_scale > 0.0f ? (1.0f / eff_scale) : 0.0f;

    const int words = group_size / 8;
    for (int w_idx = 0; w_idx < words; ++w_idx) {
        int8_t block[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int j = 0; j < 8; ++j) {
            const int k = w_idx * 8 + j;
            if (k < count) {
                int q = static_cast<int>(std::lround(weights[k] * inv_eff));
                block[j] = static_cast<int8_t>(std::max(-7, std::min(7, q)));
            }
        }
        out_marlin_words[w_idx] = marlin_pack_u32(block);
    }
}

inline QServeW4A8Matrix qserve_w4a8_quantize_matrix(const float * weights,
                                                    int rows,
                                                    int cols,
                                                    int group_size = 64) {
    QServeW4A8Matrix mat;
    if (rows <= 0 || cols <= 0 || weights == nullptr) {
        return mat;
    }
    group_size = std::max(8, ((group_size + 7) / 8) * 8);
    mat.rows = rows;
    mat.cols = cols;
    mat.group_size = group_size;
    mat.padded_cols = ((cols + group_size - 1) / group_size) * group_size;
    mat.num_groups = mat.padded_cols / group_size;

    mat.channel_scales.assign(static_cast<size_t>(rows), 0.0f);
    mat.group_scales_u8.assign(static_cast<size_t>(rows) * static_cast<size_t>(mat.num_groups), 0u);
    const int words_per_group = group_size / 8;
    const int words_per_row = mat.num_groups * words_per_group;
    mat.marlin_weights.assign(static_cast<size_t>(rows) * static_cast<size_t>(words_per_row), 0u);

    for (int r = 0; r < rows; ++r) {
        const float * row_ptr = weights + static_cast<size_t>(r) * static_cast<size_t>(cols);
        // Pass 1: find maximum raw group scale across the row -> Level-1 channel scale.
        float max_raw_group_scale = 0.0f;
        for (int g = 0; g < mat.num_groups; ++g) {
            const int k0 = g * group_size;
            const int valid = std::min(group_size, cols - k0);
            float max_abs = 0.0f;
            for (int k = 0; k < valid; ++k) {
                max_abs = std::max(max_abs, std::fabs(row_ptr[k0 + k]));
            }
            max_raw_group_scale = std::max(max_raw_group_scale, max_abs / 7.0f);
        }
        const float ch_scale = max_raw_group_scale > 0.0f ? (max_raw_group_scale / 127.0f) : 0.0f;
        mat.channel_scales[static_cast<size_t>(r)] = ch_scale;

        // Pass 2: progressive group quantization using ch_scale.
        for (int g = 0; g < mat.num_groups; ++g) {
            const int k0 = g * group_size;
            const int valid = std::min(group_size, cols - k0);
            uint8_t & gs_u8 = mat.group_scales_u8[static_cast<size_t>(r) * static_cast<size_t>(mat.num_groups) + static_cast<size_t>(g)];
            uint32_t * dst_words = mat.marlin_weights.data() +
                                   static_cast<size_t>(r) * static_cast<size_t>(words_per_row) +
                                   static_cast<size_t>(g) * static_cast<size_t>(words_per_group);
            qserve_w4a8_quantize_group(row_ptr + k0, valid, group_size, ch_scale, gs_u8, dst_words);
        }
    }
    return mat;
}

inline void qserve_w4a8_gemv(const QServeW4A8Matrix & mat,
                             const float * x,
                             float * out) {
    if (mat.rows <= 0 || mat.cols <= 0 || x == nullptr || out == nullptr) {
        return;
    }

    // Per-token (per-vector) symmetric int8 activation quantization.
    float max_abs_x = 0.0f;
    for (int k = 0; k < mat.cols; ++k) {
        max_abs_x = std::max(max_abs_x, std::fabs(x[k]));
    }
    const float x_scale = max_abs_x > 0.0f ? (max_abs_x / 127.0f) : 0.0f;
    const float inv_x_scale = x_scale > 0.0f ? (1.0f / x_scale) : 0.0f;

    std::vector<int8_t> qx(static_cast<size_t>(mat.padded_cols), 0);
    for (int k = 0; k < mat.cols; ++k) {
        int q = static_cast<int>(std::lround(x[k] * inv_x_scale));
        qx[static_cast<size_t>(k)] = static_cast<int8_t>(std::max(-127, std::min(127, q)));
    }

    const int words_per_group = mat.group_size / 8;
    const int words_per_row = mat.num_groups * words_per_group;

    for (int r = 0; r < mat.rows; ++r) {
        const uint32_t * row_words = mat.marlin_weights.data() + static_cast<size_t>(r) * static_cast<size_t>(words_per_row);
        const uint8_t * row_gs = mat.group_scales_u8.data() + static_cast<size_t>(r) * static_cast<size_t>(mat.num_groups);
        int64_t channel_acc = 0;

        for (int g = 0; g < mat.num_groups; ++g) {
            const uint8_t gs_u8 = row_gs[g];
            if (gs_u8 == 0u) {
                continue;
            }
            const int8_t * qx_grp = qx.data() + static_cast<size_t>(g) * static_cast<size_t>(mat.group_size);
            const uint32_t * w_grp = row_words + static_cast<size_t>(g) * static_cast<size_t>(words_per_group);
            int32_t group_dot = 0;
            for (int w_idx = 0; w_idx < words_per_group; ++w_idx) {
                int8_t w8[8];
                marlin_unpack_u32(w_grp[w_idx], w8);
                const int8_t * x8 = qx_grp + w_idx * 8;
                group_dot += static_cast<int32_t>(w8[0]) * static_cast<int32_t>(x8[0]) +
                             static_cast<int32_t>(w8[1]) * static_cast<int32_t>(x8[1]) +
                             static_cast<int32_t>(w8[2]) * static_cast<int32_t>(x8[2]) +
                             static_cast<int32_t>(w8[3]) * static_cast<int32_t>(x8[3]) +
                             static_cast<int32_t>(w8[4]) * static_cast<int32_t>(x8[4]) +
                             static_cast<int32_t>(w8[5]) * static_cast<int32_t>(x8[5]) +
                             static_cast<int32_t>(w8[6]) * static_cast<int32_t>(x8[6]) +
                             static_cast<int32_t>(w8[7]) * static_cast<int32_t>(x8[7]);
            }
            // Progressive Level-2 integer group-to-channel scaling.
            channel_acc += static_cast<int64_t>(gs_u8) * static_cast<int64_t>(group_dot);
        }
        // Fused Level-1 channel + activation scale epilogue.
        out[r] = (mat.channel_scales[static_cast<size_t>(r)] * x_scale) * static_cast<float>(channel_acc);
    }
}

inline std::vector<float> qserve_w4a8_gemv(const QServeW4A8Matrix & mat,
                                           const std::vector<float> & x) {
    std::vector<float> out(static_cast<size_t>(mat.rows), 0.0f);
    qserve_w4a8_gemv(mat, x.data(), out.data());
    return out;
}

} // namespace photon_lowbit

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif
