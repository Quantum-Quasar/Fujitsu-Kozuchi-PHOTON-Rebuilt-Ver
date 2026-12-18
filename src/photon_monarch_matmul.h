#pragma once

// Monarch / Butterfly Structured O(d * sqrt(d)) Linear Projections
// Reference:
//   Dao et al., "Monarch: Expressive Structured Matrices for Efficient and
//   Accurate Training", ICML 2022.
//   Fu et al., "Monarch Mixer: A Simple Sub-Quadratic GEMM-Based Architecture",
//   NeurIPS 2023.
//
// Opt-in header-only C++17 operator for PHOTON sidecar projections.
// Factorizes a linear map W in R^{d_out x d_in} (with d_in = b1 * b2 and
// d_out = c1 * c2; square case d = b1 * b2, c1 = b1, c2 = b2) as:
//
//     y = P L P^T R x
//
// where:
//   - R has b1 blocks R^(i) in R^{c2 x b2} (stored as [b1, c2, b2] row-major)
//   - P^T transposes (b1, c2) -> (c2, b1)
//   - L has c2 blocks L^(k) in R^{c1 x b1} (stored as [c2, c1, b1] row-major)
//   - P transposes (c2, c1) -> (c1, c2)
//
// Entry-wise: W[m * c2 + k, i * b2 + j] = L[k, m, i] * R[i, k, j].
// For square d = b1 * b2 with b1 = b2 = sqrt(d), parameters and FLOPs drop
// from O(d^2) to O(d * (b1 + b2)) = O(d * sqrt(d)).

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

#if defined(__AVX512F__)
#include <immintrin.h>
#endif

namespace photon {
namespace monarch {

inline constexpr bool avx512_enabled() noexcept {
#if defined(__AVX512F__)
    return true;
#else
    return false;
#endif
}

struct MonarchConfig {
    int b1 = 0;  // Input outer block count (d_in = b1 * b2)
    int b2 = 0;  // Input inner block size
    int c1 = 0;  // Output outer block count (d_out = c1 * c2)
    int c2 = 0;  // Output inner block size

    MonarchConfig() = default;

    // Square d = b1 * b2 convenience constructor.
    MonarchConfig(int b1_, int b2_) : b1(b1_), b2(b2_), c1(b1_), c2(b2_) {
        validate();
    }

    // General rectangular constructor: d_in = b1 * b2, d_out = c1 * c2.
    MonarchConfig(int b1_, int b2_, int c1_, int c2_)
        : b1(b1_), b2(b2_), c1(c1_), c2(c2_) {
        validate();
    }

    void validate() const {
        if (b1 <= 0 || b2 <= 0 || c1 <= 0 || c2 <= 0) {
            throw std::invalid_argument("MonarchConfig dimensions must be positive");
        }
    }

    int d_in() const noexcept { return b1 * b2; }
    int d_out() const noexcept { return c1 * c2; }

    size_t r_size() const noexcept {
        return static_cast<size_t>(b1) * static_cast<size_t>(c2) * static_cast<size_t>(b2);
    }

    size_t l_size() const noexcept {
        return static_cast<size_t>(c2) * static_cast<size_t>(c1) * static_cast<size_t>(b1);
    }

    size_t param_count() const noexcept { return r_size() + l_size(); }

    // Multiply-add FLOP count (2 FLOPs per MAC).
    size_t flop_count() const noexcept { return 2u * param_count(); }

    size_t dense_param_count() const noexcept {
        return static_cast<size_t>(d_out()) * static_cast<size_t>(d_in());
    }

    size_t dense_flop_count() const noexcept { return 2u * dense_param_count(); }
};

// Zero-allocation reusable scratch workspace for Monarch matvec / GEMM / chains.
struct MonarchWorkspace {
    std::vector<float> u_t;   // Transposed intermediate P^T R x, size >= tile * c2 * b1
    std::vector<float> ping;  // Stage ping buffer for multi-stage chains
    std::vector<float> pong;  // Stage pong buffer for multi-stage chains

    void ensure(size_t u_t_elems, size_t stage_elems = 0) {
        if (u_t.size() < u_t_elems) {
            u_t.resize(u_t_elems);
        }
        if (stage_elems > 0) {
            if (ping.size() < stage_elems) {
                ping.resize(stage_elems);
            }
            if (pong.size() < stage_elems) {
                pong.resize(stage_elems);
            }
        }
    }
};

namespace detail {

inline float dot_scalar(const float * a, const float * b, int n) noexcept {
    float s0 = 0.0f;
    float s1 = 0.0f;
    float s2 = 0.0f;
    float s3 = 0.0f;
    int j = 0;
    for (; j + 3 < n; j += 4) {
        s0 += a[j] * b[j];
        s1 += a[j + 1] * b[j + 1];
        s2 += a[j + 2] * b[j + 2];
        s3 += a[j + 3] * b[j + 3];
    }
    float sum = (s0 + s1) + (s2 + s3);
    for (; j < n; ++j) {
        sum += a[j] * b[j];
    }
    return sum;
}

#if defined(__AVX512F__)

inline float hsum512_ps(__m512 v) noexcept {
    // Warning-free horizontal sum across all 16 lanes (avoids GCC 12
    // avx512fintrin.h _mm*_undefined_* spurious -Wmaybe-uninitialized under -Werror).
    alignas(64) float lanes[16];
    _mm512_store_ps(lanes, v);
    const float a0 = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    const float a1 = (lanes[4] + lanes[5]) + (lanes[6] + lanes[7]);
    const float a2 = (lanes[8] + lanes[9]) + (lanes[10] + lanes[11]);
    const float a3 = (lanes[12] + lanes[13]) + (lanes[14] + lanes[15]);
    return (a0 + a1) + (a2 + a3);
}

inline float dot_avx512(const float * a, const float * b, int n) noexcept {
    __m512 acc = _mm512_setzero_ps();
    int j = 0;
    for (; j + 16 <= n; j += 16) {
        __m512 va = _mm512_loadu_ps(a + j);
        __m512 vb = _mm512_loadu_ps(b + j);
        acc = _mm512_fmadd_ps(va, vb, acc);
    }
    const int rem = n - j;
    if (rem > 0) {
        const __mmask16 mask = static_cast<__mmask16>((1u << rem) - 1u);
        __m512 va = _mm512_maskz_loadu_ps(mask, a + j);
        __m512 vb = _mm512_maskz_loadu_ps(mask, b + j);
        acc = _mm512_fmadd_ps(va, vb, acc);
    }
    return hsum512_ps(acc);
}

// Compute 4 dot products sharing vector x against 4 consecutive rows of M
// (stride = n) to keep x resident in ZMM registers and hide FMA latency.
inline void dot4_avx512(const float * m0,
                        const float * m1,
                        const float * m2,
                        const float * m3,
                        const float * x,
                        int n,
                        float & out0,
                        float & out1,
                        float & out2,
                        float & out3) noexcept {
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    __m512 acc2 = _mm512_setzero_ps();
    __m512 acc3 = _mm512_setzero_ps();
    int j = 0;
    for (; j + 16 <= n; j += 16) {
        const __m512 vx = _mm512_loadu_ps(x + j);
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(m0 + j), vx, acc0);
        acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(m1 + j), vx, acc1);
        acc2 = _mm512_fmadd_ps(_mm512_loadu_ps(m2 + j), vx, acc2);
        acc3 = _mm512_fmadd_ps(_mm512_loadu_ps(m3 + j), vx, acc3);
    }
    const int rem = n - j;
    if (rem > 0) {
        const __mmask16 mask = static_cast<__mmask16>((1u << rem) - 1u);
        const __m512 vx = _mm512_maskz_loadu_ps(mask, x + j);
        acc0 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(mask, m0 + j), vx, acc0);
        acc1 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(mask, m1 + j), vx, acc1);
        acc2 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(mask, m2 + j), vx, acc2);
        acc3 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(mask, m3 + j), vx, acc3);
    }
    out0 = hsum512_ps(acc0);
    out1 = hsum512_ps(acc1);
    out2 = hsum512_ps(acc2);
    out3 = hsum512_ps(acc3);
}

// Compute 1 weight row against 4 batch input vectors simultaneously,
// amortizing weight loads by 4x during batched GEMM.
inline void dot_1w_4x_avx512(const float * w,
                             const float * x0,
                             const float * x1,
                             const float * x2,
                             const float * x3,
                             int n,
                             float & out0,
                             float & out1,
                             float & out2,
                             float & out3) noexcept {
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    __m512 acc2 = _mm512_setzero_ps();
    __m512 acc3 = _mm512_setzero_ps();
    int j = 0;
    for (; j + 16 <= n; j += 16) {
        const __m512 vw = _mm512_loadu_ps(w + j);
        acc0 = _mm512_fmadd_ps(vw, _mm512_loadu_ps(x0 + j), acc0);
        acc1 = _mm512_fmadd_ps(vw, _mm512_loadu_ps(x1 + j), acc1);
        acc2 = _mm512_fmadd_ps(vw, _mm512_loadu_ps(x2 + j), acc2);
        acc3 = _mm512_fmadd_ps(vw, _mm512_loadu_ps(x3 + j), acc3);
    }
    const int rem = n - j;
    if (rem > 0) {
        const __mmask16 mask = static_cast<__mmask16>((1u << rem) - 1u);
        const __m512 vw = _mm512_maskz_loadu_ps(mask, w + j);
        acc0 = _mm512_fmadd_ps(vw, _mm512_maskz_loadu_ps(mask, x0 + j), acc0);
        acc1 = _mm512_fmadd_ps(vw, _mm512_maskz_loadu_ps(mask, x1 + j), acc1);
        acc2 = _mm512_fmadd_ps(vw, _mm512_maskz_loadu_ps(mask, x2 + j), acc2);
        acc3 = _mm512_fmadd_ps(vw, _mm512_maskz_loadu_ps(mask, x3 + j), acc3);
    }
    out0 = hsum512_ps(acc0);
    out1 = hsum512_ps(acc1);
    out2 = hsum512_ps(acc2);
    out3 = hsum512_ps(acc3);
}

#endif  // __AVX512F__

}  // namespace detail

// Fair dense matvec baseline (AVX-512 FMA when available, scalar fallback otherwise).
inline void dense_matvec(const float * W,
                         const float * x,
                         float * y,
                         int d_out,
                         int d_in) noexcept {
#if defined(__AVX512F__)
    int row = 0;
    for (; row + 4 <= d_out; row += 4) {
        const float * w0 = W + static_cast<size_t>(row) * d_in;
        const float * w1 = w0 + d_in;
        const float * w2 = w1 + d_in;
        const float * w3 = w2 + d_in;
        detail::dot4_avx512(w0, w1, w2, w3, x, d_in,
                            y[row], y[row + 1], y[row + 2], y[row + 3]);
    }
    for (; row < d_out; ++row) {
        y[row] = detail::dot_avx512(W + static_cast<size_t>(row) * d_in, x, d_in);
    }
#else
    for (int row = 0; row < d_out; ++row) {
        y[row] = detail::dot_scalar(W + static_cast<size_t>(row) * d_in, x, d_in);
    }
#endif
}

// Fair dense batched GEMM baseline: Y[b, :] = W * X[b, :] for b in [0, batch_size).
inline void dense_gemm(const float * W,
                       const float * X,
                       float * Y,
                       int batch_size,
                       int d_out,
                       int d_in) noexcept {
#if defined(__AVX512F__)
    int b = 0;
    for (; b + 4 <= batch_size; b += 4) {
        const float * x0 = X + static_cast<size_t>(b) * d_in;
        const float * x1 = x0 + d_in;
        const float * x2 = x1 + d_in;
        const float * x3 = x2 + d_in;
        float * y0 = Y + static_cast<size_t>(b) * d_out;
        float * y1 = y0 + d_out;
        float * y2 = y1 + d_out;
        float * y3 = y2 + d_out;
        for (int row = 0; row < d_out; ++row) {
            const float * w = W + static_cast<size_t>(row) * d_in;
            detail::dot_1w_4x_avx512(w, x0, x1, x2, x3, d_in,
                                     y0[row], y1[row], y2[row], y3[row]);
        }
    }
    for (; b < batch_size; ++b) {
        dense_matvec(W, X + static_cast<size_t>(b) * d_in,
                     Y + static_cast<size_t>(b) * d_out, d_out, d_in);
    }
#else
    for (int b = 0; b < batch_size; ++b) {
        dense_matvec(W, X + static_cast<size_t>(b) * d_in,
                     Y + static_cast<size_t>(b) * d_out, d_out, d_in);
    }
#endif
}

// Single-stage Monarch matrix: y = P L P^T R x.
struct MonarchMatrix {
    MonarchConfig cfg;
    std::vector<float> R;  // [b1, c2, b2] row-major
    std::vector<float> L;  // [c2, c1, b1] row-major

    MonarchMatrix() = default;

    explicit MonarchMatrix(const MonarchConfig & config)
        : cfg(config), R(config.r_size(), 0.0f), L(config.l_size(), 0.0f) {}

    MonarchMatrix(const MonarchConfig & config,
                  std::vector<float> r_weights,
                  std::vector<float> l_weights)
        : cfg(config), R(std::move(r_weights)), L(std::move(l_weights)) {
        cfg.validate();
        if (R.size() != cfg.r_size() || L.size() != cfg.l_size()) {
            throw std::invalid_argument("MonarchMatrix weight buffer size mismatch");
        }
    }

    // Clean scalar reference implementation (zero heap allocation if ws is sized).
    void matvec_scalar(const float * x,
                       float * y,
                       MonarchWorkspace & ws,
                       bool accumulate = false) const {
        const int b1 = cfg.b1;
        const int b2 = cfg.b2;
        const int c1 = cfg.c1;
        const int c2 = cfg.c2;
        const size_t mid_size = static_cast<size_t>(c2) * static_cast<size_t>(b1);
        ws.ensure(mid_size);
        float * u_t = ws.u_t.data();

        // Step 1: u_t[k, i] = sum_j R[i, k, j] * x[i, j]  (fused R * x and P^T)
        for (int i = 0; i < b1; ++i) {
            const float * xi = x + static_cast<size_t>(i) * b2;
            const float * Ri = R.data() + static_cast<size_t>(i) * c2 * b2;
            for (int k = 0; k < c2; ++k) {
                u_t[static_cast<size_t>(k) * b1 + i] =
                    detail::dot_scalar(Ri + static_cast<size_t>(k) * b2, xi, b2);
            }
        }

        // Step 2: y[m, k] = sum_i L[k, m, i] * u_t[k, i]  (fused L * u_t and P)
        for (int k = 0; k < c2; ++k) {
            const float * uk = u_t + static_cast<size_t>(k) * b1;
            const float * Lk = L.data() + static_cast<size_t>(k) * c1 * b1;
            for (int m = 0; m < c1; ++m) {
                const float val =
                    detail::dot_scalar(Lk + static_cast<size_t>(m) * b1, uk, b1);
                float & dst = y[static_cast<size_t>(m) * c2 + k];
                dst = accumulate ? (dst + val) : val;
            }
        }
    }

    // AVX-512 FMA vectorized block-GEMV with automatic scalar fallback.
    void matvec(const float * x,
                float * y,
                MonarchWorkspace & ws,
                bool accumulate = false) const {
#if defined(__AVX512F__)
        const int b1 = cfg.b1;
        const int b2 = cfg.b2;
        const int c1 = cfg.c1;
        const int c2 = cfg.c2;
        const size_t mid_size = static_cast<size_t>(c2) * static_cast<size_t>(b1);
        ws.ensure(mid_size);
        float * u_t = ws.u_t.data();

        // Step 1: fused R * x + P^T with 4-row unrolling per block.
        for (int i = 0; i < b1; ++i) {
            const float * xi = x + static_cast<size_t>(i) * b2;
            const float * Ri = R.data() + static_cast<size_t>(i) * c2 * b2;
            int k = 0;
            for (; k + 4 <= c2; k += 4) {
                const float * r0 = Ri + static_cast<size_t>(k) * b2;
                const float * r1 = r0 + b2;
                const float * r2 = r1 + b2;
                const float * r3 = r2 + b2;
                float v0, v1, v2, v3;
                detail::dot4_avx512(r0, r1, r2, r3, xi, b2, v0, v1, v2, v3);
                u_t[static_cast<size_t>(k) * b1 + i] = v0;
                u_t[static_cast<size_t>(k + 1) * b1 + i] = v1;
                u_t[static_cast<size_t>(k + 2) * b1 + i] = v2;
                u_t[static_cast<size_t>(k + 3) * b1 + i] = v3;
            }
            for (; k < c2; ++k) {
                u_t[static_cast<size_t>(k) * b1 + i] =
                    detail::dot_avx512(Ri + static_cast<size_t>(k) * b2, xi, b2);
            }
        }

        // Step 2: fused L * u_t + P with 4-row unrolling per block.
        for (int k = 0; k < c2; ++k) {
            const float * uk = u_t + static_cast<size_t>(k) * b1;
            const float * Lk = L.data() + static_cast<size_t>(k) * c1 * b1;
            int m = 0;
            if (!accumulate) {
                for (; m + 4 <= c1; m += 4) {
                    const float * l0 = Lk + static_cast<size_t>(m) * b1;
                    const float * l1 = l0 + b1;
                    const float * l2 = l1 + b1;
                    const float * l3 = l2 + b1;
                    float v0, v1, v2, v3;
                    detail::dot4_avx512(l0, l1, l2, l3, uk, b1, v0, v1, v2, v3);
                    y[static_cast<size_t>(m) * c2 + k] = v0;
                    y[static_cast<size_t>(m + 1) * c2 + k] = v1;
                    y[static_cast<size_t>(m + 2) * c2 + k] = v2;
                    y[static_cast<size_t>(m + 3) * c2 + k] = v3;
                }
                for (; m < c1; ++m) {
                    y[static_cast<size_t>(m) * c2 + k] =
                        detail::dot_avx512(Lk + static_cast<size_t>(m) * b1, uk, b1);
                }
            } else {
                for (; m + 4 <= c1; m += 4) {
                    const float * l0 = Lk + static_cast<size_t>(m) * b1;
                    const float * l1 = l0 + b1;
                    const float * l2 = l1 + b1;
                    const float * l3 = l2 + b1;
                    float v0, v1, v2, v3;
                    detail::dot4_avx512(l0, l1, l2, l3, uk, b1, v0, v1, v2, v3);
                    y[static_cast<size_t>(m) * c2 + k] += v0;
                    y[static_cast<size_t>(m + 1) * c2 + k] += v1;
                    y[static_cast<size_t>(m + 2) * c2 + k] += v2;
                    y[static_cast<size_t>(m + 3) * c2 + k] += v3;
                }
                for (; m < c1; ++m) {
                    y[static_cast<size_t>(m) * c2 + k] +=
                        detail::dot_avx512(Lk + static_cast<size_t>(m) * b1, uk, b1);
                }
            }
        }
#else
        matvec_scalar(x, y, ws, accumulate);
#endif
    }

    void gemm_scalar(const float * X,
                     float * Y,
                     int batch_size,
                     MonarchWorkspace & ws,
                     bool accumulate = false) const {
        const size_t din = static_cast<size_t>(cfg.d_in());
        const size_t dout = static_cast<size_t>(cfg.d_out());
        for (int b = 0; b < batch_size; ++b) {
            matvec_scalar(X + static_cast<size_t>(b) * din,
                          Y + static_cast<size_t>(b) * dout,
                          ws, accumulate);
        }
    }

    // Batched GEMM: Y[b, :] = P L P^T R X[b, :] for b in [0, batch_size).
    // Tiles 4 batch rows at a time on AVX-512 to reuse R and L weights in registers.
    void gemm(const float * X,
              float * Y,
              int batch_size,
              MonarchWorkspace & ws,
              bool accumulate = false) const {
#if defined(__AVX512F__)
        const int b1 = cfg.b1;
        const int b2 = cfg.b2;
        const int c1 = cfg.c1;
        const int c2 = cfg.c2;
        const size_t din = static_cast<size_t>(cfg.d_in());
        const size_t dout = static_cast<size_t>(cfg.d_out());
        const size_t mid_size = static_cast<size_t>(c2) * static_cast<size_t>(b1);
        ws.ensure(4u * mid_size);

        float * u0 = ws.u_t.data();
        float * u1 = u0 + mid_size;
        float * u2 = u1 + mid_size;
        float * u3 = u2 + mid_size;

        int b = 0;
        for (; b + 4 <= batch_size; b += 4) {
            const float * X0 = X + static_cast<size_t>(b) * din;
            const float * X1 = X0 + din;
            const float * X2 = X1 + din;
            const float * X3 = X2 + din;

            // Step 1: 4-way batch-tiled R * X + P^T
            for (int i = 0; i < b1; ++i) {
                const size_t x_off = static_cast<size_t>(i) * b2;
                const float * x0 = X0 + x_off;
                const float * x1 = X1 + x_off;
                const float * x2 = X2 + x_off;
                const float * x3 = X3 + x_off;
                const float * Ri = R.data() + static_cast<size_t>(i) * c2 * b2;
                for (int k = 0; k < c2; ++k) {
                    const float * rk = Ri + static_cast<size_t>(k) * b2;
                    const size_t u_idx = static_cast<size_t>(k) * b1 + i;
                    detail::dot_1w_4x_avx512(rk, x0, x1, x2, x3, b2,
                                             u0[u_idx], u1[u_idx], u2[u_idx], u3[u_idx]);
                }
            }

            // Step 2: 4-way batch-tiled L * U^T + P
            float * Y0 = Y + static_cast<size_t>(b) * dout;
            float * Y1 = Y0 + dout;
            float * Y2 = Y1 + dout;
            float * Y3 = Y2 + dout;
            for (int k = 0; k < c2; ++k) {
                const size_t u_off = static_cast<size_t>(k) * b1;
                const float * uk0 = u0 + u_off;
                const float * uk1 = u1 + u_off;
                const float * uk2 = u2 + u_off;
                const float * uk3 = u3 + u_off;
                const float * Lk = L.data() + static_cast<size_t>(k) * c1 * b1;
                for (int m = 0; m < c1; ++m) {
                    const float * lm = Lk + static_cast<size_t>(m) * b1;
                    float v0, v1, v2, v3;
                    detail::dot_1w_4x_avx512(lm, uk0, uk1, uk2, uk3, b1,
                                             v0, v1, v2, v3);
                    const size_t y_idx = static_cast<size_t>(m) * c2 + k;
                    if (!accumulate) {
                        Y0[y_idx] = v0;
                        Y1[y_idx] = v1;
                        Y2[y_idx] = v2;
                        Y3[y_idx] = v3;
                    } else {
                        Y0[y_idx] += v0;
                        Y1[y_idx] += v1;
                        Y2[y_idx] += v2;
                        Y3[y_idx] += v3;
                    }
                }
            }
        }

        for (; b < batch_size; ++b) {
            matvec(X + static_cast<size_t>(b) * din,
                   Y + static_cast<size_t>(b) * dout,
                   ws, accumulate);
        }
#else
        gemm_scalar(X, Y, batch_size, ws, accumulate);
#endif
    }

    // Exact dense materialization W = P L P^T R in row-major [d_out, d_in].
    // W[m * c2 + k, i * b2 + j] = L[k, m, i] * R[i, k, j].
    std::vector<float> materialize_dense() const {
        const int b1 = cfg.b1;
        const int b2 = cfg.b2;
        const int c1 = cfg.c1;
        const int c2 = cfg.c2;
        const int din = cfg.d_in();
        const int dout = cfg.d_out();
        std::vector<float> W(static_cast<size_t>(dout) * static_cast<size_t>(din), 0.0f);
        for (int k = 0; k < c2; ++k) {
            for (int m = 0; m < c1; ++m) {
                const int row = m * c2 + k;
                float * w_row = W.data() + static_cast<size_t>(row) * din;
                const float * l_km = L.data() + (static_cast<size_t>(k) * c1 + m) * b1;
                for (int i = 0; i < b1; ++i) {
                    const float l_val = l_km[i];
                    const float * r_ik = R.data() + (static_cast<size_t>(i) * c2 + k) * b2;
                    float * dst = w_row + static_cast<size_t>(i) * b2;
                    for (int j = 0; j < b2; ++j) {
                        dst[j] = l_val * r_ik[j];
                    }
                }
            }
        }
        return W;
    }
};

// Multi-stage Monarch chain: y = M_{K-1} (... (M_1 (M_0 x)) ...).
struct MonarchChain {
    std::vector<MonarchMatrix> stages;

    void add_stage(MonarchMatrix stage) {
        if (!stages.empty()) {
            if (stages.back().cfg.d_out() != stage.cfg.d_in()) {
                throw std::invalid_argument("MonarchChain stage dimension mismatch");
            }
        }
        stages.push_back(std::move(stage));
    }

    int d_in() const {
        if (stages.empty()) {
            throw std::logic_error("MonarchChain has no stages");
        }
        return stages.front().cfg.d_in();
    }

    int d_out() const {
        if (stages.empty()) {
            throw std::logic_error("MonarchChain has no stages");
        }
        return stages.back().cfg.d_out();
    }

    size_t param_count() const noexcept {
        size_t total = 0;
        for (const auto & s : stages) {
            total += s.cfg.param_count();
        }
        return total;
    }

    size_t flop_count() const noexcept {
        size_t total = 0;
        for (const auto & s : stages) {
            total += s.cfg.flop_count();
        }
        return total;
    }

    void matvec(const float * x, float * y, MonarchWorkspace & ws) const {
        if (stages.empty()) {
            throw std::logic_error("MonarchChain has no stages");
        }
        if (stages.size() == 1) {
            stages[0].matvec(x, y, ws, false);
            return;
        }
        size_t max_dim = 0;
        for (const auto & s : stages) {
            max_dim = std::max(max_dim, static_cast<size_t>(s.cfg.d_out()));
        }
        ws.ensure(0, max_dim);

        const float * cur = x;
        for (size_t idx = 0; idx < stages.size(); ++idx) {
            const bool last = (idx + 1 == stages.size());
            float * dst = last ? y : ((idx % 2 == 0) ? ws.ping.data() : ws.pong.data());
            stages[idx].matvec(cur, dst, ws, false);
            cur = dst;
        }
    }

    void gemm(const float * X, float * Y, int batch_size, MonarchWorkspace & ws) const {
        if (stages.empty()) {
            throw std::logic_error("MonarchChain has no stages");
        }
        if (stages.size() == 1) {
            stages[0].gemm(X, Y, batch_size, ws, false);
            return;
        }
        size_t max_dim = 0;
        for (const auto & s : stages) {
            max_dim = std::max(max_dim, static_cast<size_t>(s.cfg.d_out()));
        }
        ws.ensure(0, static_cast<size_t>(batch_size) * max_dim);

        const float * cur = X;
        for (size_t idx = 0; idx < stages.size(); ++idx) {
            const bool last = (idx + 1 == stages.size());
            float * dst = last ? Y : ((idx % 2 == 0) ? ws.ping.data() : ws.pong.data());
            stages[idx].gemm(cur, dst, batch_size, ws, false);
            cur = dst;
        }
    }

    // Exact dense product W = W_{K-1} * ... * W_0 in row-major [d_out, d_in].
    std::vector<float> materialize_dense() const {
        if (stages.empty()) {
            throw std::logic_error("MonarchChain has no stages");
        }
        std::vector<float> acc = stages[0].materialize_dense();
        int cur_rows = stages[0].cfg.d_out();
        const int cols = stages[0].cfg.d_in();
        for (size_t idx = 1; idx < stages.size(); ++idx) {
            const std::vector<float> Wk = stages[idx].materialize_dense();
            const int next_rows = stages[idx].cfg.d_out();
            std::vector<float> next(static_cast<size_t>(next_rows) * cols, 0.0f);
            for (int r = 0; r < next_rows; ++r) {
                for (int t = 0; t < cur_rows; ++t) {
                    const float w_rt = Wk[static_cast<size_t>(r) * cur_rows + t];
                    const float * acc_t = acc.data() + static_cast<size_t>(t) * cols;
                    float * next_r = next.data() + static_cast<size_t>(r) * cols;
                    for (int c = 0; c < cols; ++c) {
                        next_r[c] += w_rt * acc_t[c];
                    }
                }
            }
            acc = std::move(next);
            cur_rows = next_rows;
        }
        return acc;
    }
};

// Rank-r sum of Monarch matrices: y = sum_{s=0}^{r-1} P L_s P^T R_s x.
// Matches the exact top-r Block-SVD projection from Dao et al. Theorem 1.
struct MonarchRankR {
    std::vector<MonarchMatrix> components;

    void add_component(MonarchMatrix comp) {
        if (!components.empty()) {
            const auto & ref = components.front().cfg;
            if (comp.cfg.d_in() != ref.d_in() || comp.cfg.d_out() != ref.d_out()) {
                throw std::invalid_argument("MonarchRankR component dimension mismatch");
            }
        }
        components.push_back(std::move(comp));
    }

    size_t param_count() const noexcept {
        size_t total = 0;
        for (const auto & c : components) {
            total += c.cfg.param_count();
        }
        return total;
    }

    size_t flop_count() const noexcept {
        size_t total = 0;
        for (const auto & c : components) {
            total += c.cfg.flop_count();
        }
        return total;
    }

    void matvec(const float * x, float * y, MonarchWorkspace & ws) const {
        if (components.empty()) {
            throw std::logic_error("MonarchRankR has no components");
        }
        for (size_t s = 0; s < components.size(); ++s) {
            components[s].matvec(x, y, ws, /*accumulate=*/s > 0);
        }
    }

    void gemm(const float * X, float * Y, int batch_size, MonarchWorkspace & ws) const {
        if (components.empty()) {
            throw std::logic_error("MonarchRankR has no components");
        }
        for (size_t s = 0; s < components.size(); ++s) {
            components[s].gemm(X, Y, batch_size, ws, /*accumulate=*/s > 0);
        }
    }

    std::vector<float> materialize_dense() const {
        if (components.empty()) {
            throw std::logic_error("MonarchRankR has no components");
        }
        std::vector<float> W = components[0].materialize_dense();
        for (size_t s = 1; s < components.size(); ++s) {
            const std::vector<float> Ws = components[s].materialize_dense();
            for (size_t i = 0; i < W.size(); ++i) {
                W[i] += Ws[i];
            }
        }
        return W;
    }
};

}  // namespace monarch
}  // namespace photon
