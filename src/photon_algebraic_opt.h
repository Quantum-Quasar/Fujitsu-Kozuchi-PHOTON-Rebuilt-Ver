#pragma once

// Formal Algebraic & Symbolic Redundancy Elimination primitives for PHOTON.
//
// Every transformation in this header is a provably exact algebraic identity
// over the reals (zero approximation; FP32 error bounded solely by floating-
// point associativity, verified < 1e-6 via symbolic + randomized differential
// proofs in tests/test_w1_02_algebraic_cse.py):
//
//   1. Offline RMSNorm Scale Folding & Scalar Pulling:
//        W @ (gamma * x / rms(x)) == (1 / rms(x)) * ((W * diag(gamma)) @ x)
//      Folds static gamma into W once at load time, eliminating the O(d)
//      read+write pass over (gamma * x / rms(x)) and hoisting 1 / rms(x) from
//      O(d) into an O(r) post-scale.
//
//   2. Two-Stream Block-Partitioned RMSNorm Pulling + Output Scale Hoisting:
//        h_rms * W_up @ silu(W_down @ [h / h_rms; e / e_rms])
//          == W_up @ (h_rms * silu((1/h_rms)*(W_h @ h) + (1/e_rms)*(W_e @ e)))
//      Eliminates the 2*d concatenation buffer, 2*d divisions, and (steps*d - r)
//      scalar multiplications.
//
//   3. Associative Matrix-Chain Reordering:
//        A @ (B @ x)  vs.  (A @ B) @ x   for A:[m,k], B:[k,n], x:[n]
//      Selects exact minimum-FLOP parenthesization: m*n < k*(m + n).
//
//   4. Single-Pass Online Softmax + Weighted Value Fusion (Milakov-Gimelshein):
//        sum_i softmax(l)_i * x_i
//      Fuses max-finding, exp, normalizer accumulation, and weighted embedding
//      reduction into a single streaming pass over the chunk with O(1) extra
//      state per head, eliminating intermediate logit/row buffers and 2 passes.
//
//   5. Single-Pass Online Log-Sum-Exp:
//        log(sum_i exp(z_i)) == m + log(d)
//      Eliminates the second full-vocabulary pass in NLL / token-score paths.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace photon_alg {

// ---------------------------------------------------------------------------
// 1. Auto-vectorizable dot product and RMS helpers
// ---------------------------------------------------------------------------

inline float dot_f32(const float * a, const float * b, int n) {
    float s0 = 0.0f;
    float s1 = 0.0f;
    float s2 = 0.0f;
    float s3 = 0.0f;
    int i = 0;
    for (; i + 3 < n; i += 4) {
        s0 += a[i + 0] * b[i + 0];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
    }
    float tail = (s0 + s1) + (s2 + s3);
    for (; i < n; ++i) {
        tail += a[i] * b[i];
    }
    return tail;
}

inline std::pair<float, float> rms_and_inv_f32(const float * x, int n, float eps = 1.0e-6f) {
    double sq = 0.0;
    for (int i = 0; i < n; ++i) {
        const double v = static_cast<double>(x[i]);
        sq += v * v;
    }
    const float r = std::max(static_cast<float>(std::sqrt(sq / static_cast<double>(n))), eps);
    return {r, 1.0f / r};
}

inline float rms_inv_f32(const float * x, int n, float eps = 1.0e-6f) {
    return rms_and_inv_f32(x, n, eps).second;
}

inline std::vector<float> gemv_f32(const float * W, int out_rows, int in_cols, const float * x) {
    std::vector<float> out(static_cast<size_t>(out_rows));
    for (int r = 0; r < out_rows; ++r) {
        out[r] = dot_f32(W + static_cast<size_t>(r) * in_cols, x, in_cols);
    }
    return out;
}

inline std::vector<float> gemv_scaled_f32(const float * W, int out_rows, int in_cols,
                                          const float * x, float alpha) {
    std::vector<float> out(static_cast<size_t>(out_rows));
    for (int r = 0; r < out_rows; ++r) {
        out[r] = dot_f32(W + static_cast<size_t>(r) * in_cols, x, in_cols) * alpha;
    }
    return out;
}

inline std::vector<float> scale_matrix_copy(const std::vector<float> & src, float alpha) {
    std::vector<float> dst(src.size());
    for (size_t i = 0; i < src.size(); ++i) {
        dst[i] = src[i] * alpha;
    }
    return dst;
}

// ---------------------------------------------------------------------------
// 2. Offline RMSNorm Scale Folding: W_folded[:, j] = W[:, j] * gamma[j]
// ---------------------------------------------------------------------------

inline std::vector<float> fold_rmsnorm_weights(const float * W, const float * gamma,
                                               int out_rows, int in_cols) {
    std::vector<float> folded(static_cast<size_t>(out_rows) * in_cols);
    for (int r = 0; r < out_rows; ++r) {
        const float * src = W + static_cast<size_t>(r) * in_cols;
        float * dst = folded.data() + static_cast<size_t>(r) * in_cols;
        for (int j = 0; j < in_cols; ++j) {
            dst[j] = src[j] * gamma[j];
        }
    }
    return folded;
}

// Computes y = W @ (gamma * x / max(rms(x), eps)) using pre-folded W_folded.
// Eliminates O(d) gamma*x/rms(x) write+read pass and hoists 1/rms(x) to O(r).
inline void rmsnorm_folded_gemv(const float * W_folded, int out_rows, int in_cols,
                                const float * x, float * out, float eps = 1.0e-6f) {
    const float inv_rms = rms_inv_f32(x, in_cols, eps);
    for (int r = 0; r < out_rows; ++r) {
        out[r] = dot_f32(W_folded + static_cast<size_t>(r) * in_cols, x, in_cols) * inv_rms;
    }
}

inline std::vector<float> rmsnorm_folded_gemv(const std::vector<float> & W_folded,
                                              int out_rows, int in_cols,
                                              const float * x, float eps = 1.0e-6f) {
    std::vector<float> out(static_cast<size_t>(out_rows));
    rmsnorm_folded_gemv(W_folded.data(), out_rows, in_cols, x, out.data(), eps);
    return out;
}

// ---------------------------------------------------------------------------
// 3. Associative Matrix-Chain Reordering: A:[m,k], B:[k,n], x:[n]
// ---------------------------------------------------------------------------

// Returns true iff precomputing C = A @ B and evaluating C @ x performs
// strictly fewer FMAs than evaluating A @ (B @ x).
inline bool should_fuse_chain(int m, int k, int n) {
    const int64_t fused_cost = static_cast<int64_t>(m) * n;
    const int64_t factored_cost = static_cast<int64_t>(k) * (static_cast<int64_t>(m) + n);
    return fused_cost < factored_cost;
}

// Offline contraction C = A @ B where A is [m, k] and B is [k, n] (row-major).
inline std::vector<float> contract_chain_ab(const float * A, const float * B,
                                            int m, int k, int n) {
    std::vector<float> C(static_cast<size_t>(m) * n, 0.0f);
    for (int i = 0; i < m; ++i) {
        float * c_row = C.data() + static_cast<size_t>(i) * n;
        const float * a_row = A + static_cast<size_t>(i) * k;
        for (int p = 0; p < k; ++p) {
            const float a_ip = a_row[p];
            const float * b_row = B + static_cast<size_t>(p) * n;
            for (int j = 0; j < n; ++j) {
                c_row[j] += a_ip * b_row[j];
            }
        }
    }
    return C;
}

// ---------------------------------------------------------------------------
// 4. Single-Pass Online Softmax + Weighted Value Fusion (Milakov-Gimelshein)
// ---------------------------------------------------------------------------

// Updates running online-softmax state (m, d, acc[0..len-1]) with a new
// (logit, value_slice) pair. Exact algebraic invariant:
//   m = max_{t<=i} l_t
//   d = sum_{t<=i} exp(l_t - m)
//   acc = sum_{t<=i} exp(l_t - m) * x_t
inline void online_softmax_update(float logit, const float * x_slice, int len,
                                  float & m, float & d, float * acc) {
    if (!std::isfinite(logit)) {
        if (logit < 0.0f) {
            return;
        }
    }
    if (logit > m) {
        const float rescale = (d > 0.0f) ? std::exp(m - logit) : 0.0f;
        d = d * rescale + 1.0f;
        for (int j = 0; j < len; ++j) {
            acc[j] = acc[j] * rescale + x_slice[j];
        }
        m = logit;
    } else {
        const float w = std::exp(logit - m);
        d += w;
        for (int j = 0; j < len; ++j) {
            acc[j] += x_slice[j] * w;
        }
    }
}

inline void online_softmax_finalize_scale(float * acc, int len, float d, float extra_scale = 1.0f) {
    const float inv_d = extra_scale / d;
    for (int j = 0; j < len; ++j) {
        acc[j] *= inv_d;
    }
}

inline void online_softmax_finalize_add(float * dst, const float * acc, int len,
                                        float d, float extra_scale = 1.0f) {
    const float inv_d = extra_scale / d;
    for (int j = 0; j < len; ++j) {
        dst[j] += acc[j] * inv_d;
    }
}

// ---------------------------------------------------------------------------
// 5. Single-Pass Online Log-Sum-Exp (double precision accumulator)
// ---------------------------------------------------------------------------

inline double online_logsumexp_f32_to_f64(const float * logits, size_t n) {
    double m = -std::numeric_limits<double>::infinity();
    double d = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double x = static_cast<double>(logits[i]);
        if (x > m) {
            d = (d > 0.0 ? d * std::exp(m - x) : 0.0) + 1.0;
            m = x;
        } else {
            d += std::exp(x - m);
        }
    }
    return m + std::log(d);
}

struct OnlineTokenScoreStats {
    size_t argmax = 0;
    int rank = 1;
    double max_val = -std::numeric_limits<double>::infinity();
    double logsumexp = 0.0;
};

// Single-pass computation of argmax, rank(target), max_val, and logsumexp.
inline OnlineTokenScoreStats online_token_score_stats(const float * scores, size_t n,
                                                      size_t target_idx) {
    OnlineTokenScoreStats st;
    const float target_score = scores[target_idx];
    double m = -std::numeric_limits<double>::infinity();
    double d = 0.0;
    size_t best_idx = 0;
    int rank = 1;
    for (size_t i = 0; i < n; ++i) {
        const float s = scores[i];
        const double x = static_cast<double>(s);
        if (x > m) {
            d = (d > 0.0 ? d * std::exp(m - x) : 0.0) + 1.0;
            m = x;
            best_idx = i;
        } else {
            d += std::exp(x - m);
        }
        rank += (s > target_score) ? 1 : 0;
    }
    st.argmax = best_idx;
    st.rank = rank;
    st.max_val = m;
    st.logsumexp = m + std::log(d);
    return st;
}

}  // namespace photon_alg
