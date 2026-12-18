#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(__AVX512F__)
#include <immintrin.h>
#endif

namespace photon {
namespace ssd_deltanet {

// =============================================================================
// 1. Mamba-2 State Space Duality (SSD, Dao & Gu ICML 2024)
//    Exact scalar-decay semiseparable structured matrix duality for PHOTON's
//    upper-level coarse memory sequence (length L, state dim N, value dim P):
//      Recurrent form:   h_t = a_t * h_{t-1} + B_t * x_t,   y_t = C_t^T h_t
//      Chunkwise form:   Splits L into chunks of size Q:
//        (a) Intra-chunk masked matmul:  Y_intra = (L_mask * (C B^T)) X
//        (b) Inter-chunk parallel state: H_c = a_chunk * H_{c-1} + B_decayed^T X
//        (c) Inter-chunk readout:        Y_inter = (C_decayed) H_{c-1}
//      Mathematically IDENTICAL to recurrent form while turning O(L) serial
//      steps into cache-friendly BLAS/AVX-512 block matrix multiplications!
//
// 2. Gated DeltaNet (Yang et al. 2024/2025)
//    Associative delta-rule coarse memory with gated forgetting:
//      S_t = alpha_t * (I - beta_t k_t k_t^T) S_{t-1} + beta_t v_t k_t^T
//      y_t = S_t q_t
//    Overwrites stale key associations cleanly instead of blurring them like
//    standard linear attention. Includes exact WY-representation chunkwise
//    parallel scan AND O(1)-memory / O(1)-time recurrent decode!
// =============================================================================

inline float dot_f32(const float* a, const float* b, int n) {
    int i = 0;
    float s = 0.0f;
#if defined(__AVX512F__)
    __m512 acc = _mm512_setzero_ps();
    for (; i + 16 <= n; i += 16) {
        acc = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), acc);
    }
    s = _mm512_reduce_add_ps(acc);
#endif
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
}

inline void axpy_f32(float alpha, const float* x, float* y, int n) {
    int i = 0;
#if defined(__AVX512F__)
    __m512 va = _mm512_set1_ps(alpha);
    for (; i + 16 <= n; i += 16) {
        __m512 vx = _mm512_loadu_ps(x + i);
        __m512 vy = _mm512_loadu_ps(y + i);
        _mm512_storeu_ps(y + i, _mm512_fmadd_ps(va, vx, vy));
    }
#endif
    for (; i < n; ++i) y[i] += alpha * x[i];
}

// Reference O(L * N * P) recurrent SSD scan
// Shapes:
//   X: [L, P], B: [L, N], C: [L, N], a: [L] (scalar decay in (0, 1]), Y: [L, P]
inline void ssd_recurrent(
    int L, int N, int P,
    const float* X, const float* B, const float* C, const float* a,
    float* Y, std::vector<float>* final_state = nullptr) {
    std::vector<float> H(static_cast<size_t>(N) * P, 0.0f);
    for (int t = 0; t < L; ++t) {
        const float at = a[t];
        const float* bt = B + static_cast<size_t>(t) * N;
        const float* ct = C + static_cast<size_t>(t) * N;
        const float* xt = X + static_cast<size_t>(t) * P;
        float* yt = Y + static_cast<size_t>(t) * P;

        // H = at * H + bt (outer) xt
        for (int n = 0; n < N; ++n) {
            float* hn = H.data() + static_cast<size_t>(n) * P;
            for (int p = 0; p < P; ++p) hn[p] *= at;
            axpy_f32(bt[n], xt, hn, P);
        }
        // yt = ct^T H
        std::fill(yt, yt + P, 0.0f);
        for (int n = 0; n < N; ++n) {
            axpy_f32(ct[n], H.data() + static_cast<size_t>(n) * P, yt, P);
        }
    }
    if (final_state) *final_state = std::move(H);
}

// Exact Mamba-2 SSD Chunkwise Dual Scan (chunk size Q)
inline void ssd_chunkwise(
    int L, int N, int P, int Q,
    const float* X, const float* B, const float* C, const float* a,
    float* Y, std::vector<float>* final_state = nullptr) {
    std::vector<float> H(static_cast<size_t>(N) * P, 0.0f);
    std::vector<float> log_a(Q, 0.0f);
    std::vector<float> cum_log_a(Q, 0.0f);
    std::vector<float> intra_w(static_cast<size_t>(Q) * Q, 0.0f);

    for (int start = 0; start < L; start += Q) {
        const int len = std::min(Q, L - start);
        // Cumulative log-decays within chunk
        for (int i = 0; i < len; ++i) {
            log_a[i] = std::log(std::max(a[start + i], 1e-30f));
            cum_log_a[i] = (i == 0 ? 0.0f : cum_log_a[i - 1]) + log_a[i];
        }

        // 1. Intra-chunk masked semiseparable weights M[i, j] = exp(cum[i] - cum[j]) * <C_i, B_j>
        for (int i = 0; i < len; ++i) {
            const float* ci = C + static_cast<size_t>(start + i) * N;
            for (int j = 0; j <= i; ++j) {
                const float* bj = B + static_cast<size_t>(start + j) * N;
                float decay = std::exp(cum_log_a[i] - cum_log_a[j]);
                intra_w[static_cast<size_t>(i) * len + j] = decay * dot_f32(ci, bj, N);
            }
        }

        // 2. Output Y[start+i] = intra-chunk + inter-chunk contribution from H_{prev}
        for (int i = 0; i < len; ++i) {
            float* yi = Y + static_cast<size_t>(start + i) * P;
            std::fill(yi, yi + P, 0.0f);

            // Intra-chunk: sum_{j<=i} M[i, j] * X[start+j]
            for (int j = 0; j <= i; ++j) {
                axpy_f32(intra_w[static_cast<size_t>(i) * len + j],
                         X + static_cast<size_t>(start + j) * P, yi, P);
            }
            // Inter-chunk: exp(cum_log_a[i]) * C_i^T H_{prev}
            const float decay_prev = std::exp(cum_log_a[i]);
            const float* ci = C + static_cast<size_t>(start + i) * N;
            for (int n = 0; n < N; ++n) {
                axpy_f32(decay_prev * ci[n], H.data() + static_cast<size_t>(n) * P, yi, P);
            }
        }

        // 3. Inter-chunk state update: H = exp(cum_end) * H + sum_j exp(cum_end - cum[j]) * B_j X_j^T
        const float chunk_decay = std::exp(cum_log_a[len - 1]);
        for (float& v : H) v *= chunk_decay;
        for (int j = 0; j < len; ++j) {
            const float w_j = std::exp(cum_log_a[len - 1] - cum_log_a[j]);
            const float* bj = B + static_cast<size_t>(start + j) * N;
            const float* xj = X + static_cast<size_t>(start + j) * P;
            for (int n = 0; n < N; ++n) {
                axpy_f32(w_j * bj[n], xj, H.data() + static_cast<size_t>(n) * P, P);
            }
        }
    }
    if (final_state) *final_state = std::move(H);
}

// =============================================================================
// Gated DeltaNet: S_t = alpha_t * (S_{t-1} - beta_t (S_{t-1} k_t) k_t^T) + beta_t v_t k_t^T
//                 y_t = S_t q_t
// Both exact recurrent and WY-chunkwise parallel scan implementations.
// =============================================================================
inline void deltanet_recurrent(
    int L, int D,
    const float* Q, const float* K, const float* V,
    const float* alpha, const float* beta,
    float* Y, std::vector<float>* final_S = nullptr) {
    // S is [D, D] (row-major: row i is value dim i, col j is key dim j)
    std::vector<float> S(static_cast<size_t>(D) * D, 0.0f);
    std::vector<float> Sk(D, 0.0f);

    for (int t = 0; t < L; ++t) {
        const float at = alpha[t];
        const float bt = beta[t];
        const float* qt = Q + static_cast<size_t>(t) * D;
        const float* kt = K + static_cast<size_t>(t) * D;
        const float* vt = V + static_cast<size_t>(t) * D;
        float* yt = Y + static_cast<size_t>(t) * D;

        // First decay S <- at * S and compute Sk = S * kt
        for (int r = 0; r < D; ++r) {
            float* sr = S.data() + static_cast<size_t>(r) * D;
            for (int c = 0; c < D; ++c) sr[c] *= at;
            Sk[r] = dot_f32(sr, kt, D);
        }
        // Delta update: S[r, :] += bt * (vt[r] - Sk[r]) * kt[:]
        for (int r = 0; r < D; ++r) {
            float* sr = S.data() + static_cast<size_t>(r) * D;
            axpy_f32(bt * (vt[r] - Sk[r]), kt, sr, D);
            yt[r] = dot_f32(sr, qt, D);
        }
    }
    if (final_S) *final_S = std::move(S);
}

// Exact WY-representation chunkwise Gated DeltaNet:
// Within each chunk of size B, solve the strictly-lower-triangular B x B system
//   T = (I + strict_lower(diag(beta) * Gamma * (K K^T)))^{-1} diag(beta)
// so U = T V and W = T (diag(gamma_prev) K), expressing the entire chunk as
//   S_end = gamma_end * S_0 + (U - W S_0^T)^T (diag(gamma_end / gamma) K)
// eliminating per-token D x D state materialization inside the chunk!
inline void deltanet_chunkwise_wy(
    int L, int D, int B_chunk,
    const float* Q, const float* K, const float* V,
    const float* alpha, const float* beta,
    float* Y, std::vector<float>* final_S = nullptr) {
    std::vector<float> S(static_cast<size_t>(D) * D, 0.0f);
    std::vector<float> g(B_chunk, 1.0f);
    std::vector<float> U(static_cast<size_t>(B_chunk) * D, 0.0f);
    std::vector<float> W(static_cast<size_t>(B_chunk) * D, 0.0f);
    std::vector<float> pseudo_V(static_cast<size_t>(B_chunk) * D, 0.0f);
    std::vector<float> S_k(D, 0.0f);

    for (int start = 0; start < L; start += B_chunk) {
        const int len = std::min(B_chunk, L - start);
        // Cumulative decay g[i] = prod_{m=0..i} alpha[start + m]
        for (int i = 0; i < len; ++i) {
            g[i] = (i == 0 ? 1.0f : g[i - 1]) * alpha[start + i];
        }

        // Forward substitution for WY matrices U [len, D] and W [len, D]:
        //   u_i = beta_i * v_i - beta_i * sum_{j < i} (g[i]/g[j]) * <k_i, k_j> * u_j
        //   w_i = beta_i * g[i] * k_i - beta_i * sum_{j < i} (g[i]/g[j]) * <k_i, k_j> * w_j
        for (int i = 0; i < len; ++i) {
            const float bi = beta[start + i];
            const float* ki = K + static_cast<size_t>(start + i) * D;
            const float* vi = V + static_cast<size_t>(start + i) * D;
            float* ui = U.data() + static_cast<size_t>(i) * D;
            float* wi = W.data() + static_cast<size_t>(i) * D;

            for (int d = 0; d < D; ++d) {
                ui[d] = bi * vi[d];
                wi[d] = bi * g[i] * ki[d];
            }
            for (int j = 0; j < i; ++j) {
                const float* kj = K + static_cast<size_t>(start + j) * D;
                const float coeff = -bi * (g[i] / g[j]) * dot_f32(ki, kj, D);
                axpy_f32(coeff, U.data() + static_cast<size_t>(j) * D, ui, D);
                axpy_f32(coeff, W.data() + static_cast<size_t>(j) * D, wi, D);
            }
        }

        // Corrected chunk values: pseudo_V[i] = U[i] - S * W[i]
        for (int i = 0; i < len; ++i) {
            const float* wi = W.data() + static_cast<size_t>(i) * D;
            const float* ui = U.data() + static_cast<size_t>(i) * D;
            float* pvi = pseudo_V.data() + static_cast<size_t>(i) * D;
            for (int r = 0; r < D; ++r) {
                pvi[r] = ui[r] - dot_f32(S.data() + static_cast<size_t>(r) * D, wi, D);
            }
        }

        // Outputs Y[start + i] = g[i] * (S * q_i) + sum_{j <= i} (g[i]/g[j]) * <q_i, k_j> * pseudo_V[j]
        for (int i = 0; i < len; ++i) {
            const float* qi = Q + static_cast<size_t>(start + i) * D;
            float* yi = Y + static_cast<size_t>(start + i) * D;
            for (int r = 0; r < D; ++r) {
                yi[r] = g[i] * dot_f32(S.data() + static_cast<size_t>(r) * D, qi, D);
            }
            for (int j = 0; j <= i; ++j) {
                const float* kj = K + static_cast<size_t>(start + j) * D;
                const float w_ij = (g[i] / g[j]) * dot_f32(qi, kj, D);
                axpy_f32(w_ij, pseudo_V.data() + static_cast<size_t>(j) * D, yi, D);
            }
        }

        // Inter-chunk state update: S <- g[len-1] * S + sum_j (g[len-1]/g[j]) * pseudo_V[j] k_j^T
        const float g_end = g[len - 1];
        for (float& s : S) s *= g_end;
        for (int j = 0; j < len; ++j) {
            const float scale = g_end / g[j];
            const float* pvj = pseudo_V.data() + static_cast<size_t>(j) * D;
            const float* kj = K + static_cast<size_t>(start + j) * D;
            for (int r = 0; r < D; ++r) {
                axpy_f32(scale * pvj[r], kj, S.data() + static_cast<size_t>(r) * D, D);
            }
        }
    }
    if (final_S) *final_S = std::move(S);
}

} // namespace ssd_deltanet
} // namespace photon
