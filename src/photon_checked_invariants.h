#pragma once

// Compile-time (constexpr) and opt-in runtime algebraic invariant & interval-bound
// checkers for PHOTON (RoPE inverse shift, online softmax, RMSNorm scale-folding,
// and uniform/group quantization error bounds).
//
// Zero overhead when disabled (default: PHOTON_ENABLE_INVARIANT_CHECKS == 0).

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

#ifndef PHOTON_ENABLE_INVARIANT_CHECKS
#define PHOTON_ENABLE_INVARIANT_CHECKS 0
#endif

namespace photon {
namespace verify {

// IEEE-754 binary32 unit roundoff u = 2^-24 and half min subnormal eta = 2^-150.
inline constexpr double kFp32UnitRoundoff = 1.0 / 16777216.0;
inline constexpr double kFp32MinSubnormalHalf = 7.006492321624085e-46;

// Higham's exact error constant gamma_n = (n * u) / (1 - n * u).
constexpr double higham_gamma(int n, double u = kFp32UnitRoundoff) noexcept {
    const double nu = static_cast<double>(n) * u;
    return (n <= 0 || nu >= 1.0) ? 0.0 : (nu / (1.0 - nu));
}

// Compile-time closed interval [lo, hi] with outward-rounded transcendental helpers.
struct Interval {
    double lo;
    double hi;

    constexpr Interval(double low, double high) noexcept : lo(low), hi(high) {}

    static constexpr Interval point(double x) noexcept { return Interval(x, x); }
    static constexpr Interval symmetric(double r) noexcept {
        const double ar = r < 0.0 ? -r : r;
        return Interval(-ar, ar);
    }

    constexpr double width() const noexcept { return hi - lo; }
    constexpr double midpoint() const noexcept { return 0.5 * (lo + hi); }
    constexpr double max_abs() const noexcept {
        const double a = lo < 0.0 ? -lo : lo;
        const double b = hi < 0.0 ? -hi : hi;
        return a > b ? a : b;
    }
    constexpr bool contains(double x) const noexcept { return lo <= x && x <= hi; }
    constexpr bool is_subset_of(const Interval & other) const noexcept {
        return other.lo <= lo && hi <= other.hi;
    }

    constexpr Interval operator-() const noexcept { return Interval(-hi, -lo); }

    constexpr Interval operator+(const Interval & o) const noexcept {
        return Interval(lo + o.lo, hi + o.hi);
    }
    constexpr Interval operator-(const Interval & o) const noexcept {
        return Interval(lo - o.hi, hi - o.lo);
    }
    constexpr Interval operator*(const Interval & o) const noexcept {
        const double p1 = lo * o.lo;
        const double p2 = lo * o.hi;
        const double p3 = hi * o.lo;
        const double p4 = hi * o.hi;
        double mn = p1 < p2 ? p1 : p2;
        if (p3 < mn) mn = p3;
        if (p4 < mn) mn = p4;
        double mx = p1 > p2 ? p1 : p2;
        if (p3 > mx) mx = p3;
        if (p4 > mx) mx = p4;
        return Interval(mn, mx);
    }

    // Inflates interval by IEEE-754 fp32 rounding error: fl32(x) = x(1 + delta) + eta.
    constexpr Interval fp32_round() const noexcept {
        const Interval scale(1.0 - kFp32UnitRoundoff, 1.0 + kFp32UnitRoundoff);
        const Interval eta(-kFp32MinSubnormalHalf, kFp32MinSubnormalHalf);
        return ((*this) * scale) + eta;
    }

    // Outward-rounded runtime sqrt enclosure via std::nextafter.
    inline Interval sqrt_outward() const noexcept {
        const double s_lo = lo <= 0.0 ? 0.0 : std::nextafter(std::sqrt(lo), -std::numeric_limits<double>::infinity());
        const double s_hi = std::nextafter(std::sqrt(hi < 0.0 ? 0.0 : hi), std::numeric_limits<double>::infinity());
        return Interval(s_lo < 0.0 ? 0.0 : s_lo, s_hi);
    }

    // Outward-rounded runtime exp enclosure via 2-ULP std::nextafter.
    inline Interval exp_outward() const noexcept {
        double e_lo = std::exp(lo);
        double e_hi = std::exp(hi);
        e_lo = std::nextafter(std::nextafter(e_lo, -std::numeric_limits<double>::infinity()),
                              -std::numeric_limits<double>::infinity());
        e_hi = std::nextafter(std::nextafter(e_hi, std::numeric_limits<double>::infinity()),
                              std::numeric_limits<double>::infinity());
        return Interval(e_lo < 0.0 ? 0.0 : e_lo, e_hi);
    }
};

// Compile-time self-checks verifying constexpr arithmetic & Higham constants.
static_assert(kFp32UnitRoundoff > 5.9e-8 && kFp32UnitRoundoff < 6.0e-8,
              "IEEE-754 fp32 unit roundoff mismatch");
static_assert(higham_gamma(32) > 32.0 * kFp32UnitRoundoff,
              "Higham gamma_n must exceed n * u");
static_assert((Interval(1.0, 2.0) + Interval(-0.5, 0.5)).contains(1.5),
              "constexpr Interval addition check failed");
static_assert((Interval(-2.0, 3.0) * Interval(-1.0, 4.0)).lo == -8.0 &&
              (Interval(-2.0, 3.0) * Interval(-1.0, 4.0)).hi == 12.0,
              "constexpr Interval multiplication check failed");

struct InvariantStatus {
    bool ok;
    double observed_error;
    double certified_bound;
};

// ---------------------------------------------------------------------------
// Theorem 1: RoPE Inverse-Shift & Norm-Preservation Bounds
// ---------------------------------------------------------------------------

// Analytical worst-case fp32 drift bound for R(-L)(R(L) x) - x.
constexpr double rope_inverse_error_bound(double x_max_abs) noexcept {
    // 12 * sqrt(2) * u * ||x||_inf (conservative bound covering trig + 4 mul + 2 add)
    constexpr double kSqrt2Upper = 1.4142135623730952;
    const double ax = x_max_abs < 0.0 ? -x_max_abs : x_max_abs;
    return 12.0 * kSqrt2Upper * kFp32UnitRoundoff * ax + 4.0 * kFp32MinSubnormalHalf;
}

inline InvariantStatus check_rope_inverse_shift(const float * orig,
                                                const float * roundtrip,
                                                size_t n,
                                                double x_max_abs = -1.0) noexcept {
    double max_x = x_max_abs;
    double max_err = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(orig[i]) || !std::isfinite(roundtrip[i])) {
            return {false, std::numeric_limits<double>::infinity(), 0.0};
        }
        const double ax = std::abs(static_cast<double>(orig[i]));
        if (x_max_abs < 0.0 && ax > max_x) {
            max_x = ax;
        }
        const double err = std::abs(static_cast<double>(roundtrip[i]) - static_cast<double>(orig[i]));
        if (err > max_err) {
            max_err = err;
        }
    }
    const double bound = rope_inverse_error_bound(max_x < 0.0 ? 0.0 : max_x);
    return {max_err <= bound, max_err, bound};
}

inline InvariantStatus check_rope_norm_preservation(const float * orig,
                                                    const float * rotated,
                                                    size_t n) noexcept {
    double norm_orig = 0.0;
    double norm_rot = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(orig[i]) || !std::isfinite(rotated[i])) {
            return {false, std::numeric_limits<double>::infinity(), 0.0};
        }
        const double a = static_cast<double>(orig[i]);
        const double b = static_cast<double>(rotated[i]);
        norm_orig += a * a;
        norm_rot += b * b;
    }
    const double err = std::abs(norm_rot - norm_orig);
    // Single fp32 rotation perturbs each squared coordinate by O(u * x^2).
    const double bound = 16.0 * kFp32UnitRoundoff * (norm_orig + 1.0);
    return {err <= bound, err, bound};
}

// ---------------------------------------------------------------------------
// Theorem 2: RMSNorm Scale-Folding Equivalence Bound
// ---------------------------------------------------------------------------

constexpr double rmsnorm_fold_error_bound(int in_dim, double max_col_l1) noexcept {
    const double ac = max_col_l1 < 0.0 ? -max_col_l1 : max_col_l1;
    return 2.0 * higham_gamma(in_dim + 1) * ac;
}

inline InvariantStatus check_rmsnorm_fold_equivalence(const float * unfolded,
                                                      const float * folded,
                                                      size_t out_dim,
                                                      int in_dim,
                                                      double max_col_l1) noexcept {
    double max_err = 0.0;
    for (size_t i = 0; i < out_dim; ++i) {
        if (!std::isfinite(unfolded[i]) || !std::isfinite(folded[i])) {
            return {false, std::numeric_limits<double>::infinity(), 0.0};
        }
        const double err = std::abs(static_cast<double>(unfolded[i]) - static_cast<double>(folded[i]));
        if (err > max_err) {
            max_err = err;
        }
    }
    const double bound = rmsnorm_fold_error_bound(in_dim, max_col_l1);
    return {max_err <= bound, max_err, bound};
}

// ---------------------------------------------------------------------------
// Theorem 3: Online Softmax Invariants & 1-Pass Milakov-Gimelshein Recurrence
// ---------------------------------------------------------------------------

inline double online_softmax_normalizer(const float * logits, size_t n, float & out_max) noexcept {
    if (n == 0) {
        out_max = -std::numeric_limits<float>::infinity();
        return 0.0;
    }
    float m = logits[0];
    double d = 1.0;
    for (size_t i = 1; i < n; ++i) {
        const float x = logits[i];
        const float m_new = x > m ? x : m;
        d = d * std::exp(static_cast<double>(m) - static_cast<double>(m_new)) +
            std::exp(static_cast<double>(x) - static_cast<double>(m_new));
        m = m_new;
    }
    out_max = m;
    return d;
}

inline InvariantStatus check_softmax_invariants(const double * probs,
                                                size_t n,
                                                double tol = 1e-6) noexcept {
    if (n == 0) {
        return {false, 1.0, tol};
    }
    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(probs[i]) || probs[i] < -tol || probs[i] > 1.0 + tol) {
            return {false, std::numeric_limits<double>::infinity(), tol};
        }
        sum += probs[i];
    }
    const double err = std::abs(sum - 1.0);
    return {err <= tol, err, tol};
}

// ---------------------------------------------------------------------------
// Theorem 4: Uniform & Group-Quantization Error Certificates
// ---------------------------------------------------------------------------

constexpr double quant_elementwise_bound(double delta) noexcept {
    return 0.5 * (delta < 0.0 ? -delta : delta);
}

inline double quant_dot_error_bound(size_t dim,
                                    double q_l2,
                                    double k_l2,
                                    double delta_q,
                                    double delta_k) noexcept {
    const double sq_d = std::sqrt(static_cast<double>(dim));
    const double eq_l2 = sq_d * quant_elementwise_bound(delta_q);
    const double ek_l2 = sq_d * quant_elementwise_bound(delta_k);
    return eq_l2 * k_l2 + q_l2 * ek_l2 + eq_l2 * ek_l2;
}

inline InvariantStatus check_quantization_elementwise(const float * orig,
                                                      const float * quant,
                                                      size_t n,
                                                      double delta) noexcept {
    double max_err = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(orig[i]) || !std::isfinite(quant[i])) {
            return {false, std::numeric_limits<double>::infinity(), 0.0};
        }
        const double err = std::abs(static_cast<double>(quant[i]) - static_cast<double>(orig[i]));
        if (err > max_err) {
            max_err = err;
        }
    }
    // Include 1 fp32 ULP slack on delta/2 for float32 representation of midpoint.
    const double bound = quant_elementwise_bound(delta) * (1.0 + 2.0 * kFp32UnitRoundoff);
    return {max_err <= bound, max_err, bound};
}

inline InvariantStatus check_quantization_dot_bound(const float * q,
                                                    const float * k,
                                                    const float * q_hat,
                                                    const float * k_hat,
                                                    size_t n,
                                                    double delta_q,
                                                    double delta_k) noexcept {
    double exact_dot = 0.0;
    double quant_dot = 0.0;
    double q_sq = 0.0;
    double k_sq = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double qi = static_cast<double>(q[i]);
        const double ki = static_cast<double>(k[i]);
        exact_dot += qi * ki;
        quant_dot += static_cast<double>(q_hat[i]) * static_cast<double>(k_hat[i]);
        q_sq += qi * qi;
        k_sq += ki * ki;
    }
    const double err = std::abs(quant_dot - exact_dot);
    const double bound = quant_dot_error_bound(n, std::sqrt(q_sq), std::sqrt(k_sq), delta_q, delta_k);
    return {err <= bound * (1.0 + 4.0 * kFp32UnitRoundoff), err, bound};
}

inline void enforce_status(const InvariantStatus & st, const char * label) {
    if (!st.ok) {
        throw std::runtime_error(
            std::string("PHOTON invariant violation [") + label + "]: observed=" +
            std::to_string(st.observed_error) + " > bound=" + std::to_string(st.certified_bound));
    }
}

}  // namespace verify
}  // namespace photon

// Zero-overhead opt-in macros (compile to no-ops unless PHOTON_ENABLE_INVARIANT_CHECKS != 0).
#if PHOTON_ENABLE_INVARIANT_CHECKS
#define PHOTON_CHECK_ROPE_SHIFT(orig, roundtrip, n) \
    ::photon::verify::enforce_status(::photon::verify::check_rope_inverse_shift((orig), (roundtrip), (n)), "rope_inverse_shift")
#define PHOTON_CHECK_SOFTMAX(probs, n, tol) \
    ::photon::verify::enforce_status(::photon::verify::check_softmax_invariants((probs), (n), (tol)), "softmax_invariants")
#define PHOTON_CHECK_QUANT_ELEM(orig, quant, n, delta) \
    ::photon::verify::enforce_status(::photon::verify::check_quantization_elementwise((orig), (quant), (n), (delta)), "quant_elementwise")
#define PHOTON_CHECK_RMSNORM_FOLD(unfolded, folded, out_dim, in_dim, max_col_l1) \
    ::photon::verify::enforce_status(::photon::verify::check_rmsnorm_fold_equivalence((unfolded), (folded), (out_dim), (in_dim), (max_col_l1)), "rmsnorm_fold")
#else
#define PHOTON_CHECK_ROPE_SHIFT(orig, roundtrip, n) ((void)0)
#define PHOTON_CHECK_SOFTMAX(probs, n, tol) ((void)0)
#define PHOTON_CHECK_QUANT_ELEM(orig, quant, n, delta) ((void)0)
#define PHOTON_CHECK_RMSNORM_FOLD(unfolded, folded, out_dim, in_dim, max_col_l1) ((void)0)
#endif
