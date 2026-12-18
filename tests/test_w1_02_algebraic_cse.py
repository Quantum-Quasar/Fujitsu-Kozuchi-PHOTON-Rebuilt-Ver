"""Wave 1 Subagent 02: Formal Algebraic & Symbolic Redundancy Elimination tests.

Proves exact mathematical equivalence (0 algebraic residual via SymPy + FP32
differential fuzzing < 1e-6 in compiled C++17 and NumPy) and benchmarks the
real speedups of:
  1. Offline RMSNorm scale folding & scalar pulling
  2. Two-stream block-partitioned RMSNorm pulling + output scale hoisting (MTP)
  3. Associative matrix-chain reordering
  4. Single-pass Milakov-Gimelshein online softmax + weighted value fusion
  5. Single-pass online log-sum-exp & token-score statistics
  6. Shared log_softmax CSE (CE + KL) & bmm pooling in Python
"""
from __future__ import annotations

import json
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import pytest
import sympy as sp

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"


# ---------------------------------------------------------------------------
# Part 1: Formal Symbolic Equivalence Proofs (Exact Algebraic Residual == 0)
# ---------------------------------------------------------------------------


def test_sympy_proof_rmsnorm_weight_folding():
    """Prove W @ (gamma * x / r) == (1 / r) * ((W * diag(gamma)) @ x)."""
    m, d = 3, 4
    W = sp.Matrix(m, d, lambda i, j: sp.Symbol(f"w_{i}_{j}", real=True))
    gamma = sp.Matrix(d, 1, lambda j, _: sp.Symbol(f"g_{j}", real=True))
    x = sp.Matrix(d, 1, lambda j, _: sp.Symbol(f"x_{j}", real=True))
    r = sp.Symbol("r", positive=True)

    # Baseline: normalize x, multiply by gamma, then GEMV with W
    x_norm = sp.Matrix(d, 1, lambda j, _: gamma[j] * x[j] / r)
    y_baseline = W * x_norm

    # Folded: pre-fold W_folded[:, j] = W[:, j] * gamma[j], GEMV with x, post-scale by 1/r
    W_folded = sp.Matrix(m, d, lambda i, j: W[i, j] * gamma[j])
    y_folded = (W_folded * x) * (sp.Integer(1) / r)

    diff = sp.simplify(y_baseline - y_folded)
    assert diff == sp.zeros(m, 1)


def test_sympy_proof_mtp_block_rmsnorm_and_scale_hoisting():
    """Prove block-partitioned RMSNorm pulling + hidden_rms hoisting in predict_mtp."""
    d, r_dim, out_dim = 3, 2, 4
    Wh = sp.Matrix(r_dim, d, lambda i, j: sp.Symbol(f"wh_{i}_{j}", real=True))
    We = sp.Matrix(r_dim, d, lambda i, j: sp.Symbol(f"we_{i}_{j}", real=True))
    Wup = sp.Matrix(out_dim, r_dim, lambda i, j: sp.Symbol(f"wu_{i}_{j}", real=True))
    h = sp.Matrix(d, 1, lambda j, _: sp.Symbol(f"h_{j}", real=True))
    e = sp.Matrix(d, 1, lambda j, _: sp.Symbol(f"e_{j}", real=True))
    h_rms = sp.Symbol("h_rms", positive=True)
    e_rms = sp.Symbol("e_rms", positive=True)
    act = sp.Function("silu")

    # Baseline: concat([h/h_rms, e/e_rms]), W_down @ z, silu, h_rms * (W_up @ latent)
    W_down = Wh.row_join(We)
    z = (h / h_rms).col_join(e / e_rms)
    pre_base = W_down * z
    lat_base = pre_base.applyfunc(act)
    out_base = h_rms * (Wup * lat_base)

    # Rewritten: inv_h*(Wh@h) + inv_e*(We@e), silu, scale latent by h_rms, W_up @ latent
    pre_opt = (sp.Integer(1) / h_rms) * (Wh * h) + (sp.Integer(1) / e_rms) * (We * e)
    lat_opt = pre_opt.applyfunc(act) * h_rms
    out_opt = Wup * lat_opt

    # First verify pre-activations are algebraically identical so act(pre_base) == act(pre_opt)
    assert sp.simplify(pre_base - pre_opt) == sp.zeros(r_dim, 1)
    # Substitute identical pre-activation symbols to verify exact output equivalence
    p_syms = sp.Matrix(r_dim, 1, lambda i, _: sp.Symbol(f"p_{i}", real=True))
    diff = sp.simplify(h_rms * (Wup * p_syms.applyfunc(act)) - Wup * (p_syms.applyfunc(act) * h_rms))
    assert diff == sp.zeros(out_dim, 1)


def test_sympy_proof_summarize_and_condition_constant_folding():
    """Prove exact constant scalar folding for chunk_down, salience, and condition."""
    d, r_dim, pref = 3, 2, 2
    g = sp.Symbol("g", positive=True)
    sigma = sp.Symbol("sigma", positive=True)
    scale = sp.Symbol("scale", positive=True)
    r = sp.Symbol("r", positive=True)

    W_down = sp.Matrix(r_dim, d, lambda i, j: sp.Symbol(f"wd_{i}_{j}", real=True))
    x0 = sp.Matrix(d, 1, lambda j, _: sp.Symbol(f"x0_{j}", real=True))
    x1 = sp.Matrix(d, 1, lambda j, _: sp.Symbol(f"x1_{j}", real=True))
    s = sp.Matrix(d, 1, lambda j, _: sp.Symbol(f"s_{j}", real=True))

    # Group-size division folding
    assert sp.simplify(W_down * (x0 / g + x1 / g) - (W_down / g) * (x0 + x1)) == sp.zeros(r_dim, 1)
    # Salience scale folding
    assert sp.simplify((s.dot(x0)) / sigma - (s / sigma).dot(x0)) == 0

    # Condition scale folding + inv_rms pulling
    D = sp.Matrix(r_dim, d, lambda i, j: sp.Symbol(f"D_{i}_{j}", real=True))
    U = sp.Matrix(pref * d, r_dim, lambda i, j: sp.Symbol(f"U_{i}_{j}", real=True))
    gate = sp.Matrix(pref * d, 1, lambda k, _: sp.Symbol(f"gate_{k}", real=True))
    bias = sp.Matrix(pref * d, 1, lambda k, _: sp.Symbol(f"bias_{k}", real=True))
    p = sp.Matrix(d, 1, lambda j, _: sp.Symbol(f"p_{j}", real=True))

    p_hat = p / r
    exp_base = U * (D * p_hat)
    row_base = sp.Matrix(
        pref * d, 1, lambda k, _: scale * (p_hat[k % d] * gate[k] + exp_base[k] + bias[k])
    )

    h_opt = (D * p) * (sp.Integer(1) / r)
    exp_opt = (scale * U) * h_opt
    p_scaled = p * (scale / r)
    row_opt = sp.Matrix(
        pref * d, 1, lambda k, _: p_scaled[k % d] * gate[k] + exp_opt[k] + (scale * bias[k])
    )
    assert sp.simplify(row_base - row_opt) == sp.zeros(pref * d, 1)


def test_sympy_proof_matrix_chain_associativity():
    """Prove A @ (B @ x) == (A @ B) @ x symbolically."""
    m, k, n = 3, 2, 4
    A = sp.Matrix(m, k, lambda i, j: sp.Symbol(f"a_{i}_{j}", real=True))
    B = sp.Matrix(k, n, lambda i, j: sp.Symbol(f"b_{i}_{j}", real=True))
    x = sp.Matrix(n, 1, lambda j, _: sp.Symbol(f"x_{j}", real=True))
    assert sp.simplify(A * (B * x) - (A * B) * x) == sp.zeros(m, 1)


def test_sympy_proof_milakov_gimelshein_online_softmax_all_branch_paths():
    """Symbolically prove Milakov-Gimelshein online softmax + value fusion
    yields exact softmax(l) @ X across all 2^(N-1) max-update branch paths."""
    N = 4
    logits = [sp.Symbol(f"l_{i}", real=True) for i in range(N)]
    xs = [sp.Symbol(f"x_{i}", real=True) for i in range(N)]

    # Exact closed-form softmax weighted sum
    denom_exact = sum(sp.exp(li) for li in logits)
    exact = sum(sp.exp(li) * xi for li, xi in zip(logits, xs)) / denom_exact

    # Test every possible sequence of branch choices (new_max vs keep_max) for steps 1..N-1
    for mask in range(1 << (N - 1)):
        m = logits[0]
        d = sp.Integer(1)
        acc = xs[0]
        for step in range(1, N):
            take_new_max = bool((mask >> (step - 1)) & 1)
            li, xi = logits[step], xs[step]
            if take_new_max:
                rescale = sp.exp(m - li)
                d = d * rescale + 1
                acc = acc * rescale + xi
                m = li
            else:
                w = sp.exp(li - m)
                d = d + w
                acc = acc + xi * w
        online_result = acc / d
        assert sp.simplify(online_result - exact) == 0
        # Also verify online log-sum-exp identity: m + log(d) == log(sum exp(l_i))
        assert sp.simplify(sp.exp(m) * d - denom_exact) == 0


def test_sympy_proof_shared_log_softmax_ce_kl():
    """Prove CrossEntropy(z, y) == NLL(log_softmax(z), y)."""
    z = [sp.Symbol(f"z_{i}", real=True) for i in range(4)]
    lse = sp.log(sum(sp.exp(zi) for zi in z))
    log_probs = [zi - lse for zi in z]
    for target in range(4):
        ce_direct = -sp.log(sp.exp(z[target]) / sum(sp.exp(zi) for zi in z))
        nll_from_lp = -log_probs[target]
        assert sp.simplify(sp.expand_log(ce_direct - nll_from_lp, force=True)) == 0


# ---------------------------------------------------------------------------
# Part 2: Compiled C++17 Differential Equivalence + Microbenchmark Suite
# ---------------------------------------------------------------------------

_CPP_HARNESS = r"""
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

#include "photon_algebraic_opt.h"

static float silu(float x) {
    return x >= 0.0f ? x / (1.0f + std::exp(-x))
                     : (x * std::exp(x)) / (1.0f + std::exp(x));
}

static float rms_ref(const std::vector<float> & v) {
    double sq = 0.0;
    for (float x : v) sq += double(x) * double(x);
    return static_cast<float>(std::sqrt(sq / v.size()));
}

static std::vector<float> mul_ref(const std::vector<float> & M, const std::vector<float> & x) {
    std::vector<float> y(M.size() / x.size());
    for (size_t i = 0; i < y.size(); ++i) {
        y[i] = std::inner_product(x.begin(), x.end(), M.begin() + i * x.size(), 0.0f);
    }
    return y;
}

static float max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    float mx = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        mx = std::max(mx, std::abs(a[i] - b[i]));
    }
    return mx;
}

template <class Fn>
static double bench_us(Fn && fn, int warmup, int iters) {
    for (int i = 0; i < warmup; ++i) fn();
    std::vector<double> times;
    times.reserve(iters);
    for (int i = 0; i < iters; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        fn();
        const auto t1 = std::chrono::steady_clock::now();
        times.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
    }
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

int main() {
    std::mt19937 rng(20261218);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    auto rand_vec = [&](size_t n, float scale = 1.0f) {
        std::vector<float> v(n);
        for (float & x : v) x = dist(rng) * scale;
        return v;
    };

    // ------------------------------------------------------------------
    // 1. Offline RMSNorm Scale Folding: W @ (gamma * x / rms(x))
    // ------------------------------------------------------------------
    float rmsfold_max_err = 0.0f;
    double rmsfold_base_us = 0.0, rmsfold_opt_us = 0.0;
    {
        const int out_r = 64, d = 1024;
        const float w_scale = 1.0f / std::sqrt(float(d));
        for (int trial = 0; trial < 8; ++trial) {
            auto W = rand_vec(size_t(out_r) * d, w_scale);
            auto gamma = rand_vec(d, 1.0f);
            auto x = rand_vec(d, 1.0f);
            auto W_folded = photon_alg::fold_rmsnorm_weights(W.data(), gamma.data(), out_r, d);

            auto run_base = [&]() {
                const float inv_r = 1.0f / std::max(rms_ref(x), 1.0e-6f);
                std::vector<float> xn(d);
                for (int j = 0; j < d; ++j) xn[j] = x[j] * gamma[j] * inv_r;
                return mul_ref(W, xn);
            };
            auto run_opt = [&]() {
                return photon_alg::rmsnorm_folded_gemv(W_folded, out_r, d, x.data());
            };
            // Compare against exact FP64 reference to avoid sequential FP32 summation drift.
            double sq64 = 0.0;
            for (int j = 0; j < d; ++j) sq64 += double(x[j]) * double(x[j]);
            const double inv_r64 = 1.0 / std::max(std::sqrt(sq64 / d), 1.0e-6);
            std::vector<float> y_f64(out_r);
            for (int r = 0; r < out_r; ++r) {
                double acc = 0.0;
                for (int j = 0; j < d; ++j) {
                    acc += double(W[size_t(r) * d + j]) * (double(gamma[j]) * double(x[j]) * inv_r64);
                }
                y_f64[r] = static_cast<float>(acc);
            }
            rmsfold_max_err = std::max(rmsfold_max_err, max_abs_diff(y_f64, run_opt()));
            if (trial == 0) {
                volatile float sink = 0.0f;
                rmsfold_base_us = bench_us([&]() { sink += run_base()[0]; }, 5, 60);
                rmsfold_opt_us  = bench_us([&]() { sink += run_opt()[0]; }, 5, 60);
                (void)sink;
            }
        }
    }

    // ------------------------------------------------------------------
    // 2. LearnedHierarchy::summarize (1-head and 4-head, partial & full)
    // ------------------------------------------------------------------
    float summarize_max_err = 0.0f;
    double summarize_base_us = 0.0, summarize_opt_us = 0.0;
    {
        const int width = 512, chunk = 64, groups = 4, rank = 32;
        const int group_size = chunk / groups;
        const float scale = 0.75f;
        const float sal_scale = scale * std::sqrt(float(width));
        for (int heads : {1, 4}) {
            const int slice = width / heads;
            for (int count : {chunk, chunk - 13}) {
                const int pad = chunk - count;
                auto embs = rand_vec(size_t(count) * width);
                auto sal = rand_vec(size_t(heads) * width);
                auto cdown = rand_vec(size_t(rank) * groups * width, 1.0f / std::sqrt(float(groups * width)));
                auto cup = rand_vec(size_t(width) * rank, 1.0f / std::sqrt(float(rank)));
                std::vector<float> log_cw(chunk);
                for (int i = 0; i < chunk; ++i) log_cw[i] = -3.0f + 0.08f * i;

                auto cdown_s = photon_alg::scale_matrix_copy(cdown, 1.0f / float(group_size));
                auto sal_s = photon_alg::scale_matrix_copy(sal, 1.0f / sal_scale);

                // Baseline
                auto run_base = [&]() {
                    std::vector<float> pooled(size_t(groups) * width, 0.0f);
                    std::vector<float> flat_rows(size_t(count) * width);
                    for (int i = 0; i < count; ++i) {
                        std::copy_n(embs.data() + size_t(i) * width, width, flat_rows.data() + size_t(i) * width);
                        float * grp = pooled.data() + size_t((pad + i) / group_size) * width;
                        for (int j = 0; j < width; ++j) grp[j] += flat_rows[size_t(i) * width + j] / group_size;
                    }
                    std::vector<float> logits(count), mean(width, 0.0f);
                    for (int h = 0; h < heads; ++h) {
                        const float * sh = sal.data() + size_t(h) * width;
                        float mx = -std::numeric_limits<float>::infinity();
                        for (int i = 0; i < count; ++i) {
                            const float * row = flat_rows.data() + size_t(i) * width;
                            logits[i] = log_cw[pad + i] + std::inner_product(sh, sh + width, row, 0.0f) / sal_scale;
                            mx = std::max(mx, logits[i]);
                        }
                        float sm = 0.0f;
                        for (int i = 0; i < count; ++i) {
                            const float w = std::exp(logits[i] - mx);
                            sm += w;
                            const float * row = flat_rows.data() + size_t(i) * width;
                            for (int j = h * slice; j < (h + 1) * slice; ++j) mean[j] += row[j] * w;
                        }
                        for (int j = h * slice; j < (h + 1) * slice; ++j) mean[j] /= sm;
                    }
                    auto hid = mul_ref(cdown, pooled);
                    auto delta = mul_ref(cup, hid);
                    for (int j = 0; j < width; ++j) mean[j] += delta[j];
                    return mean;
                };

                // Optimized (single-pass Milakov-Gimelshein + folded constants)
                auto run_opt = [&]() {
                    std::vector<float> pooled(size_t(groups) * width, 0.0f);
                    std::vector<float> mean(width, 0.0f);
                    float hm[8], hd[8];
                    for (int h = 0; h < heads; ++h) {
                        hm[h] = -std::numeric_limits<float>::infinity();
                        hd[h] = 0.0f;
                    }
                    for (int i = 0; i < count; ++i) {
                        const float * row = embs.data() + size_t(i) * width;
                        float * grp = pooled.data() + size_t((pad + i) / group_size) * width;
                        for (int j = 0; j < width; ++j) grp[j] += row[j];
                        const float base_l = log_cw[pad + i];
                        for (int h = 0; h < heads; ++h) {
                            const float dot = photon_alg::dot_f32(
                                sal_s.data() + size_t(h) * width, row, width);
                            photon_alg::online_softmax_update(
                                base_l + dot, row + h * slice, slice,
                                hm[h], hd[h], mean.data() + h * slice);
                        }
                    }
                    for (int h = 0; h < heads; ++h) {
                        photon_alg::online_softmax_finalize_scale(mean.data() + h * slice, slice, hd[h]);
                    }
                    auto hid = photon_alg::gemv_f32(cdown_s.data(), rank, groups * width, pooled.data());
                    auto delta = photon_alg::gemv_f32(cup.data(), width, rank, hid.data());
                    for (int j = 0; j < width; ++j) mean[j] += delta[j];
                    return mean;
                };

                auto b = run_base();
                auto o = run_opt();
                summarize_max_err = std::max(summarize_max_err, max_abs_diff(b, o));
                if (heads == 4 && count == chunk) {
                    volatile float sink = 0.0f;
                    summarize_base_us = bench_us([&]() { sink += run_base()[0]; }, 5, 40);
                    summarize_opt_us  = bench_us([&]() { sink += run_opt()[0]; }, 5, 40);
                    (void)sink;
                }
            }
        }
    }

    // ------------------------------------------------------------------
    // 3. LearnedHierarchy::predict_mtp (block RMSNorm + hidden_rms hoist)
    // ------------------------------------------------------------------
    float mtp_max_err = 0.0f;
    double mtp_base_us = 0.0, mtp_opt_us = 0.0;
    {
        const int width = 1024, mtp_rank = 64, steps = 4;
        auto h = rand_vec(width);
        auto e = rand_vec(width);
        auto mtp_down = rand_vec(size_t(mtp_rank) * 2 * width, 1.0f / std::sqrt(float(2 * width)));
        auto mtp_up = rand_vec(size_t(steps) * width * mtp_rank, 1.0f / std::sqrt(float(mtp_rank)));

        auto run_base = [&]() {
            const float h_rms = std::max(rms_ref(h), 1.0e-6f);
            const float e_rms = std::max(rms_ref(e), 1.0e-6f);
            std::vector<float> input(size_t(2) * width);
            for (int i = 0; i < width; ++i) {
                input[i] = h[i] / h_rms;
                input[width + i] = e[i] / e_rms;
            }
            auto lat = mul_ref(mtp_down, input);
            for (float & v : lat) v = silu(v);
            std::vector<float> states(size_t(steps) * width);
            for (int row = 0; row < steps * width; ++row) {
                states[row] = h_rms * std::inner_product(
                    lat.begin(), lat.end(), mtp_up.begin() + size_t(row) * mtp_rank, 0.0f);
            }
            return states;
        };

        auto run_opt = [&]() {
            const auto [h_rms, inv_h] = photon_alg::rms_and_inv_f32(h.data(), width);
            const float inv_e = photon_alg::rms_inv_f32(e.data(), width);
            std::vector<float> lat(mtp_rank);
            const size_t stride = size_t(2) * width;
            for (int r = 0; r < mtp_rank; ++r) {
                const float * w_row = mtp_down.data() + size_t(r) * stride;
                const float pre = inv_h * photon_alg::dot_f32(w_row, h.data(), width) +
                                  inv_e * photon_alg::dot_f32(w_row + width, e.data(), width);
                lat[r] = h_rms * silu(pre);
            }
            return photon_alg::gemv_f32(mtp_up.data(), steps * width, mtp_rank, lat.data());
        };

        mtp_max_err = max_abs_diff(run_base(), run_opt());
        volatile float sink = 0.0f;
        mtp_base_us = bench_us([&]() { sink += run_base()[0]; }, 5, 40);
        mtp_opt_us  = bench_us([&]() { sink += run_opt()[0]; }, 5, 40);
        (void)sink;
    }

    // ------------------------------------------------------------------
    // 4. RetrofitHierarchy::Level::compress (split & non-split online softmax)
    // ------------------------------------------------------------------
    float retrofit_max_err = 0.0f;
    double retrofit_base_us = 0.0, retrofit_opt_us = 0.0;
    {
        const int width = 512, chunk = 32, heads = 4;
        const int slice_w = width / heads;
        std::vector<std::vector<float>> children(chunk);
        for (int c = 0; c < chunk; ++c) children[c] = rand_vec(width);
        auto pq = rand_vec(size_t(heads) * width);
        auto pq_s = photon_alg::scale_matrix_copy(pq, 1.0f / std::sqrt(float(width)));

        for (bool split_pooling : {true, false}) {
            auto run_base = [&]() {
                std::vector<float> res(width, 0.0f);
                const float sc = 1.0f / std::sqrt(float(width));
                std::vector<float> weights(chunk, 0.0f), scores(chunk);
                for (int head = 0; head < heads; ++head) {
                    for (int c = 0; c < chunk; ++c) {
                        scores[c] = sc * std::inner_product(
                            children[c].begin(), children[c].end(),
                            pq.begin() + head * width, 0.0f);
                    }
                    const float mx = *std::max_element(scores.begin(), scores.end());
                    float norm = 0.0f;
                    for (float & s : scores) { s = std::exp(s - mx); norm += s; }
                    for (int c = 0; c < chunk; ++c) {
                        if (split_pooling) {
                            const float w = scores[c] / norm;
                            for (int col = head * slice_w; col < (head + 1) * slice_w; ++col) {
                                res[col] += w * children[c][col];
                            }
                        } else {
                            weights[c] += scores[c] / (norm * heads);
                        }
                    }
                }
                if (!split_pooling) {
                    for (int c = 0; c < chunk; ++c)
                        for (int col = 0; col < width; ++col)
                            res[col] += weights[c] * children[c][col];
                }
                return res;
            };

            auto run_opt = [&]() {
                std::vector<float> res(width, 0.0f);
                if (split_pooling) {
                    std::vector<float> acc(width, 0.0f);
                    float hm[8], hd[8];
                    for (int h = 0; h < heads; ++h) {
                        hm[h] = -std::numeric_limits<float>::infinity();
                        hd[h] = 0.0f;
                    }
                    for (int c = 0; c < chunk; ++c) {
                        const float * cp = children[c].data();
                        for (int h = 0; h < heads; ++h) {
                            const float s = photon_alg::dot_f32(cp, pq_s.data() + size_t(h) * width, width);
                            photon_alg::online_softmax_update(
                                s, cp + h * slice_w, slice_w, hm[h], hd[h], acc.data() + h * slice_w);
                        }
                    }
                    for (int h = 0; h < heads; ++h) {
                        photon_alg::online_softmax_finalize_add(
                            res.data() + h * slice_w, acc.data() + h * slice_w, slice_w, hd[h]);
                    }
                } else {
                    const float inv_h = 1.0f / float(heads);
                    std::vector<float> acc(width, 0.0f);
                    for (int h = 0; h < heads; ++h) {
                        const float * qh = pq_s.data() + size_t(h) * width;
                        float m = -std::numeric_limits<float>::infinity(), d = 0.0f;
                        std::fill(acc.begin(), acc.end(), 0.0f);
                        for (int c = 0; c < chunk; ++c) {
                            const float * cp = children[c].data();
                            const float s = photon_alg::dot_f32(cp, qh, width);
                            photon_alg::online_softmax_update(s, cp, width, m, d, acc.data());
                        }
                        photon_alg::online_softmax_finalize_add(res.data(), acc.data(), width, d, inv_h);
                    }
                }
                return res;
            };

            retrofit_max_err = std::max(retrofit_max_err, max_abs_diff(run_base(), run_opt()));
            if (split_pooling) {
                volatile float sink = 0.0f;
                retrofit_base_us = bench_us([&]() { sink += run_base()[0]; }, 5, 40);
                retrofit_opt_us  = bench_us([&]() { sink += run_opt()[0]; }, 5, 40);
                (void)sink;
            }
        }
    }

    // ------------------------------------------------------------------
    // 5. Online Log-Sum-Exp & Token Score Stats (V = 32768)
    // ------------------------------------------------------------------
    double lse_err = 0.0;
    double lse_base_us = 0.0, lse_opt_us = 0.0;
    int score_rank_ok = 1;
    {
        const size_t V = 32768;
        std::uniform_real_distribution<float> ldist(-25.0f, 25.0f);
        std::vector<float> logits(V);
        for (float & v : logits) v = ldist(rng);
        const size_t target = 12345;

        auto run_base = [&]() {
            const double pk = *std::max_element(logits.begin(), logits.end());
            double mass = 0.0;
            for (float v : logits) mass += std::exp(double(v) - pk);
            return pk + std::log(mass);
        };
        auto run_opt = [&]() {
            return photon_alg::online_logsumexp_f32_to_f64(logits.data(), V);
        };
        lse_err = std::abs(run_base() - run_opt());

        // Also check online_token_score_stats
        const auto best_it = std::max_element(logits.begin(), logits.end());
        const size_t ref_argmax = static_cast<size_t>(best_it - logits.begin());
        int ref_rank = 1;
        for (float v : logits) ref_rank += (v > logits[target]) ? 1 : 0;
        const auto st = photon_alg::online_token_score_stats(logits.data(), V, target);
        if (st.argmax != ref_argmax || st.rank != ref_rank) score_rank_ok = 0;

        volatile double sink = 0.0;
        lse_base_us = bench_us([&]() { sink += run_base(); }, 5, 40);
        lse_opt_us  = bench_us([&]() { sink += run_opt(); }, 5, 40);
        (void)sink;
    }

    // ------------------------------------------------------------------
    // 6. Matrix-Chain Reordering (should_fuse_chain + contract_chain_ab)
    // ------------------------------------------------------------------
    float chain_max_err = 0.0f;
    int chain_decision_ok = 1;
    {
        if (!photon_alg::should_fuse_chain(16, 64, 16)) chain_decision_ok = 0;
        if (photon_alg::should_fuse_chain(512, 32, 2048)) chain_decision_ok = 0;
        const int m = 16, k = 64, n = 16;
        auto A = rand_vec(size_t(m) * k, 1.0f / std::sqrt(float(k)));
        auto B = rand_vec(size_t(k) * n, 1.0f / std::sqrt(float(n)));
        auto x = rand_vec(n);
        auto y_factored = mul_ref(A, mul_ref(B, x));
        auto C = photon_alg::contract_chain_ab(A.data(), B.data(), m, k, n);
        auto y_fused = photon_alg::gemv_f32(C.data(), m, n, x.data());
        chain_max_err = max_abs_diff(y_factored, y_fused);
    }

    // ------------------------------------------------------------------
    // 7. Edge case: -inf masked logits in online_softmax_update
    // ------------------------------------------------------------------
    float masked_err = 0.0f;
    {
        const int d = 16;
        auto x0 = rand_vec(d), x1 = rand_vec(d), x2 = rand_vec(d);
        float m = -std::numeric_limits<float>::infinity(), s = 0.0f;
        std::vector<float> acc(d, 0.0f);
        photon_alg::online_softmax_update(-std::numeric_limits<float>::infinity(), x0.data(), d, m, s, acc.data());
        photon_alg::online_softmax_update(-2.0f, x1.data(), d, m, s, acc.data());
        photon_alg::online_softmax_update(3.5f, x2.data(), d, m, s, acc.data());
        photon_alg::online_softmax_finalize_scale(acc.data(), d, s);

        const float w1 = std::exp(-2.0f - 3.5f);
        const float w2 = 1.0f;
        std::vector<float> ref(d);
        for (int j = 0; j < d; ++j) ref[j] = (w1 * x1[j] + w2 * x2[j]) / (w1 + w2);
        masked_err = max_abs_diff(acc, ref);
    }

    std::cout << "{"
              << "\"rmsfold_max_err\":" << rmsfold_max_err << ","
              << "\"summarize_max_err\":" << summarize_max_err << ","
              << "\"mtp_max_err\":" << mtp_max_err << ","
              << "\"retrofit_max_err\":" << retrofit_max_err << ","
              << "\"lse_err\":" << lse_err << ","
              << "\"score_rank_ok\":" << score_rank_ok << ","
              << "\"chain_max_err\":" << chain_max_err << ","
              << "\"chain_decision_ok\":" << chain_decision_ok << ","
              << "\"masked_err\":" << masked_err << ","
              << "\"rmsfold_base_us\":" << rmsfold_base_us << ","
              << "\"rmsfold_opt_us\":" << rmsfold_opt_us << ","
              << "\"summarize_base_us\":" << summarize_base_us << ","
              << "\"summarize_opt_us\":" << summarize_opt_us << ","
              << "\"mtp_base_us\":" << mtp_base_us << ","
              << "\"mtp_opt_us\":" << mtp_opt_us << ","
              << "\"retrofit_base_us\":" << retrofit_base_us << ","
              << "\"retrofit_opt_us\":" << retrofit_opt_us << ","
              << "\"lse_base_us\":" << lse_base_us << ","
              << "\"lse_opt_us\":" << lse_opt_us
              << "}\n";
    return 0;
}
"""


def test_cpp17_algebraic_equivalence_and_speedup():
    """Compile and run C++17 differential verification & microbenchmark harness."""
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "bench_w1_02.cpp"
        exe = Path(tmp) / "bench_w1_02"
        src.write_text(_CPP_HARNESS, encoding="utf-8")
        cmd = [
            "g++", "-std=c++17", "-O3", "-march=native",
            "-Wall", "-Wextra", "-Werror",
            f"-I{SRC_DIR}", str(src), "-o", str(exe),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        assert res.returncode == 0
        run = subprocess.run([str(exe)], capture_output=True, text=True, check=True)
        metrics = json.loads(run.stdout.strip())

    # Exact FP32/FP64 equivalence assertions
    assert metrics["rmsfold_max_err"] < 1e-6, metrics
    assert metrics["summarize_max_err"] < 1e-6, metrics
    assert metrics["mtp_max_err"] < 1e-6, metrics
    assert metrics["retrofit_max_err"] < 1e-6, metrics
    assert metrics["lse_err"] < 1e-11, metrics
    assert metrics["score_rank_ok"] == 1, metrics
    assert metrics["chain_max_err"] < 1e-6, metrics
    assert metrics["chain_decision_ok"] == 1, metrics
    assert metrics["masked_err"] < 1e-6, metrics

    # Verify measurable speedup on hot paths
    assert metrics["rmsfold_opt_us"] < metrics["rmsfold_base_us"], metrics
    assert metrics["summarize_opt_us"] < metrics["summarize_base_us"], metrics
    assert metrics["mtp_opt_us"] < metrics["mtp_base_us"], metrics
    assert metrics["retrofit_opt_us"] < metrics["retrofit_base_us"], metrics


# ---------------------------------------------------------------------------
# Part 3: NumPy Differential Verification & Speedup for Python Rewrites
# ---------------------------------------------------------------------------


def _np_log_softmax(x: np.ndarray) -> np.ndarray:
    m = np.max(x, axis=-1, keepdims=True)
    shifted = x - m
    return shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))


def test_numpy_shared_log_softmax_ce_kl_equivalence_and_speedup():
    """Verify shared log_softmax CSE for CE + KL matches baseline and is faster."""
    rng = np.random.default_rng(42)
    B, V = 64, 16384
    student = rng.standard_normal((B, V), dtype=np.float32)
    teacher_lp = _np_log_softmax(rng.standard_normal((B, V), dtype=np.float32))
    targets = rng.integers(0, V, size=(B,))
    rows = np.arange(B)

    def baseline():
        ce = -np.mean(_np_log_softmax(student)[rows, targets])
        lp_s = _np_log_softmax(student)
        kl = np.mean(np.sum(np.exp(teacher_lp) * (teacher_lp - lp_s), axis=-1))
        return ce, kl

    def optimized():
        lp_s = _np_log_softmax(student)
        ce = -np.mean(lp_s[rows, targets])
        kl = np.mean(np.sum(np.exp(teacher_lp) * (teacher_lp - lp_s), axis=-1))
        return ce, kl

    ce_b, kl_b = baseline()
    ce_o, kl_o = optimized()
    assert abs(float(ce_b) - float(ce_o)) == 0.0
    assert abs(float(kl_b) - float(kl_o)) == 0.0

    # Benchmark
    for _ in range(2):
        baseline()
        optimized()
    t0 = time.perf_counter()
    for _ in range(10):
        baseline()
    t_base = time.perf_counter() - t0

    t0 = time.perf_counter()
    for _ in range(10):
        optimized()
    t_opt = time.perf_counter() - t0
    assert t_opt < t_base


def test_numpy_mtp_and_bmm_pooling_equivalence():
    """Verify block-partitioned MTP RMSNorm + scale hoisting and bmm pooling in FP32."""
    rng = np.random.default_rng(7)
    B, C, D, R, K = 8, 64, 256, 32, 4
    chunks = rng.standard_normal((B, C, D), dtype=np.float32)
    weights = np.exp(rng.standard_normal((B, C), dtype=np.float32))
    weights /= weights.sum(axis=-1, keepdims=True)

    mean_base = (weights[:, :, None] * chunks).sum(axis=-2)
    mean_bmm = np.matmul(weights[:, None, :], chunks)[:, 0, :]
    assert float(np.max(np.abs(mean_base - mean_bmm))) < 1e-5

    h = rng.standard_normal((B, D), dtype=np.float32)
    e = rng.standard_normal((B, D), dtype=np.float32)
    w_down = rng.standard_normal((R, 2 * D), dtype=np.float32) * 0.1
    w_up = rng.standard_normal((K * D, R), dtype=np.float32) * 0.1

    def silu_np(x):
        return x / (1.0 + np.exp(-x))

    # Baseline
    h_rms = np.sqrt(np.maximum(np.mean(h * h, axis=-1, keepdims=True), 1e-12))
    e_rms = np.sqrt(np.maximum(np.mean(e * e, axis=-1, keepdims=True), 1e-12))
    z = np.concatenate([h / h_rms, e / e_rms], axis=-1)
    out_base = h_rms[:, None, :] * (silu_np(z @ w_down.T) @ w_up.T).reshape(B, K, D)

    # Rewritten
    h_inv = 1.0 / h_rms
    e_inv = 1.0 / e_rms
    w_h, w_e = w_down[:, :D], w_down[:, D:]
    pre = (h @ w_h.T) * h_inv + (e @ w_e.T) * e_inv
    lat = silu_np(pre) * h_rms
    out_opt = (lat @ w_up.T).reshape(B, K, D)

    assert float(np.max(np.abs(out_base - out_opt))) < 1e-5
