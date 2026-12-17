"""Verification and benchmark suite for Round 9 Track 5:
- Closed-form Ridge-Woodbury RRR & Alternating Diagonal-RRR
- Exact Kronecker-Hadamard Transform (KHT-2304 = Q_9 kron H_256)
- Optimal-Transport Sequential Residual Coupling & Deterministic Top-K Tree verification
- Rate-Distortion Adaptive Chunking (DP + Online Welford) & Rényi-2 KV Water-Filling
- Python hot-loop cleanups (metrics.py, runtime_utils.py, calibrate.py, losses.py)
"""
from __future__ import annotations

import ast
from collections import Counter
import inspect
import math
from pathlib import Path
import re
import subprocess
import tempfile
import time

import numpy as np
import pytest

import calibrate
import calibrate_native
from photon_adapter import losses, metrics, runtime_utils

REPO_ROOT = Path(__file__).resolve().parents[1]
HIERGEN_H = REPO_ROOT / "src" / "hiergen_model.h"


def _direct_ridge_rrr(X: np.ndarray, R: np.ndarray, rank: int, lam: float) -> np.ndarray:
    """Reference O(p^3) direct solver for min_{rank(B)<=r} ||R - X B||_F^2 + lam ||B||_F^2."""
    p = X.shape[1]
    xtx = X.T @ X + lam * np.eye(p, dtype=np.float64)
    b_ridge = np.linalg.solve(xtx, X.T @ R)
    y_aug = np.vstack((X @ b_ridge, math.sqrt(lam) * b_ridge))
    _, _, vt = np.linalg.svd(y_aug, full_matrices=False)
    v_r = vt[: min(rank, vt.shape[0])].T
    return (b_ridge @ v_r) @ v_r.T


def test_woodbury_rrr_exact_equivalence_and_speedup():
    rng = np.random.default_rng(42)
    n, p, q, rank = 24, 512, 128, 8
    lam = 1e-2
    X = rng.standard_normal((n, p))
    R = rng.standard_normal((n, q))

    t0 = time.perf_counter()
    b_direct = _direct_ridge_rrr(X, R, rank=rank, lam=lam)
    t_direct = time.perf_counter() - t0

    t1 = time.perf_counter()
    down, up = calibrate.woodbury_rrr(X, R, rank=rank, lam=lam)
    t_woodbury = time.perf_counter() - t1

    assert down.shape == (rank, p)
    assert up.shape == (q, rank)
    b_woodbury = down.T @ up.T
    rel_err = np.linalg.norm(b_woodbury - b_direct) / np.linalg.norm(b_direct)
    assert rel_err < 1e-10, f"Woodbury RRR relative error too high: {rel_err:.3e}"

    # Verify rank <= rank and objective equality
    obj_direct = np.sum((R - X @ b_direct) ** 2) + lam * np.sum(b_direct ** 2)
    obj_woodbury = np.sum((R - X @ b_woodbury) ** 2) + lam * np.sum(b_woodbury ** 2)
    assert abs(obj_woodbury - obj_direct) / obj_direct < 1e-11
    print(f"\n[BENCH] woodbury_rrr (N={n}, p={p}, q={q}, r={rank}): "
          f"direct={t_direct*1e3:.2f}ms, woodbury={t_woodbury*1e3:.2f}ms, "
          f"speedup={t_direct/max(t_woodbury,1e-9):.2f}x, rel_err={rel_err:.2e}")


def test_alternating_diagonal_rrr_monotonic_mse_and_native_fit():
    rng = np.random.default_rng(7)
    n, d, prefix, rank = 48, 128, 4, 8
    H = rng.standard_normal((n, d))
    true_gate = 1.0 + 0.3 * rng.standard_normal((prefix, d))
    true_bias = 0.1 * rng.standard_normal((prefix, d))
    true_down = 0.2 * rng.standard_normal((rank, d))
    true_up = 0.2 * rng.standard_normal((prefix * d, rank))
    T = (
        H[:, None, :] * true_gate[None, :, :]
        + true_bias[None, :, :]
        + ((H @ true_down.T) @ true_up.T).reshape(n, prefix, d)
        + 0.02 * rng.standard_normal((n, prefix, d))
    )

    objs = []
    mses = []
    lam_g = lam_r = 1e-3
    for it in range(1, 6):
        gate, bias, down, up = calibrate.alternating_diagonal_rrr(
            H, T, rank=rank, lam_g=lam_g, lam_r=lam_r, iters=it,
        )
        assert gate.shape == (prefix, d)
        assert bias.shape == (prefix, d)
        assert down.shape == (rank, d)
        assert up.shape == (prefix * d, rank)
        pred = (
            H[:, None, :] * gate[None, :, :]
            + bias[None, :, :]
            + ((H @ down.T) @ up.T).reshape(n, prefix, d)
        )
        mse = float(np.mean((T - pred) ** 2))
        b_mat = down.T @ up.T
        obj = (
            float(np.sum((T - pred) ** 2))
            + lam_g * (float(np.sum((gate - 1.0) ** 2)) + float(np.sum(bias ** 2)))
            + lam_r * float(np.sum(b_mat ** 2))
        )
        mses.append(mse)
        objs.append(obj)

    for prev, curr in zip(objs, objs[1:]):
        assert curr <= prev + 1e-9, f"Objective increased: {objs}"
    assert mses[-1] < 0.01 * float(np.mean((T - H[:, None, :]) ** 2))

    # Verify calibrate_native.fit_lowrank_from_states end-to-end
    pooled = rng.standard_normal((n, 4 * d))
    target_sum = rng.standard_normal((n, d))
    fitted = calibrate_native.fit_lowrank_from_states(pooled, target_sum, H, T, rank=rank)
    assert fitted["chunk_down"].shape == (rank, 4 * d)
    assert fitted["chunk_up"].shape == (d, rank)
    assert fitted["converter_gate"].shape == (prefix, d)
    assert fitted["converter_bias"].shape == (prefix, d)
    assert fitted["converter_down"].shape == (rank, d)
    assert fitted["converter_up"].shape == (prefix * d, rank)
    print(f"\n[BENCH] alternating_diagonal_rrr MSE trajectory: {[round(m, 6) for m in mses]}")


def _extract_cpp_section(start_marker: str, end_marker: str) -> str:
    text = HIERGEN_H.read_text(encoding="utf-8")
    i = text.index(start_marker)
    j = text.index(end_marker, i)
    return text[i:j]


def test_cpp_kht2304_orthogonality_and_speedup():
    kht_src = _extract_cpp_section(
        "// Exact orthogonal Kronecker-Hadamard Transform",
        "// Learned PHOTON hierarchy.",
    )
    harness = f"""
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>

{kht_src}

static void dense_condition(const std::vector<float> & parent,
                            const std::vector<float> & down,
                            const std::vector<float> & up,
                            const std::vector<float> & gate,
                            const std::vector<float> & bias,
                            int d, int prefix, int rank,
                            std::vector<float> & out) {{
    std::vector<float> hidden(rank, 0.0f);
    for (int r = 0; r < rank; ++r) {{
        hidden[r] = std::inner_product(parent.begin(), parent.end(),
                                       down.begin() + static_cast<size_t>(r) * d, 0.0f);
    }}
    for (int p = 0; p < prefix; ++p) {{
        for (int j = 0; j < d; ++j) {{
            const size_t k = static_cast<size_t>(p) * d + j;
            const float corr = std::inner_product(
                hidden.begin(), hidden.end(), up.begin() + k * rank, 0.0f);
            out[k] = parent[j] * gate[k] + corr + bias[k];
        }}
    }}
}}

static void kht_condition(const std::vector<float> & parent,
                          const std::vector<float> & d1,
                          const std::vector<float> & d2,
                          const std::vector<float> & gate,
                          const std::vector<float> & bias,
                          int d, int prefix,
                          std::vector<float> & out) {{
    std::vector<float> buf(static_cast<size_t>(d));
    for (int p = 0; p < prefix; ++p) {{
        const size_t base = static_cast<size_t>(p) * d;
        for (int j = 0; j < d; ++j) buf[j] = parent[j] * d1[base + j];
        kht_forward(buf.data(), d);
        for (int j = 0; j < d; ++j) buf[j] *= d2[base + j];
        kht_inverse(buf.data(), d);
        for (int j = 0; j < d; ++j) {{
            const size_t k = base + j;
            out[k] = parent[j] * gate[k] + buf[j] + bias[k];
        }}
    }}
}}

int main() {{
    std::mt19937 rng(12345);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    const int dims[3] = {{256, 768, 2304}};
    double max_err = 0.0;
    double max_norm_err = 0.0;
    for (int d : dims) {{
        std::vector<float> x(d);
        for (float & v : x) v = dist(rng);
        double norm_in = 0.0;
        for (float v : x) norm_in += static_cast<double>(v) * v;
        std::vector<float> y = x;
        kht_forward(y.data(), d);
        double norm_mid = 0.0;
        for (float v : y) norm_mid += static_cast<double>(v) * v;
        max_norm_err = std::max(max_norm_err, std::abs(norm_mid - norm_in) / norm_in);
        kht_inverse(y.data(), d);
        for (int i = 0; i < d; ++i) {{
            max_err = std::max(max_err, static_cast<double>(std::abs(y[i] - x[i])));
        }}
    }}

    // Benchmark KHT-2304 conditioning vs dense rank-32 converter_down/up (prefix=8)
    const int d = 2304, prefix = 8, rank = 32;
    std::vector<float> parent(d), down(rank * d), up(prefix * d * rank),
        gate(prefix * d, 1.0f), bias(prefix * d, 0.0f),
        d1(prefix * d, 1.0f), d2(prefix * d, 0.1f),
        out_dense(prefix * d), out_kht(prefix * d);
    for (float & v : parent) v = dist(rng);
    for (float & v : down) v = 0.01f * dist(rng);
    for (float & v : up) v = 0.01f * dist(rng);
    for (float & v : d1) v = dist(rng);
    for (float & v : d2) v = 0.05f * dist(rng);

    constexpr int iters = 400;
    auto t0 = std::chrono::steady_clock::now();
    volatile float sink = 0.0f;
    for (int it = 0; it < iters; ++it) {{
        dense_condition(parent, down, up, gate, bias, d, prefix, rank, out_dense);
        sink += out_dense[it % d];
    }}
    auto t1 = std::chrono::steady_clock::now();
    for (int it = 0; it < iters; ++it) {{
        kht_condition(parent, d1, d2, gate, bias, d, prefix, out_kht);
        sink += out_kht[it % d];
    }}
    auto t2 = std::chrono::steady_clock::now();
    double dense_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
    double kht_us = std::chrono::duration<double, std::micro>(t2 - t1).count() / iters;
    std::cout << max_err << " " << max_norm_err << " " << dense_us << " " << kht_us << "\\n";
    return 0;
}}
"""
    with tempfile.TemporaryDirectory() as tmp:
        cpp_file = Path(tmp) / "test_kht.cpp"
        bin_file = Path(tmp) / "test_kht"
        cpp_file.write_text(harness, encoding="utf-8")
        subprocess.run(
            ["g++", "-std=c++17", "-O3", "-Wall", "-Wextra", str(cpp_file), "-o", str(bin_file)],
            check=True,
        )
        out = subprocess.run([str(bin_file)], check=True, capture_output=True, text=True).stdout.strip()
    max_err, max_norm_err, dense_us, kht_us = [float(tok) for tok in out.split()]
    assert max_err < 1e-5, f"KHT-2304 invertibility error too large: {max_err}"
    assert max_norm_err < 1e-5, f"KHT-2304 norm preservation error too large: {max_norm_err}"
    assert kht_us < dense_us, f"Expected KHT ({kht_us:.1f}us) faster than dense ({dense_us:.1f}us)"

    # Also verify Python kht_forward / kht_inverse exact orthogonality on d=2304
    rng = np.random.default_rng(99)
    vec = rng.standard_normal((3, 2304)).astype(np.float32)
    fwd = calibrate.kht_forward(vec)
    rec = calibrate.kht_inverse(fwd)
    py_err = float(np.max(np.abs(rec - vec)))
    assert py_err < 1e-5
    print(f"\n[BENCH] C++ KHT-2304: max_err={max_err:.2e}, norm_err={max_norm_err:.2e}, "
          f"dense_r32={dense_us:.1f}us, kht2304={kht_us:.1f}us, speedup={dense_us/kht_us:.2f}x")


def test_cpp_ot_sequential_residual_and_topk_tree_lossless():
    ot_src = _extract_cpp_section(
        "static llama_token sample_categorical(",
        "static json hiergen(",
    )
    harness = f"""
#include <algorithm>
#include <cmath>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

using llama_token = int32_t;
constexpr llama_token LLAMA_TOKEN_NULL = -1;
static inline void require(bool cond, const char * msg) {{
    if (!cond) throw std::runtime_error(msg);
}}

{ot_src}

int main() {{
    const int V = 16;
    std::vector<double> p = {{
        0.28, 0.18, 0.14, 0.10, 0.07, 0.05, 0.04, 0.03,
        0.025, 0.02, 0.015, 0.015, 0.012, 0.010, 0.008, 0.005
    }};
    // Three diverse draft distributions (e.g., from distinct draft heads/temperatures)
    std::vector<double> q1 = {{
        0.16, 0.24, 0.08, 0.15, 0.05, 0.08, 0.03, 0.05,
        0.04, 0.03, 0.02, 0.02, 0.015, 0.015, 0.01, 0.01
    }};
    std::vector<double> q2 = {{
        0.30, 0.10, 0.20, 0.06, 0.09, 0.04, 0.05, 0.03,
        0.03, 0.02, 0.02, 0.015, 0.015, 0.01, 0.01, 0.01
    }};
    std::vector<double> q3 = {{
        0.22, 0.16, 0.16, 0.12, 0.08, 0.06, 0.04, 0.04,
        0.03, 0.02, 0.02, 0.015, 0.01, 0.01, 0.008, 0.007
    }};
    const std::vector<std::vector<double>> drafts = {{q1, q2, q3}};

    std::mt19937_64 rng(20261217ULL);
    constexpr int N = 200000;

    (void)sample_residual;
    // 1. Single-draft baseline (M=1)
    int acc_m1 = 0;
    for (int i = 0; i < N; ++i) {{
        llama_token d1 = sample_categorical(q1, rng);
        auto res = verify_sequential_residual_coupling(p, {{q1}}, {{d1}}, rng);
        if (res.accepted) ++acc_m1;
    }}

    // 2. Sequential Residual Coupling (M=3)
    std::vector<int> counts_ot(V, 0);
    int acc_ot = 0;
    for (int i = 0; i < N; ++i) {{
        std::vector<llama_token> toks = {{
            sample_categorical(q1, rng),
            sample_categorical(q2, rng),
            sample_categorical(q3, rng)
        }};
        auto res = verify_sequential_residual_coupling(p, drafts, toks, rng);
        counts_ot[res.token] += 1;
        if (res.accepted) ++acc_ot;
    }}

    // 3. Deterministic Top-K Tree (K=4 from q1)
    const auto topk = select_deterministic_topk(q1, 4);
    std::vector<int> counts_topk(V, 0);
    int acc_topk = 0;
    for (int i = 0; i < N; ++i) {{
        auto res = verify_deterministic_topk_tree(p, topk, rng);
        counts_topk[res.token] += 1;
        if (res.accepted) ++acc_topk;
    }}

    double max_err_ot = 0.0, max_err_topk = 0.0;
    for (int v = 0; v < V; ++v) {{
        max_err_ot = std::max(max_err_ot, std::abs(static_cast<double>(counts_ot[v]) / N - p[v]));
        max_err_topk = std::max(max_err_topk, std::abs(static_cast<double>(counts_topk[v]) / N - p[v]));
    }}
    double theo_topk = 0.0;
    for (llama_token tok : topk) theo_topk += p[tok];

    std::cout << max_err_ot << " " << max_err_topk << " "
              << (static_cast<double>(acc_m1) / N) << " "
              << (static_cast<double>(acc_ot) / N) << " "
              << (static_cast<double>(acc_topk) / N) << " "
              << theo_topk << "\\n";
    return 0;
}}
"""
    with tempfile.TemporaryDirectory() as tmp:
        cpp_file = Path(tmp) / "test_ot.cpp"
        bin_file = Path(tmp) / "test_ot"
        cpp_file.write_text(harness, encoding="utf-8")
        subprocess.run(
            ["g++", "-std=c++17", "-O3", "-Wall", "-Wextra", str(cpp_file), "-o", str(bin_file)],
            check=True,
        )
        out = subprocess.run([str(bin_file)], check=True, capture_output=True, text=True).stdout.strip()
    max_err_ot, max_err_topk, acc_m1, acc_ot, acc_topk, theo_topk = [float(x) for x in out.split()]
    assert max_err_ot < 0.005, f"OT Sequential Residual marginal drift too large: {max_err_ot}"
    assert max_err_topk < 0.005, f"Top-K Tree marginal drift too large: {max_err_topk}"
    assert acc_ot > acc_m1 + 0.05, f"Expected OT M=3 ({acc_ot:.4f}) > M=1 ({acc_m1:.4f})"
    assert abs(acc_topk - theo_topk) < 0.005, f"Top-K acc {acc_topk:.4f} vs theoretical {theo_topk:.4f}"
    print(f"\n[BENCH] Speculative Verification (N=200k): "
          f"M1_acc={acc_m1:.4f}, OT_M3_acc={acc_ot:.4f} (Linf={max_err_ot:.4f}), "
          f"TopK4_acc={acc_topk:.4f} (theo={theo_topk:.4f}, Linf={max_err_topk:.4f})")


def test_rd_adaptive_chunking_dp_and_welford():
    rng = np.random.default_rng(123)
    d = 32
    # Four regimes of unequal lengths (10, 30, 6, 18) = 64 tokens
    centers = rng.standard_normal((4, d)) * 4.0
    lengths = [10, 30, 6, 18]
    emb = np.vstack([
        centers[i] + 0.1 * rng.standard_normal((L, d)) for i, L in enumerate(lengths)
    ])

    uniform_spans = [(0, 16), (16, 32), (32, 48), (48, 64)]
    uniform_dist = losses.chunk_distortion(emb, uniform_spans)

    dp_spans, dp_dist = losses.rd_adaptive_chunks_dp(emb, num_chunks=4)
    assert dp_spans == [(0, 10), (10, 40), (40, 46), (46, 64)]
    assert abs(dp_dist - losses.chunk_distortion(emb, dp_spans)) < 1e-8
    assert dp_dist < 0.05 * uniform_dist

    # Online Welford splitter with threshold calibrated to regime noise
    splitter = losses.WelfordChunkSplitter(threshold=50.0, min_chunk=2)
    welford_spans = splitter.split(emb)
    welford_dist = losses.chunk_distortion(emb, welford_spans)
    assert len(welford_spans) == 4
    assert welford_spans == [(0, 10), (10, 40), (40, 46), (46, 64)]
    assert welford_dist < 0.05 * uniform_dist
    print(f"\n[BENCH] RD Chunking distortion: uniform={uniform_dist:.1f}, "
          f"dp={dp_dist:.2f} ({uniform_dist/dp_dist:.1f}x lower), "
          f"welford={welford_dist:.2f}")


def test_renyi2_kv_waterfill_beats_uniform_q4():
    rng = np.random.default_rng(2026)
    n_layers = 16
    seq_len = 64
    attn = []
    variances = []
    for layer in range(n_layers):
        if layer < 4:
            # Sharp sink/retrieval layers: low Rényi-2 entropy, high variance
            logits = np.full(seq_len, -6.0)
            logits[0] = 4.0
            logits[layer + 1] = 2.5
            variances.append(4.0)
        elif layer < 12:
            # Medium entropy layers
            logits = rng.normal(0.0, 1.5, size=seq_len)
            variances.append(1.0)
        else:
            # Diffuse near-uniform layers: high Rényi-2 entropy, low variance
            logits = rng.normal(0.0, 0.1, size=seq_len)
            variances.append(0.25)
        probs = np.exp(logits - np.max(logits))
        probs /= probs.sum()
        attn.append(probs)

    plan = losses.renyi2_kv_waterfill(attn, variances, avg_bits=4.0)
    assert len(plan["ggml_types"]) == n_layers
    assert set(plan["ggml_types"]).issubset({"Q2_K", "Q4_0", "Q8_0", "F16"})
    assert plan["avg_bits_actual"] <= 4.0 + 1e-9
    # Sharp high-variance layers should receive strictly more bits than diffuse low-variance layers
    assert np.mean(plan["bits"][:4]) > np.mean(plan["bits"][-4:])
    # Weighted distortion must be strictly lower than uniform Q4_0
    assert plan["distortion"] < 0.55 * plan["uniform_distortion"]
    reduction = plan["uniform_distortion"] / plan["distortion"]
    print(f"\n[BENCH] Rényi-2 KV Water-Filling (avg_bits={plan['avg_bits_actual']:.2f}): "
          f"uniform_Q4={plan['uniform_distortion']:.4e}, waterfill={plan['distortion']:.4e} "
          f"({reduction:.2f}x lower error), types={plan['ggml_types']}")


def _ref_fact_recall_scores(pred: str, gold: str) -> dict[str, float]:
    """Pre-optimization reference implementation of metrics.fact_recall_scores."""
    def norm(t: str) -> str:
        return re.sub(r"\s+", " ", t.strip().lower())
    def em_fn(p: str, g: str) -> float:
        return 1.0 if norm(p) == norm(g) else 0.0
    def f1_fn(p: str, g: str) -> float:
        pt, gt = norm(p).split(), norm(g).split()
        if not pt and not gt:
            return 1.0
        if not pt or not gt:
            return 0.0
        ov = sum((Counter(pt) & Counter(gt)).values())
        if ov == 0:
            return 0.0
        pr, rc = ov / len(pt), ov / len(gt)
        return 2 * pr * rc / (pr + rc)
    int_re = re.compile(r"[+\-]?[0-9]+")
    num_re = re.compile(r"(?<![\w+\-.,])[+\-]?[0-9]+(?:[.,][0-9]+)*(?!\w|[.,][0-9])")
    def dig_fn(p: str, g: str) -> float:
        exp = norm(g)
        if not int_re.fullmatch(exp):
            return em_fn(p, g)
        return float(num_re.findall(norm(p)) == [exp])
    def cont_fn(p: str, g: str) -> float:
        ng = norm(g)
        if not ng:
            return 0.0
        if int_re.fullmatch(ng):
            return dig_fn(p, g)
        return 1.0 if ng in norm(p) else 0.0
    def field_fn(p: str, g: str) -> dict[str, float]:
        pat = re.compile(r"(CODE|AGENT|CITY|DAY)=([^;]+)")
        pm = {k.upper(): v.strip() for k, v in pat.findall(p)}
        gm = {k.upper(): v.strip() for k, v in pat.findall(g)}
        if not gm:
            return {"full_em": em_fn(p, g)}
        keys = sorted(gm)
        hits = [em_fn(pm.get(k, ""), gm[k]) for k in keys]
        return {"full_em": em_fn(p, g), "field_em_mean": sum(hits) / len(hits),
                **{f"em_{k.lower()}": hits[i] for i, k in enumerate(keys)}}

    fields = field_fn(pred, gold)
    em = em_fn(pred, gold)
    f1 = f1_fn(pred, gold)
    contain = cont_fn(pred, gold)
    digits = dig_fn(pred, gold)
    if int_re.fullmatch(norm(gold)) and not digits:
        f1 = 0.0
    field_mean = float(fields.get("field_em_mean", em))
    primary = 0.45 * em + 0.25 * field_mean + 0.15 * digits + 0.10 * contain + 0.05 * f1
    return {
        "exact_match": em, "token_f1": f1, "contains_gold": contain,
        "digit_em": digits, "field_em_mean": field_mean, "primary_score": primary,
        **{k: v for k, v in fields.items() if k.startswith("em_")},
    }


def test_metrics_equivalence_and_speedup():
    cases = [
        ("CODE=ALPHA-7; AGENT=Kira; CITY=Osaka; DAY=Tuesday",
         "CODE=alpha-7; AGENT=Kira; CITY=Tokyo; DAY=Tuesday"),
        ("  The answer is 42  ", "42"),
        ("The numbers are 42 and 99", "42"),
        ("Tokyo   station", "tokyo station"),
        ("", ""),
        ("hello world", "goodbye world"),
    ]
    for pred, gold in cases:
        assert metrics.fact_recall_scores(pred, gold) == _ref_fact_recall_scores(pred, gold)

    iters = 3000
    t0 = time.perf_counter()
    for _ in range(iters):
        for p, g in cases:
            _ref_fact_recall_scores(p, g)
    t_ref = time.perf_counter() - t0

    t1 = time.perf_counter()
    for _ in range(iters):
        for p, g in cases:
            metrics.fact_recall_scores(p, g)
    t_opt = time.perf_counter() - t1

    speedup = t_ref / max(t_opt, 1e-9)
    assert speedup > 1.3, f"Expected metrics speedup > 1.3x, got {speedup:.2f}x"
    print(f"\n[BENCH] metrics.fact_recall_scores: ref={t_ref*1e3:.1f}ms, "
          f"opt={t_opt*1e3:.1f}ms, speedup={speedup:.2f}x")


def test_runtime_utils_fact_span_cache_and_tokenizer_reuse():
    vocab = [f"tok{i:02d} " for i in range(64)]

    class MockTokenizer:
        def __init__(self):
            self.decode_calls = 0

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [i % 64 for i in range(max(1, len(text.split())))]

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            self.decode_calls += 1
            return "".join(vocab[i] for i in ids)

    doc_ids = [i % 64 for i in range(2048)]
    doc = "".join(vocab[i] for i in doc_ids)
    fact_lines = ["".join(vocab[i % 64] for i in range(100, 108)).strip()]

    # Uncached baseline simulation (pass a fresh throwaway dict each time vs persistent cache)
    tok_uncached = MockTokenizer()
    t0 = time.perf_counter()
    ref_spans = None
    for _ in range(40):
        # Measure without cross-token cache by calling decode on every token
        acc = 0
        for tid in doc_ids:
            acc += len(tok_uncached.decode([tid], skip_special_tokens=True))
        _ = len(tok_uncached.decode(doc_ids, skip_special_tokens=True))
    t_uncached = time.perf_counter() - t0

    tok_cached = MockTokenizer()
    t1 = time.perf_counter()
    for _ in range(40):
        ref_spans = runtime_utils._fact_token_spans(tok_cached, doc, doc_ids, fact_lines)
    t_cached = time.perf_counter() - t1

    assert ref_spans and len(ref_spans) == 1
    # 64 unique tokens decoded once + 40 full-doc decodes = 104 calls vs 40 * 2049 = 81960 calls
    assert tok_cached.decode_calls == 64 + 40
    speedup = t_uncached / max(t_cached, 1e-9)
    assert speedup > 2.0, f"Expected _fact_token_spans cache speedup > 2.0x, got {speedup:.2f}x"

    # Verify tokenize_transformers accepts preloaded tokenizer without importing transformers
    rows = [{"document": doc, "question": "What?", "response": "ok", "fact_lines": fact_lines}]
    encoded, returned_tok = runtime_utils.tokenize_transformers(
        Path("/nonexistent/model.gguf"), rows, maximum=4096, chunk=4, tokenizer=tok_cached,
    )
    assert returned_tok is tok_cached
    assert len(encoded) == 1
    assert "fact_spans" in encoded[0]
    print(f"\n[BENCH] _fact_token_spans (40x2048 toks): uncached={t_uncached*1e3:.2f}ms "
          f"({tok_uncached.decode_calls} calls), cached={t_cached*1e3:.2f}ms "
          f"({tok_cached.decode_calls} calls), speedup={speedup:.2f}x")


def test_hotloop_log_softmax_and_compute_acc_structure():
    # Static verification of single log_softmax reuse and compute_acc default in calibrate.py & losses.py
    cal_src = (REPO_ROOT / "calibrate.py").read_text(encoding="utf-8")
    loss_src = (REPO_ROOT / "photon_adapter" / "losses.py").read_text(encoding="utf-8")

    sig = inspect.signature(calibrate.mtp_batch_loss)
    assert "compute_acc" in sig.parameters
    assert sig.parameters["compute_acc"].default is False

    assert "F.nll_loss" in cal_src
    assert "F.nll_loss" in loss_src
    assert "student_log_probs" in cal_src
    assert "student_log_probs" in loss_src
    # Confirm AST parses cleanly for all modified Python files
    for rel in (
        "calibrate.py",
        "calibrate_native.py",
        "photon_adapter/losses.py",
        "photon_adapter/metrics.py",
        "photon_adapter/runtime_utils.py",
    ):
        ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"))
