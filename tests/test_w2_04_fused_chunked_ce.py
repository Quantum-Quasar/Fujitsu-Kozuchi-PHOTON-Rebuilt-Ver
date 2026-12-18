"""Tests and benchmarks for W2-04: Liger / Apple-CCE Fused Chunked Linear+CE+KL."""
from __future__ import annotations

import gc
import json
import os
import subprocess
import tempfile
import tracemalloc
from pathlib import Path

import numpy as np
import pytest

from photon_adapter.fused_chunked_ce import (
    TORCH_AVAILABLE,
    fused_chunked_ce,
    fused_chunked_ce_and_kl,
    fused_chunked_kl,
    torch_fused_chunked_ce,
    torch_fused_chunked_kl,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"


def _materialized_ce_reference(
    h: np.ndarray,
    w: np.ndarray,
    targets: np.ndarray,
    *,
    bias: np.ndarray | None = None,
    ignore_index: int = -100,
    reduction: str = "mean",
    softcap: float | None = None,
):
    """Full [N, V] materialized cross-entropy reference in fp64 for ground truth."""
    h64 = h.astype(np.float64)
    w64 = w.astype(np.float64)
    u = h64 @ w64.T
    if bias is not None:
        u = u + bias.astype(np.float64)
    if softcap is not None:
        tanh_u = np.tanh(u / softcap)
        z = tanh_u * softcap
    else:
        tanh_u = None
        z = u

    max_z = np.max(z, axis=1, keepdims=True)
    lse = max_z[:, 0] + np.log(np.sum(np.exp(z - max_z), axis=1))
    valid = targets != ignore_index
    n_valid = int(np.sum(valid))
    rows = np.nonzero(valid)[0]
    per_tok = np.zeros(len(targets), dtype=np.float64)
    if n_valid > 0:
        per_tok[rows] = lse[rows] - z[rows, targets[rows]]

    if reduction == "mean":
        loss = float(np.sum(per_tok) / n_valid) if n_valid > 0 else 0.0
    elif reduction == "sum":
        loss = float(np.sum(per_tok))
    else:
        loss = per_tok

    probs = np.exp(z - lse[:, None])
    dz = np.zeros_like(probs)
    if n_valid > 0:
        dz[rows] = probs[rows]
        dz[rows, targets[rows]] -= 1.0
        if reduction == "mean":
            dz /= n_valid
    if tanh_u is not None:
        dz *= (1.0 - tanh_u * tanh_u)

    grad_h = dz @ w64
    grad_w = dz.T @ h64
    grad_b = np.sum(dz, axis=0) if bias is not None else None
    return loss, grad_h, grad_w, grad_b


def _materialized_kl_reference(
    h_t: np.ndarray,
    h_s: np.ndarray,
    w: np.ndarray,
    *,
    bias: np.ndarray | None = None,
    temperature: float = 1.0,
    scale_by_temp_sq: bool = True,
    reduction: str = "batchmean",
    softcap: float | None = None,
):
    """Full [N, V] materialized D_KL(p_T || p_S) reference in fp64."""
    ht64 = h_t.astype(np.float64)
    hs64 = h_s.astype(np.float64)
    w64 = w.astype(np.float64)
    ut = ht64 @ w64.T + (bias.astype(np.float64) if bias is not None else 0.0)
    us = hs64 @ w64.T + (bias.astype(np.float64) if bias is not None else 0.0)
    if softcap is not None:
        zt = np.tanh(ut / softcap) * softcap
        tanh_s = np.tanh(us / softcap)
        zs = tanh_s * softcap
    else:
        zt = ut
        tanh_s = None
        zs = us

    zt_scaled = zt / temperature
    zs_scaled = zs / temperature
    lse_t = np.max(zt_scaled, axis=1) + np.log(
        np.sum(np.exp(zt_scaled - np.max(zt_scaled, axis=1, keepdims=True)), axis=1)
    )
    lse_s = np.max(zs_scaled, axis=1) + np.log(
        np.sum(np.exp(zs_scaled - np.max(zs_scaled, axis=1, keepdims=True)), axis=1)
    )
    log_pt = zt_scaled - lse_t[:, None]
    log_ps = zs_scaled - lse_s[:, None]
    pt = np.exp(log_pt)
    ps = np.exp(log_ps)
    per_tok = np.sum(pt * (log_pt - log_ps), axis=1)
    loss_scale = (temperature * temperature) if scale_by_temp_sq else 1.0
    per_tok *= loss_scale

    n = len(h_s)
    if reduction in ("batchmean", "mean"):
        loss = float(np.mean(per_tok))
        upstream = 1.0 / n
    elif reduction == "sum":
        loss = float(np.sum(per_tok))
        upstream = 1.0
    else:
        loss = per_tok
        upstream = 1.0

    grad_scale = temperature if scale_by_temp_sq else (1.0 / temperature)
    dz = (ps - pt) * (upstream * grad_scale)
    if tanh_s is not None:
        dz *= (1.0 - tanh_s * tanh_s)

    grad_hs = dz @ w64
    grad_w = dz.T @ hs64
    grad_b = np.sum(dz, axis=0) if bias is not None else None
    return loss, grad_hs, grad_w, grad_b


@pytest.mark.parametrize("chunk_size", [17, 64, 256, 2048])
@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
@pytest.mark.parametrize("with_bias", [False, True])
def test_fused_chunked_ce_exact_equivalence(chunk_size, reduction, with_bias):
    rng = np.random.default_rng(20261218)
    n, d, v = 37, 48, 523
    h = rng.standard_normal((n, d)).astype(np.float32) * 0.5
    w = rng.standard_normal((v, d)).astype(np.float32) * 0.5
    b = (rng.standard_normal((v,)).astype(np.float32) * 0.2) if with_bias else None
    y = rng.integers(0, v, size=(n,), dtype=np.int64)
    y[0] = -100
    y[-1] = -100

    ref_loss, ref_gh, ref_gw, ref_gb = _materialized_ce_reference(
        h, w, y, bias=b, reduction=reduction
    )
    res = fused_chunked_ce(
        h, w, y, bias=b, chunk_size=chunk_size, reduction=reduction, compute_grad=True, compute_grad_w=True
    )

    if reduction == "none":
        assert np.max(np.abs(res.loss - ref_loss)) < 1e-6
    else:
        assert abs(res.loss - ref_loss) < 1e-6

    assert np.max(np.abs(res.grad_h - ref_gh)) < 1e-5
    assert np.max(np.abs(res.grad_w - ref_gw)) < 1e-5
    if with_bias:
        assert res.grad_b is not None
        assert np.max(np.abs(res.grad_b - ref_gb)) < 1e-5
    else:
        assert res.grad_b is None


def test_fused_chunked_ce_softcap_and_frozen_head():
    rng = np.random.default_rng(7)
    n, d, v = 24, 32, 311
    h = rng.standard_normal((n, d)).astype(np.float32)
    w = rng.standard_normal((v, d)).astype(np.float32)
    b = rng.standard_normal((v,)).astype(np.float32) * 0.1
    y = rng.integers(0, v, size=(n,), dtype=np.int64)

    ref_loss, ref_gh, ref_gw, ref_gb = _materialized_ce_reference(
        h, w, y, bias=b, softcap=30.0
    )
    res = fused_chunked_ce(h, w, y, bias=b, chunk_size=73, softcap=30.0, compute_grad_w=True)
    assert abs(res.loss - ref_loss) < 1e-6
    assert np.max(np.abs(res.grad_h - ref_gh)) < 1e-5
    assert np.max(np.abs(res.grad_w - ref_gw)) < 1e-5
    assert np.max(np.abs(res.grad_b - ref_gb)) < 1e-5

    # Frozen LM head mode: grad_w/grad_b skipped, grad_h identical
    res_frozen = fused_chunked_ce(h, w, y, bias=b, chunk_size=73, softcap=30.0, compute_grad_w=False)
    assert res_frozen.grad_w is None
    assert res_frozen.grad_b is None
    assert np.max(np.abs(res_frozen.grad_h - ref_gh)) < 1e-5


def test_fused_chunked_ce_all_ignored_and_empty():
    h = np.ones((4, 8), dtype=np.float32)
    w = np.ones((16, 8), dtype=np.float32)
    y = np.full((4,), -100, dtype=np.int64)
    res = fused_chunked_ce(h, w, y, chunk_size=4)
    assert res.loss == 0.0
    assert np.all(res.grad_h == 0.0)
    assert np.all(res.grad_w == 0.0)


@pytest.mark.parametrize("temperature,scale_sq", [(1.0, True), (2.0, True), (2.0, False)])
@pytest.mark.parametrize("softcap", [None, 30.0])
def test_fused_chunked_kl_exact_equivalence(temperature, scale_sq, softcap):
    rng = np.random.default_rng(42)
    n, d, v = 29, 40, 419
    h_t = rng.standard_normal((n, d)).astype(np.float32) * 0.4
    h_s = rng.standard_normal((n, d)).astype(np.float32) * 0.4
    w = rng.standard_normal((v, d)).astype(np.float32) * 0.4
    b = rng.standard_normal((v,)).astype(np.float32) * 0.1

    ref_kl, ref_ghs, ref_gw, ref_gb = _materialized_kl_reference(
        h_t, h_s, w, bias=b, temperature=temperature, scale_by_temp_sq=scale_sq, softcap=softcap
    )
    res = fused_chunked_kl(
        h_t,
        h_s,
        w,
        bias=b,
        chunk_size=97,
        temperature=temperature,
        scale_by_temp_sq=scale_sq,
        softcap=softcap,
        compute_grad=True,
        compute_grad_w=True,
    )

    assert abs(res.loss - ref_kl) < 1e-6
    assert np.max(np.abs(res.grad_h_student - ref_ghs)) < 1e-5
    assert np.max(np.abs(res.grad_w - ref_gw)) < 1e-5
    assert np.max(np.abs(res.grad_b - ref_gb)) < 1e-5


def test_fused_chunked_ce_and_kl_joint():
    rng = np.random.default_rng(123)
    n, d, v = 16, 32, 257
    h_t = rng.standard_normal((n, d)).astype(np.float32) * 0.5
    h_s = rng.standard_normal((n, d)).astype(np.float32) * 0.5
    w = rng.standard_normal((v, d)).astype(np.float32) * 0.5
    y = rng.integers(0, v, size=(n,), dtype=np.int64)

    ref_ce, ref_gh_ce, ref_gw_ce, _ = _materialized_ce_reference(h_s, w, y)
    ref_kl, ref_gh_kl, ref_gw_kl, _ = _materialized_kl_reference(h_t, h_s, w)

    joint = fused_chunked_ce_and_kl(
        h_t, h_s, w, y, ce_weight=0.1, kl_weight=1.0, chunk_size=64, compute_grad_w=True
    )
    assert abs(joint.ce_loss - ref_ce) < 1e-6
    assert abs(joint.kl_loss - ref_kl) < 1e-6
    assert abs(joint.total_loss - (ref_kl + 0.1 * ref_ce)) < 1e-6
    assert np.max(np.abs(joint.grad_h_student - (ref_gh_kl + 0.1 * ref_gh_ce))) < 1e-5
    assert np.max(np.abs(joint.grad_w - (ref_gw_kl + 0.1 * ref_gw_ce))) < 1e-5


def test_apple_cce_gradient_filtering_skips_low_prob_chunks():
    """Verify Apple CCE gradient filtering skips tail chunks with negligible error."""
    rng = np.random.default_rng(999)
    n, d, v = 16, 32, 4096
    chunk_size = 128
    h_t = rng.standard_normal((n, d)).astype(np.float32) * 0.2
    h_s = h_t + rng.standard_normal((n, d)).astype(np.float32) * 0.05
    w = rng.standard_normal((v, d)).astype(np.float32) * 0.2
    # Create realistic peaked LLM distribution concentrated in first 2 chunks
    b = np.full((v,), -25.0, dtype=np.float32)
    b[:256] = 0.0
    y = rng.integers(0, 256, size=(n,), dtype=np.int64)

    ce_exact = fused_chunked_ce(h_s, w, y, bias=b, chunk_size=chunk_size, grad_filter_eps=0.0)
    ce_filt = fused_chunked_ce(h_s, w, y, bias=b, chunk_size=chunk_size, grad_filter_eps=1e-6)
    assert ce_filt.chunks_skipped >= ce_filt.chunks_total // 2
    assert abs(ce_filt.loss - ce_exact.loss) < 1e-6
    assert np.max(np.abs(ce_filt.grad_h - ce_exact.grad_h)) < 1e-5
    assert np.max(np.abs(ce_filt.grad_w - ce_exact.grad_w)) < 1e-5

    kl_exact = fused_chunked_kl(h_t, h_s, w, bias=b, chunk_size=chunk_size, grad_filter_eps=0.0)
    kl_filt = fused_chunked_kl(h_t, h_s, w, bias=b, chunk_size=chunk_size, grad_filter_eps=1e-6)
    assert kl_filt.chunks_skipped >= kl_filt.chunks_total // 2
    assert abs(kl_filt.loss - kl_exact.loss) < 1e-5
    assert np.max(np.abs(kl_filt.grad_h_student - kl_exact.grad_h_student)) < 1e-5


def test_peak_memory_reduction_tracemalloc():
    """Verify O(N*C) vs O(N*V) peak memory reduction via tracemalloc for V=32k..131k."""
    rng = np.random.default_rng(2026)
    n, d = 128, 32
    chunk_size = 2048

    for v in (32768, 65536, 131072):
        h = rng.standard_normal((n, d)).astype(np.float32) * 0.25
        w = rng.standard_normal((v, d)).astype(np.float32) * 0.25
        y = rng.integers(0, v, size=(n,), dtype=np.int64)

        def _materialized_fp32_ce():
            z = h @ w.T
            m = np.max(z, axis=1, keepdims=True)
            exp_z = np.exp(z - m)
            lse = m[:, 0] + np.log(np.sum(exp_z, axis=1))
            loss = float(np.mean(lse - z[np.arange(n), y]))
            p = exp_z / np.sum(exp_z, axis=1, keepdims=True)
            p[np.arange(n), y] -= 1.0
            p /= n
            gh = p @ w
            return loss, gh

        gc.collect()
        tracemalloc.start()
        ref_loss, ref_gh = _materialized_fp32_ce()
        _, peak_mat = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        gc.collect()
        tracemalloc.start()
        res = fused_chunked_ce(h, w, y, chunk_size=chunk_size, compute_grad=True, compute_grad_w=False)
        _, peak_fused = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        assert abs(res.loss - ref_loss) < 1e-5
        assert np.max(np.abs(res.grad_h - ref_gh)) < 1e-5
        reduction_ratio = peak_mat / max(peak_fused, 1)
        assert reduction_ratio > 8.0, (
            f"Expected >8x peak memory reduction for V={v}, got {reduction_ratio:.2f}x "
            f"(mat={peak_mat / 1e6:.2f} MB vs fused={peak_fused / 1e6:.2f} MB)"
        )


def test_torch_wrappers_guard_or_equivalence():
    if not TORCH_AVAILABLE:
        with pytest.raises(ImportError):
            torch_fused_chunked_ce(None, None, None)
        with pytest.raises(ImportError):
            torch_fused_chunked_kl(None, None, None)
        return

    import torch
    from torch.nn import functional as F

    torch.manual_seed(0)
    n, d, v = 16, 32, 257
    h = torch.randn(n, d, requires_grad=True)
    w = torch.randn(v, d, requires_grad=True)
    b = torch.randn(v, requires_grad=True)
    y = torch.randint(0, v, (n,))

    loss_ref = F.cross_entropy(F.linear(h, w, b), y)
    gh_ref, gw_ref, gb_ref = torch.autograd.grad(loss_ref, (h, w, b))

    loss_fused = torch_fused_chunked_ce(h, w, y, bias=b, chunk_size=64)
    gh_f, gw_f, gb_f = torch.autograd.grad(loss_fused, (h, w, b))

    assert abs(loss_fused.item() - loss_ref.item()) < 1e-6
    assert (gh_f - gh_ref).abs().max().item() < 1e-5
    assert (gw_f - gw_ref).abs().max().item() < 1e-5
    assert (gb_f - gb_ref).abs().max().item() < 1e-5


_CPP_HARNESS = r"""
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

#include "photon_fused_ce.h"

using namespace photon::fused_ce;

static float max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    float m = 0.0f;
    for (std::size_t i = 0; i < a.size(); ++i) {
        float d = std::fabs(a[i] - b[i]);
        if (d > m) m = d;
    }
    return m;
}

int main() {
    std::mt19937 rng(20261218);
    std::normal_distribution<float> nd(0.0f, 0.35f);

    // 1. Exactness test for CE (including ignore_index and bias)
    {
        const int N = 37, D = 53, V = 523;
        std::vector<float> H(N * D), W(V * D), bias(V);
        std::vector<int32_t> targets(N);
        for (auto & x : H) x = nd(rng);
        for (auto & x : W) x = nd(rng);
        for (auto & x : bias) x = nd(rng) * 0.2f;
        for (int i = 0; i < N; ++i) targets[i] = static_cast<int32_t>(rng() % V);
        targets[0] = -100;
        targets[N - 1] = -100;

        std::vector<float> ref_gh(N * D), ref_gw(V * D), ref_gb(V);
        std::vector<float> fus_gh(N * D), fus_gw(V * D), fus_gb(V);
        Config cfg;
        cfg.vocab_chunk = 73;
        cfg.token_block = 13;
        cfg.grad_filter_eps = 0.0f;

        std::size_t mat_bytes = 0;
        Stats stats;
        double ref_loss = reference_materialized_ce_forward_backward(
            H.data(), W.data(), bias.data(), targets.data(), N, D, V,
            ref_gh.data(), ref_gw.data(), ref_gb.data(), cfg, &mat_bytes
        );
        double fus_loss = fused_chunked_ce_forward_backward(
            H.data(), W.data(), bias.data(), targets.data(), N, D, V,
            fus_gh.data(), fus_gw.data(), fus_gb.data(), cfg, &stats
        );
        double fwd_loss = fused_chunked_ce_forward(
            H.data(), W.data(), bias.data(), targets.data(), N, D, V, cfg
        );

        double loss_err = std::fabs(fus_loss - ref_loss);
        double fwd_err = std::fabs(fwd_loss - ref_loss);
        float gh_err = max_abs_diff(fus_gh, ref_gh);
        float gw_err = max_abs_diff(fus_gw, ref_gw);
        float gb_err = max_abs_diff(fus_gb, ref_gb);

        if (loss_err >= 1e-6 || fwd_err >= 1e-6 || gh_err >= 1e-5f || gw_err >= 1e-5f || gb_err >= 1e-5f) {
            std::fprintf(stderr, "CE mismatch: loss=%.3e fwd=%.3e gh=%.3e gw=%.3e gb=%.3e\n",
                         loss_err, fwd_err, gh_err, gw_err, gb_err);
            return 1;
        }
    }

    // 2. Exactness test for KL D_KL(p_T || p_S)
    {
        const int N = 19, D = 37, V = 311;
        std::vector<float> Ht(N * D), Hs(N * D), W(V * D), bias(V);
        for (auto & x : Ht) x = nd(rng);
        for (auto & x : Hs) x = nd(rng);
        for (auto & x : W) x = nd(rng);
        for (auto & x : bias) x = nd(rng) * 0.2f;

        // Materialized fp64 KL reference
        std::vector<double> zt(N * V), zs(N * V);
        for (int i = 0; i < N; ++i) {
            for (int j = 0; j < V; ++j) {
                double st = bias[j], ss = bias[j];
                for (int k = 0; k < D; ++k) {
                    st += static_cast<double>(Ht[i * D + k]) * W[j * D + k];
                    ss += static_cast<double>(Hs[i * D + k]) * W[j * D + k];
                }
                zt[i * V + j] = st;
                zs[i * V + j] = ss;
            }
        }
        double ref_kl = 0.0;
        std::vector<float> ref_gh(N * D, 0.0f), ref_gw(V * D, 0.0f), ref_gb(V, 0.0f);
        for (int i = 0; i < N; ++i) {
            double mt = zt[i * V], ms = zs[i * V];
            for (int j = 1; j < V; ++j) {
                mt = std::max(mt, zt[i * V + j]);
                ms = std::max(ms, zs[i * V + j]);
            }
            double sumt = 0.0, sums = 0.0;
            for (int j = 0; j < V; ++j) {
                sumt += std::exp(zt[i * V + j] - mt);
                sums += std::exp(zs[i * V + j] - ms);
            }
            double lt = mt + std::log(sumt);
            double ls = ms + std::log(sums);
            for (int j = 0; j < V; ++j) {
                double lpt = zt[i * V + j] - lt;
                double lps = zs[i * V + j] - ls;
                double pt = std::exp(lpt);
                double ps = std::exp(lps);
                ref_kl += pt * (lpt - lps);
                float dz = static_cast<float>((ps - pt) / static_cast<double>(N));
                ref_gb[j] += dz;
                for (int k = 0; k < D; ++k) {
                    ref_gh[i * D + k] += dz * W[j * D + k];
                    ref_gw[j * D + k] += dz * Hs[i * D + k];
                }
            }
        }
        ref_kl /= static_cast<double>(N);

        std::vector<float> fus_gh(N * D), fus_gw(V * D), fus_gb(V);
        Config cfg;
        cfg.vocab_chunk = 64;
        cfg.token_block = 8;
        double fus_kl = fused_chunked_kl_forward_backward(
            Ht.data(), Hs.data(), W.data(), bias.data(), N, D, V,
            fus_gh.data(), fus_gw.data(), fus_gb.data(), cfg
        );
        if (std::fabs(fus_kl - ref_kl) >= 1e-6 ||
            max_abs_diff(fus_gh, ref_gh) >= 1e-5f ||
            max_abs_diff(fus_gw, ref_gw) >= 1e-5f ||
            max_abs_diff(fus_gb, ref_gb) >= 1e-5f) {
            std::fprintf(stderr, "KL mismatch: kl=%.3e gh=%.3e gw=%.3e gb=%.3e\n",
                         std::fabs(fus_kl - ref_kl),
                         max_abs_diff(fus_gh, ref_gh),
                         max_abs_diff(fus_gw, ref_gw),
                         max_abs_diff(fus_gb, ref_gb));
            return 2;
        }
    }

    // 3. Large-vocab cache-resident benchmark (V = 32768, 65536, 131072)
    const int vocabs[3] = {32768, 65536, 131072};
    const int N = 128;
    const int D = 64;
    std::printf("{\"avx512\": %s, \"benchmarks\": [", detail::has_avx512() ? "true" : "false");
    for (int vi = 0; vi < 3; ++vi) {
        const int V = vocabs[vi];
        std::vector<float> H(static_cast<std::size_t>(N) * D);
        std::vector<float> W(static_cast<std::size_t>(V) * D);
        std::vector<float> bias(V, -25.0f);
        std::vector<int32_t> targets(N);
        for (auto & x : H) x = nd(rng) * 0.25f;
        for (auto & x : W) x = nd(rng) * 0.25f;
        for (int j = 0; j < 512; ++j) bias[j] = 0.0f;
        for (int i = 0; i < N; ++i) targets[i] = static_cast<int32_t>(rng() % 512);

        std::vector<float> gh_ref(N * D), gh_fus(N * D), gh_filt(N * D);
        Config cfg;
        cfg.vocab_chunk = 512;
        cfg.token_block = 32;
        cfg.grad_filter_eps = 0.0f;

        std::size_t mat_bytes = 0;
        auto t0 = std::chrono::steady_clock::now();
        double ref_loss = reference_materialized_ce_forward_backward(
            H.data(), W.data(), bias.data(), targets.data(), N, D, V,
            gh_ref.data(), nullptr, nullptr, cfg, &mat_bytes
        );
        auto t1 = std::chrono::steady_clock::now();
        double ref_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        Stats st_fwd;
        auto t2 = std::chrono::steady_clock::now();
        double fwd_loss = fused_chunked_ce_forward(
            H.data(), W.data(), bias.data(), targets.data(), N, D, V, cfg, &st_fwd
        );
        auto t3 = std::chrono::steady_clock::now();
        double fwd_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();

        Stats st_filt;
        Config cfg_filt = cfg;
        cfg_filt.grad_filter_eps = 1e-6f;
        auto t4 = std::chrono::steady_clock::now();
        double filt_loss = fused_chunked_ce_forward_backward(
            H.data(), W.data(), bias.data(), targets.data(), N, D, V,
            gh_filt.data(), nullptr, nullptr, cfg_filt, &st_filt
        );
        auto t5 = std::chrono::steady_clock::now();
        double filt_ms = std::chrono::duration<double, std::milli>(t5 - t4).count();

        float filt_gh_err = max_abs_diff(gh_filt, gh_ref);
        if (std::fabs(fwd_loss - ref_loss) >= 1e-5 ||
            std::fabs(filt_loss - ref_loss) >= 1e-5 ||
            filt_gh_err >= 1e-5f) {
            std::fprintf(stderr, "Large-V mismatch at V=%d\n", V);
            return 3;
        }
        std::printf(
            "%s{\"V\": %d, \"N\": %d, \"D\": %d, \"mat_bytes\": %zu, \"fused_bytes\": %zu, "
            "\"ref_ms\": %.3f, \"fwd_ms\": %.3f, \"filt_fb_ms\": %.3f, "
            "\"chunks_total\": %d, \"chunks_skipped\": %d, \"gh_err\": %.2e}",
            vi > 0 ? ", " : "",
            V, N, D, mat_bytes, st_filt.peak_logit_buffer_bytes,
            ref_ms, fwd_ms, filt_ms,
            st_filt.chunks_total, st_filt.chunks_skipped, filt_gh_err
        );
    }
    std::printf("]}\n");
    return 0;
}
"""


def test_cpp_avx512_and_scalar_headers_compile_and_verify():
    """Compile src/photon_fused_ce.h with AVX-512 (-march=native) & scalar fallback."""
    with tempfile.TemporaryDirectory() as tmpdir:
        src_path = Path(tmpdir) / "test_fused_ce.cpp"
        bin_avx = Path(tmpdir) / "test_fused_ce_avx512"
        bin_scalar = Path(tmpdir) / "test_fused_ce_scalar"
        src_path.write_text(_CPP_HARNESS, encoding="utf-8")

        # 1. Compile with -O3 -march=native -Wall -Wextra (zero warnings)
        cmd_avx = [
            "g++", "-std=c++17", "-O3", "-march=native", "-Wall", "-Wextra", "-Werror",
            f"-I{SRC_DIR}", str(src_path), "-o", str(bin_avx),
        ]
        res_compile = subprocess.run(cmd_avx, capture_output=True, text=True, check=False)
        assert res_compile.returncode == 0, f"AVX-512 compile failed:\n{res_compile.stderr}"

        run_avx = subprocess.run([str(bin_avx)], capture_output=True, text=True, check=False)
        assert run_avx.returncode == 0, f"AVX-512 run failed:\n{run_avx.stderr}"
        payload = json.loads(run_avx.stdout)
        assert len(payload["benchmarks"]) == 3
        for row in payload["benchmarks"]:
            assert row["fused_bytes"] <= 256 * 1024  # Strictly inside L2 cache
            assert row["mat_bytes"] / row["fused_bytes"] >= 128.0
            assert row["chunks_skipped"] > 0
            assert row["gh_err"] < 1e-5

        # 2. Also compile portable scalar fallback (-mno-avx512f) with -Werror
        cmd_scalar = [
            "g++", "-std=c++17", "-O3", "-mno-avx512f", "-Wall", "-Wextra", "-Werror",
            f"-I{SRC_DIR}", str(src_path), "-o", str(bin_scalar),
        ]
        res_scalar_compile = subprocess.run(cmd_scalar, capture_output=True, text=True, check=False)
        assert res_scalar_compile.returncode == 0, f"Scalar compile failed:\n{res_scalar_compile.stderr}"
        run_scalar = subprocess.run([str(bin_scalar)], capture_output=True, text=True, check=False)
        assert run_scalar.returncode == 0, f"Scalar run failed:\n{run_scalar.stderr}"
        scalar_payload = json.loads(run_scalar.stdout)
        assert scalar_payload["avx512"] is False
