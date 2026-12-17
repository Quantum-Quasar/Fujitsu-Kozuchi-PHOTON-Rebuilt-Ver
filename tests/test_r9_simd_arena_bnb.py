import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent


def _extract_brace_block(text: str, start_marker: str) -> str:
    idx = text.find(start_marker)
    assert idx != -1, f"Marker not found: {start_marker}"
    brace_open = text.find("{", idx)
    assert brace_open != -1
    depth = 0
    for pos in range(brace_open, len(text)):
        ch = text[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end = pos + 1
                if end < len(text) and text[end] == ";":
                    end += 1
                return text[idx:end]
    raise AssertionError(f"Unbalanced braces for {start_marker}")


def _build_and_run_cpp_bench() -> dict:
    convert_src = (REPO_ROOT / "src" / "convert_unlock.cpp").read_text()
    hiergen_src = (REPO_ROOT / "src" / "hiergen_model.h").read_text()

    simd_code = _extract_brace_block(convert_src, "namespace photon_simd")
    cone_code = _extract_brace_block(hiergen_src, "class ConeBnBArgmaxIndex")
    scratch_code = _extract_brace_block(hiergen_src, "struct HierarchyScratch")

    harness_cpp = f"""
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif

using llama_token = int32_t;
static void require(bool ok, const char * msg) {{
    if (!ok) throw std::runtime_error(msg);
}}

{simd_code}

{scratch_code}

{cone_code}

using Clock = std::chrono::steady_clock;

static double ms_since(Clock::time_point t0, Clock::time_point t1) {{
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}}

static float silu_fn(float x) {{
    return x >= 0.0f ? x / (1.0f + std::exp(-x))
                     : (x * std::exp(x)) / (1.0f + std::exp(x));
}}

// Baseline helpers (pre-optimization reference implementations)
static std::vector<float> baseline_multiply(const std::vector<float> & M, const std::vector<float> & x) {{
    const size_t cols = x.size();
    const size_t rows = M.size() / cols;
    std::vector<float> y(rows);
    for (size_t r = 0; r < rows; ++r) {{
        y[r] = std::inner_product(x.begin(), x.end(), M.begin() + r * cols, 0.0f);
    }}
    return y;
}}

static void baseline_norm_emb(float * dst, const float * w, int n, float eps) {{
    double sq = 0.0;
    for (int i = 0; i < n; ++i) {{
        sq += static_cast<double>(dst[i] * dst[i]);
    }}
    const float inv_rms = 1.0f / std::sqrt(static_cast<float>(sq / n) + eps);
    for (int i = 0; i < n; ++i) {{
        dst[i] = dst[i] * inv_rms * w[i];
    }}
}}

int main() {{
    std::mt19937 rng(20261217);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // ------------------------------------------------------------------
    // 1. AVX-512 chunk_down (4-row blocked FMA) vs std::inner_product
    // ------------------------------------------------------------------
    const int width = 2304;
    const int groups = 4;
    const int K_down = groups * width; // 9216
    const int rank = 64;
    std::vector<float> W_down(static_cast<size_t>(rank) * K_down);
    std::vector<float> x_down(K_down);
    for (auto & v : W_down) v = nd(rng) * 0.02f;
    for (auto & v : x_down) v = nd(rng);

    std::vector<float> y_down_ref, y_down_opt(rank);
    const int iters_down = 200;
    auto t0 = Clock::now();
    for (int it = 0; it < iters_down; ++it) {{
        y_down_ref = baseline_multiply(W_down, x_down);
    }}
    auto t1 = Clock::now();
    for (int it = 0; it < iters_down; ++it) {{
        photon_simd::matvec_4row_f32(W_down.data(), x_down.data(), y_down_opt.data(), rank, K_down);
    }}
    auto t2 = Clock::now();
    float err_down = 0.0f;
    for (int i = 0; i < rank; ++i) err_down = std::max(err_down, std::abs(y_down_ref[i] - y_down_opt[i]));
    double ms_down_base = ms_since(t0, t1) / iters_down;
    double ms_down_opt  = ms_since(t1, t2) / iters_down;

    // ------------------------------------------------------------------
    // 2. AVX-512 mtp_up (transposed W_T L1d-tiled AXPY) vs std::inner_product
    // ------------------------------------------------------------------
    const int mtp_steps = 4;
    const int M_up = mtp_steps * width; // 9216
    const int r_up = 64;
    std::vector<float> W_up(static_cast<size_t>(M_up) * r_up);
    std::vector<float> x_up(r_up);
    for (auto & v : W_up) v = nd(rng) * 0.05f;
    for (auto & v : x_up) v = nd(rng);
    auto W_up_t = photon_simd::transpose_f32(W_up.data(), M_up, r_up);

    std::vector<float> y_up_ref, y_up_opt(M_up);
    const int iters_up = 200;
    t0 = Clock::now();
    for (int it = 0; it < iters_up; ++it) {{
        y_up_ref = baseline_multiply(W_up, x_up);
    }}
    t1 = Clock::now();
    for (int it = 0; it < iters_up; ++it) {{
        photon_simd::matvec_transposed_tiled_f32(W_up_t.data(), x_up.data(), y_up_opt.data(), M_up, r_up);
    }}
    t2 = Clock::now();
    float err_up = 0.0f;
    for (int i = 0; i < M_up; ++i) err_up = std::max(err_up, std::abs(y_up_ref[i] - y_up_opt[i]));
    double ms_up_base = ms_since(t0, t1) / iters_up;
    double ms_up_opt  = ms_since(t1, t2) / iters_up;

    // ------------------------------------------------------------------
    // 3. AVX-512 normalized_embedding_into vs scalar double-widening
    // ------------------------------------------------------------------
    std::vector<float> emb_src(width), emb_w(width), emb_a(width), emb_b(width);
    for (auto & v : emb_src) v = nd(rng);
    for (auto & v : emb_w) v = 0.5f + std::abs(nd(rng));
    const float eps = 1.0e-5f;
    const int iters_emb = 5000;
    t0 = Clock::now();
    for (int it = 0; it < iters_emb; ++it) {{
        std::memcpy(emb_a.data(), emb_src.data(), width * sizeof(float));
        baseline_norm_emb(emb_a.data(), emb_w.data(), width, eps);
    }}
    t1 = Clock::now();
    for (int it = 0; it < iters_emb; ++it) {{
        std::memcpy(emb_b.data(), emb_src.data(), width * sizeof(float));
        photon_simd::rms_norm_mul_f32(emb_b.data(), emb_w.data(), width, eps);
    }}
    t2 = Clock::now();
    float err_emb = 0.0f;
    for (int i = 0; i < width; ++i) err_emb = std::max(err_emb, std::abs(emb_a[i] - emb_b[i]));
    double us_emb_base = ms_since(t0, t1) * 1000.0 / iters_emb;
    double us_emb_opt  = ms_since(t1, t2) * 1000.0 / iters_emb;

    // ------------------------------------------------------------------
    // 4. Row-major contiguous mean pool vs column-major jagged mean pool
    // ------------------------------------------------------------------
    const int chunk = 64;
    std::vector<std::vector<float>> children(chunk, std::vector<float>(width));
    for (int c = 0; c < chunk; ++c) {{
        for (int j = 0; j < width; ++j) children[c][j] = nd(rng);
    }}
    std::vector<float> pool_base(width, 0.0f), pool_opt(width, 0.0f);
    const int iters_pool = 500;
    t0 = Clock::now();
    for (int it = 0; it < iters_pool; ++it) {{
        std::fill(pool_base.begin(), pool_base.end(), 0.0f);
        for (int col = 0; col < width; ++col) {{
            float s = 0.0f;
            for (int r = 0; r < chunk; ++r) s += children[r][col];
            pool_base[col] += s / chunk;
        }}
    }}
    t1 = Clock::now();
    const float inv_chunk = 1.0f / static_cast<float>(chunk);
    for (int it = 0; it < iters_pool; ++it) {{
        std::fill(pool_opt.begin(), pool_opt.end(), 0.0f);
        for (int r = 0; r < chunk; ++r) {{
            photon_simd::axpy_f32(pool_opt.data(), children[r].data(), inv_chunk, width);
        }}
    }}
    t2 = Clock::now();
    float err_pool = 0.0f;
    for (int i = 0; i < width; ++i) err_pool = std::max(err_pool, std::abs(pool_base[i] - pool_opt[i]));
    double us_pool_base = ms_since(t0, t1) * 1000.0 / iters_pool;
    double us_pool_opt  = ms_since(t1, t2) * 1000.0 / iters_pool;

    // ------------------------------------------------------------------
    // 5. Algebraic Scale Folding + Zero-MLP Fast Path + Flat HierarchyScratch Arena
    // ------------------------------------------------------------------
    const int prefix = 4;
    const float scale = 0.42f;
    const int group_size = chunk / groups;
    std::vector<float> cw(chunk, 1.0f / chunk);
    std::vector<float> log_cw(chunk);
    for (int i = 0; i < chunk; ++i) log_cw[i] = std::log(cw[i]);

    // 5a. Zero-MLP fast path (summarize + condition) vs baseline full path
    std::vector<float> gate(prefix * width), bias(prefix * width);
    for (auto & v : gate) v = nd(rng) * 0.2f;
    for (auto & v : bias) v = nd(rng) * 0.05f;
    std::vector<float> gate_folded = gate, bias_folded = bias;
    for (auto & v : gate_folded) v *= scale;
    for (auto & v : bias_folded) v *= scale;
    std::vector<float> zeros_down(rank * K_down, 0.0f), zeros_up(width * rank, 0.0f);
    std::vector<float> zeros_cdown(rank * width, 0.0f), zeros_cup(prefix * width * rank, 0.0f);

    std::vector<float> zmlp_ref_sum(width), zmlp_opt_sum(width);
    std::vector<float> zmlp_ref_cond(prefix * width), zmlp_opt_cond(prefix * width);
    HierarchyScratch arena;
    arena.reserve(width, chunk, groups, rank, prefix, mtp_steps, r_up);

    const int iters_zmlp = 100;
    t0 = Clock::now();
    for (int it = 0; it < iters_zmlp; ++it) {{
        // Baseline summarize with allocations, pooled, exp(log(w)), and two zero matmuls
        std::vector<float> pooled(groups * width, 0.0f);
        std::vector<float> flat_rows(chunk * width);
        for (int i = 0; i < chunk; ++i) {{
            std::memcpy(flat_rows.data() + i * width, children[i].data(), width * sizeof(float));
            float * grp = pooled.data() + (i / group_size) * width;
            for (int j = 0; j < width; ++j) grp[j] += flat_rows[i * width + j] / group_size;
        }}
        std::vector<float> logits(chunk), mean(width, 0.0f);
        float mx = -1e30f;
        for (int i = 0; i < chunk; ++i) {{ logits[i] = log_cw[i]; mx = std::max(mx, logits[i]); }}
        float sm = 0.0f;
        for (int i = 0; i < chunk; ++i) {{
            float w = std::exp(logits[i] - mx); sm += w;
            for (int j = 0; j < width; ++j) mean[j] += flat_rows[i * width + j] * w;
        }}
        for (int j = 0; j < width; ++j) mean[j] /= sm;
        auto h = baseline_multiply(zeros_down, pooled);
        for (auto & v : h) v = silu_fn(v);
        auto d = baseline_multiply(zeros_up, h);
        for (int j = 0; j < width; ++j) mean[j] += d[j];
        double sq = 0.0;
        for (float v : mean) sq += double(v) * v;
        float fac = scale / std::max(static_cast<float>(std::sqrt(sq / width)), 1.0e-6f);
        for (float & v : mean) v *= fac;
        zmlp_ref_sum = std::move(mean);

        // Baseline condition with allocations + two zero matmuls
        std::vector<float> p = zmlp_ref_sum;
        double psq = 0.0;
        for (float v : p) psq += double(v) * v;
        float pfac = 1.0f / std::max(static_cast<float>(std::sqrt(psq / width)), 1.0e-6f);
        for (float & v : p) v *= pfac;
        auto ch = baseline_multiply(zeros_cdown, p);
        for (auto & v : ch) v = silu_fn(v);
        auto ce = baseline_multiply(zeros_cup, ch);
        std::vector<std::vector<float>> rows(prefix, std::vector<float>(width));
        for (int i = 0; i < prefix; ++i)
            for (int j = 0; j < width; ++j)
                rows[i][j] = scale * (p[j] * gate[i * width + j] + ce[i * width + j] + bias[i * width + j]);
        for (int i = 0; i < prefix; ++i)
            std::memcpy(zmlp_ref_cond.data() + i * width, rows[i].data(), width * sizeof(float));
    }}
    t1 = Clock::now();
    for (int it = 0; it < iters_zmlp; ++it) {{
        // Optimized zero-MLP fast path + flat arena (0 heap allocations!)
        std::fill_n(arena.mean.data(), width, 0.0f);
        float sm = 0.0f;
        for (int i = 0; i < chunk; ++i) {{
            std::memcpy(arena.row_buf.data(), children[i].data(), width * sizeof(float));
            sm += cw[i];
            photon_simd::axpy_f32(arena.mean.data(), arena.row_buf.data(), cw[i], width);
        }}
        photon_simd::scale_f32(arena.mean.data(), 1.0f / sm, width);
        float fac = scale / std::max(photon_simd::rms_f32(arena.mean.data(), width), 1.0e-6f);
        photon_simd::scale_f32(arena.mean.data(), fac, width);

        std::memcpy(arena.parent_norm.data(), arena.mean.data(), width * sizeof(float));
        float pfac = 1.0f / std::max(photon_simd::rms_f32(arena.parent_norm.data(), width), 1.0e-6f);
        photon_simd::scale_f32(arena.parent_norm.data(), pfac, width);
        for (int i = 0; i < prefix; ++i) {{
            photon_simd::fma_gate_bias_f32(
                arena.prefix_flat.data() + i * width, arena.parent_norm.data(),
                gate_folded.data() + i * width, bias_folded.data() + i * width, width);
        }}
    }}
    t2 = Clock::now();
    zmlp_opt_sum = arena.mean;
    zmlp_opt_cond = arena.prefix_flat;
    float err_zmlp = 0.0f;
    for (int i = 0; i < width; ++i) err_zmlp = std::max(err_zmlp, std::abs(zmlp_ref_sum[i] - zmlp_opt_sum[i]));
    for (int i = 0; i < prefix * width; ++i) err_zmlp = std::max(err_zmlp, std::abs(zmlp_ref_cond[i] - zmlp_opt_cond[i]));
    double ms_zmlp_base = ms_since(t0, t1) / iters_zmlp;
    double ms_zmlp_opt  = ms_since(t1, t2) / iters_zmlp;

    // 5b. Non-zero MLP with SiLU algebraic scale folding exactness check
    std::vector<float> cdown(rank * width), cup(prefix * width * rank);
    for (auto & v : cdown) v = nd(rng) * 0.03f;
    for (auto & v : cup) v = nd(rng) * 0.03f;
    std::vector<float> cup_folded = cup;
    for (auto & v : cup_folded) v *= scale;
    auto cup_folded_t = photon_simd::transpose_f32(cup_folded.data(), prefix * width, rank);

    auto h_ref = baseline_multiply(cdown, arena.parent_norm);
    for (auto & v : h_ref) v = silu_fn(v);
    auto e_ref = baseline_multiply(cup, h_ref);
    std::vector<float> cond_silu_ref(prefix * width);
    for (int i = 0; i < prefix; ++i)
        for (int j = 0; j < width; ++j)
            cond_silu_ref[i * width + j] = scale * (arena.parent_norm[j] * gate[i * width + j] + e_ref[i * width + j] + bias[i * width + j]);

    photon_simd::matvec_4row_f32(cdown.data(), arena.parent_norm.data(), arena.hidden.data(), rank, width);
    for (int i = 0; i < rank; ++i) arena.hidden[i] = silu_fn(arena.hidden[i]);
    photon_simd::matvec_transposed_tiled_f32(cup_folded_t.data(), arena.hidden.data(), arena.expanded.data(), prefix * width, rank);
    for (int i = 0; i < prefix; ++i)
        photon_simd::fma_gate_exp_bias_f32(arena.prefix_flat.data() + i * width, arena.parent_norm.data(),
                                           gate_folded.data() + i * width, arena.expanded.data() + i * width,
                                           bias_folded.data() + i * width, width);
    float err_silu_fold = 0.0f;
    for (int i = 0; i < prefix * width; ++i)
        err_silu_fold = std::max(err_silu_fold, std::abs(cond_silu_ref[i] - arena.prefix_flat[i]));

    // ------------------------------------------------------------------
    // 6. Rank-r Bilinear Collapse + ConeBnBArgmaxIndex (0.000% error, >95% pruning)
    // ------------------------------------------------------------------
    // Realistic anisotropic/semantic vocabulary distribution (V=65536, d=2304, r=32)
    // constructed from 64 semantic topic centers + tight local perturbations (as in LLM lm_head).
    const int V = 65536;
    const int r_bnb = 32;
    const int n_topics = 64;
    std::vector<float> topic_centers(static_cast<size_t>(n_topics) * r_bnb);
    for (int t = 0; t < n_topics; ++t) {{
        float * c = topic_centers.data() + static_cast<size_t>(t) * r_bnb;
        for (int k = 0; k < r_bnb; ++k) c[k] = nd(rng);
        float n = std::sqrt(photon_simd::sum_sq_f32(c, r_bnb));
        for (int k = 0; k < r_bnb; ++k) c[k] /= n;
    }}
    std::vector<float> M_collapsed(static_cast<size_t>(V) * r_bnb);
    std::vector<float> b_out(V);
    for (int v = 0; v < V; ++v) {{
        const int topic = v % n_topics;
        const float * c = topic_centers.data() + static_cast<size_t>(topic) * r_bnb;
        float * row = M_collapsed.data() + static_cast<size_t>(v) * r_bnb;
        const float mag = 0.8f + 0.4f * static_cast<float>((v * 2654435761u) & 255u) / 255.0f;
        for (int k = 0; k < r_bnb; ++k) {{
            row[k] = mag * (c[k] + 0.06f * nd(rng));
        }}
        b_out[v] = 0.05f * nd(rng);
    }}

    ConeBnBArgmaxIndex bnb_idx;
    auto tb0 = Clock::now();
    bnb_idx.build(M_collapsed.data(), V, r_bnb, b_out.data(), 256);
    auto tb1 = Clock::now();
    double ms_bnb_build = ms_since(tb0, tb1);

    const int n_queries = 100;
    std::vector<std::vector<float>> queries(n_queries, std::vector<float>(r_bnb));
    for (int q = 0; q < n_queries; ++q) {{
        const int topic = q % n_topics;
        const float * c = topic_centers.data() + static_cast<size_t>(topic) * r_bnb;
        for (int k = 0; k < r_bnb; ++k) {{
            queries[q][k] = c[k] + 0.12f * nd(rng);
        }}
    }}

    // Dense V x r reference + timing
    std::vector<llama_token> dense_vr_ans(n_queries);
    std::vector<float> vr_scores(V);
    t0 = Clock::now();
    for (int q = 0; q < n_queries; ++q) {{
        photon_simd::matvec_4row_f32(M_collapsed.data(), queries[q].data(), vr_scores.data(), V, r_bnb);
        float best_s = -1e30f;
        llama_token best_id = 0;
        for (int v = 0; v < V; ++v) {{
            float s = vr_scores[v] + b_out[v];
            if (s > best_s) {{ best_s = s; best_id = v; }}
        }}
        dense_vr_ans[q] = best_id;
    }}
    t1 = Clock::now();
    double ms_dense_vr = ms_since(t0, t1) / n_queries;

    // Cone-B&B exact argmax + pruning stats + timing
    std::vector<llama_token> bnb_ans(n_queries);
    int64_t total_eval_rows = 0;
    t0 = Clock::now();
    for (int q = 0; q < n_queries; ++q) {{
        ConeBnBArgmaxIndex::QueryStats st;
        bnb_ans[q] = bnb_idx.argmax(queries[q].data(), &st);
        total_eval_rows += st.rows_evaluated;
    }}
    t1 = Clock::now();
    double ms_bnb_query = ms_since(t0, t1) / n_queries;

    int bnb_mismatches = 0;
    for (int q = 0; q < n_queries; ++q) {{
        if (bnb_ans[q] != dense_vr_ans[q]) ++bnb_mismatches;
    }}
    double prune_ratio = 1.0 - static_cast<double>(total_eval_rows) / (static_cast<double>(n_queries) * V);

    // Dense V x d baseline timing (W_out [V, d] * h [d]) on 10 queries for comparison
    const int d_full = 2304;
    std::vector<float> W_full(static_cast<size_t>(V) * d_full, 0.001f);
    std::vector<float> h_full(d_full, 0.1f);
    std::vector<float> vd_scores(V);
    const int vd_queries = 5;
    t0 = Clock::now();
    for (int q = 0; q < vd_queries; ++q) {{
        photon_simd::matvec_4row_f32(W_full.data(), h_full.data(), vd_scores.data(), V, d_full);
    }}
    t1 = Clock::now();
    double ms_dense_vd = ms_since(t0, t1) / vd_queries;

    // ------------------------------------------------------------------
    // 7. O(T) Incremental TokenStream vs O(T^2) Full-Prefix Detokenize
    // ------------------------------------------------------------------
    // Simulated vocab with ASCII, SentencePiece leading-space tokens, and split 3/4-byte UTF-8 pieces.
    std::vector<std::string> pieces = {{
        "Hello", " world", ",", " PHOTON", " ", "\\xE6\\x97", "\\xA5\\xE6\\x9C\\xAC",
        " \\xF0\\x9F", "\\x9A\\x80", " fast", " streaming", "!", "\\n", " caf", "\\xC3\\xA9"
    }};
    auto mock_detok = [&](const llama_token * toks, size_t n) -> std::string {{
        std::string out;
        out.reserve(n * 6);
        for (size_t i = 0; i < n; ++i) {{
            const std::string & p = pieces[toks[i] % pieces.size()];
            // Mimic SentencePiece leading-space stripping on index 0
            if (i == 0 && !p.empty() && p[0] == ' ') {{
                out.append(p.data() + 1, p.size() - 1);
            }} else {{
                out.append(p);
            }}
        }}
        return out;
    }};

    const int T = 2048;
    std::vector<llama_token> stream_toks(T);
    for (int i = 0; i < T; ++i) stream_toks[i] = static_cast<llama_token>(i % pieces.size());

    // O(T^2) baseline
    std::string stream_base_out;
    t0 = Clock::now();
    {{
        std::string committed;
        std::vector<llama_token> prefix_toks;
        prefix_toks.reserve(T);
        for (int i = 0; i < T; ++i) {{
            prefix_toks.push_back(stream_toks[i]);
            std::string full = mock_detok(prefix_toks.data(), prefix_toks.size());
            size_t end = full.size() > 4 ? full.size() - 4 : 0;
            if (end > committed.size()) {{
                stream_base_out.append(full, committed.size(), end - committed.size());
                committed.assign(full, 0, end);
            }}
        }}
        std::string full = mock_detok(prefix_toks.data(), prefix_toks.size());
        if (full.size() > committed.size()) {{
            stream_base_out.append(full, committed.size(), full.size() - committed.size());
        }}
    }}
    t1 = Clock::now();
    double ms_stream_base = ms_since(t0, t1);

    // O(T) rolling tail window
    std::string stream_opt_out;
    t0 = Clock::now();
    {{
        std::string committed;
        std::string win_prefix;
        size_t win_start = 0;
        size_t win_committed = 0;
        constexpr size_t suffix = 4, max_win = 32, keep_tail = 8;
        std::vector<llama_token> prefix_toks;
        prefix_toks.reserve(T);
        auto emit_step = [&](bool final_step) {{
            std::string wtxt = mock_detok(prefix_toks.data() + win_start, prefix_toks.size() - win_start);
            require(wtxt.size() >= win_committed && wtxt.compare(0, win_committed, win_prefix) == 0, "unstable");
            size_t end = final_step ? wtxt.size() : (wtxt.size() > suffix ? wtxt.size() - suffix : 0);
            if (end > win_committed) {{
                stream_opt_out.append(wtxt, win_committed, end - win_committed);
                committed.append(wtxt, win_committed, end - win_committed);
                win_prefix.assign(wtxt, 0, end);
                win_committed = end;
            }}
            if (!final_step && prefix_toks.size() - win_start >= max_win) {{
                for (size_t cand = prefix_toks.size() - keep_tail; cand > win_start; --cand) {{
                    std::string tail = mock_detok(prefix_toks.data() + cand, prefix_toks.size() - cand);
                    if (tail.size() <= wtxt.size()) {{
                        size_t dropped = wtxt.size() - tail.size();
                        if (dropped <= win_committed && wtxt.compare(dropped, tail.size(), tail) == 0) {{
                            win_start = cand;
                            win_committed -= dropped;
                            win_prefix.assign(tail, 0, win_committed);
                            break;
                        }}
                    }}
                }}
            }}
        }};
        for (int i = 0; i < T; ++i) {{
            prefix_toks.push_back(stream_toks[i]);
            emit_step(false);
        }}
        emit_step(true);
    }}
    t1 = Clock::now();
    double ms_stream_opt = ms_since(t0, t1);
    bool stream_exact = (stream_base_out == stream_opt_out) &&
                        (stream_opt_out == mock_detok(stream_toks.data(), stream_toks.size()));

    // Emit JSON summary
    std::printf("{{\\n");
    std::printf("  \\"chunk_down\\": {{\\"base_ms\\": %.4f, \\"opt_ms\\": %.4f, \\"speedup\\": %.2f, \\"max_err\\": %.3e}},\\n",
                ms_down_base, ms_down_opt, ms_down_base / ms_down_opt, err_down);
    std::printf("  \\"mtp_up_wt\\": {{\\"base_ms\\": %.4f, \\"opt_ms\\": %.4f, \\"speedup\\": %.2f, \\"max_err\\": %.3e}},\\n",
                ms_up_base, ms_up_opt, ms_up_base / ms_up_opt, err_up);
    std::printf("  \\"norm_emb\\": {{\\"base_us\\": %.4f, \\"opt_us\\": %.4f, \\"speedup\\": %.2f, \\"max_err\\": %.3e}},\\n",
                us_emb_base, us_emb_opt, us_emb_base / us_emb_opt, err_emb);
    std::printf("  \\"mean_pool\\": {{\\"base_us\\": %.4f, \\"opt_us\\": %.4f, \\"speedup\\": %.2f, \\"max_err\\": %.3e}},\\n",
                us_pool_base, us_pool_opt, us_pool_base / us_pool_opt, err_pool);
    std::printf("  \\"zero_mlp_arena\\": {{\\"base_ms\\": %.4f, \\"opt_ms\\": %.4f, \\"speedup\\": %.2f, \\"max_err\\": %.3e, \\"silu_fold_err\\": %.3e}},\\n",
                ms_zmlp_base, ms_zmlp_opt, ms_zmlp_base / ms_zmlp_opt, err_zmlp, err_silu_fold);
    std::printf("  \\"cone_bnb\\": {{\\"build_ms\\": %.2f, \\"dense_vd_ms\\": %.4f, \\"dense_vr_ms\\": %.4f, \\"bnb_ms\\": %.4f, \\"speedup_vs_vd\\": %.2f, \\"speedup_vs_vr\\": %.2f, \\"mismatches\\": %d, \\"prune_pct\\": %.2f}},\\n",
                ms_bnb_build, ms_dense_vd, ms_dense_vr, ms_bnb_query,
                ms_dense_vd / ms_bnb_query, ms_dense_vr / ms_bnb_query,
                bnb_mismatches, prune_ratio * 100.0);
    std::printf("  \\"token_stream\\": {{\\"base_ms\\": %.4f, \\"opt_ms\\": %.4f, \\"speedup\\": %.2f, \\"exact\\": %s}}\\n",
                ms_stream_base, ms_stream_opt, ms_stream_base / ms_stream_opt, stream_exact ? "true" : "false");
    std::printf("}}\\n");
    return 0;
}}
"""
    with tempfile.TemporaryDirectory() as tmpdir:
        src_path = Path(tmpdir) / "bench_r9.cpp"
        bin_path = Path(tmpdir) / "bench_r9"
        src_path.write_text(harness_cpp)
        compile_cmd = [
            "g++", "-std=c++17", "-O3", "-march=native", "-Wall", "-Wextra",
            str(src_path), "-o", str(bin_path),
        ]
        res = subprocess.run(compile_cmd, capture_output=True, text=True, check=True)
        assert res.stderr.strip() == "", f"Unexpected compiler warnings:\n{res.stderr}"
        run_res = subprocess.run([str(bin_path)], capture_output=True, text=True, check=True)
        print("\n[R9 AVX-512 Benchmark Results]\n" + run_res.stdout)
        return json.loads(run_res.stdout)


@pytest.fixture(scope="module")
def bench_results() -> dict:
    return _build_and_run_cpp_bench()


def test_avx512_simd_kernels_exactness_and_speedup(bench_results: dict) -> None:
    cd = bench_results["chunk_down"]
    assert cd["max_err"] < 1e-4
    assert cd["speedup"] > 1.5

    up = bench_results["mtp_up_wt"]
    assert up["max_err"] < 1e-4
    assert up["speedup"] > 1.5

    emb = bench_results["norm_emb"]
    assert emb["max_err"] < 1e-5
    assert emb["speedup"] > 1.2

    mp = bench_results["mean_pool"]
    assert mp["max_err"] < 1e-5
    assert mp["speedup"] > 1.5


def test_zero_mlp_arena_and_silu_scale_folding(bench_results: dict) -> None:
    zm = bench_results["zero_mlp_arena"]
    assert zm["max_err"] < 1e-5
    assert zm["silu_fold_err"] < 1e-4
    assert zm["speedup"] > 3.0


def test_cone_bnb_exact_argmax_and_pruning(bench_results: dict) -> None:
    cb = bench_results["cone_bnb"]
    assert cb["mismatches"] == 0, f"Cone-B&B had {cb['mismatches']} argmax mismatches!"
    assert cb["prune_pct"] > 95.0, f"Expected >95% row pruning, got {cb['prune_pct']:.2f}%"
    assert cb["speedup_vs_vr"] > 2.0
    assert cb["speedup_vs_vd"] > 50.0


def test_streaming_detokenize_exactness_and_speedup(bench_results: dict) -> None:
    ts = bench_results["token_stream"]
    assert ts["exact"] is True
    assert ts["speedup"] > 5.0


def test_photon_mmap_compiles_cleanly_and_caches_dlsym() -> None:
    mmap_src = (REPO_ROOT / "runtime" / "src" / "photon_mmap.c").read_text()
    assert "__attribute__((constructor))" in mmap_src
    assert "MADV_HUGEPAGE" in mmap_src
    with tempfile.TemporaryDirectory() as tmpdir:
        so_path = Path(tmpdir) / "test_photon_mmap.so"
        res = subprocess.run(
            ["gcc", "-O3", "-Wall", "-Wextra", "-shared", "-fPIC",
             "-o", str(so_path), str(REPO_ROOT / "runtime" / "src" / "photon_mmap.c"), "-ldl"],
            capture_output=True, text=True, check=True,
        )
        assert res.stderr.strip() == "", f"Unexpected warnings:\n{res.stderr}"
        assert so_path.exists()


def test_source_invariants_gguf_cache_fused_pair_probe_and_markers() -> None:
    convert_src = (REPO_ROOT / "src" / "convert_unlock.cpp").read_text()
    hiergen_src = (REPO_ROOT / "src" / "hiergen_model.h").read_text()
    retrofit_src = (REPO_ROOT / "src" / "photon_retrofit.h").read_text()
    probe_src = (REPO_ROOT / "runtime" / "src" / "probe.cpp").read_text()

    # Zero redundant GGUF parses in ensure_embedding_norm and ensure_output_projection
    ensure_norm = _extract_brace_block(convert_src, "void ensure_embedding_norm()")
    ensure_out = _extract_brace_block(convert_src, "void ensure_output_projection(bool prefer_gpu)")
    assert "gguf_init_from_file" not in ensure_norm
    assert "gguf_init_from_file" not in ensure_out
    assert "mapped_base + file_offset" in ensure_out

    # Fused pair choice scoring
    assert "retrofit_token_score_pair" in retrofit_src
    assert "retrofit_token_score_pair" in convert_src

    # Reverse-scan TemplateMarkers cache
    assert "struct TemplateMarkers" in hiergen_src
    assert "thread_local TemplateMarkers cache" in hiergen_src

    # probe.cpp dynamic hardware_concurrency
    assert "std::thread::hardware_concurrency()" in probe_src
    assert re.search(r"full_context\([^)]*,\s*8\s*,", probe_src) is None
    assert re.search(r"runtime\.generate\([^)]*,\s*8\s*,", probe_src) is None
