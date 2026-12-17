"""Standalone C++ unit tests & microbenchmarks for Track 2 retrofit optimizations:
- Compact token-ID raw replay buffer + closed-loop actual latent filtering
- In-place compact_kv sliding-window KV compaction
- Two-tier System/Tool PrefixKVCache (Tier-1 VRAM + Tier-2 Host RAM O(1) LRU)
- Quantized F16 / Q8_0 sidecar weight storage & fused dot-product helpers
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
RETROFIT_HEADER = ROOT / "src" / "photon_retrofit.h"
DEFAULT_LLAMA_INCLUDE = Path("/working_dir/c_409c5edb8a8ed505/llama.cpp/include")
DEFAULT_GGML_INCLUDE = Path("/working_dir/c_409c5edb8a8ed505/llama.cpp/ggml/include")

CPP_HARNESS = r"""
#include "llama.h"
#define PHOTON_RETROFIT_STANDALONE_HELPERS
#include "photon_retrofit.h"

#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <map>
#include <random>
#include <string>
#include <vector>

// ---------------------------------------------------------------------------
// Minimal in-memory mock of llama.cpp KV memory & sequence state APIs so we
// can test PrefixKVCache and compact_kv_sliding_window end-to-end without
// linking libllama.so.
// ---------------------------------------------------------------------------
struct MockLlamaMemory {
    bool can_shift = true;
    // seq_id -> map<pos, token_marker>
    std::map<llama_seq_id, std::map<llama_pos, int32_t>> seqs;
    size_t rm_calls = 0;
    size_t add_calls = 0;
    size_t cp_calls = 0;
};

struct llama_context {
    MockLlamaMemory mem;
    size_t state_get_calls = 0;
    size_t state_set_calls = 0;
};

extern "C" {

llama_memory_t llama_get_memory(const struct llama_context * ctx) {
    return ctx ? reinterpret_cast<llama_memory_t>(const_cast<MockLlamaMemory *>(&ctx->mem)) : nullptr;
}

bool llama_memory_can_shift(llama_memory_t mem) {
    auto * m = reinterpret_cast<MockLlamaMemory *>(mem);
    return m ? m->can_shift : false;
}

bool llama_memory_seq_rm(llama_memory_t mem, llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    auto * m = reinterpret_cast<MockLlamaMemory *>(mem);
    if (!m) return false;
    ++m->rm_calls;
    auto it = m->seqs.find(seq_id);
    if (it == m->seqs.end()) return true;
    if (p0 < 0 && p1 < 0) {
        it->second.clear();
        return true;
    }
    const llama_pos lo = p0 < 0 ? 0 : p0;
    for (auto pit = it->second.begin(); pit != it->second.end();) {
        if (pit->first >= lo && (p1 < 0 || pit->first < p1)) {
            pit = it->second.erase(pit);
        } else {
            ++pit;
        }
    }
    return true;
}

void llama_memory_seq_add(llama_memory_t mem, llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos delta) {
    auto * m = reinterpret_cast<MockLlamaMemory *>(mem);
    if (!m) return;
    ++m->add_calls;
    auto it = m->seqs.find(seq_id);
    if (it == m->seqs.end()) return;
    const llama_pos lo = p0 < 0 ? 0 : p0;
    std::map<llama_pos, int32_t> updated;
    for (const auto & kv : it->second) {
        if (kv.first >= lo && (p1 < 0 || kv.first < p1)) {
            updated[kv.first + delta] = kv.second;
        } else {
            updated[kv.first] = kv.second;
        }
    }
    it->second = std::move(updated);
}

void llama_memory_seq_cp(llama_memory_t mem, llama_seq_id src, llama_seq_id dst, llama_pos p0, llama_pos p1) {
    auto * m = reinterpret_cast<MockLlamaMemory *>(mem);
    if (!m) return;
    ++m->cp_calls;
    auto it = m->seqs.find(src);
    if (it == m->seqs.end()) return;
    const llama_pos lo = p0 < 0 ? 0 : p0;
    auto & dst_map = m->seqs[dst];
    for (const auto & kv : it->second) {
        if (kv.first >= lo && (p1 < 0 || kv.first < p1)) {
            dst_map[kv.first] = kv.second;
        }
    }
}

size_t llama_state_seq_get_size(struct llama_context * ctx, llama_seq_id seq_id) {
    if (!ctx) return 0;
    auto it = ctx->mem.seqs.find(seq_id);
    if (it == ctx->mem.seqs.end() || it->second.empty()) return 0;
    return sizeof(uint32_t) + it->second.size() * (sizeof(llama_pos) + sizeof(int32_t));
}

size_t llama_state_seq_get_data(struct llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id) {
    if (!ctx || !dst) return 0;
    const size_t needed = llama_state_seq_get_size(ctx, seq_id);
    if (needed == 0 || size < needed) return 0;
    ++ctx->state_get_calls;
    const auto & seq = ctx->mem.seqs[seq_id];
    uint32_t count = static_cast<uint32_t>(seq.size());
    size_t off = 0;
    std::memcpy(dst + off, &count, sizeof(count));
    off += sizeof(count);
    for (const auto & kv : seq) {
        std::memcpy(dst + off, &kv.first, sizeof(kv.first));
        off += sizeof(kv.first);
        std::memcpy(dst + off, &kv.second, sizeof(kv.second));
        off += sizeof(kv.second);
    }
    return off;
}

size_t llama_state_seq_set_data(struct llama_context * ctx, const uint8_t * src, size_t size, llama_seq_id dst_seq_id) {
    if (!ctx || !src || size < sizeof(uint32_t)) return 0;
    uint32_t count = 0;
    size_t off = 0;
    std::memcpy(&count, src + off, sizeof(count));
    off += sizeof(count);
    const size_t needed = sizeof(uint32_t) + static_cast<size_t>(count) * (sizeof(llama_pos) + sizeof(int32_t));
    if (size < needed) return 0;
    ++ctx->state_set_calls;
    auto & seq = ctx->mem.seqs[dst_seq_id];
    seq.clear();
    for (uint32_t i = 0; i < count; ++i) {
        llama_pos pos = 0;
        int32_t val = 0;
        std::memcpy(&pos, src + off, sizeof(pos));
        off += sizeof(pos);
        std::memcpy(&val, src + off, sizeof(val));
        off += sizeof(val);
        seq[pos] = val;
    }
    return off;
}

} // extern "C"

static double rel_l2_error(const std::vector<float> & ref, const std::vector<float> & approx) {
    assert(ref.size() == approx.size());
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double diff = static_cast<double>(ref[i]) - static_cast<double>(approx[i]);
        num += diff * diff;
        den += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    return den > 0.0 ? std::sqrt(num / den) : 0.0;
}

int main() {
    // -----------------------------------------------------------------------
    // Test 1: Q8_0 & F16 quantization round-trip accuracy, memory reduction,
    // and fused dot-product CPU microbenchmark speedup.
    // -----------------------------------------------------------------------
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    // Representative retrofit projection dimensions (e.g. chunk=4, width=2048 -> cols=8192, rank=64)
    const int rows = 64;
    const int cols = 8192;
    std::vector<float> w_f32(static_cast<size_t>(rows) * cols);
    std::vector<float> x_f32(static_cast<size_t>(cols));
    for (auto & v : w_f32) v = dist(rng);
    for (auto & v : x_f32) v = dist(rng);

    const auto w_f16 = QuantizedMatrixF16::from_f32(w_f32.data(), rows, cols);
    const auto w_q8 = QuantizedMatrixQ8_0::from_f32(w_f32.data(), rows, cols);

    const size_t f32_bytes = w_f32.size() * sizeof(float);
    const double f16_mem_ratio = static_cast<double>(f32_bytes) / static_cast<double>(w_f16.memory_bytes());
    const double q8_mem_ratio = static_cast<double>(f32_bytes) / static_cast<double>(w_q8.memory_bytes());
    assert(std::fabs(f16_mem_ratio - 2.0) < 1e-6);
    assert(std::fabs(q8_mem_ratio - (128.0 / 34.0)) < 1e-4);

    // Round-trip dequantization accuracy
    std::vector<float> deq_f16(w_f32.size()), deq_q8(w_f32.size());
    w_f16.dequantize(deq_f16.data());
    w_q8.dequantize(deq_q8.data());
    const double f16_rt_err = rel_l2_error(w_f32, deq_f16);
    const double q8_rt_err = rel_l2_error(w_f32, deq_q8);
    assert(f16_rt_err < 0.001);
    assert(q8_rt_err < 0.005);

    // Non-multiple-of-32 tail handling for Q8_0
    {
        const int tail_r = 5, tail_c = 77;
        std::vector<float> wt(static_cast<size_t>(tail_r) * tail_c);
        std::vector<float> xt(static_cast<size_t>(tail_c));
        for (auto & v : wt) v = dist(rng);
        for (auto & v : xt) v = dist(rng);
        auto wq = QuantizedMatrixQ8_0::from_f32(wt.data(), tail_r, tail_c);
        std::vector<float> ref(tail_r, 0.0f);
        for (int r = 0; r < tail_r; ++r) {
            ref[r] = std::inner_product(xt.begin(), xt.end(), wt.begin() + r * tail_c, 0.0f);
        }
        auto got_q8 = wq.matvec(xt.data());
        auto got_f32in = wq.matvec_f32_input(xt.data());
        assert(rel_l2_error(ref, got_q8) < 0.01);
        assert(rel_l2_error(ref, got_f32in) < 0.005);
    }

    // Reference F32 matvec + accuracy check
    auto f32_matvec = [&]() {
        std::vector<float> out(static_cast<size_t>(rows), 0.0f);
        for (int r = 0; r < rows; ++r) {
            const float * rp = w_f32.data() + static_cast<size_t>(r) * cols;
            float s = 0.0f;
            for (int c = 0; c < cols; ++c) s += rp[c] * x_f32[c];
            out[r] = s;
        }
        return out;
    };
    const auto ref_out = f32_matvec();
    const auto f16_out = w_f16.matvec(x_f32.data());
    const auto q8_out = w_q8.matvec(x_f32.data());
    const auto q8_f32in_out = w_q8.matvec_f32_input(x_f32.data());
    const double f16_mv_err = rel_l2_error(ref_out, f16_out);
    const double q8_mv_err = rel_l2_error(ref_out, q8_out);
    const double q8_f32in_err = rel_l2_error(ref_out, q8_f32in_out);
    assert(f16_mv_err < 0.001);
    assert(q8_mv_err < 0.006);
    assert(q8_f32in_err < 0.005);

    // Microbenchmark F32 vs F16 vs Q8_0 matvec (cold-ish larger matrix to reflect bandwidth)
    const int bench_rows = 256;
    const int bench_cols = 4096;
    std::vector<float> bw_f32(static_cast<size_t>(bench_rows) * bench_cols);
    std::vector<float> bx_f32(static_cast<size_t>(bench_cols));
    for (auto & v : bw_f32) v = dist(rng);
    for (auto & v : bx_f32) v = dist(rng);
    const auto bw_f16 = QuantizedMatrixF16::from_f32(bw_f32.data(), bench_rows, bench_cols);
    const auto bw_q8 = QuantizedMatrixQ8_0::from_f32(bw_f32.data(), bench_rows, bench_cols);

    const int iters = 80;
    volatile float sink = 0.0f;

    using Clock = std::chrono::steady_clock;
    auto t0 = Clock::now();
    for (int it = 0; it < iters; ++it) {
        std::vector<float> out(bench_rows);
        for (int r = 0; r < bench_rows; ++r) {
            const float * rp = bw_f32.data() + static_cast<size_t>(r) * bench_cols;
            out[r] = std::inner_product(bx_f32.begin(), bx_f32.end(), rp, 0.0f);
        }
        sink = out[it % bench_rows];
    }
    const double f32_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();

    auto t1 = Clock::now();
    for (int it = 0; it < iters; ++it) {
        auto out = bw_f16.matvec(bx_f32.data());
        sink = out[it % bench_rows];
    }
    const double f16_ms = std::chrono::duration<double, std::milli>(Clock::now() - t1).count();

    auto t2 = Clock::now();
    for (int it = 0; it < iters; ++it) {
        auto out = bw_q8.matvec(bx_f32.data());
        sink = out[it % bench_rows];
    }
    const double q8_ms = std::chrono::duration<double, std::milli>(Clock::now() - t2).count();
    (void)sink;

    // -----------------------------------------------------------------------
    // Test 2: PrefixKVCache (FNV-1a hashing, collision-safe token matching,
    // Tier-1 VRAM seq_cp, Tier-2 RAM LRU eviction under byte budget, stats).
    // -----------------------------------------------------------------------
    const std::vector<llama_token> p1 = {101, 202, 303, 404, 505};
    const std::vector<llama_token> p2 = {101, 202, 303, 404, 506}; // 1-token diff
    const std::vector<llama_token> p3 = {101, 202, 303, 404};      // length diff
    const std::vector<llama_token> p4 = {900, 901, 902, 903, 904};

    const uint64_t h1a = PrefixKVCache::hash_prefix(p1.data(), p1.size());
    const uint64_t h1b = PrefixKVCache::hash_prefix(p1.data(), p1.size());
    const uint64_t h2 = PrefixKVCache::hash_prefix(p2.data(), p2.size());
    const uint64_t h3 = PrefixKVCache::hash_prefix(p3.data(), p3.size());
    assert(h1a == h1b);
    assert(h1a != h2);
    assert(h1a != h3);
    assert(h2 != h3);
    assert(PrefixKVCache::tokens_equal(p1, p1.data(), p1.size()));
    assert(!PrefixKVCache::tokens_equal(p1, p2.data(), p2.size()));
    assert(!PrefixKVCache::tokens_equal(p1, p3.data(), p3.size()));

    // Two-tier test with mock llama_context (2 VRAM slots, RAM budget = 100 bytes)
    // Each 5-token mock sequence serializes to 4 + 5 * (4 + 4) = 44 bytes -> max 2 entries in RAM
    llama_context ctx;
    PrefixKVCache cache(/*vram_slots=*/2, /*ram_budget_bytes=*/100, /*base_vram_seq_id=*/1);

    auto populate_seq0 = [&](const std::vector<llama_token> & toks) {
        ctx.mem.seqs[0].clear();
        for (size_t i = 0; i < toks.size(); ++i) {
            ctx.mem.seqs[0][static_cast<llama_pos>(i)] = static_cast<int32_t>(toks[i]);
        }
    };

    // Cold miss
    assert(cache.restore(&ctx, 0, p1.data(), p1.size()) == PrefixCacheHit::Miss);

    // Store p1, p2 -> fills both Tier-1 VRAM slots & Tier-2 RAM (88 <= 100 bytes)
    populate_seq0(p1);
    assert(cache.store(&ctx, 0, p1.data(), p1.size()));
    populate_seq0(p2);
    assert(cache.store(&ctx, 0, p2.data(), p2.size()));

    // Tier-1 VRAM hit on p1 (makes p1 MRU in Tier-1, p2 LRU)
    ctx.mem.seqs[0].clear();
    assert(cache.restore(&ctx, 0, p1.data(), p1.size()) == PrefixCacheHit::Tier1Vram);
    assert(ctx.mem.seqs[0].size() == p1.size());
    assert(ctx.mem.seqs[0][4] == 505);

    // Store p4 -> evicts p2 from Tier-1 VRAM AND evicts oldest from Tier-2 RAM (budget 100 bytes -> 2 entries max)
    // Note: in RAM, p2 was pushed after p1, so p1 is LRU in RAM -> p1 gets evicted from RAM while staying in VRAM!
    populate_seq0(p4);
    assert(cache.store(&ctx, 0, p4.data(), p4.size()));
    assert(cache.ram_bytes_used() <= cache.ram_budget_bytes());
    assert(cache.ram_entry_count() == 2);

    // Now p2 was evicted from Tier-1 VRAM, but is STILL in Tier-2 RAM -> Tier2Ram hit & re-promotes to VRAM!
    ctx.mem.seqs[0].clear();
    assert(cache.restore(&ctx, 0, p2.data(), p2.size()) == PrefixCacheHit::Tier2Ram);
    assert(ctx.mem.seqs[0].size() == p2.size());
    assert(ctx.mem.seqs[0][4] == 506);

    // Next restore of p2 is now a Tier-1 VRAM hit!
    ctx.mem.seqs[0].clear();
    assert(cache.restore(&ctx, 0, p2.data(), p2.size()) == PrefixCacheHit::Tier1Vram);

    const auto cstats = cache.stats();
    assert(cstats.misses == 1);
    assert(cstats.tier1_hits == 2);
    assert(cstats.tier2_hits == 1);
    assert(cstats.stores == 3);
    assert(cstats.vram_evictions >= 1);
    assert(cstats.ram_evictions >= 1);

    // Direct Tier-2 RAM LRU eviction test under strict byte budget (budget = 200 bytes, 3x 80-byte entries)
    PrefixKVCache ram_only(/*vram_slots=*/0, /*ram_budget_bytes=*/200);
    assert(ram_only.store_ram_entry(p1.data(), p1.size(), std::vector<uint8_t>(80, 1)));
    assert(ram_only.store_ram_entry(p2.data(), p2.size(), std::vector<uint8_t>(80, 2)));
    // Touch p1 so p2 becomes LRU
    const auto * hit_p1 = ram_only.lookup_ram_entry(p1.data(), p1.size());
    assert(hit_p1 != nullptr && (*hit_p1)[0] == 1);
    // Insert p4 (80 bytes) -> must evict p2 (LRU), keep p1 and p4
    assert(ram_only.store_ram_entry(p4.data(), p4.size(), std::vector<uint8_t>(80, 4)));
    assert(ram_only.ram_bytes_used() == 160);
    assert(ram_only.contains(p1.data(), p1.size()));
    assert(!ram_only.contains(p2.data(), p2.size()));
    assert(ram_only.contains(p4.data(), p4.size()));
    assert(ram_only.stats().ram_evictions == 1);

    // -----------------------------------------------------------------------
    // Test 3: In-place compact_kv_sliding_window & compact_kv_to_budget
    // -----------------------------------------------------------------------
    llama_context kv_ctx;
    llama_pos cur_pos = 100;
    for (llama_pos p = 0; p < cur_pos; ++p) {
        kv_ctx.mem.seqs[0][p] = static_cast<int32_t>(1000 + p);
    }
    // Keep prefix [0, 16), evict [16, 48) (32 positions), shift [48, 100) -> [16, 68)
    assert(compact_kv_sliding_window(&kv_ctx, 0, cur_pos, 16, 32));
    assert(cur_pos == 68);
    assert(kv_ctx.mem.seqs[0].size() == 68);
    assert(kv_ctx.mem.seqs[0][0] == 1000);
    assert(kv_ctx.mem.seqs[0][15] == 1015);
    assert(kv_ctx.mem.seqs[0][16] == 1048);
    assert(kv_ctx.mem.seqs[0][67] == 1099);

    // compact_kv_to_budget: compact 68 -> 40 while keeping prefix 16
    assert(compact_kv_to_budget(&kv_ctx, 0, cur_pos, 16, 40));
    assert(cur_pos == 40);
    assert(kv_ctx.mem.seqs[0][15] == 1015);
    assert(kv_ctx.mem.seqs[0][16] == 1076);
    assert(kv_ctx.mem.seqs[0][39] == 1099);

    // Non-shiftable memory returns false cleanly without mutating cur_pos
    kv_ctx.mem.can_shift = false;
    assert(!compact_kv_sliding_window(&kv_ctx, 0, cur_pos, 16, 8));
    assert(cur_pos == 40);

    // -----------------------------------------------------------------------
    // Test 4: Compact token-ID raw buffer footprint reduction & closed-loop
    // actual latent drift filtering.
    // -----------------------------------------------------------------------
    const int hidden_width = 2048;
    CompactTokenBuffer raw_buf;
    raw_buf.reserve(64);
    for (int i = 0; i < 64; ++i) raw_buf.push_back(static_cast<llama_token>(i + 10));
    const size_t raw_tok_bytes = raw_buf.memory_bytes();
    const size_t raw_flt_bytes = raw_buf.equivalent_float_bytes(hidden_width);
    const double raw_reduction = static_cast<double>(raw_flt_bytes) / static_cast<double>(raw_tok_bytes);
    assert(raw_tok_bytes == 64 * sizeof(llama_token));
    assert(raw_flt_bytes == 64 * static_cast<size_t>(hidden_width) * sizeof(float));
    assert(std::fabs(raw_reduction - 2048.0) < 1e-6);

    auto mat = raw_buf.materialize([](llama_token t) {
        return std::vector<float>{static_cast<float>(t), static_cast<float>(t) * 0.5f};
    });
    assert(mat.size() == 64 && mat[0][0] == 10.0f && mat[63][0] == 73.0f);

    // Closed-loop vs open-loop autoregressive drift simulation over 16 chunks
    std::vector<float> true_latent(128, 1.0f);
    std::vector<float> open_state = true_latent;
    std::vector<float> closed_state = true_latent;
    ClosedLoopLatentFilter cl_filter(0.5f);
    for (int step = 0; step < 16; ++step) {
        // Simulated per-step predictor bias of +0.05 on every coordinate
        for (size_t i = 0; i < open_state.size(); ++i) {
            open_state[i] += 0.05f;
            closed_state[i] += 0.05f;
        }
        closed_state = cl_filter.apply(closed_state, true_latent);
    }
    const double open_drift = rel_l2_error(true_latent, open_state);
    const double closed_drift = rel_l2_error(true_latent, closed_state);
    assert(closed_drift < open_drift * 0.2);
    assert(cl_filter.steps == 16);

    // Print structured JSON summary for pytest assertions & reporting
    std::printf(
        "{\"f16_mem_ratio\": %.4f, \"q8_mem_ratio\": %.4f, "
        "\"f16_rt_err\": %.6f, \"q8_rt_err\": %.6f, "
        "\"f16_mv_err\": %.6f, \"q8_mv_err\": %.6f, \"q8_f32in_err\": %.6f, "
        "\"f32_ms\": %.3f, \"f16_ms\": %.3f, \"q8_ms\": %.3f, "
        "\"q8_speedup\": %.3f, \"f16_speedup\": %.3f, "
        "\"raw_buffer_reduction\": %.1f, "
        "\"open_drift\": %.6f, \"closed_drift\": %.6f, "
        "\"prefix_tier1_hits\": %zu, \"prefix_tier2_hits\": %zu, "
        "\"prefix_misses\": %zu, \"prefix_ram_evictions\": %zu}\n",
        f16_mem_ratio, q8_mem_ratio,
        f16_rt_err, q8_rt_err,
        f16_mv_err, q8_mv_err, q8_f32in_err,
        f32_ms, f16_ms, q8_ms,
        f32_ms / q8_ms, f32_ms / f16_ms,
        raw_reduction,
        open_drift, closed_drift,
        cstats.tier1_hits, cstats.tier2_hits,
        cstats.misses, cstats.ram_evictions);
    return 0;
}
"""

FALLBACK_MOCK_LLAMA_H = r"""
#pragma once
#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef int32_t llama_token;
typedef int32_t llama_pos;
typedef int32_t llama_seq_id;
struct llama_context;
typedef struct llama_memory_i * llama_memory_t;
llama_memory_t llama_get_memory(const struct llama_context * ctx);
bool llama_memory_can_shift(llama_memory_t mem);
bool llama_memory_seq_rm(llama_memory_t mem, llama_seq_id seq_id, llama_pos p0, llama_pos p1);
void llama_memory_seq_add(llama_memory_t mem, llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos delta);
void llama_memory_seq_cp(llama_memory_t mem, llama_seq_id src, llama_seq_id dst, llama_pos p0, llama_pos p1);
size_t llama_state_seq_get_size(struct llama_context * ctx, llama_seq_id seq_id);
size_t llama_state_seq_get_data(struct llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id);
size_t llama_state_seq_set_data(struct llama_context * ctx, const uint8_t * src, size_t size, llama_seq_id dst_seq_id);
#ifdef __cplusplus
}
#endif
"""


class RetrofitAndPrefixCacheTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if shutil.which("g++") is None:
            raise unittest.SkipTest("g++ compiler not available")
        cls._tmpdir = tempfile.TemporaryDirectory(prefix="photon_r7_test_")
        tmp = Path(cls._tmpdir.name)
        src = tmp / "test_r7.cpp"
        bin_path = tmp / "test_r7"
        src.write_text(CPP_HARNESS, encoding="utf-8")

        include_flags = [f"-I{ROOT / 'src'}"]
        llama_inc = Path(os.environ.get("LLAMA_INCLUDE_DIR", str(DEFAULT_LLAMA_INCLUDE)))
        ggml_inc = Path(os.environ.get("GGML_INCLUDE_DIR", str(DEFAULT_GGML_INCLUDE)))
        if (llama_inc / "llama.h").is_file() and (ggml_inc / "ggml.h").is_file():
            include_flags.extend([f"-I{llama_inc}", f"-I{ggml_inc}"])
        else:
            (tmp / "llama.h").write_text(FALLBACK_MOCK_LLAMA_H, encoding="utf-8")
            include_flags.append(f"-I{tmp}")

        cmd = [
            "g++",
            "-std=c++17",
            "-O3",
            "-Wall",
            "-Wextra",
            "-Werror",
            *include_flags,
            str(src),
            "-o",
            str(bin_path),
        ]
        compile_res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if compile_res.returncode != 0:
            raise AssertionError(
                f"Standalone C++ test compile failed:\nCMD: {' '.join(cmd)}\n"
                f"STDOUT:\n{compile_res.stdout}\nSTDERR:\n{compile_res.stderr}"
            )

        run_res = subprocess.run([str(bin_path)], capture_output=True, text=True, check=False)
        if run_res.returncode != 0:
            raise AssertionError(
                f"Standalone C++ test binary failed (rc={run_res.returncode}):\n"
                f"STDOUT:\n{run_res.stdout}\nSTDERR:\n{run_res.stderr}"
            )
        cls.metrics = json.loads(run_res.stdout.strip().splitlines()[-1])

    @classmethod
    def tearDownClass(cls):
        if hasattr(cls, "_tmpdir"):
            cls._tmpdir.cleanup()

    def test_quantization_accuracy_memory_and_speedup(self):
        m = self.metrics
        self.assertAlmostEqual(m["f16_mem_ratio"], 2.0, places=3)
        self.assertAlmostEqual(m["q8_mem_ratio"], 128.0 / 34.0, places=2)
        self.assertLess(m["f16_rt_err"], 0.001)
        self.assertLess(m["q8_rt_err"], 0.005)
        self.assertLess(m["f16_mv_err"], 0.001)
        self.assertLess(m["q8_mv_err"], 0.006)
        self.assertLess(m["q8_f32in_err"], 0.005)
        self.assertGreater(m["q8_speedup"], 1.0, f"Expected Q8_0 speedup > 1.0x, got {m}")

    def test_prefix_kv_cache_two_tier_and_lru(self):
        m = self.metrics
        self.assertEqual(m["prefix_tier1_hits"], 2)
        self.assertEqual(m["prefix_tier2_hits"], 1)
        self.assertEqual(m["prefix_misses"], 1)
        self.assertGreaterEqual(m["prefix_ram_evictions"], 1)

    def test_compact_raw_token_buffer_and_closed_loop_filter(self):
        m = self.metrics
        self.assertAlmostEqual(m["raw_buffer_reduction"], 2048.0, places=1)
        self.assertLess(m["closed_drift"], m["open_drift"] * 0.2)


if __name__ == "__main__":
    unittest.main()
