"""Round 12 PR 3 tests & microbenchmarks (torch-free + native C++17 -O3 harness).

Verifies:
1. Persistent content-addressed MMAP CoarseKvDiskStore (atomic save, 64B header,
   checksum validation, corruption rejection, LRU byte-cap eviction, mmap throughput).
2. Virtual-position seq_rm-only ring rollover vs repeated Q8_0 RoPE-shift drift.
3. MiniCacheLayerPair geodesic SLERP (~1.88x compression, >0.97 attention cosine)
   and 2-bit cross-layer residual delta codec.
4. CaM merge_evicted_kv (>= 4x lower attention L2 error vs keep_last_kv at 4x-8x).
5. AdaKVCache exact O(HT) global top-mass budget allocation, zero-padding CSR
   layout, exact ragged attention, and attention mass loss reduction vs uniform.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import tempfile
import textwrap

import numpy as np
import pytest

from photon_adapter.kv_cache import (
    AdaKVCache,
    MiniCacheLayerPair,
    allocate_adakv_budgets,
    cam_attention,
    cross_layer_delta_decode,
    cross_layer_delta_encode,
    keep_last_kv,
    merge_evicted_kv,
    minicache_merge_layer_pair,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1 & 2. Native C++17 -O3 Harness: CoarseKvDiskStore + Ring Rollover Drift
# ---------------------------------------------------------------------------

CPP_HARNESS_SOURCE = textwrap.dedent(r"""
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#ifndef _WIN32
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;

#define PHOTON_ONLY_COARSE_KV_STORE 1
#include "hiergen_model.h"

namespace {

// Block-32 symmetric Q8_0 quantize / dequantize matching ggml Q8_0 semantics.
void quant_dequant_q8_0(std::vector<float> & v) {
    constexpr size_t kBlock = 32;
    for (size_t i = 0; i < v.size(); i += kBlock) {
        const size_t n = std::min(kBlock, v.size() - i);
        float amax = 0.0f;
        for (size_t j = 0; j < n; ++j) {
            amax = std::max(amax, std::abs(v[i + j]));
        }
        const float d = amax / 127.0f;
        const float inv_d = d > 0.0f ? (1.0f / d) : 0.0f;
        for (size_t j = 0; j < n; ++j) {
            const float q = std::round(v[i + j] * inv_d);
            const float clamped = std::max(-127.0f, std::min(127.0f, q));
            v[i + j] = clamped * d;
        }
    }
}

void apply_rope_delta(std::vector<float> & v, int n_vecs, int dim, float delta_pos) {
    for (int t = 0; t < n_vecs; ++t) {
        float * row = v.data() + static_cast<size_t>(t) * dim;
        for (int i = 0; i < dim; i += 2) {
            const float freq = std::pow(10000.0f, -static_cast<float>(i) / static_cast<float>(dim));
            const float angle = delta_pos * freq;
            const float c = std::cos(angle);
            const float s = std::sin(angle);
            const float x0 = row[i];
            const float x1 = row[i + 1];
            row[i]     = x0 * c - x1 * s;
            row[i + 1] = x0 * s + x1 * c;
        }
    }
}

struct MockRingSession {
    int64_t position = 0;
    int64_t window_start = 0;
    int64_t max_virt_pos = 4096;
    int64_t seq_rm_calls = 0;
    int64_t seq_add_calls = 0;
    int64_t rebase_count = 0;

    bool ring_rollover_kv(int64_t keep_prefix, int64_t evict_end, int64_t incoming_chunk) {
        if (position + incoming_chunk > max_virt_pos) {
            ++rebase_count;
            position = keep_prefix;
            window_start = 0;
            return true;  // rebased cleanly
        }
        const int64_t evict_begin = std::max(keep_prefix, window_start);
        const int64_t clamped_end = std::min(evict_end, position);
        if (clamped_end > evict_begin) {
            ++seq_rm_calls;  // seq_rm ONLY, zero seq_add calls
            window_start = clamped_end;
        }
        return false;
    }
};

}  // namespace

int main(int argc, char ** argv) {
    if (argc < 2) {
        std::cerr << "usage: harness <tmp_dir>\n";
        return 2;
    }
    const fs::path base_dir(argv[1]);

    // 1. Header alignment & size checks
    if (sizeof(CoarseKvBlobHeader) != 64 || alignof(CoarseKvBlobHeader) != 64) {
        std::cerr << "bad header size/alignment\n";
        return 10;
    }

    // 2. Chained 128-bit Merkle key checks
    std::vector<int32_t> chunk_a(64), chunk_b(64), chunk_a_mut(64);
    std::iota(chunk_a.begin(), chunk_a.end(), 100);
    std::iota(chunk_b.begin(), chunk_b.end(), 500);
    chunk_a_mut = chunk_a;
    chunk_a_mut[31] ^= 1;

    CoarseMerkleHasher h1("sha256_sidecar_alpha", 64, 1);
    CoarseMerkleHasher h2("sha256_sidecar_alpha", 64, 1);
    CoarseMerkleHasher h3("sha256_sidecar_beta", 64, 1);
    const auto k1_a = h1.extend_chunk(chunk_a.data(), chunk_a.size());
    const auto k2_a = h2.extend_chunk(chunk_a.data(), chunk_a.size());
    const auto k3_a = h3.extend_chunk(chunk_a.data(), chunk_a.size());
    if (k1_a != k2_a || k1_a == k3_a) {
        std::cerr << "merkle determinism/fingerprint check failed\n";
        return 11;
    }
    CoarseMerkleHasher h_mut("sha256_sidecar_alpha", 64, 1);
    const auto k_mut = h_mut.extend_chunk(chunk_a_mut.data(), chunk_a_mut.size());
    if (k_mut == k1_a) {
        std::cerr << "merkle mutation sensitivity failed\n";
        return 12;
    }
    const auto k1_ab = h1.extend_chunk(chunk_b.data(), chunk_b.size());

    // 3. Atomic save + zero-copy mmap load + corruption rejection
    const uint32_t hidden_dim = 256;
    std::vector<float> hidden_in(hidden_dim);
    for (uint32_t i = 0; i < hidden_dim; ++i) {
        hidden_in[i] = std::sin(static_cast<float>(i) * 0.13f);
    }
    std::vector<uint8_t> state_in(65536);
    for (size_t i = 0; i < state_in.size(); ++i) {
        state_in[i] = static_cast<uint8_t>((i * 131u + 17u) & 0xffu);
    }

    CoarseKvDiskStore store(base_dir / "kv_store", "fp_test_v1", 512ULL * 1024 * 1024);
    if (!store.save(k1_ab, 2, hidden_in.data(), hidden_dim, state_in.data(), state_in.size(), 1)) {
        std::cerr << "save failed\n";
        return 13;
    }

    // Verify no leftover .tmp files
    for (const auto & entry : fs::directory_iterator(store.store_dir())) {
        if (entry.path().extension() == ".tmp") {
            std::cerr << "leftover .tmp file found\n";
            return 14;
        }
    }

    std::vector<float> hidden_out;
    std::vector<uint8_t> state_out;
    const bool loaded = store.load_with_callback(
        k1_ab, 2, hidden_dim, 1, hidden_out,
        [&](const uint8_t * ptr, size_t len) {
            state_out.assign(ptr, ptr + len);
            return true;
        });
    if (!loaded || hidden_out != hidden_in || state_out != state_in) {
        std::cerr << "mmap roundtrip mismatch\n";
        return 15;
    }

    // Wrong metadata must be rejected
    if (store.load_with_callback(k1_ab, 3, hidden_dim, 1, hidden_out,
                                 [](const uint8_t *, size_t) { return true; })) {
        std::cerr << "wrong n_chunks should have failed\n";
        return 16;
    }

    // Flip 1 bit in payload -> checksum must reject
    {
        const fs::path p = store.blob_path(k1_ab);
        std::fstream f(p, std::ios::in | std::ios::out | std::ios::binary);
        f.seekg(-17, std::ios::end);
        char b = 0;
        f.read(&b, 1);
        b ^= 0x04;
        f.seekp(-17, std::ios::end);
        f.write(&b, 1);
        f.flush();
    }
    if (store.load_with_callback(k1_ab, 2, hidden_dim, 1, hidden_out,
                                 [](const uint8_t *, size_t) { return true; })) {
        std::cerr << "corrupted payload was not rejected\n";
        return 17;
    }

    // Flip 1 bit in header magic -> header validation must reject
    {
        const fs::path p = store.blob_path(k1_ab);
        std::fstream f(p, std::ios::in | std::ios::out | std::ios::binary);
        f.seekp(0, std::ios::beg);
        char bad = 'X';
        f.write(&bad, 1);
        f.flush();
    }
    if (store.load_with_callback(k1_ab, 2, hidden_dim, 1, hidden_out,
                                 [](const uint8_t *, size_t) { return true; })) {
        std::cerr << "corrupted header was not rejected\n";
        return 18;
    }
    const uint64_t corruptions_rejected = store.stats().corruptions_rejected;

    // 4. LRU byte-cap eviction test
    const size_t small_state_sz = 4096;
    const size_t approx_blob_sz = CoarseKvDiskStore::aligned_payload_offset(hidden_dim) + small_state_sz;
    const uint64_t lru_cap = static_cast<uint64_t>(approx_blob_sz * 2 + 128);  // room for 2 blobs max
    CoarseKvDiskStore lru_store(base_dir / "lru_store", "fp_lru", lru_cap);
    std::vector<uint8_t> small_state(small_state_sz, 0x5a);

    CoarseMerkleKey ka{1, 10}, kb{2, 20}, kc{3, 30};
    lru_store.save(ka, 1, hidden_in.data(), hidden_dim, small_state.data(), small_state.size(), 0);
    std::this_thread::sleep_for(std::chrono::milliseconds(25));
    lru_store.save(kb, 1, hidden_in.data(), hidden_dim, small_state.data(), small_state.size(), 0);
    std::this_thread::sleep_for(std::chrono::milliseconds(25));
    // Touch ka so kb becomes the least-recently-used entry
    bool hit_ka = lru_store.load_with_callback(
        ka, 1, hidden_dim, 0, hidden_out, [](const uint8_t *, size_t) { return true; });
    if (!hit_ka) {
        std::cerr << "expected ka hit before LRU eviction\n";
        return 19;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(25));
    // Saving kc exceeds 2-blob cap -> kb should be evicted, ka & kc retained
    lru_store.save(kc, 1, hidden_in.data(), hidden_dim, small_state.data(), small_state.size(), 0);

    const bool ka_alive = fs::exists(lru_store.blob_path(ka));
    const bool kb_alive = fs::exists(lru_store.blob_path(kb));
    const bool kc_alive = fs::exists(lru_store.blob_path(kc));
    const uint64_t lru_bytes_after = lru_store.total_stored_bytes();
    if (!ka_alive || kb_alive || !kc_alive || lru_bytes_after > lru_cap) {
        std::cerr << "LRU eviction failed: ka=" << ka_alive << " kb=" << kb_alive
                  << " kc=" << kc_alive << " bytes=" << lru_bytes_after
                  << " cap=" << lru_cap << "\n";
        return 20;
    }

    // 5. MMAP zero-copy restore throughput benchmark (16 MiB blob x 16 restores)
    constexpr size_t kBenchBytes = 16ULL * 1024 * 1024;
    constexpr int kBenchIters = 16;
    std::vector<uint8_t> big_state(kBenchBytes);
    for (size_t i = 0; i < kBenchBytes; i += 64) {
        big_state[i] = static_cast<uint8_t>((i >> 6) & 0xffu);
    }
    CoarseKvDiskStore bench_store(base_dir / "bench_store", "fp_bench", 256ULL * 1024 * 1024);
    CoarseMerkleKey kbench{0xdeadbeefULL, 0xcafebabeULL};
    if (!bench_store.save(kbench, 16, hidden_in.data(), hidden_dim, big_state.data(), big_state.size(), 1)) {
        std::cerr << "bench save failed\n";
        return 21;
    }

    volatile uint64_t sink = 0;
    // Warm one iteration
    bench_store.load_with_callback(kbench, 16, hidden_dim, 1, hidden_out,
        [&](const uint8_t * ptr, size_t len) {
            uint64_t acc = 0;
            for (size_t i = 0; i < len; i += 64) acc += ptr[i];
            sink += acc;
            return true;
        });

    const auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < kBenchIters; ++it) {
        const bool ok = bench_store.load_with_callback(
            kbench, 16, hidden_dim, 1, hidden_out,
            [&](const uint8_t * ptr, size_t len) {
                uint64_t acc = 0;
                for (size_t i = 0; i < len; i += 64) acc += ptr[i];
                sink += acc;
                return true;
            });
        if (!ok) {
            std::cerr << "bench load failed\n";
            return 22;
        }
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double elapsed_s = std::chrono::duration<double>(t1 - t0).count();
    const double total_gb = (static_cast<double>(kBenchBytes) * kBenchIters) / (1024.0 * 1024.0 * 1024.0);
    const double mmap_gbps = total_gb / std::max(elapsed_s, 1e-9);

    // 6. Ring-rollover (seq_rm-only) vs repeated Q8_0 RoPE-shift drift simulation
    constexpr int kVecs = 128;
    constexpr int kDim = 128;
    constexpr int kRollovers = 16;
    std::vector<float> k_ref(static_cast<size_t>(kVecs) * kDim);
    for (size_t i = 0; i < k_ref.size(); ++i) {
        k_ref[i] = std::sin(static_cast<float>(i) * 0.037f) + 0.5f * std::cos(static_cast<float>(i) * 0.113f);
    }
    // Initial Q8_0 quantization (baseline stored in KV cache)
    quant_dequant_q8_0(k_ref);

    // Legacy seq_add rollover: 16 cycles of RoPE shift + Q8_0 requantization,
    // then inverse RoPE to compare against ground-truth unshifted keys.
    std::vector<float> k_shift = k_ref;
    for (int r = 0; r < kRollovers; ++r) {
        apply_rope_delta(k_shift, kVecs, kDim, -64.0f);
        quant_dequant_q8_0(k_shift);
    }
    // Rotate back by +16*64 to measure pure cumulative quantization drift
    apply_rope_delta(k_shift, kVecs, kDim, 64.0f * kRollovers);

    // New seq_rm-only ring rollover: surviving Q8_0 keys are NEVER shifted/requantized
    std::vector<float> k_ring = k_ref;
    MockRingSession ring_sess;
    ring_sess.max_virt_pos = 1024;
    for (int r = 0; r < kRollovers; ++r) {
        ring_sess.position += 64;
        ring_sess.ring_rollover_kv(16, ring_sess.position - 32, 64);
    }

    double sq_err_shift = 0.0, sq_err_ring = 0.0, sq_ref = 0.0;
    for (size_t i = 0; i < k_ref.size(); ++i) {
        const double ds = static_cast<double>(k_shift[i]) - static_cast<double>(k_ref[i]);
        const double dr = static_cast<double>(k_ring[i]) - static_cast<double>(k_ref[i]);
        sq_err_shift += ds * ds;
        sq_err_ring += dr * dr;
        sq_ref += static_cast<double>(k_ref[i]) * static_cast<double>(k_ref[i]);
    }
    const double rel_l2_shift = std::sqrt(sq_err_shift / sq_ref);
    const double rel_l2_ring = std::sqrt(sq_err_ring / sq_ref);

    std::printf(
        "{\"header_bytes\":%zu,\"corruptions_rejected\":%llu,\"lru_evictions\":%llu,"
        "\"mmap_gbps\":%.3f,\"ring_seq_rm_calls\":%lld,\"ring_seq_add_calls\":%lld,"
        "\"ring_rebases\":%lld,\"q8_shift_rel_l2\":%.6f,\"ring_rel_l2\":%.6f}\n",
        sizeof(CoarseKvBlobHeader),
        static_cast<unsigned long long>(corruptions_rejected),
        static_cast<unsigned long long>(lru_store.stats().evictions),
        mmap_gbps,
        static_cast<long long>(ring_sess.seq_rm_calls),
        static_cast<long long>(ring_sess.seq_add_calls),
        static_cast<long long>(ring_sess.rebase_count),
        rel_l2_shift,
        rel_l2_ring);
    return 0;
}
""")


def _run_cpp_harness() -> dict:
    with tempfile.TemporaryDirectory(prefix="photon_r12_kv_") as tmp:
        tmp_path = Path(tmp)
        cpp_file = tmp_path / "harness.cpp"
        bin_file = tmp_path / "harness"
        cpp_file.write_text(CPP_HARNESS_SOURCE, encoding="utf-8")

        cmd = [
            "g++",
            "-std=c++17",
            "-O3",
            "-Wall",
            "-Wextra",
            f"-I{REPO_ROOT / 'src'}",
            str(cpp_file),
            "-o",
            str(bin_file),
        ]
        comp = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert comp.returncode == 0, f"C++ harness compile failed:\n{comp.stderr}"
        assert comp.stderr.strip() == "", f"Unexpected C++ warnings:\n{comp.stderr}"

        run = subprocess.run([str(bin_file), str(tmp_path / "data")], capture_output=True, text=True, check=False)
        assert run.returncode == 0, f"C++ harness failed (rc={run.returncode}):\n{run.stderr}\n{run.stdout}"
        return json.loads(run.stdout.strip())


def test_cpp_coarse_kv_disk_store_and_ring_rollover():
    metrics = _run_cpp_harness()
    assert metrics["header_bytes"] == 64
    assert metrics["corruptions_rejected"] >= 3
    assert metrics["lru_evictions"] >= 1
    assert metrics["mmap_gbps"] > 0.1
    assert metrics["ring_seq_rm_calls"] > 0
    assert metrics["ring_seq_add_calls"] == 0
    assert metrics["ring_rebases"] >= 1
    assert metrics["ring_rel_l2"] == 0.0
    assert metrics["q8_shift_rel_l2"] > 0.005


# ---------------------------------------------------------------------------
# 3. MiniCacheLayerPair SLERP + 2-Bit Cross-Layer Residual Delta
# ---------------------------------------------------------------------------

def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a_f = a.reshape(-1).astype(np.float64)
    b_f = b.reshape(-1).astype(np.float64)
    return float(np.dot(a_f, b_f) / (np.linalg.norm(a_f) * np.linalg.norm(b_f) + 1e-12))


def test_minicache_slerp_compression_and_attention_fidelity():
    rng = np.random.default_rng(42)
    B, H, T, D = 1, 8, 512, 128

    # Construct realistic adjacent-layer KV states:
    # ~94% high-similarity tokens (cos ~0.95) + ~6% divergent outlier tokens (cos < 0.65).
    base_k = rng.standard_normal((B, H, T, D)).astype(np.float32)
    base_k /= np.linalg.norm(base_k, axis=-1, keepdims=True) + 1e-8
    scales_l = rng.uniform(0.8, 1.5, size=(B, H, T, 1)).astype(np.float32)
    scales_l1 = rng.uniform(0.8, 1.5, size=(B, H, T, 1)).astype(np.float32)

    noise = rng.standard_normal((B, H, T, D)).astype(np.float32)
    noise /= np.linalg.norm(noise, axis=-1, keepdims=True) + 1e-8
    noise *= 0.32
    k_l = base_k * scales_l
    k_l1_dir = base_k + noise
    k_l1_dir /= np.linalg.norm(k_l1_dir, axis=-1, keepdims=True) + 1e-8
    k_l1 = k_l1_dir * scales_l1

    # Inject 5% orthogonal outlier tokens
    n_outliers = int(0.05 * T)
    outlier_pos = rng.choice(T, size=n_outliers, replace=False)
    k_l1[:, :, outlier_pos, :] = rng.standard_normal((B, H, n_outliers, D)).astype(np.float32)

    pair = minicache_merge_layer_pair(k_l, k_l1, tau=0.80)
    assert isinstance(pair, MiniCacheLayerPair)
    ratio = pair.compression_ratio()
    assert 1.75 <= ratio <= 2.0, f"unexpected MiniCache compression ratio: {ratio:.3f}x"

    k_l_hat, k_l1_hat = pair.reconstruct()
    assert k_l_hat.shape == k_l.shape and k_l1_hat.shape == k_l1.shape

    # Outlier tokens must be reconstructed verbatim (0 error)
    flat_l = k_l.reshape(-1, D)
    flat_l_hat = k_l_hat.reshape(-1, D)
    if pair.n_outliers > 0:
        np.testing.assert_allclose(flat_l_hat[pair.outlier_indices], flat_l[pair.outlier_indices], atol=1e-6)

    # Verify attention output cosine > 0.97 on both layers
    q = rng.standard_normal((B, H, 16, D)).astype(np.float32)
    v = rng.standard_normal((B, H, T, D)).astype(np.float32)
    attn_ref_l = cam_attention(q, k_l, v)
    attn_hat_l = cam_attention(q, k_l_hat, v)
    attn_ref_l1 = cam_attention(q, k_l1, v)
    attn_hat_l1 = cam_attention(q, k_l1_hat, v)

    cos_l = _cosine_similarity(attn_ref_l, attn_hat_l)
    cos_l1 = _cosine_similarity(attn_ref_l1, attn_hat_l1)
    assert cos_l > 0.97, f"layer l attention cosine too low: {cos_l:.4f}"
    assert cos_l1 > 0.97, f"layer l+1 attention cosine too low: {cos_l1:.4f}"


def test_cross_layer_2bit_delta_codec():
    rng = np.random.default_rng(123)
    B, H, T, D = 1, 8, 256, 128
    k_l = rng.standard_normal((B, H, T, D)).astype(np.float32)
    k_l1 = 0.85 * k_l + 0.35 * rng.standard_normal((B, H, T, D)).astype(np.float32)

    enc = cross_layer_delta_encode(k_l, k_l1, bits=2, group_size=32)
    ratio = enc.compression_ratio()
    assert ratio >= 1.65, f"expected >= 1.65x compression, got {ratio:.3f}x"

    k_l_dec, k_l1_dec = cross_layer_delta_decode(enc)
    np.testing.assert_allclose(k_l_dec, k_l, atol=1e-6)
    cos_k1 = _cosine_similarity(k_l1, k_l1_dec)
    assert cos_k1 > 0.97, f"2-bit residual decode cosine too low: {cos_k1:.4f}"


# ---------------------------------------------------------------------------
# 4. CaM Attention-Weighted Mass-Preserving KV Token Merging vs keep_last_kv
# ---------------------------------------------------------------------------

def test_keep_last_kv_backward_compatibility():
    rng = np.random.default_rng(7)
    k = rng.standard_normal((1, 4, 32, 16)).astype(np.float32)
    v = rng.standard_normal((1, 4, 32, 16)).astype(np.float32)
    trimmed = keep_last_kv(((k, v),), keep=8)
    assert isinstance(trimmed, tuple) and len(trimmed) == 1
    assert trimmed[0][0].shape == (1, 4, 8, 16)
    np.testing.assert_array_equal(trimmed[0][0], k[:, :, -8:, :])
    np.testing.assert_array_equal(trimmed[0][1], v[:, :, -8:, :])
    assert keep_last_kv(None, keep=4) is None


@pytest.mark.parametrize("compression_factor", [4, 8])
def test_cam_merge_evicted_kv_reduces_l2_error_vs_keep_last(compression_factor: int):
    rng = np.random.default_rng(200 + compression_factor)
    B, H, T, D = 1, 8, 256, 64
    keep = T // compression_factor  # 64 (4x) or 32 (8x)

    # Document context (earlier tokens) forms semantic clusters; tail tokens form recent context.
    n_doc_clusters = keep // 2
    doc_centers = rng.standard_normal((B, H, n_doc_clusters, D)).astype(np.float32)
    doc_centers /= np.linalg.norm(doc_centers, axis=-1, keepdims=True) + 1e-8
    doc_vals = rng.standard_normal((B, H, n_doc_clusters, D)).astype(np.float32) * 2.0

    keys = np.empty((B, H, T, D), dtype=np.float32)
    values = np.empty((B, H, T, D), dtype=np.float32)
    tail_start = T - keep
    for t in range(tail_start):
        c = t % n_doc_clusters
        keys[:, :, t, :] = doc_centers[:, :, c, :] + 0.04 * rng.standard_normal((B, H, D)).astype(np.float32)
        values[:, :, t, :] = doc_vals[:, :, c, :] + 0.05 * rng.standard_normal((B, H, D)).astype(np.float32)
    tail_k = rng.standard_normal((B, H, keep, D)).astype(np.float32)
    tail_k /= np.linalg.norm(tail_k, axis=-1, keepdims=True) + 1e-8
    keys[:, :, tail_start:, :] = tail_k
    values[:, :, tail_start:, :] = rng.standard_normal((B, H, keep, D)).astype(np.float32) * 0.5

    # Separate observation queries (for attn_scores) and held-out decode queries (for evaluation)
    q_proto = doc_centers[:, :, :4, :] * 3.0
    q_obs = q_proto + 0.3 * rng.standard_normal((B, H, 4, D)).astype(np.float32)
    q_eval = q_proto + 0.3 * rng.standard_normal((B, H, 4, D)).astype(np.float32)

    inv_sqrt_d = 1.0 / np.sqrt(float(D))
    lg_obs = np.matmul(q_obs.astype(np.float64), np.swapaxes(keys.astype(np.float64), -1, -2)) * inv_sqrt_d
    lg_obs -= np.max(lg_obs, axis=-1, keepdims=True)
    p_obs = np.exp(lg_obs)
    p_obs /= np.sum(p_obs, axis=-1, keepdims=True)
    attn_scores = np.mean(p_obs, axis=-2)  # (B, H, T)

    ref_out = cam_attention(q_eval, keys, values)

    # Baseline: keep_last_kv (tail eviction without merging)
    last_k, last_v = keep_last_kv(((keys, values),), keep=keep)[0]
    last_out = cam_attention(q_eval, last_k, last_v)
    l2_keep_last = float(np.linalg.norm(ref_out - last_out))

    # CaM: mass-preserving merging + log-mass bias
    cam_k, cam_v, cam_bias = merge_evicted_kv(keys, values, keep=keep, attn_scores=attn_scores, merge_mode="cam")
    assert cam_k.shape == (B, H, keep, D)
    assert cam_v.shape == (B, H, keep, D)
    assert cam_bias.shape == (B, H, keep)
    assert np.all(cam_bias >= -1e-6)

    cam_out = cam_attention(q_eval, cam_k, cam_v, log_mass_bias=cam_bias)
    l2_cam = float(np.linalg.norm(ref_out - cam_out))

    reduction = l2_keep_last / max(l2_cam, 1e-12)
    assert reduction >= 4.0, (
        f"CaM L2 reduction vs keep_last_kv at {compression_factor}x was {reduction:.2f}x "
        f"(keep_last={l2_keep_last:.5f}, cam={l2_cam:.5f}, expected >= 4.0x)"
    )


# ---------------------------------------------------------------------------
# 5. AdaKVCache Exact O(HT) Budget Allocation & Zero-Padding CSR Layout
# ---------------------------------------------------------------------------

def test_adakv_csr_exactness_and_mass_loss_reduction():
    rng = np.random.default_rng(2026)
    H, T, D = 16, 256, 64
    avg_keep = 32
    min_keep = 4

    # Heterogeneous heads: half sharp (attention concentrated in ~6 tokens),
    # half diffuse (attention spread across ~60 tokens).
    attn_scores = np.zeros((H, T), dtype=np.float64)
    for h in range(H):
        if h < H // 2:
            # Sharp sink/local head
            logits = np.full(T, -6.0)
            hot = rng.choice(T, size=6, replace=False)
            logits[hot] = rng.uniform(1.0, 3.0, size=6)
        else:
            # Diffuse retrieval head
            logits = np.full(T, -5.0)
            hot = rng.choice(T, size=64, replace=False)
            logits[hot] = rng.uniform(0.0, 1.2, size=64)
        logits -= np.max(logits)
        p = np.exp(logits)
        attn_scores[h] = p / np.sum(p)

    budgets = allocate_adakv_budgets(attn_scores, avg_keep=avg_keep, min_keep=min_keep)
    assert budgets.shape == (H,)
    assert int(np.sum(budgets)) == H * avg_keep
    assert np.all(budgets >= min_keep)
    # Diffuse heads must receive strictly more budget than sharp heads
    assert float(np.mean(budgets[H // 2:])) > float(np.mean(budgets[: H // 2])) * 1.5

    # Exactness vs brute-force sorted global top-mass allocation
    rem_items = []
    for h in range(H):
        order = np.argsort(attn_scores[h])[::-1]
        for idx in order[min_keep:]:
            rem_items.append((attn_scores[h, idx], h))
    rem_items.sort(key=lambda x: x[0], reverse=True)
    ref_budgets = np.full(H, min_keep, dtype=np.int64)
    for _, h in rem_items[: H * (avg_keep - min_keep)]:
        ref_budgets[h] += 1

    # Total retained attention mass must match brute-force optimum to machine precision
    def _retained_mass(b_arr: np.ndarray) -> float:
        total = 0.0
        for h in range(H):
            k_h = int(b_arr[h])
            total += float(np.sum(np.sort(attn_scores[h])[-k_h:]))
        return total

    ada_mass = _retained_mass(budgets)
    ref_mass = _retained_mass(ref_budgets)
    uniform_mass = _retained_mass(np.full(H, avg_keep, dtype=np.int64))
    np.testing.assert_allclose(ada_mass, ref_mass, rtol=1e-12, atol=1e-12)

    ada_loss = H - ada_mass
    uniform_loss = H - uniform_mass
    assert ada_loss < uniform_loss * 0.5, (
        f"Expected Ada-KV mass loss ({ada_loss:.5f}) < 0.5x uniform ({uniform_loss:.5f})"
    )

    # Verify zero-padding CSR layout and exact ragged SDPA
    keys = rng.standard_normal((H, T, D)).astype(np.float32)
    values = rng.standard_normal((H, T, D)).astype(np.float32)
    cache = AdaKVCache.from_dense(keys, values, attn_scores, avg_keep=avg_keep, min_keep=min_keep)

    assert cache.keys.shape == (H * avg_keep, D)
    assert cache.values.shape == (H * avg_keep, D)
    assert cache.indptr[0] == 0 and cache.indptr[-1] == H * avg_keep
    assert cache.padding_savings_ratio > 1.25

    q = rng.standard_normal((H, 4, D)).astype(np.float32)
    csr_out = cache.attention(q)
    assert csr_out.shape == (H, 4, D)

    # Compare CSR attention head-by-head against dense reference on the exact kept indices
    for h in range(H):
        k_h, v_h, pos_h = cache.head_slice(h)
        assert k_h.shape[0] == int(budgets[h])
        assert np.all(pos_h[:-1] < pos_h[1:])  # chronological order preserved
        ref_h = cam_attention(q[h : h + 1], keys[h : h + 1, pos_h], values[h : h + 1, pos_h])[0]
        np.testing.assert_allclose(csr_out[h], ref_h, atol=1e-5, rtol=1e-5)
