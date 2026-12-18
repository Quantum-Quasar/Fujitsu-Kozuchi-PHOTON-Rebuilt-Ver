"""Wave 1 Subagent 09: RaBitQ (SIGMOD 2024/2025) & ScaNN Anisotropic PQ (ICML 2020) tests."""

import json
from pathlib import Path
import subprocess

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"

HARNESS_CPP = r"""
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <unordered_set>
#include <vector>

#include "photon_rabitq_scann.h"

using namespace photon_recall;

static std::vector<float> make_random_vectors(size_t n, size_t d, uint64_t seed, bool unit_norm) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> data(n * d);
    for (size_t i = 0; i < n; ++i) {
        float * row = data.data() + i * d;
        float n2 = 0.0f;
        for (size_t j = 0; j < d; ++j) {
            row[j] = dist(rng);
            n2 += row[j] * row[j];
        }
        if (unit_norm && n2 > 1e-12f) {
            const float inv = 1.0f / std::sqrt(n2);
            for (size_t j = 0; j < d; ++j) {
                row[j] *= inv;
            }
        }
    }
    return data;
}

static std::vector<uint32_t> exact_topk(const float * data, size_t n, size_t d, const float * q, size_t k) {
    std::vector<std::pair<float, uint32_t>> scores(n);
    for (size_t i = 0; i < n; ++i) {
        scores[i] = {dot_f32(data + i * d, q, d), static_cast<uint32_t>(i)};
    }
    std::nth_element(scores.begin(), scores.begin() + static_cast<std::ptrdiff_t>(k), scores.end(),
                     [](const auto & a, const auto & b) { return a.first > b.first; });
    std::sort(scores.begin(), scores.begin() + static_cast<std::ptrdiff_t>(k),
              [](const auto & a, const auto & b) { return a.first > b.first; });
    std::vector<uint32_t> out(k);
    for (size_t i = 0; i < k; ++i) {
        out[i] = scores[i].second;
    }
    return out;
}

int main() {
    // -----------------------------------------------------------------------
    // 1. RaBitQ Unbiasedness & Theoretical Error Bound (D = 256)
    // -----------------------------------------------------------------------
    constexpr size_t D = 256;
    constexpr size_t N_BIAS = 4096;
    auto bias_data = make_random_vectors(N_BIAS, D, 101, true);
    auto bias_queries = make_random_vectors(16, D, 202, true);

    RaBitQRecallIndex bias_idx;
    bias_idx.init(D, 0xCAFEBABE1234ULL, false);
    bias_idx.build(bias_data.data(), N_BIAS);

    double sum_err = 0.0;
    double sum_abs_err = 0.0;
    size_t total_pairs = 0;
    size_t within_t2 = 0;
    size_t within_t3 = 0;
    double mean_bound_t2 = 0.0;

    for (size_t qi = 0; qi < 16; ++qi) {
        const float * q = bias_queries.data() + qi * D;
        const auto qs = bias_idx.prepare_query(q);
        for (size_t i = 0; i < N_BIAS; ++i) {
            const float exact = dot_f32(bias_data.data() + i * D, q, D);
            const auto est2 = bias_idx.estimate_single(i, qs, 2.0f);
            const auto est3 = bias_idx.estimate_single(i, qs, 3.0f);
            const double err = static_cast<double>(est2.score) - static_cast<double>(exact);
            const double aerr = std::abs(err);
            sum_err += err;
            sum_abs_err += aerr;
            mean_bound_t2 += static_cast<double>(est2.error_bound);
            if (aerr <= static_cast<double>(est2.error_bound)) ++within_t2;
            if (aerr <= static_cast<double>(est3.error_bound)) ++within_t3;
            ++total_pairs;
        }
    }
    const double mean_bias = sum_err / static_cast<double>(total_pairs);
    const double mean_abs_err = sum_abs_err / static_cast<double>(total_pairs);
    const double cov_t2 = static_cast<double>(within_t2) / static_cast<double>(total_pairs);
    const double cov_t3 = static_cast<double>(within_t3) / static_cast<double>(total_pairs);
    mean_bound_t2 /= static_cast<double>(total_pairs);

    // -----------------------------------------------------------------------
    // 2. RaBitQ Recall@10, Compression, Error-Bounded Pruning & Speedup
    //    on N = 16,384, D = 256
    // -----------------------------------------------------------------------
    constexpr size_t N_BENCH = 16384;
    constexpr size_t N_QUERIES = 64;
    constexpr size_t TOP_K = 10;
    constexpr size_t RERANK_K = 128;

    // Generate realistic clustered embeddings + queries near cluster centers
    std::mt19937_64 rng(4242);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    constexpr size_t N_CLUSTERS = 256;
    auto centers = make_random_vectors(N_CLUSTERS, D, 777, true);
    std::vector<float> db(N_BENCH * D);
    for (size_t i = 0; i < N_BENCH; ++i) {
        const float * c = centers.data() + (i % N_CLUSTERS) * D;
        float * row = db.data() + i * D;
        float n2 = 0.0f;
        for (size_t j = 0; j < D; ++j) {
            row[j] = c[j] + (0.45f / std::sqrt(static_cast<float>(D))) * nd(rng);
            n2 += row[j] * row[j];
        }
        const float inv = 1.0f / std::sqrt(n2);
        for (size_t j = 0; j < D; ++j) row[j] *= inv;
    }
    std::vector<float> queries(N_QUERIES * D);
    for (size_t qi = 0; qi < N_QUERIES; ++qi) {
        const float * c = centers.data() + (qi % N_CLUSTERS) * D;
        float * q = queries.data() + qi * D;
        float n2 = 0.0f;
        for (size_t j = 0; j < D; ++j) {
            q[j] = c[j] + (0.35f / std::sqrt(static_cast<float>(D))) * nd(rng);
            n2 += q[j] * q[j];
        }
        const float inv = 1.0f / std::sqrt(n2);
        for (size_t j = 0; j < D; ++j) q[j] *= inv;
    }

    RaBitQRecallIndex idx;
    idx.init(D, 0x1337BEEFULL, false);
    idx.build(db.data(), N_BENCH);

    const double compression_ratio = idx.compression_ratio();
    const size_t index_bytes = idx.memory_bytes();

    // Recall@10 with small rerank budget & error-bounded pruning
    size_t hits_rerank = 0;
    size_t hits_bounded = 0;
    size_t total_pruned = 0;
    size_t total_reranked = 0;

    for (size_t qi = 0; qi < N_QUERIES; ++qi) {
        const float * q = queries.data() + qi * D;
        const auto gt = exact_topk(db.data(), N_BENCH, D, q, TOP_K);
        std::unordered_set<uint32_t> gt_set(gt.begin(), gt.end());

        const auto res = idx.search_with_rerank(q, TOP_K, RERANK_K, db.data());
        for (const auto & r : res) {
            if (gt_set.count(r.id)) ++hits_rerank;
        }

        const auto bres = idx.search_error_bounded(q, TOP_K, db.data(), 2.5f);
        for (const auto & r : bres.results) {
            if (gt_set.count(r.id)) ++hits_bounded;
        }
        total_pruned += bres.pruned;
        total_reranked += bres.reranked;
    }
    const double recall_at_10 = static_cast<double>(hits_rerank) / static_cast<double>(N_QUERIES * TOP_K);
    const double bounded_recall_at_10 = static_cast<double>(hits_bounded) / static_cast<double>(N_QUERIES * TOP_K);
    const double prune_ratio = static_cast<double>(total_pruned) / static_cast<double>(N_QUERIES * N_BENCH);

    // Scan benchmark: RaBitQ 4-bit asymmetric scan vs FP32 linear scan
    std::vector<float> fp32_scores(N_BENCH);
    std::vector<float> rabitq_scores(N_BENCH);
    std::vector<RaBitQRecallIndex::QueryState> qstates;
    qstates.reserve(N_QUERIES);
    for (size_t qi = 0; qi < N_QUERIES; ++qi) {
        qstates.push_back(idx.prepare_query(queries.data() + qi * D));
    }

    // Warmup
    volatile float sink = 0.0f;
    for (size_t qi = 0; qi < 4; ++qi) {
        const float * q = queries.data() + qi * D;
        for (size_t i = 0; i < N_BENCH; ++i) {
            fp32_scores[i] = dot_f32(db.data() + i * D, q, D);
        }
        idx.scan_all_4bit(qstates[qi], rabitq_scores.data());
        sink += fp32_scores[0] + rabitq_scores[0];
    }

    using Clock = std::chrono::steady_clock;
    constexpr int REPS = 5;

    auto t0 = Clock::now();
    for (int rep = 0; rep < REPS; ++rep) {
        for (size_t qi = 0; qi < N_QUERIES; ++qi) {
            const float * q = queries.data() + qi * D;
            for (size_t i = 0; i < N_BENCH; ++i) {
                fp32_scores[i] = dot_f32(db.data() + i * D, q, D);
            }
            sink += fp32_scores[qi];
        }
    }
    auto t1 = Clock::now();
    const double fp32_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    auto t2 = Clock::now();
    for (int rep = 0; rep < REPS; ++rep) {
        for (size_t qi = 0; qi < N_QUERIES; ++qi) {
            idx.scan_all_4bit(qstates[qi], rabitq_scores.data());
            sink += rabitq_scores[qi];
        }
    }
    auto t3 = Clock::now();
    const double rabitq_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
    const double scan_speedup = fp32_ms / std::max(rabitq_ms, 1e-9);

    // Streaming add() + non-power-of-2 dimension check (D = 192 -> padded 256)
    RaBitQRecallIndex stream_idx;
    stream_idx.init(192, 0x9999ULL, false);
    auto stream_vecs = make_random_vectors(128, 192, 555, true);
    for (size_t i = 0; i < 128; ++i) {
        stream_idx.add(stream_vecs.data() + i * 192);
    }
    const auto stream_top = stream_idx.search_approx(stream_vecs.data() + 7 * 192, 1);
    const bool streaming_ok = (stream_idx.size() == 128 && !stream_top.empty() && stream_top[0].id == 7);

    // -----------------------------------------------------------------------
    // 3. ScaNN Anisotropic PQ vs Isotropic PQ at identical bit budget
    // -----------------------------------------------------------------------
    const float eta_fig3 = ScaNNAnisotropicPQ::compute_eta(1.0f, 0.2f, 100);
    const float eta_iso = ScaNNAnisotropicPQ::compute_eta(1.0f, 0.0f, 100);

    constexpr size_t N_PQ = 2048;
    constexpr size_t D_PQ = 64;
    constexpr size_t M_PQ = 8;
    constexpr size_t K_PQ = 16;  // 4-bit per subspace -> 32 bits/vec
    constexpr size_t N_PQ_Q = 100;

    // Realistic MIPS dataset (Guo et al. ICML 2020): clustered embeddings with
    // varying vector norms (0.4 to 2.2) so top-k MIPS depends critically on
    // preserving parallel magnitude rather than isotropic L2 shrinkage.
    std::mt19937_64 pq_rng(9001);
    std::normal_distribution<float> pq_nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> pq_norm_dist(0.4f, 2.2f);
    constexpr size_t PQ_CLUSTERS = 32;
    auto pq_centers = make_random_vectors(PQ_CLUSTERS, D_PQ, 31415, true);
    std::vector<float> pq_db(N_PQ * D_PQ);
    for (size_t i = 0; i < N_PQ; ++i) {
        const float * c = pq_centers.data() + (i % PQ_CLUSTERS) * D_PQ;
        float * row = pq_db.data() + i * D_PQ;
        float n2 = 0.0f;
        for (size_t j = 0; j < D_PQ; ++j) {
            row[j] = c[j] + (0.55f / std::sqrt(static_cast<float>(D_PQ))) * pq_nd(pq_rng);
            n2 += row[j] * row[j];
        }
        const float target_norm = pq_norm_dist(pq_rng);
        const float scale = target_norm / std::sqrt(n2);
        for (size_t j = 0; j < D_PQ; ++j) row[j] *= scale;
    }
    std::vector<float> pq_queries(N_PQ_Q * D_PQ);
    for (size_t qi = 0; qi < N_PQ_Q; ++qi) {
        const float * c = pq_centers.data() + (qi % PQ_CLUSTERS) * D_PQ;
        float * q = pq_queries.data() + qi * D_PQ;
        float n2 = 0.0f;
        for (size_t j = 0; j < D_PQ; ++j) {
            q[j] = c[j] + (0.35f / std::sqrt(static_cast<float>(D_PQ))) * pq_nd(pq_rng);
            n2 += q[j] * q[j];
        }
        const float inv = 1.0f / std::sqrt(n2);
        for (size_t j = 0; j < D_PQ; ++j) q[j] *= inv;
    }

    ScaNNAnisotropicPQ::Config iso_cfg;
    iso_cfg.dim = D_PQ;
    iso_cfg.num_subspaces = M_PQ;
    iso_cfg.num_centroids = K_PQ;
    iso_cfg.anisotropic_threshold = 0.0f;  // isotropic L2 PQ
    iso_cfg.max_iters = 15;
    iso_cfg.seed = 2020;

    ScaNNAnisotropicPQ::Config aniso_cfg = iso_cfg;
    aniso_cfg.anisotropic_threshold = 0.5f;  // ScaNN anisotropic PQ

    ScaNNAnisotropicPQ iso_pq;
    iso_pq.train_and_encode(iso_cfg, pq_db.data(), N_PQ);

    ScaNNAnisotropicPQ aniso_pq;
    aniso_pq.train_and_encode(aniso_cfg, pq_db.data(), N_PQ);

    size_t iso_hits = 0;
    size_t aniso_hits = 0;
    for (size_t qi = 0; qi < N_PQ_Q; ++qi) {
        const float * q = pq_queries.data() + qi * D_PQ;
        const auto gt = exact_topk(pq_db.data(), N_PQ, D_PQ, q, TOP_K);
        std::unordered_set<uint32_t> gt_set(gt.begin(), gt.end());

        const auto iso_res = iso_pq.search(q, TOP_K);
        for (const auto & r : iso_res) {
            if (gt_set.count(r.id)) ++iso_hits;
        }
        const auto aniso_res = aniso_pq.search(q, TOP_K);
        for (const auto & r : aniso_res) {
            if (gt_set.count(r.id)) ++aniso_hits;
        }
    }
    const double iso_recall = static_cast<double>(iso_hits) / static_cast<double>(N_PQ_Q * TOP_K);
    const double aniso_recall = static_cast<double>(aniso_hits) / static_cast<double>(N_PQ_Q * TOP_K);

    // Emit JSON summary
    std::cout << std::fixed << std::setprecision(6)
              << "{\n"
              << "  \"mean_bias\": " << mean_bias << ",\n"
              << "  \"mean_abs_err\": " << mean_abs_err << ",\n"
              << "  \"mean_bound_t2\": " << mean_bound_t2 << ",\n"
              << "  \"cov_t2\": " << cov_t2 << ",\n"
              << "  \"cov_t3\": " << cov_t3 << ",\n"
              << "  \"compression_ratio\": " << compression_ratio << ",\n"
              << "  \"index_bytes\": " << index_bytes << ",\n"
              << "  \"recall_at_10\": " << recall_at_10 << ",\n"
              << "  \"bounded_recall_at_10\": " << bounded_recall_at_10 << ",\n"
              << "  \"prune_ratio\": " << prune_ratio << ",\n"
              << "  \"fp32_ms\": " << fp32_ms << ",\n"
              << "  \"rabitq_ms\": " << rabitq_ms << ",\n"
              << "  \"scan_speedup\": " << scan_speedup << ",\n"
              << "  \"streaming_ok\": " << (streaming_ok ? "true" : "false") << ",\n"
              << "  \"eta_fig3\": " << eta_fig3 << ",\n"
              << "  \"eta_iso\": " << eta_iso << ",\n"
              << "  \"iso_bits\": " << iso_pq.bits_per_vector() << ",\n"
              << "  \"aniso_bits\": " << aniso_pq.bits_per_vector() << ",\n"
              << "  \"iso_recall_at_10\": " << iso_recall << ",\n"
              << "  \"aniso_recall_at_10\": " << aniso_recall << "\n"
              << "}\n";
    (void)sink;
    return 0;
}
"""


def _compile_and_run(tmp_path: Path, extra_flags: list[str]) -> dict:
    cpp_path = tmp_path / "rabitq_scann_harness.cpp"
    bin_path = tmp_path / "rabitq_scann_harness"
    cpp_path.write_text(HARNESS_CPP, encoding="utf-8")
    cmd = [
        "g++",
        "-std=c++17",
        "-O3",
        "-Wall",
        "-Wextra",
        "-Werror",
        f"-I{SRC_DIR}",
        *extra_flags,
        str(cpp_path),
        "-o",
        str(bin_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"Compile failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    run = subprocess.run([str(bin_path)], capture_output=True, text=True, check=True)
    return json.loads(run.stdout)


def test_rabitq_and_scann_native(tmp_path: Path) -> None:
    metrics = _compile_and_run(tmp_path, ["-march=native"])
    print("\n[NATIVE METRICS]", json.dumps(metrics, indent=2))

    # 1. RaBitQ unbiasedness & theoretical error bound
    assert abs(metrics["mean_bias"]) < 1e-3, f"Bias too large: {metrics['mean_bias']}"
    assert metrics["cov_t2"] >= 0.93, f"t=2 error bound coverage too low: {metrics['cov_t2']}"
    assert metrics["cov_t3"] >= 0.99, f"t=3 error bound coverage too low: {metrics['cov_t3']}"

    # 2. RaBitQ compression (~30x), recall@10 (>= 98%), error-bounded pruning, & scan speedup (> 10x)
    assert metrics["compression_ratio"] >= 28.0, f"Compression too low: {metrics['compression_ratio']}"
    assert metrics["recall_at_10"] >= 0.98, f"Recall@10 too low: {metrics['recall_at_10']}"
    assert metrics["bounded_recall_at_10"] >= 0.98, (
        f"Error-bounded recall@10 too low: {metrics['bounded_recall_at_10']}"
    )
    assert metrics["prune_ratio"] >= 0.70, f"Error-bound pruning ratio too low: {metrics['prune_ratio']}"
    assert metrics["scan_speedup"] > 10.0, f"Scan speedup <= 10x: {metrics['scan_speedup']:.2f}x"
    assert metrics["streaming_ok"] is True

    # 3. ScaNN anisotropic PQ vs isotropic PQ at identical bit budget
    assert abs(metrics["eta_fig3"] - 4.125) < 1e-3
    assert abs(metrics["eta_iso"] - 1.0) < 1e-6
    assert metrics["iso_bits"] == metrics["aniso_bits"]
    assert metrics["aniso_recall_at_10"] > metrics["iso_recall_at_10"], (
        f"Expected anisotropic PQ ({metrics['aniso_recall_at_10']}) > "
        f"isotropic PQ ({metrics['iso_recall_at_10']})"
    )


def test_rabitq_and_scann_portable_scalar(tmp_path: Path) -> None:
    metrics = _compile_and_run(tmp_path, ["-mno-avx512f", "-mno-avx2"])
    print("\n[PORTABLE SCALAR METRICS]", json.dumps(metrics, indent=2))

    assert abs(metrics["mean_bias"]) < 1e-3
    assert metrics["cov_t3"] >= 0.99
    assert metrics["compression_ratio"] >= 28.0
    assert metrics["recall_at_10"] >= 0.98
    assert metrics["streaming_ok"] is True
    assert metrics["aniso_recall_at_10"] > metrics["iso_recall_at_10"]


def test_hiergen_opt_in_hook_present() -> None:
    hiergen_src = (SRC_DIR / "hiergen_model.h").read_text(encoding="utf-8")
    assert '#include "photon_rabitq_scann.h"' in hiergen_src
    assert "photon_recall::RaBitQRecallIndex * coarse_recall_index = nullptr" in hiergen_src
    assert "coarse_recall_indexed_chunks" in hiergen_src
