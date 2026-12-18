import subprocess
import tempfile
from pathlib import Path

import numpy as np
from photon_adapter.vamana_pkm import product_key_exact_topk

REPO_ROOT = Path(__file__).resolve().parents[1]

CPP_HARNESS = r"""
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <iostream>
#include <random>
#include <unordered_set>
#include <vector>
#include "photon_vamana_pkm.h"

using namespace photon::vamana_pkm;

int main() {
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // 1. Product-Key Memory: 100% exact top-10 over K = 128*128 = 16,384 keys + speedup
    {
        const int C = 128, D2 = 32, K = C * C, TOPK = 10;
        std::vector<float> K1(C * D2), K2(C * D2), q(2 * D2);
        for (auto& v : K1) v = nd(rng);
        for (auto& v : K2) v = nd(rng);
        for (auto& v : q)  v = nd(rng);

        ProductKeyIndex pkm(C, D2);
        pkm.set_subkeys(K1, K2);

        // Brute-force exact reference over all 16,384 Cartesian keys
        auto bf_t0 = std::chrono::steady_clock::now();
        std::vector<std::pair<float, int32_t>> bf(K);
        for (int i = 0; i < C; ++i) {
            float s1 = dot_f32(q.data(), K1.data() + i * D2, D2);
            for (int j = 0; j < C; ++j) {
                float s2 = dot_f32(q.data() + D2, K2.data() + j * D2, D2);
                bf[i * C + j] = {s1 + s2, i * C + j};
            }
        }
        std::partial_sort(bf.begin(), bf.begin() + TOPK, bf.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        bf.resize(TOPK);
        auto bf_t1 = std::chrono::steady_clock::now();

        // PKM O(sqrt(K)) search benchmark (1000 queries)
        auto pk_t0 = std::chrono::steady_clock::now();
        std::vector<std::pair<float, int32_t>> got;
        for (int it = 0; it < 1000; ++it) {
            got = pkm.search_exact_topk(q.data(), TOPK);
        }
        auto pk_t1 = std::chrono::steady_clock::now();

        for (int i = 0; i < TOPK; ++i) {
            assert(got[i].second == bf[i].second);
            assert(std::abs(got[i].first - bf[i].first) < 1e-4f);
        }
        double bf_us = std::chrono::duration<double, std::micro>(bf_t1 - bf_t0).count();
        double pk_us = std::chrono::duration<double, std::micro>(pk_t1 - pk_t0).count() / 1000.0;
        std::cout << "PKM_EXACT=1 PKM_US=" << pk_us << " BF_US=" << bf_us
                  << " PKM_SPEEDUP=" << (bf_us / std::max(pk_us, 1e-6));
    }

    // 2. DiskANN Vamana alpha-RNG graph recall@10 on N=2048, D=32
    {
        const int N = 2048, D = 32, TOPK = 10, NQ = 50;
        std::vector<float> data(N * D);
        for (auto& v : data) v = nd(rng);

        VamanaIndex idx(D, 24, 48, 1.2f);
        idx.build(data.data(), N, 7);

        double total_recall = 0.0;
        double vam_us = 0.0, bf_us = 0.0;
        std::vector<float> q(D);
        for (int qi = 0; qi < NQ; ++qi) {
            for (auto& v : q) v = nd(rng);

            auto t0 = std::chrono::steady_clock::now();
            std::vector<std::pair<float, int>> bf(N);
            for (int i = 0; i < N; ++i) {
                bf[i] = {l2_sq_f32(q.data(), data.data() + i * D, D), i};
            }
            std::partial_sort(bf.begin(), bf.begin() + TOPK, bf.end());
            auto t1 = std::chrono::steady_clock::now();
            auto [res, vis] = idx.greedy_search(q.data(), TOPK, 64);
            (void)vis;
            auto t2 = std::chrono::steady_clock::now();

            bf_us += std::chrono::duration<double, std::micro>(t1 - t0).count();
            vam_us += std::chrono::duration<double, std::micro>(t2 - t1).count();

            std::unordered_set<int> gt;
            for (int i = 0; i < TOPK; ++i) gt.insert(bf[i].second);
            int hits = 0;
            for (const auto& [dist, id] : res) {
                (void)dist;
                if (gt.count(id)) ++hits;
            }
            total_recall += static_cast<double>(hits) / TOPK;
        }
        double recall10 = total_recall / NQ;
        assert(recall10 >= 0.90);
        std::cout << " VAMANA_RECALL10=" << recall10
                  << " VAMANA_US=" << (vam_us / NQ)
                  << " BF_N2048_US=" << (bf_us / NQ) << "\n";
    }
    return 0;
}
"""


def test_pkm_numpy_exact_equivalence():
    rng = np.random.default_rng(123)
    C, d2, k = 32, 16, 8
    K1 = rng.normal(size=(C, d2))
    K2 = rng.normal(size=(C, d2))
    q = rng.normal(size=(2 * d2,))

    scores, ids = product_key_exact_topk(q, K1, K2, k=k)
    # Brute-force Cartesian reference
    all_scores = (K1 @ q[:d2])[:, None] + (K2 @ q[d2:])[None, :]
    flat = all_scores.ravel()
    gt_ids = np.argsort(flat)[::-1][:k]
    np.testing.assert_array_equal(ids, gt_ids)
    np.testing.assert_allclose(scores, flat[gt_ids], atol=1e-12)


def test_vamana_and_pkm_cpp_benchmark():
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "test_vp.cpp"
        exe = Path(tmp) / "test_vp"
        src.write_text(CPP_HARNESS)
        cmd = [
            "g++", "-std=c++17", "-O3", "-march=native", "-Wall", "-Wextra",
            f"-I{REPO_ROOT / 'src'}", str(src), "-o", str(exe),
        ]
        subprocess.run(cmd, capture_output=True, text=True, check=True)
        run = subprocess.run([str(exe)], capture_output=True, text=True, check=True)
        assert "PKM_EXACT=1" in run.stdout
        assert "VAMANA_RECALL10=" in run.stdout
        print(run.stdout.strip())
