import subprocess
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

CPP_HARNESS = r"""
#include <cassert>
#include <chrono>
#include <iostream>
#include <random>
#include <vector>
#include "photon_sam_pld.h"

using namespace photon::sam_pld;

int main() {
    const int L = 16384;
    std::mt19937 rng(42);
    std::uniform_int_distribution<int32_t> td(0, 4095);
    std::vector<int32_t> prompt(L);
    for (auto& x : prompt) x = td(rng);

    // Plant a specific 12-token code snippet at position 5000
    std::vector<int32_t> needle = {9001, 9002, 9003, 9004, 9005, 9006, 9007, 9008, 9009, 9010, 9011, 9012};
    for (size_t i = 0; i < needle.size(); ++i) prompt[5000 + i] = needle[i];

    SuffixAutomatonDrafter sam;
    sam.seed(prompt);
    assert(sam.num_states() <= static_cast<size_t>(2 * L));

    std::vector<int32_t> query = {123, 456, 9001, 9002, 9003, 9004};
    auto draft = sam.draft_from_suffix(query, 6, 2);
    std::vector<int32_t> expected = {9005, 9006, 9007, 9008, 9009, 9010};
    assert(draft == expected);

    // Benchmark 10,000 O(1) SAM lookups vs linear O(L) prompt scan on L=16,384
    auto t0 = std::chrono::steady_clock::now();
    volatile int sink = 0;
    for (int it = 0; it < 10000; ++it) {
        auto d = sam.draft_from_suffix(query, 6, 2);
        sink += d.empty() ? 0 : d[0];
    }
    auto t1 = std::chrono::steady_clock::now();

    auto s0 = std::chrono::steady_clock::now();
    for (int it = 0; it < 1000; ++it) {
        int found = -1;
        for (int i = 0; i + 4 < L; ++i) {
            if (prompt[i] == 9001 && prompt[i+1] == 9002 && prompt[i+2] == 9003 && prompt[i+3] == 9004) {
                found = i + 4;
                break;
            }
        }
        sink += found >= 0 ? prompt[found] : 0;
    }
    auto s1 = std::chrono::steady_clock::now();

    double sam_us  = std::chrono::duration<double, std::micro>(t1 - t0).count() / 10000.0;
    double scan_us = std::chrono::duration<double, std::micro>(s1 - s0).count() / 1000.0;
    std::cout << "SAM_EXACT=1 L=16384 SAM_US=" << sam_us
              << " LINEAR_SCAN_US=" << scan_us
              << " SPEEDUP=" << (scan_us / std::max(sam_us, 1e-6))
              << " SINK=" << (sink & 0) << "\n";
    return 0;
}
"""


def test_sam_pld_exact_and_speedup():
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "t.cpp"
        exe = Path(tmp) / "t"
        src.write_text(CPP_HARNESS)
        subprocess.run(
            ["g++", "-std=c++17", "-O3", "-march=native", "-Wall", "-Wextra",
             f"-I{REPO_ROOT / 'src'}", str(src), "-o", str(exe)],
            capture_output=True, text=True, check=True,
        )
        run = subprocess.run([str(exe)], capture_output=True, text=True, check=True)
        assert "SAM_EXACT=1" in run.stdout
        print(run.stdout.strip())
