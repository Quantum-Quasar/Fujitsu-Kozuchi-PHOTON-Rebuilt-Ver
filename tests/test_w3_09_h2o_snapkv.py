import subprocess
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

CPP_HARNESS = r"""
#include <algorithm>
#include <cassert>
#include <chrono>
#include <iostream>
#include <vector>
#include "photon_h2o_snapkv.h"

using namespace photon::h2o_snapkv;

int main() {
    const int32_t L = 4096;
    std::vector<float> scores(L, 0.001f);
    // Inject a concentrated semantic needle at positions [1000..1004]
    scores[1002] = 10.0f;

    auto kept = select_snapkv_h2o_indices(scores.data(), L, 4, 32, 64, 5);
    assert(static_cast<int32_t>(kept.size()) == 4 + 32 + 64);
    assert(std::is_sorted(kept.begin(), kept.end()));
    // Verify the ENTIRE 5-token needle cluster [1000..1004] is preserved by 1D pooling!
    for (int32_t p = 1000; p <= 1004; ++p) {
        assert(std::binary_search(kept.begin(), kept.end(), p));
    }

    auto t0 = std::chrono::steady_clock::now();
    volatile size_t sink = 0;
    for (int it = 0; it < 1000; ++it) {
        auto k = select_snapkv_h2o_indices(scores.data(), L, 4, 256, 64, 5);
        sink += k.size();
    }
    auto t1 = std::chrono::steady_clock::now();
    double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / 1000.0;
    std::cout << "SNAPKV_CLUSTER_PRESERVED=1 L=4096 US_PER_EVICT=" << us
              << " SINK=" << (sink & 0) << "\n";
    return 0;
}
"""


def test_h2o_snapkv_cluster_preservation():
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
        assert "SNAPKV_CLUSTER_PRESERVED=1" in run.stdout
        print(run.stdout.strip())
