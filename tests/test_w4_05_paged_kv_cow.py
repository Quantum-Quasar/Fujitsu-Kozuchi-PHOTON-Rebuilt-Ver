import subprocess
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

CPP_HARNESS = r"""
#include <cassert>
#include <iostream>
#include <vector>
#include "photon_paged_kv_cow.h"

using namespace photon::paged_kv;

int main() {
    PagedKvManager mgr(64, 4, 8); // 64 blocks, 4 tokens/block, dim=8
    int s1 = mgr.create_sequence();
    std::vector<float> v(8, 0.0f);

    // Append 6 tokens -> uses 2 physical blocks (block 0 full, block 1 has 2/4 slots)
    for (int t = 0; t < 6; ++t) {
        std::fill(v.begin(), v.end(), static_cast<float>(t + 1));
        mgr.append_token(s1, v.data());
    }
    assert(mgr.num_used_blocks() == 2);

    // Zero-copy fork into s2: still ONLY 2 physical blocks used!
    int s2 = mgr.fork_sequence(s1);
    assert(mgr.num_used_blocks() == 2);
    assert(mgr.cow_copies() == 0);

    // Append divergent token 6 to s2 -> triggers lazy CoW on block 1 only (block 0 stays shared!)
    std::fill(v.begin(), v.end(), 99.0f);
    mgr.append_token(s2, v.data());
    assert(mgr.num_used_blocks() == 3);
    assert(mgr.cow_copies() == 1);

    // Append different token 6 to s1 -> s1 now exclusively owns its block 1 (no extra CoW)
    std::fill(v.begin(), v.end(), 77.0f);
    mgr.append_token(s1, v.data());
    assert(mgr.num_used_blocks() == 3);
    assert(mgr.get_token_kv(s1, 6)[0] == 77.0f);
    assert(mgr.get_token_kv(s2, 6)[0] == 99.0f);
    assert(mgr.get_token_kv(s1, 0)[0] == 1.0f);
    assert(mgr.get_token_kv(s2, 0)[0] == 1.0f);

    // Free both sequences -> zero leaked physical blocks!
    mgr.free_sequence(s1);
    mgr.free_sequence(s2);
    assert(mgr.num_used_blocks() == 0);
    assert(mgr.num_free_blocks() == 64);

    std::cout << "PAGED_KV_COW_EXACT=1 ZERO_LEAKS=1 COW_COPIES=" << mgr.cow_copies() << "\n";
    return 0;
}
"""


def test_paged_kv_cow_and_zero_leaks():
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
        assert "PAGED_KV_COW_EXACT=1" in run.stdout
        print(run.stdout.strip())
