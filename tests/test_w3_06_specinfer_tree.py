import subprocess
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

CPP_HARNESS = r"""
#include <cassert>
#include <iostream>
#include <vector>
#include "photon_specinfer_tree.h"

using namespace photon::tree_attn;

int main() {
    SpecTree tree;
    tree.reset(100); // node 0: root
    int n1 = tree.add_child(0, 10);
    int n2 = tree.add_child(0, 20);
    int n3 = tree.add_child(n1, 11);
    int n4 = tree.add_child(n2, 21);
    int n5 = tree.add_child(n4, 22);

    // Verify exact 64-bit ancestor bitmask properties
    assert(tree.attends(n5, 0) && tree.attends(n5, n2) && tree.attends(n5, n4) && tree.attends(n5, n5));
    assert(!tree.attends(n5, n1) && !tree.attends(n5, n3));
    assert(tree.depths[n5] == 3);

    // Target predicts: 0->20 (n2), n2->21 (n4), n4->22 (n5), n5->99 (bonus)
    std::vector<int32_t> argmax(tree.num_nodes, 0);
    argmax[0]  = 20;
    argmax[n2] = 21;
    argmax[n4] = 22;
    argmax[n5] = 99;

    auto res = tree.verify_greedy(argmax);
    std::vector<int32_t> exp_nodes = {0, n2, n4, n5};
    std::vector<int32_t> exp_toks  = {20, 21, 22, 99};
    assert(res.accepted_node_indices == exp_nodes);
    assert(res.accepted_tokens == exp_toks);

    // Verify zero-overwrite in-place KV compaction
    const int base_pos = 10, dim = 4;
    std::vector<float> kv(32 * dim, -1.0f);
    for (int i = 0; i < tree.num_nodes; ++i) {
        for (int d = 0; d < dim; ++d) {
            kv[(base_pos + i) * dim + d] = static_cast<float>(i * 10 + d);
        }
    }
    compact_accepted_tree_kv(kv.data(), base_pos, dim, res.accepted_node_indices);
    for (size_t k = 0; k < exp_nodes.size(); ++k) {
        for (int d = 0; d < dim; ++d) {
            float got = kv[(base_pos + k) * dim + d];
            float exp = static_cast<float>(exp_nodes[k] * 10 + d);
            assert(got == exp);
        }
    }
    std::cout << "TREE_BITMASK_EXACT=1 ACCEPTED_LEN=" << res.accepted_tokens.size()
              << " KV_COMPACT_EXACT=1\n";
    return 0;
}
"""


def test_specinfer_tree_bitmask_and_kv_compaction():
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
        assert "TREE_BITMASK_EXACT=1" in run.stdout
        print(run.stdout.strip())
