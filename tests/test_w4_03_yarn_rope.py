import subprocess
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

CPP_HARNESS = r"""
#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>
#include "photon_yarn_rope.h"

using namespace photon::yarn_rope;

int main() {
    YarnParams p;
    p.head_dim = 128;
    p.scale_factor = 4.0f;
    p.orig_max_pos = 4096;
    auto sch = build_yarn_schedule(p);

    // 1. Verify high-freq dim 0 is preserved unscaled (extrapolation), low-freq dim 63 is scaled by 1/4
    float f0_base = 1.0f;
    float f63_base = std::pow(10000.0f, -2.0f * 63.0f / 128.0f);
    assert(std::abs(sch.inv_freq[0] - f0_base) < 1e-6f);
    assert(std::abs(sch.inv_freq[63] - f63_base / 4.0f) < 1e-7f);
    assert(std::abs(sch.mscale - (0.1f * std::log(4.0f) + 1.0f)) < 1e-6f);

    // 2. Verify exact relative-position invariance <R(p1)q, R(p2)k> == <R(0)q, R(p2-p1)k>
    std::vector<float> q1(128), k1(128), q2(128), k2(128);
    for (int i = 0; i < 128; ++i) {
        q1[i] = q2[i] = std::sin(0.13f * i + 0.5f);
        k1[i] = k2[i] = std::cos(0.17f * i - 0.3f);
    }
    apply_yarn_rope_inplace(q1.data(), 1000, sch, true);
    apply_yarn_rope_inplace(k1.data(), 1357, sch, true);
    apply_yarn_rope_inplace(q2.data(), 0, sch, true);
    apply_yarn_rope_inplace(k2.data(), 357, sch, true);

    double dot1 = 0.0, dot2 = 0.0;
    for (int i = 0; i < 128; ++i) {
        dot1 += static_cast<double>(q1[i]) * k1[i];
        dot2 += static_cast<double>(q2[i]) * k2[i];
    }
    double rel_err = std::abs(dot1 - dot2);
    assert(rel_err < 1e-4);
    std::cout << "YARN_MSCALE=" << sch.mscale << " REL_POS_INV_ERR=" << rel_err << "\n";
    return 0;
}
"""


def test_yarn_rope_schedule_and_relative_invariance():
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
        assert "YARN_MSCALE=" in run.stdout
        print(run.stdout.strip())
