"""Tests & real-codebase audit for W2-02 formal algebraic verifier & redundancy detector."""
from __future__ import annotations

from fractions import Fraction
import math
from pathlib import Path
import shutil
import subprocess
import tempfile

import pytest

from photon_adapter.formal_verify import (
    EGraph,
    Expr,
    FP32_UNIT_ROUNDOFF,
    Interval,
    TensorGraph,
    TensorGraphOptimizer,
    audit_photon_graphs,
    build_photon_chunk_project_graph,
    build_photon_condition_graph,
    build_photon_encoder_idempotent_graph,
    build_photon_losses_graph,
    build_photon_rope_rmsnorm_graph,
    default_tensor_algebra_rules,
    export_lean4_proof_bundle,
    higham_gamma,
    optimal_matrix_chain_order,
    verify_online_softmax,
    verify_quantization_bounds,
    verify_rmsnorm_scale_folding,
    verify_rope_inverse_shift,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# 1. Interval Arithmetic Soundness
# ---------------------------------------------------------------------------

def test_interval_exact_arithmetic_and_containment():
    a = Interval(Fraction(1, 3), Fraction(1, 2))
    b = Interval(Fraction(-2, 5), Fraction(3, 7))
    s = a + b
    assert s.lo == Fraction(1, 3) + Fraction(-2, 5)
    assert s.hi == Fraction(1, 2) + Fraction(3, 7)

    p = a * b
    assert p.contains(Fraction(1, 3) * Fraction(-2, 5))
    assert p.contains(Fraction(1, 2) * Fraction(3, 7))
    assert p.contains(0)

    # sqrt soundness: lo^2 <= x <= hi^2
    sq2 = Interval.point(2).sqrt()
    assert sq2.lo * sq2.lo <= 2 <= sq2.hi * sq2.hi
    assert sq2.width() < Fraction(1, 10**14)

    # exp / log roundtrip containment
    e1 = Interval.point(1).exp()
    assert e1.contains(math.e)
    le1 = e1.log()
    assert le1.contains(1)

    # cos^2 + sin^2 contains 1 for arbitrary angle
    theta = Interval.point(1.234567)
    unit = theta.cos_point().sqr() + theta.sin_point().sqr()
    assert unit.contains(1)

    # fp32_round contains exact float32 rounding of 1/3
    import struct
    f32_third = struct.unpack("<f", struct.pack("<f", 1.0 / 3.0))[0]
    assert Interval.point(Fraction(1, 3)).fp32_round().contains(f32_third)

    # Division by zero-containing interval raises
    with pytest.raises(ZeroDivisionError):
        _ = Interval.point(1) / Interval(-1, 1)


def test_higham_gamma_monotonicity():
    g1 = higham_gamma(1)
    g32 = higham_gamma(32)
    g128 = higham_gamma(128)
    assert g1 > FP32_UNIT_ROUNDOFF
    assert g1 < g32 < g128


# ---------------------------------------------------------------------------
# 2. E-Graph / Equality Saturation Prover
# ---------------------------------------------------------------------------

def test_egraph_proves_all_core_identities():
    eg = EGraph()
    rules = default_tensor_algebra_rules()

    A, B, C = Expr("var", attr="A"), Expr("var", attr="B"), Expr("var", attr="C")
    x, g, W, L, c, y = (
        Expr("var", attr="x"),
        Expr("var", attr="gamma"),
        Expr("var", attr="W"),
        Expr("var", attr="L"),
        Expr("var", attr="c"),
        Expr("var", attr="y"),
    )
    ones = Expr("ones")

    # Associativity
    e_assoc_l = eg.add_expr(Expr("matmul", (Expr("matmul", (A, B)), C)))
    e_assoc_r = eg.add_expr(Expr("matmul", (A, Expr("matmul", (B, C)))))

    # RoPE inverse shift & norm preservation
    e_rope_rt = eg.add_expr(Expr("rope_apply", (Expr("neg", (L,)), Expr("rope_apply", (L, x)))))
    e_x = eg.add_expr(x)
    e_rope_norm = eg.add_expr(Expr("norm2", (Expr("rope_apply", (L, x)),)))
    e_x_norm = eg.add_expr(Expr("norm2", (x,)))

    # RMSNorm scale fold & idempotence
    e_rms_unfold = eg.add_expr(Expr("matmul", (Expr("rmsnorm", (x, g)), W)))
    e_rms_fold = eg.add_expr(
        Expr("matmul", (Expr("rmsnorm", (x, ones)), Expr("matmul", (Expr("diag", (g,)), W))))
    )
    e_rms_dup = eg.add_expr(Expr("rmsnorm", (Expr("rmsnorm", (x, ones)), ones)))
    e_rms_one = eg.add_expr(Expr("rmsnorm", (x, ones)))

    # Softmax shift invariance
    e_sm_shift = eg.add_expr(Expr("softmax", (Expr("sub", (x, c)),)))
    e_sm = eg.add_expr(Expr("softmax", (x,)))

    # Cross-entropy decomposition
    e_ce = eg.add_expr(Expr("cross_entropy", (x, y)))
    e_nll = eg.add_expr(Expr("nll_loss", (Expr("log_softmax", (x,)), y)))

    eg.saturate(rules, max_iters=10)

    assert eg.are_equivalent(e_assoc_l, e_assoc_r)
    assert eg.are_equivalent(e_rope_rt, e_x)
    assert eg.are_equivalent(e_rope_norm, e_x_norm)
    assert eg.are_equivalent(e_rms_unfold, e_rms_fold)
    assert eg.are_equivalent(e_rms_dup, e_rms_one)
    assert eg.are_equivalent(e_sm_shift, e_sm)
    assert eg.are_equivalent(e_ce, e_nll)

    # Cost extraction simplifies R(-L)(R(L) x) -> x
    cost, extracted = eg.extract(e_rope_rt)
    assert cost == 1.0
    assert extracted == x


# ---------------------------------------------------------------------------
# 3. Formal Theorems 1–4
# ---------------------------------------------------------------------------

def test_theorem_1_rope_inverse_shift():
    cert = verify_rope_inverse_shift(dim=64, shift=128, x_bound=4.0)
    assert cert.passed, f"Theorem 1 failed: {cert}"
    assert cert.max_rational_residual == 0
    assert cert.empirical_fp32_error <= cert.certified_fp32_error_bound
    assert cert.certified_fp32_error_bound < 1e-4


def test_theorem_2_rmsnorm_scale_folding():
    cert = verify_rmsnorm_scale_folding(dim=64, out_dim=32, gamma_bound=2.0, w_bound=0.5)
    assert cert.passed, f"Theorem 2 failed: {cert}"
    assert cert.max_rational_residual == 0
    assert cert.empirical_fp32_error <= cert.certified_fp32_error_bound


def test_theorem_3_online_softmax():
    cert = verify_online_softmax(
        logits=(-12.5, -3.1, 0.0, 4.7, 9.2, 9.15, -0.4, 2.3),
        shift=42.75,
    )
    assert cert.passed, f"Theorem 3 failed: {cert}"
    assert cert.max_rational_residual == 0
    assert cert.details["monotonicity_verified"] is True
    assert cert.empirical_fp32_error <= cert.certified_fp32_error_bound


@pytest.mark.parametrize(
    "bits,symmetric,group_size",
    [
        (8, True, 32),
        (8, False, 32),
        (4, True, 32),
        (4, False, 16),
        (8, True, 128),
    ],
)
def test_theorem_4_quantization_bounds(bits: int, symmetric: bool, group_size: int):
    cert = verify_quantization_bounds(
        bits=bits,
        dim=128,
        q_max=2.0,
        k_max=2.0,
        symmetric=symmetric,
        group_size=group_size,
    )
    assert cert.passed, f"Theorem 4 failed for bits={bits}, sym={symmetric}, g={group_size}: {cert}"
    assert cert.max_rational_residual == 0
    assert cert.empirical_fp32_error <= cert.certified_fp32_error_bound
    if group_size < 128:
        assert cert.details["group_vs_global_tightening_ratio"] > 1.0


# ---------------------------------------------------------------------------
# 4. Optimal O(n^3) DP Matrix-Chain Parenthesization
# ---------------------------------------------------------------------------

def test_optimal_matrix_chain_dp_photon_regimes():
    # Regime A: PHOTON condition() single-vector inference:
    # converter_up (16384 x 32) @ converter_down (32 x 2048) @ parent (2048 x 1)
    plan_vec = optimal_matrix_chain_order(
        dims=[8 * 2048, 32, 2048, 1],
        names=["converter_up", "converter_down", "parent"],
    )
    assert plan_vec.parenthesization == "(converter_up @ (converter_down @ parent))"
    assert plan_vec.optimal_flops == 2 * 32 * 2048 * 1 + 2 * 16384 * 32 * 1
    assert plan_vec.flops_saved_vs_ltr > 65_000_000  # >56x fewer FLOPs than (up @ down) @ parent!

    # Regime B: High-rank / large-batch regime where fusing (W_up @ W_down) first wins:
    # W_up (64 x 512) @ W_down (512 x 64) @ X (64 x 1024)
    plan_batch = optimal_matrix_chain_order(
        dims=[64, 512, 64, 1024],
        names=["W_up", "W_down", "X"],
    )
    assert plan_batch.parenthesization == "((W_up @ W_down) @ X)"
    assert plan_batch.flops_saved_vs_rtl > 0


# ---------------------------------------------------------------------------
# 5. TensorGraphOptimizer & Real PHOTON Codebase Audit
# ---------------------------------------------------------------------------

def test_optimizer_matrix_chain_rewriting_on_suboptimal_dag():
    g = TensorGraph("suboptimal_converter_chain")
    w_up = g.add_node("const", shape=(16384, 32), name="converter_up", is_static=True)
    w_down = g.add_node("const", shape=(32, 2048), name="converter_down", is_static=True)
    x = g.add_node("input", shape=(2048, 1), name="parent")
    # Bad left-to-right order: (w_up @ w_down) @ x
    fused_dyn = g.add_node("matmul", inputs=(w_up, w_down), shape=(16384, 2048), name="bad_fused")
    out = g.add_node("matmul", inputs=(fused_dyn, x), shape=(16384, 1), name="out")
    g.set_outputs([out])

    rep = TensorGraphOptimizer().optimize(g)
    assert rep.flops_saved > 1_000_000_000  # Eliminates >1.1B FLOPs!
    assert any(e.pass_name == "matrix_chain_dp" for e in rep.events)


def test_real_photon_codebase_audit():
    reports = audit_photon_graphs()
    by_name = {r.graph_name: r for r in reports}

    # 1. LearnedHierarchy::condition() eliminates runtime scale broadcast via weight/bias absorption
    cond = by_name["LearnedHierarchy::condition"]
    assert cond.flops_saved == 8 * 2048
    assert any(e.theorem == "RING-SCALAR-BIAS-ABSORB" for e in cond.events)

    # 2. LearnedHierarchy::summarize() / chunk_project eliminates div_group_size + div_salience_scale
    proj = by_name["LearnedHierarchy::summarize/chunk_project"]
    assert proj.flops_saved == 4 * 2048 + 64
    assert len(proj.events) >= 2

    # 3. photon_adapter/losses.py response_ntp_and_kl_loss eliminates duplicate log_softmax(T, V)
    losses = by_name["losses.py::response_ntp_and_kl_loss"]
    expected_lsm_flops = 5 * 128 * 32000  # 20,480,000 FLOPs saved per step!
    assert losses.flops_saved == expected_lsm_flops
    assert losses.reduction_pct > 35.0
    assert any(e.theorem == "CSE-DUPLICATE-SUBEXPR" for e in losses.events)

    # 4. photon_adapter/encoder.py eliminates 3 redundant nested unit() RMSNorm passes
    enc = by_name["encoder.py::HierarchicalEncoder.encode_chunks"]
    assert enc.flops_saved > 0
    assert sum(1 for e in enc.events if e.theorem == "RMSNORM-IDEMPOTENT") == 3

    # 5. KV rollover RoPE(-L)(RoPE(L) x) + RMSNorm(x; gamma) @ W
    kv = by_name["kv_rollover::rope_and_rmsnorm_linear"]
    assert any(e.theorem == "THM-1-ROPE-INVERSE" for e in kv.events)
    assert any(e.theorem == "THM-2-RMSNORM-FOLD" for e in kv.events)
    assert kv.flops_saved == 6 * 64 * 2048 + 64 * 2048


# ---------------------------------------------------------------------------
# 6. Lean 4 Proof Bundle Export
# ---------------------------------------------------------------------------

def test_lean4_proof_bundle_export():
    lean_src = export_lean4_proof_bundle()
    assert "namespace PhotonFormalVerify" in lean_src
    assert "end PhotonFormalVerify" in lean_src
    for thm in (
        "theorem rope_inverse_exact_int",
        "theorem rope_norm_preserving_int",
        "theorem rmsnorm_scale_fold_term",
        "theorem softmax_shift_invariant_cross",
        "theorem quant_dot_error_decomp",
        "theorem matmul_chain_assoc_core",
    ):
        assert thm in lean_src
    # Basic delimiter balance check
    assert lean_src.count("(") == lean_src.count(")")


# ---------------------------------------------------------------------------
# 7. C++17 Header Compilation & Runtime Verification (enabled & disabled)
# ---------------------------------------------------------------------------

CPP_HARNESS = r"""
#include <cmath>
#include <iostream>
#include <vector>
#include "photon_checked_invariants.h"

int main() {
    using namespace photon::verify;

    // 1. RoPE inverse-shift & norm preservation
    constexpr size_t D = 64;
    std::vector<float> x(D), rot(D), rt(D);
    for (size_t i = 0; i < D; ++i) {
        x[i] = static_cast<float>((static_cast<int>(i % 9) - 4) * 0.75f);
    }
    for (size_t k = 0; k < D / 2; ++k) {
        const double theta = 128.0 * std::pow(10000.0, -2.0 * static_cast<double>(k) / static_cast<double>(D));
        const float c = static_cast<float>(std::cos(theta));
        const float s = static_cast<float>(std::sin(theta));
        const float x0 = x[2 * k], x1 = x[2 * k + 1];
        const float y0 = c * x0 - s * x1;
        const float y1 = s * x0 + c * x1;
        rot[2 * k] = y0;
        rot[2 * k + 1] = y1;
        rt[2 * k] = c * y0 + s * y1;
        rt[2 * k + 1] = -s * y0 + c * y1;
    }
    const auto st_rope = check_rope_inverse_shift(x.data(), rt.data(), D);
    const auto st_norm = check_rope_norm_preservation(x.data(), rot.data(), D);
    if (!st_rope.ok || !st_norm.ok) {
        std::cerr << "RoPE check failed\n";
        return 1;
    }
    PHOTON_CHECK_ROPE_SHIFT(x.data(), rt.data(), D);

    // 2. Online softmax normalizer & invariants
    const std::vector<float> logits = {-4.0f, 0.5f, 3.25f, 3.2f, -1.5f, 2.0f};
    float m_online = 0.0f;
    const double d_online = online_softmax_normalizer(logits.data(), logits.size(), m_online);
    std::vector<double> probs(logits.size());
    for (size_t i = 0; i < logits.size(); ++i) {
        probs[i] = std::exp(static_cast<double>(logits[i]) - static_cast<double>(m_online)) / d_online;
    }
    const auto st_sm = check_softmax_invariants(probs.data(), probs.size(), 1e-6);
    if (!st_sm.ok) {
        std::cerr << "Softmax check failed\n";
        return 2;
    }
    PHOTON_CHECK_SOFTMAX(probs.data(), probs.size(), 1e-6);

    // 3. Quantization elementwise & Cauchy-Schwarz dot-product bounds
    const float delta = 2.0f / 127.0f;
    std::vector<float> q(D), k(D), qh(D), kh(D);
    for (size_t i = 0; i < D; ++i) {
        q[i] = static_cast<float>(std::sin(static_cast<double>(i) * 0.3)) * 1.9f;
        k[i] = static_cast<float>(std::cos(static_cast<double>(i) * 0.5)) * 1.9f;
        qh[i] = std::round(q[i] / delta) * delta;
        kh[i] = std::round(k[i] / delta) * delta;
    }
    const auto st_qe = check_quantization_elementwise(q.data(), qh.data(), D, delta);
    const auto st_qd = check_quantization_dot_bound(q.data(), k.data(), qh.data(), kh.data(), D, delta, delta);
    if (!st_qe.ok || !st_qd.ok) {
        std::cerr << "Quantization check failed\n";
        return 3;
    }
    PHOTON_CHECK_QUANT_ELEM(q.data(), qh.data(), D, delta);

    // 4. RMSNorm scale-folding equivalence
    std::vector<float> u(D), gamma(D), w(D);
    double col_l1 = 0.0;
    float acc_u = 0.0f, acc_f = 0.0f;
    for (size_t i = 0; i < D; ++i) {
        u[i] = static_cast<float>(std::sin(static_cast<double>(i) + 1.0));
        gamma[i] = 0.75f + 0.1f * static_cast<float>(i % 5);
        w[i] = 0.25f * static_cast<float>(std::cos(static_cast<double>(i) * 0.7));
        acc_u += (u[i] * gamma[i]) * w[i];
        acc_f += u[i] * (gamma[i] * w[i]);
        col_l1 += std::abs(static_cast<double>(u[i]) * gamma[i] * w[i]);
    }
    const auto st_rms = check_rmsnorm_fold_equivalence(&acc_u, &acc_f, 1, static_cast<int>(D), col_l1);
    if (!st_rms.ok) {
        std::cerr << "RMSNorm fold check failed\n";
        return 4;
    }
    PHOTON_CHECK_RMSNORM_FOLD(&acc_u, &acc_f, 1, static_cast<int>(D), col_l1);

    // 5. Negative test: detect an intentional violation
    rt[0] += 0.5f;
    const auto st_bad = check_rope_inverse_shift(x.data(), rt.data(), D);
    if (st_bad.ok) {
        std::cerr << "Failed to detect intentional RoPE violation\n";
        return 5;
    }
#if PHOTON_ENABLE_INVARIANT_CHECKS
    bool threw = false;
    try {
        PHOTON_CHECK_ROPE_SHIFT(x.data(), rt.data(), D);
    } catch (const std::runtime_error &) {
        threw = true;
    }
    if (!threw) {
        std::cerr << "Enabled macro did not throw on violation\n";
        return 6;
    }
#else
    // When disabled, macro must be a zero-overhead no-op and not throw.
    PHOTON_CHECK_ROPE_SHIFT(x.data(), rt.data(), D);
#endif
    return 0;
}
"""


@pytest.mark.parametrize("enabled_flag", [0, 1])
def test_cpp_checked_invariants_header_compiles_and_passes(enabled_flag: int):
    if shutil.which("g++") is None:
        pytest.skip("g++ not available")
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "test_invariants.cpp"
        exe = Path(tmp) / f"test_invariants_{enabled_flag}"
        src.write_text(CPP_HARNESS, encoding="utf-8")
        cmd = [
            "g++",
            "-std=c++17",
            "-O3",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-DPHOTON_ENABLE_INVARIANT_CHECKS={enabled_flag}",
            f"-I{REPO_ROOT / 'src'}",
            str(src),
            "-o",
            str(exe),
        ]
        comp = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert comp.returncode == 0, f"g++ failed:\n{comp.stderr}"
        run = subprocess.run([str(exe)], capture_output=True, text=True, check=False)
        assert run.returncode == 0, f"C++ test failed (rc={run.returncode}):\n{run.stderr}"
