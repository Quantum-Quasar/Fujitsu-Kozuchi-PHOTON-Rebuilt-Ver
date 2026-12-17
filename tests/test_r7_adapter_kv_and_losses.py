"""CPU/NumPy unit tests for Track 4 adapter KV-cache, distillation losses, curriculum, and racing."""
from __future__ import annotations

import ast
import inspect
import json
from pathlib import Path
import tempfile

import numpy as np
import pytest

from photon_adapter.curriculum import (
    CachedCurriculumIndex,
    default_curriculum,
    icae_p0_curriculum,
    recommend_soft_tokens,
)
from photon_adapter.kv_cache import (
    compress_kv_snapkv,
    inverse_rope_reanchor,
    keep_last_kv,
    pyramid_kv_budgets,
    select_snapkv_indices,
    trim_kv_cache,
)
from photon_adapter.losses import (
    extract_topk_teacher,
    panter_dite_quantile_pool,
    response_ntp_and_kl_loss,
    skew_rkl_loss,
    topk_cache_memory_ratio,
    topk_jeffreys_kl_loss,
)
from photon_adapter.recipe_sweep import (
    EmpiricalBernsteinRacer,
    empirical_bernstein_radius,
    main as recipe_sweep_main,
    race_recipes,
)


# ---------------------------------------------------------------------------
# 1. PyramidKV budget conservation & monotonicity
# ---------------------------------------------------------------------------

def test_pyramid_kv_exact_2x_conservation_and_monotonicity():
    num_layers = 32
    base_budget = 256
    budgets = pyramid_kv_budgets(
        num_layers=num_layers,
        base_budget=base_budget,
        compression_ratio=2.0,
        min_budget=16,
        spread=0.6,
    )
    assert len(budgets) == num_layers
    # Exact 2.0x total KV budget reduction
    assert sum(budgets) == (num_layers * base_budget) // 2
    assert (num_layers * base_budget) / sum(budgets) == pytest.approx(2.0)
    # Monotonically non-increasing (lower layers >= upper layers)
    assert all(budgets[i] >= budgets[i + 1] for i in range(num_layers - 1))
    # Strictly allocates more to lower layers than upper layers when spread > 0
    assert budgets[0] > budgets[-1]
    assert budgets[-1] >= 16
    assert budgets[0] <= base_budget


def test_pyramid_kv_odd_layers_and_explicit_total():
    budgets = pyramid_kv_budgets(
        num_layers=27,
        base_budget=128,
        total_budget=1728,  # exact 2.0x of 27 * 128 = 3456
        min_budget=16,
        spread=0.5,
    )
    assert sum(budgets) == 1728
    assert all(budgets[i] >= budgets[i + 1] for i in range(len(budgets) - 1))
    assert budgets[0] > budgets[-1] >= 16


# ---------------------------------------------------------------------------
# 2. Attention-sink + GQA-aware SnapKV & backward-compatible keep_last_kv
# ---------------------------------------------------------------------------

def test_snapkv_gqa_selection_invariants():
    rng = np.random.default_rng(42)
    batch, h_q, h_kv, obs_len, seq_len = 2, 16, 4, 8, 128
    budget, sink_tokens, recent_tokens = 32, 4, 12
    attn = rng.uniform(0.0, 0.01, size=(batch, h_q, obs_len, seq_len))

    # Plant strong salience spikes in distinct middle positions for each KV head group.
    planted = {0: [20, 45, 70], 1: [25, 50, 75], 2: [30, 55, 80], 3: [35, 60, 85]}
    group_size = h_q // h_kv
    for kv_h, positions in planted.items():
        q_slice = slice(kv_h * group_size, (kv_h + 1) * group_size)
        for pos in positions:
            attn[:, q_slice, :, pos] += 5.0

    idx = select_snapkv_indices(
        attn,
        budget=budget,
        sink_tokens=sink_tokens,
        recent_tokens=recent_tokens,
        num_kv_heads=h_kv,
        kernel_size=1,
        gqa_reduce="mean",
    )
    assert idx.shape == (batch, h_kv, budget)
    for b in range(batch):
        for kv_h in range(h_kv):
            row = idx[b, kv_h]
            # Strictly sorted, unique chronological indices
            assert np.all(row[:-1] < row[1:])
            # Initial attention sinks preserved
            assert np.array_equal(row[:sink_tokens], np.arange(sink_tokens))
            # Trailing recent window preserved
            assert np.array_equal(row[-recent_tokens:], np.arange(seq_len - recent_tokens, seq_len))
            # All planted high-salience middle tokens for this KV head group retained
            for pos in planted[kv_h]:
                assert pos in row


def test_keep_last_kv_backward_compat_and_trim_kv_cache():
    rng = np.random.default_rng(7)
    num_layers = 6
    seq_len = 64
    past = tuple(
        (
            rng.standard_normal((1, 4, seq_len, 16)).astype(np.float32),
            rng.standard_normal((1, 4, seq_len, 16)).astype(np.float32),
        )
        for _ in range(num_layers)
    )

    # Exact backward-compatible call keep_last_kv(past, 12)
    trimmed = keep_last_kv(past, 12)
    assert len(trimmed) == num_layers
    for layer_idx in range(num_layers):
        assert trimmed[layer_idx][0].shape == (1, 4, 12, 16)
        assert np.allclose(trimmed[layer_idx][0], past[layer_idx][0][:, :, -12:, :])

    # With sink_tokens=4
    trimmed_sink = keep_last_kv(past, 12, sink_tokens=4)
    for layer_idx in range(num_layers):
        k_out = trimmed_sink[layer_idx][0]
        assert k_out.shape == (1, 4, 12, 16)
        assert np.allclose(k_out[:, :, :4, :], past[layer_idx][0][:, :, :4, :])
        assert np.allclose(k_out[:, :, 4:, :], past[layer_idx][0][:, :, -8:, :])

    # Unified trim_kv_cache with PyramidKV + SnapKV + inverse-RoPE
    attn_per_layer = [rng.uniform(0.0, 1.0, size=(1, 8, 4, seq_len)) for _ in range(num_layers)]
    pyr_trimmed = trim_kv_cache(
        past,
        keep=seq_len,
        sink_tokens=4,
        attn_scores=attn_per_layer,
        use_pyramid=True,
        compression_ratio=2.0,
        min_budget=8,
        reanchor_rope=True,
    )
    kept_lengths = [layer[0].shape[2] for layer in pyr_trimmed]
    assert sum(kept_lengths) == (num_layers * seq_len) // 2
    assert all(kept_lengths[i] >= kept_lengths[i + 1] for i in range(num_layers - 1))


# ---------------------------------------------------------------------------
# 3. Inverse-RoPE R(-L) orthogonality, norm preservation & relative dot-product
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("interleaved", [False, True])
def test_inverse_rope_orthogonality_and_relative_invariance(interleaved: bool):
    rng = np.random.default_rng(123)
    k0 = rng.standard_normal((2, 4, 16, 64)).astype(np.float64)
    q0 = rng.standard_normal((2, 4, 16, 64)).astype(np.float64)
    shift = 37

    # Apply R(+L) via inverse_rope_reanchor(..., shift=-L), then R(-L) via shift=+L
    k_rot = inverse_rope_reanchor(k0, shift=-shift, interleaved=interleaved)
    q_rot = inverse_rope_reanchor(q0, shift=-shift, interleaved=interleaved)

    # Exact L2 norm preservation (orthogonality)
    assert np.allclose(np.linalg.norm(k_rot, axis=-1), np.linalg.norm(k0, axis=-1), atol=1e-12)

    # Exact invertibility: R(-L) R(+L) k0 == k0
    k_back = inverse_rope_reanchor(k_rot, shift=shift, interleaved=interleaved)
    assert np.allclose(k_back, k0, atol=1e-12)

    # Exact inner-product invariance: <R(p1 - L) q, R(p2 - L) k> == <R(p1) q, R(p2) k>
    pos_q = np.arange(100, 116)
    pos_k = np.arange(50, 66)
    q_p = inverse_rope_reanchor(q0, shift=-pos_q[None, None, :], interleaved=interleaved)
    k_p = inverse_rope_reanchor(k0, shift=-pos_k[None, None, :], interleaved=interleaved)
    q_shifted = inverse_rope_reanchor(q_p, shift=shift, interleaved=interleaved)
    k_shifted = inverse_rope_reanchor(k_p, shift=shift, interleaved=interleaved)
    dots_orig = np.einsum("bhid,bhjd->bhij", q_p, k_p)
    dots_reanchored = np.einsum("bhid,bhjd->bhij", q_shifted, k_shifted)
    assert np.allclose(dots_reanchored, dots_orig, atol=1e-11)

    # Variable per-token shift preservation inside compress_kv_snapkv
    k_comp, _ = compress_kv_snapkv(
        k0, k0, budget=8, sink_tokens=2, reanchor_rope=True, interleaved_rope=interleaved
    )
    expected_norms = np.concatenate(
        [np.linalg.norm(k0[:, :, :2, :], axis=-1), np.linalg.norm(k0[:, :, -6:, :], axis=-1)],
        axis=-1,
    )
    assert np.allclose(np.linalg.norm(k_comp, axis=-1), expected_norms, atol=1e-12)


# ---------------------------------------------------------------------------
# 4. Top-K Jeffreys / Skew-RKL losses & single-log_softmax source invariant
# ---------------------------------------------------------------------------

def test_topk_jeffreys_and_skew_rkl_math_properties():
    rng = np.random.default_rng(99)
    seq_len, vocab, k = 12, 2048, 64
    teacher_logits = rng.standard_normal((seq_len, vocab))
    student_logits = rng.standard_normal((seq_len, vocab))

    t_vals, t_idx = extract_topk_teacher(teacher_logits, k=k)
    assert t_vals.shape == (seq_len, k)
    assert t_idx.shape == (seq_len, k)

    # Identical distributions => exact zero loss
    j_zero = topk_jeffreys_kl_loss(teacher_logits, t_vals, t_idx, beta=0.5)
    srkl_zero = skew_rkl_loss(teacher_logits, t_vals, t_idx, alpha=0.1)
    assert j_zero == pytest.approx(0.0, abs=1e-12)
    assert srkl_zero == pytest.approx(0.0, abs=1e-12)

    # Distinct distributions => strictly positive
    j_pos = topk_jeffreys_kl_loss(student_logits, t_vals, t_idx, beta=0.5)
    srkl_pos = skew_rkl_loss(student_logits, t_vals, t_idx, alpha=0.1)
    assert j_pos > 0.0
    assert srkl_pos > 0.0

    # Symmetry of Jeffreys divergence (beta=0.5) on matched support
    s_on_support = np.take_along_axis(student_logits, t_idx, axis=-1)
    j_ab = topk_jeffreys_kl_loss(s_on_support, t_vals, beta=0.5)
    j_ba = topk_jeffreys_kl_loss(t_vals, s_on_support, beta=0.5)
    assert j_ab == pytest.approx(j_ba, rel=1e-12, abs=1e-12)

    # Skew-RKL remains finite and bounded even under extreme teacher logit mismatch
    extreme_teacher = np.full((4, k), -100.0)
    extreme_teacher[:, 0] = 20.0
    extreme_student = np.full((4, k), -100.0)
    extreme_student[:, 1] = 20.0
    srkl_extreme = skew_rkl_loss(extreme_student, extreme_teacher, alpha=0.1)
    assert np.isfinite(srkl_extreme)
    assert 0.0 < srkl_extreme <= -np.log(0.1) + 1e-6

    # Memory reduction vs dense vocab (Qwen-scale 152,064 vocab, Top-64 fp16+int32)
    ratio = topk_cache_memory_ratio(vocab_size=152064, k=64, value_bytes=2, index_bytes=4, dense_bytes=2)
    assert ratio > 500.0
    assert ratio == pytest.approx(792.0)


def test_single_log_softmax_ast_invariants():
    # Verify response_ntp_and_kl_loss computes F.log_softmax once for student and uses F.nll_loss
    src = inspect.getsource(response_ntp_and_kl_loss)
    tree = ast.parse(src)
    calls = [
        f"{node.func.value.id}.{node.func.attr}"
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
    ]
    assert "F.nll_loss" in calls
    assert "F.cross_entropy" not in calls
    assert "F.softmax" not in calls

    # Verify topk_jeffreys_kl_loss & skew_rkl_loss never call F.softmax / np.softmax
    for fn in (topk_jeffreys_kl_loss, skew_rkl_loss):
        fn_src = inspect.getsource(fn)
        assert "F.softmax(" not in fn_src


# ---------------------------------------------------------------------------
# 5. Panter-Dite quantile pooling MSE reduction vs uniform pooling
# ---------------------------------------------------------------------------

def test_panter_dite_quantile_pool_reduces_mse_vs_uniform():
    # Construct a non-uniform sequence: flat preamble + high-frequency fact burst + flat suffix
    n, dim, slots = 256, 32, 32
    rng = np.random.default_rng(11)
    hidden = np.zeros((n, dim), dtype=np.float64)
    # Flat regions [0:100) and [164:256)
    hidden[:100] = 1.0
    hidden[164:] = -1.0
    # Rapidly changing high-information region [100:164)
    t = np.linspace(0.0, 6.0 * np.pi, 64)[:, None]
    phases = rng.uniform(0.0, 2.0 * np.pi, size=(1, dim))
    hidden[100:164] = 3.0 * np.sin(t + phases) + 0.8 * rng.standard_normal((64, dim))

    pd_pooled, pd_edges = panter_dite_quantile_pool(hidden, slots, return_edges=True)
    assert pd_pooled.shape == (slots, dim)
    assert len(pd_edges) == slots + 1
    assert pd_edges[0] == 0 and pd_edges[-1] == n
    assert np.all(pd_edges[:-1] < pd_edges[1:])

    # Uniform pooling baseline
    uni_edges = (np.arange(slots + 1) * n) // slots
    uni_recon = np.empty_like(hidden)
    for m in range(slots):
        s, e = uni_edges[m], uni_edges[m + 1]
        uni_recon[s:e] = hidden[s:e].mean(axis=0)

    pd_recon = np.empty_like(hidden)
    for m in range(slots):
        s, e = pd_edges[m], pd_edges[m + 1]
        pd_recon[s:e] = pd_pooled[m]

    uni_mse = float(np.mean((hidden - uni_recon) ** 2))
    pd_mse = float(np.mean((hidden - pd_recon) ** 2))
    assert pd_mse < uni_mse * 0.70  # substantial MSE reduction (>30% lower)


# ---------------------------------------------------------------------------
# 6. Empirical-Bernstein early pruning in recipe_sweep.py
# ---------------------------------------------------------------------------

def test_empirical_bernstein_racer_prunes_dominated_and_saves_evals():
    # Radius shrinks monotonically with n and grows with variance
    r_small_n = empirical_bernstein_radius(0.04, n=10, delta=0.05)
    r_large_n = empirical_bernstein_radius(0.04, n=100, delta=0.05)
    r_high_var = empirical_bernstein_radius(0.20, n=100, delta=0.05)
    assert r_large_n < r_small_n
    assert r_high_var > r_large_n

    # Multi-example race with 1 strong recipe and 4 dominated recipes
    rng = np.random.default_rng(2026)
    true_means = {
        "soft32": 0.20,
        "soft64": 0.35,
        "soft128": 0.88,
        "soft256": 0.40,
        "soft512": 0.25,
    }
    num_examples = 200
    scores = {
        rid: np.clip(rng.normal(mu, 0.05, size=num_examples), 0.0, 1.0)
        for rid, mu in true_means.items()
    }

    summary = race_recipes(
        list(true_means.keys()),
        evaluate_fn=lambda rid, idx: float(scores[rid][idx]),
        num_examples=num_examples,
        delta=0.05,
        min_examples=6,
    )
    assert summary["winner"] == "soft128"
    assert summary["active"] == ["soft128"]
    assert set(summary["pruned"]) == {"soft32", "soft64", "soft256", "soft512"}
    assert summary["evaluations_saved"] > 0
    assert summary["savings_fraction"] > 0.50

    # Dry-run CLI with --early-prune flag
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        code = recipe_sweep_main([
            "--train", str(root / "t.jsonl"),
            "--validation", str(root / "v.jsonl"),
            "--gguf", str(root / "m.gguf"),
            "--outdir", str(root / "out"),
            "--early-prune",
            "--dry-run",
        ])
        assert code == 0
        plan = json.loads((root / "out" / "sweep.plan.json").read_text(encoding="utf-8"))
        assert plan["early_prune"]["method"] == "empirical_bernstein"


# ---------------------------------------------------------------------------
# 7. Cached curriculum indexing & stage lookup
# ---------------------------------------------------------------------------

def test_cached_curriculum_stage_and_sample_indexing():
    cur = default_curriculum(s1_steps=10, s2_steps=20, s3_steps=30)
    assert cur.total_steps() == 60
    assert cur.stage_boundaries() == ((0, 10), (10, 30), (30, 60))
    assert cur.stage_by_name("S2_reconstruction").steps == 20

    # Verify O(log S) stage_for_step matches linear scan at every step
    for step in range(cur.total_steps()):
        idx, stage, local = cur.stage_for_step(step)
        if step < 10:
            assert idx == 0 and stage.name == "S1_hidden_match" and local == step
        elif step < 30:
            assert idx == 1 and stage.name == "S2_reconstruction" and local == step - 10
        else:
            assert idx == 2 and stage.name == "S3_lm_kl" and local == step - 30

    lengths = [512, 64, 256, 128, 1024, 96, 384, 192, 768]
    cidx = cur.build_index(sample_lengths=lengths, pace_by_length=True)
    assert isinstance(cidx, CachedCurriculumIndex)
    assert cidx.sort_count == 1
    # Ordered indices are sorted ascending by length
    ordered_lengths = [lengths[i] for i in cidx.ordered_indices]
    assert ordered_lengths == sorted(lengths)

    # S1 draws from the shortest 1/3 prefix; S3 draws across all samples
    s1_samples = {cidx.sample_index_for_step(s) for s in range(10)}
    assert all(lengths[i] <= 128 for i in s1_samples)
    s3_batch = cidx.batch_indices_for_step(35, batch_size=4)
    assert len(s3_batch) == 4
    # Still only 1 upfront sort across all queries
    assert cidx.sort_count == 1

    # recommend_soft_tokens cache returns isolated dicts
    r1 = recommend_soft_tokens(512, ratio=4.0)
    r1["soft_tokens"] = -999
    r2 = recommend_soft_tokens(512, ratio=4.0)
    assert r2["soft_tokens"] == 128
    assert icae_p0_curriculum().total_steps() == 800
