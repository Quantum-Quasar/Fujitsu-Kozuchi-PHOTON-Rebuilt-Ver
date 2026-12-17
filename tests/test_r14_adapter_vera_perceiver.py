"""Torch-free pure-NumPy tests and microbenchmarks for Round 14 PR 4.

Covers:
  1. VeRA & SVFT adapters: param reduction (15x-85x), SharedBasisRegistry,
     zero-init, exact merge()/unmerge() roundtrip (<1e-5), and merged speedup.
  2. Perceiver O(L*M) cross-attention bottleneck scaling & speedup vs O(L^2)
     self-attention, plus sparse top-k layer-gated injection exact skip & speedup.
  3. Multi-fidelity ASHA / SuccessiveHalvingSweeper (>=3x fewer steps, top-config
     recovery), CLI --scheduler asha dry-run, annotate_difficulty, and
     SelfPacedCurriculum mastery gain + competence gating + simplex invariants.
  4. Length-sorted bucketing (>3x pad reduction), select_batch_kv, and bit-exact
     batched EOS-compacted greedy decode parity & pass-count reduction.
"""
from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from photon_adapter.curriculum import SelfPacedCurriculum
from photon_adapter.data import annotate_difficulty
from photon_adapter.encoder import perceiver_cross_attn_np
from photon_adapter.greedy_eval import greedy_continue_batched, make_length_buckets
from photon_adapter.injector import route_topk_layers_np
from photon_adapter.kv_cache import select_batch_kv
from photon_adapter.lora import (
    AdapterConfig,
    SharedBasisRegistry,
    describe_phase3,
    svft_banded_indices,
    svft_banded_matrix,
    svft_delta_weight,
    vera_delta_weight,
)
from photon_adapter.lora_inject import (
    NumpyLoRALinear,
    NumpySVFTLinear,
    NumpyVeRALinear,
    merge_adapters,
    set_lora_enabled,
    unmerge_adapters,
)
from photon_adapter.recipe_sweep import (
    RungSchedule,
    SuccessiveHalvingSweeper,
    build_parser,
    main as sweep_main,
)


# ---------------------------------------------------------------------------
# 1. VeRA & SVFT Adapters + Fused Merge/Unmerge
# ---------------------------------------------------------------------------


def test_vera_svft_param_reduction_and_registry():
    in_f, out_f = 4096, 4096
    lora_cfg = AdapterConfig(adapter_type="lora", rank=8)
    vera_cfg = AdapterConfig(adapter_type="vera", vera_rank=256, vera_seed=7)
    svft_cfg = AdapterConfig(adapter_type="svft", svft_k=64, svft_bandwidth=6)

    p_lora = lora_cfg.estimate_trainable_params(in_f, out_f, num_layers=32, modules_per_layer=4)
    p_vera = vera_cfg.estimate_trainable_params(in_f, out_f, num_layers=32, modules_per_layer=4)
    p_svft = svft_cfg.estimate_trainable_params(in_f, out_f, num_layers=32, modules_per_layer=4)

    vera_ratio = p_lora / p_vera
    svft_ratio = p_lora / p_svft

    # 15x-85x trainable parameter reduction relative to rank-8 LoRA.
    assert 15.0 <= vera_ratio <= 20.0, f"unexpected VeRA reduction: {vera_ratio:.2f}x"
    assert 70.0 <= svft_ratio <= 85.0, f"unexpected SVFT reduction: {svft_ratio:.2f}x"

    # SharedBasisRegistry shares immutable buffers across layers with identical shape/seed.
    reg = SharedBasisRegistry()
    a1, b1 = reg.get_numpy(128, 128, rank=64, seed=42)
    a2, b2 = reg.get_numpy(128, 128, rank=64, seed=42)
    assert a1 is a2 and b1 is b2
    assert not a1.flags.writeable and not b1.flags.writeable
    assert len(reg) == 1

    plan = describe_phase3(vera_cfg)
    assert plan["adapter_type"] == "vera" and plan["vera_rank"] == 256


def test_vera_svft_zero_init_and_exact_merge_unmerge_roundtrip():
    rng = np.random.default_rng(123)
    in_f, out_f = 128, 128
    w = rng.normal(0.0, 0.05, size=(out_f, in_f)).astype(np.float32)
    b = rng.normal(0.0, 0.01, size=(out_f,)).astype(np.float32)
    x = rng.normal(0.0, 1.0, size=(8, 16, in_f)).astype(np.float32)
    base_out = x @ w.T + b

    reg = SharedBasisRegistry()
    lora = NumpyLoRALinear(w, b, rank=8, alpha=16.0, seed=1)
    vera = NumpyVeRALinear(w, b, rank=64, seed=42, registry=reg)
    svft = NumpySVFTLinear(w, b, k=16, bandwidth=2)

    # Zero-init guarantee: initial delta_weight == 0 and output == base_out.
    for mod in (lora, vera, svft):
        assert float(np.max(np.abs(mod.delta_weight()))) == 0.0
        assert float(np.max(np.abs(mod(x) - base_out))) < 1e-6

    # Perturb trainable parameters to simulate trained weights.
    lora.lora_B[...] = rng.normal(0.0, 0.08, size=lora.lora_B.shape).astype(np.float32)
    vera.lambda_b[...] = rng.normal(0.0, 0.25, size=vera.lambda_b.shape).astype(np.float32)
    vera.lambda_d[...] = rng.normal(0.1, 0.15, size=vera.lambda_d.shape).astype(np.float32)
    svft.coeffs[...] = rng.normal(0.0, 0.1, size=svft.coeffs.shape).astype(np.float32)

    # Verify helper functions match layer delta_weight().
    assert np.allclose(
        vera.delta_weight(),
        vera_delta_weight(vera.A, vera.B, vera.lambda_d, vera.lambda_b),
        atol=1e-6,
    )
    rows, cols = svft_banded_indices(16, 2)
    assert len(rows) == svft.coeffs.shape[0]
    m_mat = svft_banded_matrix(svft.coeffs, 16, 2)
    assert m_mat.shape == (16, 16)
    assert np.allclose(
        svft.delta_weight(),
        svft_delta_weight(svft.U, svft.Vt, svft.coeffs, 2),
        atol=1e-6,
    )

    # Exact merge() / unmerge() roundtrip (max_abs_err < 1e-5).
    for mod in (lora, vera, svft):
        orig_w = mod.weight.copy()
        unmerged_out = mod(x)
        assert float(np.max(np.abs(unmerged_out - base_out))) > 1e-4

        mod.merge()
        assert mod.merged
        mod.merge()  # idempotent
        merged_out = mod(x)
        err_out = float(np.max(np.abs(merged_out - unmerged_out)))
        assert err_out < 1e-5, f"{type(mod).__name__} merged output err {err_out}"

        mod.unmerge()
        assert not mod.merged
        mod.unmerge()  # idempotent
        err_w = float(np.max(np.abs(mod.weight - orig_w)))
        assert err_w < 1e-5, f"{type(mod).__name__} unmerge weight err {err_w}"
        assert float(np.max(np.abs(mod(x) - unmerged_out))) < 1e-5

    # Batch merge/unmerge + disable helper.
    mods = [lora, vera, svft]
    merge_adapters(mods)
    assert all(m.merged for m in mods)
    set_lora_enabled(mods, False)
    assert all((not m.merged) and (not m.enabled) for m in mods)
    for m in mods:
        assert float(np.max(np.abs(m(x) - base_out))) < 1e-5
    set_lora_enabled(mods, True)
    unmerge_adapters(mods)


def test_merged_adapter_forward_speedup():
    rng = np.random.default_rng(99)
    in_f, out_f = 512, 512
    w = rng.normal(0.0, 0.03, size=(out_f, in_f)).astype(np.float32)
    x = rng.normal(0.0, 1.0, size=(32, in_f)).astype(np.float32)
    vera = NumpyVeRALinear(w, rank=256, seed=7)
    vera.lambda_b[...] = rng.normal(0.0, 0.1, size=vera.lambda_b.shape).astype(np.float32)

    # Warmup
    _ = vera(x)
    iters = 40
    t0 = time.perf_counter()
    for _ in range(iters):
        _ = vera(x)
    t_unmerged = time.perf_counter() - t0

    vera.merge()
    _ = vera(x)
    t1 = time.perf_counter()
    for _ in range(iters):
        _ = vera(x)
    t_merged = time.perf_counter() - t1

    assert t_merged < t_unmerged, f"expected merged ({t_merged:.4f}s) < unmerged ({t_unmerged:.4f}s)"


# ---------------------------------------------------------------------------
# 2. Perceiver O(L*M) Cross-Attention & Sparse Top-k Layer-Gated Injection
# ---------------------------------------------------------------------------


def _self_attn_np(x: np.ndarray, w_q, w_k, w_v, w_o, num_heads: int = 4) -> np.ndarray:
    return perceiver_cross_attn_np(x, x, w_q, w_k, w_v, w_o, num_heads=num_heads)


def test_perceiver_linear_scaling_and_speedup_vs_quadratic():
    rng = np.random.default_rng(7)
    d = 64
    m = 32
    w_q = rng.normal(0.0, 0.1, size=(d, d)).astype(np.float32)
    w_k = rng.normal(0.0, 0.1, size=(d, d)).astype(np.float32)
    w_v = rng.normal(0.0, 0.1, size=(d, d)).astype(np.float32)
    w_o = rng.normal(0.0, 0.1, size=(d, d)).astype(np.float32)
    lat = rng.normal(0.0, 0.1, size=(m, d)).astype(np.float32)

    # Shape checks for 2D and 3D inputs.
    ctx_small = rng.normal(0.0, 0.1, size=(128, d)).astype(np.float32)
    out_2d = perceiver_cross_attn_np(ctx_small, lat, w_q, w_k, w_v, w_o, num_heads=4)
    assert out_2d.shape == (m, d) and np.all(np.isfinite(out_2d))

    out_3d = perceiver_cross_attn_np(ctx_small[None], lat[None], w_q, w_k, w_v, w_o, num_heads=4)
    assert out_3d.shape == (1, m, d) and np.allclose(out_3d[0], out_2d, atol=1e-6)

    # Speedup at L=1024, M=32 vs O(L^2) self-attention.
    ctx_1024 = rng.normal(0.0, 0.1, size=(1024, d)).astype(np.float32)
    _ = perceiver_cross_attn_np(ctx_1024, lat, w_q, w_k, w_v, w_o, num_heads=4)
    _ = _self_attn_np(ctx_1024, w_q, w_k, w_v, w_o, num_heads=4)

    t0 = time.perf_counter()
    for _ in range(5):
        _ = perceiver_cross_attn_np(ctx_1024, lat, w_q, w_k, w_v, w_o, num_heads=4)
    t_perc_1024 = (time.perf_counter() - t0) / 5.0

    t1 = time.perf_counter()
    for _ in range(5):
        _ = _self_attn_np(ctx_1024, w_q, w_k, w_v, w_o, num_heads=4)
    t_quad_1024 = (time.perf_counter() - t1) / 5.0

    assert t_quad_1024 / t_perc_1024 >= 4.0, (
        f"expected >=4x Perceiver speedup at L=1024, got {t_quad_1024 / t_perc_1024:.2f}x"
    )

    # Linear O(L*M) scaling check: doubling L from 512 to 1024 should stay well below 3.2x.
    ctx_512 = rng.normal(0.0, 0.1, size=(512, d)).astype(np.float32)
    t2 = time.perf_counter()
    for _ in range(5):
        _ = perceiver_cross_attn_np(ctx_512, lat, w_q, w_k, w_v, w_o, num_heads=4)
    t_perc_512 = (time.perf_counter() - t2) / 5.0
    assert t_perc_1024 / max(t_perc_512, 1e-9) < 3.2


def test_route_topk_layers_exact_skip_and_speedup():
    rng = np.random.default_rng(11)
    num_layers = 24
    top_k = 4
    hiddens = [rng.normal(0.0, 1.0, size=(32, 64)).astype(np.float32) for _ in range(num_layers)]
    memory = rng.normal(0.0, 1.0, size=(16, 64)).astype(np.float32)
    router_logits = np.linspace(0.0, 1.0, num_layers)
    router_logits[[3, 10, 17, 22]] = [5.0, 4.0, 6.0, 3.5]

    calls: list[int] = []
    w_proj = rng.normal(0.0, 0.05, size=(64, 64)).astype(np.float32)

    def inject_fn(h: np.ndarray, mem: np.ndarray) -> np.ndarray:
        calls.append(1)
        scores = (h @ mem.T) / np.sqrt(64.0)
        scores = scores - scores.max(axis=-1, keepdims=True)
        probs = np.exp(scores)
        probs /= probs.sum(axis=-1, keepdims=True)
        return (probs @ mem) @ w_proj

    # Zero-init alphas -> exact identity even on selected layers, and unselected skipped.
    alphas_zero = np.zeros(num_layers, dtype=np.float64)
    outs_zero, selected = route_topk_layers_np(hiddens, memory, router_logits, alphas_zero, top_k, inject_fn)
    assert selected.tolist() == [3, 10, 17, 22]
    assert len(calls) == top_k
    for i in range(num_layers):
        assert np.allclose(outs_zero[i], hiddens[i], atol=1e-7)

    # Non-zero alphas modify only selected layers; unselected layers return exact original object.
    calls.clear()
    alphas = np.full(num_layers, 0.5, dtype=np.float64)
    outs, selected2 = route_topk_layers_np(hiddens, memory, router_logits, alphas, top_k, inject_fn)
    assert selected2.tolist() == [3, 10, 17, 22]
    assert len(calls) == top_k
    sel_set = set(selected2.tolist())
    for i in range(num_layers):
        if i not in sel_set:
            assert outs[i] is hiddens[i]
        else:
            assert float(np.max(np.abs(outs[i] - hiddens[i]))) > 1e-4

    # Timing speedup vs dense all-layer injection.
    t0 = time.perf_counter()
    for _ in range(30):
        route_topk_layers_np(hiddens, memory, router_logits, alphas, num_layers, inject_fn)
    t_dense = time.perf_counter() - t0

    t1 = time.perf_counter()
    for _ in range(30):
        route_topk_layers_np(hiddens, memory, router_logits, alphas, top_k, inject_fn)
    t_sparse = time.perf_counter() - t1

    assert t_dense / t_sparse >= 3.0, f"expected >=3x layer-routing speedup, got {t_dense / t_sparse:.2f}x"


# ---------------------------------------------------------------------------
# 3. ASHA Multi-Fidelity Sweeper, annotate_difficulty, & SelfPacedCurriculum
# ---------------------------------------------------------------------------


def test_asha_sweeper_step_reduction_and_top_config_recovery():
    sched = RungSchedule(r_min=10, r_max=90, eta=3)
    assert sched.rungs() == (10, 30, 90)

    configs = [{"id": i, "true_quality": 0.2 + 0.03 * i} for i in range(27)]
    # Plant the true best config at index 19.
    configs[19]["true_quality"] = 0.98

    def eval_fn(cfg: dict, budget: int) -> dict:
        # Monotonic learning curve approaching true_quality as budget -> 90.
        progress = 1.0 - np.exp(-budget / 25.0)
        score = float(cfg["true_quality"] * progress)
        return {"primary_score": score, "soft_tokens": 32 + cfg["id"]}

    sweeper = SuccessiveHalvingSweeper(r_min=10, r_max=90, eta=3)
    res = sweeper.run(configs, eval_fn)

    assert res["winner"]["config"]["id"] == 19
    assert res["step_reduction"] >= 3.0, f"expected >=3x step reduction, got {res['step_reduction']:.2f}x"
    assert res["total_steps"] * 3 <= res["grid_steps"]
    assert len(res["rungs"]) == 3

    # CLI parser & dry-run compatibility.
    parser = build_parser()
    args = parser.parse_args([
        "--train", "t.jsonl", "--validation", "v.jsonl",
        "--gguf", "m.gguf", "--outdir", "/tmp/out",
        "--scheduler", "asha", "--r-min", "10", "--eta", "3", "--dry-run",
    ])
    assert args.scheduler == "asha" and args.r_min == 10 and args.eta == 3

    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp) / "sweep"
        code = sweep_main([
            "--train", str(Path(tmp) / "t.jsonl"),
            "--validation", str(Path(tmp) / "v.jsonl"),
            "--gguf", str(Path(tmp) / "m.gguf"),
            "--outdir", str(out_dir),
            "--scheduler", "asha", "--r-min", "15", "--eta", "3", "--dry-run",
        ])
        assert code == 0
        plan = json.loads((out_dir / "sweep.plan.json").read_text(encoding="utf-8"))
        assert plan["scheduler"] == "asha" and plan["r_min"] == 15 and plan["eta"] == 3


def test_annotate_difficulty_and_self_paced_curriculum():
    rows = [
        {"document": "short note", "question": "q?", "response": "ok"},
        {"document": "medium text " * 20, "question": "what code?", "response": "CODE=101"},
        {"document": "dense record " * 60 + " 123 456", "question": "list all fields?",
         "response": "CODE=101; AGENT=Rin; CITY=Kyoto; DAY=5; ID=9921"},
        {"document": "tiny", "question": "yes?", "response": "yes"},
        {"document": "report " * 35, "question": "city?", "response": "CITY=Osaka; CODE=204"},
        {"document": "archive " * 80 + " 77 88 99", "question": "extract?",
         "response": "CODE=888; AGENT=Ken; CITY=Tokyo; DAY=12; KEY=4410"},
    ]
    annotated = annotate_difficulty(rows, num_buckets=3)
    assert len(annotated) == len(rows)
    # Non-destructive: original rows unchanged.
    assert "difficulty_bucket" not in rows[0]
    buckets = [r["difficulty_bucket"] for r in annotated]
    assert set(buckets) == {0, 1, 2}
    for r in annotated:
        assert 0.0 <= r["difficulty_score"] <= 1.0
    # Hardest dense rows should score higher than trivial rows.
    assert annotated[2]["difficulty_score"] > annotated[0]["difficulty_score"]
    assert annotated[5]["difficulty_bucket"] == 2
    assert annotated[3]["difficulty_bucket"] == 0

    # SelfPacedCurriculum: simplex invariants, competence gating, mastery gain.
    cur = SelfPacedCurriculum(num_buckets=3, ema_decay=0.7, mastery_threshold=0.65, min_prob=0.05)
    p0 = cur.sampling_probs()
    assert p0.shape == (3,)
    assert np.all(p0 >= 0.0) and abs(float(p0.sum()) - 1.0) < 1e-9
    # Initially only bucket 0 is unlocked, so bucket 0 holds dominant probability mass.
    assert cur.unlocked_buckets() == 1
    assert p0[0] > 0.85

    # Train bucket 0 to mastery -> unlocks bucket 1.
    for _ in range(6):
        snap = cur.update(0, 0.95)
        probs = np.asarray(snap["probs"])
        assert np.all(probs >= 0.0) and abs(float(probs.sum()) - 1.0) < 1e-9
    assert cur.mastery[0] >= 0.65
    assert cur.unlocked_buckets() == 2
    p1 = cur.sampling_probs()
    # Now bucket 1 (unmastered & unlocked) gets higher sampling weight than mastered bucket 0.
    assert p1[1] > p1[0]

    # Train bucket 1 -> mastery gain & positive velocity -> unlocks bucket 2.
    prev_m1 = cur.mastery[1]
    for _ in range(6):
        cur.update(1, 0.92)
    assert cur.mastery[1] > prev_m1 and cur.velocity[1] > 0.0
    assert cur.unlocked_buckets() == 3

    rng = np.random.default_rng(0)
    sampled = [cur.sample_bucket(rng) for _ in range(30)]
    assert all(0 <= b < 3 for b in sampled)
    st = cur.state_dict()
    assert st["unlocked_buckets"] == 3 and st["step"] == 12


# ---------------------------------------------------------------------------
# 4. Batched KV-Cached greedy_eval with Length Bucketing & EOS Compaction
# ---------------------------------------------------------------------------


class _NumpyCausalLMMock:
    """Deterministic pure-NumPy causal LM with KV cache and exact left-pad mask support.

    Each row's next token is determined solely by its non-padded token history
    (masked sum of KV keys), guaranteeing identical logits for batch_size=1 and
    left-padded batched execution with EOS compaction.
    """

    def __init__(self, vocab: int = 32, width: int = 8, eos_id: int = 1, num_layers: int = 2):
        rng = np.random.default_rng(2026)
        self.vocab = vocab
        self.width = width
        self.num_layers = num_layers
        self.config = SimpleNamespace(eos_token_id=eos_id)
        self.embed_table = rng.normal(0.0, 0.5, size=(vocab, width)).astype(np.float32)
        self.lm_head = rng.normal(0.0, 0.5, size=(width, vocab)).astype(np.float32)
        self.forward_calls = 0
        self.total_row_steps = 0

    def get_input_embeddings(self):
        def _embed(ids: np.ndarray) -> np.ndarray:
            return self.embed_table[np.asarray(ids, dtype=np.int64)]
        return _embed

    def __call__(
        self,
        inputs_embeds: np.ndarray,
        attention_mask: np.ndarray | None = None,
        past_key_values=None,
        use_cache: bool = True,
    ):
        self.forward_calls += 1
        b, s, d = inputs_embeds.shape
        self.total_row_steps += b
        # Append current inputs_embeds to per-layer KV cache (shape B, 1, T, D).
        new_k = inputs_embeds[:, None, :, :]
        new_v = inputs_embeds[:, None, :, :] * 0.5
        if past_key_values is None:
            new_past = tuple((new_k.copy(), new_v.copy()) for _ in range(self.num_layers))
        else:
            new_past = tuple(
                (
                    np.concatenate((past_key_values[i][0], new_k), axis=2),
                    np.concatenate((past_key_values[i][1], new_v), axis=2),
                )
                for i in range(self.num_layers)
            )

        # Compute deterministic masked state from non-pad positions only.
        full_k = new_past[0][0][:, 0, :, :]  # (B, T, D)
        if attention_mask is None:
            mask = np.ones((b, full_k.shape[1]), dtype=np.float32)
        else:
            mask = attention_mask.astype(np.float32)
        denom = np.maximum(mask.sum(axis=1, keepdims=True), 1.0)
        pooled = (full_k * mask[:, :, None]).sum(axis=1) / denom  # (B, D)
        # Position-dependent state for last token only (greedy_continue reads logits[:, -1]).
        step_len = mask.sum(axis=1, keepdims=True).astype(np.float32)
        last_hidden = pooled + 0.1 * inputs_embeds[:, -1, :] + 0.02 * np.sin(step_len)
        logits_last = last_hidden @ self.lm_head  # (B, V)

        # Force deterministic EOS per row based on generated length stored in step_len,
        # so rows terminate at staggered steps to exercise active-row EOS compaction.
        logits = np.zeros((b, s, self.vocab), dtype=np.float32)
        logits[:, -1, :] = logits_last
        for i in range(b):
            # Trigger EOS when the non-padded sequence reaches a row-specific hash length.
            row_sig = int(abs(round(float(pooled[i, 0]) * 100.0))) % 7
            target_eos_step = int(step_len[i, 0])
            if (target_eos_step % 9) == (row_sig + 2):
                logits[i, -1, self.config.eos_token_id] = 100.0
            else:
                logits[i, -1, self.config.eos_token_id] = -100.0

        return SimpleNamespace(logits=logits, past_key_values=new_past if use_cache else None)


def _pad_tokens_for_batches(batches: list[list[tuple[int, dict]]]) -> int:
    total_pad = 0
    for b in batches:
        lens = [len(r["document_ids"]) + len(r["question_ids"]) for _, r in b]
        m = max(lens)
        total_pad += sum(m - x for x in lens)
    return total_pad


def test_length_buckets_pad_reduction_and_select_batch_kv():
    rng = np.random.default_rng(42)
    # Skewed variable lengths from 16 to 512 tokens.
    lengths = rng.integers(16, 513, size=64).tolist()
    rows = [{"document_ids": [1] * ln, "question_ids": [2] * 8, "response": "x"} for ln in lengths]

    batch_size = 8
    unsorted_batches = [
        list(enumerate(rows))[i : i + batch_size]
        for i in range(0, len(rows), batch_size)
    ]
    sorted_buckets = make_length_buckets(rows, batch_size)

    # All original indices preserved exactly once.
    seen = sorted(idx for bucket in sorted_buckets for idx, _ in bucket)
    assert seen == list(range(len(rows)))

    pad_unsorted = _pad_tokens_for_batches(unsorted_batches)
    pad_sorted = _pad_tokens_for_batches(sorted_buckets)
    reduction = pad_unsorted / max(1, pad_sorted)
    assert reduction > 3.0, f"expected >3x pad reduction, got {reduction:.2f}x"

    # select_batch_kv on multi-layer NumPy KV cache.
    kv = tuple(
        (
            np.arange(4 * 2 * 5 * 3, dtype=np.float32).reshape(4, 2, 5, 3) + layer * 1000,
            np.arange(4 * 2 * 5 * 3, dtype=np.float32).reshape(4, 2, 5, 3) + layer * 2000,
        )
        for layer in range(3)
    )
    compacted = select_batch_kv(kv, [1, 3])
    assert len(compacted) == 3
    for layer in range(3):
        assert compacted[layer][0].shape == (2, 2, 5, 3)
        assert np.array_equal(compacted[layer][0][0], kv[layer][0][1])
        assert np.array_equal(compacted[layer][0][1], kv[layer][0][3])
        assert np.array_equal(compacted[layer][1][0], kv[layer][1][1])
        assert np.array_equal(compacted[layer][1][1], kv[layer][1][3])


def test_batched_eos_compacted_greedy_decode_bit_exact_parity():
    rng = np.random.default_rng(55)
    model_seq = _NumpyCausalLMMock(vocab=32, width=8, eos_id=1, num_layers=2)
    model_bat = _NumpyCausalLMMock(vocab=32, width=8, eos_id=1, num_layers=2)

    prefix_lens = [5, 11, 7, 15, 6, 13, 9, 14]
    prefixes = [
        rng.normal(0.0, 0.5, size=(ln, 8)).astype(np.float32)
        for ln in prefix_lens
    ]
    max_new = 16

    # Reference: batch_size=1 decode for each prefix independently.
    ref_outputs = [
        greedy_continue_batched(model_seq, [p], max_new_tokens=max_new)[0]
        for p in prefixes
    ]
    seq_calls = model_seq.forward_calls

    # Batched EOS-compacted decode over all 8 prefixes at once.
    bat_outputs = greedy_continue_batched(model_bat, prefixes, max_new_tokens=max_new)
    bat_calls = model_bat.forward_calls

    # Bit-exact token parity on every single sequence.
    assert bat_outputs == ref_outputs
    # Significant forward-pass reduction vs batch_size=1.
    assert seq_calls / bat_calls >= 3.0, (
        f"expected >=3x pass-count reduction, got {seq_calls} -> {bat_calls}"
    )
    # EOS compaction also reduces total row-steps below naive uncompacted B * bat_calls.
    assert model_bat.total_row_steps < len(prefixes) * bat_calls

    # Also verify parity when pre-populated past_key_values (KV-injection mode) is passed.
    past_len = 4
    single_pasts = [
        tuple(
            (
                rng.normal(0.0, 0.2, size=(1, 1, past_len, 8)).astype(np.float32),
                rng.normal(0.0, 0.2, size=(1, 1, past_len, 8)).astype(np.float32),
            )
            for _ in range(2)
        )
        for _ in prefixes
    ]
    batched_past = tuple(
        (
            np.concatenate([p[layer][0] for p in single_pasts], axis=0),
            np.concatenate([p[layer][1] for p in single_pasts], axis=0),
        )
        for layer in range(2)
    )
    ref_kv = [
        greedy_continue_batched(model_seq, [p], max_new_tokens=max_new, past_key_values=pkv)[0]
        for p, pkv in zip(prefixes, single_pasts)
    ]
    bat_kv = greedy_continue_batched(
        model_bat, prefixes, max_new_tokens=max_new, past_key_values=batched_past
    )
    assert bat_kv == ref_kv
