"""Verification and benchmarks for Track 5: lazy CLI/GGUF KV reader, calibrate.py, calibrate_native.py."""
import ast
import io
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
import time
from unittest.mock import patch

import numpy as np
import pytest

import calibrate_native
import photon

ROOT = Path(__file__).resolve().parents[1]

# GGUF metadata value types
T_UINT8 = 0
T_INT8 = 1
T_UINT16 = 2
T_INT16 = 3
T_UINT32 = 4
T_INT32 = 5
T_FLOAT32 = 6
T_BOOL = 7
T_STRING = 8
T_ARRAY = 9
T_UINT64 = 10
T_INT64 = 11
T_FLOAT64 = 12


def _pack_string(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _pack_value(vtype: int, val) -> bytes:
    fmt_map = {
        T_UINT8: "<B",
        T_INT8: "<b",
        T_UINT16: "<H",
        T_INT16: "<h",
        T_UINT32: "<I",
        T_INT32: "<i",
        T_FLOAT32: "<f",
        T_BOOL: "<B",
        T_UINT64: "<Q",
        T_INT64: "<q",
        T_FLOAT64: "<d",
    }
    if vtype in fmt_map:
        return struct.pack(fmt_map[vtype], int(val) if vtype == T_BOOL else val)
    if vtype == T_STRING:
        return _pack_string(val)
    if vtype == T_ARRAY:
        elem_type, items = val
        buf = bytearray(struct.pack("<IQ", elem_type, len(items)))
        for item in items:
            buf.extend(_pack_value(elem_type, item))
        return bytes(buf)
    raise ValueError(f"unknown type {vtype}")


def _write_synthetic_gguf(path: Path, version: int, kvs: list[tuple[str, int, object]], tensor_count: int = 12):
    buf = bytearray()
    buf.extend(b"GGUF")
    buf.extend(struct.pack("<IQQ", version, tensor_count, len(kvs)))
    for key, vtype, val in kvs:
        buf.extend(_pack_string(key))
        buf.extend(struct.pack("<I", vtype))
        buf.extend(_pack_value(vtype, val))
    # Append fake trailing tensor info / payload bytes that must never be parsed by KV reader.
    buf.extend(b"\xde\xad\xbe\xef" * 1024)
    path.write_bytes(bytes(buf))


@pytest.mark.parametrize("version", [2, 3])
def test_stdlib_gguf_kv_reader_all_types_and_chat_template(tmp_path, version):
    template = "{{ bos_token }}{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}assistant: "
    kvs = [
        ("general.architecture", T_STRING, "llama"),
        ("test.u8", T_UINT8, 250),
        ("test.i8", T_INT8, -42),
        ("test.u16", T_UINT16, 65000),
        ("test.i16", T_INT16, -12345),
        ("test.u32", T_UINT32, 3_000_000_000),
        ("test.i32", T_INT32, -1_000_000_000),
        ("test.f32", T_FLOAT32, 3.25),
        ("test.bool_true", T_BOOL, True),
        ("test.bool_false", T_BOOL, False),
        ("test.u64", T_UINT64, 1 << 50),
        ("test.i64", T_INT64, -(1 << 49)),
        ("test.f64", T_FLOAT64, 2.718281828459045),
        ("test.arr_i32", T_ARRAY, (T_INT32, [1, -2, 3, -4])),
        ("test.arr_bool", T_ARRAY, (T_BOOL, [True, False, True])),
        ("test.arr_nested", T_ARRAY, (T_ARRAY, [(T_UINT16, [10, 20]), (T_UINT16, [30])])),
        ("tokenizer.ggml.tokens", T_ARRAY, (T_STRING, ["<unk>", "<s>", "</s>", "hello", "world"])),
        ("tokenizer.ggml.bos_token_id", T_UINT32, 1),
        ("tokenizer.ggml.eos_token_id", T_UINT32, 2),
        ("tokenizer.chat_template", T_STRING, template),
    ]
    gguf_path = tmp_path / f"synthetic_v{version}.gguf"
    _write_synthetic_gguf(gguf_path, version, kvs)

    all_meta = photon.read_gguf_kv(gguf_path)
    assert all_meta["general.architecture"] == "llama"
    assert all_meta["test.u8"] == 250
    assert all_meta["test.i8"] == -42
    assert all_meta["test.u16"] == 65000
    assert all_meta["test.i16"] == -12345
    assert all_meta["test.u32"] == 3_000_000_000
    assert all_meta["test.i32"] == -1_000_000_000
    assert math.isclose(all_meta["test.f32"], 3.25, rel_tol=1e-6)
    assert all_meta["test.bool_true"] is True
    assert all_meta["test.bool_false"] is False
    assert all_meta["test.u64"] == (1 << 50)
    assert all_meta["test.i64"] == -(1 << 49)
    assert math.isclose(all_meta["test.f64"], 2.718281828459045, rel_tol=1e-12)
    assert all_meta["test.arr_i32"] == [1, -2, 3, -4]
    assert all_meta["test.arr_bool"] == [True, False, True]
    assert all_meta["test.arr_nested"] == [[10, 20], [30]]
    assert all_meta["tokenizer.chat_template"] == template

    # Selective read + selective array index extraction
    sel = photon.read_gguf_kv(
        gguf_path,
        keys={"tokenizer.chat_template", "tokenizer.ggml.tokens"},
        array_indices={"tokenizer.ggml.tokens": {1, 4}},
    )
    assert sel["tokenizer.chat_template"] == template
    assert sel["tokenizer.ggml.tokens"] == {1: "<s>", 4: "world"}

    # Full chat_template rendering without gguf or numpy
    render = photon.chat_template(gguf_path)
    assert render is not None
    rendered = render([{"role": "user", "content": "hi"}])
    assert rendered == "<s>user: hi\nassistant: "


def test_stdlib_gguf_kv_reader_benchmark(tmp_path):
    """Benchmark selective GGUF KV parse time with a 32k-token vocab array."""
    vocab_size = 32_000
    tokens = [f"tok_{i}" for i in range(vocab_size)]
    scores = [float(i) * 0.001 for i in range(vocab_size)]
    template = "{% for m in messages %}{{ m.content }}{% endfor %}"
    kvs = [
        ("general.architecture", T_STRING, "qwen2"),
        ("tokenizer.ggml.scores", T_ARRAY, (T_FLOAT32, scores)),
        ("tokenizer.ggml.tokens", T_ARRAY, (T_STRING, tokens)),
        ("tokenizer.chat_template", T_STRING, template),
    ]
    gguf_path = tmp_path / "bench_32k.gguf"
    _write_synthetic_gguf(gguf_path, 3, kvs)

    t0 = time.perf_counter()
    full_meta = photon.read_gguf_kv(gguf_path)
    full_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    sel_meta = photon.read_gguf_kv(gguf_path, keys={"general.architecture", "tokenizer.chat_template"})
    sel_ms = (time.perf_counter() - t1) * 1000.0

    assert sel_meta["tokenizer.chat_template"] == template
    assert full_meta["tokenizer.chat_template"] == template
    # Selective reader must skip 32k vocab strings & scores rapidly (<100ms even on slow CPU).
    assert sel_ms < 100.0
    print(f"[BENCH] GGUF 32k KV parse: full={full_ms:.2f}ms selective={sel_ms:.2f}ms")


def test_photon_cold_import_lazy_and_fast():
    code = (
        "import sys, time; t0 = time.perf_counter(); import photon; "
        "dt = (time.perf_counter() - t0) * 1000.0; "
        "loaded = {m for m in ('numpy', 'gguf', 'jinja2', 'converter', 'torch') if m in sys.modules}; "
        "print(f'{dt:.3f}|{sorted(loaded)}')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    ms_str, loaded_str = proc.stdout.strip().split("|", 1)
    assert loaded_str == "[]", f"Unexpected eager imports on cold photon import: {loaded_str}"
    print(f"[BENCH] photon cold import: {float(ms_str):.2f}ms (eager heavy imports: {loaded_str})")


def test_photon_ipc_sends_continue_before_stdout_print(tmp_path):
    events = []

    class FakeStdin:
        def write(self, data):
            if data == "continue\n":
                events.append(("stdin_continue", data))

        def flush(self):
            if events and events[-1][0] == "stdin_continue":
                events.append(("stdin_flush", None))

        def close(self):
            pass

    responses = [
        json.dumps({"ready": True}) + "\n",
        json.dumps({"piece": list(b"Hello")}) + "\n",
        json.dumps({"piece": list(b" world")}) + "\n",
        json.dumps({"tokens": 2, "text": "Hello world"}) + "\n",
    ]

    class FakeProc:
        def __init__(self, *args, **kwargs):
            self.stdin = FakeStdin()
            self.stdout = io.StringIO("".join(responses))

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def wait(self, timeout=None):
            return 0

    real_print = print

    def tracking_print(*args, **kwargs):
        text = " ".join(str(a) for a in args)
        if text in ("Hello", " world"):
            events.append(("stdout_print", text))
        return real_print(*args, **kwargs)

    worker = tmp_path / "photon-core"
    worker.write_text("")
    with patch.object(photon.subprocess, "Popen", FakeProc), patch("builtins.print", side_effect=tracking_print):
        photon.chat(worker, {}, 1024, "cpu", 1, 16, "hi", None, [])

    # Verify exact pipelined order for each streamed piece:
    # stdin_continue -> stdin_flush -> stdout_print
    assert events == [
        ("stdin_continue", "continue\n"),
        ("stdin_flush", None),
        ("stdout_print", "Hello"),
        ("stdin_continue", "continue\n"),
        ("stdin_flush", None),
        ("stdout_print", " world"),
    ]


def test_calibrate_native_subspace_spsa_quadratic_and_cosine():
    rng = np.random.default_rng(7)
    n_emb, width, prefix, sub_dim = 128, 64, 4, 8
    # Low-rank structured embeddings
    factors = rng.standard_normal((n_emb, sub_dim))
    true_basis_raw = rng.standard_normal((sub_dim, width))
    embeddings = (factors @ true_basis_raw).astype(np.float32)

    basis = calibrate_native.build_embedding_subspace(embeddings, sub_dim, seed=42)
    assert basis.shape == (sub_dim, width)
    gram = basis.astype(np.float64) @ basis.astype(np.float64).T
    assert np.allclose(gram, np.eye(sub_dim), atol=1e-5)

    # 1) Quadratic target in embedding subspace
    z_star = rng.standard_normal((prefix, sub_dim)) * 0.5
    b_star = (z_star @ basis).astype(np.float32)
    init_bias = np.zeros((prefix, width), dtype=np.float32)

    def quad_obj(b):
        diff = b.astype(np.float64) - b_star.astype(np.float64)
        return float(np.mean(diff * diff))

    best_b, best_loss, stats = calibrate_native.subspace_spsa_optimize(
        quad_obj, init_bias, basis, steps=160, lr=3.5, eps=0.03, lr_decay=0.99, seed=11
    )
    quad_reduction = 1.0 - (best_loss / stats["initial_loss"])
    assert quad_reduction > 0.90, f"Expected >90% quadratic loss reduction, got {quad_reduction:.2%}"

    # 2) Cosine-distance target in embedding subspace
    target_norm = np.linalg.norm(b_star.astype(np.float64))

    def cosine_obj(b):
        b64 = b.astype(np.float64)
        denom = max(1e-8, float(np.linalg.norm(b64)) * target_norm)
        return 1.0 - float(np.sum(b64 * b_star.astype(np.float64))) / denom

    cos_init = ((rng.standard_normal((prefix, sub_dim)) * 0.2) @ basis).astype(np.float32)
    _, cos_best, cos_stats = calibrate_native.subspace_spsa_optimize(
        cosine_obj, cos_init,
        basis, steps=240, lr=0.25, eps=0.02, lr_decay=0.992, seed=19
    )
    cos_reduction = 1.0 - (cos_best / cos_stats["initial_loss"])
    assert cos_reduction > 0.90, f"Expected >90% cosine loss reduction, got {cos_reduction:.2%}"
    print(
        f"[BENCH] Subspace SPSA: quad_reduction={quad_reduction:.2%} "
        f"cosine_reduction={cos_reduction:.2%} (evals={stats['evals']})"
    )


def test_calibrate_native_facility_location_coreset_covers_clusters():
    rng = np.random.default_rng(123)
    n_clusters = 5
    per_cluster = 12
    dim = 16
    centers = np.eye(n_clusters, dim, dtype=np.float64) * 5.0
    features = []
    labels = []
    for c in range(n_clusters):
        pts = centers[c] + rng.normal(0.0, 0.15, size=(per_cluster, dim))
        features.append(pts)
        labels.extend([c] * per_cluster)
    X = np.vstack(features)

    selected = calibrate_native.select_facility_location_coreset(X, budget=n_clusters, metric="cosine")
    assert len(selected) == n_clusters
    assert len(set(selected)) == n_clusters
    covered_clusters = {labels[i] for i in selected}
    assert len(covered_clusters) == n_clusters, f"Expected all {n_clusters} clusters covered, got {covered_clusters}"

    # Also test RBF metric and prompt_feature_matrix helper
    selected_rbf = calibrate_native.select_facility_location_coreset(X, budget=n_clusters, metric="rbf")
    assert len({labels[i] for i in selected_rbf}) == n_clusters

    rows = [{"ids": [1, 2, 3, 4], "prompt_tokens": 3}, {"ids": [10, 11, 12], "prompt_tokens": 2}]
    mat = calibrate_native.prompt_feature_matrix(rows, dim=32)
    assert mat.shape == (2, 32)


def test_calibrate_native_empirical_bernstein_racing_prunes_dominated_arms():
    rng = np.random.default_rng(42)
    n_items = 80
    # 1 clearly optimal arm + 5 dominated arms with small noise
    true_means = [1.20, 2.40, 2.80, 3.10, 3.50, 4.00]
    noise = rng.normal(0.0, 0.08, size=(len(true_means), n_items))
    table = {arm_idx: true_means[arm_idx] + noise[arm_idx] for arm_idx in range(len(true_means))}

    candidates = list(range(len(true_means)))
    best, stats = calibrate_native.empirical_bernstein_race(
        candidates,
        lambda cand, idx: float(table[cand][idx]),
        n_items,
        delta=0.05,
        min_samples=4,
        batch_size=2,
        value_range=None,
    )
    assert best == 0
    assert len(stats["pruned_arms"]) >= 4
    assert stats["eval_reduction"] > 0.50, f"Expected >50% eval reduction, got {stats['eval_reduction']:.2%}"
    print(
        f"[BENCH] Empirical-Bernstein racing: evals={stats['total_evals']}/{stats['full_evals']} "
        f"(reduction={stats['eval_reduction']:.1%}, pruned={len(stats['pruned_arms'])}/5)"
    )


def test_calibrate_py_ast_cuda_fused_pin_memory_and_isfinite_gating():
    source = (ROOT / "calibrate.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    funcs = {node.name: node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}

    # 1) _make_adamw uses fused=True on CUDA with try/except fallback
    assert "_make_adamw" in funcs
    make_adamw_src = ast.get_source_segment(source, funcs["_make_adamw"])
    assert "fused=True" in make_adamw_src
    assert '"cuda"' in make_adamw_src or "'cuda'" in make_adamw_src
    has_try = any(isinstance(n, ast.Try) for n in ast.walk(funcs["_make_adamw"]))
    assert has_try, "_make_adamw must guard fused=True with try/except fallback"

    # 2) pin_memory is enabled for CUDA host-to-GPU transfers
    assert "pin_memory" in ast.get_source_segment(source, funcs["teacher_targets"])
    assert "pin_memory" in ast.get_source_segment(source, funcs["cache_mtp_teacher_logits"])
    assert "non_blocking=True" in ast.get_source_segment(source, funcs["nll"])

    # 3) Single causal coarse pass & gain-sweep caching helpers exist and are wired
    assert "_rollover_schedule" in funcs
    assert "_coarse_parents" in funcs
    assert "evaluate_gain_sweep" in funcs
    assert "_coarse_parents(" in ast.get_source_segment(source, funcs["nll"])
    assert "_coarse_parents(" in ast.get_source_segment(source, funcs["collect_mtp_samples"])
    assert "evaluate_gain_sweep(" in ast.get_source_segment(source, funcs["train"])

    # 4) Response-vs-tail KL decomposition is present in nll() and train()
    nll_src = ast.get_source_segment(source, funcs["nll"])
    assert "tail_kl_weight" in nll_src and "response_kl_weight" in nll_src
    train_src = ast.get_source_segment(source, funcs["train"])
    assert "train_kl_tail_final" in train_src and "train_kl_response_final" in train_src

    # 5) torch.isfinite(loss) inside training loops is gated by log_every (never bare in loop body)
    for fn_name in ("train", "train_mtp"):
        fn_node = funcs[fn_name]
        fn_src = ast.get_source_segment(source, fn_node)
        assert "log_every" in fn_src, f"{fn_name} must define log_every gating"
        for node in ast.walk(fn_node):
            if isinstance(node, ast.For):
                for stmt in node.body:
                    # Direct top-level `if not torch.isfinite(loss):` in the for-loop body is forbidden;
                    # it must be nested inside a `log_every` / `is_log_step` guard.
                    if isinstance(stmt, ast.If):
                        test_src = ast.get_source_segment(source, stmt.test)
                        assert "isfinite(loss)" not in test_src, (
                            f"Un-gated torch.isfinite(loss) directly in {fn_name} loop: {test_src}"
                        )
