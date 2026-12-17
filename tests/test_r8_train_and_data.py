"""Round 8 Track 3 tests: train_encoder, train_icae, data pipeline, calibration_data, make_corpus.

Runs cleanly without torch, transformers, or gguf installed.
"""
from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import calibration_data
from data import make_corpus
from photon_adapter.data import (
    LengthBucketSampler,
    clear_jsonl_cache,
    iter_jsonl,
    length_bucket_batches,
    load_jsonl,
    split_prompt_sets,
)
from photon_adapter.train_encoder import (
    BoundedTensorCache as EncoderTensorCache,
    main as train_encoder_main,
)
from photon_adapter.train_icae import (
    BoundedTensorCache as IcaeTensorCache,
    main as train_icae_main,
)


# ---------------------------------------------------------------------------
# 1. LengthBucketSampler & length-bucketed batching
# ---------------------------------------------------------------------------

def _total_padded_tokens(lengths: list[int], batches: list[list[int]]) -> int:
    return sum(max(lengths[i] for i in batch) * len(batch) for batch in batches if batch)


def test_length_bucket_sampler_cuts_padding_and_is_deterministic():
    rng = random.Random(42)
    # Realistic skewed sequence lengths (bimodal / log-normal 64..2048 tokens)
    lengths = [
        min(2048, max(64, int(rng.lognormvariate(5.6, 0.9))))
        for _ in range(1024)
    ]
    batch_size = 16

    # Unbucketed random batching baseline
    unbucketed_idx = list(range(len(lengths)))
    random.Random(123).shuffle(unbucketed_idx)
    unbucketed_batches = [
        unbucketed_idx[i : i + batch_size]
        for i in range(0, len(unbucketed_idx), batch_size)
    ]
    baseline_padded = _total_padded_tokens(lengths, unbucketed_batches)

    # Length-bucketed sampler
    sampler_a = LengthBucketSampler(lengths, batch_size, seed=123, mega_batch_mult=50, epoch=0)
    sampler_b = LengthBucketSampler(lengths, batch_size, seed=123, mega_batch_mult=50, epoch=0)
    batches_a = list(sampler_a)
    batches_b = list(sampler_b)

    assert len(sampler_a) == len(batches_a) == len(lengths) // batch_size
    assert batches_a == batches_b  # deterministic for identical (seed, epoch)

    # Covers every sample index exactly once per epoch
    flat = [idx for batch in batches_a for idx in batch]
    assert len(flat) == len(lengths)
    assert sorted(flat) == list(range(len(lengths)))

    # Different epoch produces a different batch order while still covering every sample once
    sampler_a.set_epoch(1)
    batches_epoch1 = list(sampler_a)
    assert batches_epoch1 != batches_a
    assert sorted(idx for batch in batches_epoch1 for idx in batch) == list(range(len(lengths)))

    bucketed_padded = _total_padded_tokens(lengths, batches_a)
    reduction_pct = (1.0 - bucketed_padded / baseline_padded) * 100.0
    assert reduction_pct > 30.0, f"expected >30% padding reduction, got {reduction_pct:.2f}%"


def test_length_bucket_batches_helper_and_drop_last():
    rows = [{"ids": list(range(32 + (i * 97) % 512)), "idx": i} for i in range(53)]
    batches_keep = length_bucket_batches(rows, batch_size=8, seed=7, drop_last=False)
    assert sum(len(b) for b in batches_keep) == 53
    assert sorted(r["idx"] for b in batches_keep for r in b) == list(range(53))

    batches_drop = length_bucket_batches(rows, batch_size=8, seed=7, drop_last=True)
    assert len(batches_drop) == 53 // 8
    assert all(len(b) == 8 for b in batches_drop)


# ---------------------------------------------------------------------------
# 2. photon_adapter/data.py & calibration_data.py loading, caching & speedup
# ---------------------------------------------------------------------------

def test_data_jsonl_streaming_cache_invalidation_and_speedup(tmp_path: Path):
    clear_jsonl_cache()
    jsonl_path = tmp_path / "dataset.jsonl"
    # Build a moderately sized JSONL file (3,000 rows) to benchmark cold vs cached reads
    rows_raw = [
        json.dumps({
            "document": f"Document {i}: " + ("alpha beta gamma delta " * 12),
            "question": f"What is id {i}?",
            "response": str(i),
            "fact_lines": [f"Fact {i}"],
        })
        for i in range(3000)
    ]
    jsonl_path.write_text("\n".join(rows_raw) + "\n", encoding="utf-8")

    # Streaming generator matches load_jsonl
    streamed = list(iter_jsonl(jsonl_path))
    assert len(streamed) == 3000
    assert streamed[0]["response"] == "0"
    assert streamed[0]["fact_lines"] == ["Fact 0"]

    t0 = time.perf_counter()
    cold = load_jsonl(jsonl_path, use_cache=True)
    t_cold = time.perf_counter() - t0
    assert len(cold) == 3000

    # Mutating returned row must not corrupt cache
    cold[0]["_fact_ids"] = [1, 2, 3]
    cold[0]["response"] = "MUTATED"

    t1 = time.perf_counter()
    warm = load_jsonl(jsonl_path, use_cache=True)
    t_warm = time.perf_counter() - t1
    assert warm[0]["response"] == "0"
    assert "_fact_ids" not in warm[0]
    assert t_warm < t_cold

    # Modifying file on disk invalidates stat-keyed cache
    rows_raw.append(json.dumps({"document": "extra doc", "question": "q?", "response": "3000"}))
    jsonl_path.write_text("\n".join(rows_raw) + "\n", encoding="utf-8")
    os.utime(jsonl_path, ns=(time.time_ns() + 1_000_000, time.time_ns() + 1_000_000))
    reloaded = load_jsonl(jsonl_path, use_cache=True)
    assert len(reloaded) == 3001


def test_calibration_data_examples_and_encode_caching(tmp_path: Path, monkeypatch):
    calibration_data.clear_caches()
    cal_path = tmp_path / "cal.jsonl"
    cal_rows = [
        json.dumps({"prompt": f"Prompt {i}: " + ("word " * 25), "response": f"ans-{i}"})
        for i in range(2000)
    ]
    cal_path.write_text("\n".join(cal_rows) + "\n", encoding="utf-8")

    t0 = time.perf_counter()
    cold = calibration_data.examples(cal_path, use_cache=True)
    t_cold = time.perf_counter() - t0
    assert len(cold) == 2000

    cold[0]["prompt"] = "MUTATED"
    t1 = time.perf_counter()
    warm = calibration_data.examples(cal_path, use_cache=True)
    t_warm = time.perf_counter() - t1
    assert warm[0]["prompt"].startswith("Prompt 0:")
    assert t_warm < t_cold

    # Test encode_examples deduplication + caching without spawning a real native binary
    worker = tmp_path / "fake-worker"
    worker.write_text("", encoding="utf-8")
    source = tmp_path / "fake.gguf"
    source.write_text("gguf", encoding="utf-8")

    calls = []

    def fake_run(cmd, *, input, encoding, capture_output, timeout, env):
        lines = [json.loads(line) for line in input.splitlines() if line.strip()]
        calls.append(len(lines))
        out_lines = [
            json.dumps({"ids": [1, 2, 3, 4, 5], "prompt_tokens": 3})
            for _ in lines
        ]
        return subprocess.CompletedProcess(cmd, 0, stdout="\n".join(out_lines) + "\n", stderr="")

    monkeypatch.setattr(calibration_data.subprocess, "run", fake_run)

    # 6 rows with only 2 unique pairs -> subprocess should only tokenize 2 rows!
    dup_rows = [
        {"prompt": "p1", "response": "r1"},
        {"prompt": "p2", "response": "r2"},
        {"prompt": "p1", "response": "r1"},
        {"prompt": "p2", "response": "r2"},
        {"prompt": "p1", "response": "r1"},
        {"prompt": "p2", "response": "r2"},
    ]
    res1 = calibration_data.tokenize(worker, source, dup_rows, maximum=16, chunk=2)
    assert len(res1) == 6
    assert calls == [2]

    # Second identical call hits _TOKENIZE_CACHE -> 0 additional subprocess calls
    res2 = calibration_data.tokenize(worker, source, dup_rows, maximum=16, chunk=2)
    assert res2 == res1
    assert calls == [2]


# ---------------------------------------------------------------------------
# 3. data/make_corpus.py validity & buffered streaming throughput
# ---------------------------------------------------------------------------

def _reference_filler_lines(n: int, seed: int) -> list[str]:
    rows = []
    for i in range(n):
        city = make_corpus.CITIES[(seed + i) % len(make_corpus.CITIES)]
        agent = make_corpus.AGENTS[(seed * 3 + i) % len(make_corpus.AGENTS)]
        product = make_corpus.PRODUCTS[(seed + 2 * i) % len(make_corpus.PRODUCTS)]
        rows.append(
            f"Log {i:03d}: agent {agent} checked a {product} at depot {city}; "
            f"status=ok batch={(seed + i) % 97}."
        )
    return rows


def test_make_corpus_output_validity_and_streaming_throughput(tmp_path: Path):
    # Byte-for-byte parity on filler_lines across short and >128 line counts
    for n in (10, 25, 140):
        for seed in (0, 17, 101, 260, 513):
            assert make_corpus.filler_lines(n, seed) == _reference_filler_lines(n, seed)

    # Default corpus write & load_jsonl + split_prompt_sets validation
    out_dir = tmp_path / "corpus_default"
    summary = make_corpus.write_corpus_streaming(out_dir)
    assert summary["total"] == 180
    assert summary["train"] == 144
    assert summary["val"] == 36
    assert (out_dir / "train.jsonl").exists()
    assert (out_dir / "val.jsonl").exists()

    clear_jsonl_cache()
    train_rows = load_jsonl(out_dir / "train.jsonl")
    val_rows = load_jsonl(out_dir / "val.jsonl")
    assert len(train_rows) == 144
    assert len(val_rows) == 36
    split_prompt_sets(train_rows, val_rows)

    # Scaled streaming throughput check (20x = 3,600 docs)
    scaled_dir = tmp_path / "corpus_scaled"
    t0 = time.perf_counter()
    scaled_summary = make_corpus.write_corpus_streaming(scaled_dir, make_corpus.iter_rows(scale=20))
    elapsed = time.perf_counter() - t0
    assert scaled_summary["total"] == 3600
    assert scaled_summary["train"] == 2880
    assert scaled_summary["val"] == 720
    assert elapsed < 5.0  # fast single-pass buffered streaming


# ---------------------------------------------------------------------------
# 4. BoundedTensorCache behavior & AST/source checks on train_encoder / train_icae
# ---------------------------------------------------------------------------

class _FakeTensor:
    """Minimal tensor double to test BoundedTensorCache without torch."""

    def __init__(self, arr: np.ndarray, device: str = "cuda", pinned: bool = False):
        self.arr = arr
        self.device = device
        self.pinned = pinned

    def detach(self):
        return self

    def numel(self) -> int:
        return int(self.arr.size)

    def element_size(self) -> int:
        return int(self.arr.dtype.itemsize)

    def to(self, device=None, dtype=None, non_blocking=False):
        arr = self.arr.astype(dtype) if dtype is not None else self.arr
        dev = str(device) if device is not None else self.device
        return _FakeTensor(arr, device=dev, pinned=self.pinned)

    def cpu(self):
        return _FakeTensor(self.arr, device="cpu", pinned=self.pinned)

    def pin_memory(self):
        return _FakeTensor(self.arr, device=self.device, pinned=True)


@pytest.mark.parametrize("cache_cls", [EncoderTensorCache, IcaeTensorCache])
def test_bounded_tensor_cache_fp16_pinning_and_lru_eviction(cache_cls):
    # Each fp32 (16, 16) tensor is 1024 bytes; cast to fp16 -> 512 bytes (2x savings).
    cache = cache_cls(max_bytes=1024, pin_memory=True)
    t1 = _FakeTensor(np.ones((16, 16), dtype=np.float32))
    t2 = _FakeTensor(np.ones((16, 16), dtype=np.float32) * 2)
    t3 = _FakeTensor(np.ones((16, 16), dtype=np.float32) * 3)

    cache.put("k1", t1, cache_dtype=np.float16)
    cache.put("k2", t2, cache_dtype=np.float16)
    assert len(cache) == 2
    assert cache.current_bytes == 1024  # 2 * 512 bytes (2x smaller than FP32)
    assert cache._entries["k1"].pinned is True
    assert cache._entries["k1"].device == "cpu"
    assert cache._entries["k1"].arr.dtype == np.float16

    # Touch k1 so k2 becomes LRU
    got = cache.get("k1")
    assert got is not None and cache.hits == 1

    # Inserting k3 must evict k2 and keep current_bytes <= max_bytes
    cache.put("k3", t3, cache_dtype=np.float16)
    assert cache.current_bytes <= 1024
    assert cache.evictions == 1
    assert cache.get("k2") is None
    assert cache.get("k1") is not None
    assert cache.get("k3") is not None


@pytest.mark.parametrize(
    "rel_path",
    ["photon_adapter/train_encoder.py", "photon_adapter/train_icae.py"],
)
def test_trainer_ast_optimizations(rel_path: str):
    source = (ROOT / rel_path).read_text(encoding="utf-8")
    tree = ast.parse(source)

    # 1. optimizer.zero_grad(set_to_none=True)
    zero_grad_calls = []
    fused_adamw_calls = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr == "zero_grad":
                kw = {k.arg: k.value for k in node.keywords}
                has_set_to_none = (
                    "set_to_none" in kw
                    and isinstance(kw["set_to_none"], ast.Constant)
                    and kw["set_to_none"].value is True
                )
                zero_grad_calls.append(has_set_to_none)
            if node.func.attr == "AdamW":
                kw = {k.arg: k.value for k in node.keywords}
                if (
                    "fused" in kw
                    and isinstance(kw["fused"], ast.Constant)
                    and kw["fused"].value is True
                ):
                    fused_adamw_calls.append(node)

    assert zero_grad_calls and all(zero_grad_calls), (
        f"{rel_path}: every optimizer.zero_grad() must pass set_to_none=True"
    )
    assert fused_adamw_calls, f"{rel_path}: expected AdamW(..., fused=True) with CUDA guard"
    assert '"cuda"' in source or "'cuda'" in source

    # 2. Bounded FP16/BF16 CPU pinned cache present
    class_names = {n.name for n in ast.walk(tree) if isinstance(n, ast.ClassDef)}
    assert "BoundedTensorCache" in class_names
    assert "pin_memory" in source
    assert "float16" in source and "bfloat16" in source

    # 3. No per-micro-step `if not torch.isfinite(loss):` directly in the step loop
    assert "if not torch.isfinite(loss):" not in source


def test_trainers_dry_run_cli_backward_compat(tmp_path: Path):
    train_p = tmp_path / "train.jsonl"
    val_p = tmp_path / "val.jsonl"
    train_p.write_text(
        json.dumps({"document": "doc1 " * 40, "question": "q1?", "response": "a1"}) + "\n",
        encoding="utf-8",
    )
    val_p.write_text(
        json.dumps({"document": "doc2 " * 40, "question": "q2?", "response": "a2"}) + "\n",
        encoding="utf-8",
    )
    out_enc = tmp_path / "enc.json"
    assert train_encoder_main([
        "--train", str(train_p), "--validation", str(val_p),
        "--gguf", str(tmp_path / "missing.gguf"),
        "--output", str(out_enc), "--dry-run", "--steps", "10",
    ]) == 0
    assert json.loads(out_enc.read_text(encoding="utf-8"))["status"] == "dry_run"

    out_icae = tmp_path / "icae.pt"
    assert train_icae_main([
        "--train", str(train_p), "--validation", str(val_p),
        "--gguf", str(tmp_path / "missing.gguf"),
        "--output", str(out_icae), "--dry-run",
    ]) == 0
    assert json.loads(out_icae.with_suffix(".plan.json").read_text(encoding="utf-8"))["mode"] == "icae_p0"
