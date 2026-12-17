"""Round 8 Track 5 tests: cached config, O(1) guardrails, fast mock backend, and benchmark helpers."""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hpc_agent.backends.base import JobSpec, JobState
from hpc_agent.backends.mock import MockBackend
from hpc_agent.config import (
    GuardrailConfig,
    clear_config_cache,
    get_config_cache_stats,
    load_config,
)
from hpc_agent.guardrails import GuardrailError, Guardrails, scan_trials_full
from hpc_agent.sims.toy_ode import run_toy_ode
from tests import adapter_bench, hiergen_buffers, summary_ablation


# ---------------------------------------------------------------------------
# 1. hpc_agent/config.py: mtime-keyed cache hit, invalidation, isolation & speedup
# ---------------------------------------------------------------------------

def test_config_cache_hit_isolation_and_invalidation(tmp_path: Path):
    clear_config_cache()
    cfg_path = tmp_path / "hpc.json"
    cfg_path.write_text(
        json.dumps({
            "backend": "mock",
            "max_agent_steps": 12,
            "seed": 7,
            "guardrails": {"max_jobs": 50, "dry_run": False},
        }),
        encoding="utf-8",
    )

    c1 = load_config(cfg_path)
    stats1 = get_config_cache_stats()
    assert stats1["misses"] == 1
    assert stats1["hits"] == 0
    assert c1.max_agent_steps == 12
    assert c1.guardrails.max_jobs == 50

    # Mutate returned instance and apply overrides — must not pollute cache.
    c1.max_agent_steps = 999
    c1.guardrails.dry_run = True
    c2 = load_config(cfg_path, dry_run=True, seed=42)
    stats2 = get_config_cache_stats()
    assert stats2["misses"] == 1
    assert stats2["hits"] == 1
    assert c2.max_agent_steps == 12
    assert c2.seed == 42
    assert c2.guardrails.dry_run is True

    c3 = load_config(cfg_path)
    assert c3.seed == 7
    assert c3.guardrails.dry_run is False
    assert get_config_cache_stats()["hits"] == 2

    # Rewrite file with new content and bumped mtime -> cache invalidation.
    cfg_path.write_text(
        json.dumps({
            "backend": "slurm_ssh",
            "max_agent_steps": 24,
            "seed": 99,
            "guardrails": {"max_jobs": 100, "dry_run": True},
        }),
        encoding="utf-8",
    )
    st = os.stat(cfg_path)
    os.utime(cfg_path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))

    c4 = load_config(cfg_path)
    assert c4.backend == "slurm_ssh"
    assert c4.max_agent_steps == 24
    assert c4.guardrails.max_jobs == 100
    assert c4.guardrails.dry_run is True
    assert get_config_cache_stats()["misses"] == 2


def test_config_cache_speedup(tmp_path: Path):
    cfg_path = tmp_path / "bench_hpc.json"
    cfg_path.write_text(
        json.dumps({
            "backend": "mock",
            "goal": "minimize residual",
            "max_agent_steps": 16,
            "guardrails": {
                "max_jobs": 100,
                "max_concurrent_jobs": 4,
                "max_node_hours": 10.0,
                "allowed_templates": ["toy_ode", "generic_sbatch"],
            },
            "ssh": {"host": "login.example", "user": "researcher", "extra_sbatch": ["--qos=normal"]},
        }),
        encoding="utf-8",
    )
    n_iters = 500

    t0 = time.perf_counter_ns()
    for _ in range(n_iters):
        clear_config_cache()
        load_config(cfg_path)
    uncached_ns = time.perf_counter_ns() - t0

    clear_config_cache()
    load_config(cfg_path)  # warm cache
    t1 = time.perf_counter_ns()
    for _ in range(n_iters):
        load_config(cfg_path)
    cached_ns = time.perf_counter_ns() - t1

    assert get_config_cache_stats()["hits"] == n_iters
    assert cached_ns < uncached_ns


# ---------------------------------------------------------------------------
# 2. hpc_agent/guardrails.py: precompiled patterns, exact O(1) parity & 10k speedup
# ---------------------------------------------------------------------------

def test_guardrails_precompiled_script_and_template_checks():
    g = Guardrails(GuardrailConfig(allowed_templates=("toy_ode", "generic_sbatch")))
    g.check_template("toy_ode")
    with pytest.raises(GuardrailError):
        g.check_template("unknown_tpl")

    g.check_script("#!/bin/bash\n./solve_ode --params params.json\n")
    with pytest.raises(GuardrailError):
        g.check_script("echo ok; rm -rf /")
    with pytest.raises(GuardrailError):
        g.check_script("dd if=/dev/zero of=/dev/sda")


def test_guardrails_incremental_matches_full_scan_exact_and_10k_speedup():
    n_trials = 10_000
    trials: list[dict] = []
    g = Guardrails(
        GuardrailConfig(
            max_jobs=n_trials + 100,
            max_node_hours=100_000.0,
            max_consecutive_failures=10,
        )
    )

    # Incremental check at every single append over 10,000 trials: O(N) total vs O(N^2) full scan.
    t0 = time.perf_counter_ns()
    for i in range(n_trials):
        ok = (i % 7 != 0) or (i % 21 == 0)  # intermittent single failures, never >= 10 consecutive
        trials.append({"ok": ok, "cost": 0.25, "walltime_minutes": 15.0})
        g.check_trials_budget(trials)
    inc_ns = time.perf_counter_ns() - t0

    full = scan_trials_full(trials)
    assert g.ledger.jobs_submitted == full["jobs_submitted"] == n_trials
    assert math.isclose(g.ledger.node_hours_used, full["node_hours_used"], rel_tol=1e-12)
    assert math.isclose(g.ledger.walltime_minutes_used, full["walltime_minutes_used"], rel_tol=1e-12)
    assert g.ledger.consecutive_failures == full["consecutive_failures"]
    assert g.ledger.total_failures == full["total_failures"]

    # Compare against periodic full scans (every 100th trial across 10,000 trials = 100 full scans,
    # still strictly smaller than 10,000 full scans, yet incremental 10,000 checks should beat it).
    t1 = time.perf_counter_ns()
    for end in range(100, n_trials + 1, 100):
        scan_trials_full(trials[:end])
    full_scan_100x_ns = time.perf_counter_ns() - t1
    assert inc_ns < full_scan_100x_ns

    # Verify history truncation resets cleanly and matches full scan.
    short = trials[:50]
    g.sync_trials(short)
    full_short = scan_trials_full(short)
    assert g.ledger.jobs_submitted == full_short["jobs_submitted"] == 50
    assert g.ledger.total_failures == full_short["total_failures"]

    # Verify consecutive failure limit raises GuardrailError.
    g_strict = Guardrails(GuardrailConfig(max_jobs=100, max_node_hours=100.0, max_consecutive_failures=3))
    bad_trials = [{"ok": True, "cost": 0.1}, {"ok": False, "cost": 0.1}, {"ok": False, "cost": 0.1}]
    g_strict.check_trials_budget(bad_trials)
    bad_trials.append({"ok": False, "cost": 0.1})
    with pytest.raises(GuardrailError, match="3 consecutive failures"):
        g_strict.check_trials_budget(bad_trials)


# ---------------------------------------------------------------------------
# 3. hpc_agent/backends/mock.py: deterministic eval, fast mode & batch throughput
# ---------------------------------------------------------------------------

def test_mock_backend_deterministic_fast_mode_and_batch(tmp_path: Path):
    ks = [0.2 + 0.01 * i for i in range(200)]
    specs = [JobSpec(name=f"job-{i}", template="toy_ode", parameters={"k": k}) for i, k in enumerate(ks)]

    # Standard disk-writing backend
    slow = MockBackend(seed=7, workdir=tmp_path / "slow", fast_mode=False)
    t0 = time.perf_counter_ns()
    slow_handles = [slow.submit(s) for s in specs]
    slow_results = [slow.wait(h) for h in slow_handles]
    slow_ns = time.perf_counter_ns() - t0

    # Fast in-memory zero-sleep batch backend
    fast = MockBackend(seed=7, workdir=tmp_path / "fast", fast_mode=True)
    t1 = time.perf_counter_ns()
    fast_handles = fast.submit_batch(specs)
    fast_results = fast.collect_batch(fast_handles)
    fast_ns = time.perf_counter_ns() - t1

    assert len(fast_results) == len(slow_results) == len(specs)
    for k, sr, fr in zip(ks, slow_results, fast_results):
        ref = run_toy_ode({"k": k}, seed=7)
        assert sr.state == JobState.COMPLETED
        assert fr.state == JobState.COMPLETED
        assert fr.metrics == sr.metrics == ref
        assert fr.artifacts == {}
        assert "metrics.json" in sr.artifacts

    # Fast mode must not create the workdir on disk and should be significantly faster.
    assert not (tmp_path / "fast").exists()
    assert fast_ns * 5 < slow_ns  # Expect 10x-100x+ speedup


def test_mock_backend_precomputed_surrogate(tmp_path: Path):
    backend = MockBackend(
        seed=3,
        workdir=tmp_path / "surr",
        fast_mode=True,
        precompute_grid=501,
        grid_low=0.1,
        grid_high=5.1,
        use_surrogate=True,
    )
    # Exact grid node matches run_toy_ode identically.
    exact_node = backend.evaluate_surrogate(1.6)
    ref_node = run_toy_ode({"k": 1.6}, seed=3)
    assert math.isclose(exact_node["residual"], ref_node["residual"], rel_tol=1e-9, abs_tol=1e-9)

    # Interior point is close to exact quadratic residual (within noise + grid curvature).
    mid = backend.evaluate_surrogate(1.618)
    ref_mid = run_toy_ode({"k": 1.618}, seed=3)
    assert abs(mid["residual"] - ref_mid["residual"]) < 0.02

    # Submit via surrogate works end-to-end.
    h = backend.submit(JobSpec(name="s1", template="toy_ode", parameters={"k": 1.618}))
    res = backend.wait(h)
    assert res.ok
    assert math.isclose(res.metrics["residual"], mid["residual"], rel_tol=1e-12)


# ---------------------------------------------------------------------------
# 4. Benchmark script helpers: p50/p95/p99, RSS, warmup & --json without torch
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("mod", [adapter_bench, hiergen_buffers, summary_ablation])
def test_benchmark_helpers_without_torch(mod):
    samples = [1_000_000, 2_000_000, 3_000_000, 4_000_000, 5_000_000]
    summary = mod.summarize_latencies_ns(samples)
    assert summary["count"] == 5
    assert math.isclose(summary["min_ms"], 1.0)
    assert math.isclose(summary["mean_ms"], 3.0)
    assert math.isclose(summary["p50_ms"], 3.0)
    assert math.isclose(summary["p95_ms"], 4.8)
    assert math.isclose(summary["p99_ms"], 4.96)
    assert math.isclose(summary["max_ms"], 5.0)

    empty = mod.summarize_latencies_ns([])
    assert empty["count"] == 0 and empty["p99_ms"] == 0.0

    assert mod.peak_rss_mb() > 0.0

    calls = {"n": 0}

    def work():
        calls["n"] += 1
        return calls["n"]

    last, stats = mod.benchmark_callable(work, warmup=2, runs=5)
    assert calls["n"] == 7
    assert last == 7
    assert stats["warmup"] == 2
    assert stats["runs"] == 5
    assert stats["count"] == 5
    assert stats["p50_ms"] <= stats["p95_ms"] <= stats["p99_ms"] <= stats["max_ms"]
    assert stats["peak_rss_mb"] > 0.0

    compact = mod.format_benchmark_report({"ok": True, "p50_ms": stats["p50_ms"]}, as_json=True)
    assert "\n" not in compact
    assert json.loads(compact)["ok"] is True


def test_benchmark_cli_parsers_preserve_flags_and_add_new_options():
    p_adapter = adapter_bench.build_parser().parse_args([
        "--gguf", "m.gguf", "--adapter", "a.pt", "--validation", "v.jsonl",
        "--warmup", "2", "--runs", "3", "--json",
    ])
    assert p_adapter.warmup == 2 and p_adapter.runs == 3 and p_adapter.json_output is True

    p_hier = hiergen_buffers.build_parser().parse_args([
        "model.photon", "--baseline-worker", "./before",
        "--warmup", "1", "--runs", "4", "--json",
    ])
    assert p_hier.warmup == 1 and p_hier.runs == 4 and p_hier.json_output is True

    p_sum = summary_ablation.build_parser().parse_args([
        "m.gguf", "sidecar.gguf", "--validation", "v.jsonl",
        "--warmup", "1", "--runs", "5", "--json",
    ])
    assert p_sum.warmup == 1 and p_sum.runs == 5 and p_sum.json_output is True
