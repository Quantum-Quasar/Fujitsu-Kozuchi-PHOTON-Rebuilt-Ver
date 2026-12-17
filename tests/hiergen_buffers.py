"""Reproduce the CPU graph buffer reduction and check greedy output against a baseline.

Build both workers against the pinned llama.cpp revision. For Qwen2.5-0.5B
with a 64-token chunk, the following prompt spans three coarse prefill batches:

  python -c "print(' red' * 16401, end='')" | python tests/hiergen_buffers.py model.photon --baseline-worker ./before
"""
from __future__ import annotations

import argparse
import json
import os
import re
import resource
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bundle import resolve

try:
    from converter import DEFAULT_WORKER
except ImportError:
    DEFAULT_WORKER = ROOT / ".build" / ("photon-core.exe" if os.name == "nt" else "photon-core")

_CPU_BUFFER_RE = re.compile(
    r"^~llama_context:\s+CPU compute buffer size (?:is|of)\s+([\d.]+) MiB",
    re.MULTILINE,
)


def percentile_ns(samples_ns: Sequence[int], pct: float) -> float:
    """Linearly interpolated percentile over nanosecond latency samples."""
    if not samples_ns:
        return 0.0
    ordered = sorted(samples_ns)
    if len(ordered) == 1:
        return float(ordered[0])
    pos = (len(ordered) - 1) * (pct / 100.0)
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    frac = pos - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def summarize_latencies_ns(samples_ns: Sequence[int]) -> dict[str, float | int]:
    """Summarize nanosecond timings into millisecond min/mean/p50/p95/p99/max."""
    if not samples_ns:
        return {
            "count": 0,
            "min_ms": 0.0,
            "mean_ms": 0.0,
            "p50_ms": 0.0,
            "p95_ms": 0.0,
            "p99_ms": 0.0,
            "max_ms": 0.0,
        }
    ordered = sorted(samples_ns)
    return {
        "count": len(ordered),
        "min_ms": ordered[0] / 1e6,
        "mean_ms": (sum(ordered) / len(ordered)) / 1e6,
        "p50_ms": percentile_ns(ordered, 50.0) / 1e6,
        "p95_ms": percentile_ns(ordered, 95.0) / 1e6,
        "p99_ms": percentile_ns(ordered, 99.0) / 1e6,
        "max_ms": ordered[-1] / 1e6,
    }


def _ru_maxrss_mb(who: int) -> float:
    rss = resource.getrusage(who).ru_maxrss
    if sys.platform == "darwin":
        return rss / (1024.0 * 1024.0)
    return rss / 1024.0


def peak_rss_mb() -> float:
    """Return peak resident set size of the current process in MiB."""
    return _ru_maxrss_mb(resource.RUSAGE_SELF)


def peak_children_rss_mb() -> float:
    """Return peak resident set size across waited child worker processes in MiB."""
    return _ru_maxrss_mb(resource.RUSAGE_CHILDREN)


def benchmark_callable(
    fn: Callable[[], Any],
    *,
    warmup: int = 0,
    runs: int = 1,
) -> tuple[Any, dict[str, Any]]:
    """Run optional warmup iterations followed by timed perf_counter_ns runs."""
    for _ in range(max(0, warmup)):
        fn()
    samples_ns: list[int] = []
    last_result: Any = None
    for _ in range(max(1, runs)):
        t0 = time.perf_counter_ns()
        last_result = fn()
        samples_ns.append(time.perf_counter_ns() - t0)
    stats: dict[str, Any] = {
        "warmup": max(0, warmup),
        "runs": max(1, runs),
        **summarize_latencies_ns(samples_ns),
        "peak_rss_mb": peak_rss_mb(),
        "peak_children_rss_mb": peak_children_rss_mb(),
    }
    return last_result, stats


def format_benchmark_report(report: dict[str, Any], *, as_json: bool = False) -> str:
    """Format output as compact JSON (--json) or default JSON summary."""
    if as_json:
        return json.dumps(report, ensure_ascii=False, separators=(",", ":"))
    return json.dumps(report, ensure_ascii=False)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--baseline-worker", required=True, type=Path)
    parser.add_argument("--worker", type=Path, default=DEFAULT_WORKER)
    parser.add_argument("--bundle-cache", type=Path, default=Path(".photon/bundles"))
    parser.add_argument("--max-tokens", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=0, help="Warmup runs per worker before timing")
    parser.add_argument("--runs", type=int, default=1, help="Timed runs per worker for p50/p95/p99")
    parser.add_argument("--json", action="store_true", dest="json_output", help="Emit compact JSON output")
    return parser


def measure(worker: Path, inputs: str, budget: int) -> tuple[dict[str, Any], float]:
    run = subprocess.run(
        [worker.resolve(), "run-internal", str(budget), "1", "cpu"],
        input=inputs,
        capture_output=True,
        encoding="utf-8",
    )
    if run.returncode:
        raise RuntimeError(run.stderr)
    # llama.cpp reports each scheduler's actual buffer size at destruction.
    sizes = _CPU_BUFFER_RE.findall(run.stderr)
    if len(sizes) != 2:
        raise ValueError("expected CPU compute buffer sizes for both HierGen sessions")
    result = json.loads(run.stdout)
    return {k: v for k, v in result.items() if not k.endswith("_seconds")}, sum(map(float, sizes))


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = resolve(args.bundle, args.bundle_cache)
    inputs = json.dumps(config) + "\n" + sys.stdin.read()

    (before, old_size), baseline_bench = benchmark_callable(
        lambda: measure(args.baseline_worker, inputs, args.max_tokens),
        warmup=args.warmup,
        runs=args.runs,
    )
    (after, new_size), worker_bench = benchmark_callable(
        lambda: measure(args.worker, inputs, args.max_tokens),
        warmup=args.warmup,
        runs=args.runs,
    )
    if before != after:
        raise ValueError("HierGen output differs between workers")

    report = {
        "prompt_tokens": after["prompt_tokens"],
        "prefill_chunks": after["prefill_chunks"],
        "tokens": after["tokens"],
        "before_compute_mib": old_size,
        "after_compute_mib": new_size,
        "baseline_latency_ms": {
            k: baseline_bench[k] for k in ("count", "min_ms", "mean_ms", "p50_ms", "p95_ms", "p99_ms", "max_ms")
        },
        "worker_latency_ms": {
            k: worker_bench[k] for k in ("count", "min_ms", "mean_ms", "p50_ms", "p95_ms", "p99_ms", "max_ms")
        },
        "peak_rss_mb": peak_rss_mb(),
        "peak_children_rss_mb": peak_children_rss_mb(),
    }
    print(format_benchmark_report(report, as_json=args.json_output))
    if new_size >= old_size:
        raise ValueError("no reduction in CPU compute buffer size for this bundle and prompt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
