"""Compare validation NLL with the current hierarchy vs a zero-summary ablation.

Phase 1 diagnostic for PHOTON-Adapter: if a calibrated sidecar is no better than
feeding zero latents, long-document content is not reaching the frozen LLM.

Requires a built native worker. Prints one JSON object per line and exits 0 even
when the calibrated sidecar loses (that is a finding, not a script failure).
Exit 2 only on infrastructure errors.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import resource
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

try:
    from converter import DEFAULT_WORKER
except ImportError:
    DEFAULT_WORKER = ROOT / ".build" / ("photon-core.exe" if os.name == "nt" else "photon-core")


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
    """Format report as compact JSON (--json) or default JSON line."""
    if as_json:
        return json.dumps(report, ensure_ascii=False, separators=(",", ":"))
    return json.dumps(report, ensure_ascii=False)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gguf", type=Path, help="Frozen source GGUF")
    parser.add_argument("sidecar", type=Path, help="Calibrated hierarchy.gguf")
    parser.add_argument("--validation", type=Path, required=True,
                        help="JSONL with prompt/response rows")
    parser.add_argument("--worker", type=Path, default=DEFAULT_WORKER)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--warmup", type=int, default=0, help="Warmup NLL runs before timing")
    parser.add_argument("--runs", type=int, default=1, help="Timed NLL runs for p50/p95/p99")
    parser.add_argument("--json", action="store_true", dest="json_output", help="Emit compact JSON output")
    return parser


def load_sidecar_tensors(path: Path) -> dict[str, np.ndarray]:
    from gguf import GGUFReader

    reader = GGUFReader(path)
    return {tensor.name.removeprefix("photon."): np.array(tensor.data, copy=True)
            for tensor in reader.tensors}


def load_sidecar_config(path: Path) -> tuple[dict, str]:
    from gguf import GGUFReader

    reader = GGUFReader(path)

    def u32(name: str) -> int:
        field = reader.get_field(f"photon.{name}")
        if field is None:
            raise ValueError(f"missing photon.{name}")
        return int(field.contents())

    config = {
        "chunk_size": u32("chunk_size"),
        "prefix_tokens": u32("prefix_tokens"),
        "rank": u32("rank"),
        "prompt_tail_tokens": u32("prompt_tail_tokens"),
        "training_steps": u32("training_steps"),
    }
    source = reader.get_field("photon.source_sha256")
    if source is None:
        raise ValueError("missing photon.source_sha256")
    return config, str(source.contents())


def zero_summary_tensors(tensors: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    ablated = {name: np.array(value, copy=True) for name, value in tensors.items()}
    ablated["converter_gate"] = np.zeros_like(ablated["converter_gate"])
    ablated["converter_bias"] = np.zeros_like(ablated["converter_bias"])
    if "converter_up" in ablated:
        ablated["converter_up"] = np.zeros_like(ablated["converter_up"])
    return ablated


def score_nll(worker: Path, source: Path, source_sha: str, config: dict,
              tensors: dict[str, np.ndarray], rows: list, device: str) -> float:
    from calibration_data import write_sidecar

    env = os.environ.copy()
    if device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    threads = min(4, os.cpu_count() or 1)
    command = [str(worker.resolve()), "calibrate-portable", str(source),
               str(threads), device]
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "candidate.gguf"
        write_sidecar(path, source_sha, config, {"ablation": True}, tensors)
        request = {
            "hierarchy": {**config, "source_sha256": source_sha, "weights": str(path)},
            "examples": rows,
        }
        call = subprocess.run(
            command, input=json.dumps(request) + "\n", encoding="utf-8",
            capture_output=True, timeout=600, env=env,
        )
        if call.returncode:
            detail = (call.stderr or call.stdout or "native worker failed").strip().splitlines()
            raise ValueError(detail[-1] if detail else "native worker failed")
        line = call.stdout.strip().splitlines()[-1]
        result = json.loads(line)
        if "error" in result:
            raise ValueError(result["error"])
        return float(result["nll"])


def main(argv: list[str] | None = None) -> int:
    from calibration_data import examples, tokenize
    from converter import digest

    args = build_parser().parse_args(argv)

    if not args.worker.exists():
        print(json.dumps({"error": f"worker not found: {args.worker}"}), flush=True)
        return 2

    config, source_sha = load_sidecar_config(args.sidecar)
    actual_sha = digest(args.gguf)
    if actual_sha != source_sha:
        print(json.dumps({
            "error": "GGUF SHA-256 does not match sidecar photon.source_sha256",
            "gguf_sha256": actual_sha,
            "sidecar_sha256": source_sha,
        }), flush=True)
        return 2

    rows_raw = examples(args.validation)
    rows = tokenize(args.worker, args.gguf, rows_raw, args.max_tokens, config["chunk_size"])
    tensors = load_sidecar_tensors(args.sidecar)
    zero_tensors = zero_summary_tensors(tensors)

    calibrated, cal_bench = benchmark_callable(
        lambda: score_nll(args.worker, args.gguf, source_sha, config, tensors, rows, args.device),
        warmup=args.warmup,
        runs=args.runs,
    )
    zeroed, zero_bench = benchmark_callable(
        lambda: score_nll(args.worker, args.gguf, source_sha, config, zero_tensors, rows, args.device),
        warmup=args.warmup,
        runs=args.runs,
    )

    delta = calibrated - zeroed
    finding = (
        "calibrated_better" if math.isfinite(calibrated) and math.isfinite(zeroed) and calibrated < zeroed
        else "zero_summary_better_or_tied" if math.isfinite(zeroed)
        else "non_finite"
    )
    report = {
        "diagnostic": "summary_ablation",
        "validation_examples": len(rows),
        "nll_calibrated": calibrated,
        "nll_zero_summary": zeroed,
        "delta_calibrated_minus_zero": delta,
        "finding": finding,
        "benchmark": {
            "warmup": max(0, args.warmup),
            "runs": max(1, args.runs),
            "calibrated_latency_ms": {
                k: cal_bench[k] for k in ("count", "min_ms", "mean_ms", "p50_ms", "p95_ms", "p99_ms", "max_ms")
            },
            "zero_summary_latency_ms": {
                k: zero_bench[k] for k in ("count", "min_ms", "mean_ms", "p50_ms", "p95_ms", "p99_ms", "max_ms")
            },
            "peak_rss_mb": peak_rss_mb(),
            "peak_children_rss_mb": peak_children_rss_mb(),
        },
        "interpretation": (
            "Calibrated summary beats zero latents on held-out NLL."
            if finding == "calibrated_better"
            else "Calibrated summary is no better than zero latents; long-document "
                 "content is likely not reaching the frozen base model."
        ),
        "source_sha256": source_sha,
        "sidecar": str(args.sidecar.resolve()),
    }
    print(format_benchmark_report(report, as_json=args.json_output), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
