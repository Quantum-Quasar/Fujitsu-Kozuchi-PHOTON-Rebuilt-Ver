"""Diagnostics for PHOTON-Adapter / ICAE P0: zero-memory vs trained, isolated QA.

Primary metric is greedy fact recall (exact_match / digit_em / field_em / primary_score).
For ICAE P0 checkpoints, generation uses memory+[QA]+question only (document blocked).
"""
from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from photon_adapter.greedy_eval import score_isolated_qa_row
from photon_adapter.icae_encoder import ICAEEncoder
from photon_adapter.metrics import compression_report, summarize_scores
from photon_adapter.runtime_utils import load_frozen_model, tokenize_transformers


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


def peak_rss_mb() -> float:
    """Return peak resident set size of the current process in MiB."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return rss / (1024.0 * 1024.0)
    return rss / 1024.0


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
    }
    return last_result, stats


def format_benchmark_report(report: dict[str, Any], *, as_json: bool = False) -> str:
    """Format benchmark report as compact JSON (--json) or readable indented JSON."""
    if as_json:
        return json.dumps(report, ensure_ascii=False, separators=(",", ":"))
    return json.dumps(report, ensure_ascii=False, indent=2)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="float16", choices=("float32", "float16", "bfloat16"))
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--warmup", type=int, default=0, help="Warmup row evaluations before timing")
    parser.add_argument("--runs", type=int, default=1, help="Number of timed passes over validation rows")
    parser.add_argument("--json", action="store_true", dest="json_output", help="Emit single-line JSON output")
    return parser


def load_icae_encoder(model, payload, device):
    import torch

    config = payload["config"]
    encoder = ICAEEncoder(
        model,
        width=config["width"],
        soft_tokens=config["soft_tokens"],
        lora_rank=config.get("lora_rank", 8),
        lora_alpha=config.get("lora_alpha", 16.0),
        inject=config.get("inject", "soft_prompt"),
    ).to(device)
    encoder.memory_embeddings.data.copy_(payload["memory_embeddings"].to(device))
    encoder.ae_embedding.data.copy_(payload["ae_embedding"].to(device))
    encoder.qa_embedding.data.copy_(payload["qa_embedding"].to(device))
    for module, (a, b) in zip(encoder.lora_modules, payload["lora"]):
        module.lora_A.data.copy_(a.to(device))
        module.lora_B.data.copy_(b.to(device))
    encoder.eval()
    return encoder


def main(argv: list[str] | None = None) -> int:
    import torch

    args = build_parser().parse_args(argv)
    payload = torch.load(args.adapter, map_location="cpu", weights_only=False)
    if payload.get("kind") != "icae_p0":
        raise SystemExit("adapter_bench currently supports kind=icae_p0 checkpoints")

    config = payload["config"]
    soft_tokens = config["soft_tokens"]
    rows_text = [
        json.loads(line)
        for line in args.validation.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.limit:
        rows_text = rows_text[: args.limit]
    if "document" not in rows_text[0]:
        raise SystemExit("validation JSONL needs document/question/response fields")
    rows, tokenizer = tokenize_transformers(args.gguf, rows_text, args.max_tokens, chunk=48)

    model = load_frozen_model(args.gguf, args.device, args.dtype)
    for param in model.parameters():
        param.requires_grad_(False)
    device = torch.device(args.device)
    encoder = load_icae_encoder(model, payload, device)
    embed = model.get_input_embeddings()

    trained_rows, zero_rows = [], []
    trained_latencies_ns: list[int] = []
    zero_latencies_ns: list[int] = []
    warmup = max(0, args.warmup)
    runs = max(1, args.runs)

    with torch.no_grad():
        for i in range(min(warmup, len(rows))):
            score_isolated_qa_row(
                model, encoder, embed, rows[i], tokenizer,
                soft_tokens=soft_tokens, width=config["width"],
                zero_memory=False, max_new_tokens=args.max_new_tokens,
            )
            score_isolated_qa_row(
                model, encoder, embed, rows[i], tokenizer,
                soft_tokens=soft_tokens, width=config["width"],
                zero_memory=True, max_new_tokens=args.max_new_tokens,
            )

        for run_idx in range(runs):
            pass_trained, pass_zero = [], []
            for row in rows:
                t0 = time.perf_counter_ns()
                t_res = score_isolated_qa_row(
                    model, encoder, embed, row, tokenizer,
                    soft_tokens=soft_tokens, width=config["width"],
                    zero_memory=False, max_new_tokens=args.max_new_tokens,
                )
                trained_latencies_ns.append(time.perf_counter_ns() - t0)
                pass_trained.append(t_res)

                t1 = time.perf_counter_ns()
                z_res = score_isolated_qa_row(
                    model, encoder, embed, row, tokenizer,
                    soft_tokens=soft_tokens, width=config["width"],
                    zero_memory=True, max_new_tokens=args.max_new_tokens,
                )
                zero_latencies_ns.append(time.perf_counter_ns() - t1)
                pass_zero.append(z_res)
            if run_idx == runs - 1:
                trained_rows = pass_trained
                zero_rows = pass_zero

    prompt_median = sorted(r["prompt_tokens"] for r in trained_rows)[len(trained_rows) // 2]
    trained = summarize_scores(trained_rows)
    zero = summarize_scores(zero_rows)
    delta_primary = trained.get("primary_score", 0) - zero.get("primary_score", 0)
    report = {
        "diagnostic": "adapter_bench_icae_p0_greedy_fact",
        "adapter": str(args.adapter.resolve()),
        "n": len(trained_rows),
        "primary_metric": "greedy_fact_recall.primary_score",
        "compression": compression_report(prompt_median, soft_tokens),
        "trained": trained,
        "zero_summary": zero,
        "delta_em": trained.get("exact_match", 0) - zero.get("exact_match", 0),
        "delta_f1": trained.get("token_f1", 0) - zero.get("token_f1", 0),
        "delta_primary": delta_primary,
        "delta_digit_em": trained.get("digit_em", 0) - zero.get("digit_em", 0),
        "benchmark": {
            "warmup": warmup,
            "runs": runs,
            "trained_latency_ms": summarize_latencies_ns(trained_latencies_ns),
            "zero_latency_ms": summarize_latencies_ns(zero_latencies_ns),
            "peak_rss_mb": peak_rss_mb(),
        },
        "interpretation": (
            "Trained memory beats zero-memory on greedy fact primary_score."
            if delta_primary > 0
            else "Trained memory does not beat zero-memory on greedy fact yet; "
                 "prefer lower compression or stronger AE/QA with select-by=greedy_fact."
        ),
        "samples": [
            {"trained": trained_rows[i], "zero": zero_rows[i]}
            for i in range(min(3, len(trained_rows)))
        ],
    }
    text = format_benchmark_report(report, as_json=args.json_output)
    print(text, flush=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
