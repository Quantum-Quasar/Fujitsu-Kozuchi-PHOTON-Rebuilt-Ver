"""Sweep soft-token counts (compression) and rank recipes by greedy fact recall.

Mission: pick injector/compression by isolated greedy EM/F1 — not by NTP loss alone.
Includes Empirical-Bernstein racing / early-pruning helpers to terminate clearly
dominated recipes early during multi-example sweeps.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import sys
from pathlib import Path
from typing import Callable, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from photon_adapter.metrics import rank_recipes
from photon_adapter.runtime_utils import save_json
from photon_adapter.train_icae import main as train_icae_main


def empirical_bernstein_radius(
    variance: float,
    n: int,
    delta: float = 0.05,
    value_range: float = 1.0,
) -> float:
    """Empirical-Bernstein confidence half-width (Mnih, Szepesvari & Audibert, ICML 2008).

    For i.i.d. bounded scores in an interval of width ``value_range`` with empirical
    variance ``variance`` over ``n`` samples, the true mean lies within ``mean +- radius``
    with probability at least ``1 - delta``.
    """
    if n < 1:
        return float("inf")
    if not (0.0 < delta < 1.0):
        raise ValueError(f"delta must be in (0, 1), got {delta}")
    if value_range <= 0.0:
        raise ValueError(f"value_range must be > 0, got {value_range}")
    var = max(0.0, float(variance))
    log_term = math.log(3.0 / float(delta))
    return math.sqrt((2.0 * var * log_term) / n) + (3.0 * float(value_range) * log_term) / n


@dataclass
class RecipeRaceStats:
    """Online Welford statistics and pruning state for one candidate recipe."""

    recipe_id: str
    count: int = 0
    mean: float = 0.0
    m2: float = 0.0
    pruned: bool = False
    pruned_at: int | None = None

    @property
    def variance(self) -> float:
        if self.count < 2:
            return 0.0
        return self.m2 / (self.count - 1)

    def update(self, score: float) -> None:
        x = float(score)
        self.count += 1
        delta = x - self.mean
        self.mean += delta / self.count
        delta2 = x - self.mean
        self.m2 += delta * delta2


class EmpiricalBernsteinRacer:
    """Online Empirical-Bernstein racing pruner for multi-example recipe sweeps.

    Tracks per-recipe running means and variances via Welford's algorithm and prunes
    any active recipe whose upper confidence bound falls below the leading recipe's
    lower confidence bound (after ``min_examples`` observations).
    """

    def __init__(
        self,
        recipe_ids: Sequence[str],
        *,
        delta: float = 0.05,
        min_examples: int = 4,
        value_range: float = 1.0,
        margin: float = 0.0,
        bonferroni: bool = True,
    ) -> None:
        if not recipe_ids:
            raise ValueError("recipe_ids must be non-empty")
        if not (0.0 < delta < 1.0):
            raise ValueError(f"delta must be in (0, 1), got {delta}")
        if min_examples < 2:
            raise ValueError(f"min_examples must be >= 2, got {min_examples}")
        if value_range <= 0.0:
            raise ValueError(f"value_range must be > 0, got {value_range}")

        self.recipe_ids = tuple(recipe_ids)
        self.delta = float(delta)
        self.min_examples = int(min_examples)
        self.value_range = float(value_range)
        self.margin = float(margin)
        self.bonferroni = bool(bonferroni)
        self._eff_delta = (
            self.delta / max(1, len(self.recipe_ids)) if self.bonferroni else self.delta
        )
        self._stats: dict[str, RecipeRaceStats] = {
            rid: RecipeRaceStats(recipe_id=rid) for rid in self.recipe_ids
        }

    def update(self, recipe_id: str, score: float) -> None:
        if recipe_id not in self._stats:
            raise KeyError(f"unknown recipe_id: {recipe_id!r}")
        self._stats[recipe_id].update(score)

    def radius(self, recipe_id: str) -> float:
        st = self._stats[recipe_id]
        return empirical_bernstein_radius(
            st.variance, st.count, delta=self._eff_delta, value_range=self.value_range
        )

    def bounds(self, recipe_id: str) -> tuple[float, float]:
        st = self._stats[recipe_id]
        if st.count < 1:
            return float("-inf"), float("inf")
        rad = self.radius(recipe_id)
        return st.mean - rad, st.mean + rad

    def active_recipes(self) -> list[str]:
        return [rid for rid in self.recipe_ids if not self._stats[rid].pruned]

    def pruned_recipes(self) -> list[str]:
        return [rid for rid in self.recipe_ids if self._stats[rid].pruned]

    def is_finished(self) -> bool:
        return len(self.active_recipes()) <= 1

    def prune(self) -> list[str]:
        """Prune active recipes strictly dominated by the current leader's LCB.

        Never prunes the last remaining active recipe. Returns newly pruned IDs.
        """
        active = self.active_recipes()
        if len(active) <= 1:
            return []

        eligible = [rid for rid in active if self._stats[rid].count >= self.min_examples]
        if len(eligible) < 2:
            return []

        bounds_map = {rid: self.bounds(rid) for rid in eligible}
        best_rid = max(eligible, key=lambda r: (bounds_map[r][0], self._stats[r].mean))
        best_lcb = bounds_map[best_rid][0]

        newly_pruned: list[str] = []
        for rid in eligible:
            if rid == best_rid:
                continue
            _, ucb = bounds_map[rid]
            if ucb < best_lcb - self.margin:
                st = self._stats[rid]
                st.pruned = True
                st.pruned_at = st.count
                newly_pruned.append(rid)
        return newly_pruned

    def leader(self) -> str | None:
        active = self.active_recipes()
        pool = active if active else list(self.recipe_ids)
        evaluated = [rid for rid in pool if self._stats[rid].count > 0]
        if not evaluated:
            return None
        return max(evaluated, key=lambda r: (self._stats[r].mean, self._stats[r].count))

    def ranked(self) -> list[dict]:
        rows = []
        for rid in self.recipe_ids:
            st = self._stats[rid]
            lcb, ucb = self.bounds(rid)
            rows.append({
                "recipe_id": rid,
                "count": st.count,
                "mean": st.mean,
                "variance": st.variance,
                "lcb": lcb,
                "ucb": ucb,
                "pruned": st.pruned,
                "pruned_at": st.pruned_at,
            })
        rows.sort(key=lambda r: (not r["pruned"], r["mean"], r["count"]), reverse=True)
        return rows

    def summary(self, max_examples: int | None = None) -> dict:
        total_evals = sum(st.count for st in self._stats.values())
        if max_examples is None:
            max_evals = len(self.recipe_ids) * max((st.count for st in self._stats.values()), default=0)
        else:
            max_evals = len(self.recipe_ids) * int(max_examples)
        saved = max(0, max_evals - total_evals)
        savings_fraction = (saved / max_evals) if max_evals > 0 else 0.0
        return {
            "winner": self.leader(),
            "active": self.active_recipes(),
            "pruned": self.pruned_recipes(),
            "ranked": self.ranked(),
            "total_evaluations": total_evals,
            "max_evaluations": max_evals,
            "evaluations_saved": saved,
            "savings_fraction": savings_fraction,
        }


def race_recipes(
    recipe_ids: Sequence[str],
    evaluate_fn: Callable[[str, int], float],
    num_examples: int,
    *,
    delta: float = 0.05,
    min_examples: int = 4,
    value_range: float = 1.0,
    margin: float = 0.0,
    bonferroni: bool = True,
    stop_on_single_winner: bool = True,
) -> dict:
    """Run an Empirical-Bernstein early-pruning race across ``num_examples`` examples.

    Calls ``evaluate_fn(recipe_id, example_idx) -> float`` only for non-pruned recipes,
    terminating dominated recipes early and optionally stopping once a single winner
    remains.
    """
    if num_examples < 1:
        raise ValueError("num_examples must be >= 1")
    racer = EmpiricalBernsteinRacer(
        recipe_ids,
        delta=delta,
        min_examples=min_examples,
        value_range=value_range,
        margin=margin,
        bonferroni=bonferroni,
    )
    for ex_idx in range(num_examples):
        active = racer.active_recipes()
        if stop_on_single_winner and len(active) <= 1:
            break
        for rid in active:
            score = evaluate_fn(rid, ex_idx)
            racer.update(rid, score)
        racer.prune()
        if stop_on_single_winner and racer.is_finished():
            break
    return racer.summary(max_examples=num_examples)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="float16", choices=("float32", "float16", "bfloat16"))
    parser.add_argument("--soft-tokens", type=int, nargs="+", default=[64, 128, 256],
                        help="Compression axis (more soft tokens = lower ratio)")
    parser.add_argument("--ae-steps", type=int, default=80)
    parser.add_argument("--qa-steps", type=int, default=80)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--ae-max-tokens", type=int, default=256)
    parser.add_argument("--log-every", type=int, default=40)
    parser.add_argument("--bench-limit", type=int, default=8)
    parser.add_argument("--early-prune", action="store_true",
                        help="Enable Empirical-Bernstein early pruning metadata for multi-example sweeps")
    parser.add_argument("--prune-delta", type=float, default=0.05)
    parser.add_argument("--prune-min-examples", type=int, default=4)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def run_bench(gguf: Path, adapter: Path, validation: Path, device: str,
              dtype: str, limit: int, output: Path) -> dict:
    from tests.adapter_bench import main as bench_main

    code = bench_main([
        "--gguf", str(gguf),
        "--adapter", str(adapter),
        "--validation", str(validation),
        "--device", device,
        "--dtype", dtype,
        "--limit", str(limit),
        "--output", str(output),
    ])
    if code != 0:
        raise RuntimeError(f"adapter_bench failed for {adapter}")
    return json.loads(output.read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.outdir.mkdir(parents=True, exist_ok=True)
    plan = {
        "mission": "rank_by_greedy_fact_recall",
        "soft_tokens": args.soft_tokens,
        "ae_steps": args.ae_steps,
        "qa_steps": args.qa_steps,
        "injector": "icae_memory_slots",
        "select_by": "greedy_fact",
    }
    if args.early_prune:
        plan["early_prune"] = {
            "method": "empirical_bernstein",
            "delta": args.prune_delta,
            "min_examples": args.prune_min_examples,
        }
    save_json(args.outdir / "sweep.plan.json", plan)
    print(json.dumps({"event": "sweep_plan", **plan}, ensure_ascii=False), flush=True)
    if args.dry_run:
        return 0

    results = []
    for soft in args.soft_tokens:
        tag = f"icae-soft{soft}"
        adapter = args.outdir / f"adapter-{tag}.pt"
        bench_path = args.outdir / f"bench-{tag}.json"
        if adapter.is_file() and bench_path.is_file():
            print(json.dumps({
                "event": "sweep_resume_skip",
                "soft_tokens": soft,
                "adapter": str(adapter),
                "bench": str(bench_path),
            }, ensure_ascii=False), flush=True)
            report = json.loads(bench_path.read_text(encoding="utf-8"))
        else:
            print(json.dumps({"event": "sweep_train_start", "soft_tokens": soft, "adapter": str(adapter)},
                             ensure_ascii=False), flush=True)
            if not adapter.is_file():
                code = train_icae_main([
                    "--train", str(args.train),
                    "--validation", str(args.validation),
                    "--gguf", str(args.gguf),
                    "--output", str(adapter),
                    "--device", args.device,
                    "--dtype", args.dtype,
                    "--soft-tokens", str(soft),
                    "--ae-steps", str(args.ae_steps),
                    "--qa-steps", str(args.qa_steps),
                    "--lora-rank", str(args.lora_rank),
                    "--lr", str(args.lr),
                    "--max-tokens", str(args.max_tokens),
                    "--ae-max-tokens", str(args.ae_max_tokens),
                    "--log-every", str(args.log_every),
                    "--select-by", "greedy_fact",
                    "--greedy-limit", str(args.bench_limit),
                ])
                if code != 0:
                    raise RuntimeError(f"train_icae failed for soft_tokens={soft}")
            report = run_bench(
                args.gguf, adapter, args.validation, args.device, args.dtype,
                args.bench_limit, bench_path,
            )
        trained = report.get("trained", {})
        row = {
            "tag": tag,
            "soft_tokens": soft,
            "injector": "icae_memory_slots",
            "adapter": str(adapter.resolve()),
            "compression": report.get("compression"),
            "exact_match": trained.get("exact_match", 0.0),
            "digit_em": trained.get("digit_em", 0.0),
            "contains_gold": trained.get("contains_gold", 0.0),
            "token_f1": trained.get("token_f1", 0.0),
            "field_em_mean": trained.get("field_em_mean", 0.0),
            "primary_score": trained.get("primary_score", 0.0),
            "delta_em": report.get("delta_em", 0.0),
            "delta_primary": (
                trained.get("primary_score", 0.0)
                - report.get("zero_summary", {}).get("primary_score", 0.0)
            ),
        }
        results.append(row)
        print(json.dumps({"event": "sweep_point", **row}, ensure_ascii=False), flush=True)

    ranked = rank_recipes(results, key="primary_score")
    winner = ranked[0] if ranked else None
    out = {
        "diagnostic": "recipe_sweep_greedy_fact",
        "plan": plan,
        "ranked": ranked,
        "winner": winner,
        "interpretation": (
            f"Best recipe: soft_tokens={winner['soft_tokens']} "
            f"primary={winner['primary_score']:.4f} EM={winner['exact_match']:.4f}"
            if winner else "no results"
        ),
    }
    recipe_path = args.outdir / "recipe.json"
    save_json(recipe_path, out)
    # Convenience copy of winner checkpoint
    if winner:
        best_link = args.outdir / "adapter-best.pt"
        import shutil
        shutil.copy2(winner["adapter"], best_link)
        out["best_adapter"] = str(best_link.resolve())
        save_json(recipe_path, out)
    print(json.dumps(out, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
