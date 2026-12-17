"""Sweep soft-token counts (compression) and rank recipes by greedy fact recall.

Supports both full grid sweeps (default) and multi-fidelity ASHA / Successive Halving
via ``--scheduler asha`` for >=3x step budget reduction.

Mission: pick injector/compression by isolated greedy EM/F1 — not by NTP loss alone.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from photon_adapter.metrics import rank_recipes
from photon_adapter.runtime_utils import save_json
from photon_adapter.train_icae import main as train_icae_main


@dataclass(frozen=True)
class RungSchedule:
    """Geometric resource rung schedule for Successive Halving / ASHA."""

    r_min: int
    r_max: int
    eta: int = 3

    def __post_init__(self) -> None:
        if self.r_min < 1:
            raise ValueError("r_min must be >= 1")
        if self.r_max < self.r_min:
            raise ValueError("r_max must be >= r_min")
        if self.eta < 2:
            raise ValueError("eta must be >= 2")

    def rungs(self) -> tuple[int, ...]:
        budgets: list[int] = []
        current = int(self.r_min)
        while current < self.r_max:
            budgets.append(current)
            current *= int(self.eta)
        if not budgets or budgets[-1] != self.r_max:
            budgets.append(int(self.r_max))
        return tuple(budgets)

    def keep_count(self, n_active: int) -> int:
        if n_active <= 1:
            return max(0, n_active)
        return max(1, n_active // int(self.eta))


class SuccessiveHalvingSweeper:
    """Multi-fidelity Successive Halving (ASHA-style) hyperparameter sweeper.

    Evaluates all candidate configs at ``r_min`` steps, promotes only the top
    ``1 / eta`` fraction to each subsequent rung up to ``r_max``, and tracks
    both warm-start total steps and step reduction vs full grid evaluation.
    """

    def __init__(
        self,
        r_min: int,
        r_max: int,
        eta: int = 3,
        score_key: str = "primary_score",
    ) -> None:
        self.schedule = RungSchedule(r_min=r_min, r_max=r_max, eta=eta)
        self.score_key = score_key

    def run(
        self,
        configs: list[dict],
        eval_fn: Callable[[dict, int], dict | float],
    ) -> dict:
        if not configs:
            return {
                "rungs": [],
                "ranked": [],
                "winner": None,
                "total_steps": 0,
                "grid_steps": 0,
                "step_reduction": 1.0,
            }

        rungs = self.schedule.rungs()
        active_ids = list(range(len(configs)))
        prev_budget_by_id: dict[int, int] = {i: 0 for i in active_ids}
        latest_row_by_id: dict[int, dict] = {}
        rung_logs: list[dict] = []
        total_steps = 0

        for rung_idx, budget in enumerate(rungs):
            rung_rows: list[tuple[int, float, dict]] = []
            for cid in active_ids:
                cfg = configs[cid]
                delta = budget - prev_budget_by_id[cid]
                total_steps += max(0, delta)
                prev_budget_by_id[cid] = budget

                raw = eval_fn(cfg, budget)
                if isinstance(raw, dict):
                    row = dict(raw)
                    score = float(row.get(self.score_key, 0.0))
                else:
                    score = float(raw)
                    row = {self.score_key: score}
                row.setdefault("config_id", cid)
                row.setdefault("config", cfg)
                row["rung_budget"] = budget
                row["rung_index"] = rung_idx
                latest_row_by_id[cid] = row
                rung_rows.append((cid, score, row))

            # Sort descending by score, deterministic tie-break on config_id.
            rung_rows.sort(key=lambda item: (-item[1], item[0]))
            is_final = rung_idx == len(rungs) - 1
            if is_final:
                promoted_ids = [cid for cid, _, _ in rung_rows]
            else:
                keep = self.schedule.keep_count(len(rung_rows))
                promoted_ids = [cid for cid, _, _ in rung_rows[:keep]]

            rung_logs.append({
                "rung_index": rung_idx,
                "budget": budget,
                "evaluated": len(rung_rows),
                "promoted": len(promoted_ids),
                "promoted_ids": promoted_ids,
                "best_score": rung_rows[0][1] if rung_rows else 0.0,
            })
            active_ids = promoted_ids
            if len(active_ids) <= 1 and is_final:
                break

        ranked = sorted(
            latest_row_by_id.values(),
            key=lambda r: (
                -int(r.get("rung_budget", 0)),
                -float(r.get(self.score_key, 0.0)),
                int(r.get("config_id", 0)),
            ),
        )
        grid_steps = len(configs) * self.schedule.r_max
        step_reduction = float(grid_steps) / float(max(1, total_steps))
        return {
            "rungs": rung_logs,
            "ranked": ranked,
            "winner": ranked[0] if ranked else None,
            "total_steps": total_steps,
            "grid_steps": grid_steps,
            "step_reduction": step_reduction,
        }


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
    parser.add_argument("--scheduler", default="grid", choices=("grid", "asha"),
                        help="Sweep scheduler: full grid (default) or multi-fidelity ASHA")
    parser.add_argument("--r-min", type=int, default=20,
                        help="Minimum step budget for ASHA rung 0")
    parser.add_argument("--eta", type=int, default=3,
                        help="ASHA halving/promotion factor (keep top 1/eta per rung)")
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


def _eval_soft_recipe(
    args: argparse.Namespace,
    soft: int,
    ae_steps: int,
    qa_steps: int,
    suffix: str = "",
) -> dict:
    tag = f"icae-soft{soft}{suffix}"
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
        print(json.dumps({
            "event": "sweep_train_start",
            "soft_tokens": soft,
            "ae_steps": ae_steps,
            "qa_steps": qa_steps,
            "adapter": str(adapter),
        }, ensure_ascii=False), flush=True)
        if not adapter.is_file():
            code = train_icae_main([
                "--train", str(args.train),
                "--validation", str(args.validation),
                "--gguf", str(args.gguf),
                "--output", str(adapter),
                "--device", args.device,
                "--dtype", args.dtype,
                "--soft-tokens", str(soft),
                "--ae-steps", str(ae_steps),
                "--qa-steps", str(qa_steps),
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
    print(json.dumps({"event": "sweep_point", **row}, ensure_ascii=False), flush=True)
    return row


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.outdir.mkdir(parents=True, exist_ok=True)
    plan = {
        "mission": "rank_by_greedy_fact_recall",
        "soft_tokens": args.soft_tokens,
        "ae_steps": args.ae_steps,
        "qa_steps": args.qa_steps,
        "scheduler": args.scheduler,
        "r_min": args.r_min,
        "eta": args.eta,
        "injector": "icae_memory_slots",
        "select_by": "greedy_fact",
    }
    save_json(args.outdir / "sweep.plan.json", plan)
    print(json.dumps({"event": "sweep_plan", **plan}, ensure_ascii=False), flush=True)
    if args.dry_run:
        return 0

    asha_meta = None
    if args.scheduler == "asha":
        r_max = max(1, args.ae_steps + args.qa_steps)
        r_min = min(args.r_min, r_max)
        ae_ratio = float(args.ae_steps) / float(r_max)
        sweeper = SuccessiveHalvingSweeper(r_min=r_min, r_max=r_max, eta=args.eta)
        configs = [{"soft_tokens": soft} for soft in args.soft_tokens]

        def _eval_rung(cfg: dict, budget: int) -> dict:
            ae_b = max(1, int(round(budget * ae_ratio)))
            qa_b = max(1, budget - ae_b)
            return _eval_soft_recipe(args, cfg["soft_tokens"], ae_b, qa_b, suffix=f"-r{budget}")

        sweep_out = sweeper.run(configs, _eval_rung)
        ranked = sweep_out["ranked"]
        winner = sweep_out["winner"]
        asha_meta = {
            "rungs": sweep_out["rungs"],
            "total_steps": sweep_out["total_steps"],
            "grid_steps": sweep_out["grid_steps"],
            "step_reduction": sweep_out["step_reduction"],
        }
    else:
        results = [
            _eval_soft_recipe(args, soft, args.ae_steps, args.qa_steps)
            for soft in args.soft_tokens
        ]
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
    if asha_meta is not None:
        out["asha"] = asha_meta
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
