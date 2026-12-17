"""Researcher agent: hypothesize → plan → submit via backend → interpret → next."""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hpc_agent.backends import JobHandle, JobSpec, JobState, build_backend
from hpc_agent.cache import FingerprintCache
from hpc_agent.config import HPCConfig
from hpc_agent.guardrails import GuardrailError, Guardrails
from hpc_agent.history import TrialHistory, TrialRecord
from hpc_agent.tuner import MultiFidelityParetoTuner


@dataclass
class AgentStepResult:
    step: int
    hypothesis: str
    parameters: dict[str, Any]
    metrics: dict[str, float]
    job_id: str
    ok: bool
    stopped: bool = False
    reason: str = ""
    cache_hit: bool = False


class ResearcherAgent:
    """Autonomous experimentation loop over an HPC backend.

    Supports:
    - Legacy 1D ternary/bracket search (default, 100% backward compatible)
    - Multi-fidelity ASHA + ParEGO GP-EI autotuning (`config.tuner_mode == "pareto_asha"`)
    - SHA-256 fingerprint caching hydrated from TrialHistory JSONL (zero budget charge on hit)
    - Concurrent job dispatch up to `guardrails.max_concurrent_jobs`
    - Monotonic step numbering when resuming an existing TrialHistory
    - Reachable `max_consecutive_failures` guardrail termination
    """

    def __init__(self, config: HPCConfig):
        self.config = config
        self.guardrails = Guardrails(config.guardrails)
        self.backend = build_backend(config.backend, config)
        self.history = TrialHistory(Path(config.history_path))
        self.rng = random.Random(config.seed)
        default_template = "toy_ode" if config.backend == "mock" else "generic_sbatch"
        self.cache = FingerprintCache.from_history(
            self.history, default_template=default_template,
        )
        self.tuner: MultiFidelityParetoTuner | None = None
        if config.tuner_mode == "pareto_asha":
            self.tuner = MultiFidelityParetoTuner(
                bounds={"k": (config.param_low, config.param_high)},
                objectives=config.objectives,
                minimize=config.minimize_objectives,
                rungs=config.asha_rungs,
                seed=config.seed,
            )
            for rec in self.history.records:
                if rec.ok and "k" in rec.parameters and rec.metrics:
                    self.tuner.observe(
                        rec.parameters,
                        rec.metrics,
                        fidelity=rec.extras.get("fidelity", rec.parameters.get("fidelity")),
                    )

    def hypothesize(self, step: int) -> tuple[str, dict[str, Any]]:
        low, high = self.config.param_low, self.config.param_high
        best = self.history.best("residual", minimize=True)
        if best is None:
            k = 0.5 * (low + high)
            return (
                f"Initial probe at midpoint of [{low}, {high}] for goal: {self.config.goal}",
                {"k": k, "target": (1 + math.sqrt(5)) / 2},
            )
        # Ternary-search style: shrink bracket toward better residual.
        k_best = float(best.parameters.get("k", 0.5 * (low + high)))
        span = max(1e-3, (high - low) / (2 + step))
        # Alternate left/right probes with light jitter.
        direction = -1.0 if step % 2 == 0 else 1.0
        k = min(high, max(low, k_best + direction * span * (0.5 + 0.2 * self.rng.random())))
        hyp = (
            f"Given best residual={best.metrics.get('residual'):.6g} at k={k_best:.6g}, "
            f"probe k={k:.6g} (span={span:.4g}) toward lower residual."
        )
        return hyp, {"k": k, "target": float(best.parameters.get("target", (1 + math.sqrt(5)) / 2))}

    def _propose_batch(self, start_step: int, batch_size: int) -> list[tuple[int, str, dict[str, Any]]]:
        if self.tuner is not None:
            proposals = self.tuner.propose_batch(batch_size)
            batch: list[tuple[int, str, dict[str, Any]]] = []
            target = (1 + math.sqrt(5)) / 2
            for offset, params in enumerate(proposals):
                step = start_step + offset
                enriched = dict(params)
                enriched.setdefault("target", target)
                hyp = (
                    f"ParEGO+ASHA batch proposal at k={enriched['k']:.6g} "
                    f"(fidelity={enriched.get('fidelity', 1)}) for goal: {self.config.goal}"
                )
                batch.append((step, hyp, enriched))
            return batch

        batch = []
        seen_k: set[float] = set()
        low, high = self.config.param_low, self.config.param_high
        for offset in range(batch_size):
            step = start_step + offset
            hyp, params = self.hypothesize(step)
            k_val = round(float(params.get("k", 0.5 * (low + high))), 8)
            if k_val in seen_k:
                # Spread concurrent probes when history has no best yet.
                frac = (offset + 1.0) / (batch_size + 1.0)
                k_alt = low + frac * (high - low)
                params = dict(params)
                params["k"] = k_alt
                hyp = f"Concurrent initial probe at k={k_alt:.6g} in [{low}, {high}]"
                k_val = round(k_alt, 8)
            seen_k.add(k_val)
            batch.append((step, hyp, params))
        return batch

    def plan_job(self, step: int, hypothesis: str, parameters: dict[str, Any]) -> JobSpec:
        template = "toy_ode" if self.config.backend == "mock" else "generic_sbatch"
        self.guardrails.check_template(template)
        wall = min(10, self.config.guardrails.max_walltime_minutes)
        return JobSpec(
            name=f"hpc-agent-{step}",
            template=template,
            parameters=parameters,
            nodes=1,
            walltime_minutes=wall,
            output_dir=f"run-{step}",
            command="",
            script_body=(
                "# Site-specific: call your FEM/CFD/weather binary here.\n"
                "# Example: ./solve_ode --params params.json --out metrics.json\n"
                if template == "generic_sbatch"
                else ""
            ),
        )

    def interpret(self, metrics: dict[str, float], parameters: dict[str, Any]) -> str:
        residual = metrics.get("residual")
        if residual is None:
            return "No residual metric; check solver output contract (metrics.json)."
        best = self.history.best("residual", minimize=True)
        if best is None:
            return f"First residual={residual:.6g} at k={parameters.get('k')}"
        prev = best.metrics.get("residual", residual)
        delta = prev - residual
        if delta > 0:
            return f"Improved residual {prev:.6g} → {residual:.6g} (Δ={delta:.6g})"
        return f"No improvement ({residual:.6g} vs best {prev:.6g}); continue search."

    def run(self, steps: int | None = None) -> dict:
        n = steps if steps is not None else self.config.max_agent_steps
        results: list[AgentStepResult] = []
        stopped_reason = ""
        next_step = max((r.step for r in self.history.records), default=0) + 1
        completed = 0
        max_conc = max(1, int(self.config.guardrails.max_concurrent_jobs))
        stop_loop = False

        while completed < n and not stop_loop:
            batch_size = min(max_conc, n - completed)
            batch = self._propose_batch(next_step, batch_size)
            in_flight: list[tuple[int, str, dict[str, Any], JobSpec, JobHandle]] = []

            for step, hypothesis, parameters in batch:
                try:
                    spec = self.plan_job(step, hypothesis, parameters)
                    fidelity = parameters.get("fidelity")
                    is_slurm_dry = self.config.guardrails.dry_run and self.config.backend == "slurm_ssh"

                    if self.config.use_cache and not is_slurm_dry:
                        cached = self.cache.get(
                            parameters, template=spec.template, fidelity=fidelity,
                        )
                        if cached is not None:
                            fp = self.cache.key(
                                parameters, template=spec.template, fidelity=fidelity,
                            )
                            note = f"cache hit ({fp[:12]}) from step {cached.step}"
                            if self.tuner is not None:
                                self.tuner.observe(
                                    parameters, cached.metrics, fidelity=fidelity,
                                )
                            results.append(AgentStepResult(
                                step=step,
                                hypothesis=hypothesis,
                                parameters=parameters,
                                metrics=dict(cached.metrics),
                                job_id=f"cache:{cached.job_id}",
                                ok=True,
                                reason=note,
                                cache_hit=True,
                            ))
                            next_step = step + 1
                            completed += 1
                            continue

                    if is_slurm_dry:
                        cost = self.guardrails.check_submit(
                            nodes=spec.nodes, walltime_minutes=spec.walltime_minutes,
                        )
                        handle = self.backend.submit(spec)
                        self.guardrails.on_submit(cost)
                        self.guardrails.on_finish(success=True)
                        note = "dry-run: sbatch rendered, not executed"
                        self.history.append(TrialRecord(
                            step=step, hypothesis=hypothesis, parameters=parameters,
                            metrics={}, job_id=handle.job_id, ok=True, notes=note,
                            extras={"template": spec.template, "state": JobState.DRY_RUN.value},
                        ))
                        results.append(AgentStepResult(
                            step=step, hypothesis=hypothesis, parameters=parameters,
                            metrics={}, job_id=handle.job_id, ok=True, reason=note,
                        ))
                        next_step = step + 1
                        completed += 1
                        continue

                    cost = self.guardrails.check_submit(
                        nodes=spec.nodes, walltime_minutes=spec.walltime_minutes,
                    )
                    handle = self.backend.submit(spec)
                    self.guardrails.on_submit(cost)
                    in_flight.append((step, hypothesis, parameters, spec, handle))
                    next_step = step + 1
                    completed += 1
                except GuardrailError as error:
                    stopped_reason = str(error)
                    results.append(AgentStepResult(
                        step=step, hypothesis="", parameters={}, metrics={},
                        job_id="", ok=False, stopped=True, reason=stopped_reason,
                    ))
                    stop_loop = True
                    break

            for step, hypothesis, parameters, spec, handle in in_flight:
                result = self.backend.wait(handle)
                ok = result.ok or result.state == JobState.DRY_RUN
                notes = self.interpret(result.metrics, parameters) if ok else result.stderr
                fidelity = parameters.get("fidelity")
                fp = self.cache.key(parameters, template=spec.template, fidelity=fidelity)
                record = TrialRecord(
                    step=step,
                    hypothesis=hypothesis,
                    parameters=parameters,
                    metrics=result.metrics,
                    job_id=result.handle.job_id,
                    ok=ok,
                    notes=notes,
                    extras={
                        "state": result.state.value,
                        "template": spec.template,
                        "fingerprint": fp,
                        **({"fidelity": fidelity} if fidelity is not None else {}),
                    },
                )
                self.history.append(record)
                if ok and self.config.use_cache:
                    self.cache.put(record, template=spec.template, fidelity=fidelity)
                if ok and self.tuner is not None:
                    self.tuner.observe(parameters, result.metrics, fidelity=fidelity)

                step_result = AgentStepResult(
                    step=step,
                    hypothesis=hypothesis,
                    parameters=parameters,
                    metrics=result.metrics,
                    job_id=result.handle.job_id,
                    ok=ok,
                    reason=notes,
                )
                results.append(step_result)
                try:
                    self.guardrails.on_finish(success=ok)
                except GuardrailError as error:
                    stopped_reason = str(error)
                    step_result.stopped = True
                    step_result.reason = stopped_reason
                    stop_loop = True

        best = self.history.best("residual", minimize=True)
        report = {
            "goal": self.config.goal,
            "backend": self.config.backend,
            "steps_run": len(results),
            "stopped_reason": stopped_reason,
            "budget": self.guardrails.snapshot(),
            "cache": self.cache.stats(),
            "best": None if best is None else {
                "step": best.step,
                "parameters": best.parameters,
                "metrics": best.metrics,
                "hypothesis": best.hypothesis,
            },
            "history_summary": self.history.summary(
                objectives=self.config.objectives if len(self.config.objectives) >= 2 else None,
                minimize=self.config.minimize_objectives if len(self.config.objectives) >= 2 else None,
            ),
            "history_path": str(self.history.path),
            "results": [
                {
                    "step": r.step,
                    "hypothesis": r.hypothesis,
                    "parameters": r.parameters,
                    "metrics": r.metrics,
                    "job_id": r.job_id,
                    "ok": r.ok,
                    "reason": r.reason,
                    "stopped": r.stopped,
                    "cache_hit": r.cache_hit,
                }
                for r in results
            ],
        }
        return report


def run_agent(config: HPCConfig) -> dict:
    return ResearcherAgent(config).run()
