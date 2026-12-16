"""Researcher agent: hypothesize → plan → submit via backend → interpret → next."""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hpc_agent.backends import JobSpec, JobState, build_backend
from hpc_agent.config import HPCConfig
from hpc_agent.guardrails import GuardrailError, Guardrails
from hpc_agent.history import TrialHistory, TrialRecord


_PHI = (1.0 + math.sqrt(5.0)) / 2.0
_INVPHI = (math.sqrt(5.0) - 1.0) / 2.0   # ~0.6180339887
_INVPHI2 = (3.0 - math.sqrt(5.0)) / 2.0  # ~0.3819660113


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


class ResearcherAgent:
    """Autonomous experimentation loop over an HPC backend.

    Decision policy (compute-poor default):
    - Maintain a bracketed 1D golden-section search over [param_low, param_high]
    - Shrink the bracket by phi^-1 (~0.618) per observation instead of an O(1/t) walk
    - Keep full trial history for long-context (PHOTON) consumers
    """

    def __init__(self, config: HPCConfig):
        self.config = config
        self.guardrails = Guardrails(config.guardrails)
        self.backend = build_backend(config.backend, config)
        self.history = TrialHistory(Path(config.history_path))
        self.rng = random.Random(config.seed)
        # Golden-section bracket state
        self._a = float(config.param_low)
        self._b = float(config.param_high)
        self._c: float | None = None
        self._d: float | None = None
        self._yc: float | None = None
        self._yd: float | None = None
        self._pending_side: str | None = None

    def _observe_bracket(self, residual: float) -> None:
        if self._pending_side == "c":
            self._yc = residual
        elif self._pending_side == "d":
            self._yd = residual
        self._pending_side = None
        if self._yc is not None and self._yd is not None and self._c is not None and self._d is not None:
            if self._yc < self._yd:
                self._b = self._d
                self._d, self._yd = self._c, self._yc
                self._c, self._yc = None, None
            else:
                self._a = self._c
                self._c, self._yc = self._d, self._yd
                self._d, self._yd = None, None

    def hypothesize(self, step: int) -> tuple[str, dict[str, Any]]:
        target = _PHI
        best = self.history.best("residual", minimize=True)
        if best is not None:
            target = float(best.parameters.get("target", _PHI))

        h = self._b - self._a
        if self._c is None:
            self._c = self._a + _INVPHI2 * h
            self._pending_side = "c"
            hyp = f"Golden-section left probe k={self._c:.6g} in [{self._a:.4g}, {self._b:.4g}]"
            return hyp, {"k": self._c, "target": target}
        if self._d is None:
            self._d = self._a + _INVPHI * h
            self._pending_side = "d"
            hyp = f"Golden-section right probe k={self._d:.6g} in [{self._a:.4g}, {self._b:.4g}]"
            return hyp, {"k": self._d, "target": target}

        # Fallback if called without _observe_bracket (e.g. dry-run / unit test)
        k = 0.5 * (self._a + self._b)
        return (
            f"Bracket midpoint probe k={k:.6g} in [{self._a:.4g}, {self._b:.4g}]",
            {"k": k, "target": target},
        )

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
        for step in range(1, n + 1):
            try:
                hypothesis, parameters = self.hypothesize(step)
                spec = self.plan_job(step, hypothesis, parameters)
                if self.config.guardrails.dry_run and self.config.backend == "slurm_ssh":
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
                    ))
                    results.append(AgentStepResult(
                        step=step, hypothesis=hypothesis, parameters=parameters,
                        metrics={}, job_id=handle.job_id, ok=True, reason=note,
                    ))
                    continue

                cost = self.guardrails.check_submit(
                    nodes=spec.nodes, walltime_minutes=spec.walltime_minutes,
                )
                handle = self.backend.submit(spec)
                self.guardrails.on_submit(cost)
                result = self.backend.wait(handle)
                ok = result.ok or result.state == JobState.DRY_RUN
                self.guardrails.on_finish(success=ok)
                if ok and "residual" in result.metrics:
                    self._observe_bracket(float(result.metrics["residual"]))
                notes = self.interpret(result.metrics, parameters) if ok else result.stderr
                self.history.append(TrialRecord(
                    step=step,
                    hypothesis=hypothesis,
                    parameters=parameters,
                    metrics=result.metrics,
                    job_id=result.handle.job_id,
                    ok=ok,
                    notes=notes,
                    extras={"state": result.state.value},
                ))
                results.append(AgentStepResult(
                    step=step,
                    hypothesis=hypothesis,
                    parameters=parameters,
                    metrics=result.metrics,
                    job_id=result.handle.job_id,
                    ok=ok,
                    reason=notes,
                ))
                if not ok:
                    stopped_reason = notes or "job failed"
                    break
            except GuardrailError as error:
                stopped_reason = str(error)
                results.append(AgentStepResult(
                    step=step, hypothesis="", parameters={}, metrics={},
                    job_id="", ok=False, stopped=True, reason=stopped_reason,
                ))
                break

        best = self.history.best("residual", minimize=True)
        report = {
            "goal": self.config.goal,
            "backend": self.config.backend,
            "steps_run": len(results),
            "stopped_reason": stopped_reason,
            "budget": self.guardrails.snapshot(),
            "best": None if best is None else {
                "step": best.step,
                "parameters": best.parameters,
                "metrics": best.metrics,
                "hypothesis": best.hypothesis,
            },
            "history_summary": self.history.summary(),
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
                }
                for r in results
            ],
        }
        return report


def run_agent(config: HPCConfig) -> dict:
    return ResearcherAgent(config).run()
