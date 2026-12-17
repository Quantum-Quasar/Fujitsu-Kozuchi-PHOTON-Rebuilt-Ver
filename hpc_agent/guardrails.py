"""Compute-budget and safety gates for HPC agent actions."""
from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from hpc_agent.config import GuardrailConfig

# Precompiled safety/validation patterns (compiled once at module load time).
_TEMPLATE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
_UNSAFE_SHELL_RE = re.compile(
    r"(?:^|[;&|]\s*)(?:rm\s+-rf\s+/|mkfs\b|dd\s+if=|:\(\)\s*\{|"
    r"shutdown\b|reboot\b|chmod\s+-R\s+777\s+/)",
    re.IGNORECASE,
)


class GuardrailError(RuntimeError):
    """Raised when an action would violate policy."""


@dataclass
class BudgetLedger:
    jobs_submitted: int = 0
    jobs_running: int = 0
    node_hours_used: float = 0.0
    consecutive_failures: int = 0
    events: list[str] = field(default_factory=list)
    walltime_minutes_used: float = 0.0
    total_failures: int = 0

    def record(self, message: str) -> None:
        self.events.append(message)


def _extract_trial_fields(trial: Any) -> tuple[bool, float, float]:
    """Extract (ok, cost_node_hours, walltime_minutes) from a TrialRecord or mapping."""
    if isinstance(trial, dict):
        ok = bool(trial.get("ok", True))
        extras = trial.get("extras") or {}
        cost = trial.get("cost", trial.get("node_hours", extras.get("cost", extras.get("node_hours", 0.0))))
        wall = trial.get(
            "walltime_minutes",
            extras.get("walltime_minutes", 0.0),
        )
        return ok, float(cost or 0.0), float(wall or 0.0)

    ok = bool(getattr(trial, "ok", True))
    extras = getattr(trial, "extras", None) or {}
    cost = getattr(trial, "cost", None)
    if cost is None:
        cost = extras.get("cost", extras.get("node_hours", 0.0))
    wall = getattr(trial, "walltime_minutes", None)
    if wall is None:
        wall = extras.get("walltime_minutes", 0.0)
    return ok, float(cost or 0.0), float(wall or 0.0)


def scan_trials_full(trials: Sequence[Any]) -> dict[str, int | float]:
    """Reference O(N) full-history scan computing cumulative budget/failure totals."""
    jobs_submitted = 0
    node_hours_used = 0.0
    walltime_minutes_used = 0.0
    consecutive_failures = 0
    total_failures = 0

    for trial in trials:
        ok, cost, wall = _extract_trial_fields(trial)
        jobs_submitted += 1
        node_hours_used += cost
        walltime_minutes_used += wall
        if ok:
            consecutive_failures = 0
        else:
            consecutive_failures += 1
            total_failures += 1

    return {
        "jobs_submitted": jobs_submitted,
        "node_hours_used": node_hours_used,
        "walltime_minutes_used": walltime_minutes_used,
        "consecutive_failures": consecutive_failures,
        "total_failures": total_failures,
    }


class Guardrails:
    def __init__(self, config: GuardrailConfig):
        self.config = config
        self.ledger = BudgetLedger()
        self._allowed_templates_ref: tuple[str, ...] = tuple(config.allowed_templates)
        self._allowed_templates_set: frozenset[str] = frozenset(self._allowed_templates_ref)
        self._synced_trials_count: int = 0

    def _allowed_set(self) -> frozenset[str]:
        current = self.config.allowed_templates
        if current is not self._allowed_templates_ref:
            self._allowed_templates_ref = tuple(current)
            self._allowed_templates_set = frozenset(self._allowed_templates_ref)
        return self._allowed_templates_set

    def check_template(self, template: str) -> None:
        if template not in self._allowed_set():
            raise GuardrailError(
                f"template '{template}' not in allowlist {self.config.allowed_templates}"
            )
        if not _TEMPLATE_NAME_RE.match(template):
            raise GuardrailError(f"invalid template identifier '{template}'")

    def check_script(self, script_body: str) -> None:
        """Validate a job script body using precompiled unsafe-command patterns."""
        if not script_body:
            return
        match = _UNSAFE_SHELL_RE.search(script_body)
        if match is not None:
            raise GuardrailError(
                f"disallowed shell pattern detected in job script: '{match.group(0).strip()}'"
            )

    def check_submit(self, *, nodes: int, walltime_minutes: int) -> float:
        if self.ledger.jobs_submitted >= self.config.max_jobs:
            raise GuardrailError(
                f"max_jobs={self.config.max_jobs} reached "
                f"(submitted={self.ledger.jobs_submitted})"
            )
        if self.ledger.jobs_running >= self.config.max_concurrent_jobs:
            raise GuardrailError(
                f"max_concurrent_jobs={self.config.max_concurrent_jobs} reached"
            )
        if walltime_minutes > self.config.max_walltime_minutes:
            raise GuardrailError(
                f"walltime {walltime_minutes}m exceeds "
                f"max_walltime_minutes={self.config.max_walltime_minutes}"
            )
        cost = max(nodes, 1) * (walltime_minutes / 60.0)
        if self.ledger.node_hours_used + cost > self.config.max_node_hours:
            raise GuardrailError(
                f"node-hour budget exceeded: used={self.ledger.node_hours_used:.3f} "
                f"+ request={cost:.3f} > max={self.config.max_node_hours}"
            )
        return cost

    def on_submit(self, cost: float, *, walltime_minutes: float = 0.0) -> None:
        self.ledger.jobs_submitted += 1
        self.ledger.jobs_running += 1
        self.ledger.node_hours_used += cost
        self.ledger.walltime_minutes_used += walltime_minutes
        self.ledger.record(f"submit cost_h={cost:.3f}")

    def on_finish(self, *, success: bool) -> None:
        self.ledger.jobs_running = max(0, self.ledger.jobs_running - 1)
        if success:
            self.ledger.consecutive_failures = 0
            self.ledger.record("finish ok")
        else:
            self.ledger.consecutive_failures += 1
            self.ledger.total_failures += 1
            self.ledger.record("finish fail")
            if self.ledger.consecutive_failures >= self.config.max_consecutive_failures:
                raise GuardrailError(
                    f"stopped after {self.ledger.consecutive_failures} consecutive failures"
                )

    def record_trial(
        self,
        *,
        ok: bool,
        cost: float = 0.0,
        walltime_minutes: float = 0.0,
        record_event: bool = False,
    ) -> None:
        """Incrementally update cumulative budget/failure counters in O(1)."""
        ledger = self.ledger
        ledger.jobs_submitted += 1
        ledger.node_hours_used += cost
        ledger.walltime_minutes_used += walltime_minutes
        if ok:
            ledger.consecutive_failures = 0
            if record_event:
                ledger.record("trial ok")
        else:
            ledger.consecutive_failures += 1
            ledger.total_failures += 1
            if record_event:
                ledger.record("trial fail")

    def sync_trials(self, trials: Sequence[Any]) -> int:
        """Incrementally ingest only newly appended trials in O(delta) / O(1) amortized."""
        total = len(trials)
        if total < self._synced_trials_count:
            # History was truncated or replaced; reset tracked counters cleanly.
            self.ledger.jobs_submitted = 0
            self.ledger.node_hours_used = 0.0
            self.ledger.walltime_minutes_used = 0.0
            self.ledger.consecutive_failures = 0
            self.ledger.total_failures = 0
            self._synced_trials_count = 0

        start = self._synced_trials_count
        if start == total:
            return 0

        ledger = self.ledger
        jobs_submitted = ledger.jobs_submitted
        node_hours_used = ledger.node_hours_used
        walltime_minutes_used = ledger.walltime_minutes_used
        consecutive_failures = ledger.consecutive_failures
        total_failures = ledger.total_failures

        for idx in range(start, total):
            ok, cost, wall = _extract_trial_fields(trials[idx])
            jobs_submitted += 1
            node_hours_used += cost
            walltime_minutes_used += wall
            if ok:
                consecutive_failures = 0
            else:
                consecutive_failures += 1
                total_failures += 1

        ledger.jobs_submitted = jobs_submitted
        ledger.node_hours_used = node_hours_used
        ledger.walltime_minutes_used = walltime_minutes_used
        ledger.consecutive_failures = consecutive_failures
        ledger.total_failures = total_failures
        self._synced_trials_count = total
        return total - start

    def check_trials_budget(self, trials: Sequence[Any]) -> None:
        """Sync new trials in O(1) amortized and enforce cumulative budget/failure limits."""
        self.sync_trials(trials)
        if self.ledger.jobs_submitted > self.config.max_jobs:
            raise GuardrailError(
                f"max_jobs={self.config.max_jobs} exceeded "
                f"(submitted={self.ledger.jobs_submitted})"
            )
        if self.ledger.node_hours_used > self.config.max_node_hours:
            raise GuardrailError(
                f"node-hour budget exceeded: used={self.ledger.node_hours_used:.3f} "
                f"> max={self.config.max_node_hours}"
            )
        if self.ledger.consecutive_failures >= self.config.max_consecutive_failures:
            raise GuardrailError(
                f"stopped after {self.ledger.consecutive_failures} consecutive failures"
            )

    def snapshot(self) -> dict:
        return {
            "jobs_submitted": self.ledger.jobs_submitted,
            "jobs_running": self.ledger.jobs_running,
            "node_hours_used": self.ledger.node_hours_used,
            "walltime_minutes_used": self.ledger.walltime_minutes_used,
            "consecutive_failures": self.ledger.consecutive_failures,
            "total_failures": self.ledger.total_failures,
            "dry_run": self.config.dry_run,
            "limits": {
                "max_jobs": self.config.max_jobs,
                "max_concurrent_jobs": self.config.max_concurrent_jobs,
                "max_node_hours": self.config.max_node_hours,
                "max_walltime_minutes": self.config.max_walltime_minutes,
            },
        }
