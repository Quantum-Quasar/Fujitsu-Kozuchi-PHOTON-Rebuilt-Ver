"""In-process backend that runs allowed local simulators (no SSH)."""
from __future__ import annotations

import itertools
import json
import math
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from hpc_agent.backends.base import Backend, JobHandle, JobResult, JobSpec, JobState
from hpc_agent.sims.toy_ode import run_toy_ode

_DEFAULT_TARGET = (1.0 + math.sqrt(5.0)) / 2.0


class MockBackend(Backend):
    def __init__(
        self,
        seed: int = 0,
        workdir: str | Path = ".photon/hpc_mock_jobs",
        *,
        fast_mode: bool = False,
        latency_s: float = 0.0,
        write_artifacts: bool | None = None,
        precompute_grid: int = 0,
        grid_low: float = 0.1,
        grid_high: float = 5.0,
        use_surrogate: bool = False,
    ):
        self.seed = seed
        self.workdir = Path(workdir)
        self.fast_mode = bool(fast_mode)
        self.latency_s = max(0.0, float(latency_s))
        self.write_artifacts = (not self.fast_mode) if write_artifacts is None else bool(write_artifacts)
        self.use_surrogate = bool(use_surrogate)

        if self.write_artifacts:
            self.workdir.mkdir(parents=True, exist_ok=True)

        self._lock = threading.Lock()
        self._next_id = 1
        self._ids = itertools.count(1)
        self._store: dict[str, JobResult] = {}
        self._eval_cache: dict[tuple[float, float], dict[str, float]] = {}

        # Optional precomputed 1D surrogate landscape for O(1) interpolated sweeps.
        self._grid_low: float = 0.0
        self._grid_high: float = 0.0
        self._grid_step: float = 0.0
        self._grid_target: float = _DEFAULT_TARGET
        self._grid_residuals: list[float] = []
        if precompute_grid >= 2:
            self.precompute_landscape(grid_low, grid_high, precompute_grid)

    def precompute_landscape(
        self,
        low: float,
        high: float,
        steps: int,
        *,
        target: float = _DEFAULT_TARGET,
    ) -> list[float]:
        """Precompute a deterministic surrogate residual landscape over [low, high]."""
        if steps < 2:
            raise ValueError("steps must be >= 2")
        if high <= low:
            raise ValueError("high must be > low")
        step = (high - low) / (steps - 1)
        residuals: list[float] = []
        for i in range(steps):
            k = low + i * step
            metrics = run_toy_ode({"k": k, "target": target}, seed=self.seed)
            residuals.append(float(metrics["residual"]))
            self._eval_cache[(round(k, 6), float(target))] = metrics
        self._grid_low = float(low)
        self._grid_high = float(high)
        self._grid_step = float(step)
        self._grid_target = float(target)
        self._grid_residuals = residuals
        return residuals

    def evaluate_surrogate(self, k: float, target: float = _DEFAULT_TARGET) -> dict[str, float]:
        """Evaluate the precomputed surrogate landscape in O(1) via linear interpolation."""
        residuals = self._grid_residuals
        if residuals and target == self._grid_target and self._grid_low <= k <= self._grid_high:
            pos = (k - self._grid_low) / self._grid_step
            idx = int(pos)
            last = len(residuals) - 1
            if idx >= last:
                residual = residuals[last]
            else:
                frac = pos - idx
                residual = residuals[idx] * (1.0 - frac) + residuals[idx + 1] * frac
            return {
                "k": float(k),
                "target": float(target),
                "residual": float(residual),
                "fitness": -float(residual),
            }
        return self._eval_toy_ode_exact({"k": k, "target": target})

    def _eval_toy_ode_exact(self, parameters: dict[str, Any]) -> dict[str, float]:
        k = float(parameters.get("k", 1.0))
        target = float(parameters.get("target", _DEFAULT_TARGET))
        key = (round(k, 6), target)
        cached = self._eval_cache.get(key)
        if cached is not None:
            # Preserve exact k if caller passed unrounded value while reusing deterministic noise.
            if cached["k"] == k:
                return dict(cached)
        metrics = run_toy_ode(parameters, seed=self.seed)
        if len(self._eval_cache) < 65536:
            self._eval_cache[key] = metrics
        return dict(metrics)

    def _evaluate_spec(self, job_id: str, spec: JobSpec) -> tuple[JobHandle, JobResult]:
        out_path = str(self.workdir / job_id) if self.write_artifacts else f"memory://{job_id}"
        handle = JobHandle(job_id=job_id, spec=spec, state=JobState.RUNNING, remote_path=out_path)

        if spec.template == "toy_ode":
            if self.use_surrogate and self._grid_residuals:
                k = float(spec.parameters.get("k", 1.0))
                target = float(spec.parameters.get("target", _DEFAULT_TARGET))
                metrics = self.evaluate_surrogate(k, target=target)
            else:
                metrics = self._eval_toy_ode_exact(spec.parameters)
            state = JobState.COMPLETED
            stdout = "" if self.fast_mode else json.dumps(metrics)
            stderr = ""
        else:
            metrics = {}
            state = JobState.FAILED
            stdout = ""
            stderr = f"mock backend cannot run template={spec.template}"

        if self.write_artifacts:
            out = self.workdir / job_id
            out.mkdir(parents=True, exist_ok=True)
            metrics_file = out / "metrics.json"
            metrics_file.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
            (out / "spec.json").write_text(
                json.dumps(
                    {"name": spec.name, "template": spec.template, "parameters": spec.parameters},
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            artifacts = {"metrics.json": str(metrics_file)}
        else:
            artifacts = {}

        handle.state = state
        result = JobResult(
            handle=handle,
            state=state,
            metrics={k: float(v) for k, v in metrics.items()},
            stdout=stdout,
            stderr=stderr,
            artifacts=artifacts,
        )
        return handle, result

    def submit(self, spec: JobSpec) -> JobHandle:
        if not self.fast_mode and self.latency_s > 0.0:
            time.sleep(self.latency_s)
        with self._lock:
            job_id = f"mock-{self._next_id}"
            self._next_id += 1
        handle, result = self._evaluate_spec(job_id, spec)
        with self._lock:
            self._store[job_id] = result
        return handle

    def submit_batch(self, specs: Sequence[JobSpec]) -> list[JobHandle]:
        """Submit a batch of jobs with a single lock acquisition for IDs and store commit."""
        n = len(specs)
        if n == 0:
            return []
        if not self.fast_mode and self.latency_s > 0.0:
            time.sleep(self.latency_s)

        with self._lock:
            start_id = self._next_id
            self._next_id += n

        handles: list[JobHandle] = []
        batch_results: dict[str, JobResult] = {}
        for offset, spec in enumerate(specs):
            job_id = f"mock-{start_id + offset}"
            handle, result = self._evaluate_spec(job_id, spec)
            handles.append(handle)
            batch_results[job_id] = result

        with self._lock:
            self._store.update(batch_results)
        return handles

    def collect_batch(self, handles: Sequence[JobHandle]) -> list[JobResult]:
        """Collect results for a batch of handles in a single lock acquisition."""
        with self._lock:
            store = self._store
            return [
                store[h.job_id]
                if h.job_id in store
                else JobResult(handle=h, state=JobState.FAILED, stderr="unknown job")
                for h in handles
            ]

    def poll(self, handle: JobHandle) -> JobHandle:
        stored = self._store.get(handle.job_id)
        if stored:
            handle.state = stored.state
        return handle

    def collect(self, handle: JobHandle) -> JobResult:
        stored = self._store.get(handle.job_id)
        if stored is None:
            return JobResult(handle=handle, state=JobState.FAILED, stderr="unknown job")
        return stored

    def wait(self, handle: JobHandle, poll_seconds: float = 0.05) -> JobResult:
        """Zero-sleep wait when fast_mode=True or latency_s == 0 (all mock jobs complete inline)."""
        if self.fast_mode or self.latency_s <= 0.0:
            stored = self._store.get(handle.job_id)
            if stored is not None:
                handle.state = stored.state
                return stored
            return JobResult(handle=handle, state=JobState.FAILED, stderr="unknown job")
        return super().wait(handle, poll_seconds=poll_seconds)

    def cancel(self, handle: JobHandle) -> JobHandle:
        handle.state = JobState.CANCELLED
        with self._lock:
            stored = self._store.get(handle.job_id)
            if stored is not None:
                stored.state = JobState.CANCELLED
                stored.handle.state = JobState.CANCELLED
        return handle
