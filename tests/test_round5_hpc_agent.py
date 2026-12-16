"""Unit tests for Round 5 HPC Agent optimizations (golden-section, TrialHistory, toy_ode)."""
from __future__ import annotations

import math
from pathlib import Path

from hpc_agent.config import HPCConfig
from hpc_agent.history import TrialHistory, TrialRecord
from hpc_agent.researcher import ResearcherAgent
from hpc_agent.sims.toy_ode import run_toy_ode


def test_golden_section_converges_tightly_in_8_steps(tmp_path: Path):
    cfg = HPCConfig(
        backend="mock",
        max_agent_steps=8,
        param_low=0.0,
        param_high=3.0,
        history_path=str(tmp_path / "history.jsonl"),
        seed=42,
    )
    report = ResearcherAgent(cfg).run()
    assert report["steps_run"] == 8
    best = report["best"]
    assert best is not None
    phi = (1.0 + math.sqrt(5.0)) / 2.0
    assert abs(best["parameters"]["k"] - phi) < 0.08
    assert best["metrics"]["residual"] < 0.02


def test_trial_history_cached_best_matches_full_scan(tmp_path: Path):
    hist = TrialHistory(tmp_path / "hist.jsonl")
    for i, val in enumerate([0.5, 0.2, 0.8, 0.05, 0.3], 1):
        hist.append(TrialRecord(
            step=i, hypothesis=f"h{i}", parameters={"k": i},
            metrics={"residual": val}, job_id=f"j{i}", ok=True,
        ))
    assert hist.best("residual", minimize=True).step == 4
    assert hist.best("residual", minimize=False).step == 3
    # Reload from disk and verify cached best still matches
    reloaded = TrialHistory(tmp_path / "hist.jsonl")
    assert reloaded.best("residual", minimize=True).step == 4


def test_toy_ode_deterministic_and_bounded():
    a = run_toy_ode({"k": 1.618}, seed=7)
    b = run_toy_ode({"k": 1.618}, seed=7)
    assert a == b
    assert 0.0 <= a["residual"] <= 0.02
