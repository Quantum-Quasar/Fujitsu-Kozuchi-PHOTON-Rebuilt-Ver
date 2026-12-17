"""HPC agent configuration (no secrets in-repo; load from YAML/JSON path)."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class GuardrailConfig:
    max_jobs: int = 20
    max_concurrent_jobs: int = 2
    max_node_hours: float = 4.0
    max_walltime_minutes: int = 30
    max_consecutive_failures: int = 3
    dry_run: bool = False
    allowed_templates: tuple[str, ...] = ("toy_ode", "generic_sbatch")


@dataclass
class SSHConfig:
    host: str = ""
    user: str = ""
    port: int = 22
    identity_file: str = ""
    remote_workdir: str = "~/hpc_agent_jobs"
    module_load: str = ""
    partition: str = ""
    account: str = ""
    extra_sbatch: tuple[str, ...] = ()


@dataclass
class HPCConfig:
    backend: str = "mock"  # mock | slurm_ssh
    goal: str = "minimize toy residual"
    max_agent_steps: int = 8
    history_path: str = ".photon/hpc_history.jsonl"
    guardrails: GuardrailConfig = field(default_factory=GuardrailConfig)
    ssh: SSHConfig = field(default_factory=SSHConfig)
    # Parameter search bounds for the researcher loop (toy / templated sims).
    param_low: float = 0.1
    param_high: float = 5.0
    seed: int = 0
    # Optional R14 autotuner & cache settings (100% backward compatible defaults).
    use_cache: bool = True
    tuner_mode: str = "legacy"  # legacy | pareto_asha
    objectives: tuple[str, ...] = ("residual",)
    minimize_objectives: tuple[bool, ...] = (True,)
    asha_rungs: tuple[int, ...] = (1, 3, 9)
    enable_early_stop: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


def load_config(path: Path | None = None, **overrides) -> HPCConfig:
    data: dict = {}
    if path is not None:
        text = path.read_text(encoding="utf-8")
        if path.suffix.lower() in {".yaml", ".yml"}:
            try:
                import yaml  # type: ignore
            except ImportError as error:
                raise SystemExit(
                    "PyYAML required for YAML configs; pip install pyyaml "
                    "or use JSON (.json)."
                ) from error
            data = yaml.safe_load(text) or {}
        else:
            data = json.loads(text)
    cfg = _from_mapping(data)
    for key, value in overrides.items():
        if value is None:
            continue
        if key == "dry_run":
            cfg.guardrails.dry_run = bool(value)
        elif hasattr(cfg, key):
            setattr(cfg, key, value)
    return cfg


def _from_mapping(data: dict) -> HPCConfig:
    guard = data.get("guardrails", {}) or {}
    ssh = data.get("ssh", {}) or {}
    objectives = tuple(str(o) for o in (data.get("objectives", ("residual",)) or ("residual",)))
    raw_min = data.get("minimize_objectives")
    if raw_min is None:
        minimize_objectives = tuple(True for _ in objectives)
    else:
        minimize_objectives = tuple(bool(m) for m in raw_min)
    asha_rungs = tuple(int(r) for r in (data.get("asha_rungs", (1, 3, 9)) or (1, 3, 9)))
    return HPCConfig(
        backend=str(data.get("backend", "mock")),
        goal=str(data.get("goal", "minimize toy residual")),
        max_agent_steps=int(data.get("max_agent_steps", 8)),
        history_path=str(data.get("history_path", ".photon/hpc_history.jsonl")),
        param_low=float(data.get("param_low", 0.1)),
        param_high=float(data.get("param_high", 5.0)),
        seed=int(data.get("seed", 0)),
        use_cache=bool(data.get("use_cache", True)),
        tuner_mode=str(data.get("tuner_mode", "legacy")),
        objectives=objectives,
        minimize_objectives=minimize_objectives,
        asha_rungs=asha_rungs,
        enable_early_stop=bool(data.get("enable_early_stop", False)),
        guardrails=GuardrailConfig(
            max_jobs=int(guard.get("max_jobs", 20)),
            max_concurrent_jobs=int(guard.get("max_concurrent_jobs", 2)),
            max_node_hours=float(guard.get("max_node_hours", 4.0)),
            max_walltime_minutes=int(guard.get("max_walltime_minutes", 30)),
            max_consecutive_failures=int(guard.get("max_consecutive_failures", 3)),
            dry_run=bool(guard.get("dry_run", False)),
            allowed_templates=tuple(
                guard.get("allowed_templates", ("toy_ode", "generic_sbatch"))
            ),
        ),
        ssh=SSHConfig(
            host=str(ssh.get("host", "")),
            user=str(ssh.get("user", "")),
            port=int(ssh.get("port", 22)),
            identity_file=str(ssh.get("identity_file", "")),
            remote_workdir=str(ssh.get("remote_workdir", "~/hpc_agent_jobs")),
            module_load=str(ssh.get("module_load", "")),
            partition=str(ssh.get("partition", "")),
            account=str(ssh.get("account", "")),
            extra_sbatch=tuple(ssh.get("extra_sbatch", ()) or ()),
        ),
    )
