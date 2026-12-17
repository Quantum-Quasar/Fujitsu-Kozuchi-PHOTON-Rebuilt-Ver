"""HPC agent configuration (no secrets in-repo; load from YAML/JSON path)."""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

_CONFIG_CACHE_MAX_SIZE = 128
_CONFIG_CACHE: dict[tuple[str, int, int], HPCConfig] = {}
_CONFIG_CACHE_HITS = 0
_CONFIG_CACHE_MISSES = 0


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

    def to_dict(self) -> dict:
        return asdict(self)


def _clone_config(cfg: HPCConfig) -> HPCConfig:
    """Fast field-wise clone of HPCConfig avoiding copy.deepcopy overhead."""
    g = cfg.guardrails
    s = cfg.ssh
    return HPCConfig(
        backend=cfg.backend,
        goal=cfg.goal,
        max_agent_steps=cfg.max_agent_steps,
        history_path=cfg.history_path,
        param_low=cfg.param_low,
        param_high=cfg.param_high,
        seed=cfg.seed,
        guardrails=GuardrailConfig(
            max_jobs=g.max_jobs,
            max_concurrent_jobs=g.max_concurrent_jobs,
            max_node_hours=g.max_node_hours,
            max_walltime_minutes=g.max_walltime_minutes,
            max_consecutive_failures=g.max_consecutive_failures,
            dry_run=g.dry_run,
            allowed_templates=g.allowed_templates,
        ),
        ssh=SSHConfig(
            host=s.host,
            user=s.user,
            port=s.port,
            identity_file=s.identity_file,
            remote_workdir=s.remote_workdir,
            module_load=s.module_load,
            partition=s.partition,
            account=s.account,
            extra_sbatch=s.extra_sbatch,
        ),
    )


def clear_config_cache() -> None:
    """Clear the mtime-keyed parsed configuration cache and reset counters."""
    global _CONFIG_CACHE_HITS, _CONFIG_CACHE_MISSES
    _CONFIG_CACHE.clear()
    _CONFIG_CACHE_HITS = 0
    _CONFIG_CACHE_MISSES = 0


def get_config_cache_stats() -> dict[str, int]:
    """Return cache hit/miss counts and current cached entry count."""
    return {
        "hits": _CONFIG_CACHE_HITS,
        "misses": _CONFIG_CACHE_MISSES,
        "size": len(_CONFIG_CACHE),
    }


def _load_parsed_config(path: Path) -> HPCConfig:
    global _CONFIG_CACHE_HITS, _CONFIG_CACHE_MISSES
    abs_path = os.path.abspath(os.fspath(path))
    st = os.stat(abs_path)
    cache_key = (abs_path, st.st_mtime_ns, st.st_size)
    cached = _CONFIG_CACHE.get(cache_key)
    if cached is not None:
        _CONFIG_CACHE_HITS += 1
        return cached

    _CONFIG_CACHE_MISSES += 1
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

    parsed = _from_mapping(data)
    if len(_CONFIG_CACHE) >= _CONFIG_CACHE_MAX_SIZE:
        # Evict oldest inserted entry (dict preserves insertion order in Python 3.7+).
        _CONFIG_CACHE.pop(next(iter(_CONFIG_CACHE)))
    _CONFIG_CACHE[cache_key] = parsed
    return parsed


def load_config(path: Path | str | None = None, **overrides) -> HPCConfig:
    if path is not None:
        cfg = _clone_config(_load_parsed_config(Path(path)))
    else:
        cfg = _from_mapping({})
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
    return HPCConfig(
        backend=str(data.get("backend", "mock")),
        goal=str(data.get("goal", "minimize toy residual")),
        max_agent_steps=int(data.get("max_agent_steps", 8)),
        history_path=str(data.get("history_path", ".photon/hpc_history.jsonl")),
        param_low=float(data.get("param_low", 0.1)),
        param_high=float(data.get("param_high", 5.0)),
        seed=int(data.get("seed", 0)),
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
