"""SSH + Slurm backend for external HPC (Fugaku-class clusters included via config).

Requires OpenSSH client (`ssh`) on PATH. Never embeds credentials.
Dry-run mode writes a local sbatch script and returns DRY_RUN without connecting.
"""
from __future__ import annotations

import json
import math
import os
import re
import shlex
import subprocess
import time
from pathlib import Path, PurePosixPath

from hpc_agent.backends.base import Backend, JobHandle, JobResult, JobSpec, JobState
from hpc_agent.config import SSHConfig


SBATCH_RE = re.compile(r"Submitted batch job\s+(\d+)", re.I)


class SlurmSSHBackend(Backend):
    def __init__(self, ssh: SSHConfig, dry_run: bool = False, local_staging: str = ".photon/hpc_slurm_staging"):
        self.ssh = ssh
        self.dry_run = dry_run
        self.staging = Path(local_staging)
        self.staging.mkdir(parents=True, exist_ok=True)
        self._local: dict[str, JobHandle] = {}
        self._missing_status: dict[str, int] = {}

    def _ssh_base(self) -> list[str]:
        if not self.ssh.host or not self.ssh.user:
            raise RuntimeError("ssh.host and ssh.user are required for slurm_ssh")
        cmd = ["ssh", "-p", str(self.ssh.port), "-o", "BatchMode=yes"]
        if os.name != "nt":
            ctrl = str(self.staging / "ctrl-%r@%h:%p")
            cmd.extend([
                "-o", "ControlMaster=auto",
                "-o", f"ControlPath={ctrl}",
                "-o", "ControlPersist=300",
            ])
        if self.ssh.identity_file:
            cmd.extend(["-i", self.ssh.identity_file])
        cmd.append(f"{self.ssh.user}@{self.ssh.host}")
        return cmd

    def _run_ssh(
        self,
        remote_command: str,
        check: bool = True,
        *,
        stdin_text: str | None = None,
    ) -> subprocess.CompletedProcess:
        cmd = self._ssh_base() + [remote_command]
        return subprocess.run(
            cmd,
            input=stdin_text,
            capture_output=True,
            text=True,
            check=check,
            timeout=20,
        )

    def render_sbatch(self, spec: JobSpec) -> str:
        lines = [
            "#!/bin/bash",
            f"#SBATCH -J {spec.name.replace(' ', '_')}",
            f"#SBATCH -N {max(1, spec.nodes)}",
            f"#SBATCH -t {max(1, spec.walltime_minutes)}",
            "#SBATCH -o %x-%j.out",
            "#SBATCH -e %x-%j.err",
        ]
        if self.ssh.partition:
            lines.append(f"#SBATCH -p {self.ssh.partition}")
        if self.ssh.account:
            lines.append(f"#SBATCH -A {self.ssh.account}")
        for extra in self.ssh.extra_sbatch:
            lines.append(f"#SBATCH {extra}")
        lines.append("set -euo pipefail")
        if self.ssh.module_load:
            lines.append(self.ssh.module_load)
        lines.append(f"mkdir -p {shlex.quote(spec.output_dir or '.')}")
        lines.append(f"cd {shlex.quote(spec.output_dir or '.')}")
        # Persist parameters for the external solver wrapper.
        params_json = json.dumps(spec.parameters)
        lines.append(f"cat > params.json <<'EOF'\n{params_json}\nEOF")
        if spec.script_body.strip():
            lines.append(spec.script_body.strip())
        elif spec.command.strip():
            lines.append(spec.command.strip())
        else:
            # Generic hook: cluster-side wrapper reads params.json
            lines.append("# external numerical code — replace with site wrapper")
            lines.append("echo '{\"residual\": null}' > metrics.json")
            lines.append("echo 'ERROR: no command/script_body set' >&2")
            lines.append("exit 2")
        return "\n".join(lines) + "\n"

    def submit(self, spec: JobSpec) -> JobHandle:
        script = self.render_sbatch(spec)
        local = self.staging / f"{spec.name}-{int(time.time())}.sbatch"
        local.write_text(script, encoding="utf-8")
        if self.dry_run:
            handle = JobHandle(
                job_id=f"dry-{local.stem}",
                spec=spec,
                state=JobState.DRY_RUN,
                remote_path=str(local),
            )
            self._local[handle.job_id] = handle
            return handle

        # Collapse mkdir + scp + sbatch into a single multiplexed SSH round-trip.
        remote_dir = self.ssh.remote_workdir.rstrip("/") + f"/{spec.name}"
        remote_script = f"{remote_dir}/job.sbatch"
        remote_cmd = (
            f"mkdir -p {shlex.quote(remote_dir)} && "
            f"cat > {shlex.quote(remote_script)} && "
            f"cd {shlex.quote(remote_dir)} && sbatch job.sbatch"
        )
        result = self._run_ssh(remote_cmd, stdin_text=script)
        match = SBATCH_RE.search(result.stdout)
        if not match:
            raise RuntimeError(f"sbatch failed: stdout={result.stdout!r} stderr={result.stderr!r}")
        handle = JobHandle(
            job_id=match.group(1),
            spec=spec,
            state=JobState.PENDING,
            remote_path=remote_dir,
        )
        self._local[handle.job_id] = handle
        return handle

    _pending = {"PD", "PENDING", "CONFIGURING", "REQUEUED", "REQUEUE_FED", "REQUEUE_HOLD"}
    _running = {"R", "RUNNING", "CG", "COMPLETING", "RESIZING", "SUSPENDED", "STAGE_OUT"}
    _failed = {"F", "FAILED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL", "BOOT_FAIL",
               "DEADLINE", "PREEMPTED", "REVOKED", "SPECIAL_EXIT"}

    @staticmethod
    def _state_name(raw: str) -> str:
        return raw.upper().split(maxsplit=1)[0].rstrip("+") if raw.strip() else ""

    def _probe(self, command: str) -> subprocess.CompletedProcess | None:
        try:
            return self._run_ssh(command, check=False)
        except (subprocess.TimeoutExpired, OSError):
            return None

    def _transition(self, handle: JobHandle, state: JobState) -> JobHandle:
        self._missing_status.pop(handle.job_id, None)
        handle.state = state
        return handle

    def poll(self, handle: JobHandle) -> JobHandle:
        if handle.state not in {JobState.PENDING, JobState.RUNNING}:
            return handle
        job_id = shlex.quote(handle.job_id)
        # Run squeue with inline sacct fallback in a single SSH round-trip.
        probe_cmd = (
            f"out=$(squeue -j {job_id} -h -o '%T' 2>/dev/null); "
            f"if [ -n \"$out\" ]; then printf 'Q\\n%s\\n' \"$out\"; "
            f"else printf 'A\\n'; sacct -X -n -P -j {job_id} -o JobIDRaw,State%40,ExitCode; fi"
        )
        probe = self._probe(probe_cmd)
        if probe is not None and probe.returncode == 0:
            lines = probe.stdout.splitlines()
            if lines and lines[0] == "Q":
                names = {self._state_name(line) for line in lines[1:] if line.strip()}
                if names & self._running:
                    return self._transition(handle, JobState.RUNNING)
                if names & self._pending:
                    return self._transition(handle, JobState.PENDING)
            elif lines and lines[0] == "A":
                rows = [tuple(part.strip() for part in line.split("|")[:3])
                        for line in lines[1:]]
                exact = [row for row in rows if len(row) == 3 and row[0] == handle.job_id]
                if len(set(exact)) == 1:
                    _, raw_state, exit_code = exact[0]
                    name = self._state_name(raw_state)
                    if name == "COMPLETED" and re.fullmatch(r"[0-9]+:[0-9]+", exit_code):
                        target = JobState.COMPLETED if exit_code == "0:0" else JobState.FAILED
                        return self._transition(handle, target)
                    if name in {"CA", "CANCELLED"}:
                        return self._transition(handle, JobState.CANCELLED)
                    if name in self._failed:
                        return self._transition(handle, JobState.FAILED)
                    if name in self._pending | self._running:
                        handle.state = JobState.RUNNING if name in self._running else JobState.PENDING

        missed = self._missing_status.get(handle.job_id, 0) + 1
        self._missing_status[handle.job_id] = missed
        if missed >= 4:
            return self._transition(handle, JobState.UNVERIFIED)
        return handle

    def wait(self, handle: JobHandle, poll_seconds: float = 2.0) -> JobResult:
        # Capped exponential backoff (2s -> 3.2s -> ... -> 30s) avoids slurmctld rate limits.
        current = handle
        delay = max(0.05, float(poll_seconds))
        max_delay = max(delay, 30.0)
        while current.state in {JobState.PENDING, JobState.RUNNING}:
            time.sleep(delay)
            current = self.poll(current)
            delay = min(max_delay, delay * 1.6)
        return self.collect(current)

    def collect(self, handle: JobHandle) -> JobResult:
        if handle.state == JobState.DRY_RUN:
            return JobResult(
                handle=handle,
                state=JobState.DRY_RUN,
                metrics={},
                stdout=Path(handle.remote_path).read_text(encoding="utf-8"),
                artifacts={"sbatch": handle.remote_path},
            )
        if handle.state != JobState.COMPLETED:
            reason = ("Could not verify terminal Slurm status"
                      if handle.state == JobState.UNVERIFIED else f"Slurm job: {handle.state.value}")
            return JobResult(handle=handle, state=handle.state, stderr=reason)

        output = PurePosixPath(handle.spec.output_dir or ".")
        directory = output if output.is_absolute() else PurePosixPath(handle.remote_path) / output
        path = shlex.quote(str(directory / "metrics.json"))
        pull = self._probe(f"cat {path}")
        if pull is None or pull.returncode != 0:
            return JobResult(handle=handle, state=JobState.UNVERIFIED, stderr="Unable to read metrics.json")
        try:
            raw = json.loads(pull.stdout)
            if not isinstance(raw, dict):
                raise ValueError("expected a JSON object")
            metrics = {k: float(v) for k, v in raw.items()
                       if type(v) in (int, float) and math.isfinite(v)}
            if not metrics:
                raise ValueError("no finite numeric metrics")
        except (json.JSONDecodeError, ValueError, OverflowError):
            return JobResult(handle=handle, state=JobState.UNVERIFIED, stderr="Invalid metrics.json")
        return JobResult(handle=handle, state=JobState.COMPLETED, metrics=metrics, stdout=pull.stdout)

    def cancel(self, handle: JobHandle) -> JobHandle:
        if handle.state == JobState.DRY_RUN:
            handle.state = JobState.CANCELLED
            return handle
        self._run_ssh(f"scancel {shlex.quote(handle.job_id)}", check=False)
        handle.state = JobState.CANCELLED
        return handle
