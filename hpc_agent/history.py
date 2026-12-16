"""Persistent trial history for the researcher agent (PHOTON-ready long log)."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class TrialRecord:
    step: int
    hypothesis: str
    parameters: dict[str, Any]
    metrics: dict[str, float]
    job_id: str
    ok: bool
    notes: str = ""
    extras: dict[str, Any] = field(default_factory=dict)


class TrialHistory:
    """Append-only JSONL history. `summary()` compresses for long-context agents."""

    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.records: list[TrialRecord] = []
        self._best_cache: dict[tuple[str, bool], TrialRecord | None] = {}
        if self.path.is_file():
            with self.path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    raw = json.loads(line)
                    rec = TrialRecord(**raw)
                    self.records.append(rec)
                    self._update_best(rec)

    def _update_best(self, record: TrialRecord) -> None:
        if not record.ok or not record.metrics:
            return
        for (metric, minimize), current in list(self._best_cache.items()):
            if metric not in record.metrics:
                continue
            val = record.metrics[metric]
            if current is None:
                self._best_cache[(metric, minimize)] = record
            else:
                cur_val = current.metrics[metric]
                if (minimize and val < cur_val) or (not minimize and val > cur_val):
                    self._best_cache[(metric, minimize)] = record

    def append(self, record: TrialRecord) -> None:
        self.records.append(record)
        self._update_best(record)
        payload = {
            "step": record.step,
            "hypothesis": record.hypothesis,
            "parameters": record.parameters,
            "metrics": record.metrics,
            "job_id": record.job_id,
            "ok": record.ok,
            "notes": record.notes,
            "extras": record.extras,
        }
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")

    def best(self, metric: str = "residual", minimize: bool = True) -> TrialRecord | None:
        key = (metric, minimize)
        if key in self._best_cache:
            return self._best_cache[key]
        best_rec: TrialRecord | None = None
        for r in self.records:
            if not r.ok or metric not in r.metrics:
                continue
            if best_rec is None:
                best_rec = r
            else:
                val = r.metrics[metric]
                cur = best_rec.metrics[metric]
                if (minimize and val < cur) or (not minimize and val > cur):
                    best_rec = r
        self._best_cache[key] = best_rec
        return best_rec

    def summary(self, max_chars: int = 4000) -> str:
        """Compact textual memory suitable for PHOTON soft-prompt / LLM context."""
        lines = [f"trials={len(self.records)} path={self.path}"]
        best = self.best()
        if best:
            lines.append(
                f"best residual={best.metrics.get('residual')} "
                f"params={best.parameters} step={best.step}"
            )
        for record in self.records[-12:]:
            lines.append(
                f"[{record.step}] ok={record.ok} params={record.parameters} "
                f"metrics={record.metrics} :: {record.hypothesis}"
            )
        text = "\n".join(lines)
        if len(text) > max_chars:
            return text[: max_chars - 20] + "\n...[truncated]..."
        return text
