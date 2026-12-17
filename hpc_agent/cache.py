"""Canonical SHA-256 parameter fingerprinting and TrialHistory-backed cache."""
from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from typing import Any

from hpc_agent.history import TrialHistory, TrialRecord


def _canonicalize(value: Any, precision: int) -> Any:
    if isinstance(value, bool) or value is None or isinstance(value, (int, str)):
        return value
    if isinstance(value, float):
        if math.isnan(value):
            return "__nan__"
        if math.isinf(value):
            return "__inf__" if value > 0 else "__-inf__"
        rounded = round(value, precision)
        if rounded == 0.0:
            rounded = 0.0
        return rounded
    if isinstance(value, Mapping):
        return {
            str(k): _canonicalize(v, precision)
            for k, v in sorted(value.items(), key=lambda item: str(item[0]))
        }
    if isinstance(value, (list, tuple)):
        return [_canonicalize(item, precision) for item in value]
    return str(value)


def canonical_fingerprint(
    parameters: Mapping[str, Any],
    *,
    template: str = "",
    fidelity: int | float | None = None,
    precision: int = 8,
) -> str:
    """Return a deterministic SHA-256 hex digest for a trial configuration."""
    payload: dict[str, Any] = {
        "template": str(template),
        "parameters": _canonicalize(parameters, precision),
    }
    if fidelity is not None:
        payload["fidelity"] = _canonicalize(fidelity, precision)
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


class FingerprintCache:
    """In-memory trial result cache hydrated from append-only TrialHistory JSONL."""

    def __init__(self, precision: int = 8):
        self.precision = precision
        self._entries: dict[str, TrialRecord] = {}
        self.hits = 0
        self.misses = 0

    @classmethod
    def from_history(
        cls,
        history: TrialHistory,
        *,
        default_template: str = "",
        precision: int = 8,
    ) -> FingerprintCache:
        cache = cls(precision=precision)
        for record in history.records:
            if not record.ok or not record.metrics:
                continue
            fp = record.extras.get("fingerprint")
            if not isinstance(fp, str) or len(fp) != 64:
                template = str(record.extras.get("template", default_template))
                fidelity = record.extras.get("fidelity", record.parameters.get("fidelity"))
                fp = canonical_fingerprint(
                    record.parameters,
                    template=template,
                    fidelity=fidelity,
                    precision=precision,
                )
            cache._entries[fp] = record
        return cache

    def key(
        self,
        parameters: Mapping[str, Any],
        *,
        template: str = "",
        fidelity: int | float | None = None,
    ) -> str:
        return canonical_fingerprint(
            parameters,
            template=template,
            fidelity=fidelity,
            precision=self.precision,
        )

    def get(
        self,
        parameters: Mapping[str, Any],
        *,
        template: str = "",
        fidelity: int | float | None = None,
    ) -> TrialRecord | None:
        fp = self.key(parameters, template=template, fidelity=fidelity)
        record = self._entries.get(fp)
        if record is not None:
            self.hits += 1
            return record
        self.misses += 1
        return None

    def put(
        self,
        record: TrialRecord,
        *,
        template: str = "",
        fidelity: int | float | None = None,
    ) -> str:
        fp = self.key(record.parameters, template=template, fidelity=fidelity)
        if record.ok and record.metrics:
            self._entries[fp] = record
        return fp

    def __len__(self) -> int:
        return len(self._entries)

    def stats(self) -> dict[str, int]:
        return {
            "entries": len(self._entries),
            "hits": self.hits,
            "misses": self.misses,
        }
