"""Toy 'physics' residual used as a stand-in for FEM/CFD codes in mock mode.

Minimize (k - target)^2 + noise; target defaults to golden-ratio-ish 1.618.
Represents an external solver the agent does not reimplement — only calls.
"""
from __future__ import annotations

import hashlib
import math
import random
from typing import Any


def run_toy_ode(parameters: dict[str, Any], seed: int = 0) -> dict[str, float]:
    k = float(parameters.get("k", 1.0))
    target = float(parameters.get("target", (1 + math.sqrt(5)) / 2))
    digest = hashlib.sha256(f"{seed}:{round(k, 6):.6f}".encode("utf-8")).digest()
    rng = random.Random(int.from_bytes(digest[:4], "big"))
    noise = rng.uniform(-0.01, 0.01)
    residual = (k - target) ** 2 + abs(noise)
    return {
        "k": k,
        "target": target,
        "residual": residual,
        "fitness": -residual,
    }
