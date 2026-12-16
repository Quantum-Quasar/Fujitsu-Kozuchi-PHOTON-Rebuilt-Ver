"""Toy 'physics' residual used as a stand-in for FEM/CFD codes in mock mode.

Minimize (k - target)^2 + noise; target defaults to golden-ratio-ish 1.618.
Represents an external solver the agent does not reimplement — only calls.
"""
from __future__ import annotations

import math
from typing import Any


_PHI = (1.0 + math.sqrt(5.0)) / 2.0


def _splitmix64_noise(seed_int: int) -> float:
    """Stateless deterministic uniform noise in [-0.01, 0.01] without MT19937 allocation."""
    x = (seed_int + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    x ^= x >> 31
    return -0.01 + 0.02 * ((x >> 11) * (1.0 / (1 << 53)))


def run_toy_ode(parameters: dict[str, Any], seed: int = 0) -> dict[str, float]:
    k = float(parameters.get("k", 1.0))
    target = float(parameters.get("target", _PHI))
    noise = _splitmix64_noise(seed ^ (int(round(k * 1_000_000)) & 0xFFFFFFFF))
    residual = (k - target) ** 2 + abs(noise)
    return {
        "k": k,
        "target": target,
        "residual": residual,
        "fitness": -residual,
    }
