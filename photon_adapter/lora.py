"""Optional decoder-side LoRA (Phase 3). Base GGUF weights stay untouched."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


def compute_lora_scale(alpha: float, rank: int) -> float:
    """Pre-compute LoRA scaling factor ``alpha / rank``."""
    if rank < 1:
        raise ValueError("LoRA rank must be >= 1")
    return float(alpha) / float(rank)


@dataclass
class LoRAConfig:
    rank: int = 8
    alpha: float = 16.0
    target_modules: tuple[str, ...] = ("q_proj", "v_proj", "k_proj", "o_proj")
    dropout: float = 0.0
    merge_weights_for_eval: bool = True

    @property
    def scale(self) -> float:
        return compute_lora_scale(self.alpha, self.rank)


def describe_phase3(config: LoRAConfig | None = None) -> dict:
    """Return a declarative Phase 3 plan without mutating any model weights."""
    config = config or LoRAConfig()
    if not 1 <= config.rank <= 64:
        raise ValueError("Phase 3 LoRA rank should stay small (1–64)")
    return {
        "phase": 3,
        "status": "stub",
        "rank": config.rank,
        "alpha": config.alpha,
        "scale": config.scale,
        "target_modules": list(config.target_modules),
        "dropout": config.dropout,
        "merge_weights_for_eval": config.merge_weights_for_eval,
        "storage": "separate LoRA file; GGUF backbone remains byte-identical",
        "note": "Enable only if Phase 2 encoder-only training is insufficient.",
    }


def save_plan(path: Path, config: LoRAConfig | None = None) -> Path:
    import json

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(describe_phase3(config), indent=2) + "\n", encoding="utf-8")
    return path
