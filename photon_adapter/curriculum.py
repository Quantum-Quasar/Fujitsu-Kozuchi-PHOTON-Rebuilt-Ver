"""Staged distillation curriculum (ICAE + OpenPHOTON-inspired) and Self-Paced Curriculum.

S1 Hidden matching   — soft tokens align to frozen teacher hidden states
S2 Reconstruction    — ICAE autoencoding over prompt spans
S3 LM / KL distill   — response NTP (+ optional teacher KL) with soft prompts

Recommended compression ratio ≈ 4× (ICAE sweet spot). Extreme ratios (>8×)
need stronger pretraining; 500xCompressor-style KV injection is Phase-3+.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class StageSpec:
    name: str
    steps: int
    lr: float
    hidden_weight: float = 0.0
    icae_weight: float = 0.0
    recon_mse_weight: float = 0.0
    ntp_weight: float = 0.0
    kl_weight: float = 0.0
    consistency_weight: float = 0.0
    icae_span: int = 128


@dataclass(frozen=True)
class Curriculum:
    stages: tuple[StageSpec, ...]
    target_compression_ratio: float = 4.0
    injector: str = "soft_prompt"
    notes: str = (
        "Encoder-only on a frozen GGUF backbone. Soft Prompt is the default "
        "injector (ICAE memory slots). Cross-Attention and decoder LoRA are optional."
    )

    def to_dict(self) -> dict:
        return {
            "target_compression_ratio": self.target_compression_ratio,
            "injector": self.injector,
            "notes": self.notes,
            "stages": [asdict(stage) for stage in self.stages],
        }


class SelfPacedCurriculum:
    """Adaptive difficulty-bucket scheduler with per-bucket EMA mastery, velocity, and competence gating.

    Tracks exponentially smoothed mastery and learning velocity (positive improvement
    rate) per difficulty bucket. Harder buckets remain competence-gated until easier
    buckets reach ``mastery_threshold``, while unlocked buckets are prioritized by
    residual learning need ``(1 - mastery)`` plus positive velocity.
    """

    def __init__(
        self,
        num_buckets: int = 3,
        ema_decay: float = 0.85,
        mastery_threshold: float = 0.65,
        velocity_weight: float = 0.5,
        min_prob: float = 0.05,
        temperature: float = 0.25,
    ) -> None:
        if num_buckets < 1:
            raise ValueError("num_buckets must be >= 1")
        if not 0.0 < ema_decay < 1.0:
            raise ValueError("ema_decay must be in (0, 1)")
        if not 0.0 <= mastery_threshold <= 1.0:
            raise ValueError("mastery_threshold must be in [0, 1]")
        if min_prob < 0.0 or min_prob * num_buckets > 1.0 + 1e-12:
            raise ValueError("min_prob must be >= 0 and min_prob * num_buckets <= 1")
        if temperature <= 0.0:
            raise ValueError("temperature must be > 0")

        self.num_buckets = int(num_buckets)
        self.ema_decay = float(ema_decay)
        self.mastery_threshold = float(mastery_threshold)
        self.velocity_weight = float(velocity_weight)
        self.min_prob = float(min_prob)
        self.temperature = float(temperature)

        self.mastery = np.zeros(self.num_buckets, dtype=np.float64)
        self.prev_mastery = np.zeros(self.num_buckets, dtype=np.float64)
        self.velocity = np.zeros(self.num_buckets, dtype=np.float64)
        self.counts = np.zeros(self.num_buckets, dtype=np.int64)
        self.step = 0

    def unlocked_buckets(self) -> int:
        """Number of active unlocked buckets (always >= 1; bucket b unlocks once 0..b-1 >= threshold)."""
        unlocked = 1
        for b in range(self.num_buckets - 1):
            if self.mastery[b] >= self.mastery_threshold:
                unlocked = b + 2
            else:
                break
        return unlocked

    def competence(self) -> float:
        """Overall scalar competence in [0, 1]."""
        return float(np.clip(np.mean(self.mastery), 0.0, 1.0))

    def sampling_probs(self) -> np.ndarray:
        """Return a valid probability simplex over the ``num_buckets`` difficulty buckets."""
        u = self.unlocked_buckets()
        probs = np.full(self.num_buckets, self.min_prob, dtype=np.float64)
        remaining = max(0.0, 1.0 - self.min_prob * self.num_buckets)
        if remaining > 0.0:
            unlocked_idx = np.arange(u)
            need = 1.0 - self.mastery[unlocked_idx]
            vel_bonus = self.velocity_weight * np.maximum(0.0, self.velocity[unlocked_idx])
            logits = (need + vel_bonus) / self.temperature
            logits = logits - np.max(logits)
            weights = np.exp(logits)
            weights = weights / np.sum(weights)
            probs[unlocked_idx] += remaining * weights
        # Guarantee exact simplex normalization.
        probs = np.maximum(probs, 0.0)
        probs = probs / np.sum(probs)
        return probs

    def update(self, bucket: int, score: float) -> dict:
        """Update EMA mastery and learning velocity for ``bucket`` from observed ``score`` in [0, 1]."""
        if not 0 <= bucket < self.num_buckets:
            raise ValueError(f"bucket {bucket} out of range [0, {self.num_buckets - 1}]")
        clipped = float(np.clip(score, 0.0, 1.0))
        prev = float(self.mastery[bucket])
        new_m = self.ema_decay * prev + (1.0 - self.ema_decay) * clipped
        self.prev_mastery[bucket] = prev
        self.mastery[bucket] = new_m
        self.velocity[bucket] = new_m - prev
        self.counts[bucket] += 1
        self.step += 1
        return {
            "bucket": bucket,
            "mastery": new_m,
            "velocity": float(self.velocity[bucket]),
            "unlocked": self.unlocked_buckets(),
            "competence": self.competence(),
            "probs": self.sampling_probs().tolist(),
        }

    def sample_bucket(self, rng: np.random.Generator | None = None) -> int:
        """Sample a difficulty bucket according to ``sampling_probs()``."""
        gen = rng if rng is not None else np.random.default_rng()
        probs = self.sampling_probs()
        return int(gen.choice(self.num_buckets, p=probs))

    def state_dict(self) -> dict:
        return {
            "step": self.step,
            "num_buckets": self.num_buckets,
            "unlocked_buckets": self.unlocked_buckets(),
            "competence": self.competence(),
            "mastery": self.mastery.tolist(),
            "velocity": self.velocity.tolist(),
            "counts": self.counts.tolist(),
            "sampling_probs": self.sampling_probs().tolist(),
        }


def default_curriculum(
    s1_steps: int = 200,
    s2_steps: int = 400,
    s3_steps: int = 400,
    lr: float = 2e-4,
    icae_span: int = 128,
) -> Curriculum:
    """OpenPHOTON-like staging with ICAE reconstruction emphasis in S2."""
    return Curriculum(
        stages=(
            StageSpec(
                name="S1_hidden_match",
                steps=s1_steps,
                lr=lr,
                hidden_weight=1.0,
                consistency_weight=0.05,
                icae_span=icae_span,
            ),
            StageSpec(
                name="S2_reconstruction",
                steps=s2_steps,
                lr=lr,
                hidden_weight=0.25,
                icae_weight=1.0,
                recon_mse_weight=0.1,
                consistency_weight=0.05,
                icae_span=icae_span,
            ),
            StageSpec(
                name="S3_lm_kl",
                steps=s3_steps,
                lr=lr * 0.5,
                icae_weight=0.35,
                recon_mse_weight=0.05,
                ntp_weight=1.0,
                kl_weight=0.25,
                consistency_weight=0.02,
                icae_span=icae_span,
            ),
        ),
        target_compression_ratio=4.0,
        injector="soft_prompt",
    )


def recommend_soft_tokens(prompt_tokens: int, ratio: float = 4.0,
                          minimum: int = 16, maximum: int = 256) -> dict:
    """Map prompt length to memory-slot count near the ICAE ~4× sweet spot."""
    if prompt_tokens < 1:
        raise ValueError("prompt_tokens must be positive")
    if ratio < 1:
        raise ValueError("compression ratio must be >= 1")
    ideal = max(minimum, min(maximum, int((prompt_tokens + ratio - 1) // ratio)))
    actual_ratio = prompt_tokens / ideal
    return {
        "prompt_tokens": prompt_tokens,
        "target_ratio": ratio,
        "soft_tokens": ideal,
        "actual_ratio": actual_ratio,
        "warning": (
            None if actual_ratio <= 8
            else "compression >8×; expect detail loss without strong AE pretraining"
        ),
    }


def icae_p0_curriculum(
    ae_steps: int = 400,
    qa_steps: int = 400,
    lr: float = 2e-4,
) -> Curriculum:
    """Paper-faithful P0: full AE pretrain → isolated QA (no raw document at decode)."""
    return Curriculum(
        stages=(
            StageSpec(
                name="P0_full_ae",
                steps=ae_steps,
                lr=lr,
                icae_weight=1.0,  # reused as AE CE weight in train_icae
            ),
            StageSpec(
                name="P0_isolated_qa",
                steps=qa_steps,
                lr=lr * 0.5,
                ntp_weight=1.0,
                kl_weight=0.25,
                icae_weight=0.15,  # keep a little AE so slots stay informative
            ),
        ),
        target_compression_ratio=4.0,
        injector="icae_memory_slots",
        notes=(
            "ICAE P0: LoRA encoder + memory tokens; full AE with [AE]; "
            "Gisting-style isolated QA (document blocked from decoder)."
        ),
    )


def paper_refs() -> list[dict]:
    return [
        {
            "name": "ICAE",
            "venue": "ICLR 2024",
            "takeaway": "Freeze LLM; train encoder (+LoRA) memory slots with AE + LM",
        },
        {
            "name": "500xCompressor",
            "venue": "ACL 2025",
            "takeaway": "KV-conditioned injection keeps more signal at extreme ratios",
        },
        {
            "name": "Gisting",
            "venue": "NeurIPS 2023",
            "takeaway": "Mask so later tokens cannot attend to the raw prompt—only to gist/memory",
        },
        {
            "name": "OpenPHOTON staged distillation",
            "venue": "community (nj-1015)",
            "takeaway": "S1 hidden match → S2 recon → S3 logit/KL without joint PHOTON training",
        },
    ]
