"""Staged distillation curriculum (ICAE + OpenPHOTON-inspired).

S1 Hidden matching   — soft tokens align to frozen teacher hidden states
S2 Reconstruction    — ICAE autoencoding over prompt spans
S3 LM / KL distill   — response NTP (+ optional teacher KL) with soft prompts

Recommended compression ratio ≈ 4× (ICAE sweet spot). Extreme ratios (>8×)
need stronger pretraining; 500xCompressor-style KV injection is Phase-3+.
"""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import asdict, dataclass
from functools import lru_cache
from typing import Sequence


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

    def total_steps(self) -> int:
        """Total number of training steps across all stages (cached)."""
        starts, ends, _ = _cached_curriculum_tables(self)
        return ends[-1] if ends else 0

    def stage_boundaries(self) -> tuple[tuple[int, int], ...]:
        """Return cached ``(start_step, end_step)`` half-open intervals per stage."""
        starts, ends, _ = _cached_curriculum_tables(self)
        return tuple(zip(starts, ends))

    def stage_by_name(self, name: str) -> StageSpec:
        """O(1) cached lookup of a stage by name."""
        _, _, by_name = _cached_curriculum_tables(self)
        if name not in by_name:
            raise KeyError(f"unknown curriculum stage: {name!r}")
        return by_name[name]

    def stage_for_step(self, global_step: int) -> tuple[int, StageSpec, int]:
        """O(log S) cached lookup returning ``(stage_idx, stage_spec, local_step)``."""
        if global_step < 0:
            raise ValueError(f"global_step must be >= 0, got {global_step}")
        starts, ends, _ = _cached_curriculum_tables(self)
        if not ends:
            raise ValueError("curriculum has no stages")
        total = ends[-1]
        if global_step >= total:
            raise IndexError(f"global_step {global_step} out of range [0, {total})")
        # bisect_right on cumulative ends gives the first stage with end > global_step.
        idx = bisect_right(ends, global_step)
        return idx, self.stages[idx], global_step - starts[idx]

    def build_index(
        self,
        sample_lengths: Sequence[int] | None = None,
        *,
        num_samples: int | None = None,
        pace_by_length: bool = True,
    ) -> "CachedCurriculumIndex":
        """Build a pre-sorted, pre-indexed step/sample cache for this curriculum."""
        return CachedCurriculumIndex(
            self,
            sample_lengths=sample_lengths,
            num_samples=num_samples,
            pace_by_length=pace_by_length,
        )


@lru_cache(maxsize=128)
def _cached_curriculum_tables(
    curriculum: Curriculum,
) -> tuple[tuple[int, ...], tuple[int, ...], dict[str, StageSpec]]:
    starts: list[int] = []
    ends: list[int] = []
    by_name: dict[str, StageSpec] = {}
    cursor = 0
    for stage in curriculum.stages:
        if stage.steps < 0:
            raise ValueError(f"stage {stage.name!r} has negative steps: {stage.steps}")
        starts.append(cursor)
        cursor += stage.steps
        ends.append(cursor)
        by_name[stage.name] = stage
    return tuple(starts), tuple(ends), by_name


class CachedCurriculumIndex:
    """Precomputed stage boundary and sample order cache for zero-rescan step indexing.

    Precomputes cumulative stage boundaries once and pre-sorts sample indices once
    (by length/difficulty when ``sample_lengths`` is provided), avoiding per-step
    linear stage scans and repeated sample sorting during training loops.
    """

    def __init__(
        self,
        curriculum: Curriculum,
        sample_lengths: Sequence[int] | None = None,
        *,
        num_samples: int | None = None,
        pace_by_length: bool = True,
    ) -> None:
        self.curriculum = curriculum
        starts, ends, by_name = _cached_curriculum_tables(curriculum)
        self._starts = starts
        self._ends = ends
        self._by_name = by_name
        self.total_steps = ends[-1] if ends else 0
        self.pace_by_length = pace_by_length

        if sample_lengths is not None:
            lengths = tuple(int(x) for x in sample_lengths)
            n = len(lengths)
            if num_samples is not None and num_samples != n:
                raise ValueError(f"num_samples ({num_samples}) != len(sample_lengths) ({n})")
            self._lengths: tuple[int, ...] | None = lengths
            if pace_by_length and n > 0:
                # Single upfront sort (stable by original index).
                self._ordered_indices: tuple[int, ...] = tuple(
                    sorted(range(n), key=lambda i: lengths[i])
                )
            else:
                self._ordered_indices = tuple(range(n))
        else:
            n = 0 if num_samples is None else int(num_samples)
            if n < 0:
                raise ValueError("num_samples must be >= 0")
            self._lengths = None
            self._ordered_indices = tuple(range(n))

        self.num_samples = len(self._ordered_indices)
        # Precompute per-stage active sample slice sizes for length-paced progression:
        # earlier stages draw from the shorter/easier prefix; final stage sees 100%.
        num_stages = len(curriculum.stages)
        stage_pool_sizes: list[int] = []
        for idx in range(num_stages):
            if self.num_samples == 0:
                stage_pool_sizes.append(0)
            elif not pace_by_length or num_stages <= 1:
                stage_pool_sizes.append(self.num_samples)
            else:
                frac = (idx + 1) / num_stages
                stage_pool_sizes.append(max(1, int(round(self.num_samples * frac))))
        self._stage_pool_sizes = tuple(stage_pool_sizes)
        self._sort_count = 1 if (sample_lengths is not None and pace_by_length and self.num_samples > 0) else 0

    @property
    def sort_count(self) -> int:
        """Number of times sample ordering was sorted (always <= 1)."""
        return self._sort_count

    @property
    def ordered_indices(self) -> tuple[int, ...]:
        """Cached sample index ordering."""
        return self._ordered_indices

    def resolve_step(self, global_step: int) -> tuple[int, StageSpec, int]:
        """O(log S) resolution of ``global_step`` -> ``(stage_idx, stage, local_step)``."""
        if global_step < 0 or global_step >= self.total_steps:
            raise IndexError(f"global_step {global_step} out of range [0, {self.total_steps})")
        idx = bisect_right(self._ends, global_step)
        return idx, self.curriculum.stages[idx], global_step - self._starts[idx]

    def sample_index_for_step(self, global_step: int) -> int:
        """O(log S) + O(1) lookup of the training sample index for ``global_step``."""
        if self.num_samples == 0:
            raise ValueError("no samples registered in CachedCurriculumIndex")
        stage_idx, _, local_step = self.resolve_step(global_step)
        pool_size = self._stage_pool_sizes[stage_idx]
        return self._ordered_indices[local_step % pool_size]

    def batch_indices_for_step(self, global_step: int, batch_size: int) -> list[int]:
        """Return ``batch_size`` cached sample indices for ``global_step`` in O(batch_size)."""
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        if self.num_samples == 0:
            raise ValueError("no samples registered in CachedCurriculumIndex")
        stage_idx, _, local_step = self.resolve_step(global_step)
        pool_size = self._stage_pool_sizes[stage_idx]
        base = (local_step * batch_size) % pool_size
        order = self._ordered_indices
        return [order[(base + offset) % pool_size] for offset in range(batch_size)]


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


@lru_cache(maxsize=512)
def _recommend_soft_tokens_cached(
    prompt_tokens: int,
    ratio: float,
    minimum: int,
    maximum: int,
) -> tuple[int, float, int, float, str | None]:
    ideal = max(minimum, min(maximum, int((prompt_tokens + ratio - 1) // ratio)))
    actual_ratio = prompt_tokens / ideal
    warning = (
        None
        if actual_ratio <= 8
        else "compression >8×; expect detail loss without strong AE pretraining"
    )
    return prompt_tokens, ratio, ideal, actual_ratio, warning


def recommend_soft_tokens(prompt_tokens: int, ratio: float = 4.0,
                          minimum: int = 16, maximum: int = 256) -> dict:
    """Map prompt length to memory-slot count near the ICAE ~4× sweet spot."""
    if prompt_tokens < 1:
        raise ValueError("prompt_tokens must be positive")
    if ratio < 1:
        raise ValueError("compression ratio must be >= 1")
    pt, r, ideal, actual_ratio, warning = _recommend_soft_tokens_cached(
        prompt_tokens, float(ratio), minimum, maximum
    )
    return {
        "prompt_tokens": pt,
        "target_ratio": r,
        "soft_tokens": ideal,
        "actual_ratio": actual_ratio,
        "warning": warning,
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
