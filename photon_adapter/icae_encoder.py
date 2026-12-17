"""ICAE-style encoder: frozen LLM + LoRA/DoRA + learnable memory token embeddings.

Memory slots are the last-k hidden states after running
[context embeddings || memory token embeddings] through the LoRA-adapted LLM.
Supports Activation Beacon multi-ratio sampling (ICLR 2025, arXiv:2401.03462).
"""
from __future__ import annotations

import random

try:
    import torch
    from torch import nn
except ImportError as error:  # pragma: no cover
    torch = None
    nn = None
    _IMPORT_ERROR = error
else:
    _IMPORT_ERROR = None

from photon_adapter.kv_cache import keep_last_kv
from photon_adapter.lora_inject import inject_lora_attention, set_lora_enabled


def _require_torch():
    if _IMPORT_ERROR is not None:
        raise ImportError(f"icae_encoder requires torch ({_IMPORT_ERROR})") from _IMPORT_ERROR


def sample_beacon_ratio(
    ratios: tuple[int, ...] = (2, 4, 8, 16),
    rng=None,
) -> int:
    """Sample a random compression ratio for Activation Beacon training (ICLR 2025).

    Reference: Zhang et al., *Soaring from 4K to 400K: Extending LLM's Context
    with Activation Beacon* (ICLR 2025, arXiv:2401.03462).
    """
    if not ratios:
        raise ValueError("ratios must be a non-empty sequence of positive integers")
    validated = tuple(int(r) for r in ratios)
    if any(r < 1 for r in validated):
        raise ValueError("all beacon compression ratios must be >= 1")
    chooser = rng if rng is not None else random
    return int(chooser.choice(validated))


def active_soft_tokens_for_ratio(
    seq_len: int,
    max_soft_tokens: int,
    ratio: int,
) -> int:
    """Compute active memory slot count for ``seq_len`` at compression ``ratio``."""
    if seq_len < 1:
        raise ValueError("seq_len must be >= 1")
    if max_soft_tokens < 1:
        raise ValueError("max_soft_tokens must be >= 1")
    if ratio < 1:
        raise ValueError("ratio must be >= 1")
    return max(1, min(max_soft_tokens, (seq_len + ratio - 1) // ratio))


if nn is not None:

    class ICAEEncoder(nn.Module):
        def __init__(
            self,
            model: nn.Module,
            width: int,
            soft_tokens: int = 128,
            lora_rank: int = 8,
            lora_alpha: float = 16.0,
            inject: str = "soft_prompt",
            use_dora: bool = False,
        ):
            _require_torch()
            super().__init__()
            if soft_tokens < 1:
                raise ValueError("soft_tokens must be >= 1")
            if inject not in {"soft_prompt", "kv"}:
                raise ValueError("inject must be soft_prompt or kv")
            self.width = width
            self.soft_tokens = soft_tokens
            self.inject = inject
            self.use_dora = bool(use_dora)
            self.model = model
            self.memory_embeddings = nn.Parameter(torch.randn(soft_tokens, width) * 0.02)
            # Special control tokens for decoder-side AE / isolated QA (ICAE [AE]).
            self.ae_embedding = nn.Parameter(torch.randn(width) * 0.02)
            self.qa_embedding = nn.Parameter(torch.randn(width) * 0.02)
            self.lora_modules = inject_lora_attention(
                model, rank=lora_rank, alpha=lora_alpha, use_dora=self.use_dora,
            )

        @staticmethod
        def sample_beacon_ratio(ratios: tuple[int, ...] = (2, 4, 8, 16), rng=None) -> int:
            return sample_beacon_ratio(ratios=ratios, rng=rng)

        def named_trainable_parameters(self) -> list[tuple[str, "torch.nn.Parameter"]]:
            named: list[tuple[str, "torch.nn.Parameter"]] = [
                ("memory_embeddings", self.memory_embeddings),
                ("ae_embedding", self.ae_embedding),
                ("qa_embedding", self.qa_embedding),
            ]
            for idx, module in enumerate(self.lora_modules):
                named.append((f"lora.{idx}.lora_A", module.lora_A))
                named.append((f"lora.{idx}.lora_B", module.lora_B))
                if getattr(module, "magnitude", None) is not None:
                    named.append((f"lora.{idx}.magnitude", module.magnitude))
            return named

        def trainable_parameters(self):
            return [param for _, param in self.named_trainable_parameters()]

        def _resolve_active_slots(self, active_soft_tokens: int | None) -> int:
            k = self.soft_tokens if active_soft_tokens is None else int(active_soft_tokens)
            if not (1 <= k <= self.soft_tokens):
                raise ValueError(
                    f"active_soft_tokens must be in [1, {self.soft_tokens}], got {k}"
                )
            return k

        def _memory_inputs(
            self,
            context_embeds: "torch.Tensor",
            active_soft_tokens: int | None = None,
        ) -> "torch.Tensor":
            if context_embeds.ndim != 3:
                raise ValueError("context_embeds must be (batch, seq, width)")
            k = self._resolve_active_slots(active_soft_tokens)
            batch = context_embeds.shape[0]
            mem = self.memory_embeddings[:k].to(dtype=context_embeds.dtype)
            mem = mem.unsqueeze(0).expand(batch, -1, -1)
            return torch.cat((context_embeds, mem), dim=1)

        def encode(
            self,
            context_embeds: "torch.Tensor",
            active_soft_tokens: int | None = None,
        ) -> "torch.Tensor":
            """context_embeds: (batch, seq, width) → memory slots (batch, k, width)."""
            k = self._resolve_active_slots(active_soft_tokens)
            inputs = self._memory_inputs(context_embeds, active_soft_tokens=k)
            set_lora_enabled(self.lora_modules, True)
            # Encoder path: LoRA on; gradients flow into LoRA + memory embeddings.
            hidden = self.model.model(inputs_embeds=inputs, use_cache=False).last_hidden_state
            return hidden[:, -k:, :]

        def encode_kv(
            self,
            context_embeds: "torch.Tensor",
            active_soft_tokens: int | None = None,
            sink_tokens: int = 0,
            retrieval_head_mask=None,
        ):
            """Return (past_kv_memory_only, memory_hidden) for KV injection decode."""
            k = self._resolve_active_slots(active_soft_tokens)
            inputs = self._memory_inputs(context_embeds, active_soft_tokens=k)
            set_lora_enabled(self.lora_modules, True)
            # Use the backbone so we get last_hidden_state + past_key_values together.
            out = self.model.model(inputs_embeds=inputs, use_cache=True)
            past = keep_last_kv(
                out.past_key_values,
                k,
                sink_tokens=sink_tokens,
                retrieval_head_mask=retrieval_head_mask,
            )
            memory = out.last_hidden_state[:, -k:, :]
            return past, memory

        def ae_prefix(self, memory: "torch.Tensor") -> "torch.Tensor":
            """Soft-prompt: memory || [AE]. KV mode: [AE] only (memory lives in past_kv)."""
            ae = self.ae_embedding.to(dtype=memory.dtype).view(1, 1, -1).expand(memory.shape[0], 1, -1)
            if self.inject == "kv":
                return ae
            return torch.cat((memory, ae), dim=1)

        def qa_prefix(self, memory: "torch.Tensor", question_embeds: "torch.Tensor") -> "torch.Tensor":
            """Soft-prompt: memory||[QA]||question. KV: [QA]||question (doc blocked)."""
            qa = self.qa_embedding.to(dtype=memory.dtype).view(1, 1, -1).expand(memory.shape[0], 1, -1)
            if self.inject == "kv":
                return torch.cat((qa, question_embeds), dim=1)
            return torch.cat((memory, qa, question_embeds), dim=1)

        @staticmethod
        def decode_frozen(
            model: nn.Module,
            inputs_embeds: "torch.Tensor",
            lora_modules: list | None = None,
            past_key_values=None,
        ) -> "torch.Tensor":
            """Run the frozen decoder; disable LoRA so slots stay decoder-compatible."""
            if lora_modules is not None:
                set_lora_enabled(lora_modules, False)
            return model(
                inputs_embeds=inputs_embeds,
                past_key_values=past_key_values,
                use_cache=False,
            ).logits

else:  # pragma: no cover

    class ICAEEncoder:  # type: ignore[no-redef]
        @staticmethod
        def sample_beacon_ratio(ratios: tuple[int, ...] = (2, 4, 8, 16), rng=None) -> int:
            return sample_beacon_ratio(ratios=ratios, rng=rng)

        def __init__(self, *args, **kwargs):
            _require_torch()
