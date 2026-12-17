"""ICAE-style encoder: frozen LLM + LoRA/VeRA/SVFT + learnable memory token embeddings.

Memory slots are either:
  - ``encoder_kind="icae"`` (default): the last-k hidden states after running
    [context embeddings || memory token embeddings] through the adapted LLM.
  - ``encoder_kind="perceiver"``: O(L * M) Perceiver cross-attention bottleneck
    from M learnable latents into L context embeddings.
"""
from __future__ import annotations

try:
    import torch
    from torch import nn
except ImportError as error:  # pragma: no cover
    torch = None
    nn = None
    _IMPORT_ERROR = error
else:
    _IMPORT_ERROR = None

from photon_adapter.encoder import PerceiverEncoder
from photon_adapter.kv_cache import keep_last_kv
from photon_adapter.lora import AdapterConfig
from photon_adapter.lora_inject import (
    inject_adapter_attention,
    merge_adapters,
    set_lora_enabled,
    unmerge_adapters,
)


def _require_torch():
    if _IMPORT_ERROR is not None:
        raise ImportError(f"icae_encoder requires torch ({_IMPORT_ERROR})") from _IMPORT_ERROR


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
            *,
            adapter_type: str = "lora",
            adapter_config: AdapterConfig | None = None,
            encoder_kind: str = "icae",
            perceiver_heads: int = 8,
            perceiver_layers: int = 2,
        ):
            _require_torch()
            super().__init__()
            if soft_tokens < 1:
                raise ValueError("soft_tokens must be >= 1")
            if inject not in {"soft_prompt", "kv"}:
                raise ValueError("inject must be soft_prompt or kv")
            if encoder_kind not in {"icae", "perceiver"}:
                raise ValueError("encoder_kind must be icae or perceiver")
            self.width = width
            self.soft_tokens = soft_tokens
            self.inject = inject
            self.encoder_kind = encoder_kind
            self.model = model
            self.memory_embeddings = nn.Parameter(torch.randn(soft_tokens, width) * 0.02)
            # Special control tokens for decoder-side AE / isolated QA (ICAE [AE]).
            self.ae_embedding = nn.Parameter(torch.randn(width) * 0.02)
            self.qa_embedding = nn.Parameter(torch.randn(width) * 0.02)
            self.perceiver: PerceiverEncoder | None = None
            if encoder_kind == "perceiver":
                self.perceiver = PerceiverEncoder(
                    width=width,
                    num_latents=soft_tokens,
                    heads=perceiver_heads,
                    layers=perceiver_layers,
                )
                self.lora_modules = []
            elif adapter_config is not None:
                self.lora_modules = inject_adapter_attention(model, config=adapter_config)
            else:
                self.lora_modules = inject_adapter_attention(
                    model,
                    adapter_type=adapter_type,
                    rank=lora_rank,
                    alpha=lora_alpha,
                )

        def trainable_parameters(self):
            params = [self.memory_embeddings, self.ae_embedding, self.qa_embedding]
            if self.perceiver is not None:
                params.extend(list(self.perceiver.parameters()))
            for module in self.lora_modules:
                if hasattr(module, "adapter_parameters"):
                    params.extend(module.adapter_parameters())
                else:
                    params.extend([module.lora_A, module.lora_B])
            return params

        def merge_adapters(self) -> None:
            merge_adapters(self.lora_modules)

        def unmerge_adapters(self) -> None:
            unmerge_adapters(self.lora_modules)

        def _memory_inputs(self, context_embeds: "torch.Tensor") -> "torch.Tensor":
            if context_embeds.ndim != 3:
                raise ValueError("context_embeds must be (batch, seq, width)")
            batch = context_embeds.shape[0]
            mem = self.memory_embeddings.to(dtype=context_embeds.dtype)
            mem = mem.unsqueeze(0).expand(batch, -1, -1)
            return torch.cat((context_embeds, mem), dim=1)

        def encode(self, context_embeds: "torch.Tensor") -> "torch.Tensor":
            """context_embeds: (batch, seq, width) → memory slots (batch, soft_tokens, width)."""
            if self.perceiver is not None:
                return self.perceiver(context_embeds)
            inputs = self._memory_inputs(context_embeds)
            set_lora_enabled(self.lora_modules, True)
            # Encoder path: adapter on; gradients flow into adapter + memory embeddings.
            hidden = self.model.model(inputs_embeds=inputs, use_cache=False).last_hidden_state
            return hidden[:, -self.soft_tokens :, :]

        def encode_kv(self, context_embeds: "torch.Tensor"):
            """Return (past_kv_memory_only, memory_hidden) for KV injection decode."""
            if self.perceiver is not None:
                memory = self.perceiver(context_embeds)
                set_lora_enabled(self.lora_modules, False)
                out = self.model.model(inputs_embeds=memory, use_cache=True)
                past = keep_last_kv(out.past_key_values, self.soft_tokens)
                return past, memory
            inputs = self._memory_inputs(context_embeds)
            set_lora_enabled(self.lora_modules, True)
            # Use the backbone so we get last_hidden_state + past_key_values together.
            out = self.model.model(inputs_embeds=inputs, use_cache=True)
            past = keep_last_kv(out.past_key_values, self.soft_tokens)
            memory = out.last_hidden_state[:, -self.soft_tokens :, :]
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
            """Run the frozen decoder; disable adapters so slots stay decoder-compatible."""
            if lora_modules is not None:
                set_lora_enabled(lora_modules, False)
            return model(
                inputs_embeds=inputs_embeds,
                past_key_values=past_key_values,
                use_cache=False,
            ).logits

else:  # pragma: no cover

    class ICAEEncoder:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs):
            _require_torch()
