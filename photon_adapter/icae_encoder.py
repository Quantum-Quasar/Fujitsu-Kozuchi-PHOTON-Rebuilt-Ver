"""ICAE-style encoder: frozen LLM + LoRA + learnable memory token embeddings.

Memory slots are the last-k hidden states after running
[context embeddings || memory token embeddings] through the LoRA-adapted LLM.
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

from photon_adapter.kv_cache import keep_last_kv
from photon_adapter.lora_inject import inject_lora_attention, set_lora_enabled


def _require_torch():
    if _IMPORT_ERROR is not None:
        raise ImportError(f"icae_encoder requires torch ({_IMPORT_ERROR})") from _IMPORT_ERROR


def shallow_copy_kv(past_key_values):
    """Return a fresh DynamicCache/tuple sharing the same (k, v) tensors (zero GPU copy).

    Prevents HuggingFace ``DynamicCache.update()`` from mutating a shared cache in-place
    across multiple ``decode_frozen`` calls in the same training step.
    """
    if past_key_values is None:
        return None
    rope_offset = getattr(past_key_values, "_photon_rope_offset", None)
    if hasattr(past_key_values, "key_cache") and hasattr(past_key_values, "value_cache"):
        from transformers import DynamicCache

        copied = DynamicCache()
        copied.key_cache = list(past_key_values.key_cache)
        copied.value_cache = list(past_key_values.value_cache)
        if hasattr(past_key_values, "_seen_tokens"):
            copied._seen_tokens = past_key_values._seen_tokens
        if rope_offset is not None:
            copied._photon_rope_offset = rope_offset
        return copied
    if hasattr(past_key_values, "to_legacy_cache"):
        from transformers import DynamicCache

        copied = DynamicCache.from_legacy_cache(past_key_values.to_legacy_cache())
        if rope_offset is not None:
            copied._photon_rope_offset = rope_offset
        return copied
    return tuple(past_key_values)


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
            self.model = model
            self.memory_embeddings = nn.Parameter(torch.randn(soft_tokens, width) * 0.02)
            # Special control tokens for decoder-side AE / isolated QA (ICAE [AE]).
            self.ae_embedding = nn.Parameter(torch.randn(width) * 0.02)
            self.qa_embedding = nn.Parameter(torch.randn(width) * 0.02)
            self.lora_modules = inject_lora_attention(model, rank=lora_rank, alpha=lora_alpha)

        def trainable_parameters(self):
            params = [self.memory_embeddings, self.ae_embedding, self.qa_embedding]
            for module in self.lora_modules:
                params.extend([module.lora_A, module.lora_B])
            return params

        def _memory_inputs(self, context_embeds: "torch.Tensor") -> "torch.Tensor":
            if context_embeds.ndim != 3:
                raise ValueError("context_embeds must be (batch, seq, width)")
            batch = context_embeds.shape[0]
            mem = self.memory_embeddings.to(dtype=context_embeds.dtype)
            mem = mem.unsqueeze(0).expand(batch, -1, -1)
            return torch.cat((context_embeds, mem), dim=1)

        def encode(self, context_embeds: "torch.Tensor") -> "torch.Tensor":
            """context_embeds: (batch, seq, width) → memory slots (batch, soft_tokens, width)."""
            inputs = self._memory_inputs(context_embeds)
            set_lora_enabled(self.lora_modules, True)
            # Encoder path: LoRA on; gradients flow into LoRA + memory embeddings.
            # .contiguous() releases the S_doc prefix hidden-state storage (~85-90% VRAM).
            hidden = self.model.model(inputs_embeds=inputs, use_cache=False).last_hidden_state
            return hidden[:, -self.soft_tokens :, :].contiguous()

        def encode_kv(self, context_embeds: "torch.Tensor"):
            """Return (past_kv_memory_only, memory_hidden) for KV injection decode."""
            inputs = self._memory_inputs(context_embeds)
            set_lora_enabled(self.lora_modules, True)
            # Use the backbone so we get last_hidden_state + past_key_values together.
            out = self.model.model(inputs_embeds=inputs, use_cache=True)
            past = keep_last_kv(out.past_key_values, self.soft_tokens)
            # Record original context length so decode_frozen can assign positive causal
            # RoPE positions (L + K, ...) rather than negative relative distances (K - L).
            try:
                past._photon_rope_offset = int(context_embeds.shape[1])
            except AttributeError:
                pass
            # KV mode only reads memory.shape/dtype in ae_prefix/qa_prefix; detaching and
            # making contiguous avoids pinning the full last_hidden_state autograd graph.
            memory = out.last_hidden_state[:, -self.soft_tokens :, :].detach().contiguous()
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
            logits_to_keep: int | None = None,
            position_ids=None,
        ) -> "torch.Tensor":
            """Run the frozen decoder; disable LoRA so slots stay decoder-compatible."""
            if lora_modules is not None:
                set_lora_enabled(lora_modules, False)
            if past_key_values is not None:
                past_key_values = shallow_copy_kv(past_key_values)
                rope_offset = getattr(past_key_values, "_photon_rope_offset", None)
                if position_ids is None and rope_offset is not None and rope_offset > 0:
                    past_len = (
                        past_key_values.get_seq_length()
                        if hasattr(past_key_values, "get_seq_length")
                        else 0
                    )
                    seq_len = inputs_embeds.shape[1]
                    start = int(rope_offset) + int(past_len)
                    position_ids = torch.arange(
                        start, start + seq_len, device=inputs_embeds.device, dtype=torch.long
                    ).unsqueeze(0).expand(inputs_embeds.shape[0], -1)
            kwargs = {
                "inputs_embeds": inputs_embeds,
                "past_key_values": past_key_values,
                "use_cache": False,
            }
            if position_ids is not None:
                kwargs["position_ids"] = position_ids
            if logits_to_keep is not None and hasattr(model, "model") and hasattr(model, "lm_head"):
                try:
                    hidden = model.model(**kwargs).last_hidden_state
                except TypeError:
                    kwargs.pop("position_ids", None)
                    hidden = model.model(**kwargs).last_hidden_state
                return model.lm_head(hidden[:, -logits_to_keep:, :])
            try:
                return model(**kwargs).logits
            except TypeError:
                kwargs.pop("position_ids", None)
                return model(**kwargs).logits

else:  # pragma: no cover

    class ICAEEncoder:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs):
            _require_torch()
