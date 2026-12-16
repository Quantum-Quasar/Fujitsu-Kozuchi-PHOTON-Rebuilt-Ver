"""Condition injectors: Soft Prompt (compatible path) and Cross-Attention (Phase 2+)."""
from __future__ import annotations

from typing import Literal

try:
    import torch
    from torch import nn
    from torch.nn import functional as F
except ImportError as error:  # pragma: no cover
    torch = None
    nn = None
    F = None
    _IMPORT_ERROR = error
else:
    _IMPORT_ERROR = None


def _require_torch():
    if _IMPORT_ERROR is not None:
        raise ImportError(
            "photon_adapter injectors require torch; "
            f"import failed: {_IMPORT_ERROR}"
        ) from _IMPORT_ERROR


InjectorKind = Literal["soft_prompt", "cross_attention"]


if nn is not None:

    class SoftPromptInjector(nn.Module):
        """Prefix soft tokens ahead of the live prompt (existing HierGen-compatible path)."""

        def __init__(self, width: int, soft_tokens: int):
            _require_torch()
            super().__init__()
            self.width = width
            self.soft_tokens = soft_tokens

        def forward(
            self, soft: "torch.Tensor", live_embeds: "torch.Tensor"
        ) -> "torch.Tensor":
            if soft.shape[-1] != self.width or soft.shape[-2] != self.soft_tokens:
                raise ValueError("soft prompt shape mismatch")
            return torch.cat((soft.to(dtype=live_embeds.dtype), live_embeds), dim=-2)

        def export_prefix_tensors(self, soft: "torch.Tensor") -> dict:
            """Map a single soft prompt batch row into sidecar-like prefix tensors."""
            row = soft[0].detach().float().cpu()
            return {
                "soft_prompt": row.numpy(),
                "prefix_tokens": self.soft_tokens,
            }


    class CrossAttentionInjector(nn.Module):
        """Lightweight cross-attention from frozen LLM queries into encoder memories.

        Uses ``F.scaled_dot_product_attention`` (FlashAttention / memory-efficient SDPA)
        and supports pre-projected ``cached_kv`` for repeated decode steps.
        """

        def __init__(self, width: int, heads: int = 8, dropout: float = 0.0):
            _require_torch()
            super().__init__()
            if width % heads != 0:
                raise ValueError("width must be divisible by heads")
            self.width = width
            self.heads = heads
            self.head_dim = width // heads
            self.dropout = dropout
            self.q_proj = nn.Linear(width, width, bias=False)
            self.kv_proj = nn.Linear(width, 2 * width, bias=False)
            self.out_proj = nn.Linear(width, width, bias=False)
            self.out_norm = nn.LayerNorm(width)

        def project_kv(self, soft: "torch.Tensor"):
            b, s, _ = soft.shape
            kv = self.kv_proj(soft).view(b, s, 2, self.heads, self.head_dim)
            return kv[:, :, 0].transpose(1, 2), kv[:, :, 1].transpose(1, 2)

        def forward(
            self,
            soft: "torch.Tensor",
            live_embeds: "torch.Tensor",
            cached_kv=None,
        ) -> "torch.Tensor":
            # Queries from the live prompt attend to compressed memories via fused SDPA.
            b, l, d = live_embeds.shape
            q = self.q_proj(live_embeds).view(b, l, self.heads, self.head_dim).transpose(1, 2)
            if cached_kv is not None:
                k, v = cached_kv
            else:
                k, v = self.project_kv(soft.to(dtype=live_embeds.dtype))
            mixed = F.scaled_dot_product_attention(
                q, k, v, dropout_p=self.dropout if self.training else 0.0,
            ).transpose(1, 2).reshape(b, l, d)
            return self.out_norm(live_embeds + self.out_proj(mixed))


    class ConditionInjector(nn.Module):
        """Factory wrapper selecting Soft Prompt or Cross-Attention injection."""

        def __init__(
            self,
            width: int,
            soft_tokens: int,
            kind: InjectorKind = "soft_prompt",
            heads: int = 8,
        ):
            _require_torch()
            super().__init__()
            self.kind = kind
            if kind == "soft_prompt":
                self.impl = SoftPromptInjector(width, soft_tokens)
            elif kind == "cross_attention":
                self.impl = CrossAttentionInjector(width, heads=heads)
            else:
                raise ValueError(f"unknown injector kind: {kind}")

        def forward(self, soft: "torch.Tensor", live_embeds: "torch.Tensor") -> "torch.Tensor":
            return self.impl(soft, live_embeds)

else:  # pragma: no cover

    class SoftPromptInjector:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs):
            _require_torch()

    class CrossAttentionInjector:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs):
            _require_torch()

    class ConditionInjector:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs):
            _require_torch()
