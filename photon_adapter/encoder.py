"""Hierarchical encoder that compresses long prompts into few soft tokens."""
from __future__ import annotations

try:
    import torch
    from torch import nn
    from torch.nn import functional as F
except ImportError as error:  # pragma: no cover - optional until training
    torch = None
    nn = None
    F = None
    _IMPORT_ERROR = error
else:
    _IMPORT_ERROR = None


def _require_torch():
    if _IMPORT_ERROR is not None:
        raise ImportError(
            "photon_adapter encoder training requires torch; "
            f"import failed: {_IMPORT_ERROR}"
        ) from _IMPORT_ERROR


if nn is not None:

    class PerceiverChunkBottleneck(nn.Module):
        """P-slot Perceiver cross-attention bottleneck over chunk token states."""

        def __init__(self, width: int, chunk_slots: int, perceiver_dim: int):
            _require_torch()
            super().__init__()
            if not (1 <= chunk_slots <= 16 and 1 <= perceiver_dim <= 2048):
                raise ValueError("invalid PerceiverChunkBottleneck dimensions")
            self.width = width
            self.chunk_slots = chunk_slots
            self.perceiver_dim = perceiver_dim
            self.perceiver_q = nn.Parameter(
                torch.randn(chunk_slots, perceiver_dim) * (perceiver_dim ** -0.5)
            )
            self.perceiver_k = nn.Linear(width, perceiver_dim, bias=False)
            self.perceiver_v = nn.Linear(width, perceiver_dim, bias=False)
            self.perceiver_o = nn.Linear(perceiver_dim, width, bias=False)
            nn.init.zeros_(self.perceiver_o.weight)

        @staticmethod
        def _unit(x: "torch.Tensor") -> "torch.Tensor":
            x = x.float()
            return x * x.square().mean(-1, keepdim=True).clamp_min(1e-12).rsqrt()

        def forward(
            self,
            states: "torch.Tensor",
            mask: "torch.Tensor | None" = None,
        ) -> "torch.Tensor":
            normed = self._unit(states)
            k = self.perceiver_k(normed)
            v = self.perceiver_v(normed)
            logits = torch.einsum("pd,...cd->...pc", self.perceiver_q, k) / (
                self.perceiver_dim ** 0.5
            )
            if mask is not None:
                logits = logits.masked_fill(~mask.unsqueeze(-2), -torch.inf)
            attn = logits.softmax(-1)
            ctx = torch.einsum("...pc,...cd->...pd", attn, v)
            slot_mean = torch.einsum("...pc,...cw->...pw", attn, normed)
            return slot_mean + self.perceiver_o(ctx)

    class HierarchicalEncoder(nn.Module):
        """Multi-stage chunk compressor (ICAE-style) with recursive consistency.

        Default schedule compresses groups of ``group`` vectors per stage until
        at most ``soft_tokens`` states remain, then projects to soft prompts.
        """

        def __init__(
            self,
            width: int,
            soft_tokens: int = 16,
            rank: int = 64,
            group: int = 4,
            stages: int = 3,
            chunk: int = 64,
            early_layers: int = 0,
            chunk_slots: int = 1,
            perceiver_dim: int | None = None,
        ):
            _require_torch()
            super().__init__()
            if width < 1 or soft_tokens < 1 or rank < 1 or group < 2 or stages < 1:
                raise ValueError("invalid HierarchicalEncoder dimensions")
            if not (0 <= early_layers <= 64 and 1 <= chunk_slots <= 16):
                raise ValueError("invalid early_layers or chunk_slots")
            self.width = width
            self.soft_tokens = soft_tokens
            self.rank = rank
            self.group = group
            self.stages = stages
            self.chunk = chunk
            self.early_layers = early_layers
            self.chunk_slots = chunk_slots
            self.perceiver_dim = (perceiver_dim or rank) if chunk_slots > 1 else 0
            self.perceiver = (
                PerceiverChunkBottleneck(width, chunk_slots, self.perceiver_dim)
                if chunk_slots > 1
                else None
            )
            self.stage_down = nn.ModuleList(
                [nn.Linear(group * width, rank, bias=False) for _ in range(stages)]
            )
            self.stage_up = nn.ModuleList(
                [nn.Linear(rank, width, bias=False) for _ in range(stages)]
            )
            self.salience = nn.ParameterList(
                [nn.Parameter(torch.zeros(width)) for _ in range(stages)]
            )
            self.pool_logits = nn.ParameterList(
                [nn.Parameter(torch.zeros(group)) for _ in range(stages)]
            )
            self.to_soft = nn.Linear(width, soft_tokens * width, bias=False)
            self.soft_bias = nn.Parameter(torch.zeros(soft_tokens, width))
            for up in self.stage_up:
                nn.init.zeros_(up.weight)
            nn.init.zeros_(self.to_soft.weight)

        @staticmethod
        def unit(x: "torch.Tensor") -> "torch.Tensor":
            x = x.float()
            return x * x.square().mean(-1, keepdim=True).clamp_min(1e-12).rsqrt()

        def _pad_groups(self, states: "torch.Tensor") -> "torch.Tensor":
            count = states.shape[-2]
            remainder = (-count) % self.group
            if remainder:
                states = F.pad(states, (0, 0, 0, remainder))
            return states

        def compress_stage(
            self,
            states: "torch.Tensor",
            stage: int,
            normalized: bool = False,
        ) -> "torch.Tensor":
            """Compress consecutive groups of states into coarser parents."""
            if not normalized:
                states = self.unit(states)
            states = self._pad_groups(states)
            grouped = states.reshape(*states.shape[:-2], -1, self.group, self.width)
            logits = self.pool_logits[stage] + grouped @ self.salience[stage] / (self.width ** 0.5)
            pooled = (logits.softmax(-1).unsqueeze(-1) * grouped).sum(-2)
            flat = grouped.reshape(*grouped.shape[:-2], self.group * self.width)
            residual = self.stage_up[stage](F.silu(self.stage_down[stage](flat)))
            return self.unit(pooled + residual)

        def encode_chunks(self, token_embeds: "torch.Tensor") -> "torch.Tensor":
            """token_embeds: (batch, seq, width) → soft prompts (batch, soft_tokens, width)."""
            if token_embeds.ndim != 3:
                raise ValueError("token_embeds must be ranked (batch, seq, width)")
            batch, seq, width = token_embeds.shape
            if width != self.width:
                raise ValueError(f"expected width {self.width}, got {width}")
            pad = (-seq) % self.chunk
            if pad:
                token_embeds = F.pad(token_embeds, (0, 0, 0, pad))
            chunked = token_embeds.reshape(batch, -1, self.chunk, self.width)
            if self.perceiver is not None:
                slots = self.perceiver(chunked)
                states = self.unit(slots.reshape(batch, -1, self.width))
            else:
                chunks = chunked.mean(-2)
                states = self.unit(chunks)
            for stage in range(self.stages):
                if states.shape[-2] <= self.soft_tokens:
                    break
                states = self.compress_stage(states, stage, normalized=True)
            # Mean-pool remaining coarse states, then expand to soft token slots.
            parent = states.mean(-2)
            soft = self.to_soft(parent).reshape(batch, self.soft_tokens, self.width)
            return self.unit(soft + self.soft_bias)

        def recursive_consistency(
            self,
            token_embeds: "torch.Tensor",
            fine: "torch.Tensor | None" = None,
        ) -> "torch.Tensor":
            """Encourage stage-k(stage-k+1(x)) ≈ stage-k(x) on overlapping views."""
            if token_embeds.shape[1] < self.chunk * self.group:
                return token_embeds.new_zeros(())
            if fine is None:
                fine = self.encode_chunks(token_embeds)
            # Drop the last chunk-equivalent span and re-encode for a coarser view.
            trimmed = token_embeds[:, : max(self.chunk, token_embeds.shape[1] // 2), :]
            coarse = self.encode_chunks(trimmed)
            return F.mse_loss(fine, coarse)

else:  # pragma: no cover

    class PerceiverChunkBottleneck:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs):
            _require_torch()

    class HierarchicalEncoder:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs):
            _require_torch()
