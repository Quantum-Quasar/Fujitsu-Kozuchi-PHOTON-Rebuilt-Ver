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

    class HierarchicalEncoder(nn.Module):
        """Multi-stage chunk compressor (ICAE-style) with recursive consistency.

        Default schedule compresses groups of ``group`` vectors per stage until
        at most ``soft_tokens`` states remain, then resamples directly to
        ``soft_tokens`` slots with a shared low-rank residual MLP (avoiding the
        O(soft_tokens * width^2) parameter explosion and rank-d bottleneck of a
        flat mean-pool + Linear(width, soft_tokens * width) expansion).
        """

        def __init__(
            self,
            width: int,
            soft_tokens: int = 16,
            rank: int = 64,
            group: int = 4,
            stages: int = 3,
            chunk: int = 64,
        ):
            _require_torch()
            super().__init__()
            if width < 1 or soft_tokens < 1 or rank < 1 or group < 2 or stages < 1:
                raise ValueError("invalid HierarchicalEncoder dimensions")
            self.width = width
            self.soft_tokens = soft_tokens
            self.rank = rank
            self.group = group
            self.stages = stages
            self.chunk = chunk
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
            # Shared low-rank slot refinement MLP: O(2 * width * rank) params instead of
            # O(soft_tokens * width^2) (cuts >99% parameters/AdamW VRAM and preserves
            # full multi-slot rank across all soft_tokens).
            self.soft_down = nn.Linear(width, rank, bias=False)
            self.soft_up = nn.Linear(rank, width, bias=False)
            self.soft_bias = nn.Parameter(torch.zeros(soft_tokens, width))
            for up in self.stage_up:
                nn.init.zeros_(up.weight)
            nn.init.zeros_(self.soft_up.weight)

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
            *,
            normalized: bool = False,
        ) -> "torch.Tensor":
            """Compress consecutive groups of states into coarser parents."""
            if not normalized:
                states = self.unit(states)
            count = states.shape[-2]
            remainder = (-count) % self.group
            if remainder:
                states = F.pad(states, (0, 0, 0, remainder))
            grouped = states.reshape(*states.shape[:-2], -1, self.group, self.width)
            logits = self.pool_logits[stage] + (grouped @ self.salience[stage]) * (self.width ** -0.5)
            if remainder:
                logits = logits.clone()
                logits[..., -1, -remainder:] = float("-inf")
            weights = logits.softmax(-1)
            pooled = torch.matmul(weights.unsqueeze(-2), grouped).squeeze(-2)
            flat = grouped.reshape(*grouped.shape[:-2], self.group * self.width)
            residual = self.stage_up[stage](F.silu(self.stage_down[stage](flat)))
            return self.unit(pooled + residual)

        def _resample_slots(self, states: "torch.Tensor") -> "torch.Tensor":
            """Map (batch, n_states, width) to (batch, soft_tokens, width) without collapsing rank."""
            n_states = states.shape[-2]
            if n_states == self.soft_tokens:
                return states
            # 1D linear/area interpolation along sequence dimension preserves positional structure
            # and full rank for both downsampling (n_states > soft_tokens) and upsampling.
            mode = "area" if n_states > self.soft_tokens else "linear"
            x = states.transpose(1, 2)
            if mode == "area":
                out = F.adaptive_avg_pool1d(x, self.soft_tokens)
            else:
                out = F.interpolate(x, size=self.soft_tokens, mode="linear", align_corners=False)
            return out.transpose(1, 2)

        def encode_chunks(self, token_embeds: "torch.Tensor") -> "torch.Tensor":
            """token_embeds: (batch, seq, width) → soft prompts (batch, soft_tokens, width)."""
            if token_embeds.ndim != 3:
                raise ValueError("token_embeds must be ranked (batch, seq, width)")
            batch, seq, width = token_embeds.shape
            if width != self.width:
                raise ValueError(f"expected width {self.width}, got {width}")
            n_full = seq // self.chunk
            rem = seq % self.chunk
            if n_full > 0 and rem == 0:
                chunks = token_embeds.reshape(batch, n_full, self.chunk, self.width).mean(-2)
            elif n_full > 0:
                full_chunks = token_embeds[:, : n_full * self.chunk, :].reshape(
                    batch, n_full, self.chunk, self.width
                ).mean(-2)
                tail_chunk = token_embeds[:, n_full * self.chunk :, :].mean(-2, keepdim=True)
                chunks = torch.cat((full_chunks, tail_chunk), dim=1)
            else:
                chunks = token_embeds.mean(-2, keepdim=True)
            states = self.unit(chunks)
            for stage in range(self.stages):
                if states.shape[-2] <= self.soft_tokens:
                    break
                states = self.compress_stage(states, stage, normalized=True)
            slots = self._resample_slots(states)
            soft = slots + self.soft_up(F.silu(self.soft_down(slots)))
            return self.unit(soft + self.soft_bias)

        def recursive_consistency(
            self,
            token_embeds: "torch.Tensor",
            fine: "torch.Tensor | None" = None,
        ) -> "torch.Tensor":
            """Encourage prefix-aligned consistency on overlapping views without penalizing tail content."""
            if token_embeds.shape[1] < self.chunk * self.group:
                return token_embeds.new_zeros(())
            if fine is None:
                fine = self.encode_chunks(token_embeds)
            trimmed = token_embeds[:, : max(self.chunk, token_embeds.shape[1] // 2), :]
            coarse = self.encode_chunks(trimmed)
            overlap = max(1, self.soft_tokens // 2)
            return F.mse_loss(fine[:, :overlap, :], coarse[:, :overlap, :].detach())

else:  # pragma: no cover

    class HierarchicalEncoder:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs):
            _require_torch()
