"""Hierarchical and Perceiver O(L * M) encoders that compress long prompts into few soft tokens."""
from __future__ import annotations

import numpy as np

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


def perceiver_cross_attn_np(
    context: np.ndarray,
    latents: np.ndarray,
    w_q: np.ndarray,
    w_k: np.ndarray,
    w_v: np.ndarray,
    w_o: np.ndarray,
    num_heads: int = 4,
) -> np.ndarray:
    """Pure-NumPy O(L * M) multi-head Perceiver cross-attention bottleneck.

    Queries come from ``latents`` (M slots) and keys/values come from ``context``
    (L tokens), avoiding the O(L^2) self-attention matrix.

    Args:
        context: ``(L, D)`` or ``(B, L, D)`` float array.
        latents: ``(M, D)`` or ``(B, M, D)`` float array.
        w_q, w_k, w_v, w_o: ``(D, D)`` projection matrices.
        num_heads: Number of attention heads (must divide ``D``).

    Returns:
        Updated latents with residual connection, matching ``latents`` rank
        (``(M, D)`` for 2D input or ``(B, M, D)`` for 3D input).
    """
    squeeze = context.ndim == 2 and latents.ndim == 2
    ctx = context[None, :, :] if context.ndim == 2 else context
    lat = latents[None, :, :] if latents.ndim == 2 else latents
    if ctx.ndim != 3 or lat.ndim != 3:
        raise ValueError("context and latents must be 2D or 3D arrays")
    b, l_len, d_model = ctx.shape
    b_lat, m_len, d_lat = lat.shape
    if d_model != d_lat:
        raise ValueError(f"width mismatch: context={d_model}, latents={d_lat}")
    if b_lat == 1 and b > 1:
        lat = np.broadcast_to(lat, (b, m_len, d_model))
    elif b_lat != b:
        raise ValueError(f"batch mismatch: context={b}, latents={b_lat}")
    if num_heads < 1 or d_model % num_heads != 0:
        raise ValueError(f"width {d_model} must be divisible by num_heads {num_heads}")

    head_dim = d_model // num_heads
    scale = 1.0 / np.sqrt(float(head_dim))

    q = (lat @ w_q).reshape(b, m_len, num_heads, head_dim).transpose(0, 2, 1, 3)
    k = (ctx @ w_k).reshape(b, l_len, num_heads, head_dim).transpose(0, 2, 1, 3)
    v = (ctx @ w_v).reshape(b, l_len, num_heads, head_dim).transpose(0, 2, 1, 3)

    # Attention matrix is (B, H, M, L) — linear in context length L.
    scores = np.matmul(q, k.swapaxes(-1, -2)) * scale
    scores = scores - np.max(scores, axis=-1, keepdims=True)
    probs = np.exp(scores)
    probs = probs / np.sum(probs, axis=-1, keepdims=True)

    mixed = np.matmul(probs, v).transpose(0, 2, 1, 3).reshape(b, m_len, d_model)
    out = lat + (mixed @ w_o)
    return out[0] if squeeze else out


if nn is not None:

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

        def compress_stage(self, states: "torch.Tensor", stage: int) -> "torch.Tensor":
            """Compress consecutive groups of states into coarser parents."""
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
            chunks = token_embeds.reshape(batch, -1, self.chunk, self.width).mean(-2)
            states = self.unit(chunks)
            for stage in range(self.stages):
                if states.shape[-2] <= self.soft_tokens:
                    break
                states = self.compress_stage(states, stage)
            # Mean-pool remaining coarse states, then expand to soft token slots.
            parent = states.mean(-2)
            soft = self.to_soft(parent).reshape(batch, self.soft_tokens, self.width)
            return self.unit(soft + self.soft_bias)

        def recursive_consistency(
            self, token_embeds: "torch.Tensor"
        ) -> "torch.Tensor":
            """Encourage stage-k(stage-k+1(x)) ≈ stage-k(x) on overlapping views."""
            if token_embeds.shape[1] < self.chunk * self.group:
                return token_embeds.new_zeros(())
            fine = self.encode_chunks(token_embeds)
            # Drop the last chunk-equivalent span and re-encode for a coarser view.
            trimmed = token_embeds[:, : max(self.chunk, token_embeds.shape[1] // 2), :]
            coarse = self.encode_chunks(trimmed)
            return F.mse_loss(fine, coarse)


    class PerceiverEncoder(nn.Module):
        """O(L * M) Perceiver cross-attention bottleneck encoder.

        Compresses arbitrary-length context ``(B, L, D)`` into ``M = num_latents``
        memory slots via cross-attention from learned latents followed by optional
        latent-space self-attention blocks (cost O(M^2) with M << L).
        """

        def __init__(
            self,
            width: int,
            num_latents: int = 64,
            heads: int = 8,
            layers: int = 2,
            dropout: float = 0.0,
            mlp_ratio: float = 2.0,
        ):
            _require_torch()
            super().__init__()
            if width < 1 or num_latents < 1 or heads < 1 or layers < 1:
                raise ValueError("invalid PerceiverEncoder dimensions")
            if width % heads != 0:
                raise ValueError("width must be divisible by heads")
            self.width = width
            self.num_latents = num_latents
            self.soft_tokens = num_latents
            self.heads = heads
            self.layers = layers
            self.latents = nn.Parameter(torch.randn(num_latents, width) * 0.02)
            self.cross_q_norm = nn.LayerNorm(width)
            self.cross_kv_norm = nn.LayerNorm(width)
            self.cross_attn = nn.MultiheadAttention(
                width, heads, dropout=dropout, batch_first=True
            )
            hidden_dim = max(width, int(width * mlp_ratio))
            self.cross_ffn_norm = nn.LayerNorm(width)
            self.cross_ffn = nn.Sequential(
                nn.Linear(width, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, width),
            )
            self.latent_blocks = nn.ModuleList([
                nn.ModuleDict({
                    "norm1": nn.LayerNorm(width),
                    "attn": nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True),
                    "norm2": nn.LayerNorm(width),
                    "ffn": nn.Sequential(
                        nn.Linear(width, hidden_dim),
                        nn.SiLU(),
                        nn.Linear(hidden_dim, width),
                    ),
                })
                for _ in range(max(0, layers - 1))
            ])
            self.out_norm = nn.LayerNorm(width)

        def forward(self, context_embeds: "torch.Tensor") -> "torch.Tensor":
            if context_embeds.ndim != 3:
                raise ValueError("context_embeds must be (batch, seq, width)")
            batch, _seq, width = context_embeds.shape
            if width != self.width:
                raise ValueError(f"expected width {self.width}, got {width}")
            lat = self.latents.to(dtype=context_embeds.dtype).unsqueeze(0).expand(batch, -1, -1)
            q = self.cross_q_norm(lat)
            kv = self.cross_kv_norm(context_embeds)
            mixed, _ = self.cross_attn(q, kv, kv, need_weights=False)
            lat = lat + mixed
            lat = lat + self.cross_ffn(self.cross_ffn_norm(lat))
            for block in self.latent_blocks:
                h = block["norm1"](lat)
                sa, _ = block["attn"](h, h, h, need_weights=False)
                lat = lat + sa
                lat = lat + block["ffn"](block["norm2"](lat))
            return self.out_norm(lat)

        def encode_chunks(self, token_embeds: "torch.Tensor") -> "torch.Tensor":
            return self.forward(token_embeds)

else:  # pragma: no cover

    class HierarchicalEncoder:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs):
            _require_torch()

    class PerceiverEncoder:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs):
            _require_torch()
