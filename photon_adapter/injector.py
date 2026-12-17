"""Condition injectors: Soft Prompt, Cross-Attention, and Sparse Top-k Layer-Gated Injection."""
from __future__ import annotations

from typing import Callable, Literal

import numpy as np

try:
    import torch
    from torch import nn
except ImportError as error:  # pragma: no cover
    torch = None
    nn = None
    _IMPORT_ERROR = error
else:
    _IMPORT_ERROR = None


def _require_torch():
    if _IMPORT_ERROR is not None:
        raise ImportError(
            "photon_adapter injectors require torch; "
            f"import failed: {_IMPORT_ERROR}"
        ) from _IMPORT_ERROR


InjectorKind = Literal["soft_prompt", "cross_attention", "gated_layer_routed"]


def route_topk_layers_np(
    layer_hiddens: list[np.ndarray] | np.ndarray,
    memory: np.ndarray,
    router_logits: np.ndarray,
    alphas: np.ndarray,
    top_k: int,
    inject_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
) -> tuple[list[np.ndarray], np.ndarray]:
    """Sparse top-k layer-gated injection in pure NumPy.

    Selects the ``top_k`` layers with highest ``router_logits``. Unselected layers
    are skipped completely without invoking ``inject_fn``. Selected layers apply
    a zero-init ``tanh(alpha[i])`` residual gate:
    ``out[i] = hidden[i] + tanh(alphas[i]) * inject_fn(hidden[i], memory)``.

    Returns:
        ``(outputs, selected_indices)`` where ``selected_indices`` is a sorted 1D
        integer array of length ``top_k``.
    """
    num_layers = len(layer_hiddens)
    logits = np.asarray(router_logits, dtype=np.float64)
    alpha_arr = np.asarray(alphas, dtype=np.float64)
    if logits.shape != (num_layers,):
        raise ValueError(f"router_logits shape {logits.shape} != ({num_layers},)")
    if alpha_arr.shape != (num_layers,):
        raise ValueError(f"alphas shape {alpha_arr.shape} != ({num_layers},)")
    if top_k < 0 or top_k > num_layers:
        raise ValueError(f"top_k={top_k} must be in [0, {num_layers}]")

    if top_k == 0:
        selected = np.empty((0,), dtype=np.int64)
    elif top_k == num_layers:
        selected = np.arange(num_layers, dtype=np.int64)
    else:
        # Stable descending sort by router_logits for deterministic tie-breaking.
        order = np.argsort(-logits, kind="mergesort")
        selected = np.sort(order[:top_k]).astype(np.int64)

    selected_set = set(int(i) for i in selected.tolist())
    outputs: list[np.ndarray] = []
    for idx in range(num_layers):
        hidden = layer_hiddens[idx]
        if idx not in selected_set:
            outputs.append(hidden)
            continue
        gate = float(np.tanh(alpha_arr[idx]))
        delta = inject_fn(hidden, memory)
        outputs.append(hidden + gate * delta)
    return outputs, selected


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

        Not yet wired into the C++ HierGen runtime. Training can still optimize this
        module against a Torch frozen backbone for research / Phase 2 experiments.
        """

        def __init__(self, width: int, heads: int = 8, dropout: float = 0.0):
            _require_torch()
            super().__init__()
            if width % heads != 0:
                raise ValueError("width must be divisible by heads")
            self.attn = nn.MultiheadAttention(
                width, heads, dropout=dropout, batch_first=True
            )
            self.out_norm = nn.LayerNorm(width)

        def forward(
            self, soft: "torch.Tensor", live_embeds: "torch.Tensor"
        ) -> "torch.Tensor":
            # Queries from the live prompt attend to compressed memories.
            mixed, _ = self.attn(live_embeds, soft, soft, need_weights=False)
            return self.out_norm(live_embeds + mixed)


    class GatedLayerRoutedInjector(nn.Module):
        """Sparse top-k layer-gated cross-attention injector with zero-init tanh(alpha) gates.

        Routes memory injection to only the top-k layers ranked by ``router_logits``;
        all other layers execute an exact identity skip with zero cross-attention compute.
        """

        def __init__(
            self,
            width: int,
            num_layers: int,
            top_k: int,
            heads: int = 8,
            dropout: float = 0.0,
        ):
            _require_torch()
            super().__init__()
            if num_layers < 1:
                raise ValueError("num_layers must be >= 1")
            if not 0 <= top_k <= num_layers:
                raise ValueError(f"top_k={top_k} must be in [0, {num_layers}]")
            if width % heads != 0:
                raise ValueError("width must be divisible by heads")
            self.width = width
            self.num_layers = num_layers
            self.top_k = top_k
            self.router_logits = nn.Parameter(torch.zeros(num_layers))
            self.alphas = nn.Parameter(torch.zeros(num_layers))
            self.cross_attns = nn.ModuleList(
                [CrossAttentionInjector(width, heads=heads, dropout=dropout) for _ in range(num_layers)]
            )

        def selected_layers(self) -> list[int]:
            if self.top_k == 0:
                return []
            if self.top_k == self.num_layers:
                return list(range(self.num_layers))
            _, idx = torch.topk(self.router_logits.detach(), k=self.top_k, largest=True, sorted=True)
            return sorted(int(i) for i in idx.tolist())

        def forward_layer(
            self,
            layer_idx: int,
            soft: "torch.Tensor",
            live_embeds: "torch.Tensor",
            active_layers: set[int] | None = None,
        ) -> "torch.Tensor":
            active = active_layers if active_layers is not None else set(self.selected_layers())
            if layer_idx not in active:
                return live_embeds
            gate = torch.tanh(self.alphas[layer_idx]).to(dtype=live_embeds.dtype)
            mixed = self.cross_attns[layer_idx](soft, live_embeds)
            return live_embeds + gate * (mixed - live_embeds)

        def forward(
            self,
            soft: "torch.Tensor",
            layer_hiddens: list["torch.Tensor"],
        ) -> tuple[list["torch.Tensor"], list[int]]:
            if len(layer_hiddens) != self.num_layers:
                raise ValueError(
                    f"expected {self.num_layers} layer hidden states, got {len(layer_hiddens)}"
                )
            selected = self.selected_layers()
            active = set(selected)
            outputs = [
                self.forward_layer(i, soft, layer_hiddens[i], active_layers=active)
                for i in range(self.num_layers)
            ]
            return outputs, selected


    class ConditionInjector(nn.Module):
        """Factory wrapper selecting Soft Prompt, Cross-Attention, or Gated Layer-Routed injection."""

        def __init__(
            self,
            width: int,
            soft_tokens: int,
            kind: InjectorKind = "soft_prompt",
            heads: int = 8,
            num_layers: int = 1,
            top_k: int = 1,
        ):
            _require_torch()
            super().__init__()
            self.kind = kind
            if kind == "soft_prompt":
                self.impl = SoftPromptInjector(width, soft_tokens)
            elif kind == "cross_attention":
                self.impl = CrossAttentionInjector(width, heads=heads)
            elif kind == "gated_layer_routed":
                self.impl = GatedLayerRoutedInjector(
                    width, num_layers=num_layers, top_k=top_k, heads=heads
                )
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

    class GatedLayerRoutedInjector:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs):
            _require_torch()

    class ConditionInjector:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs):
            _require_torch()
