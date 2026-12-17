"""Minimal LoRA injection for ICAE-style encoders (no peft dependency)."""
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

from photon_adapter.lora import compute_lora_scale


def _require_torch():
    if _IMPORT_ERROR is not None:
        raise ImportError(f"lora_inject requires torch ({_IMPORT_ERROR})") from _IMPORT_ERROR


if nn is not None:

    class LoRALinear(nn.Module):
        """Frozen base Linear + low-rank residual with zero-overhead merge/unmerge."""

        def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 16.0):
            _require_torch()
            super().__init__()
            if rank < 1:
                raise ValueError("LoRA rank must be >= 1")
            self.base = base
            for param in self.base.parameters():
                param.requires_grad_(False)
            in_features = base.in_features
            out_features = base.out_features
            self.rank = rank
            self.alpha = float(alpha)
            self.scale = compute_lora_scale(alpha, rank)
            self.scaling = self.scale  # backward-compatible alias
            self.lora_A = nn.Parameter(torch.zeros(rank, in_features))
            self.lora_B = nn.Parameter(torch.zeros(out_features, rank))
            nn.init.kaiming_uniform_(self.lora_A, a=5 ** 0.5)
            nn.init.zeros_(self.lora_B)
            self.enabled = True
            self.merged = False

        def _delta_weight(self) -> "torch.Tensor":
            base_w = self.base.weight
            a = self.lora_A
            b = self.lora_B
            delta = torch.matmul(b.float(), a.float())
            if self.scale != 1.0:
                delta = delta * self.scale
            return delta.to(device=base_w.device, dtype=base_w.dtype)

        def merge_weights(self) -> bool:
            """Fold ``scale * (B @ A)`` into ``base.weight`` for zero-overhead inference.

            Idempotent: returns True if weights were merged, False if already merged.
            """
            if self.merged:
                return False
            with torch.no_grad():
                self.base.weight.data.add_(self._delta_weight())
            self.merged = True
            return True

        def unmerge_weights(self) -> bool:
            """Restore frozen ``base.weight`` by subtracting ``scale * (B @ A)``.

            Idempotent: returns True if weights were unmerged, False if not merged.
            """
            if not self.merged:
                return False
            with torch.no_grad():
                self.base.weight.data.sub_(self._delta_weight())
            self.merged = False
            return True

        def train(self, mode: bool = True):
            if mode and self.merged:
                self.unmerge_weights()
            return super().train(mode)

        def _lora_delta(self, x: "torch.Tensor") -> "torch.Tensor":
            a = self.lora_A
            b = self.lora_B
            if a.dtype != x.dtype or a.device != x.device:
                a = a.to(device=x.device, dtype=x.dtype)
            if b.dtype != x.dtype or b.device != x.device:
                b = b.to(device=x.device, dtype=x.dtype)
            # Fuse scaling into the [..., r] low-rank activation rather than [..., D_out].
            low_rank = torch.matmul(x, a.transpose(0, 1))
            if self.scale != 1.0:
                low_rank = low_rank * self.scale
            return torch.matmul(low_rank, b.transpose(0, 1))

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            result = self.base(x)
            if self.merged:
                if not self.enabled:
                    return result - self._lora_delta(x)
                return result
            if self.enabled:
                result = result + self._lora_delta(x)
            return result


    def inject_lora_attention(
        model: nn.Module,
        rank: int = 8,
        alpha: float = 16.0,
        target_modules: tuple[str, ...] = ("q_proj", "v_proj"),
    ) -> list[LoRALinear]:
        """Replace attention projections with LoRALinear. Returns trainable LoRA modules."""
        _require_torch()
        created: list[LoRALinear] = []
        backbone = getattr(model, "model", model)
        layers = getattr(backbone, "layers", None)
        if layers is None:
            raise ValueError("model has no .model.layers; cannot inject LoRA")
        for layer in layers:
            attn = getattr(layer, "self_attn", None)
            if attn is None:
                continue
            for name in target_modules:
                module = getattr(attn, name, None)
                if module is None or not isinstance(module, nn.Linear):
                    continue
                wrapped = LoRALinear(module, rank=rank, alpha=alpha)
                setattr(attn, name, wrapped)
                created.append(wrapped)
        if not created:
            raise ValueError("no attention projections were wrapped with LoRA")
        return created


    def set_lora_enabled(lora_modules: list[LoRALinear], enabled: bool) -> None:
        for module in lora_modules:
            module.enabled = enabled


    def merge_lora_modules(lora_modules: list[LoRALinear]) -> int:
        """Merge all unmerged LoRALinear wrappers in-place; returns number merged."""
        return sum(1 for module in lora_modules if module.merge_weights())


    def unmerge_lora_modules(lora_modules: list[LoRALinear]) -> int:
        """Unmerge all merged LoRALinear wrappers in-place; returns number unmerged."""
        return sum(1 for module in lora_modules if module.unmerge_weights())

else:  # pragma: no cover

    class LoRALinear:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs):
            _require_torch()

    def inject_lora_attention(*args, **kwargs):
        _require_torch()

    def set_lora_enabled(*args, **kwargs):
        _require_torch()

    def merge_lora_modules(*args, **kwargs):
        _require_torch()

    def unmerge_lora_modules(*args, **kwargs):
        _require_torch()
