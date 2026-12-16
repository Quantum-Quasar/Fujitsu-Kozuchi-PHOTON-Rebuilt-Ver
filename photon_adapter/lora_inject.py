"""Minimal LoRA injection for ICAE-style encoders (no peft dependency)."""
from __future__ import annotations

try:
    import torch
    from torch import nn
    from torch.nn import functional as F
except ImportError as error:  # pragma: no cover
    torch = None
    nn = None
    _IMPORT_ERROR = error
else:
    _IMPORT_ERROR = None


def _require_torch():
    if _IMPORT_ERROR is not None:
        raise ImportError(f"lora_inject requires torch ({_IMPORT_ERROR})") from _IMPORT_ERROR


if nn is not None:

    class LoRALinear(nn.Module):
        """Frozen base Linear + low-rank residual."""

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
            self.scaling = alpha / rank
            self.lora_A = nn.Parameter(torch.zeros(rank, in_features))
            self.lora_B = nn.Parameter(torch.zeros(out_features, rank))
            nn.init.kaiming_uniform_(self.lora_A, a=5 ** 0.5)
            nn.init.zeros_(self.lora_B)
            self.enabled = True

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            result = self.base(x)
            if self.enabled:
                a = self.lora_A.to(dtype=x.dtype)
                b = self.lora_B.to(dtype=x.dtype)
                result = result + F.linear(F.linear(x * self.scaling, a), b)
            return result


    def inject_lora_attention(model: nn.Module, rank: int = 8, alpha: float = 16.0,
                              target_modules: tuple[str, ...] = ("q_proj", "v_proj")) -> list[LoRALinear]:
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


    def unwrap_lora_attention(model: nn.Module) -> int:
        """Restore original frozen nn.Linear projections wrapped by inject_lora_attention."""
        _require_torch()
        restored = 0
        backbone = getattr(model, "model", model)
        layers = getattr(backbone, "layers", None)
        if layers is None:
            return 0
        for layer in layers:
            attn = getattr(layer, "self_attn", None)
            if attn is None:
                continue
            for name, module in list(attn.named_children()):
                if isinstance(module, LoRALinear):
                    setattr(attn, name, module.base)
                    restored += 1
        return restored


    def set_lora_enabled(lora_modules: list[LoRALinear], enabled: bool) -> None:
        for module in lora_modules:
            module.enabled = enabled

else:  # pragma: no cover

    class LoRALinear:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs):
            _require_torch()

    def inject_lora_attention(*args, **kwargs):
        _require_torch()

    def unwrap_lora_attention(*args, **kwargs):
        _require_torch()

    def set_lora_enabled(*args, **kwargs):
        _require_torch()
