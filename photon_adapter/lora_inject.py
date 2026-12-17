"""Minimal LoRA/DoRA injection, LoRA+ param groups, and Schedule-Free AdamW (no peft/schedulefree deps)."""
from __future__ import annotations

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
        raise ImportError(f"lora_inject requires torch ({_IMPORT_ERROR})") from _IMPORT_ERROR


def _is_lora_plus_b_param(name: str) -> bool:
    """Return True for LoRA-B or zero-initialized *_up projections (LoRA+, ICML 2024)."""
    lower = name.lower()
    if "lora_b" in lower:
        return True
    return any(part.endswith("_up") for part in lower.split("."))


def build_lora_plus_param_groups(
    model_or_params,
    base_lr: float,
    ratio: float = 8.0,
    weight_decay: float = 0.0,
) -> list[dict]:
    """Build LoRA+ asymmetric parameter groups (Hayou et al., ICML 2024, arXiv:2402.12354).

    Assigns ``ratio * base_lr`` to ``lora_B`` and zero-initialized ``*_up``
    projections, and ``base_lr`` to ``lora_A``, ``*_down``, DoRA ``magnitude``,
    and all remaining trainable parameters.
    """
    if base_lr <= 0.0:
        raise ValueError("base_lr must be > 0")
    if ratio <= 0.0:
        raise ValueError("ratio must be > 0")

    if hasattr(model_or_params, "named_parameters"):
        named_iter = list(model_or_params.named_parameters())
    else:
        items = list(model_or_params)
        if items and isinstance(items[0], tuple) and len(items[0]) == 2 and isinstance(items[0][0], str):
            named_iter = items
        else:
            named_iter = [(f"param_{idx}", param) for idx, param in enumerate(items)]

    base_group = []
    high_group = []
    for name, param in named_iter:
        if getattr(param, "requires_grad", True) is False:
            continue
        if _is_lora_plus_b_param(name):
            high_group.append(param)
        else:
            base_group.append(param)

    groups: list[dict] = []
    if base_group:
        groups.append({
            "params": base_group,
            "lr": float(base_lr),
            "weight_decay": float(weight_decay),
            "group_name": "lora_A_base",
        })
    if high_group:
        groups.append({
            "params": high_group,
            "lr": float(base_lr * ratio),
            "weight_decay": float(weight_decay),
            "group_name": "lora_B_high",
        })
    return groups


if nn is not None:

    class LoRALinear(nn.Module):
        """Frozen base Linear + low-rank residual (LoRA or DoRA, arXiv:2402.09353)."""

        def __init__(
            self,
            base: nn.Linear,
            rank: int = 8,
            alpha: float = 16.0,
            use_dora: bool = False,
        ):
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
            self.use_dora = bool(use_dora)
            self.lora_A = nn.Parameter(torch.zeros(rank, in_features))
            self.lora_B = nn.Parameter(torch.zeros(out_features, rank))
            nn.init.kaiming_uniform_(self.lora_A, a=5 ** 0.5)
            nn.init.zeros_(self.lora_B)
            if self.use_dora:
                # Per-output-channel L2 norm of W_0; base.weight stays untouched.
                self.magnitude = nn.Parameter(base.weight.detach().float().norm(p=2, dim=1))
            else:
                self.magnitude = None
            self.enabled = True

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            if not self.enabled:
                return self.base(x)
            a = self.lora_A.to(dtype=x.dtype)
            b = self.lora_B.to(dtype=x.dtype)
            lora_delta_x = (x @ a.transpose(0, 1) @ b.transpose(0, 1)) * self.scaling
            if not self.use_dora:
                return self.base(x) + lora_delta_x
            # DoRA (ICML 2024 Oral, §2.3): W' = m * (W_0 + s * B A) / sg(||W_0 + s * B A||_c).
            # Base weights remain untouched and the norm denominator is detached.
            w_eff = self.base.weight.detach().float() + (
                self.lora_B.detach().float() @ self.lora_A.detach().float()
            ) * self.scaling
            weight_norm = w_eff.norm(p=2, dim=1).clamp_min(1e-12)
            combined = F.linear(x, self.base.weight) + lora_delta_x
            scale = (self.magnitude.float() / weight_norm).to(dtype=combined.dtype)
            result = combined * scale
            if self.base.bias is not None:
                result = result + self.base.bias.to(dtype=result.dtype)
            return result


    def inject_lora_attention(
        model: nn.Module,
        rank: int = 8,
        alpha: float = 16.0,
        target_modules: tuple[str, ...] = ("q_proj", "v_proj"),
        use_dora: bool = False,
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
                wrapped = LoRALinear(module, rank=rank, alpha=alpha, use_dora=use_dora)
                setattr(attn, name, wrapped)
                created.append(wrapped)
        if not created:
            raise ValueError("no attention projections were wrapped with LoRA")
        return created


    def set_lora_enabled(lora_modules: list[LoRALinear], enabled: bool) -> None:
        for module in lora_modules:
            module.enabled = enabled


    class ScheduleFreeAdamW(torch.optim.Optimizer):
        """Pure-PyTorch Schedule-Free AdamW (Defazio et al., NeurIPS 2024, arXiv:2405.15682).

        Maintains primal-averaging iterates ``(y, z)`` in-place:
        call ``.train()`` before training steps and ``.eval()`` before evaluation
        or checkpoint snapshotting.
        """

        def __init__(
            self,
            params,
            lr: float = 1e-3,
            betas: tuple[float, float] = (0.9, 0.999),
            eps: float = 1e-8,
            weight_decay: float = 0.0,
            warmup_steps: int = 0,
            r: float = 0.0,
            weight_lr_power: float = 2.0,
        ):
            if lr <= 0.0:
                raise ValueError("lr must be > 0")
            if not (0.0 < betas[0] < 1.0 and 0.0 <= betas[1] < 1.0):
                raise ValueError("invalid betas")
            defaults = dict(
                lr=lr,
                betas=betas,
                eps=eps,
                weight_decay=weight_decay,
                warmup_steps=warmup_steps,
                r=r,
                weight_lr_power=weight_lr_power,
                k=0,
                weight_sum=0.0,
                lr_max=-1.0,
                train_mode=True,
            )
            super().__init__(params, defaults)

        @torch.no_grad()
        def eval(self) -> None:
            """Switch parameters from training point ``y`` to averaged point ``x``."""
            for group in self.param_groups:
                if group["train_mode"]:
                    beta1 = group["betas"][0]
                    for p in group["params"]:
                        state = self.state[p]
                        if "z" in state:
                            p.data.lerp_(end=state["z"], weight=1.0 - 1.0 / beta1)
                    group["train_mode"] = False

        @torch.no_grad()
        def train(self) -> None:
            """Switch parameters from averaged point ``x`` to training point ``y``."""
            for group in self.param_groups:
                if not group["train_mode"]:
                    beta1 = group["betas"][0]
                    for p in group["params"]:
                        state = self.state[p]
                        if "z" in state:
                            p.data.lerp_(end=state["z"], weight=1.0 - beta1)
                    group["train_mode"] = True

        @torch.no_grad()
        def step(self, closure=None):
            loss = None
            if closure is not None:
                with torch.enable_grad():
                    loss = closure()
            for group in self.param_groups:
                if not group["train_mode"]:
                    self.train()
                beta1, beta2 = group["betas"]
                eps = group["eps"]
                wd = group["weight_decay"]
                k = group["k"]
                warmup = group["warmup_steps"]
                sched = (k + 1) / warmup if k < warmup else 1.0
                lr = group["lr"] * sched
                lr_max = group["lr_max"] = max(lr, group["lr_max"])
                weight = ((k + 1) ** group["r"]) * (lr_max ** group["weight_lr_power"])
                weight_sum = group["weight_sum"] = group["weight_sum"] + weight
                ckp1 = weight / weight_sum if weight_sum > 0.0 else 0.0
                bc2 = 1.0 - beta2 ** (k + 1)
                adaptive_y_lr = lr * (1.0 - beta1 * (1.0 - ckp1))

                for p in group["params"]:
                    if p.grad is None:
                        continue
                    grad = p.grad.data
                    state = self.state[p]
                    if "z" not in state:
                        state["z"] = p.data.clone()
                        state["exp_avg_sq"] = torch.zeros_like(p.data)
                    z = state["z"]
                    v = state["exp_avg_sq"]
                    v.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
                    denom = v.div(bc2).sqrt().add_(eps)
                    update = grad.div(denom)
                    if wd != 0.0:
                        update = update.add(p.data, alpha=wd)
                    p.data.lerp_(end=z, weight=ckp1).sub_(update, alpha=adaptive_y_lr)
                    z.sub_(update, alpha=lr)
                group["k"] = k + 1
            return loss

else:  # pragma: no cover

    class LoRALinear:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs):
            _require_torch()

    def inject_lora_attention(*args, **kwargs):
        _require_torch()

    def set_lora_enabled(*args, **kwargs):
        _require_torch()

    class ScheduleFreeAdamW:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs):
            _require_torch()
