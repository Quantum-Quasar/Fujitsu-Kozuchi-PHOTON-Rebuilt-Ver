"""Minimal LoRA / VeRA / SVFT injection with fused merge/unmerge (no peft dependency)."""
from __future__ import annotations

import numpy as np

from photon_adapter.lora import (
    AdapterConfig,
    SharedBasisRegistry,
    svft_banded_indices,
    svft_banded_matrix,
    svft_delta_weight,
    vera_delta_weight,
)

try:
    import torch
    from torch import nn
except ImportError as error:  # pragma: no cover
    torch = None
    nn = None
    _IMPORT_ERROR = error
else:
    _IMPORT_ERROR = None

_DEFAULT_VERA_REGISTRY = SharedBasisRegistry()


def _require_torch():
    if _IMPORT_ERROR is not None:
        raise ImportError(f"lora_inject requires torch ({_IMPORT_ERROR})") from _IMPORT_ERROR


# ---------------------------------------------------------------------------
# Pure-NumPy reference adapter layers (always available, zero torch dependency)
# ---------------------------------------------------------------------------


class _NumpyAdapterBase:
    """Base frozen linear + mergeable residual adapter in pure NumPy."""

    def __init__(self, weight: np.ndarray, bias: np.ndarray | None = None):
        if weight.ndim != 2:
            raise ValueError("weight must be 2D (out_features, in_features)")
        self.weight = np.array(weight, dtype=np.float32, copy=True)
        self.bias = None if bias is None else np.array(bias, dtype=np.float32, copy=True)
        self.out_features, self.in_features = self.weight.shape
        self.enabled = True
        self.merged = False
        self._merged_delta: np.ndarray | None = None

    def adapter_parameters(self) -> list[np.ndarray]:
        raise NotImplementedError

    def delta_weight(self) -> np.ndarray:
        raise NotImplementedError

    def _adapter_forward(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def merge(self) -> None:
        """Fuse delta_weight() into base weight for zero-overhead inference."""
        if self.merged:
            return
        delta = self.delta_weight().astype(self.weight.dtype, copy=False)
        self.weight = self.weight + delta
        self._merged_delta = delta
        self.merged = True

    def unmerge(self) -> None:
        """Subtract previously fused delta_weight() to restore exact base weights."""
        if not self.merged:
            return
        delta = (
            self._merged_delta
            if self._merged_delta is not None
            else self.delta_weight().astype(self.weight.dtype, copy=False)
        )
        self.weight = self.weight - delta
        self._merged_delta = None
        self.merged = False

    def forward(self, x: np.ndarray) -> np.ndarray:
        out = x @ self.weight.T
        if self.bias is not None:
            out = out + self.bias
        if self.enabled and not self.merged:
            out = out + self._adapter_forward(x)
        return out

    __call__ = forward


class NumpyLoRALinear(_NumpyAdapterBase):
    """Pure-NumPy LoRA linear layer with fused merge/unmerge."""

    def __init__(
        self,
        weight: np.ndarray,
        bias: np.ndarray | None = None,
        rank: int = 8,
        alpha: float = 16.0,
        seed: int = 0,
    ):
        super().__init__(weight, bias)
        if rank < 1:
            raise ValueError("LoRA rank must be >= 1")
        self.rank = rank
        self.scaling = float(alpha) / float(rank)
        rng = np.random.default_rng(seed)
        bound = np.sqrt(3.0 / float(self.in_features))
        self.lora_A = rng.uniform(-bound, bound, size=(rank, self.in_features)).astype(np.float32)
        self.lora_B = np.zeros((self.out_features, rank), dtype=np.float32)

    def adapter_parameters(self) -> list[np.ndarray]:
        return [self.lora_A, self.lora_B]

    def delta_weight(self) -> np.ndarray:
        return (self.lora_B @ self.lora_A) * self.scaling

    def _adapter_forward(self, x: np.ndarray) -> np.ndarray:
        return ((x @ self.lora_A.T) @ self.lora_B.T) * self.scaling


class NumpyVeRALinear(_NumpyAdapterBase):
    """Pure-NumPy VeRA linear layer using shared frozen basis + trainable scaling vectors."""

    def __init__(
        self,
        weight: np.ndarray,
        bias: np.ndarray | None = None,
        rank: int = 256,
        seed: int = 42,
        d_init: float = 0.1,
        registry: SharedBasisRegistry | None = None,
    ):
        super().__init__(weight, bias)
        if rank < 1:
            raise ValueError("VeRA rank must be >= 1")
        self.rank = rank
        self.seed = seed
        reg = registry if registry is not None else _DEFAULT_VERA_REGISTRY
        self.A, self.B = reg.get_numpy(self.in_features, self.out_features, rank, seed=seed)
        self.lambda_d = np.full((rank,), float(d_init), dtype=np.float32)
        self.lambda_b = np.zeros((self.out_features,), dtype=np.float32)

    def adapter_parameters(self) -> list[np.ndarray]:
        return [self.lambda_d, self.lambda_b]

    def delta_weight(self) -> np.ndarray:
        return vera_delta_weight(self.A, self.B, self.lambda_d, self.lambda_b)

    def _adapter_forward(self, x: np.ndarray) -> np.ndarray:
        return (((x @ self.A.T) * self.lambda_d) @ self.B.T) * self.lambda_b


class NumpySVFTLinear(_NumpyAdapterBase):
    """Pure-NumPy SVFT linear layer using frozen top-k SVD basis + sparse banded M."""

    def __init__(
        self,
        weight: np.ndarray,
        bias: np.ndarray | None = None,
        k: int = 16,
        bandwidth: int = 1,
    ):
        super().__init__(weight, bias)
        if k < 1:
            raise ValueError("SVFT k must be >= 1")
        if bandwidth < 0:
            raise ValueError("SVFT bandwidth must be >= 0")
        u_full, _s_full, vt_full = np.linalg.svd(self.weight.astype(np.float32), full_matrices=False)
        eff_k = min(int(k), u_full.shape[1])
        self.k = eff_k
        self.bandwidth = min(int(bandwidth), eff_k - 1)
        self.U = np.ascontiguousarray(u_full[:, :eff_k], dtype=np.float32)
        self.Vt = np.ascontiguousarray(vt_full[:eff_k, :], dtype=np.float32)
        self.band_rows, self.band_cols = svft_banded_indices(self.k, self.bandwidth)
        self.coeffs = np.zeros((self.band_rows.shape[0],), dtype=np.float32)

    def adapter_parameters(self) -> list[np.ndarray]:
        return [self.coeffs]

    def delta_weight(self) -> np.ndarray:
        return svft_delta_weight(self.U, self.Vt, self.coeffs, self.bandwidth)

    def _adapter_forward(self, x: np.ndarray) -> np.ndarray:
        m = svft_banded_matrix(self.coeffs, self.k, self.bandwidth)
        return ((x @ self.Vt.T) @ m.T) @ self.U.T


# ---------------------------------------------------------------------------
# PyTorch adapter layers (optional; requires torch)
# ---------------------------------------------------------------------------


if nn is not None:

    class _TorchAdapterMixin:
        """Shared merge/unmerge lifecycle for Torch adapter linear wrappers."""

        base: nn.Linear
        enabled: bool
        merged: bool
        _merged_delta: "torch.Tensor | None"

        def adapter_parameters(self) -> list[nn.Parameter]:
            raise NotImplementedError

        def delta_weight(self) -> "torch.Tensor":
            raise NotImplementedError

        @torch.no_grad()
        def merge(self) -> None:
            """Fuse delta_weight() into base.weight for zero-overhead inference."""
            if self.merged:
                return
            delta = self.delta_weight().to(
                device=self.base.weight.device,
                dtype=self.base.weight.dtype,
            )
            self.base.weight.data.add_(delta)
            self._merged_delta = delta.detach().clone()
            self.merged = True

        @torch.no_grad()
        def unmerge(self) -> None:
            """Subtract fused delta_weight() to restore exact base.weight."""
            if not self.merged:
                return
            delta = (
                self._merged_delta
                if self._merged_delta is not None
                else self.delta_weight().to(
                    device=self.base.weight.device,
                    dtype=self.base.weight.dtype,
                )
            )
            self.base.weight.data.sub_(delta)
            self._merged_delta = None
            self.merged = False


    class LoRALinear(_TorchAdapterMixin, nn.Module):
        """Frozen base Linear + low-rank residual with fused merge/unmerge."""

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
            self.merged = False
            self._merged_delta = None

        def adapter_parameters(self) -> list[nn.Parameter]:
            return [self.lora_A, self.lora_B]

        def delta_weight(self) -> "torch.Tensor":
            return (self.lora_B @ self.lora_A) * self.scaling

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            result = self.base(x)
            if self.enabled and not self.merged:
                a = self.lora_A.to(dtype=x.dtype)
                b = self.lora_B.to(dtype=x.dtype)
                result = result + (x @ a.transpose(0, 1) @ b.transpose(0, 1)) * self.scaling
            return result


    class VeRALinear(_TorchAdapterMixin, nn.Module):
        """Frozen base Linear + VeRA shared-basis scaling adapter."""

        def __init__(
            self,
            base: nn.Linear,
            rank: int = 256,
            seed: int = 42,
            d_init: float = 0.1,
            registry: SharedBasisRegistry | None = None,
        ):
            _require_torch()
            super().__init__()
            if rank < 1:
                raise ValueError("VeRA rank must be >= 1")
            self.base = base
            for param in self.base.parameters():
                param.requires_grad_(False)
            in_features = base.in_features
            out_features = base.out_features
            self.rank = rank
            self.seed = seed
            reg = registry if registry is not None else _DEFAULT_VERA_REGISTRY
            a_shared, b_shared = reg.get_torch(
                in_features,
                out_features,
                rank,
                seed=seed,
                device=base.weight.device,
                dtype=torch.float32,
            )
            self.register_buffer("vera_A", a_shared, persistent=False)
            self.register_buffer("vera_B", b_shared, persistent=False)
            self.lambda_d = nn.Parameter(torch.full((rank,), float(d_init)))
            self.lambda_b = nn.Parameter(torch.zeros(out_features))
            self.enabled = True
            self.merged = False
            self._merged_delta = None

        def adapter_parameters(self) -> list[nn.Parameter]:
            return [self.lambda_d, self.lambda_b]

        def delta_weight(self) -> "torch.Tensor":
            a = self.vera_A.to(device=self.lambda_d.device, dtype=self.lambda_d.dtype)
            b = self.vera_B.to(device=self.lambda_b.device, dtype=self.lambda_b.dtype)
            return ((self.lambda_b[:, None] * b) * self.lambda_d[None, :]) @ a

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            result = self.base(x)
            if self.enabled and not self.merged:
                a = self.vera_A.to(device=x.device, dtype=x.dtype)
                b = self.vera_B.to(device=x.device, dtype=x.dtype)
                ld = self.lambda_d.to(dtype=x.dtype)
                lb = self.lambda_b.to(dtype=x.dtype)
                delta_out = (((x @ a.transpose(0, 1)) * ld) @ b.transpose(0, 1)) * lb
                result = result + delta_out
            return result


    class SVFTLinear(_TorchAdapterMixin, nn.Module):
        """Frozen base Linear + SVFT truncated-SVD sparse-banded adapter."""

        def __init__(self, base: nn.Linear, k: int = 16, bandwidth: int = 1):
            _require_torch()
            super().__init__()
            if k < 1:
                raise ValueError("SVFT k must be >= 1")
            if bandwidth < 0:
                raise ValueError("SVFT bandwidth must be >= 0")
            self.base = base
            for param in self.base.parameters():
                param.requires_grad_(False)
            with torch.no_grad():
                u_full, _s_full, vt_full = torch.linalg.svd(
                    base.weight.detach().float(), full_matrices=False
                )
            eff_k = min(int(k), int(u_full.shape[1]))
            eff_bw = min(int(bandwidth), eff_k - 1)
            self.k = eff_k
            self.bandwidth = eff_bw
            self.register_buffer("svft_U", u_full[:, :eff_k].contiguous(), persistent=False)
            self.register_buffer("svft_Vt", vt_full[:eff_k, :].contiguous(), persistent=False)
            rows_np, cols_np = svft_banded_indices(eff_k, eff_bw)
            self.register_buffer("band_rows", torch.from_numpy(rows_np), persistent=False)
            self.register_buffer("band_cols", torch.from_numpy(cols_np), persistent=False)
            self.coeffs = nn.Parameter(torch.zeros(len(rows_np)))
            self.enabled = True
            self.merged = False
            self._merged_delta = None

        def adapter_parameters(self) -> list[nn.Parameter]:
            return [self.coeffs]

        def _banded_m(self, dtype: "torch.dtype", device: "torch.device") -> "torch.Tensor":
            m = torch.zeros((self.k, self.k), dtype=dtype, device=device)
            m[self.band_rows.to(device=device), self.band_cols.to(device=device)] = (
                self.coeffs.to(device=device, dtype=dtype)
            )
            return m

        def delta_weight(self) -> "torch.Tensor":
            device = self.coeffs.device
            dtype = self.coeffs.dtype
            u = self.svft_U.to(device=device, dtype=dtype)
            vt = self.svft_Vt.to(device=device, dtype=dtype)
            m = self._banded_m(dtype=dtype, device=device)
            return (u @ m) @ vt

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            result = self.base(x)
            if self.enabled and not self.merged:
                u = self.svft_U.to(device=x.device, dtype=x.dtype)
                vt = self.svft_Vt.to(device=x.device, dtype=x.dtype)
                m = self._banded_m(dtype=x.dtype, device=x.device)
                delta_out = ((x @ vt.transpose(0, 1)) @ m.transpose(0, 1)) @ u.transpose(0, 1)
                result = result + delta_out
            return result


    def inject_adapter_attention(
        model: nn.Module,
        *,
        adapter_type: str = "lora",
        rank: int = 8,
        alpha: float = 16.0,
        vera_rank: int = 256,
        vera_seed: int = 42,
        vera_d_init: float = 0.1,
        svft_k: int = 16,
        svft_bandwidth: int = 1,
        target_modules: tuple[str, ...] = ("q_proj", "v_proj"),
        registry: SharedBasisRegistry | None = None,
        config: AdapterConfig | None = None,
    ) -> list[nn.Module]:
        """Replace attention projections with LoRALinear, VeRALinear, or SVFTLinear."""
        _require_torch()
        if config is not None:
            adapter_type = config.adapter_type
            rank = config.rank
            alpha = config.alpha
            vera_rank = config.vera_rank
            vera_seed = config.vera_seed
            vera_d_init = config.vera_d_init
            svft_k = config.svft_k
            svft_bandwidth = config.svft_bandwidth
            target_modules = config.target_modules
        if adapter_type not in ("lora", "vera", "svft"):
            raise ValueError(f"unsupported adapter_type: {adapter_type!r}")
        created: list[nn.Module] = []
        backbone = getattr(model, "model", model)
        layers = getattr(backbone, "layers", None)
        if layers is None:
            raise ValueError("model has no .model.layers; cannot inject adapter")
        reg = registry if registry is not None else _DEFAULT_VERA_REGISTRY
        for layer in layers:
            attn = getattr(layer, "self_attn", None)
            if attn is None:
                continue
            for name in target_modules:
                module = getattr(attn, name, None)
                if module is None or not isinstance(module, nn.Linear):
                    continue
                if adapter_type == "lora":
                    wrapped: nn.Module = LoRALinear(module, rank=rank, alpha=alpha)
                elif adapter_type == "vera":
                    wrapped = VeRALinear(
                        module,
                        rank=vera_rank,
                        seed=vera_seed,
                        d_init=vera_d_init,
                        registry=reg,
                    )
                else:
                    wrapped = SVFTLinear(module, k=svft_k, bandwidth=svft_bandwidth)
                setattr(attn, name, wrapped)
                created.append(wrapped)
        if not created:
            raise ValueError(f"no attention projections were wrapped with {adapter_type}")
        return created


    def inject_lora_attention(
        model: nn.Module,
        rank: int = 8,
        alpha: float = 16.0,
        target_modules: tuple[str, ...] = ("q_proj", "v_proj"),
    ) -> list[LoRALinear]:
        """Backward-compatible alias for LoRA attention injection."""
        return inject_adapter_attention(  # type: ignore[return-value]
            model,
            adapter_type="lora",
            rank=rank,
            alpha=alpha,
            target_modules=target_modules,
        )


    def set_lora_enabled(lora_modules: list, enabled: bool) -> None:
        for module in lora_modules:
            if not enabled and getattr(module, "merged", False):
                module.unmerge()
            module.enabled = enabled


    def merge_adapters(adapter_modules: list) -> None:
        for module in adapter_modules:
            if hasattr(module, "merge"):
                module.merge()


    def unmerge_adapters(adapter_modules: list) -> None:
        for module in adapter_modules:
            if hasattr(module, "unmerge"):
                module.unmerge()

else:  # pragma: no cover

    class LoRALinear:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs):
            _require_torch()

    class VeRALinear:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs):
            _require_torch()

    class SVFTLinear:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs):
            _require_torch()

    def inject_adapter_attention(*args, **kwargs):
        _require_torch()

    def inject_lora_attention(*args, **kwargs):
        _require_torch()

    def set_lora_enabled(lora_modules: list, enabled: bool) -> None:
        for module in lora_modules:
            if not enabled and getattr(module, "merged", False):
                module.unmerge()
            module.enabled = enabled

    def merge_adapters(adapter_modules: list) -> None:
        for module in adapter_modules:
            if hasattr(module, "merge"):
                module.merge()

    def unmerge_adapters(adapter_modules: list) -> None:
        for module in adapter_modules:
            if hasattr(module, "unmerge"):
                module.unmerge()
