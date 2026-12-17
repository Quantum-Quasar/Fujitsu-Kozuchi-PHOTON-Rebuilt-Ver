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
            hidden = self.model.model(inputs_embeds=inputs, use_cache=False).last_hidden_state
            return hidden[:, -self.soft_tokens :, :]

        def encode_kv(self, context_embeds: "torch.Tensor"):
            """Return (past_kv_memory_only, memory_hidden) for KV injection decode."""
            inputs = self._memory_inputs(context_embeds)
            set_lora_enabled(self.lora_modules, True)
            # Use the backbone so we get last_hidden_state + past_key_values together.
            out = self.model.model(inputs_embeds=inputs, use_cache=True)
            past = keep_last_kv(out.past_key_values, self.soft_tokens)
            memory = out.last_hidden_state[:, -self.soft_tokens :, :]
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
        ) -> "torch.Tensor":
            """Run the frozen decoder; disable LoRA so slots stay decoder-compatible."""
            if lora_modules is not None:
                set_lora_enabled(lora_modules, False)
            return model(
                inputs_embeds=inputs_embeds,
                past_key_values=past_key_values,
                use_cache=False,
            ).logits

else:  # pragma: no cover

    class ICAEEncoder:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs):
            _require_torch()


# ---------------------------------------------------------------------------
# Titans Surprise-Gated Neural Long-Term Memory (Behrouz et al., NeurIPS 2025,
# arXiv:2501.00663) & M+ Long-Term Memory Bank (arXiv:2502.00592).
# Pure NumPy with optional PyTorch tensor interoperability.
# ---------------------------------------------------------------------------
import numpy as _np


def _is_torch_tensor(x) -> bool:
    return torch is not None and isinstance(x, torch.Tensor)


class TitansSurpriseMemory:
    """Fast-weight surprise-gated associative memory with optional M+ memory bank.

    Maintains a fast-weight matrix ``M_t`` and surprise momentum ``S_t`` updated via:
        grad_t = (M_{t-1} k_t - v_t) k_t^T
        S_t    = eta_t * S_{t-1} - theta_t * grad_t
        M_t    = (1 - alpha_t) * M_{t-1} + S_t

    Tokens that are already well-predicted produce near-zero gradient and leave
    ``M_t`` undisturbed, while rare/surprising needle entities trigger large
    updates and are optionally pinned in the M+ long-term memory bank.
    """

    def __init__(
        self,
        key_dim: int,
        value_dim: int | None = None,
        *,
        alpha: float = 1e-3,
        eta: float = 0.5,
        theta: float | None = None,
        normalize_keys: bool = True,
        bank_size: int = 64,
        surprise_threshold: float = 0.5,
        bank_weight: float = 0.5,
        bank_temperature: float = 0.1,
    ):
        if key_dim < 1:
            raise ValueError("key_dim must be >= 1")
        v_dim = key_dim if value_dim is None else value_dim
        if v_dim < 1:
            raise ValueError("value_dim must be >= 1")
        if not (0.0 <= alpha < 1.0):
            raise ValueError("alpha must be in [0, 1)")
        if not (0.0 <= eta < 1.0):
            raise ValueError("eta must be in [0, 1)")
        if bank_size < 0:
            raise ValueError("bank_size must be >= 0")

        self.key_dim = int(key_dim)
        self.value_dim = int(v_dim)
        self.alpha = float(alpha)
        self.eta = float(eta)
        # Default theta = 1 - eta so a single isolated surprising event with unit key
        # accumulates exact total gain sum_{j>=0} eta^j * theta = 1.0 in M_t.
        self.theta = float(1.0 - eta) if theta is None else float(theta)
        self.normalize_keys = bool(normalize_keys)
        self.bank_size = int(bank_size)
        self.surprise_threshold = float(surprise_threshold)
        self.bank_weight = float(bank_weight)
        self.bank_temperature = float(bank_temperature)

        self._memory = _np.zeros((self.value_dim, self.key_dim), dtype=_np.float32)
        self._momentum = _np.zeros((self.value_dim, self.key_dim), dtype=_np.float32)
        self._steps = 0
        self._surprise_ema = 0.0
        # M+ long-term memory bank: list of (normalized_key, value, surprise_score)
        self._bank: list[tuple[_np.ndarray, _np.ndarray, float]] = []

    @property
    def memory_matrix(self) -> _np.ndarray:
        return self._memory

    @property
    def momentum_matrix(self) -> _np.ndarray:
        return self._momentum

    @property
    def steps(self) -> int:
        return self._steps

    @property
    def bank_entries(self) -> int:
        return len(self._bank)

    def reset(self) -> None:
        self._memory.fill(0.0)
        self._momentum.fill(0.0)
        self._steps = 0
        self._surprise_ema = 0.0
        self._bank.clear()

    def _prep_key(self, key) -> _np.ndarray:
        k = key.detach().cpu().numpy() if _is_torch_tensor(key) else _np.asarray(key)
        k = _np.asarray(k, dtype=_np.float32).reshape(self.key_dim)
        if self.normalize_keys:
            norm = float(_np.linalg.norm(k))
            if norm > 1e-8:
                k = k / norm
        return k

    def _prep_value(self, value) -> _np.ndarray:
        v = value.detach().cpu().numpy() if _is_torch_tensor(value) else _np.asarray(value)
        return _np.asarray(v, dtype=_np.float32).reshape(self.value_dim)

    def _insert_bank(self, k: _np.ndarray, v: _np.ndarray, surprise: float) -> None:
        if self.bank_size <= 0 or surprise < self.surprise_threshold:
            return
        if len(self._bank) < self.bank_size:
            self._bank.append((k.copy(), v.copy(), surprise))
            return
        # Evict lowest-surprise entry when a more surprising entity arrives.
        min_idx = min(range(len(self._bank)), key=lambda i: self._bank[i][2])
        if surprise > self._bank[min_idx][2]:
            self._bank[min_idx] = (k.copy(), v.copy(), surprise)

    def update(
        self,
        key,
        value,
        *,
        alpha_t: float | None = None,
        eta_t: float | None = None,
        theta_t: float | None = None,
    ) -> float:
        """Ingest one (key, value) pair and return its scalar surprise magnitude."""
        k = self._prep_key(key)
        v = self._prep_value(value)

        pred = self._memory @ k
        err = pred - v
        surprise = float(_np.linalg.norm(err))

        # Scale gradient by 1 / (||k||^2 + eps) when keys are unnormalized to keep updates stable.
        k_norm_sq = float(_np.dot(k, k))
        inv_denom = 1.0 / max(k_norm_sq, 1e-8)

        a = self.alpha if alpha_t is None else float(alpha_t)
        e = self.eta if eta_t is None else float(eta_t)
        th = self.theta if theta_t is None else float(theta_t)

        # Adaptive forgetting: suppress decay when a rare high-surprise token arrives
        # relative to the running surprise EMA so old needles are preserved.
        if self._steps > 0 and self._surprise_ema > 1e-8 and alpha_t is None:
            rel = surprise / (self._surprise_ema + 1e-8)
            a = a / (1.0 + max(0.0, rel - 1.0))

        grad = _np.outer(err, k) * inv_denom
        self._momentum = e * self._momentum - th * grad
        self._memory = (1.0 - a) * self._memory + self._momentum

        self._steps += 1
        self._surprise_ema = (
            surprise if self._steps == 1 else 0.95 * self._surprise_ema + 0.05 * surprise
        )
        self._insert_bank(k, v, surprise)
        return surprise

    def update_sequence(self, keys, values) -> _np.ndarray:
        """Stream a sequence of shape ``(seq_len, key_dim)``, ``(seq_len, value_dim)``."""
        k_arr = keys.detach().cpu().numpy() if _is_torch_tensor(keys) else _np.asarray(keys)
        v_arr = values.detach().cpu().numpy() if _is_torch_tensor(values) else _np.asarray(values)
        if k_arr.ndim != 2 or v_arr.ndim != 2 or k_arr.shape[0] != v_arr.shape[0]:
            raise ValueError("keys and values must be 2D arrays with matching sequence length")
        surprises = _np.empty((k_arr.shape[0],), dtype=_np.float32)
        for i in range(k_arr.shape[0]):
            surprises[i] = self.update(k_arr[i], v_arr[i])
        return surprises

    def retrieve(self, query, *, use_bank: bool = True):
        """Query the fast-weight memory (and optional M+ bank) for ``query``."""
        return_torch = _is_torch_tensor(query)
        q_raw = query.detach().cpu().numpy() if return_torch else _np.asarray(query)
        single = q_raw.ndim == 1
        q_2d = q_raw.reshape(1, self.key_dim) if single else q_raw.reshape(-1, self.key_dim)

        outputs = _np.empty((q_2d.shape[0], self.value_dim), dtype=_np.float32)
        for idx in range(q_2d.shape[0]):
            q = self._prep_key(q_2d[idx])
            v_fast = self._memory @ q
            if use_bank and self._bank and self.bank_weight > 0.0:
                bank_keys = _np.stack([entry[0] for entry in self._bank], axis=0)
                bank_vals = _np.stack([entry[1] for entry in self._bank], axis=0)
                sims = bank_keys @ q
                scaled = (sims - float(_np.max(sims))) / max(self.bank_temperature, 1e-4)
                weights = _np.exp(scaled)
                weights /= float(_np.sum(weights))
                v_bank = weights @ bank_vals
                out = (1.0 - self.bank_weight) * v_fast + self.bank_weight * v_bank
            else:
                out = v_fast
            outputs[idx] = out

        result = outputs[0] if single else outputs
        if return_torch:
            return torch.from_numpy(result).to(device=query.device, dtype=query.dtype)
        return result
