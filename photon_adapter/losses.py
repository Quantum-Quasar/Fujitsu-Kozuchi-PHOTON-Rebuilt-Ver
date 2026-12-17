"""Loss terms for PHOTON-Adapter staged training.

Includes:
- Single-``log_softmax`` distillation paths (no duplicate ``softmax``/``log_softmax``).
- Top-K Jeffreys KL (``topk_jeffreys_kl_loss``) and Skew-RKL (``skew_rkl_loss``)
  operating on sparse Top-K teacher logits/indices (or dense logits) for >500x
  teacher-cache memory savings and mode-seeking distillation.
- Panter-Dite quantile pooling (``panter_dite_quantile_pool``) for non-uniform
  latent/token compression weighting.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

try:
    import torch
    from torch.nn import functional as F
except ImportError as error:  # pragma: no cover
    torch = None
    F = None
    _IMPORT_ERROR = error
else:
    _IMPORT_ERROR = None


def _require_torch():
    if _IMPORT_ERROR is not None:
        raise ImportError(f"losses require torch ({_IMPORT_ERROR})") from _IMPORT_ERROR


def _is_torch_tensor(x) -> bool:
    return torch is not None and isinstance(x, torch.Tensor)


def _np_log_softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x_max = np.max(x, axis=axis, keepdims=True)
    shifted = x - x_max
    lse = np.log(np.sum(np.exp(shifted), axis=axis, keepdims=True))
    return shifted - lse


@dataclass
class LossBundle:
    total: "torch.Tensor"
    hidden: "torch.Tensor"
    icae: "torch.Tensor"
    recon_mse: "torch.Tensor"
    ntp: "torch.Tensor"
    kl: "torch.Tensor"
    consistency: "torch.Tensor"

    def as_floats(self) -> dict[str, float]:
        return {
            "total": float(self.total.detach().item()),
            "hidden": float(self.hidden.detach().item()),
            "icae": float(self.icae.detach().item()),
            "recon_mse": float(self.recon_mse.detach().item()),
            "ntp": float(self.ntp.detach().item()),
            "kl": float(self.kl.detach().item()),
            "consistency": float(self.consistency.detach().item()),
        }


def teacher_prompt_hidden(model, prompt_embeds: "torch.Tensor") -> "torch.Tensor":
    """Frozen teacher last-layer states over the prompt (no grad)."""
    _require_torch()
    with torch.no_grad():
        out = model.model(inputs_embeds=prompt_embeds[None], use_cache=False)
        return out.last_hidden_state[0].float()


def pool_teacher_to_slots(hidden: "torch.Tensor", soft_tokens: int) -> "torch.Tensor":
    """Average-pool teacher hidden states into soft_tokens slots (S1 target)."""
    _require_torch()
    length = hidden.shape[0]
    if length < soft_tokens:
        pad = soft_tokens - length
        return F.pad(hidden, (0, 0, 0, pad))
    # Preserve the original disjoint floor-bounded segments. Adaptive average
    # pooling overlaps adjacent segments when length is not divisible by slots.
    edges = torch.arange(soft_tokens + 1, device=hidden.device) * length // soft_tokens
    work = hidden.float() if hidden.dtype in (torch.float16, torch.bfloat16) else hidden
    prefix = F.pad(work.cumsum(dim=0), (0, 0, 1, 0))
    means = (prefix[edges[1:]] - prefix[edges[:-1]]) / (edges[1:] - edges[:-1])[:, None]
    return means.to(hidden.dtype)


def panter_dite_quantile_pool(
    hidden,
    soft_tokens: int,
    *,
    importance=None,
    power: float = 1.0 / 3.0,
    eps: float = 1e-6,
    return_edges: bool = False,
):
    """Non-uniform Panter-Dite quantile pooling of sequence states into ``soft_tokens`` slots.

    Allocates slot density proportional to ``salience(t) ** power`` (classic Panter-Dite
    companding law uses ``power = 1/3`` for MSE-optimal quantization), placing tighter
    segments over high-variation / high-salience spans and wider segments over flat spans.

    Works on both ``torch.Tensor`` and ``numpy.ndarray`` of shape ``(seq_len, dim)``.
    """
    if soft_tokens < 1:
        raise ValueError("soft_tokens must be >= 1")
    if power < 0.0:
        raise ValueError("power must be >= 0")

    use_torch = _is_torch_tensor(hidden)
    length = hidden.shape[0]

    if length == 0:
        raise ValueError("hidden must have length >= 1")

    if length <= soft_tokens:
        if use_torch:
            pooled = F.pad(hidden, (0, 0, 0, soft_tokens - length)) if length < soft_tokens else hidden.clone()
            if return_edges:
                edges = torch.arange(length + 1, device=hidden.device, dtype=torch.long)
                return pooled, edges
            return pooled
        arr = np.asarray(hidden)
        if length < soft_tokens:
            pad_width = ((0, soft_tokens - length), (0, 0))
            pooled = np.pad(arr, pad_width, mode="constant")
        else:
            pooled = arr.copy()
        if return_edges:
            return pooled, np.arange(length + 1, dtype=np.int64)
        return pooled

    # Compute per-token salience density in float64 on CPU/NumPy for exact edge quantization
    # (length is small relative to hidden dim, and edges are discrete integer indices).
    if importance is not None:
        salience = (
            importance.detach().float().cpu().numpy()
            if _is_torch_tensor(importance)
            else np.asarray(importance, dtype=np.float64)
        )
        salience = np.abs(salience).reshape(length)
    else:
        if use_torch:
            h_f32 = hidden.detach().float()
            # Local central variation magnitude ||h_t - h_{t-1}||_2 + ||h_{t+1} - h_t||_2.
            diffs = torch.linalg.vector_norm(h_f32[1:] - h_f32[:-1], dim=-1)
            sal = torch.empty(length, device=h_f32.device, dtype=torch.float32)
            sal[0] = diffs[0]
            sal[-1] = diffs[-1]
            if length > 2:
                sal[1:-1] = 0.5 * (diffs[:-1] + diffs[1:])
            salience = sal.cpu().numpy().astype(np.float64, copy=False)
        else:
            arr_f = np.asarray(hidden, dtype=np.float64)
            diffs = np.linalg.norm(arr_f[1:] - arr_f[:-1], axis=-1)
            salience = np.empty(length, dtype=np.float64)
            salience[0] = diffs[0]
            salience[-1] = diffs[-1]
            if length > 2:
                salience[1:-1] = 0.5 * (diffs[:-1] + diffs[1:])

    density = np.power(np.maximum(salience, 0.0) + float(eps), float(power))
    cdf = np.concatenate(([0.0], np.cumsum(density)))
    total_mass = cdf[-1]
    if total_mass <= 0.0 or not np.isfinite(total_mass):
        edges_np = (np.arange(soft_tokens + 1, dtype=np.int64) * length) // soft_tokens
    else:
        cdf /= total_mass
        quantiles = np.linspace(0.0, 1.0, soft_tokens + 1)
        raw_edges = np.searchsorted(cdf, quantiles, side="left")
        edges_np = np.empty(soft_tokens + 1, dtype=np.int64)
        edges_np[0] = 0
        edges_np[-1] = length
        # Enforce strictly increasing edges with >= 1 token per slot.
        for m in range(1, soft_tokens):
            lo = edges_np[m - 1] + 1
            hi = length - (soft_tokens - m)
            edges_np[m] = int(min(hi, max(lo, raw_edges[m])))

    if use_torch:
        edges_t = torch.as_tensor(edges_np, device=hidden.device, dtype=torch.long)
        work = hidden.float() if hidden.dtype in (torch.float16, torch.bfloat16) else hidden
        prefix = F.pad(work.cumsum(dim=0), (0, 0, 1, 0))
        counts = (edges_t[1:] - edges_t[:-1]).to(work.dtype)[:, None]
        pooled = ((prefix[edges_t[1:]] - prefix[edges_t[:-1]]) / counts).to(hidden.dtype)
        return (pooled, edges_t) if return_edges else pooled

    arr = np.asarray(hidden)
    work = arr.astype(np.float64 if arr.dtype == np.float64 else np.float32, copy=False)
    prefix = np.concatenate((np.zeros((1, work.shape[1]), dtype=work.dtype), np.cumsum(work, axis=0)), axis=0)
    counts = (edges_np[1:] - edges_np[:-1]).astype(work.dtype)[:, None]
    pooled = ((prefix[edges_np[1:]] - prefix[edges_np[:-1]]) / counts).astype(arr.dtype, copy=False)
    return (pooled, edges_np) if return_edges else pooled


def extract_topk_teacher(teacher_logits, k: int = 64):
    """Extract Top-K teacher logits and indices for sparse distillation caching.

    Returns ``(topk_logits, topk_indices)`` of shape ``(..., k)``.
    Works on both ``torch.Tensor`` and ``numpy.ndarray``.
    """
    if k < 1:
        raise ValueError("k must be >= 1")
    vocab = teacher_logits.shape[-1]
    eff_k = min(k, vocab)
    if _is_torch_tensor(teacher_logits):
        values, indices = torch.topk(teacher_logits, k=eff_k, dim=-1, largest=True, sorted=True)
        return values, indices

    arr = np.asarray(teacher_logits)
    if eff_k == vocab:
        order = np.argsort(-arr, axis=-1)
        vals = np.take_along_axis(arr, order, axis=-1)
        return vals, order.astype(np.int64, copy=False)
    part_idx = np.argpartition(arr, kth=vocab - eff_k, axis=-1)[..., vocab - eff_k:]
    part_vals = np.take_along_axis(arr, part_idx, axis=-1)
    local_order = np.argsort(-part_vals, axis=-1)
    sorted_idx = np.take_along_axis(part_idx, local_order, axis=-1).astype(np.int64, copy=False)
    sorted_vals = np.take_along_axis(part_vals, local_order, axis=-1)
    return sorted_vals, sorted_idx


def topk_cache_memory_ratio(
    vocab_size: int,
    k: int = 64,
    value_bytes: int = 2,
    index_bytes: int = 4,
    dense_bytes: int = 2,
) -> float:
    """Return dense-vs-Top-K teacher logit cache memory reduction ratio."""
    if vocab_size < 1 or k < 1:
        raise ValueError("vocab_size and k must be >= 1")
    dense = vocab_size * dense_bytes
    sparse = min(k, vocab_size) * (value_bytes + index_bytes)
    return float(dense) / float(sparse)


def _gather_last_dim(x, indices):
    if _is_torch_tensor(x):
        return torch.gather(x, dim=-1, index=indices.long())
    return np.take_along_axis(np.asarray(x), np.asarray(indices, dtype=np.int64), axis=-1)


def _reduce_loss(per_token, reduction: str, use_torch: bool):
    if reduction == "none":
        return per_token
    if reduction == "sum":
        return per_token.sum() if use_torch else float(np.sum(per_token))
    if reduction == "mean":
        return per_token.mean() if use_torch else float(np.mean(per_token))
    raise ValueError(f"unsupported reduction {reduction!r}; expected 'mean', 'sum', or 'none'")


def topk_jeffreys_kl_loss(
    student_logits,
    teacher_topk_logits,
    teacher_topk_indices=None,
    *,
    beta: float = 0.5,
    temperature: float = 1.0,
    reduction: str = "mean",
):
    """Top-K Jeffreys / interpolated forward-reverse KL distillation loss.

    Computes ``((1 - beta) * KL(P_T || P_S) + beta * KL(P_S || P_T)) * T^2`` over the
    sparse Top-K teacher support (or full vocab if ``teacher_topk_indices is None``),
    using a single ``log_softmax`` pass per distribution and deriving ``probs = log_probs.exp()``.

    With default ``beta = 0.5``, this is the symmetric Jeffreys divergence (half-scaled):
    non-negative, zero iff ``P_S == P_T``, and symmetric in ``(P_S, P_T)``.
    """
    if not (0.0 <= beta <= 1.0):
        raise ValueError(f"beta must be in [0.0, 1.0], got {beta}")
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")

    use_torch = _is_torch_tensor(student_logits) or _is_torch_tensor(teacher_topk_logits)
    inv_t = 1.0 / float(temperature)
    t_sq = float(temperature) * float(temperature)

    if use_torch:
        _require_torch()
        s_logits = student_logits.float()
        if teacher_topk_indices is not None:
            s_logits = _gather_last_dim(s_logits, teacher_topk_indices)
        t_logits = teacher_topk_logits.to(device=s_logits.device, dtype=torch.float32)

        s_scaled = s_logits if temperature == 1.0 else s_logits * inv_t
        t_scaled = t_logits if temperature == 1.0 else t_logits * inv_t
        s_log_p = F.log_softmax(s_scaled, dim=-1)
        t_log_p = F.log_softmax(t_scaled, dim=-1)
        s_p = s_log_p.exp()
        t_p = t_log_p.exp()

        diff = t_log_p - s_log_p
        fkl = (t_p * diff).sum(dim=-1)
        rkl = -(s_p * diff).sum(dim=-1)
        per_token = ((1.0 - beta) * fkl + beta * rkl).clamp_min(0.0) * t_sq
        return _reduce_loss(per_token, reduction, use_torch=True)

    s_raw = np.asarray(student_logits)
    t_raw = np.asarray(teacher_topk_logits)
    work_dtype = np.float64 if (s_raw.dtype == np.float64 or t_raw.dtype == np.float64) else np.float32
    s_arr = s_raw.astype(work_dtype, copy=False)
    if teacher_topk_indices is not None:
        s_arr = _gather_last_dim(s_arr, teacher_topk_indices)
    t_arr = t_raw.astype(work_dtype, copy=False)

    s_scaled = s_arr if temperature == 1.0 else s_arr * inv_t
    t_scaled = t_arr if temperature == 1.0 else t_arr * inv_t
    s_log_p = _np_log_softmax(s_scaled, axis=-1)
    t_log_p = _np_log_softmax(t_scaled, axis=-1)
    s_p = np.exp(s_log_p)
    t_p = np.exp(t_log_p)

    diff = t_log_p - s_log_p
    fkl = np.sum(t_p * diff, axis=-1)
    rkl = -np.sum(s_p * diff, axis=-1)
    per_token = np.maximum(0.0, (1.0 - beta) * fkl + beta * rkl)
    if temperature != 1.0:
        per_token = per_token * t_sq
    return _reduce_loss(per_token, reduction, use_torch=False)


def skew_rkl_loss(
    student_logits,
    teacher_logits,
    teacher_topk_indices=None,
    *,
    alpha: float = 0.1,
    temperature: float = 1.0,
    reduction: str = "mean",
):
    """Skew-Reverse-KL distillation loss: ``KL(P_S || alpha * P_S + (1 - alpha) * P_T)``.

    Mode-seeking distillation objective (DistiLLM, ICLR 2024) that avoids raw RKL
    gradient explosion when ``P_T -> 0`` via the skewed mixture target, computed with
    a single ``log_softmax`` pass per distribution and log-space ``logaddexp``.
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0.0, 1.0), got {alpha}")
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")

    use_torch = _is_torch_tensor(student_logits) or _is_torch_tensor(teacher_logits)
    inv_t = 1.0 / float(temperature)
    t_sq = float(temperature) * float(temperature)
    log_a = math.log(alpha)
    log_1ma = math.log(1.0 - alpha)

    if use_torch:
        _require_torch()
        s_logits = student_logits.float()
        if teacher_topk_indices is not None:
            s_logits = _gather_last_dim(s_logits, teacher_topk_indices)
        t_logits = teacher_logits.to(device=s_logits.device, dtype=torch.float32)

        s_scaled = s_logits if temperature == 1.0 else s_logits * inv_t
        t_scaled = t_logits if temperature == 1.0 else t_logits * inv_t
        s_log_p = F.log_softmax(s_scaled, dim=-1)
        t_log_p = F.log_softmax(t_scaled, dim=-1)
        s_p = s_log_p.exp()

        log_mix = torch.logaddexp(s_log_p + log_a, t_log_p + log_1ma)
        per_token = (s_p * (s_log_p - log_mix)).sum(dim=-1).clamp_min(0.0) * t_sq
        return _reduce_loss(per_token, reduction, use_torch=True)

    s_raw = np.asarray(student_logits)
    t_raw = np.asarray(teacher_logits)
    work_dtype = np.float64 if (s_raw.dtype == np.float64 or t_raw.dtype == np.float64) else np.float32
    s_arr = s_raw.astype(work_dtype, copy=False)
    if teacher_topk_indices is not None:
        s_arr = _gather_last_dim(s_arr, teacher_topk_indices)
    t_arr = t_raw.astype(work_dtype, copy=False)

    s_scaled = s_arr if temperature == 1.0 else s_arr * inv_t
    t_scaled = t_arr if temperature == 1.0 else t_arr * inv_t
    s_log_p = _np_log_softmax(s_scaled, axis=-1)
    t_log_p = _np_log_softmax(t_scaled, axis=-1)
    s_p = np.exp(s_log_p)

    log_mix = np.logaddexp(s_log_p + log_a, t_log_p + log_1ma)
    per_token = np.maximum(0.0, np.sum(s_p * (s_log_p - log_mix), axis=-1))
    if temperature != 1.0:
        per_token = per_token * t_sq
    return _reduce_loss(per_token, reduction, use_torch=False)


def icae_span_loss(model, soft, prompt_embeds, prompt_ids, span: int, step_index: int):
    """Soft tokens condition reconstruction of a rotating prompt span."""
    _require_torch()
    offset = prompt_embeds.shape[0]
    span = min(span, offset)
    if span < 2:
        return soft.new_zeros(())
    start = (step_index * 37) % max(1, offset - span + 1)
    span_embeds = prompt_embeds[start:start + span]
    span_ids = prompt_ids[start:start + span]
    inputs = torch.cat((soft, span_embeds[:-1]), dim=0)
    logits = model(inputs_embeds=inputs[None], use_cache=False).logits[0, -span:]
    return F.cross_entropy(logits.float(), span_ids)


def chunk_mse_loss(soft, prompt_embeds, chunk: int, soft_tokens: int, width: int):
    _require_torch()
    offset = prompt_embeds.shape[0]
    pad = (-offset) % chunk
    padded = F.pad(prompt_embeds.float(), (0, 0, 0, pad))
    targets = padded.reshape(-1, chunk, width).mean(-2)
    if targets.shape[0] >= soft_tokens:
        targets = targets[:soft_tokens]
    else:
        targets = F.pad(targets, (0, 0, 0, soft_tokens - targets.shape[0]))
    return F.mse_loss(soft.float(), targets.detach())


def response_ntp_loss(model, conditioned, embeds, ids, response_start: int):
    _require_torch()
    response_len = len(ids) - response_start
    inputs = torch.cat((conditioned, embeds[response_start:-1]), dim=0)
    logits = model(inputs_embeds=inputs[None], use_cache=False).logits[0, -response_len:]
    return F.cross_entropy(logits.float(), ids[response_start:])


def response_kl_loss(model, conditioned, embeds, ids, response_start: int,
                     teacher_log_probs=None):
    """KL(student || teacher) on the response span; teacher sees full token embeds."""
    _require_torch()
    response_len = len(ids) - response_start
    student_inputs = torch.cat((conditioned, embeds[response_start:-1]), dim=0)
    student = model(inputs_embeds=student_inputs[None], use_cache=False).logits[0, -response_len:]
    if teacher_log_probs is None:
        with torch.no_grad():
            teacher = model(inputs_embeds=embeds[:-1][None], use_cache=False).logits[0, response_start - 1:]
            teacher = teacher[:response_len]
            teacher_log_probs = F.log_softmax(teacher.float(), dim=-1)
    student_log_probs = F.log_softmax(student.float(), dim=-1)
    return F.kl_div(
        student_log_probs,
        teacher_log_probs,
        log_target=True,
        reduction="batchmean",
    )


def response_ntp_and_kl_loss(model, conditioned, embeds, ids, response_start: int,
                             teacher_log_probs=None):
    """Compute response NTP and KL in a single student forward pass and single log_softmax."""
    _require_torch()
    response_len = len(ids) - response_start
    student_inputs = torch.cat((conditioned, embeds[response_start:-1]), dim=0)
    student = model(inputs_embeds=student_inputs[None], use_cache=False).logits[0, -response_len:]
    # Single log_softmax shared between NLL (== cross_entropy) and KL divergence.
    student_log_probs = F.log_softmax(student.float(), dim=-1)
    ntp = F.nll_loss(student_log_probs, ids[response_start:])
    if teacher_log_probs is None:
        with torch.no_grad():
            teacher = model(inputs_embeds=embeds[:-1][None], use_cache=False).logits[0, response_start - 1:]
            teacher = teacher[:response_len]
            teacher_log_probs = F.log_softmax(teacher.float(), dim=-1)
    kl = F.kl_div(
        student_log_probs,
        teacher_log_probs,
        log_target=True,
        reduction="batchmean",
    )
    return ntp, kl


def ae_full_loss(model, prefix_embeds, document_embeds, document_ids, lora_modules=None,
                 past_key_values=None):
    """ICAE autoencoding: prefix (memory+[AE] or [AE]+KV) conditions document reconstruction."""
    _require_torch()
    from photon_adapter.icae_encoder import ICAEEncoder

    if document_embeds.shape[0] < 2:
        return prefix_embeds.new_zeros(())
    inputs = torch.cat((prefix_embeds, document_embeds[:-1]), dim=0)
    logits = ICAEEncoder.decode_frozen(
        model, inputs[None], lora_modules, past_key_values=past_key_values,
    )[0, -len(document_ids):]
    return F.cross_entropy(logits.float(), document_ids)


def isolated_qa_loss(model, prefix_embeds, response_embeds, response_ids, lora_modules=None,
                     past_key_values=None):
    """Gisting-style QA: memory via soft prompt or KV; raw document blocked."""
    _require_torch()
    from photon_adapter.icae_encoder import ICAEEncoder

    if len(response_ids) < 1:
        return prefix_embeds.new_zeros(())
    if len(response_ids) == 1:
        inputs = prefix_embeds
    else:
        inputs = torch.cat((prefix_embeds, response_embeds[:-1]), dim=0)
    logits = ICAEEncoder.decode_frozen(
        model, inputs[None], lora_modules, past_key_values=past_key_values,
    )[0, -len(response_ids):]
    return F.cross_entropy(logits.float(), response_ids)


def isolated_qa_kl(model, student_prefix, teacher_embeds, response_start: int,
                   response_ids, lora_modules=None, past_key_values=None,
                   student_logits=None, teacher_logits=None,
                   student_log_probs=None, teacher_log_probs=None):
    """KL(student || teacher) where student cannot see the raw document tokens.

    Optionally accepts precomputed ``student_logits`` / ``student_log_probs`` (to share
    the forward pass and ``log_softmax`` with ``isolated_qa_loss``) and cached
    ``teacher_logits`` / ``teacher_log_probs`` to avoid re-running the frozen teacher
    or recomputing ``log_softmax`` every step.
    """
    _require_torch()
    from photon_adapter.icae_encoder import ICAEEncoder

    response_len = len(response_ids)
    if student_log_probs is not None:
        s_log_probs = student_log_probs
        target_device = s_log_probs.device
    else:
        if student_logits is not None:
            student = student_logits
        else:
            response_embeds = teacher_embeds[response_start:response_start + response_len]
            if response_len == 1:
                student_inputs = student_prefix
            else:
                student_inputs = torch.cat((student_prefix, response_embeds[:-1]), dim=0)
            student = ICAEEncoder.decode_frozen(
                model, student_inputs[None], lora_modules, past_key_values=past_key_values,
            )[0, -response_len:]
        s_log_probs = F.log_softmax(student.float(), dim=-1)
        target_device = s_log_probs.device

    if teacher_log_probs is not None:
        t_log_probs = teacher_log_probs.to(device=target_device, dtype=torch.float32)
    elif teacher_logits is not None:
        teacher = teacher_logits.to(device=target_device, dtype=torch.float32)
        t_log_probs = F.log_softmax(teacher, dim=-1)
    else:
        with torch.no_grad():
            teacher = model(inputs_embeds=teacher_embeds[:-1][None], use_cache=False).logits[
                0, response_start - 1: response_start - 1 + response_len
            ]
            t_log_probs = F.log_softmax(teacher.float(), dim=-1)

    return F.kl_div(
        s_log_probs,
        t_log_probs,
        log_target=True,
        reduction="batchmean",
    )


def weighted_total(weights: dict[str, float], parts: dict[str, "torch.Tensor"]) -> LossBundle:
    _require_torch()
    zero = next(iter(parts.values())).new_zeros(())
    hidden = parts.get("hidden", zero)
    icae = parts.get("icae", zero)
    recon = parts.get("recon_mse", zero)
    ntp = parts.get("ntp", zero)
    kl = parts.get("kl", zero)
    consistency = parts.get("consistency", zero)
    total = (
        weights.get("hidden", 0.0) * hidden
        + weights.get("icae", 0.0) * icae
        + weights.get("recon_mse", 0.0) * recon
        + weights.get("ntp", 0.0) * ntp
        + weights.get("kl", 0.0) * kl
        + weights.get("consistency", 0.0) * consistency
    )
    return LossBundle(total, hidden, icae, recon, ntp, kl, consistency)
