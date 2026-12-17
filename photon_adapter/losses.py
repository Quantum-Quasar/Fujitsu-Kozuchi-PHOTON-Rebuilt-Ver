"""Loss terms for PHOTON-Adapter staged training."""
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


def _is_torch_tensor(value) -> bool:
    return torch is not None and isinstance(value, torch.Tensor)


if torch is not None:
    class _ChunkedLogSumExp(torch.autograd.Function):
        """Memory-bounded online logsumexp along the last dimension."""

        @staticmethod
        def forward(ctx, logits: "torch.Tensor", chunk_vocab: int):
            vocab = logits.shape[-1]
            chunk = max(1, min(int(chunk_vocab), vocab))
            m = torch.full(
                logits.shape[:-1], float("-inf"), device=logits.device, dtype=torch.float32,
            )
            s = torch.zeros(
                logits.shape[:-1], device=logits.device, dtype=torch.float32,
            )
            for start in range(0, vocab, chunk):
                block = logits[..., start:start + chunk].float()
                b_max = block.max(dim=-1).values
                new_m = torch.maximum(m, b_max)
                s = s * torch.exp(m - new_m) + torch.exp(block - new_m.unsqueeze(-1)).sum(dim=-1)
                m = new_m
            lse = m + torch.log(s.clamp_min(1e-30))
            ctx.save_for_backward(logits, lse)
            ctx.chunk_vocab = chunk
            return lse

        @staticmethod
        def backward(ctx, grad_output: "torch.Tensor"):
            logits, lse = ctx.saved_tensors
            vocab = logits.shape[-1]
            chunk = ctx.chunk_vocab
            grad_in = torch.empty_like(logits)
            g_scale = grad_output.float().unsqueeze(-1)
            lse_u = lse.unsqueeze(-1)
            for start in range(0, vocab, chunk):
                block = logits[..., start:start + chunk].float()
                probs = torch.exp(block - lse_u)
                grad_in[..., start:start + chunk] = (g_scale * probs).to(logits.dtype)
            return grad_in, None
else:
    _ChunkedLogSumExp = None


def chunked_logsumexp(logits, chunk_vocab: int = 4096):
    """Compute logsumexp along the last axis in vocab chunks without [T, V] FP32 staging."""
    if _is_torch_tensor(logits):
        return _ChunkedLogSumExp.apply(logits, int(chunk_vocab))
    arr = np.asarray(logits)
    if arr.ndim < 1 or arr.shape[-1] == 0:
        raise ValueError(f"logits must have non-empty last dimension; got {arr.shape}")
    vocab = arr.shape[-1]
    chunk = max(1, min(int(chunk_vocab), vocab))
    m = np.full(arr.shape[:-1], -np.inf, dtype=np.float32)
    s = np.zeros(arr.shape[:-1], dtype=np.float32)
    for start in range(0, vocab, chunk):
        block = np.asarray(arr[..., start:start + chunk], dtype=np.float32)
        b_max = np.max(block, axis=-1)
        new_m = np.maximum(m, b_max)
        s = s * np.exp(m - new_m) + np.sum(np.exp(block - new_m[..., None]), axis=-1)
        m = new_m
    return m + np.log(np.maximum(s, 1e-30))


def pack_sparse_topk_targets(logits, k: int = 64, target_ids=None, chunk_vocab: int = 4096):
    """Compress teacher logits [..., V] into Top-K (int32 indices, fp16 log_probs) + tail_log_prob.

    If ``target_ids`` is provided, every valid target token (``0 <= id < V``) is guaranteed
    to appear inside the K retained slots (replacing the smallest Top-K slot if absent)
    so ground-truth targets never fall into the residual tail bucket.
    """
    if int(k) < 1:
        raise ValueError(f"k must be >= 1; got {k}")

    if _is_torch_tensor(logits):
        vocab = logits.shape[-1]
        k_eff = min(int(k), vocab)
        orig_prefix = logits.shape[:-1]
        flat = logits.reshape(-1, vocab)
        n_rows = flat.shape[0]
        with torch.no_grad():
            lse = chunked_logsumexp(flat, chunk_vocab=chunk_vocab)  # (N,) fp32
            top_vals, top_idx = torch.topk(flat.float(), k=k_eff, dim=-1, largest=True, sorted=True)
            top_log_p = top_vals - lse.unsqueeze(-1)
            if target_ids is not None:
                t_ids = target_ids.to(device=flat.device, dtype=torch.long).reshape(-1)
                valid = (t_ids >= 0) & (t_ids < vocab)
                if valid.any():
                    present = (top_idx == t_ids.unsqueeze(-1)).any(dim=-1)
                    need_insert = valid & (~present)
                    if need_insert.any():
                        rows = torch.nonzero(need_insert, as_tuple=False).squeeze(-1)
                        ins_ids = t_ids[rows]
                        ins_logits = flat[rows, ins_ids].float()
                        top_idx[rows, k_eff - 1] = ins_ids
                        top_log_p[rows, k_eff - 1] = ins_logits - lse[rows]
            if k_eff == vocab:
                tail_log_p = torch.full((n_rows,), float("-inf"), device=flat.device, dtype=torch.float32)
            else:
                lse_top = torch.logsumexp(top_log_p, dim=-1)
                diff = lse_top.clamp_max(0.0)
                tail_mass = -torch.expm1(diff)
                tail_log_p = torch.where(
                    tail_mass > 1e-12,
                    torch.log(tail_mass.clamp_min(1e-30)),
                    torch.full_like(tail_mass, float("-inf")),
                )
            indices = top_idx.to(torch.int32).reshape(*orig_prefix, k_eff)
            log_probs = top_log_p.clamp(-65000.0, 0.0).to(torch.float16).reshape(*orig_prefix, k_eff)
            tail_out = tail_log_p.reshape(*orig_prefix)
            return indices, log_probs, tail_out

    # Pure-NumPy path
    arr = np.asarray(logits)
    if arr.ndim < 1 or arr.shape[-1] == 0:
        raise ValueError(f"logits must have non-empty last dimension; got {arr.shape}")
    vocab = arr.shape[-1]
    k_eff = min(int(k), vocab)
    orig_prefix = arr.shape[:-1]
    flat = arr.reshape(-1, vocab)
    n_rows = flat.shape[0]
    lse = chunked_logsumexp(flat, chunk_vocab=chunk_vocab).astype(np.float64)

    if k_eff == vocab:
        order = np.argsort(-flat, axis=-1)
        top_idx = order.astype(np.int32)
        top_vals = np.take_along_axis(flat, order, axis=-1).astype(np.float64)
    else:
        part_idx = np.argpartition(flat, vocab - k_eff, axis=-1)[:, -k_eff:]
        part_vals = np.take_along_axis(flat, part_idx, axis=-1)
        local_order = np.argsort(-part_vals, axis=-1)
        top_idx = np.take_along_axis(part_idx, local_order, axis=-1).astype(np.int32)
        top_vals = np.take_along_axis(part_vals, local_order, axis=-1).astype(np.float64)

    top_log_p = top_vals - lse[:, None]

    if target_ids is not None:
        t_ids = np.asarray(target_ids, dtype=np.int64).reshape(-1)
        valid = (t_ids >= 0) & (t_ids < vocab)
        if np.any(valid):
            present = np.any(top_idx == t_ids[:, None], axis=-1)
            need_insert = valid & (~present)
            if np.any(need_insert):
                rows = np.nonzero(need_insert)[0]
                ins_ids = t_ids[rows]
                ins_logits = flat[rows, ins_ids].astype(np.float64)
                top_idx[rows, k_eff - 1] = ins_ids.astype(np.int32)
                top_log_p[rows, k_eff - 1] = ins_logits - lse[rows]

    if k_eff == vocab:
        tail_log_p = np.full((n_rows,), -np.inf, dtype=np.float32)
    else:
        # Stable log(1 - sum_k exp(top_log_p)) in float64.
        max_top = np.max(top_log_p, axis=-1)
        lse_top = max_top + np.log(np.sum(np.exp(top_log_p - max_top[:, None]), axis=-1))
        diff = np.minimum(lse_top, 0.0)
        tail_mass = -np.expm1(diff)
        with np.errstate(divide="ignore"):
            tail_log_p = np.where(
                tail_mass > 1e-12,
                np.log(np.maximum(tail_mass, 1e-30)),
                -np.inf,
            ).astype(np.float32)

    indices = top_idx.reshape(*orig_prefix, k_eff)
    log_probs = np.clip(top_log_p, -65000.0, 0.0).astype(np.float16).reshape(*orig_prefix, k_eff)
    tail_out = tail_log_p.reshape(*orig_prefix)
    return indices, log_probs, tail_out


def sparse_topk_tail_kl(
    student_logits,
    topk_indices,
    topk_log_p,
    tail_log_p,
    chunk_vocab: int = 4096,
    reduction: str = "batchmean",
    return_grad: bool = False,
):
    """Forward KL(teacher || student) over Top-K tokens + residual tail bucket.

    Uses chunked online logsumexp so full ``[T, V]`` FP32 vocabulary tensors are
    never materialized. Supports both PyTorch tensors (differentiable via
    ``_ChunkedLogSumExp``) and NumPy arrays (with optional exact analytic gradient
    via ``return_grad=True``).
    """
    if reduction not in ("batchmean", "sum", "mean", "none"):
        raise ValueError(f"unsupported reduction={reduction!r}")

    if _is_torch_tensor(student_logits):
        if return_grad:
            raise ValueError("return_grad=True is only supported for NumPy inputs; use autograd in PyTorch")
        vocab = student_logits.shape[-1]
        k_eff = topk_indices.shape[-1]
        flat_s = student_logits.reshape(-1, vocab)
        idx = topk_indices.to(device=flat_s.device, dtype=torch.long).reshape(-1, k_eff)
        t_log_p = topk_log_p.to(device=flat_s.device, dtype=torch.float32).reshape(-1, k_eff)
        t_tail_log_p = tail_log_p.to(device=flat_s.device, dtype=torch.float32).reshape(-1)

        lse = chunked_logsumexp(flat_s, chunk_vocab=chunk_vocab)  # (N,) fp32
        s_topk = torch.gather(flat_s, dim=-1, index=idx).float()
        s_log_q = s_topk - lse.unsqueeze(-1)  # (N, K)

        p_topk = torch.exp(t_log_p)
        kl_topk = (p_topk * (t_log_p - s_log_q)).sum(dim=-1)

        has_tail = torch.isfinite(t_tail_log_p) & (t_tail_log_p > -50.0)
        if has_tail.any():
            p_tail = torch.where(has_tail, torch.exp(t_tail_log_p.clamp(-50.0, 0.0)), torch.zeros_like(t_tail_log_p))
            s_lse_top = torch.logsumexp(s_log_q, dim=-1).clamp_max(-1e-7)
            s_tail_mass = (-torch.expm1(s_lse_top)).clamp_min(1e-12)
            s_tail_log_q = torch.log(s_tail_mass)
            kl_tail = torch.where(has_tail, p_tail * (t_tail_log_p - s_tail_log_q), torch.zeros_like(kl_topk))
            per_row = kl_topk + kl_tail
        else:
            per_row = kl_topk

        per_row = per_row.clamp_min(0.0)
        if reduction == "none":
            return per_row.reshape(student_logits.shape[:-1])
        if reduction == "sum":
            return per_row.sum()
        return per_row.mean()

    # Pure-NumPy path
    arr = np.asarray(student_logits)
    vocab = arr.shape[-1]
    orig_prefix = arr.shape[:-1]
    flat_s = arr.reshape(-1, vocab)
    n_rows = flat_s.shape[0]
    idx = np.asarray(topk_indices, dtype=np.int64).reshape(n_rows, -1)
    t_log_p = np.asarray(topk_log_p, dtype=np.float32).reshape(n_rows, -1)
    t_tail_log_p = np.asarray(tail_log_p, dtype=np.float32).reshape(n_rows)

    lse = chunked_logsumexp(flat_s, chunk_vocab=chunk_vocab)  # (N,) fp32
    s_topk = np.take_along_axis(flat_s, idx, axis=-1).astype(np.float32)
    s_log_q = s_topk - lse[:, None]

    p_topk = np.exp(t_log_p)
    kl_topk = np.sum(p_topk * (t_log_p - s_log_q), axis=-1)

    has_tail = np.isfinite(t_tail_log_p) & (t_tail_log_p > -50.0)
    p_tail = np.where(has_tail, np.exp(np.clip(t_tail_log_p, -50.0, 0.0)), 0.0).astype(np.float32)

    max_s_top = np.max(s_log_q, axis=-1)
    s_lse_top = max_s_top + np.log(np.sum(np.exp(s_log_q - max_s_top[:, None]), axis=-1))
    s_tail_mass = np.maximum(-np.expm1(np.minimum(s_lse_top, -1e-7)), 1e-12)
    s_tail_log_q = np.log(s_tail_mass).astype(np.float32)

    safe_t_tail = np.where(has_tail, t_tail_log_p, 0.0).astype(np.float32)
    kl_tail = np.where(has_tail, p_tail * (safe_t_tail - s_tail_log_q), 0.0).astype(np.float32)
    per_row = np.maximum(kl_topk + kl_tail, 0.0)

    if reduction == "none":
        loss = per_row.reshape(orig_prefix)
    elif reduction == "sum":
        loss = float(np.sum(per_row))
    else:
        loss = float(np.mean(per_row))

    if not return_grad:
        return loss

    # Exact chunked gradient dL/dz without materializing full [N, V] FP32 softmax.
    # For v in S_K:    dL/dz_v = (sum_k p_k + p_tail) * q_v - p_v
    # For v not in S_K: dL/dz_v = (sum_k p_k + p_tail * (1 - 1/q_tail)) * q_v
    scale_factor = 1.0 if reduction in ("sum", "none") else (1.0 / max(1, n_rows))
    p_top_sum = np.sum(p_topk, axis=-1)  # (N,)
    tail_ratio = np.where(has_tail, p_tail / s_tail_mass, 0.0).astype(np.float32)
    # Non-topK coefficient on q_v: p_top_sum + p_tail - tail_ratio
    non_topk_coeff = (p_top_sum + p_tail - tail_ratio) * scale_factor  # (N,)
    # Correction added on top-K slots: +tail_ratio * q_k - p_k (scaled)
    q_topk = np.exp(s_log_q)
    topk_delta = (tail_ratio[:, None] * q_topk - p_topk) * scale_factor  # (N, K)

    grad = np.empty_like(flat_s, dtype=np.float32)
    chunk = max(1, min(int(chunk_vocab), vocab))
    for start in range(0, vocab, chunk):
        end = min(vocab, start + chunk)
        block = np.asarray(flat_s[:, start:end], dtype=np.float32)
        q_block = np.exp(block - lse[:, None])
        grad[:, start:end] = non_topk_coeff[:, None] * q_block

    row_arange = np.arange(n_rows)[:, None]
    np.add.at(grad, (row_arange, idx), topk_delta)
    return loss, grad.reshape(arr.shape)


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
    return F.kl_div(
        F.log_softmax(student.float(), dim=-1),
        teacher_log_probs,
        log_target=True,
        reduction="batchmean",
    )


def response_ntp_and_kl_loss(model, conditioned, embeds, ids, response_start: int,
                             teacher_log_probs=None):
    """Compute response NTP and KL in a single student forward pass."""
    _require_torch()
    response_len = len(ids) - response_start
    student_inputs = torch.cat((conditioned, embeds[response_start:-1]), dim=0)
    student = model(inputs_embeds=student_inputs[None], use_cache=False).logits[0, -response_len:]
    student_f32 = student.float()
    ntp = F.cross_entropy(student_f32, ids[response_start:])
    if teacher_log_probs is None:
        with torch.no_grad():
            teacher = model(inputs_embeds=embeds[:-1][None], use_cache=False).logits[0, response_start - 1:]
            teacher = teacher[:response_len]
            teacher_log_probs = F.log_softmax(teacher.float(), dim=-1)
    kl = F.kl_div(
        F.log_softmax(student_f32, dim=-1),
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
                   sparse_teacher=None, chunk_vocab: int = 4096):
    """KL(student || teacher) where student cannot see the raw document tokens.

    Optionally accepts precomputed ``student_logits`` (to share the forward pass
    with ``isolated_qa_loss``), cached ``teacher_logits``, or packed
    ``sparse_teacher=(indices, log_probs, tail_log_prob)`` from
    ``pack_sparse_topk_targets`` to compute chunked Top-K + tail-bucket KL.
    """
    _require_torch()
    from photon_adapter.icae_encoder import ICAEEncoder

    response_len = len(response_ids)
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
    if sparse_teacher is not None:
        topk_idx, topk_lp, tail_lp = sparse_teacher
        return sparse_topk_tail_kl(
            student, topk_idx, topk_lp, tail_lp,
            chunk_vocab=chunk_vocab, reduction="batchmean",
        )
    if teacher_logits is not None:
        teacher = teacher_logits.to(device=student.device, dtype=torch.float32)
    else:
        with torch.no_grad():
            teacher = model(inputs_embeds=teacher_embeds[:-1][None], use_cache=False).logits[
                0, response_start - 1: response_start - 1 + response_len
            ]
    return F.kl_div(
        F.log_softmax(student.float(), dim=-1),
        F.log_softmax(teacher.float(), dim=-1),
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
