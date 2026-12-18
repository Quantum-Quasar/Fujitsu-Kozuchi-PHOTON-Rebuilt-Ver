"""Loss terms for PHOTON-Adapter staged training."""
from __future__ import annotations

from dataclasses import dataclass

from photon_adapter.merging_and_ot import sinkhorn_feature_alignment_loss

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


def sinkhorn_ot_feature_loss(
    student_slots,
    teacher_states,
    *,
    eps: float = 0.05,
    max_iters: int = 50,
    tol: float = 1e-6,
    metric: str = "cosine",
    detach_plan: bool = True,
):
    """Opt-in log-domain Sinkhorn OT feature alignment loss (S coarse slots vs L teacher tokens).

    Replaces rigid uniform chunk pooling with an entropic Optimal-Transport plan
    ``P*`` solved in log-domain Sinkhorn-Knopp iterations. Works with both
    PyTorch tensors (differentiable w.r.t. ``student_slots``) and NumPy arrays.
    """
    return sinkhorn_feature_alignment_loss(
        student_slots,
        teacher_states,
        eps=eps,
        max_iters=max_iters,
        tol=tol,
        metric=metric,
        detach_plan=detach_plan,
    )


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
                   student_logits=None, teacher_logits=None):
    """KL(student || teacher) where student cannot see the raw document tokens.

    Optionally accepts precomputed ``student_logits`` (to share the forward pass
    with ``isolated_qa_loss``) and cached ``teacher_logits`` to avoid re-running
    the frozen teacher every step.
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
    ot_weight = weights.get("sinkhorn_ot", 0.0)
    if ot_weight and "sinkhorn_ot" in parts:
        total = total + ot_weight * parts["sinkhorn_ot"]
    return LossBundle(total, hidden, icae, recon, ntp, kl, consistency)
