"""Loss terms, rate-distortion chunking, and Rényi-2 KV water-filling for PHOTON."""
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


def _as_float64_2d(array) -> np.ndarray:
    if torch is not None and isinstance(array, torch.Tensor):
        arr = array.detach().cpu().to(torch.float64).numpy()
    else:
        arr = np.asarray(array, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"expected 2D array, got shape {arr.shape}")
    return arr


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
    """Compute response NTP and KL in a single student forward pass and single log_softmax."""
    _require_torch()
    response_len = len(ids) - response_start
    student_inputs = torch.cat((conditioned, embeds[response_start:-1]), dim=0)
    student = model(inputs_embeds=student_inputs[None], use_cache=False).logits[0, -response_len:]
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

    Optionally accepts precomputed ``student_log_probs`` / ``student_logits``
    (to share the forward pass and log_softmax with ``isolated_qa_loss``) and
    cached ``teacher_log_probs`` / ``teacher_logits`` to avoid re-running the
    frozen teacher or recomputing teacher log_softmax every step.
    """
    _require_torch()
    from photon_adapter.icae_encoder import ICAEEncoder

    response_len = len(response_ids)
    if student_log_probs is not None:
        s_log_probs = student_log_probs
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

    if teacher_log_probs is not None:
        t_log_probs = teacher_log_probs.to(device=s_log_probs.device, dtype=torch.float32)
    elif teacher_logits is not None:
        teacher = teacher_logits.to(device=s_log_probs.device, dtype=torch.float32)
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


def chunk_distortion(embeddings, spans: list[tuple[int, int]]) -> float:
    """Total within-chunk squared-error scatter sum_k sum_{t in span_k} ||e_t - mu_k||_2^2."""
    emb = _as_float64_2d(embeddings)
    total = 0.0
    for start, end in spans:
        if end <= start:
            continue
        seg = emb[start:end]
        diff = seg - seg.mean(axis=0, keepdims=True)
        total += float(np.sum(diff * diff))
    return total


def rd_adaptive_chunks_dp(embeddings, num_chunks: int) -> tuple[list[tuple[int, int]], float]:
    """Exact Rate-Distortion optimal contiguous chunking via prefix-sum scatter DP.

    Minimizes sum_{k=1}^{num_chunks} sum_{t in [b_{k-1}, b_k)} ||e_t - mean_k||_2^2.
    Returns ``(spans, total_distortion)`` where ``spans`` is a list of ``(start, end)``
    half-open index tuples partitioning ``[0, T)``.
    """
    emb = _as_float64_2d(embeddings)
    n_tokens, width = emb.shape
    if n_tokens == 0:
        return [], 0.0
    k_chunks = int(num_chunks)
    if k_chunks < 1 or k_chunks > n_tokens:
        raise ValueError(f"num_chunks must satisfy 1 <= num_chunks <= {n_tokens}; got {k_chunks}")
    if k_chunks == 1:
        diff = emb - emb.mean(axis=0, keepdims=True)
        return [(0, n_tokens)], float(np.sum(diff * diff))
    if k_chunks == n_tokens:
        return [(i, i + 1) for i in range(n_tokens)], 0.0

    # Prefix sums S1[t] = sum_{i < t} e_i, S2[t] = sum_{i < t} ||e_i||^2
    s1 = np.zeros((n_tokens + 1, width), dtype=np.float64)
    np.cumsum(emb, axis=0, out=s1[1:])
    s2 = np.zeros(n_tokens + 1, dtype=np.float64)
    np.cumsum(np.sum(emb * emb, axis=1), out=s2[1:])

    # Compute exact interval scatter cost[a, b] for all 0 <= a < b <= n_tokens via one BLAS GEMM.
    gram = s1 @ s1.T
    diag = np.diag(gram)
    sq_norm_diff = np.maximum(0.0, diag[:, None] + diag[None, :] - 2.0 * gram)
    idx = np.arange(n_tokens + 1)
    lengths = idx[None, :] - idx[:, None]  # b - a
    cost = np.full((n_tokens + 1, n_tokens + 1), np.inf, dtype=np.float64)
    upper = lengths > 0
    cost[upper] = np.maximum(
        0.0,
        (s2[None, :] - s2[:, None])[upper] - sq_norm_diff[upper] / lengths[upper],
    )

    dp = np.full((k_chunks + 1, n_tokens + 1), np.inf, dtype=np.float64)
    parent = np.zeros((k_chunks + 1, n_tokens + 1), dtype=np.int64)
    dp[1, 1:] = cost[0, 1:]
    for k in range(2, k_chunks + 1):
        prev = dp[k - 1]
        for j in range(k, n_tokens - (k_chunks - k) + 1):
            candidates = prev[k - 1:j] + cost[k - 1:j, j]
            best_rel = int(np.argmin(candidates))
            dp[k, j] = candidates[best_rel]
            parent[k, j] = (k - 1) + best_rel

    boundaries = [n_tokens]
    cur = n_tokens
    for k in range(k_chunks, 1, -1):
        cur = int(parent[k, cur])
        boundaries.append(cur)
    boundaries.append(0)
    boundaries.reverse()
    spans = [(boundaries[i], boundaries[i + 1]) for i in range(k_chunks)]
    return spans, float(dp[k_chunks, n_tokens])


class WelfordChunkSplitter:
    """O(1)-state streaming online chunk boundary detector using multivariate Welford scatter."""

    def __init__(self, threshold: float, min_chunk: int = 1, max_chunk: int | None = None):
        if threshold < 0.0:
            raise ValueError("threshold must be non-negative")
        if min_chunk < 1:
            raise ValueError("min_chunk must be >= 1")
        if max_chunk is not None and max_chunk < min_chunk:
            raise ValueError("max_chunk must be >= min_chunk")
        self.threshold = float(threshold)
        self.min_chunk = int(min_chunk)
        self.max_chunk = None if max_chunk is None else int(max_chunk)
        self.count: int = 0
        self.mean: np.ndarray | None = None
        self.m2: float = 0.0

    def reset(self) -> None:
        self.count = 0
        self.mean = None
        self.m2 = 0.0

    def current_scatter(self) -> float:
        return float(self.m2)

    def update(self, vec) -> bool:
        """Consume one embedding vector; return True if a boundary is emitted before ``vec``."""
        x = np.asarray(vec, dtype=np.float64).reshape(-1)
        if self.count == 0:
            self.count = 1
            self.mean = x.copy()
            self.m2 = 0.0
            return False

        # Candidate Welford scatter if x is appended to the current chunk.
        next_count = self.count + 1
        delta = x - self.mean
        next_mean = self.mean + delta / next_count
        delta2 = x - next_mean
        next_m2 = self.m2 + float(np.dot(delta, delta2))

        hit_max = self.max_chunk is not None and self.count >= self.max_chunk
        hit_thresh = self.count >= self.min_chunk and next_m2 > self.threshold
        if hit_max or hit_thresh:
            self.count = 1
            self.mean = x.copy()
            self.m2 = 0.0
            return True

        self.count = next_count
        self.mean = next_mean
        self.m2 = next_m2
        return False

    def split(self, embeddings) -> list[tuple[int, int]]:
        """Stream an entire (T, d) sequence and return contiguous (start, end) chunk spans."""
        emb = _as_float64_2d(embeddings)
        self.reset()
        n_tokens = emb.shape[0]
        if n_tokens == 0:
            return []
        spans: list[tuple[int, int]] = []
        start = 0
        for idx in range(n_tokens):
            if self.update(emb[idx]):
                spans.append((start, idx))
                start = idx
        spans.append((start, n_tokens))
        return spans


_GGML_KV_BIT_TO_TYPE = {
    2: "Q2_K",
    4: "Q4_0",
    8: "Q8_0",
    16: "F16",
}


def renyi2_kv_waterfill(attention_weights, variances, avg_bits: float,
                        discrete_ladder: tuple[int, ...] = (2, 4, 8, 16)) -> dict:
    """Optimal per-layer KV quantization bit allocation via Rényi-2 attention-entropy water-filling.

    For each layer l, the attention output perturbation variance under independent KV
    quantization noise scales as:
        D_l(b_l) = w_l * 2^(-2 * b_l),  w_l = 2^(-H_2(a_l)) * sigma_l^2 = (sum_i a_{l,i}^2) * sigma_l^2.

    Solves both the continuous KKT water-filling problem and the exact convex greedy
    projection onto ``discrete_ladder`` under the average-bit budget ``avg_bits``,
    returning optimal per-layer GGML KV quantization types (``Q2_K``, ``Q4_0``, ``Q8_0``, ``F16``).
    """
    ladder = tuple(sorted({int(b) for b in discrete_ladder}))
    if not ladder or ladder[0] <= 0:
        raise ValueError("discrete_ladder must contain positive integer bit-widths")
    vars_arr = np.asarray(variances, dtype=np.float64).reshape(-1)
    n_layers = vars_arr.shape[0]
    if n_layers == 0:
        raise ValueError("variances must be non-empty")
    if np.any(vars_arr <= 0.0) or not np.all(np.isfinite(vars_arr)):
        raise ValueError("variances must be strictly positive and finite")
    if not (ladder[0] <= avg_bits <= ladder[-1]):
        raise ValueError(f"avg_bits={avg_bits} must lie within [{ladder[0]}, {ladder[-1]}]")

    # Compute per-layer collision probability P2_l = E[sum_i a_{l,i}^2] and Rényi-2 entropy H2_l.
    p2 = np.empty(n_layers, dtype=np.float64)
    h2 = np.empty(n_layers, dtype=np.float64)
    for idx in range(n_layers):
        raw = np.asarray(attention_weights[idx], dtype=np.float64)
        if raw.ndim == 1:
            row_sum = float(np.sum(raw))
            probs = raw / row_sum if row_sum > 0.0 else np.full_like(raw, 1.0 / max(1, raw.size))
            coll = float(np.sum(probs * probs))
        else:
            rows = raw.reshape(-1, raw.shape[-1])
            row_sums = np.sum(rows, axis=-1, keepdims=True)
            probs = np.where(row_sums > 0.0, rows / np.maximum(row_sums, 1e-30), 1.0 / rows.shape[-1])
            coll = float(np.mean(np.sum(probs * probs, axis=-1)))
        coll = max(coll, 1e-30)
        p2[idx] = coll
        h2[idx] = -math.log2(coll)

    weights = p2 * vars_arr

    # Continuous KKT water-filling: b_l(lambda) = clip(0.5 * (log2(w_l) - lambda), b_min, b_max).
    log2_w = np.log2(np.maximum(weights, 1e-300))
    b_min, b_max = float(ladder[0]), float(ladder[-1])
    lo = float(np.min(log2_w)) - 2.0 * b_max - 1.0
    hi = float(np.max(log2_w)) - 2.0 * b_min + 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        b_mid = np.clip(0.5 * (log2_w - mid), b_min, b_max)
        if float(np.mean(b_mid)) > avg_bits:
            lo = mid
        else:
            hi = mid
    continuous_bits = np.clip(0.5 * (log2_w - 0.5 * (lo + hi)), b_min, b_max)

    # Exact convex greedy marginal-distortion allocation on discrete_ladder within total bit budget.
    budget = int(math.floor(n_layers * avg_bits + 1e-9))
    level_idx = np.zeros(n_layers, dtype=np.int64)
    used_bits = n_layers * ladder[0]
    while used_bits < budget:
        best_layer = -1
        best_gain_per_bit = -1.0
        for idx in range(n_layers):
            cur_lvl = int(level_idx[idx])
            if cur_lvl + 1 >= len(ladder):
                continue
            cur_b = ladder[cur_lvl]
            nxt_b = ladder[cur_lvl + 1]
            delta_b = nxt_b - cur_b
            if used_bits + delta_b > budget:
                continue
            gain = weights[idx] * (math.ldexp(1.0, -2 * cur_b) - math.ldexp(1.0, -2 * nxt_b))
            gain_per_bit = gain / delta_b
            if gain_per_bit > best_gain_per_bit:
                best_gain_per_bit = gain_per_bit
                best_layer = idx
        if best_layer < 0:
            break
        cur_lvl = int(level_idx[best_layer])
        used_bits += ladder[cur_lvl + 1] - ladder[cur_lvl]
        level_idx[best_layer] = cur_lvl + 1

    bits = [int(ladder[int(i)]) for i in level_idx]
    ggml_types = [_GGML_KV_BIT_TO_TYPE.get(b, f"Q{b}_0") for b in bits]
    distortion = float(sum(weights[i] * (2.0 ** (-2.0 * bits[i])) for i in range(n_layers)))
    uniform_distortion = float(np.sum(weights) * (2.0 ** (-2.0 * avg_bits)))
    return {
        "ggml_types": ggml_types,
        "bits": bits,
        "continuous_bits": [float(b) for b in continuous_bits],
        "renyi2_entropy": [float(v) for v in h2],
        "weights": [float(w) for w in weights],
        "avg_bits_actual": float(sum(bits) / n_layers),
        "distortion": distortion,
        "uniform_distortion": uniform_distortion,
    }
