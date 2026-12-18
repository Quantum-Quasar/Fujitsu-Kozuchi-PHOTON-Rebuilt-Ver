"""Opt-in Liger-Kernel / Apple Cut-Cross-Entropy Fused Chunked Linear + CE + KL.

Computes exact cross-entropy loss, distillation KL divergence D_KL(p_T || p_S),
and exact gradients (dH, dW, db) directly from hidden states H [N, D] and LM
head weights W [V, D] by streaming over vocabulary chunks V_c using online
log-sum-exp (LSE) accumulation.

Never materializes the full [N, V] logit, log-softmax, or probability tensors:
peak working memory is O(N * C) instead of O(N * V), turning >1 GiB logit
buffers (e.g., N=2048, V=131072..262144 in fp32) into a few megabytes.

Also supports Apple Cut-Cross-Entropy (CCE) gradient filtering: vocabulary
chunks whose maximum probability contribution across all active tokens is
strictly below ``grad_filter_eps`` (and that contain no target token for CE)
are skipped before Pass-2 logit recomputation and backward GEMMs.

Purely opt-in: does not modify any existing default loss or calibration path.
Works in pure NumPy (no PyTorch required) and exposes optional
``torch.autograd.Function`` wrappers when PyTorch is installed.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

try:
    import torch
    from torch.nn import functional as F
except ImportError:  # pragma: no cover - torch optional
    torch = None
    F = None
    TORCH_AVAILABLE = False
else:
    TORCH_AVAILABLE = True


@dataclass
class FusedCEResult:
    """Output of fused chunked linear + cross-entropy."""

    loss: np.ndarray | float
    grad_h: Optional[np.ndarray]
    grad_w: Optional[np.ndarray]
    grad_b: Optional[np.ndarray]
    lse: np.ndarray
    chunks_total: int
    chunks_skipped: int
    peak_chunk_bytes: int


@dataclass
class FusedKLResult:
    """Output of fused chunked linear + distillation KL divergence."""

    loss: np.ndarray | float
    grad_h_student: Optional[np.ndarray]
    grad_w: Optional[np.ndarray]
    grad_b: Optional[np.ndarray]
    lse_teacher: np.ndarray
    lse_student: np.ndarray
    chunks_total: int
    chunks_skipped: int
    peak_chunk_bytes: int


@dataclass
class FusedCEKLResult:
    """Output of joint fused chunked linear + CE + distillation KL."""

    ce_loss: float
    kl_loss: float
    total_loss: float
    grad_h_student: Optional[np.ndarray]
    grad_w: Optional[np.ndarray]
    grad_b: Optional[np.ndarray]
    chunks_total: int
    chunks_skipped: int
    peak_chunk_bytes: int


def _validate_chunk_size(chunk_size: int) -> int:
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    return int(chunk_size)


def _online_lse_update(
    running_max: np.ndarray,
    running_sum: np.ndarray,
    chunk_logits: np.ndarray,
) -> np.ndarray:
    """Exact Milakov-Gimelshein online log-sum-exp update (float64 accumulators).

    Returns the per-row chunk maximum (float64, shape [N]) so Pass 2 can test
    Apple CCE gradient filtering without recomputing chunk logits.
    """
    chunk_max = np.max(chunk_logits, axis=1).astype(np.float64, copy=False)
    new_max = np.maximum(running_max, chunk_max)
    # Handle -inf initial state cleanly without NaN from (-inf) - (-inf)
    prev_scale = np.where(np.isfinite(running_max), np.exp(running_max - new_max), 0.0)
    # Subtract new_max in float32 for speed, accumulate sum in float64 for accuracy
    shifted = chunk_logits - new_max.astype(np.float32)[:, None]
    np.exp(shifted, out=shifted)
    chunk_sum = np.sum(shifted, axis=1, dtype=np.float64)
    running_sum[:] = running_sum * prev_scale + chunk_sum
    running_max[:] = new_max
    return chunk_max


def fused_chunked_ce(
    hidden: np.ndarray,
    weight: np.ndarray,
    targets: np.ndarray,
    *,
    bias: Optional[np.ndarray] = None,
    chunk_size: int = 4096,
    ignore_index: int = -100,
    reduction: str = "mean",
    softcap: Optional[float] = None,
    compute_grad: bool = True,
    compute_grad_w: bool = True,
    grad_filter_eps: float = 0.0,
) -> FusedCEResult:
    """Fused chunked linear projection + cross-entropy loss & gradients (NumPy).

    Parameters
    ----------
    hidden : np.ndarray, shape [N, D]
        Hidden states prior to the LM head.
    weight : np.ndarray, shape [V, D]
        LM head weight matrix.
    targets : np.ndarray, shape [N]
        Integer target token IDs in ``[0, V)`` or ``ignore_index``.
    bias : Optional[np.ndarray], shape [V]
        Optional LM head bias vector.
    chunk_size : int
        Vocabulary chunk width C (default 4096). Peak temporary logit buffer is
        ``N * min(C, V) * 4`` bytes.
    ignore_index : int
        Target label value to exclude from loss and gradient (default -100).
    reduction : {"mean", "sum", "none"}
        Loss reduction mode. When ``"none"`` and ``compute_grad=True``,
        gradients are computed with unit upstream weight on valid tokens.
    softcap : Optional[float]
        Optional Gemma-style final logit softcap ``c * tanh(z / c)``.
    compute_grad : bool
        If True, compute exact ``grad_h`` (and ``grad_w``/``grad_b`` if enabled).
    compute_grad_w : bool
        If True (and ``compute_grad=True``), compute ``grad_w`` and ``grad_b``.
        Set False when the LM head is frozen (e.g. PHOTON sidecar calibration).
    grad_filter_eps : float
        Apple CCE gradient-filtering threshold (>= 0). When > 0, Pass 2 skips
        any vocabulary chunk containing no target token whose max probability
        across valid rows is strictly below ``grad_filter_eps``.
        Set to 0.0 (default) for bit-exact full-vocabulary gradients.
    """
    chunk_size = _validate_chunk_size(chunk_size)
    if reduction not in ("mean", "sum", "none"):
        raise ValueError(f"unsupported reduction: {reduction!r}")
    if grad_filter_eps < 0.0:
        raise ValueError(f"grad_filter_eps must be >= 0, got {grad_filter_eps}")
    if softcap is not None and softcap <= 0.0:
        raise ValueError(f"softcap must be > 0, got {softcap}")

    h = np.ascontiguousarray(hidden, dtype=np.float32)
    w = np.ascontiguousarray(weight, dtype=np.float32)
    y = np.asarray(targets, dtype=np.int64)
    b = np.ascontiguousarray(bias, dtype=np.float32) if bias is not None else None

    if h.ndim != 2 or w.ndim != 2:
        raise ValueError(f"hidden [N, D] and weight [V, D] must be 2D; got {h.shape}, {w.shape}")
    n_tokens, d_model = h.shape
    vocab_size, w_d = w.shape
    if d_model != w_d:
        raise ValueError(f"hidden dim {d_model} != weight dim {w_d}")
    if y.shape != (n_tokens,):
        raise ValueError(f"targets shape {y.shape} != ({n_tokens},)")
    if b is not None and b.shape != (vocab_size,):
        raise ValueError(f"bias shape {b.shape} != ({vocab_size},)")

    valid_mask = y != ignore_index
    if np.any(valid_mask):
        valid_targets = y[valid_mask]
        if np.any((valid_targets < 0) | (valid_targets >= vocab_size)):
            raise ValueError(f"target indices out of bounds for vocab_size={vocab_size}")
    n_valid = int(np.sum(valid_mask))

    if n_tokens == 0 or vocab_size == 0:
        zero_loss: np.ndarray | float = np.zeros((n_tokens,), dtype=np.float32) if reduction == "none" else 0.0
        return FusedCEResult(
            loss=zero_loss,
            grad_h=np.zeros_like(h) if compute_grad else None,
            grad_w=np.zeros_like(w) if (compute_grad and compute_grad_w) else None,
            grad_b=(np.zeros_like(b) if (compute_grad and compute_grad_w and b is not None) else None),
            lse=np.zeros((n_tokens,), dtype=np.float64),
            chunks_total=0,
            chunks_skipped=0,
            peak_chunk_bytes=0,
        )

    eff_chunk = min(chunk_size, vocab_size)
    n_chunks = (vocab_size + eff_chunk - 1) // eff_chunk
    peak_chunk_bytes = n_tokens * eff_chunk * 4

    # Pass 1: Online log-sum-exp and target logit extraction (O(N * C) memory)
    running_max = np.full((n_tokens,), -np.inf, dtype=np.float64)
    running_sum = np.zeros((n_tokens,), dtype=np.float64)
    target_logits = np.zeros((n_tokens,), dtype=np.float64)
    chunk_maxes = np.empty((n_chunks, n_tokens), dtype=np.float64) if grad_filter_eps > 0.0 else None
    chunk_has_target = np.zeros((n_chunks,), dtype=bool) if grad_filter_eps > 0.0 else None

    for c_idx, v_start in enumerate(range(0, vocab_size, eff_chunk)):
        v_end = min(vocab_size, v_start + eff_chunk)
        w_c = w[v_start:v_end]
        z_c = h @ w_c.T
        if b is not None:
            z_c += b[v_start:v_end]
        if softcap is not None:
            np.divide(z_c, softcap, out=z_c)
            np.tanh(z_c, out=z_c)
            np.multiply(z_c, softcap, out=z_c)

        in_chunk = valid_mask & (y >= v_start) & (y < v_end)
        if np.any(in_chunk):
            rows = np.nonzero(in_chunk)[0]
            cols = y[rows] - v_start
            target_logits[rows] = z_c[rows, cols].astype(np.float64)
            if chunk_has_target is not None:
                chunk_has_target[c_idx] = True

        c_max = _online_lse_update(running_max, running_sum, z_c)
        if chunk_maxes is not None:
            chunk_maxes[c_idx] = c_max

    lse = running_max + np.log(running_sum)
    per_token_loss = np.where(valid_mask, lse - target_logits, 0.0)

    if reduction == "mean":
        loss_out: np.ndarray | float = float(np.sum(per_token_loss) / n_valid) if n_valid > 0 else 0.0
    elif reduction == "sum":
        loss_out = float(np.sum(per_token_loss))
    else:
        loss_out = per_token_loss.astype(np.float32)

    if not compute_grad:
        return FusedCEResult(
            loss=loss_out,
            grad_h=None,
            grad_w=None,
            grad_b=None,
            lse=lse,
            chunks_total=n_chunks,
            chunks_skipped=0,
            peak_chunk_bytes=peak_chunk_bytes,
        )

    # Pass 2: Recompute chunk logits and stream exact gradients (O(N * C) memory)
    grad_h = np.zeros((n_tokens, d_model), dtype=np.float32)
    grad_w = np.zeros((vocab_size, d_model), dtype=np.float32) if compute_grad_w else None
    grad_b = np.zeros((vocab_size,), dtype=np.float32) if (compute_grad_w and b is not None) else None

    if n_valid == 0:
        return FusedCEResult(
            loss=loss_out,
            grad_h=grad_h,
            grad_w=grad_w,
            grad_b=grad_b,
            lse=lse,
            chunks_total=n_chunks,
            chunks_skipped=n_chunks,
            peak_chunk_bytes=peak_chunk_bytes,
        )

    upstream = np.zeros((n_tokens,), dtype=np.float32)
    if reduction == "mean":
        upstream[valid_mask] = np.float32(1.0 / n_valid)
    else:
        upstream[valid_mask] = np.float32(1.0)

    lse_f32 = lse.astype(np.float32)
    chunks_skipped = 0

    for c_idx, v_start in enumerate(range(0, vocab_size, eff_chunk)):
        v_end = min(vocab_size, v_start + eff_chunk)

        # Apple CCE gradient filtering: skip chunk before recomputing Z_c
        if grad_filter_eps > 0.0 and not chunk_has_target[c_idx]:
            max_prob = float(np.max(np.exp(chunk_maxes[c_idx, valid_mask] - lse[valid_mask])))
            if max_prob < grad_filter_eps:
                chunks_skipped += 1
                continue

        w_c = w[v_start:v_end]
        z_c = h @ w_c.T
        if b is not None:
            z_c += b[v_start:v_end]

        tanh_u = None
        if softcap is not None:
            tanh_u = np.tanh(z_c / np.float32(softcap))
            z_c = tanh_u * np.float32(softcap)

        # In-place softmax probability: P_c = exp(Z_c - LSE)
        z_c -= lse_f32[:, None]
        np.exp(z_c, out=z_c)

        # Subtract 1 at target positions: dZ_c = (P_c - 1_{y}) * upstream
        in_chunk = valid_mask & (y >= v_start) & (y < v_end)
        if np.any(in_chunk):
            rows = np.nonzero(in_chunk)[0]
            cols = y[rows] - v_start
            z_c[rows, cols] -= np.float32(1.0)

        z_c *= upstream[:, None]

        if tanh_u is not None:
            # d(c * tanh(u / c)) / du = 1 - tanh(u / c)^2
            z_c *= (np.float32(1.0) - tanh_u * tanh_u)

        grad_h += z_c @ w_c
        if grad_w is not None:
            grad_w[v_start:v_end] = z_c.T @ h
        if grad_b is not None:
            grad_b[v_start:v_end] = np.sum(z_c, axis=0, dtype=np.float32)

    return FusedCEResult(
        loss=loss_out,
        grad_h=grad_h,
        grad_w=grad_w,
        grad_b=grad_b,
        lse=lse,
        chunks_total=n_chunks,
        chunks_skipped=chunks_skipped,
        peak_chunk_bytes=peak_chunk_bytes,
    )


def fused_chunked_kl(
    teacher_hidden: np.ndarray,
    student_hidden: np.ndarray,
    weight: np.ndarray,
    *,
    bias: Optional[np.ndarray] = None,
    teacher_weight: Optional[np.ndarray] = None,
    teacher_bias: Optional[np.ndarray] = None,
    chunk_size: int = 4096,
    temperature: float = 1.0,
    scale_by_temp_sq: bool = True,
    reduction: str = "batchmean",
    softcap: Optional[float] = None,
    compute_grad: bool = True,
    compute_grad_w: bool = True,
    grad_filter_eps: float = 0.0,
) -> FusedKLResult:
    """Fused chunked distillation KL divergence D_KL(p_T || p_S) & gradients.

    Computes exact forward KL divergence from teacher and student hidden states
    ``(H_T, H_S)`` and LM head ``W`` (without materializing either ``[N, V]``
    logit matrix) using 2-pass online LSE + optional Apple CCE gradient
    filtering.

    Matches PyTorch ``F.kl_div(log_p_S, log_p_T, log_target=True, reduction='batchmean')``
    (multiplied by ``temperature**2`` when ``scale_by_temp_sq=True``).
    """
    chunk_size = _validate_chunk_size(chunk_size)
    if reduction not in ("batchmean", "mean", "sum", "none"):
        raise ValueError(f"unsupported reduction: {reduction!r}")
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    if grad_filter_eps < 0.0:
        raise ValueError(f"grad_filter_eps must be >= 0, got {grad_filter_eps}")
    if softcap is not None and softcap <= 0.0:
        raise ValueError(f"softcap must be > 0, got {softcap}")

    h_t = np.ascontiguousarray(teacher_hidden, dtype=np.float32)
    h_s = np.ascontiguousarray(student_hidden, dtype=np.float32)
    w_s = np.ascontiguousarray(weight, dtype=np.float32)
    b_s = np.ascontiguousarray(bias, dtype=np.float32) if bias is not None else None
    w_t = np.ascontiguousarray(teacher_weight, dtype=np.float32) if teacher_weight is not None else w_s
    b_t = np.ascontiguousarray(teacher_bias, dtype=np.float32) if teacher_bias is not None else b_s

    if h_t.ndim != 2 or h_s.ndim != 2 or w_s.ndim != 2 or w_t.ndim != 2:
        raise ValueError("hidden states and weights must be 2D")
    n_tokens, d_s = h_s.shape
    n_t, d_t = h_t.shape
    vocab_size, w_s_d = w_s.shape
    v_t, w_t_d = w_t.shape
    if n_tokens != n_t:
        raise ValueError(f"teacher/student token count mismatch: {n_t} vs {n_tokens}")
    if d_s != w_s_d or d_t != w_t_d or vocab_size != v_t:
        raise ValueError("incompatible hidden/weight dimensions")
    if b_s is not None and b_s.shape != (vocab_size,):
        raise ValueError(f"student bias shape {b_s.shape} != ({vocab_size},)")
    if b_t is not None and b_t.shape != (vocab_size,):
        raise ValueError(f"teacher bias shape {b_t.shape} != ({vocab_size},)")

    if n_tokens == 0 or vocab_size == 0:
        zero_loss: np.ndarray | float = np.zeros((n_tokens,), dtype=np.float32) if reduction == "none" else 0.0
        return FusedKLResult(
            loss=zero_loss,
            grad_h_student=np.zeros_like(h_s) if compute_grad else None,
            grad_w=np.zeros_like(w_s) if (compute_grad and compute_grad_w) else None,
            grad_b=(np.zeros_like(b_s) if (compute_grad and compute_grad_w and b_s is not None) else None),
            lse_teacher=np.zeros((n_tokens,), dtype=np.float64),
            lse_student=np.zeros((n_tokens,), dtype=np.float64),
            chunks_total=0,
            chunks_skipped=0,
            peak_chunk_bytes=0,
        )

    eff_chunk = min(chunk_size, vocab_size)
    n_chunks = (vocab_size + eff_chunk - 1) // eff_chunk
    peak_chunk_bytes = 2 * n_tokens * eff_chunk * 4
    inv_temp = np.float32(1.0 / temperature)
    temp_loss_scale = (temperature * temperature) if scale_by_temp_sq else 1.0
    temp_grad_scale = np.float32(temperature if scale_by_temp_sq else (1.0 / temperature))

    # Pass 1: Online LSE for teacher and student
    m_t = np.full((n_tokens,), -np.inf, dtype=np.float64)
    s_t = np.zeros((n_tokens,), dtype=np.float64)
    m_s = np.full((n_tokens,), -np.inf, dtype=np.float64)
    s_s = np.zeros((n_tokens,), dtype=np.float64)
    cmax_t = np.empty((n_chunks, n_tokens), dtype=np.float64) if grad_filter_eps > 0.0 else None
    cmax_s = np.empty((n_chunks, n_tokens), dtype=np.float64) if grad_filter_eps > 0.0 else None

    for c_idx, v_start in enumerate(range(0, vocab_size, eff_chunk)):
        v_end = min(vocab_size, v_start + eff_chunk)
        zt_c = h_t @ w_t[v_start:v_end].T
        if b_t is not None:
            zt_c += b_t[v_start:v_end]
        if softcap is not None:
            np.divide(zt_c, softcap, out=zt_c)
            np.tanh(zt_c, out=zt_c)
            np.multiply(zt_c, softcap, out=zt_c)
        if temperature != 1.0:
            zt_c *= inv_temp
        cm_t = _online_lse_update(m_t, s_t, zt_c)
        if cmax_t is not None:
            cmax_t[c_idx] = cm_t

        zs_c = h_s @ w_s[v_start:v_end].T
        if b_s is not None:
            zs_c += b_s[v_start:v_end]
        if softcap is not None:
            np.divide(zs_c, softcap, out=zs_c)
            np.tanh(zs_c, out=zs_c)
            np.multiply(zs_c, softcap, out=zs_c)
        if temperature != 1.0:
            zs_c *= inv_temp
        cm_s = _online_lse_update(m_s, s_s, zs_c)
        if cmax_s is not None:
            cmax_s[c_idx] = cm_s

    lse_t = m_t + np.log(s_t)
    lse_s = m_s + np.log(s_s)
    lse_t_f32 = lse_t.astype(np.float32)
    lse_s_f32 = lse_s.astype(np.float32)

    # Pass 2: Stream exact KL accumulation and exact student gradients
    per_token_kl = np.zeros((n_tokens,), dtype=np.float64)
    grad_h = np.zeros((n_tokens, d_s), dtype=np.float32) if compute_grad else None
    grad_w = np.zeros((vocab_size, d_s), dtype=np.float32) if (compute_grad and compute_grad_w) else None
    grad_b = np.zeros((vocab_size,), dtype=np.float32) if (compute_grad and compute_grad_w and b_s is not None) else None

    upstream_scale = np.float32(1.0 / n_tokens) if reduction in ("batchmean", "mean") else np.float32(1.0)
    chunks_skipped = 0

    for c_idx, v_start in enumerate(range(0, vocab_size, eff_chunk)):
        v_end = min(vocab_size, v_start + eff_chunk)

        if grad_filter_eps > 0.0:
            max_p_t = float(np.max(np.exp(cmax_t[c_idx] - lse_t)))
            max_p_s = float(np.max(np.exp(cmax_s[c_idx] - lse_s)))
            if max(max_p_t, max_p_s) < grad_filter_eps:
                chunks_skipped += 1
                continue

        w_tc = w_t[v_start:v_end]
        w_sc = w_s[v_start:v_end]

        zt_c = h_t @ w_tc.T
        if b_t is not None:
            zt_c += b_t[v_start:v_end]
        if softcap is not None:
            np.divide(zt_c, softcap, out=zt_c)
            np.tanh(zt_c, out=zt_c)
            np.multiply(zt_c, softcap, out=zt_c)
        if temperature != 1.0:
            zt_c *= inv_temp

        zs_c = h_s @ w_sc.T
        if b_s is not None:
            zs_c += b_s[v_start:v_end]
        tanh_s = None
        if softcap is not None:
            tanh_s = np.tanh(zs_c / np.float32(softcap))
            zs_c = tanh_s * np.float32(softcap)
        if temperature != 1.0:
            zs_c *= inv_temp

        log_pt = zt_c - lse_t_f32[:, None]
        log_ps = zs_c - lse_s_f32[:, None]
        pt = np.exp(log_pt)
        per_token_kl += np.sum(pt * (log_pt - log_ps), axis=1, dtype=np.float64)

        if compute_grad:
            # dZ_s = upstream_scale * temp_grad_scale * (p_S - p_T)
            ps = np.exp(log_ps, out=log_ps)
            ps -= pt
            ps *= np.float32(upstream_scale * temp_grad_scale)
            if tanh_s is not None:
                ps *= (np.float32(1.0) - tanh_s * tanh_s)

            grad_h += ps @ w_sc
            if grad_w is not None:
                grad_w[v_start:v_end] = ps.T @ h_s
            if grad_b is not None:
                grad_b[v_start:v_end] = np.sum(ps, axis=0, dtype=np.float32)

    per_token_kl *= temp_loss_scale
    if reduction in ("batchmean", "mean"):
        loss_out: np.ndarray | float = float(np.mean(per_token_kl))
    elif reduction == "sum":
        loss_out = float(np.sum(per_token_kl))
    else:
        loss_out = per_token_kl.astype(np.float32)

    return FusedKLResult(
        loss=loss_out,
        grad_h_student=grad_h,
        grad_w=grad_w,
        grad_b=grad_b,
        lse_teacher=lse_t,
        lse_student=lse_s,
        chunks_total=n_chunks,
        chunks_skipped=chunks_skipped,
        peak_chunk_bytes=peak_chunk_bytes,
    )


def fused_chunked_ce_and_kl(
    teacher_hidden: np.ndarray,
    student_hidden: np.ndarray,
    weight: np.ndarray,
    targets: np.ndarray,
    *,
    ce_weight: float = 0.1,
    kl_weight: float = 1.0,
    bias: Optional[np.ndarray] = None,
    chunk_size: int = 4096,
    ignore_index: int = -100,
    temperature: float = 1.0,
    scale_by_temp_sq: bool = True,
    softcap: Optional[float] = None,
    compute_grad: bool = True,
    compute_grad_w: bool = False,
    grad_filter_eps: float = 0.0,
) -> FusedCEKLResult:
    """Single-stream fused CE + KL distillation sharing student chunk GEMMs.

    Directly mirrors ``calibrate.py:mtp_batch_loss`` (``kl + 0.1 * ce``) and
    ``photon_adapter/losses.py:response_ntp_and_kl_loss`` without ever
    allocating ``[N, V]`` logits.
    """
    ce_res = fused_chunked_ce(
        student_hidden,
        weight,
        targets,
        bias=bias,
        chunk_size=chunk_size,
        ignore_index=ignore_index,
        reduction="mean",
        softcap=softcap,
        compute_grad=compute_grad,
        compute_grad_w=compute_grad_w,
        grad_filter_eps=grad_filter_eps,
    )
    kl_res = fused_chunked_kl(
        teacher_hidden,
        student_hidden,
        weight,
        bias=bias,
        chunk_size=chunk_size,
        temperature=temperature,
        scale_by_temp_sq=scale_by_temp_sq,
        reduction="batchmean",
        softcap=softcap,
        compute_grad=compute_grad,
        compute_grad_w=compute_grad_w,
        grad_filter_eps=grad_filter_eps,
    )
    ce_val = float(ce_res.loss)
    kl_val = float(kl_res.loss)
    total_val = kl_weight * kl_val + ce_weight * ce_val

    grad_h = None
    grad_w = None
    grad_b = None
    if compute_grad:
        grad_h = (kl_weight * kl_res.grad_h_student + ce_weight * ce_res.grad_h).astype(np.float32)
        if compute_grad_w and ce_res.grad_w is not None and kl_res.grad_w is not None:
            grad_w = (kl_weight * kl_res.grad_w + ce_weight * ce_res.grad_w).astype(np.float32)
        if compute_grad_w and ce_res.grad_b is not None and kl_res.grad_b is not None:
            grad_b = (kl_weight * kl_res.grad_b + ce_weight * ce_res.grad_b).astype(np.float32)

    return FusedCEKLResult(
        ce_loss=ce_val,
        kl_loss=kl_val,
        total_loss=total_val,
        grad_h_student=grad_h,
        grad_w=grad_w,
        grad_b=grad_b,
        chunks_total=ce_res.chunks_total + kl_res.chunks_total,
        chunks_skipped=ce_res.chunks_skipped + kl_res.chunks_skipped,
        peak_chunk_bytes=max(ce_res.peak_chunk_bytes, kl_res.peak_chunk_bytes),
    )


if TORCH_AVAILABLE:  # pragma: no cover - tested when torch is installed
    class _FusedChunkedCEFunction(torch.autograd.Function):
        """PyTorch autograd.Function for zero-[N, V] chunked linear + CE."""

        @staticmethod
        def forward(
            ctx,
            hidden: "torch.Tensor",
            weight: "torch.Tensor",
            targets: "torch.Tensor",
            bias: Optional["torch.Tensor"],
            chunk_size: int,
            ignore_index: int,
            reduction: str,
            softcap: Optional[float],
            grad_filter_eps: float,
        ) -> "torch.Tensor":
            h_f32 = hidden.detach().float()
            w_f32 = weight.detach().float()
            b_f32 = bias.detach().float() if bias is not None else None
            n_tokens = h_f32.shape[0]
            vocab_size = w_f32.shape[0]
            eff_chunk = min(chunk_size, vocab_size)
            n_chunks = (vocab_size + eff_chunk - 1) // eff_chunk

            valid_mask = targets != ignore_index
            n_valid = int(valid_mask.sum().item())
            running_max = torch.full((n_tokens,), -float("inf"), device=h_f32.device, dtype=torch.float64)
            running_sum = torch.zeros((n_tokens,), device=h_f32.device, dtype=torch.float64)
            target_logits = torch.zeros((n_tokens,), device=h_f32.device, dtype=torch.float64)
            chunk_maxes = (
                torch.empty((n_chunks, n_tokens), device=h_f32.device, dtype=torch.float64)
                if grad_filter_eps > 0.0
                else None
            )
            chunk_has_target = torch.zeros((n_chunks,), dtype=torch.bool) if grad_filter_eps > 0.0 else None

            for c_idx, v_start in enumerate(range(0, vocab_size, eff_chunk)):
                v_end = min(vocab_size, v_start + eff_chunk)
                b_c = b_f32[v_start:v_end] if b_f32 is not None else None
                z_c = F.linear(h_f32, w_f32[v_start:v_end], b_c)
                if softcap is not None:
                    z_c = torch.tanh(z_c / softcap) * softcap
                in_chunk = valid_mask & (targets >= v_start) & (targets < v_end)
                if in_chunk.any():
                    rows = in_chunk.nonzero(as_tuple=False).squeeze(-1)
                    cols = targets[rows] - v_start
                    target_logits[rows] = z_c[rows, cols].double()
                    if chunk_has_target is not None:
                        chunk_has_target[c_idx] = True

                c_max = z_c.max(dim=1).values.double()
                new_max = torch.maximum(running_max, c_max)
                prev_scale = torch.where(torch.isfinite(running_max), torch.exp(running_max - new_max), 0.0)
                running_sum = running_sum * prev_scale + torch.exp(z_c - new_max.float().unsqueeze(1)).sum(
                    dim=1, dtype=torch.float64
                )
                running_max = new_max
                if chunk_maxes is not None:
                    chunk_maxes[c_idx] = c_max

            lse = running_max + torch.log(running_sum)
            per_token = torch.where(valid_mask, lse - target_logits, torch.zeros_like(lse))
            if reduction == "mean":
                loss = (per_token.sum() / n_valid).to(hidden.dtype) if n_valid > 0 else hidden.new_zeros(())
            elif reduction == "sum":
                loss = per_token.sum().to(hidden.dtype)
            else:
                loss = per_token.to(hidden.dtype)

            # Save only O(N) LSE + inputs; NEVER save [N, V] logits!
            ctx.save_for_backward(hidden, weight, targets, bias, lse, chunk_maxes)
            ctx.chunk_size = eff_chunk
            ctx.ignore_index = ignore_index
            ctx.reduction = reduction
            ctx.softcap = softcap
            ctx.grad_filter_eps = grad_filter_eps
            ctx.chunk_has_target = chunk_has_target
            ctx.n_valid = n_valid
            return loss

        @staticmethod
        def backward(ctx, grad_output: "torch.Tensor"):
            hidden, weight, targets, bias, lse, chunk_maxes = ctx.saved_tensors
            need_h, need_w, _, need_b = ctx.needs_input_grad[:4]
            h_f32 = hidden.detach().float()
            w_f32 = weight.detach().float()
            b_f32 = bias.detach().float() if bias is not None else None
            n_tokens, d_model = h_f32.shape
            vocab_size = w_f32.shape[0]
            eff_chunk = ctx.chunk_size
            valid_mask = targets != ctx.ignore_index

            grad_h = torch.zeros_like(h_f32) if need_h else None
            grad_w = torch.zeros_like(w_f32) if need_w else None
            grad_b = torch.zeros_like(b_f32) if (need_b and b_f32 is not None) else None

            if ctx.n_valid == 0:
                return (
                    grad_h.to(hidden.dtype) if grad_h is not None else None,
                    grad_w.to(weight.dtype) if grad_w is not None else None,
                    None,
                    grad_b.to(bias.dtype) if grad_b is not None else None,
                    None,
                    None,
                    None,
                    None,
                    None,
                )

            if ctx.reduction == "none":
                upstream = torch.where(valid_mask, grad_output.float(), torch.zeros_like(grad_output.float()))
            else:
                scale = grad_output.float() / ctx.n_valid if ctx.reduction == "mean" else grad_output.float()
                upstream = torch.where(valid_mask, scale, torch.zeros(n_tokens, device=h_f32.device))

            lse_f32 = lse.float()
            for c_idx, v_start in enumerate(range(0, vocab_size, eff_chunk)):
                v_end = min(vocab_size, v_start + eff_chunk)
                if ctx.grad_filter_eps > 0.0 and not bool(ctx.chunk_has_target[c_idx]):
                    max_p = float(torch.exp(chunk_maxes[c_idx, valid_mask] - lse[valid_mask]).max().item())
                    if max_p < ctx.grad_filter_eps:
                        continue
                w_c = w_f32[v_start:v_end]
                b_c = b_f32[v_start:v_end] if b_f32 is not None else None
                z_c = F.linear(h_f32, w_c, b_c)
                tanh_u = None
                if ctx.softcap is not None:
                    tanh_u = torch.tanh(z_c / ctx.softcap)
                    z_c = tanh_u * ctx.softcap
                p_c = torch.exp(z_c - lse_f32.unsqueeze(1))
                in_chunk = valid_mask & (targets >= v_start) & (targets < v_end)
                if in_chunk.any():
                    rows = in_chunk.nonzero(as_tuple=False).squeeze(-1)
                    cols = targets[rows] - v_start
                    p_c[rows, cols] -= 1.0
                dz_c = p_c * upstream.unsqueeze(1)
                if tanh_u is not None:
                    dz_c = dz_c * (1.0 - tanh_u * tanh_u)
                if grad_h is not None:
                    grad_h.addmm_(dz_c, w_c)
                if grad_w is not None:
                    grad_w[v_start:v_end] = dz_c.t() @ h_f32
                if grad_b is not None:
                    grad_b[v_start:v_end] = dz_c.sum(dim=0)

            return (
                grad_h.to(hidden.dtype) if grad_h is not None else None,
                grad_w.to(weight.dtype) if grad_w is not None else None,
                None,
                grad_b.to(bias.dtype) if grad_b is not None else None,
                None,
                None,
                None,
                None,
                None,
            )

    class _FusedChunkedKLFunction(torch.autograd.Function):
        """PyTorch autograd.Function for zero-[N, V] chunked linear + distillation KL."""

        @staticmethod
        def forward(
            ctx,
            student_hidden: "torch.Tensor",
            teacher_hidden: "torch.Tensor",
            weight: "torch.Tensor",
            bias: Optional["torch.Tensor"],
            chunk_size: int,
            temperature: float,
            scale_by_temp_sq: bool,
            reduction: str,
            softcap: Optional[float],
            grad_filter_eps: float,
        ) -> "torch.Tensor":
            hs = student_hidden.detach().float()
            ht = teacher_hidden.detach().float()
            w = weight.detach().float()
            b = bias.detach().float() if bias is not None else None
            n_tokens = hs.shape[0]
            vocab_size = w.shape[0]
            eff_chunk = min(chunk_size, vocab_size)
            n_chunks = (vocab_size + eff_chunk - 1) // eff_chunk

            m_t = torch.full((n_tokens,), -float("inf"), device=hs.device, dtype=torch.float64)
            s_t = torch.zeros((n_tokens,), device=hs.device, dtype=torch.float64)
            m_s = torch.full((n_tokens,), -float("inf"), device=hs.device, dtype=torch.float64)
            s_s = torch.zeros((n_tokens,), device=hs.device, dtype=torch.float64)
            cmax_t = (
                torch.empty((n_chunks, n_tokens), device=hs.device, dtype=torch.float64)
                if grad_filter_eps > 0.0
                else None
            )
            cmax_s = (
                torch.empty((n_chunks, n_tokens), device=hs.device, dtype=torch.float64)
                if grad_filter_eps > 0.0
                else None
            )

            for c_idx, v_start in enumerate(range(0, vocab_size, eff_chunk)):
                v_end = min(vocab_size, v_start + eff_chunk)
                w_c = w[v_start:v_end]
                b_c = b[v_start:v_end] if b is not None else None
                zt = F.linear(ht, w_c, b_c)
                zs = F.linear(hs, w_c, b_c)
                if softcap is not None:
                    zt = torch.tanh(zt / softcap) * softcap
                    zs = torch.tanh(zs / softcap) * softcap
                if temperature != 1.0:
                    zt = zt / temperature
                    zs = zs / temperature
                cm_t = zt.max(dim=1).values.double()
                nm_t = torch.maximum(m_t, cm_t)
                s_t = s_t * torch.where(torch.isfinite(m_t), torch.exp(m_t - nm_t), 0.0) + torch.exp(
                    zt - nm_t.float().unsqueeze(1)
                ).sum(dim=1, dtype=torch.float64)
                m_t = nm_t

                cm_s = zs.max(dim=1).values.double()
                nm_s = torch.maximum(m_s, cm_s)
                s_s = s_s * torch.where(torch.isfinite(m_s), torch.exp(m_s - nm_s), 0.0) + torch.exp(
                    zs - nm_s.float().unsqueeze(1)
                ).sum(dim=1, dtype=torch.float64)
                m_s = nm_s
                if cmax_t is not None:
                    cmax_t[c_idx] = cm_t
                    cmax_s[c_idx] = cm_s

            lse_t = m_t + torch.log(s_t)
            lse_s = m_s + torch.log(s_s)
            per_token_kl = torch.zeros((n_tokens,), device=hs.device, dtype=torch.float64)
            for c_idx, v_start in enumerate(range(0, vocab_size, eff_chunk)):
                v_end = min(vocab_size, v_start + eff_chunk)
                if grad_filter_eps > 0.0:
                    max_pt = float(torch.exp(cmax_t[c_idx] - lse_t).max().item())
                    max_ps = float(torch.exp(cmax_s[c_idx] - lse_s).max().item())
                    if max(max_pt, max_ps) < grad_filter_eps:
                        continue
                w_c = w[v_start:v_end]
                b_c = b[v_start:v_end] if b is not None else None
                zt = F.linear(ht, w_c, b_c)
                zs = F.linear(hs, w_c, b_c)
                if softcap is not None:
                    zt = torch.tanh(zt / softcap) * softcap
                    zs = torch.tanh(zs / softcap) * softcap
                if temperature != 1.0:
                    zt = zt / temperature
                    zs = zs / temperature
                log_pt = zt - lse_t.float().unsqueeze(1)
                log_ps = zs - lse_s.float().unsqueeze(1)
                per_token_kl += (torch.exp(log_pt) * (log_pt - log_ps)).sum(dim=1, dtype=torch.float64)

            if scale_by_temp_sq:
                per_token_kl = per_token_kl * (temperature * temperature)
            if reduction in ("batchmean", "mean"):
                loss = per_token_kl.mean().to(student_hidden.dtype)
            elif reduction == "sum":
                loss = per_token_kl.sum().to(student_hidden.dtype)
            else:
                loss = per_token_kl.to(student_hidden.dtype)

            ctx.save_for_backward(student_hidden, teacher_hidden, weight, bias, lse_t, lse_s, cmax_t, cmax_s)
            ctx.chunk_size = eff_chunk
            ctx.temperature = temperature
            ctx.scale_by_temp_sq = scale_by_temp_sq
            ctx.reduction = reduction
            ctx.softcap = softcap
            ctx.grad_filter_eps = grad_filter_eps
            return loss

        @staticmethod
        def backward(ctx, grad_output: "torch.Tensor"):
            student_hidden, teacher_hidden, weight, bias, lse_t, lse_s, cmax_t, cmax_s = ctx.saved_tensors
            need_hs, _, need_w, need_b = ctx.needs_input_grad[:4]
            hs = student_hidden.detach().float()
            ht = teacher_hidden.detach().float()
            w = weight.detach().float()
            b = bias.detach().float() if bias is not None else None
            n_tokens = hs.shape[0]
            vocab_size = w.shape[0]
            eff_chunk = ctx.chunk_size

            grad_hs = torch.zeros_like(hs) if need_hs else None
            grad_w = torch.zeros_like(w) if need_w else None
            grad_b = torch.zeros_like(b) if (need_b and b is not None) else None

            if ctx.reduction == "none":
                upstream = grad_output.float()
            elif ctx.reduction in ("batchmean", "mean"):
                upstream = torch.full((n_tokens,), float(grad_output.item()) / n_tokens, device=hs.device)
            else:
                upstream = torch.full((n_tokens,), float(grad_output.item()), device=hs.device)
            t_scale = ctx.temperature if ctx.scale_by_temp_sq else (1.0 / ctx.temperature)
            upstream = upstream * t_scale

            for c_idx, v_start in enumerate(range(0, vocab_size, eff_chunk)):
                v_end = min(vocab_size, v_start + eff_chunk)
                if ctx.grad_filter_eps > 0.0:
                    max_pt = float(torch.exp(cmax_t[c_idx] - lse_t).max().item())
                    max_ps = float(torch.exp(cmax_s[c_idx] - lse_s).max().item())
                    if max(max_pt, max_ps) < ctx.grad_filter_eps:
                        continue
                w_c = w[v_start:v_end]
                b_c = b[v_start:v_end] if b is not None else None
                zt = F.linear(ht, w_c, b_c)
                zs = F.linear(hs, w_c, b_c)
                tanh_s = None
                if ctx.softcap is not None:
                    zt = torch.tanh(zt / ctx.softcap) * ctx.softcap
                    tanh_s = torch.tanh(zs / ctx.softcap)
                    zs = tanh_s * ctx.softcap
                if ctx.temperature != 1.0:
                    zt = zt / ctx.temperature
                    zs = zs / ctx.temperature
                pt = torch.exp(zt - lse_t.float().unsqueeze(1))
                ps = torch.exp(zs - lse_s.float().unsqueeze(1))
                dz = (ps - pt) * upstream.unsqueeze(1)
                if tanh_s is not None:
                    dz = dz * (1.0 - tanh_s * tanh_s)
                if grad_hs is not None:
                    grad_hs.addmm_(dz, w_c)
                if grad_w is not None:
                    grad_w[v_start:v_end] = dz.t() @ hs
                if grad_b is not None:
                    grad_b[v_start:v_end] = dz.sum(dim=0)

            return (
                grad_hs.to(student_hidden.dtype) if grad_hs is not None else None,
                None,
                grad_w.to(weight.dtype) if grad_w is not None else None,
                grad_b.to(bias.dtype) if grad_b is not None else None,
                None,
                None,
                None,
                None,
                None,
                None,
            )


def torch_fused_chunked_ce(
    hidden: "torch.Tensor",
    weight: "torch.Tensor",
    targets: "torch.Tensor",
    *,
    bias: Optional["torch.Tensor"] = None,
    chunk_size: int = 4096,
    ignore_index: int = -100,
    reduction: str = "mean",
    softcap: Optional[float] = None,
    grad_filter_eps: float = 0.0,
) -> "torch.Tensor":
    """Opt-in PyTorch autograd wrapper for zero-[N, V] fused chunked CE."""
    if not TORCH_AVAILABLE:
        raise ImportError("torch_fused_chunked_ce requires PyTorch")
    return _FusedChunkedCEFunction.apply(
        hidden, weight, targets, bias, chunk_size, ignore_index, reduction, softcap, grad_filter_eps
    )


def torch_fused_chunked_kl(
    teacher_hidden: "torch.Tensor",
    student_hidden: "torch.Tensor",
    weight: "torch.Tensor",
    *,
    bias: Optional["torch.Tensor"] = None,
    chunk_size: int = 4096,
    temperature: float = 1.0,
    scale_by_temp_sq: bool = True,
    reduction: str = "batchmean",
    softcap: Optional[float] = None,
    grad_filter_eps: float = 0.0,
) -> "torch.Tensor":
    """Opt-in PyTorch autograd wrapper for zero-[N, V] fused chunked KL."""
    if not TORCH_AVAILABLE:
        raise ImportError("torch_fused_chunked_kl requires PyTorch")
    return _FusedChunkedKLFunction.apply(
        student_hidden,
        teacher_hidden,
        weight,
        bias,
        chunk_size,
        temperature,
        scale_by_temp_sq,
        reduction,
        softcap,
        grad_filter_eps,
    )
