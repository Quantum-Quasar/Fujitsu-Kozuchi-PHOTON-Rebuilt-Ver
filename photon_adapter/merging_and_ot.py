"""Frontier model merging (RegMean / RegMean++) and Entropic Sinkhorn OT alignment.

Pure-NumPy core with optional PyTorch autograd interoperability:

1. **RegMean / RegMean++ Closed-Form Gram-Weighted Linear Merging**
   (Jin et al., ICLR 2023; Nguyen et al., TMLR 2026):
   Merges K domain-specialized linear layers W_k using their input activation
   Gram matrices G_k = X_k^T X_k without retraining:

       G_tilde_k = alpha_k * G_k + (1 - alpha_k) * diag(G_k)
       W_merged  = (sum_k c_k G_tilde_k + ridge * I)^{-1} (sum_k c_k G_tilde_k W_k)

   For PHOTON sidecars (chunk_down/up, converter_down/up, mtp_down/up), also
   supports RegMean++ depth-ordered merged-prefix Gram propagation across each
   two-layer bottleneck MLP.

2. **Log-Domain Stabilized Sinkhorn-Knopp Optimal-Transport Feature Alignment**
   (Cuturi, 2013; Peyre & Cuturi, 2019; ULD / OT-Distill, 2024-2025):
   Aligns compressed coarse-slot hidden states M in R^{S x d} to variable-length
   fine-token teacher states H in R^{L x d} (S != L) in O(S * L) log-domain
   iterations without overflow or underflow.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover - pure NumPy fallback
    torch = None

SIDECAR_LINEAR_KEYS: tuple[str, ...] = (
    "chunk_down",
    "chunk_up",
    "converter_down",
    "converter_up",
    "mtp_down",
    "mtp_up",
)

# Depth-ordered (down, up, uses_silu_always) pairs for RegMean++ merged-prefix propagation.
_SIDECAR_MLP_PAIRS: tuple[tuple[str, str, bool], ...] = (
    ("chunk_down", "chunk_up", False),
    ("converter_down", "converter_up", False),
    ("mtp_down", "mtp_up", True),
)


def _is_torch_tensor(x: Any) -> bool:
    return torch is not None and isinstance(x, torch.Tensor)


def _to_numpy(x: Any, dtype: Any = np.float64) -> np.ndarray:
    if _is_torch_tensor(x):
        arr = x.detach().cpu().numpy()
    else:
        arr = np.asarray(x)
    return np.asarray(arr, dtype=dtype)


def _silu_np(x: np.ndarray) -> np.ndarray:
    # Numerically stable SiLU: x * sigmoid(x) without overflow for large negative x.
    x64 = np.asarray(x, dtype=np.float64)
    pos = x64 >= 0
    out = np.empty_like(x64)
    out[pos] = x64[pos] / (1.0 + np.exp(-x64[pos]))
    exp_x = np.exp(x64[~pos])
    out[~pos] = x64[~pos] * exp_x / (1.0 + exp_x)
    return out


def _strip_sidecar_key(key: str) -> str:
    base = key
    if base.startswith("photon."):
        base = base[len("photon."):]
    if base.endswith(".weight"):
        base = base[:-len(".weight")]
    return base


def compute_gram_matrix(activations: Any, *, normalize: bool = False) -> np.ndarray:
    """Compute input activation Gram matrix G = X^T X in float64.

    Parameters
    ----------
    activations:
        Array or tensor of shape ``(..., d_in)``. Leading dimensions are
        flattened into ``N`` rows.
    normalize:
        If True, divide by the number of rows ``N`` (second-moment matrix).
    """
    x = _to_numpy(activations, dtype=np.float64)
    if x.ndim < 1:
        raise ValueError("activations must have at least 1 dimension")
    if x.ndim == 1:
        x = x[None, :]
    else:
        x = x.reshape(-1, x.shape[-1])
    if x.shape[0] == 0:
        raise ValueError("activations must contain at least one sample")
    gram = x.T @ x
    if normalize:
        gram = gram / float(x.shape[0])
    # Enforce exact symmetry against floating-point rounding drift.
    return 0.5 * (gram + gram.T)


def _validate_alphas(alpha: float | Sequence[float], k: int) -> list[float]:
    if isinstance(alpha, (int, float, np.floating)):
        vals = [float(alpha)] * k
    else:
        vals = [float(a) for a in alpha]
        if len(vals) != k:
            raise ValueError(f"alpha length ({len(vals)}) must match number of models ({k})")
    for a in vals:
        if not np.isfinite(a) or a < 0.0 or a > 1.0:
            raise ValueError(f"alpha must be finite and in [0, 1], got {a}")
    return vals


def _validate_domain_weights(domain_weights: Sequence[float] | None, k: int) -> list[float]:
    if domain_weights is None:
        return [1.0] * k
    vals = [float(w) for w in domain_weights]
    if len(vals) != k:
        raise ValueError(f"domain_weights length ({len(vals)}) must match number of models ({k})")
    if any((not np.isfinite(w)) or w < 0.0 for w in vals) or sum(vals) <= 0.0:
        raise ValueError("domain_weights must be finite, non-negative, and have positive sum")
    return vals


def regmean_merge_linear(
    weights: Sequence[Any],
    grams: Sequence[Any],
    alpha: float | Sequence[float] = 0.9,
    ridge: float = 1e-4,
    *,
    domain_weights: Sequence[float] | None = None,
    layout: str = "auto",
) -> Any:
    """Merge K linear weight matrices in closed form using RegMean / RegMean++.

    Solves the regularized multi-domain output-matching normal equations:

        G_tilde_k = alpha_k * G_k + (1 - alpha_k) * diag(G_k)
        A         = sum_k c_k * G_tilde_k + ridge * I
        W_merged  = A^{-1} sum_k c_k * G_tilde_k @ W_k      (for (d_in, d_out))
        W_merged  = (A^{-1} sum_k c_k * G_tilde_k @ W_k^T)^T (for (d_out, d_in))

    Parameters
    ----------
    weights:
        Sequence of K 2D weight matrices with identical shape.
    grams:
        Sequence of K square Gram matrices ``G_k`` of shape ``(d_in, d_in)``.
    alpha:
        Off-diagonal retention factor in ``[0, 1]`` (scalar or per-domain list).
        ``1.0`` is pure RegMean; ``0.0`` keeps only diagonal variance terms;
        ``0.9`` is the standard Jin et al. (ICLR 2023) shrinkage default.
    ridge:
        Non-negative Tikhonov damping added to the summed Gram diagonal.
    domain_weights:
        Optional sequence of K non-negative domain scaling weights ``c_k``.
    layout:
        Weight matrix orientation: ``"in_out"`` for ``(d_in, d_out)``,
        ``"out_in"`` for PyTorch ``nn.Linear`` ``(d_out, d_in)``, or ``"auto"``
        (infers from matching ``d_in``, defaulting to ``"in_out"`` for square
        matrices).

    Returns
    -------
    Merged weight matrix with the same container type (NumPy array or PyTorch
    tensor), shape, and dtype as ``weights[0]``.
    """
    if len(weights) == 0:
        raise ValueError("weights must be a non-empty sequence")
    if len(weights) != len(grams):
        raise ValueError(f"weights ({len(weights)}) and grams ({len(grams)}) must have equal length")
    if not np.isfinite(ridge) or ridge < 0.0:
        raise ValueError(f"ridge must be finite and >= 0, got {ridge}")
    if layout not in ("auto", "in_out", "out_in"):
        raise ValueError(f"layout must be 'auto', 'in_out', or 'out_in', got {layout!r}")

    k = len(weights)
    alphas = _validate_alphas(alpha, k)
    c_weights = _validate_domain_weights(domain_weights, k)
    return_torch = _is_torch_tensor(weights[0])
    ref_tensor = weights[0] if return_torch else None
    ref_np_dtype = None if return_torch else np.asarray(weights[0]).dtype

    w_list = [_to_numpy(w, dtype=np.float64) for w in weights]
    g_list = [_to_numpy(g, dtype=np.float64) for g in grams]

    shape = w_list[0].shape
    if len(shape) != 2:
        raise ValueError(f"regmean_merge_linear expects 2D weight matrices, got shape {shape}")
    for idx, w in enumerate(w_list):
        if w.shape != shape:
            raise ValueError(f"weight[{idx}] shape {w.shape} does not match weight[0] shape {shape}")

    d_in = g_list[0].shape[0]
    for idx, g in enumerate(g_list):
        if g.ndim != 2 or g.shape != (d_in, d_in):
            raise ValueError(f"gram[{idx}] must be square ({d_in}, {d_in}), got {g.shape}")

    if layout == "auto":
        if shape[0] == d_in and shape[1] != d_in:
            resolved_layout = "in_out"
        elif shape[1] == d_in and shape[0] != d_in:
            resolved_layout = "out_in"
        elif shape[0] == d_in and shape[1] == d_in:
            resolved_layout = "in_out"
        else:
            raise ValueError(
                f"weight shape {shape} is incompatible with Gram dimension {d_in}"
            )
    else:
        resolved_layout = layout
        expected_axis = 0 if resolved_layout == "in_out" else 1
        if shape[expected_axis] != d_in:
            raise ValueError(
                f"weight shape {shape} does not match Gram dimension {d_in} for layout={resolved_layout!r}"
            )

    transpose_io = resolved_layout == "out_in"
    d_out = shape[0] if transpose_io else shape[1]

    lhs = np.zeros((d_in, d_in), dtype=np.float64)
    rhs = np.zeros((d_in, d_out), dtype=np.float64)

    for w_k, g_k, a_k, c_k in zip(w_list, g_list, alphas, c_weights, strict=True):
        g_sym = 0.5 * (g_k + g_k.T)
        g_diag = np.diag(np.diag(g_sym))
        g_tilde = a_k * g_sym + (1.0 - a_k) * g_diag
        w_io = w_k.T if transpose_io else w_k
        lhs += c_k * g_tilde
        rhs += c_k * (g_tilde @ w_io)

    if ridge > 0.0:
        lhs = lhs + ridge * np.eye(d_in, dtype=np.float64)

    try:
        merged_io = np.linalg.solve(lhs, rhs)
    except np.linalg.LinAlgError:
        merged_io, _, _, _ = np.linalg.lstsq(lhs, rhs, rcond=None)

    merged = merged_io.T if transpose_io else merged_io

    if return_torch:
        return torch.as_tensor(merged, dtype=ref_tensor.dtype, device=ref_tensor.device)
    if ref_np_dtype is not None and np.issubdtype(ref_np_dtype, np.floating):
        return merged.astype(ref_np_dtype, copy=False)
    return merged


def regmean_merge_sidecars(
    sidecars: Sequence[Mapping[str, Any]],
    grams: Mapping[str, Sequence[Any]] | None = None,
    alpha: float | Sequence[float] = 0.9,
    ridge: float = 1e-4,
    *,
    domain_weights: Sequence[float] | None = None,
    linear_keys: Sequence[str] = SIDECAR_LINEAR_KEYS,
    calibration_inputs: Mapping[str, Sequence[Any]] | None = None,
    nonlinear_mlp: bool = False,
    strict_grams: bool = False,
) -> dict[str, Any]:
    """Merge K PHOTON sidecar weight dictionaries in closed form via RegMean++.

    Linear sidecar projections (``chunk_down``, ``chunk_up``, ``converter_down``,
    ``converter_up``, ``mtp_down``, ``mtp_up``) are merged with
    :func:`regmean_merge_linear` in PyTorch ``(d_out, d_in)`` layout whenever
    Gram matrices are provided (or derived via RegMean++ merged-prefix
    propagation from ``calibration_inputs``). Non-linear / 1D parameters
    (``chunk_weights``, ``salience``, ``converter_gate``, ``converter_bias``,
    ``embedding_rms``) are combined via domain-weighted averaging.

    Parameters
    ----------
    sidecars:
        Sequence of K sidecar weight dictionaries with matching keys/shapes.
    grams:
        Optional mapping from linear key name (e.g. ``"chunk_down"`` or
        ``"photon.chunk_down"``) to a sequence of K Gram matrices.
    alpha:
        RegMean off-diagonal retention factor in ``[0, 1]`` (scalar or per-domain).
    ridge:
        Tikhonov damping added to summed Gram matrices.
    domain_weights:
        Optional per-domain weights (default uniform).
    linear_keys:
        Base names of 2D linear sidecar layers to merge with RegMean.
    calibration_inputs:
        Optional mapping from bottleneck input keys (``"chunk_down"``,
        ``"converter_down"``, ``"mtp_down"``) to sequences of K activation arrays
        ``X_k``. Enables RegMean++ sequential merged-prefix Gram propagation:
        ``*_down`` is merged first, then each domain's ``X_k`` is projected
        through the *merged* ``*_down`` layer to compute the Gram matrices for
        ``*_up``.
    nonlinear_mlp:
        Whether ``chunk_down -> chunk_up`` and ``converter_down -> converter_up``
        apply SiLU activation between layers (matches ``Hierarchy.nonlinear_mlp``).
        Note: ``mtp_down -> mtp_up`` always uses SiLU in PHOTON.
    strict_grams:
        If True, raise ``KeyError`` when a linear layer lacks Gram matrices.
        If False, fall back to weighted averaging for missing Gram keys.
    """
    if len(sidecars) == 0:
        raise ValueError("sidecars must be a non-empty sequence")

    k = len(sidecars)
    c_weights = _validate_domain_weights(domain_weights, k)
    c_sum = float(sum(c_weights))
    c_norm = [w / c_sum for w in c_weights]

    keys = list(sidecars[0].keys())
    key_set = set(keys)
    for idx, sc in enumerate(sidecars[1:], start=1):
        if set(sc.keys()) != key_set:
            raise ValueError(f"sidecar[{idx}] keys do not match sidecar[0] keys")

    linear_base_set = {_strip_sidecar_key(name) for name in linear_keys}
    base_to_raw = {_strip_sidecar_key(raw): raw for raw in keys}

    # Build normalized lookup for explicit Gram matrices and calibration inputs.
    gram_lookup: dict[str, Sequence[Any]] = {}
    if grams is not None:
        for g_key, g_seq in grams.items():
            gram_lookup[_strip_sidecar_key(g_key)] = g_seq

    calib_lookup: dict[str, Sequence[Any]] = {}
    if calibration_inputs is not None:
        for c_key, c_seq in calibration_inputs.items():
            calib_lookup[_strip_sidecar_key(c_key)] = c_seq

    merged: dict[str, Any] = {}

    def _merge_linear_key(raw_key: str, base_key: str, g_seq: Sequence[Any] | None) -> Any:
        w_seq = [sc[raw_key] for sc in sidecars]
        if g_seq is not None:
            return regmean_merge_linear(
                w_seq,
                g_seq,
                alpha=alpha,
                ridge=ridge,
                domain_weights=c_weights,
                layout="out_in",
            )
        if strict_grams:
            raise KeyError(f"Missing Gram matrices for linear sidecar key {base_key!r}")
        return _weighted_average_tensors(w_seq, c_norm)

    # Phase 1: RegMean++ depth-ordered bottleneck pairs when calibration_inputs are provided.
    handled_bases: set[str] = set()
    for down_base, up_base, always_silu in _SIDECAR_MLP_PAIRS:
        if down_base not in base_to_raw:
            continue
        down_raw = base_to_raw[down_base]
        down_grams = gram_lookup.get(down_base)
        down_inputs = calib_lookup.get(down_base)
        if down_grams is None and down_inputs is not None:
            if len(down_inputs) != k:
                raise ValueError(
                    f"calibration_inputs[{down_base!r}] length ({len(down_inputs)}) != {k}"
                )
            down_grams = [compute_gram_matrix(x) for x in down_inputs]

        if down_base in linear_base_set:
            merged[down_raw] = _merge_linear_key(down_raw, down_base, down_grams)
            handled_bases.add(down_base)

        if up_base in base_to_raw and up_base in linear_base_set:
            up_raw = base_to_raw[up_base]
            up_grams = gram_lookup.get(up_base)
            if up_grams is None and down_inputs is not None:
                # RegMean++ merged-prefix Gram propagation through merged *_down layer.
                w_down_merged = _to_numpy(merged[down_raw], dtype=np.float64)
                use_silu = always_silu or nonlinear_mlp
                propagated_grams = []
                for x_k in down_inputs:
                    x_arr = _to_numpy(x_k, dtype=np.float64)
                    if x_arr.ndim == 1:
                        x_arr = x_arr[None, :]
                    else:
                        x_arr = x_arr.reshape(-1, x_arr.shape[-1])
                    h_k = x_arr @ w_down_merged.T
                    if use_silu:
                        h_k = _silu_np(h_k)
                    propagated_grams.append(compute_gram_matrix(h_k))
                up_grams = propagated_grams
            elif up_grams is None and up_base in calib_lookup:
                up_grams = [compute_gram_matrix(x) for x in calib_lookup[up_base]]
            merged[up_raw] = _merge_linear_key(up_raw, up_base, up_grams)
            handled_bases.add(up_base)

    # Phase 2: Remaining keys (any extra linear keys or non-linear parameters).
    for raw_key in keys:
        base_key = _strip_sidecar_key(raw_key)
        if base_key in handled_bases:
            continue
        vals = [sc[raw_key] for sc in sidecars]
        if base_key in linear_base_set and _to_numpy(vals[0]).ndim == 2:
            g_seq = gram_lookup.get(base_key)
            if g_seq is None and base_key in calib_lookup:
                g_seq = [compute_gram_matrix(x) for x in calib_lookup[base_key]]
            merged[raw_key] = _merge_linear_key(raw_key, base_key, g_seq)
        else:
            avg = _weighted_average_tensors(vals, c_norm)
            if base_key == "chunk_weights":
                avg = _maybe_renormalize_simplex(avg, vals)
            merged[raw_key] = avg

    return merged


def _weighted_average_tensors(values: Sequence[Any], norm_weights: Sequence[float]) -> Any:
    return_torch = _is_torch_tensor(values[0])
    ref_tensor = values[0] if return_torch else None
    ref_np_dtype = None if return_torch else np.asarray(values[0]).dtype

    acc = np.zeros_like(_to_numpy(values[0], dtype=np.float64), dtype=np.float64)
    for val, w in zip(values, norm_weights, strict=True):
        acc += w * _to_numpy(val, dtype=np.float64)

    if return_torch:
        return torch.as_tensor(acc, dtype=ref_tensor.dtype, device=ref_tensor.device)
    if ref_np_dtype is not None and np.issubdtype(ref_np_dtype, np.floating):
        return acc.astype(ref_np_dtype, copy=False)
    return acc


def _maybe_renormalize_simplex(avg: Any, originals: Sequence[Any]) -> Any:
    """Re-normalize probability simplex weights (e.g., softmaxed chunk_weights)."""
    is_simplex = True
    for orig in originals:
        arr = _to_numpy(orig, dtype=np.float64)
        if arr.ndim != 1 or np.any(arr < -1e-6) or not np.isclose(arr.sum(), 1.0, atol=1e-3):
            is_simplex = False
            break
    if not is_simplex:
        return avg
    arr = np.clip(_to_numpy(avg, dtype=np.float64), 0.0, None)
    total = float(arr.sum())
    if total <= 0.0:
        return avg
    arr = arr / total
    if _is_torch_tensor(avg):
        return torch.as_tensor(arr, dtype=avg.dtype, device=avg.device)
    return arr.astype(avg.dtype, copy=False)


# ---------------------------------------------------------------------------
# Log-Domain Stabilized Sinkhorn-Knopp Optimal Transport
# ---------------------------------------------------------------------------


def _logsumexp_np(x: np.ndarray, axis: int) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    m_safe = np.where(np.isfinite(m), m, 0.0)
    out = m_safe + np.log(np.sum(np.exp(x - m_safe), axis=axis, keepdims=True))
    return np.squeeze(out, axis=axis)


def _prepare_marginal_np(marginal: Any | None, length: int, batch_shape: tuple[int, ...]) -> np.ndarray:
    if marginal is None:
        return np.full(batch_shape + (length,), 1.0 / float(length), dtype=np.float64)
    arr = _to_numpy(marginal, dtype=np.float64)
    if arr.shape[-1] != length:
        raise ValueError(f"marginal last dim ({arr.shape[-1]}) must match {length}")
    if np.any(arr < 0.0) or not np.all(np.isfinite(arr)):
        raise ValueError("marginal weights must be finite and non-negative")
    sums = arr.sum(axis=-1, keepdims=True)
    if np.any(sums <= 0.0):
        raise ValueError("marginal weights must have strictly positive sum")
    arr = arr / sums
    return np.broadcast_to(arr, batch_shape + (length,)).copy()


def _log_sinkhorn_np(
    cost: np.ndarray,
    eps: float,
    max_iters: int,
    tol: float,
    a: Any | None,
    b: Any | None,
    return_log: bool,
) -> np.ndarray:
    c = np.asarray(cost, dtype=np.float64)
    if c.ndim not in (2, 3):
        raise ValueError(f"cost must be 2D (S, L) or 3D (B, S, L), got shape {c.shape}")
    if not np.all(np.isfinite(c)):
        raise ValueError("cost matrix must contain only finite values")

    batch_shape = c.shape[:-2]
    s_len, l_len = c.shape[-2], c.shape[-1]
    if s_len == 0 or l_len == 0:
        raise ValueError("cost matrix dimensions S and L must be non-zero")

    a_vec = _prepare_marginal_np(a, s_len, batch_shape)
    b_vec = _prepare_marginal_np(b, l_len, batch_shape)

    with np.errstate(divide="ignore"):
        log_a = np.where(a_vec > 0.0, np.log(a_vec), -np.inf)
        log_b = np.where(b_vec > 0.0, np.log(b_vec), -np.inf)

    # Scaled negative cost M = -C / eps. Shift by per-matrix min cost for extra precision.
    c_min = np.min(c, axis=(-2, -1), keepdims=True)
    m_mat = -(c - c_min) / float(eps)

    u = np.zeros(batch_shape + (s_len,), dtype=np.float64)
    v = np.zeros(batch_shape + (l_len,), dtype=np.float64)

    for it in range(max_iters):
        u = log_a - _logsumexp_np(m_mat + v[..., None, :], axis=-1)
        u = np.where(np.isfinite(log_a), u, -np.inf)
        v = log_b - _logsumexp_np(m_mat + u[..., :, None], axis=-2)
        v = np.where(np.isfinite(log_b), v, -np.inf)

        if tol > 0.0 and ((it + 1) % 2 == 0 or it + 1 == max_iters):
            log_p = m_mat + u[..., :, None] + v[..., None, :]
            p = np.exp(log_p)
            row_err = float(np.max(np.abs(p.sum(axis=-1) - a_vec)))
            col_err = float(np.max(np.abs(p.sum(axis=-2) - b_vec)))
            if max(row_err, col_err) < tol:
                return log_p if return_log else p

    log_p = m_mat + u[..., :, None] + v[..., None, :]
    return log_p if return_log else np.exp(log_p)


def _log_sinkhorn_torch(
    cost: "torch.Tensor",
    eps: float,
    max_iters: int,
    tol: float,
    a: Any | None,
    b: Any | None,
    return_log: bool,
) -> "torch.Tensor":
    orig_dtype = cost.dtype
    c = cost.to(dtype=torch.float64 if orig_dtype == torch.float64 else torch.float32)
    if c.ndim not in (2, 3):
        raise ValueError(f"cost must be 2D (S, L) or 3D (B, S, L), got shape {tuple(c.shape)}")

    batch_shape = tuple(c.shape[:-2])
    s_len, l_len = c.shape[-2], c.shape[-1]

    if a is None:
        a_vec = torch.full(batch_shape + (s_len,), 1.0 / float(s_len), dtype=c.dtype, device=c.device)
    else:
        a_vec = torch.as_tensor(a, dtype=c.dtype, device=c.device)
        a_vec = (a_vec / a_vec.sum(dim=-1, keepdim=True)).expand(batch_shape + (s_len,))

    if b is None:
        b_vec = torch.full(batch_shape + (l_len,), 1.0 / float(l_len), dtype=c.dtype, device=c.device)
    else:
        b_vec = torch.as_tensor(b, dtype=c.dtype, device=c.device)
        b_vec = (b_vec / b_vec.sum(dim=-1, keepdim=True)).expand(batch_shape + (l_len,))

    log_a = torch.log(a_vec.clamp_min(1e-30))
    log_b = torch.log(b_vec.clamp_min(1e-30))

    c_min = c.amin(dim=(-2, -1), keepdim=True)
    m_mat = -(c - c_min) / float(eps)

    u = torch.zeros(batch_shape + (s_len,), dtype=c.dtype, device=c.device)
    v = torch.zeros(batch_shape + (l_len,), dtype=c.dtype, device=c.device)

    for it in range(max_iters):
        u = log_a - torch.logsumexp(m_mat + v.unsqueeze(-2), dim=-1)
        v = log_b - torch.logsumexp(m_mat + u.unsqueeze(-1), dim=-2)
        if tol > 0.0 and ((it + 1) % 2 == 0 or it + 1 == max_iters):
            with torch.no_grad():
                p_check = torch.exp(m_mat + u.unsqueeze(-1) + v.unsqueeze(-2))
                row_err = (p_check.sum(dim=-1) - a_vec).abs().max().item()
                col_err = (p_check.sum(dim=-2) - b_vec).abs().max().item()
            if max(row_err, col_err) < tol:
                break

    log_p = m_mat + u.unsqueeze(-1) + v.unsqueeze(-2)
    out = log_p if return_log else torch.exp(log_p)
    return out.to(dtype=orig_dtype)


def log_sinkhorn_ot_plan(
    cost: Any,
    eps: float = 0.05,
    max_iters: int = 50,
    tol: float = 1e-6,
    *,
    a: Any | None = None,
    b: Any | None = None,
    return_log: bool = False,
) -> Any:
    """Solve entropic Optimal Transport in log-domain Sinkhorn-Knopp iterations.

    Finds the unique doubly-stochastic transport plan ``P*`` minimizing
    ``<P, cost> - eps * H(P)`` subject to ``P @ 1 = a`` and ``P^T @ 1 = b``
    (uniform marginals by default) in ``O(S * L)`` operations per iteration
    with zero exponential overflow or underflow.

    Parameters
    ----------
    cost:
        Cost matrix of shape ``(S, L)`` or batched ``(B, S, L)`` (NumPy array
        or PyTorch tensor).
    eps:
        Entropic regularization strength ``> 0``.
    max_iters:
        Maximum Sinkhorn-Knopp dual updates.
    tol:
        Stopping tolerance on max marginal violation
        ``max(||P 1 - a||_inf, ||P^T 1 - b||_inf)``.
    a, b:
        Optional source (length ``S``) and target (length ``L``) probability
        marginals. Default to uniform ``1/S`` and ``1/L``.
    return_log:
        If True, return ``log(P*)`` instead of ``P*``.
    """
    if not np.isfinite(eps) or eps <= 0.0:
        raise ValueError(f"eps must be finite and > 0, got {eps}")
    if max_iters < 1:
        raise ValueError(f"max_iters must be >= 1, got {max_iters}")
    if not np.isfinite(tol) or tol < 0.0:
        raise ValueError(f"tol must be finite and >= 0, got {tol}")

    if _is_torch_tensor(cost):
        return _log_sinkhorn_torch(cost, eps=eps, max_iters=max_iters, tol=tol, a=a, b=b, return_log=return_log)
    return _log_sinkhorn_np(np.asarray(cost), eps=eps, max_iters=max_iters, tol=tol, a=a, b=b, return_log=return_log)


def _pairwise_cost_np(student: np.ndarray, teacher: np.ndarray, metric: str) -> np.ndarray:
    s = np.asarray(student, dtype=np.float64)
    t = np.asarray(teacher, dtype=np.float64)
    if s.ndim not in (2, 3) or s.ndim != t.ndim:
        raise ValueError(
            f"student_slots {s.shape} and teacher_states {t.shape} must both be 2D or 3D"
        )
    if s.shape[-1] != t.shape[-1]:
        raise ValueError(
            f"hidden dimension mismatch: student ({s.shape[-1]}) != teacher ({t.shape[-1]})"
        )
    if s.ndim == 3 and s.shape[0] != t.shape[0]:
        raise ValueError(
            f"batch dimension mismatch: student ({s.shape[0]}) != teacher ({t.shape[0]})"
        )

    if metric == "cosine":
        s_norm = np.maximum(np.linalg.norm(s, axis=-1, keepdims=True), 1e-8)
        t_norm = np.maximum(np.linalg.norm(t, axis=-1, keepdims=True), 1e-8)
        sim = np.matmul(s / s_norm, np.swapaxes(t / t_norm, -1, -2))
        return np.clip(1.0 - sim, 0.0, 2.0)

    if metric in ("sqeuclidean", "euclidean"):
        d = float(s.shape[-1])
        s_sq = np.sum(s * s, axis=-1, keepdims=True)
        t_sq = np.sum(t * t, axis=-1, keepdims=True)
        sq = np.maximum(s_sq + np.swapaxes(t_sq, -1, -2) - 2.0 * np.matmul(s, np.swapaxes(t, -1, -2)), 0.0)
        mean_sq = sq / d
        if metric == "sqeuclidean":
            return mean_sq
        return np.sqrt(mean_sq + 1e-12)

    raise ValueError(f"unsupported metric {metric!r}; choose 'cosine', 'sqeuclidean', or 'euclidean'")


def _pairwise_cost_torch(
    student: "torch.Tensor", teacher: "torch.Tensor", metric: str
) -> "torch.Tensor":
    s = student.float()
    t = teacher.float()
    if s.ndim not in (2, 3) or s.ndim != t.ndim:
        raise ValueError(
            f"student_slots {tuple(s.shape)} and teacher_states {tuple(t.shape)} must both be 2D or 3D"
        )
    if s.shape[-1] != t.shape[-1]:
        raise ValueError(
            f"hidden dimension mismatch: student ({s.shape[-1]}) != teacher ({t.shape[-1]})"
        )

    if metric == "cosine":
        s_unit = s / s.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        t_unit = t / t.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        sim = torch.matmul(s_unit, t_unit.transpose(-1, -2))
        return (1.0 - sim).clamp(0.0, 2.0)

    if metric in ("sqeuclidean", "euclidean"):
        d = float(s.shape[-1])
        s_sq = (s * s).sum(dim=-1, keepdim=True)
        t_sq = (t * t).sum(dim=-1, keepdim=True)
        sq = (s_sq + t_sq.transpose(-1, -2) - 2.0 * torch.matmul(s, t.transpose(-1, -2))).clamp_min(0.0)
        mean_sq = sq / d
        if metric == "sqeuclidean":
            return mean_sq
        return torch.sqrt(mean_sq + 1e-12)

    raise ValueError(f"unsupported metric {metric!r}; choose 'cosine', 'sqeuclidean', or 'euclidean'")


def sinkhorn_feature_alignment_loss(
    student_slots: Any,
    teacher_states: Any,
    eps: float = 0.05,
    max_iters: int = 50,
    tol: float = 1e-6,
    *,
    metric: str = "cosine",
    a: Any | None = None,
    b: Any | None = None,
    detach_plan: bool = True,
    return_plan: bool = False,
) -> Any:
    """Entropic Optimal-Transport feature alignment loss between S slots and L tokens.

    Aligns compressed student coarse slots ``M in R^{S x d}`` to variable-length
    teacher hidden states ``H in R^{L x d}`` without rigid chunk boundaries via
    log-domain Sinkhorn-Knopp optimal transport:

        L_OT(M, H) = <P*, C(M, H)>

    Parameters
    ----------
    student_slots:
        Student hidden states of shape ``(S, d)`` or ``(B, S, d)`` (NumPy or PyTorch).
    teacher_states:
        Teacher hidden states of shape ``(L, d)`` or ``(B, L, d)`` (NumPy or PyTorch).
    eps:
        Entropic regularization parameter for Sinkhorn-Knopp.
    max_iters:
        Maximum Sinkhorn iterations.
    tol:
        Marginal convergence tolerance.
    metric:
        Ground cost metric: ``"cosine"`` (default, bounded in ``[0, 2]``),
        ``"sqeuclidean"`` (per-dim mean squared error), or ``"euclidean"`` (RMS).
    a, b:
        Optional source and target probability marginals.
    detach_plan:
        For PyTorch autograd, detach ``P*`` (envelope / Danskin theorem) before
        computing ``<P*, C>`` to avoid backpropagating through Sinkhorn loops.
    return_plan:
        If True, return ``(loss, plan)``.
    """
    if _is_torch_tensor(student_slots) or _is_torch_tensor(teacher_states):
        s_t = student_slots if _is_torch_tensor(student_slots) else torch.as_tensor(student_slots)
        t_t = teacher_states if _is_torch_tensor(teacher_states) else torch.as_tensor(
            teacher_states, device=s_t.device, dtype=s_t.dtype
        )
        cost = _pairwise_cost_torch(s_t, t_t, metric=metric)
        if detach_plan:
            with torch.no_grad():
                plan = _log_sinkhorn_torch(
                    cost.detach(), eps=eps, max_iters=max_iters, tol=tol, a=a, b=b, return_log=False
                )
        else:
            plan = _log_sinkhorn_torch(
                cost, eps=eps, max_iters=max_iters, tol=tol, a=a, b=b, return_log=False
            )
        loss = (plan * cost).sum(dim=(-2, -1)).mean()
        return (loss, plan) if return_plan else loss

    cost_np = _pairwise_cost_np(np.asarray(student_slots), np.asarray(teacher_states), metric=metric)
    plan_np = _log_sinkhorn_np(cost_np, eps=eps, max_iters=max_iters, tol=tol, a=a, b=b, return_log=False)
    loss_val = float(np.mean(np.sum(plan_np * cost_np, axis=(-2, -1))))
    return (loss_val, plan_np) if return_plan else loss_val


__all__ = [
    "SIDECAR_LINEAR_KEYS",
    "compute_gram_matrix",
    "regmean_merge_linear",
    "regmean_merge_sidecars",
    "log_sinkhorn_ot_plan",
    "sinkhorn_feature_alignment_loss",
]
