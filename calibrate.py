"""Fit only the PHOTON sidecar on labelled text with a frozen GGUF backbone."""
import hashlib
import math
import numpy as np

try:
    import torch
    from torch import nn
    from torch.nn import functional as F
except ImportError:  # pragma: no cover
    torch = None
    nn = None
    F = None

try:
    from transformers import AutoModelForCausalLM
except ImportError:  # pragma: no cover
    AutoModelForCausalLM = None

try:
    from calibration_data import TorchBackendUnavailable, examples, tokenize, write_sidecar
except ImportError:  # pragma: no cover
    class TorchBackendUnavailable(ValueError):
        pass
    examples = tokenize = write_sidecar = None

from photon_adapter.losses import (
    WelfordChunkSplitter,
    rd_adaptive_chunks_dp,
    renyi2_kv_waterfill,
)


def _is_torch_tensor(x) -> bool:
    return torch is not None and isinstance(x, torch.Tensor)


def _dct2_ortho_matrix(m: int, dtype=np.float64) -> np.ndarray:
    """Exact m x m orthogonal DCT-II matrix Q_m (Q_m @ Q_m.T = I_m)."""
    r = np.arange(m, dtype=np.float64)[:, None]
    c = np.arange(m, dtype=np.float64)[None, :]
    q = np.cos(math.pi * (2.0 * c + 1.0) * r / (2.0 * m))
    scale = np.full((m, 1), math.sqrt(2.0 / m), dtype=np.float64)
    scale[0, 0] = math.sqrt(1.0 / m)
    return (q * scale).astype(dtype, copy=False)


def _factor_kht_dim(d: int) -> tuple[int, int]:
    """Factor d = m * 2^k with m odd and 2^k maximal power of two dividing d."""
    if d <= 0:
        raise ValueError(f"KHT dimension must be positive; got {d}")
    n2 = d & -d
    m = d // n2
    return m, n2


def _fwht_last_axis_np(x: np.ndarray) -> np.ndarray:
    """Normalized Fast Walsh-Hadamard Transform along the last axis (power-of-two length)."""
    n2 = x.shape[-1]
    out = x.copy()
    h = 1
    while h < n2:
        reshaped = out.reshape(*out.shape[:-1], n2 // (2 * h), 2, h)
        a = reshaped[..., 0, :].copy()
        b = reshaped[..., 1, :]
        reshaped[..., 0, :] = a + b
        reshaped[..., 1, :] = a - b
        h <<= 1
    if n2 > 1:
        out *= 1.0 / math.sqrt(n2)
    return out


def _fwht_last_axis_torch(x: "torch.Tensor") -> "torch.Tensor":
    n2 = x.shape[-1]
    out = x
    h = 1
    while h < n2:
        reshaped = out.reshape(*out.shape[:-1], n2 // (2 * h), 2, h)
        a = reshaped[..., 0, :]
        b = reshaped[..., 1, :]
        out = torch.stack((a + b, a - b), dim=-2).reshape(out.shape)
        h <<= 1
    if n2 > 1:
        out = out * (1.0 / math.sqrt(n2))
    return out


def kht_forward(x):
    """Exact orthogonal Kronecker-Hadamard Transform (Q_m kron H_{2^k}) along the last axis."""
    d = x.shape[-1]
    m, n2 = _factor_kht_dim(d)
    if _is_torch_tensor(x):
        orig_shape = x.shape
        mat = x.reshape(*orig_shape[:-1], m, n2)
        mat = _fwht_last_axis_torch(mat)
        if m > 1:
            q = torch.from_numpy(_dct2_ortho_matrix(m, dtype=np.float32)).to(
                device=x.device, dtype=x.dtype,
            )
            mat = torch.einsum("rs,...sc->...rc", q, mat)
        return mat.reshape(orig_shape)
    arr = np.asarray(x)
    orig_shape = arr.shape
    mat = arr.reshape(*orig_shape[:-1], m, n2).astype(np.float64 if arr.dtype == np.float64 else np.float32, copy=False)
    mat = _fwht_last_axis_np(mat)
    if m > 1:
        q = _dct2_ortho_matrix(m, dtype=mat.dtype)
        mat = np.einsum("rs,...sc->...rc", q, mat)
    return mat.reshape(orig_shape).astype(arr.dtype, copy=False)


def kht_inverse(x):
    """Exact inverse Kronecker-Hadamard Transform (Q_m^T kron H_{2^k}) along the last axis."""
    d = x.shape[-1]
    m, n2 = _factor_kht_dim(d)
    if _is_torch_tensor(x):
        orig_shape = x.shape
        mat = x.reshape(*orig_shape[:-1], m, n2)
        if m > 1:
            q = torch.from_numpy(_dct2_ortho_matrix(m, dtype=np.float32)).to(
                device=x.device, dtype=x.dtype,
            )
            mat = torch.einsum("rs,...rc->...sc", q, mat)
        mat = _fwht_last_axis_torch(mat)
        return mat.reshape(orig_shape)
    arr = np.asarray(x)
    orig_shape = arr.shape
    mat = arr.reshape(*orig_shape[:-1], m, n2).astype(np.float64 if arr.dtype == np.float64 else np.float32, copy=False)
    if m > 1:
        q = _dct2_ortho_matrix(m, dtype=mat.dtype)
        mat = np.einsum("rs,...rc->...sc", q, mat)
    mat = _fwht_last_axis_np(mat)
    return mat.reshape(orig_shape).astype(arr.dtype, copy=False)


def woodbury_rrr(X, R, rank: int, lam: float = 1e-3):
    """Closed-form Ridge Reduced-Rank Regression via N x N Woodbury Gram matrix K = X X^T.

    Solves:
        min_{rank(B) <= rank} ||R - X B||_F^2 + lam * ||B||_F^2
    in O(N^2 (p + q) + N^3) instead of O(p^3), where X is (N, p) and R is (N, q).

    Returns ``(down, up)`` with shapes ``(rank, p)`` and ``(q, rank)`` such that
    ``B = down.T @ up.T`` (matching ``nn.Linear(p, rank)`` followed by ``nn.Linear(rank, q)``).
    """
    is_torch = _is_torch_tensor(X) or _is_torch_tensor(R)
    if is_torch:
        device = X.device if _is_torch_tensor(X) else R.device
        dtype = X.dtype if _is_torch_tensor(X) else R.dtype
        x_np = X.detach().cpu().to(torch.float64).numpy()
        r_np = R.detach().cpu().to(torch.float64).numpy()
    else:
        x_np = np.asarray(X, dtype=np.float64)
        r_np = np.asarray(R, dtype=np.float64)
        dtype = np.asarray(X).dtype

    if x_np.ndim != 2 or r_np.ndim != 2 or x_np.shape[0] != r_np.shape[0]:
        raise ValueError(f"incompatible shapes X={x_np.shape}, R={r_np.shape}")
    n_samples, p_dim = x_np.shape
    q_dim = r_np.shape[1]
    if rank < 1:
        raise ValueError(f"rank must be >= 1; got {rank}")
    if lam <= 0.0 or not math.isfinite(lam):
        raise ValueError(f"lam must be strictly positive and finite; got {lam}")

    # N x N Gram matrix K = X X^T = U_K diag(s) U_K^T
    gram = x_np @ x_np.T
    gram = 0.5 * (gram + gram.T)
    eigvals, eigvecs = np.linalg.eigh(gram)
    s = np.maximum(eigvals, 0.0)

    ut_r = eigvecs.T @ r_np  # (N, q)
    inv_s_lam = 1.0 / (s + lam)
    c_mat = eigvecs @ (inv_s_lam[:, None] * ut_r)  # (K + lam I)^(-1) R, (N, q)

    # W^T W = R^T K (K + lam I)^(-1) R = Y_hat_aug^T Y_hat_aug
    w_scale = np.sqrt(s * inv_s_lam)
    w_mat = w_scale[:, None] * ut_r  # (N, q)
    _, _, vt = np.linalg.svd(w_mat, full_matrices=False)

    eff_rank = min(rank, vt.shape[0], p_dim, q_dim, n_samples)
    v_r = vt[:eff_rank].T  # (q, eff_rank)
    a_mat = c_mat @ v_r  # (N, eff_rank)
    down_eff = a_mat.T @ x_np  # (eff_rank, p)

    down = np.zeros((rank, p_dim), dtype=np.float64)
    up = np.zeros((q_dim, rank), dtype=np.float64)
    down[:eff_rank] = down_eff
    up[:, :eff_rank] = v_r

    if is_torch:
        return (
            torch.from_numpy(down).to(device=device, dtype=dtype),
            torch.from_numpy(up).to(device=device, dtype=dtype),
        )
    out_dtype = np.float64 if dtype == np.float64 else np.float32
    return down.astype(out_dtype, copy=False), up.astype(out_dtype, copy=False)


def alternating_diagonal_rrr(H, T, rank: int, lam_g: float = 1e-3, lam_r: float = 1e-3,
                             iters: int = 3):
    """Closed-form alternating solver for condition()'s (gate, bias, down, up).

    Minimizes:
        sum_{n,p,j} (T_{n,p,j} - g_{p,j} H_{n,j} - b_{p,j} - (H down^T up^T)_{n,p,j})^2
        + lam_g * (||g - 1||_F^2 + ||b||_F^2) + lam_r * ||down^T up^T||_F^2

    Accepts H of shape (N, d) and T of shape (N, P, d) or (N, P * d).
    Returns ``(converter_gate, converter_bias, converter_down, converter_up)`` with shapes
    ``(P, d)``, ``(P, d)``, ``(rank, d)``, ``(P * d, rank)``.
    """
    is_torch = _is_torch_tensor(H) or _is_torch_tensor(T)
    if is_torch:
        device = H.device if _is_torch_tensor(H) else T.device
        dtype = H.dtype if _is_torch_tensor(H) else T.dtype
        h_np = H.detach().cpu().to(torch.float64).numpy()
        t_np = T.detach().cpu().to(torch.float64).numpy()
    else:
        h_np = np.asarray(H, dtype=np.float64)
        t_np = np.asarray(T, dtype=np.float64)
        dtype = np.asarray(H).dtype

    if h_np.ndim != 2:
        raise ValueError(f"H must be 2D (N, d); got shape {h_np.shape}")
    n_samples, width = h_np.shape
    if t_np.ndim == 3:
        if t_np.shape[0] != n_samples or t_np.shape[2] != width:
            raise ValueError(f"incompatible T shape {t_np.shape} for H shape {h_np.shape}")
        prefix = t_np.shape[1]
    elif t_np.ndim == 2:
        if t_np.shape[0] != n_samples or t_np.shape[1] % width != 0:
            raise ValueError(f"incompatible T shape {t_np.shape} for H shape {h_np.shape}")
        prefix = t_np.shape[1] // width
        t_np = t_np.reshape(n_samples, prefix, width)
    else:
        raise ValueError(f"T must be 2D or 3D; got shape {t_np.shape}")
    if iters < 1:
        raise ValueError(f"iters must be >= 1; got {iters}")
    if lam_g <= 0.0 or lam_r <= 0.0:
        raise ValueError("lam_g and lam_r must be strictly positive")

    # Precompute per-coordinate 2x2 normal-equation statistics for (gate, bias).
    s_hh = np.sum(h_np * h_np, axis=0) + lam_g  # (d,)
    s_h = np.sum(h_np, axis=0)  # (d,)
    s_11 = float(n_samples) + lam_g
    det = s_hh * s_11 - s_h * s_h  # (d,), strictly > 0 since lam_g > 0

    gate = np.ones((prefix, width), dtype=np.float64)
    bias = np.zeros((prefix, width), dtype=np.float64)
    down = np.zeros((rank, width), dtype=np.float64)
    up = np.zeros((prefix * width, rank), dtype=np.float64)
    lowrank_pred = np.zeros((n_samples, prefix, width), dtype=np.float64)

    for _ in range(iters):
        # Step A: Exact closed-form per-coordinate affine update holding low-rank fixed.
        y_res = t_np - lowrank_pred  # (N, P, d)
        r_h = np.einsum("nd,npd->pd", h_np, y_res) + lam_g  # (P, d)
        r_1 = np.sum(y_res, axis=0)  # (P, d)
        gate = (s_11 * r_h - s_h[None, :] * r_1) / det[None, :]
        bias = (s_hh[None, :] * r_1 - s_h[None, :] * r_h) / det[None, :]

        # Step B: Exact closed-form Woodbury RRR update holding (gate, bias) fixed.
        residual = (t_np - h_np[:, None, :] * gate[None, :, :] - bias[None, :, :]).reshape(
            n_samples, prefix * width,
        )
        down, up = woodbury_rrr(h_np, residual, rank=rank, lam=lam_r)
        lowrank_pred = ((h_np @ down.T) @ up.T).reshape(n_samples, prefix, width)

    if is_torch:
        return (
            torch.from_numpy(gate).to(device=device, dtype=dtype),
            torch.from_numpy(bias).to(device=device, dtype=dtype),
            torch.from_numpy(down).to(device=device, dtype=dtype),
            torch.from_numpy(up).to(device=device, dtype=dtype),
        )
    out_dtype = np.float64 if dtype == np.float64 else np.float32
    return (
        gate.astype(out_dtype, copy=False),
        bias.astype(out_dtype, copy=False),
        down.astype(out_dtype, copy=False),
        up.astype(out_dtype, copy=False),
    )


_ModuleBase = nn.Module if nn is not None else object


class Hierarchy(_ModuleBase):
    def __init__(self, width, chunk, prefix, rank, scale, mtp_steps=0, mtp_rank=None,
                 salience_heads=1, nonlinear_mlp=False, kht_conditioning=False):
        if nn is None:
            raise ImportError("Hierarchy requires torch")
        super().__init__()
        if not (1 <= salience_heads <= 8 and width % salience_heads == 0):
            raise ValueError("invalid salience_heads")
        self.width, self.chunk, self.prefix = width, chunk, prefix
        self.salience_heads = salience_heads
        self.nonlinear_mlp = nonlinear_mlp
        self.kht_conditioning = bool(kht_conditioning)
        self.mtp_steps = mtp_steps
        self.mtp_rank = mtp_rank or rank
        self.register_buffer("scale", torch.tensor(scale))
        self.chunk_weights = nn.Parameter(torch.linspace(-.5, .5, chunk))
        sal_shape = (width,) if salience_heads == 1 else (salience_heads, width)
        self.salience = nn.Parameter(torch.zeros(sal_shape))
        self.chunk_down = nn.Linear(4 * width, rank, bias=False)
        self.chunk_up = nn.Linear(rank, width, bias=False)
        self.converter_down = nn.Linear(width, rank, bias=False)
        self.converter_up = nn.Linear(rank, prefix * width, bias=False)
        self.converter_gate = nn.Parameter(torch.ones(prefix, width))
        self.converter_bias = nn.Parameter(torch.zeros(prefix, width))
        nn.init.zeros_(self.chunk_up.weight)
        nn.init.zeros_(self.converter_up.weight)
        if self.kht_conditioning:
            self.kht_d1 = nn.Parameter(torch.ones(prefix, width))
            self.kht_d2 = nn.Parameter(torch.zeros(prefix, width))
        if mtp_steps > 0:
            self.mtp_down = nn.Linear(2 * width, self.mtp_rank, bias=False)
            self.mtp_up = nn.Linear(self.mtp_rank, mtp_steps * width, bias=False)
            nn.init.normal_(self.mtp_up.weight, mean=0.0, std=0.02 / (self.mtp_rank ** 0.5))

    @staticmethod
    def unit(x):
        x = x.float()
        return x * x.square().mean(-1, keepdim=True).clamp_min(1e-12).rsqrt()

    def summarize(self, chunks, partial):
        chunks = chunks.float()
        if self.salience_heads == 1:
            logits = self.chunk_weights + chunks @ self.salience / (self.scale * self.width ** .5)
            if partial:
                logits = logits.clone()
                logits[0, :self.chunk - partial] = -torch.inf
            mean = (logits.softmax(-1).unsqueeze(-1) * chunks).sum(-2)
        else:
            # Multi-head split-pooling: each head scores tokens and pools its own embedding slice.
            h = self.salience_heads
            slice_w = self.width // h
            scores = torch.einsum("ncd,hd->nhc", chunks, self.salience) / (self.scale * self.width ** .5)
            logits = self.chunk_weights[None, None, :] + scores
            if partial:
                logits = logits.clone()
                logits[0, :, :self.chunk - partial] = -torch.inf
            weights = logits.softmax(-1)
            sliced = chunks.reshape(chunks.shape[0], self.chunk, h, slice_w)
            mean = torch.einsum("nhc,nchs->nhs", weights, sliced).reshape(chunks.shape[0], self.width)
        pooled = chunks.reshape(-1, 4, self.chunk // 4, self.width).mean(-2).flatten(-2)
        hidden = self.chunk_down(pooled)
        if self.nonlinear_mlp:
            hidden = F.silu(hidden)
        return self.scale * self.unit(mean + self.chunk_up(hidden))

    def condition(self, parent):
        parent = self.unit(parent)
        if self.kht_conditioning:
            transformed = kht_forward(parent.unsqueeze(0) * self.kht_d1)
            if self.nonlinear_mlp:
                transformed = F.silu(transformed)
            correction = kht_inverse(transformed * self.kht_d2)
        else:
            hidden = self.converter_down(parent)
            if self.nonlinear_mlp:
                hidden = F.silu(hidden)
            correction = self.converter_up(hidden).reshape(self.prefix, self.width)
        return self.scale * (parent.unsqueeze(0) * self.converter_gate + correction + self.converter_bias)

    def predict_mtp(self, hidden, token_emb):
        h = hidden.float()
        e = token_emb.float()
        h_rms = h.square().mean(-1, keepdim=True).clamp_min(1e-12).sqrt()
        z = torch.cat((h / h_rms, self.unit(e)), dim=-1)
        out = self.mtp_up(F.silu(self.mtp_down(z)))
        return h_rms.unsqueeze(-2) * out.reshape(*h.shape[:-1], self.mtp_steps, self.width)


def rrr_warmstart_hierarchy(model, hierarchy, rows, tail, device,
                            lam: float = 1e-2, iters: int = 3):
    """Closed-form Ridge-Woodbury RRR warm-start for chunk_down/up and converter_*."""
    chunk = hierarchy.chunk
    prefix = hierarchy.prefix
    width = hierarchy.width
    rank = hierarchy.chunk_down.out_features
    pooled_list, target_sum_list = [], []
    parent_list, target_pref_list = [], []
    with torch.no_grad():
        for row in rows:
            ids = torch.tensor(row["ids"], device=device)
            embeddings = model.get_input_embeddings()(ids)
            offset = row["prompt_tokens"]
            initial_tail = tail if tail else offset % chunk
            archived = offset - initial_tail
            partial = archived % chunk
            archive = embeddings[:archived]
            if partial:
                archive = F.pad(archive, (0, 0, chunk - partial, 0))
            chunks = archive.reshape(-1, chunk, width).float()
            pooled = chunks.reshape(-1, 4, chunk // 4, width).mean(-2).flatten(-2)
            mean = chunks.mean(-2)
            # Use last hidden states of the frozen backbone over the archive as summary targets.
            teacher_h = model.base_model(inputs_embeds=embeddings[:archived][None], use_cache=False).last_hidden_state[0].float()
            if partial:
                teacher_h = F.pad(teacher_h, (0, 0, chunk - partial, 0))
            chunk_targets = teacher_h.reshape(-1, chunk, width).mean(-2)
            chunk_targets = hierarchy.scale * hierarchy.unit(chunk_targets)
            pooled_list.append(pooled)
            target_sum_list.append(chunk_targets - mean)

            summary = hierarchy.summarize(chunks, partial).to(embeddings.dtype)
            parent = model.base_model(inputs_embeds=summary[None], use_cache=False).last_hidden_state[0, -1]
            parent_unit = hierarchy.unit(parent)
            # Align prefix targets to the last `prefix` archived embeddings (scaled by 1/scale).
            tail_anchor = embeddings[max(0, archived - prefix):archived].float()
            if tail_anchor.shape[0] < prefix:
                tail_anchor = F.pad(tail_anchor, (0, 0, prefix - tail_anchor.shape[0], 0))
            parent_list.append(parent_unit)
            target_pref_list.append(tail_anchor / hierarchy.scale.clamp_min(1e-6))

    if pooled_list:
        x_chunk = torch.cat(pooled_list, dim=0)
        r_chunk = torch.cat(target_sum_list, dim=0)
        c_down, c_up = woodbury_rrr(x_chunk, r_chunk, rank=rank, lam=lam)
        with torch.no_grad():
            hierarchy.chunk_down.weight.copy_(c_down.to(hierarchy.chunk_down.weight.dtype))
            hierarchy.chunk_up.weight.copy_(c_up.to(hierarchy.chunk_up.weight.dtype))

    if parent_list and not hierarchy.kht_conditioning:
        h_mat = torch.stack(parent_list, dim=0)
        t_mat = torch.stack(target_pref_list, dim=0)
        gate, bias, conv_down, conv_up = alternating_diagonal_rrr(
            h_mat, t_mat, rank=hierarchy.converter_down.out_features,
            lam_g=lam, lam_r=lam, iters=iters,
        )
        with torch.no_grad():
            hierarchy.converter_gate.copy_(gate.to(hierarchy.converter_gate.dtype))
            hierarchy.converter_bias.copy_(bias.to(hierarchy.converter_bias.dtype))
            hierarchy.converter_down.weight.copy_(conv_down.to(hierarchy.converter_down.weight.dtype))
            hierarchy.converter_up.weight.copy_(conv_up.to(hierarchy.converter_up.weight.dtype))


def teacher_targets(model, rows, chunk, tail, device, max_cache_bytes=256 << 20):
    """Precompute and cache frozen teacher log_softmax targets in FP16 on CPU."""
    output = model.get_output_embeddings()
    vocab = output.weight.shape[0] if output is not None else model.get_input_embeddings().weight.shape[0]
    needed = sum((len(r["ids"]) - (r["prompt_tokens"] - (tail if tail else r["prompt_tokens"] % chunk))) * vocab * 2 for r in rows)
    if needed > max_cache_bytes:
        return None
    targets = []
    with torch.no_grad():
        for row in rows:
            ids = torch.tensor(row["ids"], device=device)
            offset = row["prompt_tokens"]
            archived = offset - (tail if tail else offset % chunk)
            logits = model(input_ids=ids[:-1][None], use_cache=False).logits[0, archived - 1:]
            log_probs = F.log_softmax(logits.float(), dim=-1)
            targets.append(log_probs.detach().clamp(-65000, 0).to("cpu", dtype=torch.float16))
    return targets


def nll(model, hierarchy, row, tail, device, teacher=None):
    ids = torch.tensor(row["ids"], device=device)
    with torch.no_grad():
        embeddings = model.get_input_embeddings()(ids)
    offset = row["prompt_tokens"]
    chunk = hierarchy.chunk
    initial_tail = tail if tail else offset % chunk
    start_archived = offset - initial_tail
    archived = start_archived
    partial = archived % chunk
    current = embeddings[archived:offset]
    position = offset
    if teacher is not None and not isinstance(teacher, torch.Tensor):
        with torch.no_grad():
            raw_teacher = model(input_ids=ids[:-1][None], use_cache=False).logits[0, start_archived - 1:]
            teacher = F.log_softmax(raw_teacher.float(), dim=-1).detach()
    loss = embeddings.new_zeros((), dtype=torch.float32)
    kl = embeddings.new_zeros((), dtype=torch.float32)
    kl_tokens = 0
    while position < len(ids):
        archive = embeddings[:archived]
        if partial:
            archive = F.pad(archive, (0, 0, chunk - partial, 0))
        summary = hierarchy.summarize(archive.reshape(-1, chunk, hierarchy.width), partial).to(embeddings.dtype)
        parent = model.base_model(inputs_embeds=summary[None], use_cache=False).last_hidden_state[0, -1]
        local = hierarchy.condition(parent).to(embeddings.dtype)
        room = chunk + tail - len(current)
        count = min(len(ids) - position, room)
        inputs = torch.cat((local, current, embeddings[position:position + count - 1]), dim=0)
        all_logits = model(inputs_embeds=inputs[None], use_cache=False).logits[0]
        if teacher is not None:
            # Compute student log_softmax once and reuse for both NLL and KL.
            student_log_probs = F.log_softmax(all_logits[hierarchy.prefix - 1:].float(), dim=-1)
            loss = loss + F.nll_loss(
                student_log_probs[-count:], ids[position:position + count], reduction="sum",
            )
            ref_log_probs = teacher[archived - start_archived:position + count - start_archived].to(
                device=device, dtype=torch.float32,
            )
            kl = kl + F.kl_div(student_log_probs, ref_log_probs, log_target=True, reduction="sum")
            kl_tokens += student_log_probs.shape[0]
        else:
            predictions = all_logits[-count:]
            loss = loss + F.cross_entropy(predictions.float(), ids[position:position + count], reduction="sum")
        position += count
        if position < len(ids):
            archived += chunk
            current = embeddings[archived:position]
    ce = loss / (len(ids) - offset)
    return ce + kl / kl_tokens if teacher is not None else ce


def evaluate(model, hierarchy, rows, tail, device):
    with torch.no_grad():
        return sum(nll(model, hierarchy, row, tail, device).item() for row in rows) / len(rows)


def project_output_logits(model, states):
    head = model.get_output_embeddings()
    if head is None:
        weight = model.get_input_embeddings().weight.float()
        logits = F.linear(states.float(), weight)
    else:
        weight = head.weight.float()
        bias = head.bias.float() if getattr(head, "bias", None) is not None else None
        logits = F.linear(states.float(), weight, bias)
    cap = getattr(model.config, "final_logit_softcap", None)
    if cap is not None and cap > 0:
        logits = torch.tanh(logits / cap) * cap
    return logits


def collect_mtp_samples(model, hierarchy, rows, tail, device):
    k = hierarchy.mtp_steps
    h_list, e_list, th_list, tid_list, mask_list = [], [], [], [], []
    with torch.no_grad():
        for row in rows:
            ids = torch.tensor(row["ids"], device=device)
            embeddings = model.get_input_embeddings()(ids)
            offset = row["prompt_tokens"]
            chunk = hierarchy.chunk
            initial_tail = tail if tail else offset % chunk
            archived = offset - initial_tail
            partial = archived % chunk
            current = embeddings[archived:offset]
            position = offset
            while position < len(ids):
                archive = embeddings[:archived]
                if partial:
                    archive = F.pad(archive, (0, 0, chunk - partial, 0))
                summary = hierarchy.summarize(archive.reshape(-1, chunk, hierarchy.width), partial).to(embeddings.dtype)
                parent = model.base_model(inputs_embeds=summary[None], use_cache=False).last_hidden_state[0, -1]
                local = hierarchy.condition(parent).to(embeddings.dtype)
                room = chunk + tail - len(current)
                count = min(len(ids) - position, room)
                inputs = torch.cat((local, current, embeddings[position:position + count - 1]), dim=0)
                hidden = model.base_model(inputs_embeds=inputs[None], use_cache=False).last_hidden_state[0]
                local_hidden = hidden[hierarchy.prefix - 1:].float()
                local_ids = ids[archived:position + count]
                local_emb = embeddings[archived:position + count].float()
                span = len(local_ids)
                if span > 1:
                    # Vectorized packing of the (span-1) next-token windows.
                    # Identical to the previous per-token loop, but issued as
                    # batched index/mask ops instead of N Python iterations.
                    count_idx = torch.arange(span - 1, device=device)[:, None] + 1 + torch.arange(k, device=device)[None, :]
                    valid = count_idx < span
                    clipped = count_idx.clamp_max(span - 1)
                    th_window = local_hidden[clipped].masked_fill(~valid.unsqueeze(-1), 0)
                    tid_window = local_ids[clipped].masked_fill(~valid, -100)
                    h_list.append(local_hidden[:-1])
                    e_list.append(local_emb[:-1])
                    th_list.append(th_window)
                    tid_list.append(tid_window)
                    mask_list.append(valid)
                position += count
                if position < len(ids):
                    archived += chunk
                    current = embeddings[archived:position]
    if not h_list:
        raise ValueError("calibration rows contain too few in-chunk tokens for MTP training")
    return (torch.cat(h_list), torch.cat(e_list), torch.cat(th_list),
            torch.cat(tid_list), torch.cat(mask_list))


def cache_mtp_teacher_logits(model, target_h, mask, max_cache_bytes=256 << 20):
    """Precompute frozen teacher log_softmax once if they fit within max_cache_bytes."""
    head = model.get_output_embeddings()
    vocab = head.weight.shape[0] if head is not None else model.get_input_embeddings().weight.shape[0]
    n_rows, k, _ = target_h.shape
    needed = n_rows * k * vocab * 2
    if needed > max_cache_bytes:
        return None
    cached = torch.empty((n_rows, k, vocab), dtype=torch.float16, device="cpu")
    with torch.no_grad():
        for start in range(0, n_rows, 32):
            end = min(n_rows, start + 32)
            sub_mask = mask[start:end].reshape(-1)
            if not sub_mask.any():
                continue
            flat_h = target_h[start:end].reshape(-1, target_h.shape[-1])[sub_mask]
            proj = F.log_softmax(project_output_logits(model, flat_h), dim=-1)
            proj = proj.clamp(-65000, 0).to("cpu", dtype=torch.float16)
            buf = torch.zeros((end - start) * k, vocab, dtype=torch.float16, device="cpu")
            buf[sub_mask.cpu()] = proj
            cached[start:end] = buf.reshape(end - start, k, vocab)
    return cached


def mtp_batch_loss(model, hierarchy, h, e, target_h, target_ids, mask,
                   cached_teacher=None, compute_acc: bool = False):
    draft_h = hierarchy.predict_mtp(h, e)
    # The output head acts independently on each row. Select valid states
    # before projection to avoid materializing vocabulary-sized padded rows.
    valid = mask.reshape(-1)
    d_flat = project_output_logits(model, draft_h.reshape(-1, draft_h.shape[-1])[valid])
    d_log_probs = F.log_softmax(d_flat, dim=-1)
    with torch.no_grad():
        if cached_teacher is not None:
            t_log_probs = cached_teacher.reshape(-1, cached_teacher.shape[-1])[valid.cpu()].to(
                device=d_flat.device, dtype=torch.float32,
            )
        else:
            t_flat = project_output_logits(model, target_h.reshape(-1, target_h.shape[-1])[valid])
            t_log_probs = F.log_softmax(t_flat, dim=-1)
    y_flat = target_ids.reshape(-1)[valid]
    kl = F.kl_div(d_log_probs, t_log_probs, log_target=True, reduction="batchmean")
    ce = F.nll_loss(d_log_probs, y_flat)
    acc = 0.0
    if compute_acc:
        with torch.no_grad():
            acc = (d_log_probs.argmax(-1) == t_log_probs.argmax(-1)).float().mean().item()
    return kl + 0.1 * ce, acc


def evaluate_mtp(model, hierarchy, samples, batch_size=64, cached_teacher=None):
    h, e, th, tid, mask = samples
    total_loss, total_acc, total_count = 0.0, 0.0, 0
    with torch.no_grad():
        for start in range(0, len(h), batch_size):
            end = min(len(h), start + batch_size)
            weight = int(mask[start:end].sum().item())
            t_slice = cached_teacher[start:end] if cached_teacher is not None else None
            loss, acc = mtp_batch_loss(model, hierarchy, h[start:end], e[start:end],
                                       th[start:end], tid[start:end], mask[start:end],
                                       cached_teacher=t_slice, compute_acc=True)
            total_loss += loss.item() * weight
            total_acc += acc * weight
            total_count += weight
    return total_loss / total_count, total_acc / total_count


def train_mtp(model, hierarchy, training, validation, tail, steps, lr, device):
    train_samples = collect_mtp_samples(model, hierarchy, training, tail, device)
    val_samples = collect_mtp_samples(model, hierarchy, validation, tail, device)
    train_teacher = cache_mtp_teacher_logits(model, train_samples[2], train_samples[4])
    val_teacher = cache_mtp_teacher_logits(model, val_samples[2], val_samples[4])
    initial_loss, initial_acc = evaluate_mtp(model, hierarchy, val_samples, cached_teacher=val_teacher)
    if not np.isfinite(initial_loss):
        raise ValueError("non-finite initial MTP validation loss")
    mtp_params = [hierarchy.mtp_down.weight, hierarchy.mtp_up.weight]
    best_loss, best_acc = initial_loss, initial_acc
    best_weights = {k: v.detach().cpu().clone() for k, v in hierarchy.state_dict().items()
                    if k.startswith("mtp_")}
    mtp_steps_total = max(32, steps * 4)
    mtp_lr = max(lr * 10.0, 3e-3)
    optimizer = torch.optim.AdamW(mtp_params, lr=mtp_lr, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=mtp_steps_total, eta_min=0.1 * mtp_lr)
    h, e, th, tid, mask = train_samples
    batch_size = min(64, len(h))
    eval_every = max(1, mtp_steps_total // 4)
    for step in range(mtp_steps_total):
        optimizer.zero_grad()
        if batch_size < len(h):
            indices = torch.randint(0, len(h), (batch_size,), device=device)
            t_batch = train_teacher[indices.cpu()] if train_teacher is not None else None
            loss, _ = mtp_batch_loss(model, hierarchy, h[indices], e[indices],
                                     th[indices], tid[indices], mask[indices],
                                     cached_teacher=t_batch, compute_acc=False)
        else:
            loss, _ = mtp_batch_loss(model, hierarchy, h, e, th, tid, mask,
                                     cached_teacher=train_teacher, compute_acc=False)
        if not torch.isfinite(loss):
            raise ValueError("non-finite MTP calibration loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(mtp_params, 1.0)
        optimizer.step()
        scheduler.step()
        if (step + 1) % eval_every == 0 or step + 1 == mtp_steps_total:
            val_loss, val_acc = evaluate_mtp(model, hierarchy, val_samples, cached_teacher=val_teacher)
            if np.isfinite(val_loss) and val_loss < best_loss:
                best_loss, best_acc = val_loss, val_acc
                best_weights = {k: v.detach().cpu().clone() for k, v in hierarchy.state_dict().items()
                                if k.startswith("mtp_")}
    state = hierarchy.state_dict()
    for key, value in best_weights.items():
        state[key] = value.to(device)
    hierarchy.load_state_dict(state)
    return {
        "mtp_steps": hierarchy.mtp_steps,
        "mtp_rank": hierarchy.mtp_rank,
        "mtp_val_loss_initial": initial_loss,
        "mtp_val_loss_final": best_loss,
        "mtp_val_top1_acc": best_acc,
    }


def export(module, path, source, config, audit):
    tensors = {}
    for key, value in module.state_dict().items():
        if key == "scale":
            tensors["embedding_rms"] = value.detach().cpu().float().numpy().reshape(1)
        else:
            value = value.softmax(-1) if key == "chunk_weights" else value
            tensors[key.removesuffix(".weight")] = value.detach().cpu().float().numpy()
    write_sidecar(path, source, config, audit, tensors)


def train(args, source, source_sha, path):
    if torch is None or AutoModelForCausalLM is None or write_sidecar is None:
        raise TorchBackendUnavailable("torch, transformers, and gguf are required for PyTorch calibration")
    mtp_steps = getattr(args, "mtp_steps", 0)
    mtp_rank = getattr(args, "mtp_rank", None) or args.rank
    salience_heads = getattr(args, "salience_heads", None) or 1
    nonlinear_mlp = bool(getattr(args, "nonlinear_mlp", False))
    kht_conditioning = bool(getattr(args, "kht_conditioning", False))
    rrr_warmstart = bool(getattr(args, "rrr_warmstart", False))
    names = ("chunk_size", "prefix_tokens", "rank", "prompt_tail_tokens", "training_steps")
    config = dict(zip(names, (args.chunk, args.prefix, args.rank, args.tail, args.steps), strict=True))
    if not (4 <= args.chunk <= 2048 and args.chunk % 4 == 0 and 2 <= args.prefix <= 32 and
            1 <= args.rank <= 256 and 0 <= args.tail < args.chunk and 1 <= args.steps and args.lr > 0 and
            0 <= mtp_steps <= 4 and 1 <= mtp_rank <= 256):
        raise ValueError("invalid calibration dimensions or optimizer settings")
    if mtp_steps > 0:
        config["mtp_steps"] = mtp_steps
        config["mtp_rank"] = mtp_rank
    if salience_heads > 1:
        config["salience_heads"] = salience_heads
    if nonlinear_mlp:
        config["nonlinear_mlp"] = 1
    if kht_conditioning:
        config["kht_conditioning"] = 1
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.manual_seed(42)
    train_raw, eval_raw = examples(args.train), examples(args.validation)
    if {r["prompt"] for r in train_raw} & {r["prompt"] for r in eval_raw}:
        raise ValueError("the calibration and validation prompts must be distinct")
    training = tokenize(args.worker, source, train_raw, args.calibration_max_tokens, args.chunk)
    validation = tokenize(args.worker, source, eval_raw, args.calibration_max_tokens, args.chunk)
    try:
        model = AutoModelForCausalLM.from_pretrained(str(source.parent),
            gguf_file=source.name, local_files_only=True, dtype=torch.float32)
    except (OSError, ValueError, NotImplementedError, KeyError) as error:
        raise TorchBackendUnavailable(f"the installed training backend cannot load {source.name}: {error}") from error
    device = torch.device(args.calibration_device)
    model = model.to(device).requires_grad_(False).eval()
    embeddings = model.get_input_embeddings().weight
    indices = torch.linspace(0, len(embeddings) - 1, min(512, len(embeddings)), device=embeddings.device).long()
    scale = embeddings[indices].float().square().mean().sqrt().item()
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("invalid input embedding scale")
    hierarchy = Hierarchy(embeddings.shape[1], args.chunk, args.prefix, args.rank, scale,
                          mtp_steps=mtp_steps, mtp_rank=mtp_rank,
                          salience_heads=salience_heads, nonlinear_mlp=nonlinear_mlp,
                          kht_conditioning=kht_conditioning).to(device)
    before = evaluate(model, hierarchy, validation, args.tail, device)
    if not np.isfinite(before):
        raise ValueError("non-finite held-out calibration metric")
    best_nll, best_gain = before, 1.0
    for gain in (0.1, 0.3):
        with torch.no_grad():
            hierarchy.converter_gate.fill_(gain)
        score = evaluate(model, hierarchy, validation, args.tail, device)
        if np.isfinite(score) and score < best_nll:
            best_nll, best_gain = score, gain
    with torch.no_grad():
        hierarchy.converter_gate.fill_(best_gain)
    best_state = {k: v.detach().cpu().clone() for k, v in hierarchy.state_dict().items()}
    if rrr_warmstart:
        rrr_warmstart_hierarchy(model, hierarchy, training, args.tail, device)
        warm_score = evaluate(model, hierarchy, validation, args.tail, device)
        if np.isfinite(warm_score) and warm_score < best_nll:
            best_nll = warm_score
            best_state = {k: v.detach().cpu().clone() for k, v in hierarchy.state_dict().items()}
        elif not np.isfinite(warm_score):
            hierarchy.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    teachers = teacher_targets(model, training, args.chunk, args.tail, device)
    base_params = [p for name, p in hierarchy.named_parameters() if not name.startswith("mtp_")]
    optimizer = torch.optim.AdamW(base_params, lr=args.lr, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.steps, eta_min=0.1 * args.lr)
    eval_every = max(1, args.steps // 4)
    for index in range(args.steps):
        optimizer.zero_grad()
        row = training[index % len(training)]
        target = True if teachers is None else teachers[index % len(training)]
        loss = nll(model, hierarchy, row, args.tail, device, teacher=target)
        if not torch.isfinite(loss):
            raise ValueError("non-finite calibration loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(base_params, 1.0)
        optimizer.step()
        scheduler.step()
        if (index + 1) % eval_every == 0 or index + 1 == args.steps:
            score = evaluate(model, hierarchy, validation, args.tail, device)
            if np.isfinite(score) and score < best_nll:
                best_nll = score
                best_state = {k: v.detach().cpu().clone() for k, v in hierarchy.state_dict().items()}
    hierarchy.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    after = best_nll
    audit = {"validation_nll_initial": before, "validation_nll_final": after,
             "train_examples": len(training), "validation_examples": len(validation), "seed": 42}
    if rrr_warmstart:
        audit["rrr_warmstart"] = True
    if kht_conditioning:
        audit["kht_conditioning"] = True
    if not np.isfinite(after):
        raise ValueError("non-finite held-out calibration metric")
    if mtp_steps > 0:
        audit.update(train_mtp(model, hierarchy, training, validation, args.tail, args.steps, args.lr, device))
    for label, file in (("train", args.train), ("validation", args.validation)):
        with file.open("rb") as stream:
            audit[label + "_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    export(hierarchy, path, source_sha, config, audit)
    return audit
