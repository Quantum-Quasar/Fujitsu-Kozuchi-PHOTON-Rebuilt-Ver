"""Frontier 2024-2026 optimizers for PHOTON sidecar & ICAE calibration.

Implements both pure-NumPy (torch-free) and optional PyTorch ``torch.optim.Optimizer``
versions of three matrix-aware / sample-efficient frontier optimizers:

1. **Muon** (Jordan et al., 2024/2025) & **Polar Express** (Amsel et al., arXiv:2505.16932, 2025)
   - Orthogonalizes 2D momentum matrices via 5-step quintic Newton-Schulz iteration
     ``(a=3.4445, b=-4.7750, c=2.0315)`` or per-step optimal Remez minimax polynomials
     (Polar Express) to approximate the polar factor ``U @ V^T`` in pure matmuls without SVD.
   - Tailored for PHOTON's low-rank 2D matrices (``chunk_down/up``, ``converter_down/up``,
     ``mtp_down/up``, LoRA ``A/B``): transposes tall matrices so the Gram matrix
     ``A = X @ X^T`` has size ``min(m, n) x min(m, n)`` (e.g. ``64 x 64``).
   - Non-2D parameters (1D salience, chunk weights, biases) fall back to AdamW.

2. **SOAP** (Shampoo in Adam's Eigenbasis; Vyas et al., ICLR 2025, arXiv:2409.11321)
   - Maintains Kronecker Shampoo preconditioners ``L = E[G G^T]``, ``R = E[G^T G]`` and
     periodically updates their orthonormal eigenbases ``Q_L, Q_R`` via initial ``eigh``
     followed by sign-preserving warm-started QR orthogonal iteration.
   - Runs AdamW in the rotated eigenbasis ``G_rot = Q_L^T G Q_R``.
   - Automatically skips eigendecomposition on dimensions exceeding ``max_precond_dim``,
     making one-sided SOAP on PHOTON's ``r x d`` matrices (``r=64``) O(r^3) per refresh.

3. **AdEMAMix** (Pagliardini et al., Apple, arXiv:2409.03137, 2024)
   - Dual-timescale momentum combining a fast EMA (``beta1=0.9``) and a slow/long-horizon
     EMA (``beta3=0.9999``) mixed with ``alpha`` and optional linear ``alpha_warmup`` and
     log-linear half-life ``beta3_warmup`` schedules for small/noisy calibration datasets.
"""
from __future__ import annotations

import math
from typing import Any, Iterable, Sequence

import numpy as np

try:
    import torch

    TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised in torch-free environments
    torch = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False

SUPPORTED_OPTIMIZERS: tuple[str, ...] = ("adamw", "muon", "soap", "ademamix")

# Keller Jordan et al. (2024/2025) fixed quintic Newton-Schulz coefficients.
MUON_NS5_COEFFS: tuple[float, float, float] = (3.4445, -4.7750, 2.0315)

# Amsel, Persson, Musco, Gower (arXiv:2505.16932, 2025) Polar Express degree-5
# minimax coefficients (unscaled raw values from Algorithm 1).
POLAR_EXPRESS_COEFFS_RAW: tuple[tuple[float, float, float], ...] = (
    (8.28721201814563, -23.595886519098837, 17.300387312530933),
    (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
    (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
    (3.3184196573706015, -2.488488024314874, 0.51004894012372),
    (2.300652019954817, -1.6689039845747493, 0.4188073119525673),
    (1.891301407787398, -1.2679958271945868, 0.37680408948524835),
    (1.8750014808534479, -1.2500016453999487, 0.3750001645474248),
    (1.875, -1.25, 0.375),
)


def _polar_express_schedule(
    steps: int, safety_factor: float = 1.01
) -> list[tuple[float, float, float]]:
    """Return per-step Polar Express coefficients with numerical safety scaling."""
    if steps <= 0:
        return []
    scaled = [
        (a / safety_factor, b / (safety_factor**3), c / (safety_factor**5))
        for (a, b, c) in POLAR_EXPRESS_COEFFS_RAW[:-1]
    ] + [POLAR_EXPRESS_COEFFS_RAW[-1]]
    if steps <= len(scaled):
        return scaled[:steps]
    return scaled + [scaled[-1]] * (steps - len(scaled))


# ---------------------------------------------------------------------------
# Pure-NumPy Polar Factor Kernels (Newton-Schulz-5 & Polar Express)
# ---------------------------------------------------------------------------


def newton_schulz5_np(
    G: np.ndarray,
    steps: int = 5,
    eps: float = 1e-7,
    coeffs: tuple[float, float, float] = MUON_NS5_COEFFS,
) -> np.ndarray:
    """Approximate the polar factor ``U @ V^T`` of 2D matrix ``G`` via quintic Newton-Schulz.

    Transposes tall matrices (``m > n``) so the Gram product ``A = X @ X^T`` has size
    ``min(m, n) x min(m, n)``, making it fast on low-rank PHOTON adapters.
    """
    arr = np.asarray(G, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"newton_schulz5_np expects a 2D matrix, got shape {arr.shape}")
    if arr.size == 0:
        return arr.copy()
    transposed = arr.shape[0] > arr.shape[1]
    X = arr.T.copy() if transposed else arr.copy()
    norm = float(np.linalg.norm(X))
    if norm <= eps:
        return np.zeros_like(arr)
    X /= norm + eps
    a, b, c = coeffs
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    return X.T if transposed else X


def polar_express_np(
    G: np.ndarray,
    steps: int = 5,
    eps: float = 1e-7,
    safety_factor: float = 1.01,
) -> np.ndarray:
    """Approximate the polar factor ``U @ V^T`` of 2D matrix ``G`` via Polar Express (2025).

    Uses per-step Remez-optimal quintic minimax polynomials (Amsel et al., arXiv:2505.16932),
    achieving significantly tighter singular-value concentration around 1 than fixed-coeff NS-5
    for the exact same matmul count.
    """
    arr = np.asarray(G, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"polar_express_np expects a 2D matrix, got shape {arr.shape}")
    if arr.size == 0:
        return arr.copy()
    transposed = arr.shape[0] > arr.shape[1]
    X = arr.T.copy() if transposed else arr.copy()
    norm = float(np.linalg.norm(X))
    if norm <= eps:
        return np.zeros_like(arr)
    X /= norm * safety_factor + eps
    for a, b, c in _polar_express_schedule(steps, safety_factor=safety_factor):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    return X.T if transposed else X


def orthogonalize_matrix_np(
    G: np.ndarray,
    method: str = "newton_schulz",
    steps: int = 5,
    eps: float = 1e-7,
) -> np.ndarray:
    """Dispatch polar orthogonalization to Newton-Schulz-5 or Polar Express."""
    if method == "newton_schulz":
        return newton_schulz5_np(G, steps=steps, eps=eps)
    if method == "polar_express":
        return polar_express_np(G, steps=steps, eps=eps)
    raise ValueError(f"unknown orthogonalization method: {method!r}")


# ---------------------------------------------------------------------------
# Pure-NumPy SOAP Eigenbasis & AdEMAMix Schedule Helpers
# ---------------------------------------------------------------------------


def _soap_init_eigenbasis_np(mat: np.ndarray) -> np.ndarray:
    """Compute orthonormal eigenvectors sorted in descending eigenvalue order."""
    sym = 0.5 * (mat + mat.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    order = np.argsort(eigvals)[::-1]
    return eigvecs[:, order].copy()


def _soap_update_eigenbasis_qr_np(mat: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Warm-started QR orthogonal iteration preserving eigenvector order & signs.

    Matches Vyas et al. (ICLR 2025) ``get_orthogonal_matrix_QR`` so the rotated
    second-moment buffer ``V`` stays aligned across preconditioner refreshes.
    """
    sym = 0.5 * (mat + mat.T)
    Z = sym @ Q
    col_norms = np.linalg.norm(Z, axis=0)
    order = np.argsort(col_norms)[::-1]
    Q_new, R = np.linalg.qr(Z[:, order])
    # Fix sign ambiguity so columns stay aligned with previous basis.
    signs = np.sign(np.diag(R))
    signs[signs == 0.0] = 1.0
    Q_new = Q_new * signs[None, :]
    return Q_new


def ademamix_alpha_schedule(step: int, alpha: float, alpha_warmup: int = 0) -> float:
    """Linear warmup schedule for AdEMAMix slow-EMA weight ``alpha_t``."""
    if alpha_warmup is None or alpha_warmup <= 0:
        return float(alpha)
    return float(alpha) * min(1.0, float(step) / float(alpha_warmup))


def ademamix_beta3_schedule(
    step: int, beta1: float, beta3: float, beta3_warmup: int = 0
) -> float:
    """Log-linear half-life warmup schedule for AdEMAMix ``beta3_t`` (Pagliardini et al., 2024)."""
    if beta3_warmup is None or beta3_warmup <= 0 or step >= beta3_warmup:
        return float(beta3)
    b_start = max(float(beta1), 1e-4)
    b_end = min(max(float(beta3), b_start), 1.0 - 1e-12)
    if b_end <= b_start:
        return float(beta3)

    def _half_life(b: float) -> float:
        return math.log(0.5) / math.log(b) - 1.0

    gamma = min(1.0, float(step) / float(beta3_warmup))
    hl = (1.0 - gamma) * _half_life(b_start) + gamma * _half_life(b_end)
    return float(0.5 ** (1.0 / (hl + 1.0)))


# ---------------------------------------------------------------------------
# Pure-NumPy Optimizers (100% Torch-Free)
# ---------------------------------------------------------------------------


def _normalize_param_list(params: Sequence[np.ndarray] | dict[str, np.ndarray]) -> list[np.ndarray]:
    if isinstance(params, dict):
        return list(params.values())
    return list(params)


class NumpyAdamW:
    """Reference decoupled AdamW optimizer in pure NumPy."""

    def __init__(
        self,
        params: Sequence[np.ndarray] | dict[str, np.ndarray],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ) -> None:
        self.params = _normalize_param_list(params)
        self.lr = float(lr)
        self.beta1, self.beta2 = float(betas[0]), float(betas[1])
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self.step_count = 0
        self.m = [np.zeros_like(p, dtype=np.float64) for p in self.params]
        self.v = [np.zeros_like(p, dtype=np.float64) for p in self.params]

    def step(self, grads: Sequence[np.ndarray]) -> None:
        self.step_count += 1
        bc1 = 1.0 - self.beta1**self.step_count
        bc2 = 1.0 - self.beta2**self.step_count
        for i, (p, g) in enumerate(zip(self.params, grads, strict=True)):
            g64 = np.asarray(g, dtype=np.float64)
            self.m[i] = self.beta1 * self.m[i] + (1.0 - self.beta1) * g64
            self.v[i] = self.beta2 * self.v[i] + (1.0 - self.beta2) * (g64 * g64)
            m_hat = self.m[i] / bc1
            v_hat = self.v[i] / bc2
            if self.weight_decay != 0.0:
                p *= 1.0 - self.lr * self.weight_decay
            p -= self.lr * (m_hat / (np.sqrt(v_hat) + self.eps))


class NumpyMuon:
    """Pure-NumPy Muon (Newton-Schulz / Polar Express orthogonalized momentum) optimizer.

    Applies orthogonalized momentum to 2D parameter matrices (``min(m, n) >= 2``)
    and automatically falls back to AdamW for 1D vectors/biases.
    """

    def __init__(
        self,
        params: Sequence[np.ndarray] | dict[str, np.ndarray],
        lr: float = 2e-2,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        method: str = "newton_schulz",
        rms_scale: bool = True,
        weight_decay: float = 0.0,
        adamw_lr: float | None = None,
        adamw_betas: tuple[float, float] = (0.9, 0.999),
        adamw_eps: float = 1e-8,
    ) -> None:
        if method not in ("newton_schulz", "polar_express"):
            raise ValueError(f"unsupported Muon method: {method!r}")
        self.params = _normalize_param_list(params)
        self.lr = float(lr)
        self.momentum = float(momentum)
        self.nesterov = bool(nesterov)
        self.ns_steps = int(ns_steps)
        self.method = method
        self.rms_scale = bool(rms_scale)
        self.weight_decay = float(weight_decay)
        self.adamw_lr = float(lr * 0.1 if adamw_lr is None else adamw_lr)
        self.beta1, self.beta2 = float(adamw_betas[0]), float(adamw_betas[1])
        self.adamw_eps = float(adamw_eps)
        self.step_count = 0
        self.buf = [np.zeros_like(p, dtype=np.float64) for p in self.params]
        self.v = [np.zeros_like(p, dtype=np.float64) for p in self.params]

    @staticmethod
    def _is_matrix(p: np.ndarray) -> bool:
        return p.ndim == 2 and min(p.shape) >= 2

    def step(self, grads: Sequence[np.ndarray]) -> None:
        self.step_count += 1
        bc1 = 1.0 - self.beta1**self.step_count
        bc2 = 1.0 - self.beta2**self.step_count
        for i, (p, g) in enumerate(zip(self.params, grads, strict=True)):
            g64 = np.asarray(g, dtype=np.float64)
            if self._is_matrix(p):
                self.buf[i] = self.momentum * self.buf[i] + (1.0 - self.momentum) * g64
                upd_in = (
                    (1.0 - self.momentum) * g64 + self.momentum * self.buf[i]
                    if self.nesterov
                    else self.buf[i]
                )
                ortho = orthogonalize_matrix_np(upd_in, method=self.method, steps=self.ns_steps)
                scale = math.sqrt(max(1.0, p.shape[0] / p.shape[1])) if self.rms_scale else 1.0
                if self.weight_decay != 0.0:
                    p *= 1.0 - self.lr * self.weight_decay
                p -= self.lr * scale * ortho
            else:
                self.buf[i] = self.beta1 * self.buf[i] + (1.0 - self.beta1) * g64
                self.v[i] = self.beta2 * self.v[i] + (1.0 - self.beta2) * (g64 * g64)
                m_hat = self.buf[i] / bc1
                v_hat = self.v[i] / bc2
                if self.weight_decay != 0.0:
                    p *= 1.0 - self.adamw_lr * self.weight_decay
                p -= self.adamw_lr * (m_hat / (np.sqrt(v_hat) + self.adamw_eps))


class NumpySOAP:
    """Pure-NumPy SOAP (Shampoo in Adam's Eigenbasis; Vyas et al., ICLR 2025) optimizer.

    Maintains Shampoo preconditioners ``L = E[G G^T]`` and ``R = E[G^T G]`` on sides with
    dimension ``<= max_precond_dim``, refreshes their orthonormal eigenbases ``Q_L, Q_R``
    every ``precondition_frequency`` steps, and runs AdamW in the rotated eigenbasis.
    """

    def __init__(
        self,
        params: Sequence[np.ndarray] | dict[str, np.ndarray],
        lr: float = 3e-3,
        betas: tuple[float, float] = (0.95, 0.95),
        shampoo_beta: float = 0.95,
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        precondition_frequency: int = 10,
        max_precond_dim: int = 512,
        use_qr_update: bool = True,
    ) -> None:
        self.params = _normalize_param_list(params)
        self.lr = float(lr)
        self.beta1, self.beta2 = float(betas[0]), float(betas[1])
        self.shampoo_beta = float(shampoo_beta)
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self.precondition_frequency = max(1, int(precondition_frequency))
        self.max_precond_dim = int(max_precond_dim)
        self.use_qr_update = bool(use_qr_update)
        self.step_count = 0
        self.state: list[dict[str, Any]] = []
        for p in self.params:
            st: dict[str, Any] = {
                "m": np.zeros_like(p, dtype=np.float64),
                "v": np.zeros_like(p, dtype=np.float64),
                "L": None,
                "R": None,
                "Q_L": None,
                "Q_R": None,
            }
            if p.ndim == 2:
                m_dim, n_dim = p.shape
                if 2 <= m_dim <= self.max_precond_dim:
                    st["L"] = np.zeros((m_dim, m_dim), dtype=np.float64)
                    st["Q_L"] = np.eye(m_dim, dtype=np.float64)
                if 2 <= n_dim <= self.max_precond_dim:
                    st["R"] = np.zeros((n_dim, n_dim), dtype=np.float64)
                    st["Q_R"] = np.eye(n_dim, dtype=np.float64)
            self.state.append(st)

    @staticmethod
    def _project(X: np.ndarray, Q_L: np.ndarray | None, Q_R: np.ndarray | None) -> np.ndarray:
        out = X
        if Q_L is not None:
            out = Q_L.T @ out
        if Q_R is not None:
            out = out @ Q_R
        return out

    @staticmethod
    def _project_back(X: np.ndarray, Q_L: np.ndarray | None, Q_R: np.ndarray | None) -> np.ndarray:
        out = X
        if Q_L is not None:
            out = Q_L @ out
        if Q_R is not None:
            out = out @ Q_R.T
        return out

    def step(self, grads: Sequence[np.ndarray]) -> None:
        self.step_count += 1
        bc1 = 1.0 - self.beta1**self.step_count
        bc2 = 1.0 - self.beta2**self.step_count
        sb = self.shampoo_beta
        refresh = self.step_count == 1 or (self.step_count % self.precondition_frequency == 0)

        for p, g, st in zip(self.params, grads, self.state, strict=True):
            g64 = np.asarray(g, dtype=np.float64)
            Q_L, Q_R = st["Q_L"], st["Q_R"]

            # Update Shampoo preconditioner statistics first on step 1 so we immediately
            # have a non-trivial eigenbasis; on later steps update before refreshing.
            if st["L"] is not None:
                st["L"] = sb * st["L"] + (1.0 - sb) * (g64 @ g64.T)
            if st["R"] is not None:
                st["R"] = sb * st["R"] + (1.0 - sb) * (g64.T @ g64)

            if refresh:
                if st["L"] is not None:
                    if self.step_count == 1 or not self.use_qr_update:
                        st["Q_L"] = _soap_init_eigenbasis_np(st["L"])
                    else:
                        st["Q_L"] = _soap_update_eigenbasis_qr_np(st["L"], st["Q_L"])
                    Q_L = st["Q_L"]
                if st["R"] is not None:
                    if self.step_count == 1 or not self.use_qr_update:
                        st["Q_R"] = _soap_init_eigenbasis_np(st["R"])
                    else:
                        st["Q_R"] = _soap_update_eigenbasis_qr_np(st["R"], st["Q_R"])
                    Q_R = st["Q_R"]

            # First moment in original basis, second moment in rotated eigenbasis.
            st["m"] = self.beta1 * st["m"] + (1.0 - self.beta1) * g64
            g_rot = self._project(g64, Q_L, Q_R)
            st["v"] = self.beta2 * st["v"] + (1.0 - self.beta2) * (g_rot * g_rot)

            m_rot = self._project(st["m"], Q_L, Q_R)
            step_rot = (m_rot / bc1) / (np.sqrt(st["v"] / bc2) + self.eps)
            step_orig = self._project_back(step_rot, Q_L, Q_R)

            if self.weight_decay != 0.0:
                p *= 1.0 - self.lr * self.weight_decay
            p -= self.lr * step_orig


class NumpyAdEMAMix:
    """Pure-NumPy AdEMAMix (Pagliardini et al., Apple, 2024) dual-EMA optimizer."""

    def __init__(
        self,
        params: Sequence[np.ndarray] | dict[str, np.ndarray],
        lr: float = 1e-3,
        betas: tuple[float, float, float] = (0.9, 0.999, 0.9999),
        alpha: float = 5.0,
        alpha_warmup: int = 0,
        beta3_warmup: int = 0,
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ) -> None:
        self.params = _normalize_param_list(params)
        self.lr = float(lr)
        self.beta1, self.beta2, self.beta3 = float(betas[0]), float(betas[1]), float(betas[2])
        self.alpha = float(alpha)
        self.alpha_warmup = int(alpha_warmup)
        self.beta3_warmup = int(beta3_warmup)
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self.step_count = 0
        self.m1 = [np.zeros_like(p, dtype=np.float64) for p in self.params]
        self.m2 = [np.zeros_like(p, dtype=np.float64) for p in self.params]
        self.nu = [np.zeros_like(p, dtype=np.float64) for p in self.params]

    def step(self, grads: Sequence[np.ndarray]) -> None:
        self.step_count += 1
        bc1 = 1.0 - self.beta1**self.step_count
        bc2 = 1.0 - self.beta2**self.step_count
        alpha_t = ademamix_alpha_schedule(self.step_count, self.alpha, self.alpha_warmup)
        beta3_t = ademamix_beta3_schedule(
            self.step_count, self.beta1, self.beta3, self.beta3_warmup
        )
        for i, (p, g) in enumerate(zip(self.params, grads, strict=True)):
            g64 = np.asarray(g, dtype=np.float64)
            self.m1[i] = self.beta1 * self.m1[i] + (1.0 - self.beta1) * g64
            self.m2[i] = beta3_t * self.m2[i] + (1.0 - beta3_t) * g64
            self.nu[i] = self.beta2 * self.nu[i] + (1.0 - self.beta2) * (g64 * g64)
            m1_hat = self.m1[i] / bc1
            nu_hat = self.nu[i] / bc2
            if self.weight_decay != 0.0:
                p *= 1.0 - self.lr * self.weight_decay
            p -= self.lr * ((m1_hat + alpha_t * self.m2[i]) / (np.sqrt(nu_hat) + self.eps))


# ---------------------------------------------------------------------------
# Optional PyTorch Optimizer Subclasses & Unified Factory
# ---------------------------------------------------------------------------

if TORCH_AVAILABLE:

    def newton_schulz5_torch(
        G: "torch.Tensor",
        steps: int = 5,
        eps: float = 1e-7,
        coeffs: tuple[float, float, float] = MUON_NS5_COEFFS,
    ) -> "torch.Tensor":
        """Quintic Newton-Schulz polar factor approximation in PyTorch."""
        orig_dtype = G.dtype
        X = G.float()
        transposed = X.shape[0] > X.shape[1]
        if transposed:
            X = X.T
        norm = X.norm()
        if float(norm) <= eps:
            return torch.zeros_like(G)
        X = X / (norm + eps)
        a, b, c = coeffs
        for _ in range(steps):
            A = X @ X.T
            B = b * A + c * (A @ A)
            X = a * X + B @ X
        if transposed:
            X = X.T
        return X.to(orig_dtype)

    def polar_express_torch(
        G: "torch.Tensor",
        steps: int = 5,
        eps: float = 1e-7,
        safety_factor: float = 1.01,
    ) -> "torch.Tensor":
        """Polar Express (arXiv:2505.16932) polar factor approximation in PyTorch."""
        orig_dtype = G.dtype
        X = G.float()
        transposed = X.shape[0] > X.shape[1]
        if transposed:
            X = X.T
        norm = X.norm()
        if float(norm) <= eps:
            return torch.zeros_like(G)
        X = X / (norm * safety_factor + eps)
        for a, b, c in _polar_express_schedule(steps, safety_factor=safety_factor):
            A = X @ X.T
            B = b * A + c * (A @ A)
            X = a * X + B @ X
        if transposed:
            X = X.T
        return X.to(orig_dtype)

    class MuonOptimizer(torch.optim.Optimizer):
        """PyTorch Muon optimizer (Newton-Schulz-5 / Polar Express) with AdamW 1D fallback."""

        def __init__(
            self,
            params: Iterable[Any],
            lr: float = 2e-2,
            momentum: float = 0.95,
            nesterov: bool = True,
            ns_steps: int = 5,
            method: str = "newton_schulz",
            rms_scale: bool = True,
            weight_decay: float = 0.0,
            adamw_lr: float | None = None,
            adamw_betas: tuple[float, float] = (0.9, 0.999),
            adamw_eps: float = 1e-8,
        ) -> None:
            if method not in ("newton_schulz", "polar_express"):
                raise ValueError(f"unsupported Muon method: {method!r}")
            defaults = dict(
                lr=lr,
                momentum=momentum,
                nesterov=nesterov,
                ns_steps=ns_steps,
                method=method,
                rms_scale=rms_scale,
                weight_decay=weight_decay,
                adamw_lr=lr * 0.1 if adamw_lr is None else adamw_lr,
                adamw_betas=adamw_betas,
                adamw_eps=adamw_eps,
            )
            super().__init__(params, defaults)

        @torch.no_grad()
        def step(self, closure=None):
            loss = None
            if closure is not None:
                with torch.enable_grad():
                    loss = closure()
            for group in self.param_groups:
                lr = group["lr"]
                mu = group["momentum"]
                nesterov = group["nesterov"]
                ns_steps = group["ns_steps"]
                method = group["method"]
                rms_scale = group["rms_scale"]
                wd = group["weight_decay"]
                adamw_lr = group["adamw_lr"]
                b1, b2 = group["adamw_betas"]
                eps = group["adamw_eps"]
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad.float()
                    state = self.state[p]
                    if len(state) == 0:
                        state["step"] = 0
                        state["buf"] = torch.zeros_like(g)
                        if p.ndim != 2 or min(p.shape) < 2:
                            state["v"] = torch.zeros_like(g)
                    state["step"] += 1
                    if p.ndim == 2 and min(p.shape) >= 2:
                        buf = state["buf"]
                        buf.mul_(mu).add_(g, alpha=1.0 - mu)
                        upd_in = g.mul(1.0 - mu).add(buf, alpha=mu) if nesterov else buf
                        if method == "polar_express":
                            ortho = polar_express_torch(upd_in, steps=ns_steps)
                        else:
                            ortho = newton_schulz5_torch(upd_in, steps=ns_steps)
                        scale = math.sqrt(max(1.0, p.shape[0] / p.shape[1])) if rms_scale else 1.0
                        if wd != 0.0:
                            p.data.mul_(1.0 - lr * wd)
                        p.data.add_(ortho.to(p.dtype), alpha=-lr * scale)
                    else:
                        step_t = state["step"]
                        buf = state["buf"]
                        v = state["v"]
                        buf.mul_(b1).add_(g, alpha=1.0 - b1)
                        v.mul_(b2).addcmul_(g, g, value=1.0 - b2)
                        m_hat = buf / (1.0 - b1**step_t)
                        v_hat = v / (1.0 - b2**step_t)
                        if wd != 0.0:
                            p.data.mul_(1.0 - adamw_lr * wd)
                        p.data.add_((m_hat / (v_hat.sqrt() + eps)).to(p.dtype), alpha=-adamw_lr)
            return loss

    class SOAPOptimizer(torch.optim.Optimizer):
        """PyTorch SOAP (Shampoo in Adam's Eigenbasis; Vyas et al., ICLR 2025) optimizer."""

        def __init__(
            self,
            params: Iterable[Any],
            lr: float = 3e-3,
            betas: tuple[float, float] = (0.95, 0.95),
            shampoo_beta: float = 0.95,
            eps: float = 1e-8,
            weight_decay: float = 0.0,
            precondition_frequency: int = 10,
            max_precond_dim: int = 512,
        ) -> None:
            defaults = dict(
                lr=lr,
                betas=betas,
                shampoo_beta=shampoo_beta,
                eps=eps,
                weight_decay=weight_decay,
                precondition_frequency=max(1, int(precondition_frequency)),
                max_precond_dim=int(max_precond_dim),
            )
            super().__init__(params, defaults)

        @staticmethod
        def _refresh_basis(mat: "torch.Tensor", Q: "torch.Tensor | None") -> "torch.Tensor":
            sym = 0.5 * (mat + mat.T)
            if Q is None:
                eigvals, eigvecs = torch.linalg.eigh(sym)
                order = torch.argsort(eigvals, descending=True)
                return eigvecs[:, order].contiguous()
            Z = sym @ Q
            col_norms = torch.linalg.norm(Z, dim=0)
            order = torch.argsort(col_norms, descending=True)
            Q_new, R = torch.linalg.qr(Z[:, order])
            signs = torch.sign(torch.diag(R))
            signs = torch.where(signs == 0, torch.ones_like(signs), signs)
            return Q_new * signs.unsqueeze(0)

        @torch.no_grad()
        def step(self, closure=None):
            loss = None
            if closure is not None:
                with torch.enable_grad():
                    loss = closure()
            for group in self.param_groups:
                lr = group["lr"]
                b1, b2 = group["betas"]
                sb = group["shampoo_beta"]
                eps = group["eps"]
                wd = group["weight_decay"]
                freq = group["precondition_frequency"]
                max_dim = group["max_precond_dim"]
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad.float()
                    state = self.state[p]
                    if len(state) == 0:
                        state["step"] = 0
                        state["m"] = torch.zeros_like(g)
                        state["v"] = torch.zeros_like(g)
                        state["L"] = None
                        state["R"] = None
                        state["Q_L"] = None
                        state["Q_R"] = None
                        if p.ndim == 2:
                            m_dim, n_dim = p.shape
                            if 2 <= m_dim <= max_dim:
                                state["L"] = torch.zeros((m_dim, m_dim), device=g.device, dtype=torch.float32)
                            if 2 <= n_dim <= max_dim:
                                state["R"] = torch.zeros((n_dim, n_dim), device=g.device, dtype=torch.float32)
                    state["step"] += 1
                    t = state["step"]
                    refresh = t == 1 or (t % freq == 0)

                    if state["L"] is not None:
                        state["L"].mul_(sb).add_(g @ g.T, alpha=1.0 - sb)
                        if refresh:
                            state["Q_L"] = self._refresh_basis(state["L"], state["Q_L"])
                    if state["R"] is not None:
                        state["R"].mul_(sb).add_(g.T @ g, alpha=1.0 - sb)
                        if refresh:
                            state["Q_R"] = self._refresh_basis(state["R"], state["Q_R"])

                    Q_L, Q_R = state["Q_L"], state["Q_R"]
                    state["m"].mul_(b1).add_(g, alpha=1.0 - b1)

                    g_rot = g
                    if Q_L is not None:
                        g_rot = Q_L.T @ g_rot
                    if Q_R is not None:
                        g_rot = g_rot @ Q_R
                    state["v"].mul_(b2).addcmul_(g_rot, g_rot, value=1.0 - b2)

                    m_rot = state["m"]
                    if Q_L is not None:
                        m_rot = Q_L.T @ m_rot
                    if Q_R is not None:
                        m_rot = m_rot @ Q_R

                    bc1 = 1.0 - b1**t
                    bc2 = 1.0 - b2**t
                    step_rot = (m_rot / bc1) / ((state["v"] / bc2).sqrt() + eps)

                    step_orig = step_rot
                    if Q_L is not None:
                        step_orig = Q_L @ step_orig
                    if Q_R is not None:
                        step_orig = step_orig @ Q_R.T

                    if wd != 0.0:
                        p.data.mul_(1.0 - lr * wd)
                    p.data.add_(step_orig.to(p.dtype), alpha=-lr)
            return loss

    class AdEMAMixOptimizer(torch.optim.Optimizer):
        """PyTorch AdEMAMix (Pagliardini et al., Apple, 2024) dual-EMA optimizer."""

        def __init__(
            self,
            params: Iterable[Any],
            lr: float = 1e-3,
            betas: tuple[float, float, float] = (0.9, 0.999, 0.9999),
            alpha: float = 5.0,
            alpha_warmup: int = 0,
            beta3_warmup: int = 0,
            eps: float = 1e-8,
            weight_decay: float = 0.0,
        ) -> None:
            defaults = dict(
                lr=lr,
                betas=betas,
                alpha=alpha,
                alpha_warmup=alpha_warmup,
                beta3_warmup=beta3_warmup,
                eps=eps,
                weight_decay=weight_decay,
            )
            super().__init__(params, defaults)

        @torch.no_grad()
        def step(self, closure=None):
            loss = None
            if closure is not None:
                with torch.enable_grad():
                    loss = closure()
            for group in self.param_groups:
                lr = group["lr"]
                b1, b2, b3 = group["betas"]
                alpha = group["alpha"]
                alpha_warmup = group["alpha_warmup"]
                beta3_warmup = group["beta3_warmup"]
                eps = group["eps"]
                wd = group["weight_decay"]
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad.float()
                    state = self.state[p]
                    if len(state) == 0:
                        state["step"] = 0
                        state["m1"] = torch.zeros_like(g)
                        state["m2"] = torch.zeros_like(g)
                        state["nu"] = torch.zeros_like(g)
                    state["step"] += 1
                    t = state["step"]
                    alpha_t = ademamix_alpha_schedule(t, alpha, alpha_warmup)
                    beta3_t = ademamix_beta3_schedule(t, b1, b3, beta3_warmup)

                    m1, m2, nu = state["m1"], state["m2"], state["nu"]
                    m1.mul_(b1).add_(g, alpha=1.0 - b1)
                    m2.mul_(beta3_t).add_(g, alpha=1.0 - beta3_t)
                    nu.mul_(b2).addcmul_(g, g, value=1.0 - b2)

                    m1_hat = m1 / (1.0 - b1**t)
                    nu_hat = nu / (1.0 - b2**t)
                    if wd != 0.0:
                        p.data.mul_(1.0 - lr * wd)
                    p.data.add_(((m1_hat + alpha_t * m2) / (nu_hat.sqrt() + eps)).to(p.dtype), alpha=-lr)
            return loss

else:  # pragma: no cover - torch-free fallback placeholders

    class MuonOptimizer:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise ImportError("MuonOptimizer requires PyTorch; use NumpyMuon for torch-free runs")

    class SOAPOptimizer:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise ImportError("SOAPOptimizer requires PyTorch; use NumpySOAP for torch-free runs")

    class AdEMAMixOptimizer:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise ImportError(
                "AdEMAMixOptimizer requires PyTorch; use NumpyAdEMAMix for torch-free runs"
            )


def build_torch_optimizer(
    name: str,
    params: Iterable[Any],
    lr: float,
    weight_decay: float = 0.0,
    **kwargs: Any,
):
    """Instantiate a PyTorch optimizer by name (``adamw``, ``muon``, ``soap``, ``ademamix``).

    Preserves ``adamw`` as the exact default matching existing PHOTON training loops.
    """
    key = (name or "adamw").strip().lower()
    if key not in SUPPORTED_OPTIMIZERS:
        raise ValueError(
            f"unsupported optimizer {name!r}; choose from {', '.join(SUPPORTED_OPTIMIZERS)}"
        )
    if not TORCH_AVAILABLE:
        raise ImportError(f"PyTorch is required to build torch optimizer {key!r}")
    if key == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, **kwargs)
    if key == "muon":
        return MuonOptimizer(params, lr=lr, weight_decay=weight_decay, **kwargs)
    if key == "soap":
        return SOAPOptimizer(params, lr=lr, weight_decay=weight_decay, **kwargs)
    if key == "ademamix":
        return AdEMAMixOptimizer(params, lr=lr, weight_decay=weight_decay, **kwargs)
    raise AssertionError(f"unreachable optimizer key: {key!r}")


__all__ = [
    "MUON_NS5_COEFFS",
    "POLAR_EXPRESS_COEFFS_RAW",
    "SUPPORTED_OPTIMIZERS",
    "TORCH_AVAILABLE",
    "AdEMAMixOptimizer",
    "MuonOptimizer",
    "NumpyAdEMAMix",
    "NumpyAdamW",
    "NumpyMuon",
    "NumpySOAP",
    "SOAPOptimizer",
    "ademamix_alpha_schedule",
    "ademamix_beta3_schedule",
    "build_torch_optimizer",
    "newton_schulz5_np",
    "orthogonalize_matrix_np",
    "polar_express_np",
]
