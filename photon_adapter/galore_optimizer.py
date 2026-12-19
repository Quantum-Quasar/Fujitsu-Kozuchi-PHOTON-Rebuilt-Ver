"""GaLore: Memory-Efficient LLM Training by Gradient Low-Rank Projection
(Zhao et al., ICML 2024).

Projects full-rank parameter gradients G_t in R^{m x n} (m <= n) into a
periodically refreshed rank-r SVD subspace P_t in R^{m x r}:
  R_t = P_t^T G_t   (shape r x n)
Adam first and second moments (M_t, V_t) live ONLY in R^{r x n}, slashing
optimizer state memory by (1 - r/m) (typically 65%-88%) while still updating
full-rank weights W_t via P_t @ N_t!
"""

from __future__ import annotations

import numpy as np


class GaLoreAdamW:
    """Pure-NumPy GaLore-AdamW optimizer for PHOTON sidecar calibration."""

    def __init__(
        self,
        shape: tuple[int, int],
        rank: int = 16,
        update_proj_gap: int = 50,
        lr: float = 1e-2,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        scale: float = 1.0,
    ) -> None:
        m, n = shape
        self.transpose = m > n
        self.m_eff, self.n_eff = (n, m) if self.transpose else (m, n)
        self.rank = min(rank, self.m_eff)
        self.update_proj_gap = update_proj_gap
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.scale = scale

        self.step_count = 0
        self.P: np.ndarray | None = None
        # Low-rank Adam moments: shape [rank, n_eff] instead of [m_eff, n_eff]!
        self.exp_avg = np.zeros((self.rank, self.n_eff), dtype=np.float64)
        self.exp_avg_sq = np.zeros((self.rank, self.n_eff), dtype=np.float64)

    def state_memory_bytes(self) -> int:
        p_bytes = 0 if self.P is None else self.P.nbytes
        return self.exp_avg.nbytes + self.exp_avg_sq.nbytes + p_bytes

    def full_adam_memory_bytes(self) -> int:
        return 2 * self.m_eff * self.n_eff * 8

    def step(self, W: np.ndarray, grad: np.ndarray) -> np.ndarray:
        G = grad.T if self.transpose else grad
        if self.P is None or (self.step_count % self.update_proj_gap == 0):
            # Left singular vectors of G: U[:, :rank]
            U, _, _ = np.linalg.svd(G, full_matrices=False)
            P_new = U[:, : self.rank].copy()
            if self.P is not None:
                # Transport first moment into new orthogonal basis (basis-aligned refresh)
                self.exp_avg = (P_new.T @ self.P) @ self.exp_avg
            self.P = P_new

        # Project gradient into rank-r subspace
        R = self.P.T @ G
        self.step_count += 1
        self.exp_avg = self.beta1 * self.exp_avg + (1.0 - self.beta1) * R
        self.exp_avg_sq = self.beta2 * self.exp_avg_sq + (1.0 - self.beta2) * (R * R)

        m_hat = self.exp_avg / (1.0 - self.beta1 ** self.step_count)
        v_hat = self.exp_avg_sq / (1.0 - self.beta2 ** self.step_count)
        norm_grad = m_hat / (np.sqrt(v_hat) + self.eps)

        # Project update back to full weight space
        full_update = self.scale * (self.P @ norm_grad)
        if self.transpose:
            full_update = full_update.T

        W_new = W * (1.0 - self.lr * self.weight_decay) - self.lr * full_update
        return W_new
