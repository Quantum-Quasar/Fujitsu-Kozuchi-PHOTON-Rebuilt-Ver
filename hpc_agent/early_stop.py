"""Sequential Welch t-test early stopper with Pocock family-wise error control."""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction evaluation for regularized incomplete beta (Lentz's method)."""
    max_iter = 200
    eps = 3.0e-12
    fpmin = 1.0e-30
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _reg_inc_beta(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
        + a * math.log(x) + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def student_t_sf(t_stat: float, df: float) -> float:
    """One-sided survival function P(T >= t_stat) for Student's t distribution."""
    if df <= 0.0 or not math.isfinite(t_stat):
        return 1.0
    if t_stat <= 0.0:
        return 1.0 - 0.5 * _reg_inc_beta(0.5 * df, 0.5, df / (df + t_stat * t_stat))
    x = df / (df + t_stat * t_stat)
    return 0.5 * _reg_inc_beta(0.5 * df, 0.5, x)


@dataclass
class StopDecision:
    stop: bool
    t_stat: float
    p_value: float
    df: float
    alpha_threshold: float
    reason: str


class SequentialWelchStopper:
    """Prunes clearly inferior trials mid-evaluation via Pocock-adjusted Welch t-test.

    Guarantees family-wise false-prune rate <= `alpha` (default 0.008 < 1%)
    across up to `max_looks` sequential interim checkpoints.
    """

    def __init__(
        self,
        *,
        alpha: float = 0.008,
        max_looks: int = 8,
        min_samples: int = 5,
        minimize: bool = True,
        min_effect_margin: float = 0.0,
    ):
        if not (0.0 < alpha < 0.5):
            raise ValueError("alpha must be in (0, 0.5)")
        self.alpha = float(alpha)
        self.max_looks = max(1, int(max_looks))
        self.min_samples = max(2, int(min_samples))
        self.minimize = bool(minimize)
        self.min_effect_margin = float(min_effect_margin)
        # Conservative Pocock/Bonferroni per-look alpha guarantees FWER <= alpha
        # regardless of interim look correlation structure.
        self.per_look_alpha = self.alpha / float(self.max_looks)

    def should_stop(
        self,
        candidate_samples: Sequence[float],
        incumbent_samples: Sequence[float],
        *,
        look_index: int | None = None,
    ) -> StopDecision:
        cand = np.asarray(candidate_samples, dtype=np.float64).reshape(-1)
        inc = np.asarray(incumbent_samples, dtype=np.float64).reshape(-1)
        n1, n2 = cand.shape[0], inc.shape[0]
        if n1 < self.min_samples or n2 < self.min_samples:
            return StopDecision(
                stop=False,
                t_stat=0.0,
                p_value=1.0,
                df=0.0,
                alpha_threshold=self.per_look_alpha,
                reason="insufficient samples",
            )
        if look_index is not None and look_index > self.max_looks:
            return StopDecision(
                stop=False,
                t_stat=0.0,
                p_value=1.0,
                df=0.0,
                alpha_threshold=self.per_look_alpha,
                reason="past max_looks",
            )

        mean1 = float(np.mean(cand))
        mean2 = float(np.mean(inc))
        var1 = float(np.var(cand, ddof=1))
        var2 = float(np.var(inc, ddof=1))

        # Positive diff means candidate is worse than incumbent.
        diff = (mean1 - mean2) if self.minimize else (mean2 - mean1)
        diff -= self.min_effect_margin
        if diff <= 0.0:
            return StopDecision(
                stop=False,
                t_stat=0.0,
                p_value=1.0,
                df=float(n1 + n2 - 2),
                alpha_threshold=self.per_look_alpha,
                reason="candidate not worse than incumbent",
            )

        se1 = var1 / n1
        se2 = var2 / n2
        se_sum = se1 + se2
        if se_sum <= 1e-24:
            # Zero variance on both sides and candidate strictly worse.
            return StopDecision(
                stop=True,
                t_stat=math.inf,
                p_value=0.0,
                df=float(n1 + n2 - 2),
                alpha_threshold=self.per_look_alpha,
                reason="deterministic inferiority",
            )

        t_stat = diff / math.sqrt(se_sum)
        denom = (se1 * se1) / (n1 - 1) + (se2 * se2) / (n2 - 1)
        df = (se_sum * se_sum) / denom if denom > 0.0 else float(n1 + n2 - 2)
        p_val = student_t_sf(t_stat, df)
        stop = p_val <= self.per_look_alpha
        reason = (
            f"pruned: Welch t={t_stat:.3f}, df={df:.1f}, p={p_val:.3e} <= {self.per_look_alpha:.3e}"
            if stop
            else f"continue: Welch t={t_stat:.3f}, p={p_val:.3e} > {self.per_look_alpha:.3e}"
        )
        return StopDecision(
            stop=stop,
            t_stat=t_stat,
            p_value=p_val,
            df=df,
            alpha_threshold=self.per_look_alpha,
            reason=reason,
        )
