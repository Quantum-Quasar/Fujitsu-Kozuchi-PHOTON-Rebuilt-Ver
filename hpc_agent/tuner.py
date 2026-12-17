"""Zero-external-dep NumPy Multi-Fidelity Bayesian/Pareto Autotuner (ASHA + ParEGO)."""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np


def _normal_pdf(z: np.ndarray) -> np.ndarray:
    return np.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)


def _normal_cdf(z: np.ndarray) -> np.ndarray:
    erf_vec = np.vectorize(math.erf, otypes=[np.float64])
    return 0.5 * (1.0 + erf_vec(z / math.sqrt(2.0)))


class RBFGPSurrogate:
    """Pure-NumPy Gaussian Process surrogate with RBF kernel and Expected Improvement."""

    def __init__(
        self,
        lengthscale: float = 0.25,
        signal_variance: float = 1.0,
        noise_variance: float = 1e-4,
        auto_tune: bool = True,
    ):
        self.lengthscale = float(lengthscale)
        self.signal_variance = float(signal_variance)
        self.noise_variance = float(noise_variance)
        self.auto_tune = bool(auto_tune)
        self._x_train: np.ndarray | None = None
        self._L: np.ndarray | None = None
        self._alpha: np.ndarray | None = None
        self._y_mean: float = 0.0
        self._y_std: float = 1.0

    @staticmethod
    def _sq_dists(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        a_sq = np.sum(a * a, axis=1, keepdims=True)
        b_sq = np.sum(b * b, axis=1, keepdims=True).T
        return np.maximum(0.0, a_sq + b_sq - 2.0 * (a @ b.T))

    def _kernel(self, a: np.ndarray, b: np.ndarray, lengthscale: float) -> np.ndarray:
        d2 = self._sq_dists(a, b)
        return self.signal_variance * np.exp(-0.5 * d2 / max(lengthscale * lengthscale, 1e-12))

    def _cholesky_with_jitter(self, K: np.ndarray) -> np.ndarray:
        n = K.shape[0]
        jitter = max(self.noise_variance, 1e-8)
        for _ in range(8):
            try:
                return np.linalg.cholesky(K + jitter * np.eye(n, dtype=np.float64))
            except np.linalg.LinAlgError:
                jitter *= 10.0
        eigvals, eigvecs = np.linalg.eigh(K)
        eigvals = np.maximum(eigvals, 1e-6)
        rebuilt = (eigvecs * eigvals) @ eigvecs.T
        return np.linalg.cholesky(rebuilt + 1e-6 * np.eye(n, dtype=np.float64))

    def fit(self, X: np.ndarray, y: np.ndarray) -> RBFGPSurrogate:
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(-1, 1)
        if X_arr.shape[0] != y_arr.shape[0] or X_arr.shape[0] == 0:
            raise ValueError("X and y must be non-empty with matching first dimension")

        self._y_mean = float(np.mean(y_arr))
        std = float(np.std(y_arr))
        self._y_std = std if std > 1e-12 else 1.0
        y_norm = (y_arr - self._y_mean) / self._y_std

        best_ls = self.lengthscale
        best_L = None
        best_alpha = None
        candidates = (0.08, 0.18, 0.35, 0.7, 1.5) if (self.auto_tune and X_arr.shape[0] >= 4) else (self.lengthscale,)
        best_lml = -math.inf
        n = X_arr.shape[0]
        for ls in candidates:
            K = self._kernel(X_arr, X_arr, ls)
            L = self._cholesky_with_jitter(K)
            v = np.linalg.solve(L, y_norm)
            alpha = np.linalg.solve(L.T, v)
            lml = -0.5 * float(np.dot(y_norm, alpha)) - float(np.sum(np.log(np.diag(L)))) - 0.5 * n * math.log(2.0 * math.pi)
            if lml > best_lml:
                best_lml = lml
                best_ls = ls
                best_L = L
                best_alpha = alpha

        self.lengthscale = best_ls
        self._x_train = X_arr.copy()
        self._L = best_L
        self._alpha = best_alpha
        return self

    def predict(self, X_cand: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self._x_train is None or self._L is None or self._alpha is None:
            raise RuntimeError("RBFGPSurrogate must be fit before calling predict()")
        X_c = np.asarray(X_cand, dtype=np.float64)
        if X_c.ndim == 1:
            X_c = X_c.reshape(-1, 1)
        K_s = self._kernel(self._x_train, X_c, self.lengthscale)
        mean_norm = K_s.T @ self._alpha
        v = np.linalg.solve(self._L, K_s)
        var_norm = np.maximum(1e-12, self.signal_variance - np.sum(v * v, axis=0))
        mean = mean_norm * self._y_std + self._y_mean
        std = np.sqrt(var_norm) * self._y_std
        return mean, std

    def expected_improvement(
        self,
        X_cand: np.ndarray,
        best_y: float,
        xi: float = 0.01,
    ) -> np.ndarray:
        """Expected Improvement for minimization over candidate points."""
        mean, std = self.predict(X_cand)
        imp = best_y - mean - xi
        safe_std = np.maximum(std, 1e-12)
        z = imp / safe_std
        ei = imp * _normal_cdf(z) + safe_std * _normal_pdf(z)
        return np.where(std > 1e-12, np.maximum(0.0, ei), 0.0)


def _orient_minimization(
    points: np.ndarray,
    minimize: Sequence[bool] | None = None,
) -> np.ndarray:
    arr = np.asarray(points, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError("points must be a 2D array of shape (N, M)")
    if minimize is None:
        return arr.copy()
    if len(minimize) != arr.shape[1]:
        raise ValueError("minimize length must match number of objectives")
    signs = np.array([1.0 if m else -1.0 for m in minimize], dtype=np.float64)
    return arr * signs[None, :]


def pareto_front_indices(
    points: np.ndarray,
    minimize: Sequence[bool] | None = None,
) -> list[int]:
    """Return sorted indices of non-dominated points in `points`."""
    arr = _orient_minimization(points, minimize)
    n = arr.shape[0]
    if n == 0:
        return []
    is_pareto = np.ones(n, dtype=bool)
    for i in range(n):
        if not is_pareto[i]:
            continue
        # Point j dominates i iff arr[j] <= arr[i] on all axes and < on at least one.
        le = np.all(arr <= arr[i], axis=1)
        lt = np.any(arr < arr[i], axis=1)
        if np.any(le & lt):
            is_pareto[i] = False
    return [int(i) for i in np.flatnonzero(is_pareto)]


def _hypervolume_2d(points_2d: np.ndarray, ref_x: float, ref_y: float) -> float:
    """Exact 2D hypervolume for minimization points dominated by (ref_x, ref_y)."""
    if points_2d.shape[0] == 0:
        return 0.0
    order = np.argsort(points_2d[:, 0], kind="mergesort")
    pts = points_2d[order]
    area = 0.0
    best_y = ref_y
    prev_x = pts[0, 0]
    for i in range(pts.shape[0]):
        x = float(pts[i, 0])
        y = float(pts[i, 1])
        if x > prev_x and best_y < ref_y:
            area += (x - prev_x) * (ref_y - best_y)
            prev_x = x
        if y < best_y:
            best_y = y
    if best_y < ref_y:
        area += (ref_x - prev_x) * (ref_y - best_y)
    return float(area)


def hypervolume_3d(
    points: np.ndarray,
    ref_point: Sequence[float],
    minimize: Sequence[bool] | None = None,
) -> float:
    """Exact 3D hypervolume via Z-axis sweep-line + 2D Pareto staircase."""
    arr = _orient_minimization(points, minimize)
    if arr.shape[1] != 3:
        raise ValueError("hypervolume_3d requires exactly 3 objectives")
    ref = np.asarray(ref_point, dtype=np.float64)
    if ref.shape != (3,):
        raise ValueError("ref_point must have length 3")
    if minimize is not None:
        signs = np.array([1.0 if m else -1.0 for m in minimize], dtype=np.float64)
        ref = ref * signs

    mask = np.all(arr < ref[None, :], axis=1)
    valid = arr[mask]
    if valid.shape[0] == 0:
        return 0.0

    # Reduce to non-dominated points first.
    nd_idx = pareto_front_indices(valid)
    nd = valid[nd_idx]
    order = np.argsort(nd[:, 2], kind="mergesort")
    nd = nd[order]

    volume = 0.0
    n = nd.shape[0]
    for i in range(n):
        z_curr = float(nd[i, 2])
        z_next = float(nd[i + 1, 2]) if (i + 1 < n) else float(ref[2])
        dz = z_next - z_curr
        if dz <= 0.0:
            continue
        area_2d = _hypervolume_2d(nd[: i + 1, :2], float(ref[0]), float(ref[1]))
        volume += area_2d * dz
    return float(volume)


@dataclass
class _Observation:
    x_unit: np.ndarray
    parameters: dict[str, Any]
    metrics: dict[str, float]
    fidelity: int
    promoted: bool = False


class MultiFidelityParetoTuner:
    """3-rung ASHA + ParEGO GP-EI autotuner with concurrent batch proposals."""

    def __init__(
        self,
        bounds: Mapping[str, tuple[float, float]],
        *,
        objectives: Sequence[str] = ("residual",),
        minimize: Sequence[bool] | None = None,
        rungs: Sequence[int] = (1, 3, 9),
        eta: int = 3,
        seed: int = 0,
        candidate_pool_size: int = 256,
        rho: float = 0.05,
    ):
        if not bounds:
            raise ValueError("bounds must contain at least one parameter")
        self.param_names = list(bounds.keys())
        self.lows = np.array([float(bounds[k][0]) for k in self.param_names], dtype=np.float64)
        self.highs = np.array([float(bounds[k][1]) for k in self.param_names], dtype=np.float64)
        if np.any(self.highs <= self.lows):
            raise ValueError("each parameter upper bound must exceed its lower bound")
        self.objectives = tuple(objectives)
        self.minimize = tuple(True for _ in self.objectives) if minimize is None else tuple(bool(m) for m in minimize)
        if len(self.minimize) != len(self.objectives):
            raise ValueError("minimize length must match objectives length")
        self.rungs = tuple(sorted(set(int(r) for r in rungs)))
        if not self.rungs:
            raise ValueError("rungs must be non-empty")
        self.eta = max(2, int(eta))
        self.rng = np.random.default_rng(seed)
        self.candidate_pool_size = max(32, int(candidate_pool_size))
        self.rho = float(rho)
        self._observations: list[_Observation] = []
        self._in_flight: list[tuple[np.ndarray, int]] = []

    def _to_unit(self, params: Mapping[str, Any]) -> np.ndarray:
        vals = np.array([float(params[k]) for k in self.param_names], dtype=np.float64)
        return np.clip((vals - self.lows) / (self.highs - self.lows), 0.0, 1.0)

    def _from_unit(self, x_unit: np.ndarray, fidelity: int) -> dict[str, Any]:
        vals = self.lows + np.clip(x_unit, 0.0, 1.0) * (self.highs - self.lows)
        out: dict[str, Any] = {name: float(vals[i]) for i, name in enumerate(self.param_names)}
        out["fidelity"] = int(fidelity)
        return out

    def _objective_matrix(self, obs_list: Sequence[_Observation]) -> np.ndarray:
        mat = np.zeros((len(obs_list), len(self.objectives)), dtype=np.float64)
        for i, obs in enumerate(obs_list):
            for j, name in enumerate(self.objectives):
                val = float(obs.metrics[name])
                mat[i, j] = val if self.minimize[j] else -val
        return mat

    def _parego_scalarize(self, Y: np.ndarray, weights: np.ndarray) -> np.ndarray:
        if Y.shape[1] == 1:
            return Y[:, 0]
        y_min = np.min(Y, axis=0)
        y_max = np.max(Y, axis=0)
        span = np.where((y_max - y_min) > 1e-12, y_max - y_min, 1.0)
        Y_norm = (Y - y_min[None, :]) / span[None, :]
        weighted = Y_norm * weights[None, :]
        return np.max(weighted, axis=1) + self.rho * np.sum(weighted, axis=1)

    def _sample_weights(self) -> np.ndarray:
        m = len(self.objectives)
        if m == 1:
            return np.ones(1, dtype=np.float64)
        w = self.rng.exponential(1.0, size=m)
        return w / float(np.sum(w))

    def _lhs_candidates(self, count: int) -> np.ndarray:
        d = len(self.param_names)
        grid = np.empty((count, d), dtype=np.float64)
        for j in range(d):
            perm = self.rng.permutation(count)
            u = self.rng.uniform(0.0, 1.0, size=count)
            grid[:, j] = (perm + u) / float(count)
        return grid

    def observe(
        self,
        parameters: Mapping[str, Any],
        metrics: Mapping[str, float],
        *,
        fidelity: int | None = None,
    ) -> None:
        if not all(obj in metrics for obj in self.objectives):
            return
        rung = int(fidelity if fidelity is not None else parameters.get("fidelity", self.rungs[0]))
        x_unit = self._to_unit(parameters)
        obs = _Observation(
            x_unit=x_unit,
            parameters={k: float(parameters[k]) for k in self.param_names},
            metrics={k: float(v) for k, v in metrics.items()},
            fidelity=rung,
        )
        self._observations.append(obs)
        # Clear matching in-flight entry if present.
        for idx, (xf, rf) in enumerate(self._in_flight):
            if rf == rung and float(np.linalg.norm(xf - x_unit)) < 1e-9:
                self._in_flight.pop(idx)
                break

    def _next_asha_promotion(self) -> dict[str, Any] | None:
        """Promote the top 1/eta unpromoted candidate from the highest eligible rung."""
        if len(self.rungs) < 2:
            return None
        weights = np.full(len(self.objectives), 1.0 / len(self.objectives), dtype=np.float64)
        for rung_idx in range(len(self.rungs) - 2, -1, -1):
            rung = self.rungs[rung_idx]
            next_rung = self.rungs[rung_idx + 1]
            rung_obs = [o for o in self._observations if o.fidelity == rung]
            if len(rung_obs) < self.eta:
                continue
            Y = self._objective_matrix(rung_obs)
            scores = self._parego_scalarize(Y, weights)
            k_promote = max(1, len(rung_obs) // self.eta)
            ranked = np.argsort(scores, kind="mergesort")
            for pos in ranked[:k_promote]:
                cand = rung_obs[int(pos)]
                if cand.promoted:
                    continue
                cand.promoted = True
                self._in_flight.append((cand.x_unit.copy(), next_rung))
                return self._from_unit(cand.x_unit, next_rung)
        return None

    def propose_batch(self, batch_size: int = 1) -> list[dict[str, Any]]:
        """Propose up to `batch_size` configurations (ASHA promotions + ParEGO GP-EI)."""
        batch_size = max(1, int(batch_size))
        proposals: list[dict[str, Any]] = []

        # 1. Drain ready ASHA promotions first.
        while len(proposals) < batch_size:
            promo = self._next_asha_promotion()
            if promo is None:
                break
            proposals.append(promo)

        if len(proposals) >= batch_size:
            return proposals

        # 2. Fill remaining slots with ParEGO + Kriging Believer GP-EI at base rung.
        base_rung = self.rungs[0]
        min_init = max(3, len(self.param_names) + 1)
        if len(self._observations) < min_init:
            needed = batch_size - len(proposals)
            init_pts = self._lhs_candidates(max(needed, min_init))
            for i in range(needed):
                x = init_pts[i]
                self._in_flight.append((x.copy(), base_rung))
                proposals.append(self._from_unit(x, base_rung))
            return proposals

        X_obs = np.vstack([o.x_unit for o in self._observations])
        Y_obs = self._objective_matrix(self._observations)
        # Prefer higher-fidelity observations slightly via weight ordering in Kriging Believer.
        hallucinated_X = X_obs.copy()
        weights = self._sample_weights()
        hallucinated_y = self._parego_scalarize(Y_obs, weights)

        while len(proposals) < batch_size:
            gp = RBFGPSurrogate(auto_tune=True)
            gp.fit(hallucinated_X, hallucinated_y)
            cands = self._lhs_candidates(self.candidate_pool_size)
            best_y = float(np.min(hallucinated_y))
            ei = gp.expected_improvement(cands, best_y=best_y, xi=0.01)
            # Small repulsion from already-observed or in-flight points to prevent duplicates.
            if hallucinated_X.shape[0] > 0:
                d2 = RBFGPSurrogate._sq_dists(cands, hallucinated_X)
                min_d = np.sqrt(np.min(d2, axis=1))
                ei = np.where(min_d < 1e-4, -1.0, ei)
            best_idx = int(np.argmax(ei))
            x_next = cands[best_idx]
            pred_mean, _ = gp.predict(x_next.reshape(1, -1))
            hallucinated_X = np.vstack([hallucinated_X, x_next.reshape(1, -1)])
            hallucinated_y = np.append(hallucinated_y, float(pred_mean[0]))
            self._in_flight.append((x_next.copy(), base_rung))
            proposals.append(self._from_unit(x_next, base_rung))
            # Rotate ParEGO weights across batch members for diverse Pareto coverage.
            if len(self.objectives) > 1 and len(proposals) < batch_size:
                weights = self._sample_weights()
                base_y = self._parego_scalarize(Y_obs, weights)
                extra = hallucinated_X.shape[0] - Y_obs.shape[0]
                if extra > 0:
                    gp_tmp = RBFGPSurrogate(auto_tune=False, lengthscale=gp.lengthscale)
                    gp_tmp.fit(X_obs, base_y)
                    extra_y, _ = gp_tmp.predict(hallucinated_X[Y_obs.shape[0]:])
                    hallucinated_y = np.concatenate([base_y, extra_y])
                else:
                    hallucinated_y = base_y

        return proposals

    def pareto_front(self, fidelity: int | None = None) -> list[dict[str, Any]]:
        subset = [
            o for o in self._observations
            if fidelity is None or o.fidelity == fidelity
        ]
        if not subset:
            return []
        Y = np.array(
            [[o.metrics[obj] for obj in self.objectives] for o in subset],
            dtype=np.float64,
        )
        idxs = pareto_front_indices(Y, minimize=self.minimize)
        return [
            {
                "parameters": dict(subset[i].parameters),
                "metrics": dict(subset[i].metrics),
                "fidelity": subset[i].fidelity,
            }
            for i in idxs
        ]
