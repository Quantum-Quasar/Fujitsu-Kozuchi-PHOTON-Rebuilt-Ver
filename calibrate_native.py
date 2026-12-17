"""Calibrate HierGen pooling and prefix gains through the native quantized model."""
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile

try:
    from gguf import GGUFReader, dequantize
    from calibration_data import examples, tokenize, write_sidecar
    from converter import digest
except ImportError as _GGUF_ERROR:  # pragma: no cover
    GGUFReader = None
    dequantize = None
    examples = None
    tokenize = None
    write_sidecar = None
    digest = None
else:
    _GGUF_ERROR = None

import numpy as np


def add_zo_args(parser):
    """Register optional zeroth-order optimization flags for native GGUF calibration."""
    parser.add_argument(
        "--zo-method",
        choices=("coordinate", "hizoo", "lozo"),
        default="coordinate",
        help="Native calibration optimizer: coordinate search (default), HiZOO, or LOZO",
    )
    parser.add_argument(
        "--zo-lr",
        type=float,
        default=0.05,
        help="Learning rate for --zo-method hizoo or lozo",
    )
    parser.add_argument(
        "--zo-eps",
        type=float,
        default=1e-2,
        help="Finite-difference perturbation radius for --zo-method hizoo or lozo",
    )
    parser.add_argument(
        "--lozo-rank",
        type=int,
        default=4,
        help="Low-rank perturbation rank r for --zo-method lozo",
    )
    parser.add_argument(
        "--lozo-nu",
        type=int,
        default=20,
        help="Right-factor V refresh period nu for --zo-method lozo",
    )
    return parser


class HiZOOOptimizer:
    """Diagonal-Hessian preconditioned zeroth-order optimizer (pure NumPy).

    Implements HiZOO (Zhao et al., arXiv:2402.15173): estimates diagonal
    curvature via 3-point finite differences
        H_ii = (f(theta + eps*u) + f(theta - eps*u) - 2*f(theta)) / eps^2 * z_i^2
    with preconditioned perturbation u = H_hat^{-1/2} * z, EMA smoothing,
    damping, and preconditioned step theta <- theta - lr * H_hat^{-1/2} * g_hat.
    """

    def __init__(
        self,
        dim: int,
        lr: float = 1e-2,
        eps: float = 1e-3,
        hessian_ema: float = 0.05,
        damping: float = 1e-3,
        bounds=None,
        seed: int = 42,
    ):
        if dim < 1:
            raise ValueError(f"dim must be >= 1, got {dim!r}")
        if lr <= 0.0 or eps <= 0.0 or damping <= 0.0:
            raise ValueError("lr, eps, and damping must be strictly positive")
        if not (0.0 < hessian_ema <= 1.0):
            raise ValueError(f"hessian_ema must be in (0, 1], got {hessian_ema!r}")
        self.dim = int(dim)
        self.lr = float(lr)
        self.eps = float(eps)
        self.hessian_ema = float(hessian_ema)
        self.damping = float(damping)
        self.bounds = bounds
        self.hessian = np.ones(self.dim, dtype=np.float64)
        self.step_count = 0
        self.rng = np.random.default_rng(seed)

    def _clip(self, theta: np.ndarray) -> np.ndarray:
        if self.bounds is None:
            return theta
        out = theta.copy()
        for idx, (lo, hi) in enumerate(self.bounds):
            out[idx] = min(hi, max(lo, float(out[idx])))
        return out

    def preconditioner(self) -> np.ndarray:
        """Return H_hat^{-1/2} with damping."""
        return 1.0 / np.sqrt(np.maximum(self.hessian, 0.0) + self.damping)

    def step(self, theta, eval_fn, f0: float | None = None):
        """Perform one 3-point HiZOO step and return (theta_next, stats)."""
        th = np.asarray(theta, dtype=np.float64).reshape(self.dim)
        z = self.rng.standard_normal(self.dim)
        inv_sqrt_h = self.preconditioner()
        u = inv_sqrt_h * z

        f_center = float(eval_fn(th)) if f0 is None else float(f0)
        th_plus = self._clip(th + self.eps * u)
        th_minus = self._clip(th - self.eps * u)
        f_plus = float(eval_fn(th_plus))
        f_minus = float(eval_fn(th_minus))

        # 3-point finite-difference diagonal curvature estimate with scale-preserving
        # normalization so E[h_est] tracks the true diagonal Hessian without drift.
        d2 = abs(f_plus + f_minus - 2.0 * f_center) / (self.eps * self.eps)
        h_est = (d2 / max(1, self.dim)) * (z * z) * (self.hessian + self.damping)
        self.hessian = (1.0 - self.hessian_ema) * self.hessian + self.hessian_ema * h_est

        g_dir = (f_plus - f_minus) / (2.0 * self.eps)
        g_hat = g_dir * z
        inv_sqrt_h_new = self.preconditioner()
        th_next = self._clip(th - self.lr * (inv_sqrt_h_new * g_hat))
        self.step_count += 1
        return th_next, {
            "f0": f_center,
            "f_plus": f_plus,
            "f_minus": f_minus,
            "d2": d2,
            "g_dir": g_dir,
            "hessian_min": float(self.hessian.min()),
            "hessian_max": float(self.hessian.max()),
        }


class LOZOOptimizer:
    """Low-Rank Perturbation Zeroth-Order Optimizer (pure NumPy).

    Implements LOZO (Chen et al., ICLR 2025, arXiv:2410.07698): samples low-rank
    matrix perturbations Z = U @ V.T / sqrt(r) for matrix-structured parameters
    (e.g. sidecar chunk_down, chunk_up, converter_down, converter_up), updating
    the right factor V every nu steps (with subspace-preserving QR refresh from
    accumulated low-rank U-gradients) and resampling U each step. Cuts both
    gradient variance and perturbation/momentum state memory from O(m*n) to
    O((m + n) * r).
    """

    def __init__(
        self,
        shapes,
        rank: int = 4,
        nu: int = 20,
        lr: float = 1e-2,
        eps: float = 1e-3,
        momentum: float = 0.5,
        seed: int = 42,
    ):
        if rank < 1:
            raise ValueError(f"rank must be >= 1, got {rank!r}")
        if nu < 1:
            raise ValueError(f"nu must be >= 1, got {nu!r}")
        if lr <= 0.0 or eps <= 0.0:
            raise ValueError("lr and eps must be strictly positive")
        if not (0.0 <= momentum < 1.0):
            raise ValueError(f"momentum must be in [0, 1), got {momentum!r}")

        if isinstance(shapes, tuple):
            self._single = True
            shape_map = {"matrix": shapes}
        elif isinstance(shapes, dict) and shapes:
            self._single = False
            shape_map = dict(shapes)
        else:
            raise ValueError("shapes must be a (m, n) tuple or non-empty dict of (m, n) tuples")

        self.shapes: dict[str, tuple[int, int]] = {}
        self.ranks: dict[str, int] = {}
        self.nu = int(nu)
        self.lr = float(lr)
        self.eps = float(eps)
        self.momentum = float(momentum)
        self.step_count = 0
        self.rng = np.random.default_rng(seed)

        self._v: dict[str, np.ndarray] = {}
        self._g_u_accum: dict[str, np.ndarray] = {}
        self._m_u: dict[str, np.ndarray] = {}
        for name, shape in shape_map.items():
            if len(shape) != 2 or shape[0] < 1 or shape[1] < 1:
                raise ValueError(f"LOZO parameter {name!r} must be a 2D matrix, got {shape!r}")
            m, n = int(shape[0]), int(shape[1])
            r = max(1, min(int(rank), m, n))
            self.shapes[name] = (m, n)
            self.ranks[name] = r
            v_init, _ = np.linalg.qr(self.rng.standard_normal((n, r)))
            self._v[name] = v_init.astype(np.float64)
            self._g_u_accum[name] = np.zeros((m, r), dtype=np.float64)
            self._m_u[name] = np.zeros((m, r), dtype=np.float64)

    def state_memory_elements(self) -> int:
        """Number of scalar elements stored in low-rank factors V, M_u, G_u."""
        total = 0
        for name, (m, n) in self.shapes.items():
            r = self.ranks[name]
            total += n * r + 2 * m * r
        return total

    def full_memory_elements(self) -> int:
        """Equivalent scalar elements for full-matrix perturbations/momentum."""
        return sum(m * n for m, n in self.shapes.values())

    def _refresh_v(self) -> None:
        for name, (_m, n) in self.shapes.items():
            r = self.ranks[name]
            v_old = self._v[name]
            accum = self._g_u_accum[name]
            if float(np.linalg.norm(accum)) > 1e-12 and r > 1:
                _, _, qt = np.linalg.svd(accum, full_matrices=False)
                keep = max(1, r // 2)
                v_keep = v_old @ qt[:keep].T
                v_fresh = self.rng.standard_normal((n, r - keep))
                v_new, _ = np.linalg.qr(np.hstack([v_keep, v_fresh]))
            else:
                v_new, _ = np.linalg.qr(self.rng.standard_normal((n, r)))
            v_new = v_new.astype(np.float64)
            if self.momentum > 0.0:
                self._m_u[name] = self._m_u[name] @ (v_old.T @ v_new)
            self._v[name] = v_new
            self._g_u_accum[name].fill(0.0)

    def sample_perturbation(self):
        """Sample (U_dict, Z_dict) with Z = U @ V.T / sqrt(r)."""
        if self.step_count > 0 and self.step_count % self.nu == 0:
            self._refresh_v()
        u_map: dict[str, np.ndarray] = {}
        z_map: dict[str, np.ndarray] = {}
        for name, (m, _n) in self.shapes.items():
            r = self.ranks[name]
            u = self.rng.standard_normal((m, r))
            u_map[name] = u
            z_map[name] = (u @ self._v[name].T) / math.sqrt(r)
        return u_map, z_map

    def step(self, params, eval_fn):
        """Perform one 2-point LOZO step on a 2D array or dict of 2D arrays."""
        if self._single:
            param_map = {"matrix": np.asarray(params, dtype=np.float64)}
            wrapped_eval = lambda d: float(eval_fn(d["matrix"]))
        else:
            param_map = {k: np.asarray(v, dtype=np.float64) for k, v in params.items()}
            wrapped_eval = lambda d: float(eval_fn(d))

        u_map, z_map = self.sample_perturbation()
        plus_map = {k: param_map[k] + self.eps * z_map[k] for k in self.shapes}
        minus_map = {k: param_map[k] - self.eps * z_map[k] for k in self.shapes}
        f_plus = wrapped_eval(plus_map)
        f_minus = wrapped_eval(minus_map)
        g_dir = (f_plus - f_minus) / (2.0 * self.eps)

        updated: dict[str, np.ndarray] = {}
        for name in self.shapes:
            r = self.ranks[name]
            g_u = g_dir * u_map[name]
            self._g_u_accum[name] += g_u
            if self.momentum > 0.0:
                self._m_u[name] = self.momentum * self._m_u[name] + (1.0 - self.momentum) * g_u
                step_u = self._m_u[name]
            else:
                step_u = g_u
            delta = (step_u @ self._v[name].T) / math.sqrt(r)
            updated[name] = param_map[name] - self.lr * delta

        self.step_count += 1
        stats = {
            "f_plus": f_plus,
            "f_minus": f_minus,
            "g_dir": g_dir,
            "v_refreshed": self.step_count > 1 and (self.step_count - 1) % self.nu == 0,
        }
        return (updated["matrix"] if self._single else updated), stats


def latent_serving_audit(score):
    rows = score.get("teacher_latent_rows_peak")
    eligible = score.get("serving_latent_prefix_eligible")
    if type(rows) is not int or rows < 0 or type(eligible) is not bool:
        status = "unverified_worker"
        rows, eligible = None, None
    elif eligible:
        status = "serving_eligible_unverified"
    else:
        status = "teacher_only_latents" if rows else "raw_only"
    return {"teacher_latent_rows_peak": rows, "serving_latent_prefix_eligible": eligible,
            "latent_serving_status": status}


def serving_prefix_nll(score, target_tokens):
    nll = score.get("nll")
    if score.get("teacher_prefix_policy") != "serving" or type(nll) not in (int, float) or not math.isfinite(nll):
        raise ValueError("native worker did not return a finite serving-prefix NLL; rebuild the worker")
    scored_tokens = score.get("tokens")
    if target_tokens <= 0 or type(scored_tokens) is not int or scored_tokens != target_tokens:
        raise ValueError("native worker did not score all serving-prefix target tokens")
    audit = latent_serving_audit(score)
    if audit["latent_serving_status"] in {"unverified_worker", "teacher_only_latents"}:
        raise ValueError("native worker returned an inconsistent serving-prefix latent audit; rebuild the worker")
    return nll


def train(args, source, source_sha, output):
    if GGUFReader is None or dequantize is None:
        raise ImportError(f"native calibration requires gguf ({_GGUF_ERROR})") from _GGUF_ERROR
    chunk, prefix, rank = args.chunk, args.prefix, args.rank
    zo_method = getattr(args, "zo_method", "coordinate") or "coordinate"
    if zo_method not in ("coordinate", "hizoo", "lozo"):
        raise ValueError(f"unsupported zo_method: {zo_method!r}")
    if not (4 <= chunk <= 2048 and chunk % 4 == 0 and 0 <= args.tail < chunk
            and 2 <= prefix <= 32 and 1 <= rank <= 256 and args.steps > 0):
        raise ValueError("invalid native calibration dimensions")
    train_rows, eval_rows = examples(args.train), examples(args.validation)
    if {row["prompt"] for row in train_rows} & {row["prompt"] for row in eval_rows}:
        raise ValueError("the calibration and validation prompts must be distinct")
    training = tokenize(args.worker, source, train_rows, args.calibration_max_tokens, chunk)
    validation = tokenize(args.worker, source, eval_rows, args.calibration_max_tokens, chunk)
    validation_target_tokens = sum(len(row["ids"]) - row["prompt_tokens"] for row in validation)
    table = next(tensor for tensor in GGUFReader(source).tensors if tensor.name == "token_embd.weight")
    width = int(table.shape[0])
    indices = np.linspace(0, len(table.data) - 1, min(512, len(table.data)), dtype=np.int64)
    sample = dequantize(table.data[indices], table.tensor_type)
    scale = math.sqrt(float(np.mean(np.square(sample, dtype=np.float64))))
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("invalid input embedding scale")
    del table, sample
    config = {"chunk_size": chunk, "prefix_tokens": prefix, "rank": rank,
              "prompt_tail_tokens": args.tail, "training_steps": args.steps}
    positions = np.linspace(-1, 1, chunk, dtype=np.float32)
    slots = np.arange(prefix - 1, -1, -1, dtype=np.float32)
    tensors = {
        "chunk_down": np.zeros((rank, 4 * width), dtype=np.float32),
        "chunk_up": np.zeros((width, rank), dtype=np.float32),
        "converter_down": np.zeros((rank, width), dtype=np.float32),
        "converter_up": np.zeros((prefix * width, rank), dtype=np.float32),
        "converter_bias": np.zeros((prefix, width), dtype=np.float32),
        "embedding_rms": np.array([scale], dtype=np.float32),
    }

    def parameters(slope, gain, taper=1.0, overrides=None):
        logits = positions * slope
        weights = np.exp(logits - logits.max())
        gates = (gain * np.power(taper, slots))[:, None]
        merged = {
            **tensors,
            "chunk_weights": weights / weights.sum(dtype=np.float64),
            "converter_gate": np.broadcast_to(gates, (prefix, width)).astype(np.float32),
        }
        if overrides:
            for key, arr in overrides.items():
                merged[key] = np.asarray(arr, dtype=np.float32)
        return merged

    if args.calibration_device not in {"cpu", "cuda"}:
        raise ValueError("native calibration device must be cpu or cuda")
    env = os.environ.copy()
    if args.calibration_device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    threads = min(4, os.cpu_count() or 1)
    command = [str(args.worker.resolve()), "calibrate-portable", str(source),
               str(threads), args.calibration_device]
    with tempfile.TemporaryDirectory() as folder, tempfile.TemporaryFile() as errors:
        path = Path(folder) / "candidate.gguf"
        with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=errors, encoding="utf-8", env=env) as engine:
            validation_audits = {}
            serving_latent_peaks = {}

            def score(point, rows, *, prefix_policy="experimental", overrides=None, cache_key=None):
                path.unlink(missing_ok=True)
                write_sidecar(path, source_sha, config, {}, parameters(*point, overrides=overrides))
                request = {"hierarchy": {**config, "source_sha256": source_sha, "weights": str(path)},
                           "examples": rows, "teacher_prefix_policy": prefix_policy}
                if prefix_policy == "serving":
                    # Native sidecars use generic HierGen profile (no extra
                    # tool/active-turn tokens); match the converter's raw budget.
                    retrieval = getattr(args, "retrieval_tokens", None)
                    request["hierarchy"]["retrieval_tokens"] = 32 if retrieval is None else retrieval
                engine.stdin.write(json.dumps(request) + "\n")
                engine.stdin.flush()
                line = engine.stdout.readline()
                if not line:
                    errors.seek(0)
                    details = errors.read().decode(errors="replace").splitlines()
                    raise ValueError(details[-1] if details else "native calibration worker exited")
                result = json.loads(line)
                if "error" in result:
                    raise ValueError(result["error"])
                key = point if cache_key is None else cache_key
                if prefix_policy == "serving":
                    nll = serving_prefix_nll(result, validation_target_tokens)
                    serving_latent_peaks[key] = result["teacher_latent_rows_peak"]
                    return nll
                if rows is validation:
                    validation_audits[key] = latent_serving_audit(result)
                return result["nll"]

            baseline = (0.0, 1.0, 1.0)
            point = baseline
            best_overrides = None
            try:
                before = score(baseline, validation)
                if not math.isfinite(before):
                    raise ValueError("non-finite held-out calibration metric")
                zero_point = (0.0, 0.0, 1.0)
                zero_val = score(zero_point, validation)
                probe_gains = (0.0, 0.2, 1.0) if args.steps == 1 else (0.0, 0.05, 0.2, 0.5, 1.0)
                best_train = math.inf
                for gain in probe_gains:
                    candidate = (0.0, gain, 1.0)
                    loss = score(candidate, training)
                    if loss < best_train:
                        point, best_train = candidate, loss
                bounds = ((-4.0, 4.0), (0.0, 2.0), (0.25, 1.0))
                if zo_method == "hizoo":
                    zo_lr = float(getattr(args, "zo_lr", 0.05))
                    zo_eps = float(getattr(args, "zo_eps", 1e-2))
                    opt = HiZOOOptimizer(dim=3, lr=zo_lr, eps=zo_eps, bounds=bounds, seed=42)
                    theta = np.array(point, dtype=np.float64)
                    cur_loss = best_train
                    for _ in range(args.steps - 1):
                        theta, _ = opt.step(
                            theta,
                            lambda vec: score((float(vec[0]), float(vec[1]), float(vec[2])), training),
                            f0=cur_loss,
                        )
                        cand = (float(theta[0]), float(theta[1]), float(theta[2]))
                        cur_loss = score(cand, training)
                        if math.isfinite(cur_loss) and cur_loss < best_train:
                            point, best_train = cand, cur_loss
                elif zo_method == "lozo":
                    zo_lr = float(getattr(args, "zo_lr", 0.05))
                    zo_eps = float(getattr(args, "zo_eps", 1e-2))
                    lozo_rank = int(getattr(args, "lozo_rank", 4))
                    lozo_nu = int(getattr(args, "lozo_nu", 20))
                    matrix_keys = ("chunk_down", "chunk_up", "converter_down", "converter_up")
                    mat_shapes = {k: tensors[k].shape for k in matrix_keys}
                    mat_params = {k: tensors[k].astype(np.float64).copy() for k in matrix_keys}
                    opt = LOZOOptimizer(mat_shapes, rank=lozo_rank, nu=lozo_nu,
                                        lr=zo_lr, eps=zo_eps, seed=42)
                    for _ in range(args.steps - 1):
                        mat_params, _ = opt.step(
                            mat_params,
                            lambda mats: score(point, training, overrides=mats),
                        )
                        cur_loss = score(point, training, overrides=mat_params)
                        if math.isfinite(cur_loss) and cur_loss < best_train:
                            best_train = cur_loss
                            best_overrides = {k: v.copy() for k, v in mat_params.items()}
                else:
                    deltas = [0.7, max(0.04, 0.5 * point[1]), 0.25]
                    for step in range(args.steps - 1):
                        axis = step % 3
                        lo, hi = bounds[axis]
                        delta = deltas[axis]
                        if delta < 1e-3:
                            continue
                        base = point
                        improved = False
                        for sign in (-1.0, 1.0):
                            value = min(hi, max(lo, base[axis] + sign * delta))
                            if abs(value - base[axis]) < 1e-6:
                                continue
                            candidate = base[:axis] + (value,) + base[axis + 1:]
                            loss = score(candidate, training)
                            if loss < best_train:
                                point, best_train, improved = candidate, loss, True
                        if not improved:
                            deltas[axis] *= 0.5
                final_key = point
                if best_overrides is not None:
                    final_key = (point, "lozo")
                    after = score(point, validation, overrides=best_overrides, cache_key=final_key)
                elif point == baseline:
                    after = before
                elif point == zero_point:
                    after = zero_val
                else:
                    after = score(point, validation)
                if math.isfinite(zero_val) and (not math.isfinite(after) or zero_val < after):
                    point, after, best_overrides, final_key = zero_point, zero_val, None, zero_point
                if not math.isfinite(after) or after > before:
                    point, after, best_overrides, final_key = baseline, before, None, baseline
                serving_before = score(baseline, validation, prefix_policy="serving")
                serving_candidate = None
                serving_result = "baseline_retained"
                serving_after = serving_before
                if point != baseline or best_overrides is not None:
                    serving_candidate = score(point, validation, prefix_policy="serving",
                                              overrides=best_overrides, cache_key=final_key)
                    if serving_candidate > serving_before:
                        point, after, best_overrides, final_key = baseline, before, None, baseline
                        serving_result = "candidate_rejected"
                    elif serving_candidate < serving_before:
                        serving_after = serving_candidate
                        serving_result = "candidate_improved"
                    else:
                        serving_result = "candidate_tied"
            finally:
                engine.stdin.close()
                try:
                    engine.wait(10)
                except subprocess.TimeoutExpired:
                    engine.kill()
                    engine.wait()
    audit = {"backend": "native", "device": args.calibration_device, "train_examples": len(training),
             "validation_examples": len(validation), "train_examples_used": len(training),
             "validation_nll_initial": before, "validation_nll_final": after,
             "validation_serving_prefix_nll_initial": serving_before,
             "validation_serving_prefix_nll_final": serving_after,
             "validation_serving_prefix_nll_candidate": serving_candidate,
             "validation_serving_prefix_result": serving_result,
             "validation_serving_prefix_target_tokens": validation_target_tokens,
             "validation_serving_prefix_latent_rows_peak_initial": serving_latent_peaks[baseline],
             "validation_serving_prefix_latent_rows_peak_final": serving_latent_peaks[final_key],
             **validation_audits[final_key],
             "pooling_slope": point[0], "prefix_gain": point[1], "prefix_taper": point[2],
             "train_sha256": digest(args.train), "validation_sha256": digest(args.validation)}
    if zo_method != "coordinate":
        audit["zo_method"] = zo_method
    write_sidecar(output, source_sha, config, audit, parameters(*point, overrides=best_overrides))
    return audit
