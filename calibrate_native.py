"""Calibrate HierGen pooling and prefix gains through the native quantized model."""
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

try:
    from gguf import GGUFReader, dequantize
    from calibration_data import examples, tokenize, write_sidecar
    from converter import digest
except ImportError:  # Allow importing pure-NumPy helpers when gguf is unavailable.
    GGUFReader = None
    dequantize = None
    examples = None
    tokenize = None
    write_sidecar = None
    digest = None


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


def build_embedding_subspace(embeddings, subspace_dim, *, seed=42):
    """Build an orthonormal (subspace_dim, width) basis from principal embedding directions."""
    if embeddings is None:
        raise ValueError("embeddings array is required to infer width")
    arr = np.asarray(embeddings, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError("embeddings must be a non-empty 2D array")
    width = arr.shape[1]
    k = max(1, min(int(subspace_dim), width))
    centered = arr - arr.mean(axis=0, keepdims=True)
    _, s, vt = np.linalg.svd(centered, full_matrices=False)
    rank = int(np.sum(s > 1e-12))
    take = min(k, rank)
    basis_parts = [vt[:take]] if take > 0 else []
    if take < k:
        rng = np.random.default_rng(seed)
        rem = k - take
        rand_dirs = rng.standard_normal((width, rem))
        if basis_parts:
            existing = basis_parts[0].T  # (width, take)
            rand_dirs = rand_dirs - existing @ (existing.T @ rand_dirs)
        q, _ = np.linalg.qr(rand_dirs, mode="reduced")
        basis_parts.append(q[:, :rem].T)
    basis = np.vstack(basis_parts)[:k]
    return basis.astype(np.float32)


def subspace_spsa_optimize(
    objective,
    init_bias,
    basis,
    *,
    steps=40,
    lr=0.1,
    eps=0.05,
    seed=42,
    lr_decay=0.97,
    eps_decay=0.101,
    clip_grad=None,
):
    """Optimize converter_bias via two-point SPSA/MeZO in a low-dimensional embedding subspace.

    Parameterizes bias = init_bias + Z @ basis, where Z has shape (prefix, subspace_dim),
    reducing zeroth-order variance from O(prefix * width) to O(prefix * subspace_dim).
    """
    base = np.asarray(init_bias, dtype=np.float64)
    u = np.asarray(basis, dtype=np.float64)
    if base.ndim != 2 or u.ndim != 2 or base.shape[1] != u.shape[1]:
        raise ValueError("init_bias (prefix, width) and basis (subspace_dim, width) shapes must align")
    prefix = base.shape[0]
    subspace_dim = u.shape[0]
    rng = np.random.default_rng(seed)

    z = np.zeros((prefix, subspace_dim), dtype=np.float64)
    initial_loss = float(objective(base.astype(np.float32)))
    best_loss = initial_loss
    best_bias = base.copy()
    evals = 1

    for step in range(int(steps)):
        lr_t = lr * (lr_decay ** step)
        eps_t = eps / ((1.0 + step) ** eps_decay)
        delta = rng.choice((-1.0, 1.0), size=(prefix, subspace_dim))

        bias_plus = base + (z + eps_t * delta) @ u
        bias_minus = base + (z - eps_t * delta) @ u
        l_plus = float(objective(bias_plus.astype(np.float32)))
        l_minus = float(objective(bias_minus.astype(np.float32)))
        evals += 2

        if math.isfinite(l_plus) and l_plus < best_loss:
            best_loss = l_plus
            best_bias = bias_plus.copy()
        if math.isfinite(l_minus) and l_minus < best_loss:
            best_loss = l_minus
            best_bias = bias_minus.copy()
        if not (math.isfinite(l_plus) and math.isfinite(l_minus)):
            continue

        g = (l_plus - l_minus) / (2.0 * eps_t)
        if clip_grad is not None and clip_grad > 0:
            g = max(-clip_grad, min(clip_grad, g))
        z = z - lr_t * g * delta

    final_bias = base + z @ u
    final_loss = float(objective(final_bias.astype(np.float32)))
    evals += 1
    if math.isfinite(final_loss) and final_loss < best_loss:
        best_loss = final_loss
        best_bias = final_bias.copy()

    stats = {
        "initial_loss": initial_loss,
        "final_loss": final_loss,
        "best_loss": best_loss,
        "evals": evals,
        "steps": int(steps),
        "subspace_dim": subspace_dim,
    }
    return best_bias.astype(np.float32), best_loss, stats


def prompt_feature_matrix(rows, embeddings=None, *, dim=64):
    """Build (N, D) feature vectors for tokenized calibration prompts."""
    if not rows:
        return np.zeros((0, dim), dtype=np.float32)
    if embeddings is not None:
        emb = np.asarray(embeddings, dtype=np.float32)
        n_vocab = emb.shape[0]
        feats = []
        for row in rows:
            ids = [i for i in row["ids"][: row.get("prompt_tokens", len(row["ids"]))] if 0 <= i < n_vocab]
            if ids:
                feats.append(emb[ids].mean(axis=0))
            else:
                feats.append(np.zeros(emb.shape[1], dtype=np.float32))
        return np.vstack(feats).astype(np.float32)
    feats = np.zeros((len(rows), dim), dtype=np.float32)
    for r_idx, row in enumerate(rows):
        ids = row["ids"][: row.get("prompt_tokens", len(row["ids"]))]
        for tok in ids:
            feats[r_idx, int(tok) % dim] += 1.0
    return feats


def select_facility_location_coreset(features, budget, *, metric="cosine"):
    """Select a representative subset of indices maximizing the Facility-Location objective."""
    x = np.asarray(features, dtype=np.float64)
    n = x.shape[0]
    if n == 0 or budget <= 0:
        return []
    if budget >= n:
        return list(range(n))

    if metric == "cosine":
        norms = np.linalg.norm(x, axis=1, keepdims=True)
        unit = np.divide(x, np.where(norms > 1e-12, norms, 1.0))
        sim = 0.5 * (1.0 + np.clip(unit @ unit.T, -1.0, 1.0))
    elif metric == "rbf":
        sq = np.sum(x * x, axis=1, keepdims=True)
        dist_sq = np.maximum(0.0, sq + sq.T - 2.0 * (x @ x.T))
        nonzero = dist_sq[dist_sq > 0]
        sigma_sq = float(np.median(nonzero)) if nonzero.size else 1.0
        sim = np.exp(-dist_sq / (2.0 * max(sigma_sq, 1e-12)))
    else:
        raise ValueError(f"unsupported facility-location metric: {metric}")

    best_sim = np.zeros(n, dtype=np.float64)
    selected = []
    selected_mask = np.zeros(n, dtype=bool)
    for _ in range(int(budget)):
        gains = np.maximum(0.0, sim - best_sim[:, None]).sum(axis=0)
        gains[selected_mask] = -1.0
        choice = int(np.argmax(gains))
        selected.append(choice)
        selected_mask[choice] = True
        best_sim = np.maximum(best_sim, sim[:, choice])
    return selected


def empirical_bernstein_race(
    candidates,
    eval_fn,
    n_items,
    *,
    delta=0.05,
    min_samples=4,
    batch_size=1,
    value_range=None,
):
    """Prune dominated candidates early using Empirical-Bernstein confidence bounds.

    Parameters
    ----------
    candidates : sequence
        Candidate configurations (arms) to compare.
    eval_fn : callable
        ``eval_fn(candidate, item_index) -> float`` returning loss on item ``item_index``.
    n_items : int
        Total number of items available for evaluation.
    delta : float
        Failure probability across the race (default 0.05).
    min_samples : int
        Minimum items evaluated per active arm before pruning begins.
    batch_size : int
        Number of items evaluated per active arm in each racing round.
    value_range : float or None
        Known range ``b - a`` of item losses; if None, estimated from observed samples.
    """
    arms = list(candidates)
    k = len(arms)
    if k == 0 or n_items <= 0:
        raise ValueError("empirical_bernstein_race requires at least one candidate and one item")
    if k == 1:
        vals = [float(eval_fn(arms[0], i)) for i in range(n_items)]
        mean = float(np.mean(vals))
        return arms[0], {
            "best_mean": mean,
            "total_evals": n_items,
            "full_evals": n_items,
            "eval_reduction": 0.0,
            "pruned_arms": [],
            "means": {0: mean},
        }

    step = max(1, int(batch_size))
    n_rounds = max(1, math.ceil(n_items / step))
    delta_prime = max(1e-12, float(delta) / (k * n_rounds))
    log_term = math.log(3.0 / delta_prime)

    active = list(range(k))
    samples = {idx: [] for idx in range(k)}
    pruned = []
    total_evals = 0
    obs_min = math.inf
    obs_max = -math.inf

    for start in range(0, n_items, step):
        end = min(n_items, start + step)
        for idx in active:
            cand = arms[idx]
            for item_i in range(start, end):
                val = float(eval_fn(cand, item_i))
                samples[idx].append(val)
                total_evals += 1
                if math.isfinite(val):
                    if val < obs_min:
                        obs_min = val
                    if val > obs_max:
                        obs_max = val

        t = end
        if len(active) <= 1:
            break
        if t < max(2, int(min_samples)):
            continue

        fpc = math.sqrt(max(0.0, 1.0 - t / float(n_items))) if t < n_items else 0.0
        leader = min(active, key=lambda i: float(np.mean(samples[i])))
        leader_arr = np.asarray(samples[leader], dtype=np.float64)

        survivors = [leader]
        for idx in active:
            if idx == leader:
                continue
            arr = np.asarray(samples[idx], dtype=np.float64)
            diff = arr - leader_arr
            mean_diff = float(diff.mean())
            if t >= n_items:
                rad = 0.0
            else:
                var_diff = float(diff.var(ddof=1))
                r_diff = (
                    float(value_range)
                    if value_range is not None
                    else max(1e-6, float(diff.max() - diff.min()))
                )
                rad = fpc * (
                    math.sqrt(2.0 * var_diff * log_term / t)
                    + (7.0 * r_diff * log_term) / (3.0 * (t - 1))
                )
            if mean_diff - rad > 0.0:
                pruned.append((arms[idx], t, float(arr.mean())))
            else:
                survivors.append(idx)
        active = survivors
        if len(active) == 1:
            break

    means = {idx: float(np.mean(samples[idx])) for idx in range(k)}
    best_idx = min(active, key=lambda i: means[i])
    full_evals = k * n_items
    stats = {
        "best_mean": means[best_idx],
        "total_evals": total_evals,
        "full_evals": full_evals,
        "eval_reduction": 1.0 - (total_evals / float(full_evals)),
        "pruned_arms": pruned,
        "means": means,
    }
    return arms[best_idx], stats


def train(args, source, source_sha, output):
    global GGUFReader, dequantize, examples, tokenize, write_sidecar, digest
    if GGUFReader is None or dequantize is None:
        from gguf import GGUFReader as _GGUFReader, dequantize as _dequantize
        if GGUFReader is None:
            GGUFReader = _GGUFReader
        if dequantize is None:
            dequantize = _dequantize
    if examples is None or tokenize is None or write_sidecar is None:
        from calibration_data import examples as _examples, tokenize as _tokenize, write_sidecar as _write_sidecar
        if examples is None:
            examples = _examples
        if tokenize is None:
            tokenize = _tokenize
        if write_sidecar is None:
            write_sidecar = _write_sidecar
    if digest is None:
        from converter import digest as _digest
        digest = _digest

    chunk, prefix, rank = args.chunk, args.prefix, args.rank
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
    subspace_dim = int(getattr(args, "subspace_dim", min(16, width, len(sample))))
    spsa_steps = int(getattr(args, "spsa_steps", 0))
    basis = build_embedding_subspace(sample, subspace_dim) if spsa_steps > 0 else None
    del table, sample

    coreset_size = getattr(args, "coreset_size", None)
    if coreset_size is not None and 0 < int(coreset_size) < len(training):
        coreset_indices = select_facility_location_coreset(
            prompt_feature_matrix(training), int(coreset_size)
        )
        train_subset = [training[i] for i in coreset_indices]
    else:
        coreset_indices = None
        train_subset = training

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

    def parameters(slope, gain, taper=1.0, bias_override=None):
        logits = positions * slope
        weights = np.exp(logits - logits.max())
        gates = (gain * np.power(taper, slots))[:, None]
        out = {
            **tensors,
            "chunk_weights": weights / weights.sum(dtype=np.float64),
            "converter_gate": np.broadcast_to(gates, (prefix, width)).astype(np.float32),
        }
        if bias_override is not None:
            out["converter_bias"] = np.asarray(bias_override, dtype=np.float32)
        return out

    if args.calibration_device not in {"cpu", "cuda"}:
        raise ValueError("native calibration device must be cpu or cuda")
    env = os.environ.copy()
    if args.calibration_device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    threads = min(4, os.cpu_count() or 1)
    command = [str(args.worker.resolve()), "calibrate-portable", str(source),
               str(threads), args.calibration_device]
    racing_stats = None
    spsa_stats = None
    with tempfile.TemporaryDirectory() as folder, tempfile.TemporaryFile() as errors:
        path = Path(folder) / "candidate.gguf"
        with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=errors, encoding="utf-8", env=env) as engine:
            validation_audits = {}
            serving_latent_peaks = {}

            def score(point, rows, *, prefix_policy="experimental", bias_override=None):
                path.unlink(missing_ok=True)
                write_sidecar(path, source_sha, config, {}, parameters(*point, bias_override=bias_override))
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
                if prefix_policy == "serving":
                    nll = serving_prefix_nll(result, validation_target_tokens)
                    serving_latent_peaks[point] = result["teacher_latent_rows_peak"]
                    return nll
                if rows is validation:
                    validation_audits[point] = latent_serving_audit(result)
                return result["nll"]

            baseline = (0.0, 1.0, 1.0)
            point = baseline
            try:
                before = score(baseline, validation)
                if not math.isfinite(before):
                    raise ValueError("non-finite held-out calibration metric")
                zero_point = (0.0, 0.0, 1.0)
                zero_val = score(zero_point, validation)
                probe_gains = (0.0, 0.2, 1.0) if args.steps == 1 else (0.0, 0.05, 0.2, 0.5, 1.0)
                use_racing = bool(getattr(args, "use_racing", True)) and len(train_subset) >= 8
                if use_racing:
                    candidates = [(0.0, g, 1.0) for g in probe_gains]
                    point, racing_stats = empirical_bernstein_race(
                        candidates,
                        lambda cand, idx: score(cand, [train_subset[idx]]),
                        len(train_subset),
                    )
                    best_train = racing_stats["best_mean"]
                else:
                    best_train = math.inf
                    for gain in probe_gains:
                        candidate = (0.0, gain, 1.0)
                        loss = score(candidate, train_subset)
                        if loss < best_train:
                            point, best_train = candidate, loss
                bounds = ((-4.0, 4.0), (0.0, 2.0), (0.25, 1.0))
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
                        loss = score(candidate, train_subset)
                        if loss < best_train:
                            point, best_train, improved = candidate, loss, True
                    if not improved:
                        deltas[axis] *= 0.5

                if spsa_steps > 0 and basis is not None:
                    best_bias, _, spsa_stats = subspace_spsa_optimize(
                        lambda b: score(point, train_subset, bias_override=b),
                        tensors["converter_bias"],
                        basis,
                        steps=spsa_steps,
                        lr=float(getattr(args, "spsa_lr", 0.05)),
                        eps=float(getattr(args, "spsa_eps", 0.02)),
                    )
                    val_with_bias = score(point, validation, bias_override=best_bias)
                    if math.isfinite(val_with_bias):
                        val_without_bias = before if point == baseline else (
                            zero_val if point == zero_point else score(point, validation)
                        )
                        if val_with_bias < val_without_bias:
                            tensors["converter_bias"] = best_bias

                if point == baseline and not np.any(tensors["converter_bias"]):
                    after = before
                elif point == zero_point and not np.any(tensors["converter_bias"]):
                    after = zero_val
                else:
                    after = score(point, validation)
                if math.isfinite(zero_val) and (not math.isfinite(after) or zero_val < after):
                    tensors["converter_bias"].fill(0.0)
                    point, after = zero_point, zero_val
                if not math.isfinite(after) or after > before:
                    tensors["converter_bias"].fill(0.0)
                    point, after = baseline, before
                serving_before = score(baseline, validation, prefix_policy="serving")
                serving_candidate = None
                serving_result = "baseline_retained"
                serving_after = serving_before
                if point != baseline or np.any(tensors["converter_bias"]):
                    serving_candidate = score(point, validation, prefix_policy="serving")
                    if serving_candidate > serving_before:
                        tensors["converter_bias"].fill(0.0)
                        point, after = baseline, before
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
             "validation_examples": len(validation), "train_examples_used": len(train_subset),
             "validation_nll_initial": before, "validation_nll_final": after,
             "validation_serving_prefix_nll_initial": serving_before,
             "validation_serving_prefix_nll_final": serving_after,
             "validation_serving_prefix_nll_candidate": serving_candidate,
             "validation_serving_prefix_result": serving_result,
             "validation_serving_prefix_target_tokens": validation_target_tokens,
             "validation_serving_prefix_latent_rows_peak_initial": serving_latent_peaks[baseline],
             "validation_serving_prefix_latent_rows_peak_final": serving_latent_peaks[point],
             **validation_audits[point],
             "pooling_slope": point[0], "prefix_gain": point[1], "prefix_taper": point[2],
             "train_sha256": digest(args.train), "validation_sha256": digest(args.validation)}
    if coreset_indices is not None:
        audit["coreset_indices"] = coreset_indices
    if racing_stats is not None:
        audit["racing_eval_reduction"] = racing_stats["eval_reduction"]
    if spsa_stats is not None:
        audit["spsa_steps"] = spsa_stats["steps"]
        audit["spsa_subspace_dim"] = spsa_stats["subspace_dim"]
    write_sidecar(output, source_sha, config, audit, parameters(*point))
    return audit
