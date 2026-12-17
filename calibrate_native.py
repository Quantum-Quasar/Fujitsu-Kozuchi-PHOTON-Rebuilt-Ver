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
except ImportError as _gguf_err:  # pragma: no cover
    GGUFReader = None
    dequantize = None
    _GGUF_IMPORT_ERROR = _gguf_err
else:
    _GGUF_IMPORT_ERROR = None

from calibrate import ActiveCoreSetSampler, row_token_features
try:
    from calibration_data import examples, tokenize, write_sidecar
    from converter import digest
except ImportError as _cal_native_dep_err:  # pragma: no cover
    examples = tokenize = write_sidecar = digest = None
    _CAL_NATIVE_DEP_ERROR = _cal_native_dep_err
else:
    _CAL_NATIVE_DEP_ERROR = None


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


def select_native_coreset(training, coreset_size=None, seed: int = 42):
    """Select a leverage-score ActiveCoreSetSampler subset for native calibration."""
    n_items = len(training)
    if n_items <= 1:
        return list(training), np.arange(n_items, dtype=np.int64), np.ones(n_items, dtype=np.float64), None
    k = min(n_items, int(coreset_size) if coreset_size else max(4, (n_items + 1) // 2))
    sampler = ActiveCoreSetSampler(n_items, features=row_token_features(training), seed=seed)
    indices, weights = sampler.select_subset(k)
    subset = [training[int(i)] for i in indices]
    return subset, indices, weights, sampler


def train(args, source, source_sha, output):
    if GGUFReader is None or dequantize is None:
        raise ImportError(f"native calibration requires gguf ({_GGUF_IMPORT_ERROR})")
    chunk, prefix, rank = args.chunk, args.prefix, args.rank
    if not (4 <= chunk <= 2048 and chunk % 4 == 0 and 0 <= args.tail < chunk
            and 2 <= prefix <= 32 and 1 <= rank <= 256 and args.steps > 0):
        raise ValueError("invalid native calibration dimensions")
    train_rows, eval_rows = examples(args.train), examples(args.validation)
    if {row["prompt"] for row in train_rows} & {row["prompt"] for row in eval_rows}:
        raise ValueError("the calibration and validation prompts must be distinct")
    training = tokenize(args.worker, source, train_rows, args.calibration_max_tokens, chunk)
    validation = tokenize(args.worker, source, eval_rows, args.calibration_max_tokens, chunk)
    active_coreset = bool(getattr(args, "active_coreset", False))
    coreset_size = getattr(args, "coreset_size", None)
    if active_coreset and len(training) > 4:
        active_training, core_idx, _, core_sampler = select_native_coreset(
            training, coreset_size=coreset_size, seed=42,
        )
    else:
        active_training, core_idx, core_sampler = training, None, None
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

    def parameters(slope, gain, taper=1.0):
        logits = positions * slope
        weights = np.exp(logits - logits.max())
        gates = (gain * np.power(taper, slots))[:, None]
        return {
            **tensors,
            "chunk_weights": weights / weights.sum(dtype=np.float64),
            "converter_gate": np.broadcast_to(gates, (prefix, width)).astype(np.float32),
        }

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

            def score(point, rows, *, prefix_policy="experimental"):
                path.unlink(missing_ok=True)
                write_sidecar(path, source_sha, config, {}, parameters(*point))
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
                best_train = math.inf
                for gain in probe_gains:
                    candidate = (0.0, gain, 1.0)
                    loss = score(candidate, active_training)
                    if core_sampler is not None and math.isfinite(loss):
                        core_sampler.update(core_idx, abs(best_train - loss) if math.isfinite(best_train) else 1.0)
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
                        loss = score(candidate, active_training)
                        if core_sampler is not None and math.isfinite(loss):
                            core_sampler.update(core_idx, abs(best_train - loss) / max(delta, 1e-6))
                        if loss < best_train:
                            point, best_train, improved = candidate, loss, True
                    if not improved:
                        deltas[axis] *= 0.5
                if point == baseline:
                    after = before
                elif point == zero_point:
                    after = zero_val
                else:
                    after = score(point, validation)
                if math.isfinite(zero_val) and (not math.isfinite(after) or zero_val < after):
                    point, after = zero_point, zero_val
                if not math.isfinite(after) or after > before:
                    point, after = baseline, before
                serving_before = score(baseline, validation, prefix_policy="serving")
                serving_candidate = None
                serving_result = "baseline_retained"
                serving_after = serving_before
                if point != baseline:
                    serving_candidate = score(point, validation, prefix_policy="serving")
                    if serving_candidate > serving_before:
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
             "validation_examples": len(validation), "train_examples_used": len(active_training),
             "active_coreset": active_coreset,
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
    write_sidecar(output, source_sha, config, audit, parameters(*point))
    return audit
