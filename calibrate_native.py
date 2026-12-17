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
except ImportError:  # pragma: no cover
    GGUFReader = dequantize = None

try:
    from calibration_data import examples, tokenize, write_sidecar
except ImportError:  # pragma: no cover
    examples = tokenize = write_sidecar = None

try:
    from converter import digest
except ImportError:  # pragma: no cover
    digest = None

from calibrate import alternating_diagonal_rrr, woodbury_rrr


def fit_lowrank_from_states(pooled_chunks, target_summaries, parent_hiddens,
                            target_prefixes, rank: int,
                            lam: float = 1e-2, iters: int = 3) -> dict[str, np.ndarray]:
    """Fit full low-rank sidecar matrices in closed form without backprop.

    Uses Ridge-Woodbury RRR for ``(chunk_down, chunk_up)`` and Alternating
    Diagonal-RRR for ``(converter_gate, converter_bias, converter_down, converter_up)``.
    """
    x_chunk = np.asarray(pooled_chunks, dtype=np.float64)
    r_chunk = np.asarray(target_summaries, dtype=np.float64)
    h_parent = np.asarray(parent_hiddens, dtype=np.float64)
    t_prefix = np.asarray(target_prefixes, dtype=np.float64)

    chunk_down, chunk_up = woodbury_rrr(x_chunk, r_chunk, rank=rank, lam=lam)
    gate, bias, conv_down, conv_up = alternating_diagonal_rrr(
        h_parent, t_prefix, rank=rank, lam_g=lam, lam_r=lam, iters=iters,
    )
    return {
        "chunk_down": np.asarray(chunk_down, dtype=np.float32),
        "chunk_up": np.asarray(chunk_up, dtype=np.float32),
        "converter_gate": np.asarray(gate, dtype=np.float32),
        "converter_bias": np.asarray(bias, dtype=np.float32),
        "converter_down": np.asarray(conv_down, dtype=np.float32),
        "converter_up": np.asarray(conv_up, dtype=np.float32),
    }


def _unit_rms_np(x: np.ndarray) -> np.ndarray:
    rms = np.sqrt(np.maximum(np.mean(x * x, axis=-1, keepdims=True), 1e-12))
    return x / rms


def _extract_embedding_targets(source, rows, chunk: int, prefix: int, width: int, scale: float):
    """Build closed-form training pairs from native GGUF token embeddings when worker states are absent."""
    table = next(tensor for tensor in GGUFReader(source).tensors if tensor.name == "token_embd.weight")
    unique_ids = sorted({int(tid) for row in rows for tid in row["ids"][:row["prompt_tokens"]]})
    if not unique_ids:
        return None
    id_to_idx = {tid: i for i, tid in enumerate(unique_ids)}
    emb_rows = dequantize(table.data[np.asarray(unique_ids, dtype=np.int64)], table.tensor_type).astype(np.float64)
    pooled_list, sum_res_list = [], []
    parent_list, pref_list = [], []
    for row in rows:
        offset = row["prompt_tokens"]
        archived = offset - (offset % chunk)
        if archived < chunk:
            continue
        ids = row["ids"][:archived]
        emb = emb_rows[[id_to_idx[int(t)] for t in ids]]
        chunks = emb.reshape(-1, chunk, width)
        pooled = chunks.reshape(-1, 4, chunk // 4, width).mean(axis=2).reshape(-1, 4 * width)
        mean = chunks.mean(axis=1)
        # Target summary: unit-RMS normalized recency-weighted chunk representation.
        recency = np.linspace(0.5, 1.5, chunk, dtype=np.float64)
        recency /= recency.sum()
        target_sum = scale * _unit_rms_np(np.einsum("c,ncd->nd", recency, chunks))
        pooled_list.append(pooled)
        sum_res_list.append(target_sum - mean)

        parent = _unit_rms_np(target_sum[-1:])[0]
        tail_anchor = emb[max(0, archived - prefix):archived]
        if tail_anchor.shape[0] < prefix:
            pad = np.zeros((prefix - tail_anchor.shape[0], width), dtype=np.float64)
            tail_anchor = np.vstack((pad, tail_anchor))
        parent_list.append(parent)
        pref_list.append(tail_anchor / max(scale, 1e-6))
    if not pooled_list or not parent_list:
        return None
    return (
        np.concatenate(pooled_list, axis=0),
        np.concatenate(sum_res_list, axis=0),
        np.stack(parent_list, axis=0),
        np.stack(pref_list, axis=0),
    )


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
    if GGUFReader is None or write_sidecar is None or digest is None:
        raise ImportError("native calibration requires gguf, calibration_data, and converter")
    chunk, prefix, rank = args.chunk, args.prefix, args.rank
    fit_lowrank = bool(getattr(args, "fit_lowrank", False))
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

    lowrank_tensors = None
    if fit_lowrank:
        teacher_states_path = getattr(args, "teacher_states", None)
        if teacher_states_path:
            npz = np.load(teacher_states_path)
            lowrank_tensors = fit_lowrank_from_states(
                npz["pooled_chunks"], npz["target_summaries"],
                npz["parent_hiddens"], npz["target_prefixes"],
                rank=rank,
            )
        else:
            extracted = _extract_embedding_targets(source, training, chunk, prefix, width, scale)
            if extracted is not None:
                lowrank_tensors = fit_lowrank_from_states(*extracted, rank=rank)

    def parameters(slope, gain, taper=1.0, use_lowrank=False):
        logits = positions * slope
        weights = np.exp(logits - logits.max())
        gates = (gain * np.power(taper, slots))[:, None]
        if use_lowrank and lowrank_tensors is not None:
            return {
                "embedding_rms": tensors["embedding_rms"],
                "chunk_weights": weights / weights.sum(dtype=np.float64),
                "chunk_down": lowrank_tensors["chunk_down"],
                "chunk_up": lowrank_tensors["chunk_up"],
                "converter_down": lowrank_tensors["converter_down"],
                "converter_up": lowrank_tensors["converter_up"],
                "converter_bias": lowrank_tensors["converter_bias"],
                "converter_gate": (lowrank_tensors["converter_gate"] * gates).astype(np.float32),
            }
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

            baseline = (0.0, 1.0, 1.0, False)
            point = baseline
            try:
                before = score(baseline, validation)
                if not math.isfinite(before):
                    raise ValueError("non-finite held-out calibration metric")
                zero_point = (0.0, 0.0, 1.0, False)
                zero_val = score(zero_point, validation)
                probe_gains = (0.0, 0.2, 1.0) if args.steps == 1 else (0.0, 0.05, 0.2, 0.5, 1.0)
                best_train = math.inf
                for gain in probe_gains:
                    candidate = (0.0, gain, 1.0, False)
                    loss = score(candidate, training)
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
                        loss = score(candidate, training)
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
                if lowrank_tensors is not None:
                    lr_candidate = (point[0], max(point[1], 0.2), point[2], True)
                    lr_val = score(lr_candidate, validation)
                    if math.isfinite(lr_val) and lr_val < after:
                        point, after = lr_candidate, lr_val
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
             "validation_examples": len(validation), "train_examples_used": len(training),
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
             "fit_lowrank_applied": bool(point[3]),
             "train_sha256": digest(args.train), "validation_sha256": digest(args.validation)}
    write_sidecar(output, source_sha, config, audit, parameters(*point))
    return audit
