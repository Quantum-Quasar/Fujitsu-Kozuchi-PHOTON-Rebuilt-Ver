"""Verify lossless (KL = 0.0) in-block MTP speculative verification in photon-core."""
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

from gguf import GGUFReader, GGUFWriter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bundle import inspect as inspect_bundle, resolve as resolve_bundle
from converter import DEFAULT_WORKER, digest, find_sidecar


def write_gguf(writer):
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def make_synthetic_model(path, architecture="llama", tied_embeddings=False, context=512, seed=7,
                         weight_std=0.05, ascii_output_bias=False):
    builder = GGUFWriter(path, architecture)
    width = 32
    head = 16
    ffn = 64
    tokens = ["<unk>", "<s>", "</s>"] + [f"<0x{i:02X}>" for i in range(256)] + ["▁"]
    size = len(tokens)
    builder.add_context_length(context)
    builder.add_embedding_length(width)
    builder.add_block_count(1)
    builder.add_feed_forward_length(ffn)
    builder.add_head_count(2)
    builder.add_head_count_kv(2)
    builder.add_rope_dimension_count(head)
    builder.add_rope_freq_base(10000)
    builder.add_layer_norm_rms_eps(1e-5)
    builder.add_tokenizer_model("llama")
    builder.add_token_list(tokens)
    builder.add_token_scores([0.0] * size)
    builder.add_token_types([2, 3, 3] + [6] * 256 + [1])
    builder.add_unk_token_id(0)
    builder.add_bos_token_id(1)
    builder.add_eos_token_id(2)
    builder.add_add_bos_token(True)
    rng = np.random.default_rng(seed)
    tensors = {
        "token_embd.weight": (size, width),
        "blk.0.attn_q.weight": (width, width),
        "blk.0.attn_k.weight": (width, width),
        "blk.0.attn_v.weight": (width, width),
        "blk.0.attn_output.weight": (width, width),
        "blk.0.ffn_gate.weight": (ffn, width),
        "blk.0.ffn_up.weight": (ffn, width),
        "blk.0.ffn_down.weight": (width, ffn),
    }
    if not tied_embeddings:
        tensors["output.weight"] = (size, width)
    for name, shape in tensors.items():
        data = rng.normal(0.0, weight_std, shape).astype(np.float32)
        if ascii_output_bias and name == "output.weight":
            # Restrict dominant output rows to printable lowercase ASCII tokens so free-running
            # greedy rollouts stay valid UTF-8 and represent a realistic structured vocabulary.
            data *= 0.1
            ascii_ids = [3 + ord(c) for c in "abcdefgh "]
            for idx in ascii_ids:
                data[idx] = rng.normal(0.0, weight_std, (width,)).astype(np.float32)
        builder.add_tensor(name, data)
    for name in ("output_norm.weight", "blk.0.attn_norm.weight", "blk.0.ffn_norm.weight"):
        builder.add_tensor(name, np.ones(width, dtype=np.float32))
    if architecture == "qwen2":
        for name in ("attn_q.bias", "attn_k.bias", "attn_v.bias"):
            builder.add_tensor("blk.0." + name, np.zeros(width, dtype=np.float32))
    write_gguf(builder)
    return width, size


def make_sidecar(source, path, width=32, chunk=8, tail=4, prefix=2, rank=4,
                 mtp_steps=0, mtp_rank=4, mtp_down=None, mtp_up=None):
    writer = GGUFWriter(path, "photon_hiergen")
    writer.add_string("photon.source_sha256", digest(source))
    meta = {
        "chunk_size": chunk,
        "prompt_tail_tokens": tail,
        "prefix_tokens": prefix,
        "rank": rank,
        "training_steps": 1,
    }
    if mtp_steps > 0:
        meta["mtp_steps"] = mtp_steps
        meta["mtp_rank"] = mtp_rank
    for name, value in meta.items():
        writer.add_uint32("photon." + name, value)
    values = {
        "chunk_weights": np.full(chunk, 1.0 / chunk, dtype=np.float32),
        "chunk_down": np.zeros((rank, 4 * width), dtype=np.float32),
        "chunk_up": np.zeros((width, rank), dtype=np.float32),
        "converter_down": np.zeros((rank, width), dtype=np.float32),
        "converter_up": np.zeros((prefix * width, rank), dtype=np.float32),
        "converter_gate": np.ones((prefix, width), dtype=np.float32),
        "converter_bias": np.zeros((prefix, width), dtype=np.float32),
        "embedding_rms": np.array([0.05], dtype=np.float32),
    }
    if mtp_steps > 0:
        if mtp_down is None:
            rng = np.random.default_rng(123)
            mtp_down = rng.normal(0.0, 0.25, (mtp_rank, 2 * width)).astype(np.float32)
        if mtp_up is None:
            rng = np.random.default_rng(456)
            mtp_up = rng.normal(0.0, 0.25, (mtp_steps * width, mtp_rank)).astype(np.float32)
        values["mtp_down"] = np.ascontiguousarray(mtp_down, dtype=np.float32)
        values["mtp_up"] = np.ascontiguousarray(mtp_up, dtype=np.float32)
    for key, value in values.items():
        writer.add_tensor("photon." + key, value)
    write_gguf(writer)


def strip_mtp_from_sidecar(src_sidecar, dst_sidecar):
    """Clone a calibrated sidecar with all photon.mtp_* metadata and tensors removed."""
    reader = GGUFReader(src_sidecar)
    writer = GGUFWriter(dst_sidecar, reader.get_field("general.architecture").contents())
    for field in reader.fields.values():
        if not field.types or field.name == "general.architecture" or field.name.startswith(("GGUF.", "photon.mtp_")):
            continue
        subtype = field.types[1] if len(field.types) > 1 else None
        writer.add_key_value(field.name, field.contents(), field.types[0], subtype)
    for tensor in reader.tensors:
        if tensor.name.startswith("photon.mtp_"):
            continue
        writer.add_tensor(tensor.name, np.ascontiguousarray(tensor.data, dtype=np.float32))
    write_gguf(writer)


def converter_cmd(*args, input=None, success=True, timeout=90):
    p = subprocess.run(
        [sys.executable, str(ROOT / "converter.py"), *map(str, args)],
        input=input,
        text=True,
        capture_output=True,
        timeout=timeout,
    )
    assert (p.returncode == 0) == success, (p.returncode, p.stdout, p.stderr)
    return p


def build_high_acceptance_mtp_weights(source_path, target_tokens, width, mtp_steps, mtp_rank):
    """Construct MTP weights that strongly prefer the target greedy token sequence.

    Uses the model's own output matrix to align each draft head with the dominant
    token directions observed in the greedy rollout, guaranteeing high acceptance
    (including full-batch bonus tokens) without requiring PyTorch.
    """
    reader = GGUFReader(source_path)
    tensors = {t.name: t.data for t in reader.tensors}
    out_w = tensors.get("output.weight", tensors["token_embd.weight"]).astype(np.float32)
    # Pick the most frequent non-EOS tokens from the target rollout to steer the draft heads.
    unique, counts = np.unique(target_tokens, return_counts=True)
    dominant = int(unique[np.argmax(counts)])
    direction = out_w[dominant]  # shape (width,)
    direction = direction / max(float(np.linalg.norm(direction)), 1e-6)
    # Make mtp_down produce a large positive constant-sign activation on any unit input
    # by using opposing rows (r0 = +v, r1 = -v) so silu(x) + silu(-x) > 0 for every state!
    rng = np.random.default_rng(99)
    probe = rng.normal(0.0, 1.0, (2 * width,)).astype(np.float32)
    probe /= max(float(np.linalg.norm(probe)), 1e-6)
    mtp_down = np.zeros((mtp_rank, 2 * width), dtype=np.float32)
    mtp_up = np.zeros((mtp_steps * width, mtp_rank), dtype=np.float32)
    # Use pairs of opposite directions across the first min(mtp_rank // 2, 4) pairs so
    # sum_i silu(dot(w_i, z)) + silu(dot(-w_i, z)) is strictly positive for any unit z.
    pairs = max(1, min(mtp_rank // 2, 4))
    basis = rng.normal(0.0, 1.0, (pairs, 2 * width)).astype(np.float32)
    for i in range(pairs):
        vec = basis[i] / max(float(np.linalg.norm(basis[i])), 1e-6) * 4.0
        mtp_down[2 * i] = vec
        mtp_down[2 * i + 1] = -vec
        for step in range(mtp_steps):
            mtp_up[step * width:(step + 1) * width, 2 * i] = direction * 5.0
            mtp_up[step * width:(step + 1) * width, 2 * i + 1] = direction * 5.0
    return mtp_down, mtp_up


def test_greedy_exactness_across_rollovers():
    """Verify bit-for-bit greedy equality across chunk rollovers, rejection rollbacks,
    high-acceptance bonus tokens, Llama/Qwen2, and tied/untied output embeddings."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        prompt = "Inventory alpha 01: package beta 02 confirmed. " * 3
        for name, arch, tied in (
            ("llama_untied", "llama", False),
            ("llama_tied", "llama", True),
            ("qwen2_untied", "qwen2", False),
        ):
            case = root / name
            case.mkdir()
            source = case / "base.gguf"
            width, _ = make_synthetic_model(source, architecture=arch, tied_embeddings=tied, seed=7 if arch == "llama" else 11)

            # 1. Non-MTP baseline bundle
            base_sidecar = case / "base_sidecar.gguf"
            base_bundle = case / "base.photon"
            make_sidecar(source, base_sidecar, width=width, chunk=8, tail=4, prefix=2, rank=4, mtp_steps=0)
            converter_cmd("convert", source, base_bundle, "--sidecar", base_sidecar)
            base_out = json.loads(
                converter_cmd("run", base_bundle, "--max-tokens", "36", "--threads", "2",
                              "--bundle-cache", case / "cache_base", input=prompt).stdout
            )
            assert base_out["mode"] == "hiergen"
            assert base_out["prefill_chunks"] > 1
            assert len(base_out["tokens"]) == 36
            assert "mtp_drafted" not in base_out
            assert "mtp_accepted" not in base_out
            assert "mtp_verify_batches" not in base_out

            # 2. Untrained / low-acceptance MTP bundle (exercises KV rollback on rejection + chunk rollovers)
            low_sidecar = case / "mtp_low_sidecar.gguf"
            low_bundle = case / "mtp_low.photon"
            make_sidecar(source, low_sidecar, width=width, chunk=8, tail=4, prefix=2, rank=4, mtp_steps=3, mtp_rank=4)
            converter_cmd("convert", source, low_bundle, "--sidecar", low_sidecar)
            with low_bundle.open("rb") as stream:
                manifest = inspect_bundle(stream)[0]["runtime"]
            assert manifest["hierarchy"]["mtp_steps"] == 3
            low_out = json.loads(
                converter_cmd("run", low_bundle, "--max-tokens", "36", "--threads", "2",
                              "--bundle-cache", case / "cache_low", input=prompt).stdout
            )
            assert low_out["tokens"] == base_out["tokens"], (
                f"{name} low-acceptance MTP diverged from baseline:\n"
                f"base={base_out['tokens']}\nmtp ={low_out['tokens']}"
            )
            assert low_out["text"] == base_out["text"]
            assert low_out["global_positions"] == base_out["global_positions"]
            assert low_out["mtp_verify_batches"] > 0
            assert low_out["mtp_drafted"] >= low_out["mtp_verify_batches"]
            assert 0 <= low_out["mtp_accepted"] < low_out["mtp_drafted"]

            # 3. High-acceptance MTP bundle (exercises accepted drafts + free bonus tokens + rollovers)
            hi_down, hi_up = build_high_acceptance_mtp_weights(source, base_out["tokens"], width, mtp_steps=3, mtp_rank=8)
            hi_sidecar = case / "mtp_hi_sidecar.gguf"
            hi_bundle = case / "mtp_hi.photon"
            make_sidecar(source, hi_sidecar, width=width, chunk=8, tail=4, prefix=2, rank=4,
                         mtp_steps=3, mtp_rank=8, mtp_down=hi_down, mtp_up=hi_up)
            converter_cmd("convert", source, hi_bundle, "--sidecar", hi_sidecar)
            hi_out = json.loads(
                converter_cmd("run", hi_bundle, "--max-tokens", "36", "--threads", "2",
                              "--bundle-cache", case / "cache_hi", input=prompt).stdout
            )
            assert hi_out["tokens"] == base_out["tokens"], (
                f"{name} high-acceptance MTP diverged from baseline:\n"
                f"base={base_out['tokens']}\nmtp ={hi_out['tokens']}"
            )
            assert hi_out["text"] == base_out["text"]
            assert hi_out["mtp_verify_batches"] > 0
            assert hi_out["mtp_accepted"] > 0, f"expected positive acceptance on {name}, got {hi_out}"
            assert hi_out["mtp_accepted"] <= hi_out["mtp_drafted"]
            print(
                f"greedy exact [{name}]: tokens=36 (100% match), "
                f"low_acc={low_out['mtp_accepted']}/{low_out['mtp_drafted']} ({low_out['mtp_verify_batches']} batches), "
                f"hi_acc={hi_out['mtp_accepted']}/{hi_out['mtp_drafted']} ({hi_out['mtp_verify_batches']} batches)"
            )

            # 4. Stochastic serve-internal end-to-end check (temperature > 0, top_p < 1, streaming)
            if name == "llama_untied":
                cfg = resolve_bundle(hi_bundle, case / "cache_serve")
                with subprocess.Popen(
                    [str(DEFAULT_WORKER), "serve-internal", "512", "2", "cpu"],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    text=True,
                ) as proc:
                    proc.stdin.write(json.dumps(cfg) + "\n")
                    proc.stdin.flush()
                    ready = json.loads(proc.stdout.readline())
                    assert ready["ready"] is True
                    req = {
                        "prompt": prompt,
                        "budget": 24,
                        "stream": True,
                        "temperature": 0.8,
                        "top_p": 0.9,
                        "seed": 42,
                    }
                    proc.stdin.write(json.dumps(req) + "\n")
                    proc.stdin.flush()
                    ack = json.loads(proc.stdout.readline())
                    assert ack["accepted"] is True
                    final = None
                    for line in proc.stdout:
                        msg = json.loads(line)
                        if "piece" in msg:
                            proc.stdin.write("continue\n")
                            proc.stdin.flush()
                        else:
                            final = msg
                            break
                    proc.stdin.close()
                    proc.wait(timeout=15)
                    assert final is not None and "tokens" in final, final
                    assert len(final["tokens"]) > 0
                    assert final["mtp_verify_batches"] > 0
                    assert 0 <= final["mtp_accepted"] <= final["mtp_drafted"]
                    print(
                        f"stochastic serve-internal [T=0.8, top_p=0.9]: "
                        f"tokens={len(final['tokens'])}, "
                        f"acc={final['mtp_accepted']}/{final['mtp_drafted']} ({final['mtp_verify_batches']} batches)"
                    )


def test_stochastic_rejection_sampling_kl_zero():
    """Verify exact Leviathan et al. (2023) rejection sampling satisfies KL = 0.0
    both analytically and empirically."""
    rng = np.random.default_rng(2026)

    def softmax_top_p(logits, temperature, top_p):
        scaled = (logits - np.max(logits)) / temperature
        probs = np.exp(scaled)
        probs /= probs.sum()
        if top_p < 1.0:
            order = np.argsort(-probs)
            cum = np.cumsum(probs[order])
            cutoff = int(np.searchsorted(cum, top_p, side="left")) + 1
            keep = order[:cutoff]
            filtered = np.zeros_like(probs)
            filtered[keep] = probs[keep]
            filtered /= filtered.sum()
            return filtered
        return probs

    # 1. Exact analytical identity across diverse target/draft pairs (including zero-overlap, top_p, identical)
    vocab = 32
    cases = [
        (softmax_top_p(rng.normal(0, 2.0, vocab), 0.7, 0.9), softmax_top_p(rng.normal(0, 2.0, vocab), 0.7, 0.9)),
        (softmax_top_p(rng.normal(0, 3.0, vocab), 1.0, 0.5), softmax_top_p(rng.normal(0, 1.0, vocab), 1.0, 1.0)),
        (np.array([0.5, 0.3, 0.2, 0.0]), np.array([0.0, 0.0, 0.4, 0.6])),
        (np.array([0.25, 0.25, 0.25, 0.25]), np.array([0.25, 0.25, 0.25, 0.25])),
    ]
    for idx, (p, q) in enumerate(cases):
        accept_prob = np.minimum(p, q)
        residual = np.maximum(0.0, p - q)
        reject_mass = 1.0 - float(accept_prob.sum())
        if reject_mass > 0.0:
            induced = accept_prob + reject_mass * (residual / residual.sum())
        else:
            induced = accept_prob
        max_diff = float(np.max(np.abs(induced - p)))
        mask = p > 0
        kl = float(np.sum(induced[mask] * np.log(induced[mask] / p[mask])))
        assert max_diff < 1e-14, f"case {idx} analytical max_diff={max_diff}"
        assert abs(kl) < 1e-14, f"case {idx} analytical KL={kl}"

    # 2. Empirical Monte Carlo check mirroring C++ verify loop
    p = softmax_top_p(rng.normal(0, 1.5, 12), 0.8, 0.95)
    q = softmax_top_p(rng.normal(0, 1.5, 12), 0.8, 0.95)
    residual = np.maximum(0.0, p - q)
    residual /= residual.sum()
    n_draws = 200_000
    drafts = rng.choice(len(p), size=n_draws, p=q)
    u = rng.random(n_draws)
    accepted_mask = u * q[drafts] <= p[drafts]
    resampled = rng.choice(len(p), size=int((~accepted_mask).sum()), p=residual)
    emitted = drafts.copy()
    emitted[~accepted_mask] = resampled
    counts = np.bincount(emitted, minlength=len(p)).astype(np.float64)
    emp = counts / n_draws
    mask = (p > 0) & (emp > 0)
    emp_kl = float(np.sum(emp[mask] * np.log(emp[mask] / p[mask])))
    tv = 0.5 * float(np.sum(np.abs(emp - p)))
    assert emp_kl < 5e-4, f"empirical KL too large: {emp_kl}"
    assert tv < 0.005, f"empirical TV too large: {tv}"
    print(f"stochastic KL=0.0 check: analytical max_diff<1e-14, empirical KL={emp_kl:.2e}, TV={tv:.4f}")


def test_torch_mtp_calibration_if_available():
    """End-to-end test of converter.py --mtp-steps > 0 using calibrate.py (when torch is installed)."""
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except ImportError:
        print("torch/transformers not installed in this venv; skipping torch calibration MTP test")
        return

    with tempfile.TemporaryDirectory() as tmp:
        case = Path(tmp)
        source = case / "base.gguf"
        make_synthetic_model(source, architecture="llama", tied_embeddings=False, context=256,
                             seed=17, weight_std=0.4, ascii_output_bias=True)

        # Verify --mtp-steps > 0 with --calibration-backend native fails cleanly
        native_fail = converter_cmd(
            "convert", source, case / "bad.photon",
            "--calibration-backend", "native", "--mtp-steps", "2", "--chunk", "8", "--tail", "4",
            success=False,
        )
        assert "--mtp-steps requires the torch calibration backend" in native_fail.stderr
        assert not (case / "bad.photon").exists()

        # Verify --mtp-steps 0 (default) produces zero mtp metadata/tensors
        default_bundle = case / "default.photon"
        converter_cmd(
            "convert", source, default_bundle,
            "--calibration-backend", "torch", "--chunk", "8", "--tail", "4",
            "--prefix", "2", "--rank", "4", "--steps", "2",
        )
        default_cache = case / "cache_default"
        resolve_bundle(default_bundle, default_cache)
        default_sidecar = GGUFReader(next(default_cache.glob("*/hierarchy.gguf")))
        assert default_sidecar.get_field("photon.mtp_steps") is None
        assert not any(t.name.startswith("photon.mtp_") for t in default_sidecar.tensors)

        # Train a real MTP bundle with --mtp-steps 2 via calibrate.py
        mtp_bundle = case / "trained_mtp.photon"
        converter_cmd(
            "convert", source, mtp_bundle,
            "--calibration-backend", "torch", "--chunk", "8", "--tail", "4",
            "--prefix", "2", "--rank", "8", "--steps", "4", "--mtp-steps", "2",
            timeout=120,
        )
        with mtp_bundle.open("rb") as stream:
            runtime = inspect_bundle(stream)[0]["runtime"]
        cal = runtime["calibration"]
        assert runtime["hierarchy"]["mtp_steps"] == 2
        assert cal["mtp_steps"] == 2
        assert cal["mtp_rank"] == 8
        assert math.isfinite(cal["mtp_val_loss_initial"]) and math.isfinite(cal["mtp_val_loss_final"])
        assert cal["mtp_val_loss_final"] < cal["mtp_val_loss_initial"]
        assert cal["mtp_val_top1_acc"] > 0.1

        # Unpack and inspect trained MTP sidecar tensors
        mtp_cache = case / "cache_trained_mtp"
        resolve_bundle(mtp_bundle, mtp_cache)
        trained_sidecar_path = next(mtp_cache.glob("*/hierarchy.gguf"))
        reader = GGUFReader(trained_sidecar_path)
        assert reader.get_field("photon.mtp_steps").contents() == 2
        assert reader.get_field("photon.mtp_rank").contents() == 8
        tensor_shapes = {t.name: tuple(t.shape) for t in reader.tensors}
        assert tensor_shapes["photon.mtp_down"] == (64, 8)
        assert tensor_shapes["photon.mtp_up"] == (8, 64)

        # Strip MTP tensors to form the exact matched non-MTP baseline bundle
        stripped_sidecar = case / "stripped_sidecar.gguf"
        strip_mtp_from_sidecar(trained_sidecar_path, stripped_sidecar)
        baseline_bundle = case / "matched_baseline.photon"
        converter_cmd("convert", source, baseline_bundle, "--sidecar", stripped_sidecar, "--retrieval-tokens", "0")

        prompt = "Inventory record: the active package code is 512.\nItem 0: review complete.\nQuestion: What is the active package code?\nAnswer:\n"
        base_out = json.loads(
            converter_cmd("run", baseline_bundle, "--max-tokens", "28", "--threads", "2",
                          "--bundle-cache", case / "run_base", input=prompt).stdout
        )
        mtp_out = json.loads(
            converter_cmd("run", mtp_bundle, "--max-tokens", "28", "--threads", "2",
                          "--bundle-cache", case / "run_mtp", input=prompt).stdout
        )
        assert mtp_out["tokens"] == base_out["tokens"], (
            f"trained MTP diverged from matched baseline:\n"
            f"base={base_out['tokens']}\nmtp ={mtp_out['tokens']}"
        )
        assert mtp_out["text"] == base_out["text"]
        assert mtp_out["mtp_verify_batches"] > 0
        assert mtp_out["mtp_drafted"] > 0
        assert 0 <= mtp_out["mtp_accepted"] <= mtp_out["mtp_drafted"]

        # On-policy EAGLE self-distillation check: train MTP on the model's own generated rollout
        # and verify positive C++ acceptance + 100% bit-for-bit greedy equality against matched baseline.
        rollout_text = base_out["text"]
        assert len(rollout_text) >= 8 and "\ufffd" not in rollout_text
        op_dir = case / "onpolicy"
        op_dir.mkdir()
        op_source = op_dir / "base.gguf"
        op_source.write_bytes(source.read_bytes())
        onpolicy_train = op_dir / "onpolicy_train.jsonl"
        onpolicy_val = op_dir / "onpolicy_val.jsonl"
        train_rows = [
            {"prompt": f"Inventory record {i}: the active package code is {500 + i}.\nAnswer:\n",
             "response": rollout_text}
            for i in range(6)
        ]
        val_rows = [
            {"prompt": f"Validation record {i}: the active package code is {600 + i}.\nAnswer:\n",
             "response": rollout_text}
            for i in range(2)
        ]
        onpolicy_train.write_text("".join(json.dumps(r) + "\n" for r in train_rows), encoding="utf-8")
        onpolicy_val.write_text("".join(json.dumps(r) + "\n" for r in val_rows), encoding="utf-8")
        op_bundle = op_dir / "onpolicy_mtp.photon"
        converter_cmd(
            "convert", op_source, op_bundle,
            "--calibration-backend", "torch",
            "--train", onpolicy_train, "--validation", onpolicy_val,
            "--chunk", "8", "--tail", "4", "--prefix", "2", "--rank", "8",
            "--steps", "4", "--mtp-steps", "2",
            timeout=120,
        )
        op_cache = op_dir / "cache_onpolicy"
        resolve_bundle(op_bundle, op_cache)
        op_sidecar = next(op_cache.glob("*/hierarchy.gguf"))
        op_stripped = op_dir / "op_stripped.gguf"
        strip_mtp_from_sidecar(op_sidecar, op_stripped)
        op_base_bundle = op_dir / "op_baseline.photon"
        converter_cmd("convert", op_source, op_base_bundle, "--sidecar", op_stripped, "--retrieval-tokens", "0")
        eval_prompt = "Inventory record 0: the active package code is 500.\nAnswer:\n"
        op_base_out = json.loads(
            converter_cmd("run", op_base_bundle, "--max-tokens", "28", "--threads", "2",
                          "--bundle-cache", op_dir / "run_op_base", input=eval_prompt).stdout
        )
        op_mtp_out = json.loads(
            converter_cmd("run", op_bundle, "--max-tokens", "28", "--threads", "2",
                          "--bundle-cache", op_dir / "run_op_mtp", input=eval_prompt).stdout
        )
        assert op_mtp_out["tokens"] == op_base_out["tokens"]
        assert op_mtp_out["mtp_verify_batches"] > 0
        assert op_mtp_out["mtp_accepted"] > 0, f"expected positive acceptance on on-policy MTP, got {op_mtp_out}"
        print(
            f"torch on-policy MTP: tokens={len(op_mtp_out['tokens'])} (100% exact match), "
            f"acc={op_mtp_out['mtp_accepted']}/{op_mtp_out['mtp_drafted']} ({op_mtp_out['mtp_verify_batches']} batches)"
        )

        print(
            f"torch calibrated MTP: val_loss {cal['mtp_val_loss_initial']:.4f}->{cal['mtp_val_loss_final']:.4f}, "
            f"val_top1={cal['mtp_val_top1_acc']:.2%}, "
            f"tokens={len(mtp_out['tokens'])} (100% exact match), "
            f"acc={mtp_out['mtp_accepted']}/{mtp_out['mtp_drafted']} ({mtp_out['mtp_verify_batches']} batches)"
        )


def test_mtp_sidecar_opt_in():
    with tempfile.TemporaryDirectory() as tmp:
        case = Path(tmp)
        source = case / "base.gguf"
        width, _ = make_synthetic_model(source)
        vanilla = case / "hierarchy.gguf"
        speculative = case / "mtp.gguf"
        make_sidecar(source, speculative, width=width, chunk=8, tail=4, prefix=2,
                     rank=4, mtp_steps=3, mtp_rank=4)
        assert find_sidecar(digest(source), None, [case]) is None
        make_sidecar(source, vanilla, width=width, chunk=8, tail=4, prefix=2,
                     rank=4, mtp_steps=0)
        assert find_sidecar(digest(source), None, [case]) == vanilla
        assert find_sidecar(digest(source), None, [case], 3) == speculative
        default = case / "default.photon"
        converter_cmd("convert", source, default, "--sidecar-dir", case)
        with default.open("rb") as stream:
            assert "mtp_steps" not in inspect_bundle(stream)[0]["runtime"]["hierarchy"]
        enabled = case / "enabled.photon"
        converter_cmd("convert", source, enabled, "--sidecar-dir", case, "--mtp-steps", 3)
        with enabled.open("rb") as stream:
            assert inspect_bundle(stream)[0]["runtime"]["hierarchy"]["mtp_steps"] == 3
        rejected = case / "rejected.photon"
        fail = converter_cmd("convert", source, rejected, "--sidecar", speculative,
                             "--mtp-steps", 2, success=False)
        assert "sidecar MTP steps do not match" in fail.stderr
        assert not rejected.exists()


def main():
    test_mtp_sidecar_opt_in()
    test_greedy_exactness_across_rollovers()
    test_stochastic_rejection_sampling_kl_zero()
    test_torch_mtp_calibration_if_available()
    print("ALL MTP LOSSLESS TESTS PASSED")


if __name__ == "__main__":
    main()


def test_native_forced_targets_respect_serving_prefix_policy(tmp_path):
    """A gate-only sidecar can activate teacher latents but not serving latents."""
    source, sidecar = tmp_path / "base.gguf", tmp_path / "gate-only.gguf"
    width, _ = make_synthetic_model(source)
    make_sidecar(source, sidecar, width=width)
    description = {"weights": str(sidecar), "source_sha256": digest(source),
                   "chunk_size": 8, "prompt_tail_tokens": 4, "prefix_tokens": 2,
                   "rank": 4, "training_steps": 1, "retrieval_tokens": 4}
    row = {"ids": [1] + [100, 101, 102, 103] * 7, "prompt_tokens": 25}
    requests = [{"hierarchy": description, "examples": [row], "teacher_prefix_policy": policy}
                for policy in ("experimental", "serving", "typo")]
    reply = subprocess.run([str(DEFAULT_WORKER), "calibrate-portable", str(source), "1", "cpu"],
                           input="".join(json.dumps(item) + "\n" for item in requests),
                           capture_output=True, text=True, timeout=30, check=True)
    experimental, serving, unsupported = map(json.loads, reply.stdout.splitlines())
    assert experimental["teacher_prefix_policy"] == "experimental"
    assert serving["teacher_prefix_policy"] == "serving"
    assert experimental["teacher_latent_rows_peak"] == 2
    assert serving["teacher_latent_rows_peak"] == 0
    assert not experimental["serving_latent_prefix_eligible"]
    assert not serving["serving_latent_prefix_eligible"]
    assert experimental["tokens"] == serving["tokens"] == 4
    assert experimental["nll"] != serving["nll"]
    assert "must be experimental or serving" in unsupported["error"]
