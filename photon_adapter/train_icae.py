"""ICAE P0 trainer: LoRA encoder + full AE + Gisting-style isolated QA.

P0_full_ae:      memory+[AE] → reconstruct document (no question/answer leakage)
P0_isolated_qa:  memory+[QA]+question → answer (document tokens blocked)
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from photon_adapter.curriculum import icae_p0_curriculum, recommend_soft_tokens
from photon_adapter.greedy_eval import evaluate_greedy_fact
from photon_adapter.icae_encoder import ICAEEncoder
from photon_adapter.losses import ae_full_loss, isolated_qa_kl, isolated_qa_loss
from photon_adapter.lora_inject import set_lora_enabled
from photon_adapter.runtime_utils import (
    load_frozen_model,
    load_split_jsonl,
    save_json,
    tokenize_transformers,
)

DEFAULT_TEACHER_CACHE_MB = 512


class BoundedTensorCache:
    """LRU cache for frozen teacher logits stored in FP16/BF16 pinned CPU RAM."""

    def __init__(self, max_bytes: int = DEFAULT_TEACHER_CACHE_MB * 1024 * 1024,
                 pin_memory: bool = False) -> None:
        self.max_bytes = max(0, int(max_bytes))
        self.pin_memory = bool(pin_memory)
        self._entries: OrderedDict = OrderedDict()
        self._bytes: int = 0
        self.hits: int = 0
        self.misses: int = 0
        self.evictions: int = 0

    @property
    def current_bytes(self) -> int:
        return self._bytes

    def __len__(self) -> int:
        return len(self._entries)

    @staticmethod
    def _tensor_nbytes(tensor) -> int:
        if hasattr(tensor, "numel") and hasattr(tensor, "element_size"):
            return int(tensor.numel()) * int(tensor.element_size())
        if hasattr(tensor, "nbytes"):
            return int(tensor.nbytes)
        return 0

    def get(self, key, device=None, dtype=None):
        tensor = self._entries.get(key)
        if tensor is None:
            self.misses += 1
            return None
        self._entries.move_to_end(key)
        self.hits += 1
        if device is not None or dtype is not None:
            non_blocking = self.pin_memory and getattr(device, "type", None) == "cuda"
            return tensor.to(device=device, dtype=dtype, non_blocking=non_blocking)
        return tensor

    def put(self, key, tensor, cache_dtype=None) -> None:
        if self.max_bytes <= 0:
            return
        stored = tensor.detach() if hasattr(tensor, "detach") else tensor
        if cache_dtype is not None and hasattr(stored, "to"):
            stored = stored.to(device="cpu", dtype=cache_dtype)
        elif hasattr(stored, "cpu"):
            stored = stored.cpu()
        if self.pin_memory and hasattr(stored, "pin_memory"):
            try:
                stored = stored.pin_memory()
            except RuntimeError:
                pass
        nbytes = self._tensor_nbytes(stored)
        if nbytes > self.max_bytes:
            return
        if key in self._entries:
            self._bytes -= self._tensor_nbytes(self._entries.pop(key))
        while self._entries and self._bytes + nbytes > self.max_bytes:
            _, evicted = self._entries.popitem(last=False)
            self._bytes -= self._tensor_nbytes(evicted)
            self.evictions += 1
        self._entries[key] = stored
        self._bytes += nbytes

    def clear(self) -> None:
        self._entries.clear()
        self._bytes = 0


def _build_adamw(torch_mod, params, lr: float, device):
    """Build AdamW with fused=True on CUDA and clean fallback."""
    if getattr(device, "type", None) == "cuda":
        try:
            return torch_mod.optim.AdamW(params, lr=lr, fused=True)
        except (RuntimeError, TypeError, ValueError):
            pass
    return torch_mod.optim.AdamW(params, lr=lr)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=("float32", "float16", "bfloat16"), default="float16")
    parser.add_argument("--soft-tokens", type=int, default=128)
    parser.add_argument("--compression-ratio", type=float, default=6.0)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=float, default=16.0)
    parser.add_argument("--chunk", type=int, default=48)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--ae-steps", type=int, default=300)
    parser.add_argument("--qa-steps", type=int, default=300)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--ae-max-tokens", type=int, default=512,
                        help="Cap AE reconstruction length for VRAM (rotating window if longer)")
    parser.add_argument("--ae-fact-bias", type=float, default=0.7,
                        help="Probability of AE window centered on fact_spans (0-1)")
    parser.add_argument("--fact-ae-weight", type=float, default=0.5,
                        help="Extra AE loss weight on concatenated fact_lines only")
    parser.add_argument("--qa-weight", type=float, default=1.0)
    parser.add_argument("--digit-oversample", type=int, default=0,
                        help="Repeat short digit-only QA rows this many extra times in the train pool")
    parser.add_argument("--inject", choices=("soft_prompt", "kv"), default="soft_prompt",
                        help="Conditioning path: soft prompt concat vs memory KV cache")
    parser.add_argument("--init-adapter", type=Path, default=None,
                        help="Warm-start from an existing icae_p0 checkpoint")
    parser.add_argument("--teacher-cache-mb", type=int, default=DEFAULT_TEACHER_CACHE_MB,
                        help="LRU byte budget in MiB for FP16/BF16 CPU pinned teacher logit cache (0 disables)")
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument(
        "--select-by",
        choices=("ntp", "greedy_fact"),
        default="greedy_fact",
        help="Checkpoint selection: NTP eval loss (lower) or greedy fact primary (higher)",
    )
    parser.add_argument("--greedy-limit", type=int, default=8,
                        help="Val rows for greedy_fact selection (keep small for speed)")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    curriculum = icae_p0_curriculum(ae_steps=args.ae_steps, qa_steps=args.qa_steps, lr=args.lr)
    train_rows, val_rows = load_split_jsonl(args.train, args.validation)
    if "document" not in train_rows[0]:
        raise SystemExit("ICAE P0 requires document/question/response JSONL (run data/make_corpus.py)")

    if args.dry_run:
        plan = {
            "mode": "icae_p0",
            "curriculum": curriculum.to_dict(),
            "train_examples": len(train_rows),
            "validation_examples": len(val_rows),
            "soft_tokens": args.soft_tokens,
            "lora_rank": args.lora_rank,
            "inject": args.inject,
            "init_adapter": str(args.init_adapter) if args.init_adapter else None,
            "output": str(args.output),
        }
        save_json(args.output.with_suffix(".plan.json"), plan)
        print(json.dumps(plan, ensure_ascii=False), flush=True)
        return 0

    import torch

    device = torch.device(args.device)
    training, tokenizer = tokenize_transformers(args.gguf, train_rows, args.max_tokens, args.chunk)
    validation, _ = tokenize_transformers(args.gguf, val_rows, args.max_tokens, args.chunk)
    if args.digit_oversample > 0:
        extras = []
        for row in training:
            resp = str(row.get("response", "")).strip()
            if resp.isdigit() and len(resp) <= 4:
                extras.extend([row] * args.digit_oversample)
        training = training + extras
        print(json.dumps({
            "event": "digit_oversample",
            "extra_rows": len(extras),
            "train_pool": len(training),
        }, ensure_ascii=False), flush=True)
    median_doc = sorted(len(row["document_ids"]) for row in training)[len(training) // 2]
    soft = args.soft_tokens
    compression = recommend_soft_tokens(median_doc, ratio=max(1.0, median_doc / soft), maximum=256)
    compression["selected_soft_tokens"] = soft
    print(json.dumps({"event": "compression", **compression}, ensure_ascii=False), flush=True)

    model = load_frozen_model(args.gguf, args.device, args.dtype)
    width = model.get_input_embeddings().weight.shape[1]
    # Keep base weights frozen; ICAEEncoder injects LoRA and memory embeddings.
    for param in model.parameters():
        param.requires_grad_(False)
    encoder = ICAEEncoder(
        model, width, soft_tokens=soft, lora_rank=args.lora_rank, lora_alpha=args.lora_alpha,
        inject=args.inject,
    ).to(device)
    if args.init_adapter is not None:
        payload = torch.load(args.init_adapter, map_location="cpu", weights_only=False)
        if payload.get("kind") != "icae_p0":
            raise SystemExit("--init-adapter must be kind=icae_p0")
        if payload["config"]["soft_tokens"] != soft:
            raise SystemExit("init adapter soft_tokens mismatch")
        encoder.memory_embeddings.data.copy_(payload["memory_embeddings"].to(device))
        encoder.ae_embedding.data.copy_(payload["ae_embedding"].to(device))
        encoder.qa_embedding.data.copy_(payload["qa_embedding"].to(device))
        for module, (a, b) in zip(encoder.lora_modules, payload["lora"]):
            module.lora_A.data.copy_(a.to(device))
            module.lora_B.data.copy_(b.to(device))
        print(json.dumps({
            "event": "init_adapter_loaded",
            "path": str(args.init_adapter.resolve()),
            "from_inject": payload["config"].get("injector"),
        }, ensure_ascii=False), flush=True)
    params = encoder.trainable_parameters()
    for param in params:
        param.requires_grad_(True)
    print(json.dumps({
        "event": "model_loaded",
        "width": width,
        "soft_tokens": soft,
        "inject": args.inject,
        "lora_modules": len(encoder.lora_modules),
        "trainable": sum(p.numel() for p in params),
    }, ensure_ascii=False), flush=True)

    embed = model.get_input_embeddings()
    cache_dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16
    teacher_logit_cache = BoundedTensorCache(
        max_bytes=max(0, args.teacher_cache_mb) * 1024 * 1024,
        pin_memory=(device.type == "cuda"),
    )

    def row_parts(row: dict):
        doc_ids = torch.tensor(row["document_ids"], device=device)
        q_ids = torch.tensor(row["question_ids"], device=device)
        r_ids = torch.tensor(row["response_ids"], device=device)
        doc_emb = embed(doc_ids)
        q_emb = embed(q_ids)
        r_emb = embed(r_ids)
        return doc_ids, q_ids, r_ids, doc_emb, q_emb, r_emb

    def ae_window(row: dict, doc_ids, doc_emb, step_index: int):
        length = doc_ids.shape[0]
        span = min(args.ae_max_tokens, length)
        spans = row.get("fact_spans") or []
        use_fact = (
            spans
            and args.ae_fact_bias > 0
            and ((step_index * 17) % 100) < int(100 * args.ae_fact_bias)
        )
        if use_fact:
            left, right = spans[step_index % len(spans)]
            center = (left + right) // 2
            start = max(0, min(length - span, center - span // 2))
        else:
            start = (step_index * 41) % max(1, length - span + 1)
        return doc_ids[start:start + span], doc_emb[start:start + span]

    def compress(doc_emb):
        if args.inject == "kv":
            past, memory = encoder.encode_kv(doc_emb[None])
            return past, memory
        memory = encoder.encode(doc_emb[None])
        return None, memory

    # Pre-tokenize fact_lines once per row instead of calling tokenizer.encode() every step.
    for pool in (training, validation):
        for r in pool:
            if "_fact_ids" not in r:
                lines = r.get("fact_lines") or []
                if lines:
                    fids = tokenizer.encode("\n".join(lines), add_special_tokens=False)
                    r["_fact_ids"] = fids[: min(len(fids), args.ae_max_tokens)]
                else:
                    r["_fact_ids"] = []

    def fact_ae_loss(row: dict, memory, past):
        """Reconstruct only concatenated fact_lines (strong pressure on buried answers)."""
        ids = row.get("_fact_ids") or []
        if len(ids) < 2:
            return memory.new_zeros(())
        ids_t = torch.tensor(ids, device=device)
        emb = embed(ids_t)
        prefix = encoder.ae_prefix(memory)[0]
        return ae_full_loss(
            model, prefix, emb, ids_t, encoder.lora_modules, past_key_values=past,
        )

    def stage_loss(stage_name: str, row: dict, step_index: int):
        doc_ids, q_ids, r_ids, doc_emb, q_emb, r_emb = row_parts(row)
        past, memory = compress(doc_emb)
        if stage_name == "P0_full_ae":
            win_ids, win_emb = ae_window(row, doc_ids, doc_emb, step_index)
            prefix = encoder.ae_prefix(memory)[0]
            ae = ae_full_loss(
                model, prefix, win_emb, win_ids, encoder.lora_modules, past_key_values=past,
            )
            fact = fact_ae_loss(row, memory, past)
            loss = ae + args.fact_ae_weight * fact
            return {"total": loss, "ae": ae, "qa": loss.new_zeros(()), "kl": loss.new_zeros(())}
        # Isolated QA (+ light AE to keep slots grounded).
        # Share one student decoder forward pass between CE and KL losses, and
        # reuse frozen teacher logits from the bounded FP16/BF16 LRU cache.
        prefix = encoder.qa_prefix(memory, q_emb[None])[0]
        if len(r_ids) < 1:
            qa = prefix.new_zeros(())
            kl = prefix.new_zeros(())
        else:
            student_inputs = prefix if len(r_ids) == 1 else torch.cat((prefix, r_emb[:-1]), dim=0)
            student_logits = ICAEEncoder.decode_frozen(
                model, student_inputs[None], encoder.lora_modules, past_key_values=past,
            )[0, -len(r_ids):]
            qa = torch.nn.functional.cross_entropy(student_logits.float(), r_ids)
            response_start = len(doc_ids) + len(q_ids)
            cache_key = id(row)
            teacher_logits = teacher_logit_cache.get(cache_key, device=device, dtype=torch.float32)
            if teacher_logits is None:
                teacher_ids = torch.cat((doc_ids, q_ids, r_ids), dim=0)
                teacher_emb = embed(teacher_ids)
                set_lora_enabled(encoder.lora_modules, False)
                with torch.no_grad():
                    teacher_logits = model(
                        inputs_embeds=teacher_emb[:-1][None], use_cache=False,
                    ).logits[0, response_start - 1 : response_start - 1 + len(r_ids)]
                teacher_logit_cache.put(cache_key, teacher_logits, cache_dtype=cache_dtype)
            kl = isolated_qa_kl(
                model, prefix, None, response_start, r_ids, encoder.lora_modules,
                past_key_values=past, student_logits=student_logits,
                teacher_logits=teacher_logits,
            )
        win_ids, win_emb = ae_window(row, doc_ids, doc_emb, step_index)
        ae = ae_full_loss(
            model, encoder.ae_prefix(memory)[0], win_emb, win_ids, encoder.lora_modules,
            past_key_values=past,
        )
        fact = fact_ae_loss(row, memory, past)
        total = (
            args.qa_weight * qa
            + 0.25 * kl
            + 0.15 * ae
            + args.fact_ae_weight * fact
        )
        return {"total": total, "ae": ae + fact, "qa": qa, "kl": kl}

    @torch.no_grad()
    def eval_stage(stage_name: str) -> dict:
        totals = {
            key: torch.zeros((), device=device, dtype=torch.float32)
            for key in ("total", "ae", "qa", "kl")
        }
        for index, row in enumerate(validation):
            parts = stage_loss(stage_name, row, step_index=index)
            for key in totals:
                totals[key] = totals[key] + parts[key].detach().float()
        n = len(validation)
        return {key: float(value.item()) / n for key, value in totals.items()}

    def snapshot_encoder():
        return {
            "memory_embeddings": encoder.memory_embeddings.detach().cpu().clone(),
            "ae_embedding": encoder.ae_embedding.detach().cpu().clone(),
            "qa_embedding": encoder.qa_embedding.detach().cpu().clone(),
            "lora": [(m.lora_A.detach().cpu().clone(), m.lora_B.detach().cpu().clone())
                     for m in encoder.lora_modules],
        }

    def selection_metric(stage_name: str, ntp_eval: dict) -> tuple[float, dict]:
        """Return (score, extras). Higher is better for greedy_fact; NTP uses -total."""
        if args.select_by == "greedy_fact" and stage_name == "P0_isolated_qa":
            greedy = evaluate_greedy_fact(
                model, encoder, embed, validation, tokenizer,
                limit=args.greedy_limit,
            )
            return float(greedy.get("primary_score", 0.0)), {"greedy_fact": greedy}
        return -float(ntp_eval["total"]), {}

    history = []
    best_state = snapshot_encoder()

    for stage in curriculum.stages:
        if stage.steps <= 0:
            continue
        optimizer = _build_adamw(torch, params, lr=stage.lr, device=device)
        before = eval_stage(stage.name)
        before_sel, before_extra = selection_metric(stage.name, before)
        print(json.dumps({
            "event": "stage_start",
            "stage": stage.name,
            "eval": before,
            "select_by": args.select_by,
            "selection_score": before_sel,
            **before_extra,
        }, ensure_ascii=False), flush=True)
        best_sel = before_sel
        stage_best = snapshot_encoder()
        all_finite = torch.tensor(True, device=device)
        for step in range(stage.steps):
            optimizer.zero_grad(set_to_none=True)
            row = training[step % len(training)]
            parts = stage_loss(stage.name, row, step_index=step)
            loss = parts["total"]
            all_finite = all_finite & torch.isfinite(loss.detach())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            if (step + 1) % args.log_every == 0 or step + 1 == stage.steps:
                if not bool(all_finite.item()):
                    raise ValueError(f"non-finite loss in {stage.name}")
                all_finite = torch.tensor(True, device=device)
                score = eval_stage(stage.name)
                sel, extra = selection_metric(stage.name, score)
                print(json.dumps({
                    "event": "eval",
                    "stage": stage.name,
                    "step": step + 1,
                    "train": {k: float(v.detach().item()) for k, v in parts.items()},
                    "eval": score,
                    "select_by": args.select_by,
                    "selection_score": sel,
                    **extra,
                }, ensure_ascii=False), flush=True)
                if sel >= best_sel:
                    best_sel = sel
                    stage_best = snapshot_encoder()
        # Restore stage-best into encoder
        encoder.memory_embeddings.data.copy_(stage_best["memory_embeddings"].to(device))
        encoder.ae_embedding.data.copy_(stage_best["ae_embedding"].to(device))
        encoder.qa_embedding.data.copy_(stage_best["qa_embedding"].to(device))
        for module, (a, b) in zip(encoder.lora_modules, stage_best["lora"]):
            module.lora_A.data.copy_(a.to(device))
            module.lora_B.data.copy_(b.to(device))
        after = eval_stage(stage.name)
        after_sel, after_extra = selection_metric(stage.name, after)
        history.append({
            "stage": stage.name,
            "before": before,
            "after": after,
            "select_by": args.select_by,
            "selection_score_before": before_sel,
            "selection_score_after": after_sel,
            **{f"after_{k}": v for k, v in after_extra.items()},
        })
        best_state = stage_best

    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "kind": "icae_p0",
        "memory_embeddings": best_state["memory_embeddings"],
        "ae_embedding": best_state["ae_embedding"],
        "qa_embedding": best_state["qa_embedding"],
        "lora": best_state["lora"],
        "config": {
            "width": width,
            "soft_tokens": soft,
            "lora_rank": args.lora_rank,
            "lora_alpha": args.lora_alpha,
            "injector": "icae_memory_slots",
            "inject": args.inject,
            "compression": compression,
            "curriculum": curriculum.to_dict(),
            "select_by": args.select_by,
        },
        "audit": {
            "history": history,
            "train_examples": len(training),
            "validation_examples": len(validation),
            "gguf": str(args.gguf.resolve()),
            "device": str(device),
            "dtype": args.dtype,
            "select_by": args.select_by,
            "greedy_limit": args.greedy_limit,
            "inject": args.inject,
            "init_adapter": str(args.init_adapter) if args.init_adapter else None,
        },
    }
    torch.save(payload, args.output)
    report = {"output": str(args.output), "compression": compression, "history": history}
    save_json(args.output.with_suffix(".json"), report)
    print(json.dumps(report, ensure_ascii=False), flush=True)
    set_lora_enabled(encoder.lora_modules, False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
