"""ICAE / OpenPHOTON-style staged encoder training on a frozen GGUF backbone.

S1 hidden matching → S2 ICAE reconstruction → S3 LM + KL with Soft Prompt injection.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from photon_adapter.curriculum import default_curriculum, recommend_soft_tokens
from photon_adapter.encoder import HierarchicalEncoder
from photon_adapter.injector import SoftPromptInjector
from photon_adapter.losses import (
    chunk_mse_loss,
    icae_span_loss,
    pool_teacher_to_slots,
    response_kl_loss,
    response_ntp_and_kl_loss,
    response_ntp_loss,
    teacher_prompt_hidden,
    weighted_total,
)
from photon_adapter.runtime_utils import (
    load_frozen_model,
    load_split_jsonl,
    save_json,
    tokenize_transformers,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=("float32", "float16", "bfloat16"), default="float16")
    parser.add_argument("--chunk", type=int, default=64)
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--stages", type=int, default=3)
    parser.add_argument("--group", type=int, default=4)
    parser.add_argument("--soft-tokens", type=int, default=0,
                        help="0 = auto from median prompt length / compression-ratio")
    parser.add_argument("--compression-ratio", type=float, default=4.0)
    parser.add_argument("--max-tokens", type=int, default=3072)
    parser.add_argument("--s1-steps", type=int, default=200)
    parser.add_argument("--s2-steps", type=int, default=400)
    parser.add_argument("--s3-steps", type=int, default=400)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--icae-span", type=int, default=128)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def choose_soft_tokens(args, training: list[dict]) -> tuple[int, dict]:
    median = sorted(row["prompt_tokens"] for row in training)[len(training) // 2]
    suggestion = recommend_soft_tokens(median, ratio=args.compression_ratio)
    soft = args.soft_tokens or suggestion["soft_tokens"]
    # Keep enough memory slots for ≈4–8× on mid-length prompts; hard-cap for VRAM.
    soft = max(16, min(int(soft), 256))
    report = recommend_soft_tokens(median, ratio=max(1.0, median / soft), maximum=256)
    report["selected_soft_tokens"] = soft
    report["requested_ratio"] = args.compression_ratio
    if report["actual_ratio"] > 8:
        report["warning"] = (
            "actual compression >8× on this corpus; raise --soft-tokens or shorten prompts"
        )
    return soft, report


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    curriculum = default_curriculum(
        s1_steps=args.s1_steps, s2_steps=args.s2_steps, s3_steps=args.s3_steps,
        lr=args.lr, icae_span=args.icae_span,
    )
    train_rows, val_rows = load_split_jsonl(args.train, args.validation)
    if args.dry_run:
        plan = {
            "mode": "staged_encoder",
            "curriculum": curriculum.to_dict(),
            "train_examples": len(train_rows),
            "validation_examples": len(val_rows),
            "gguf": str(args.gguf),
            "output": str(args.output),
        }
        save_json(args.output.with_suffix(".plan.json") if args.output.suffix else args.output, plan)
        print(json.dumps(plan, ensure_ascii=False), flush=True)
        return 0

    import torch
    from torch.nn import functional as F

    device = torch.device(args.device)
    training, _ = tokenize_transformers(args.gguf, train_rows, args.max_tokens, args.chunk)
    validation, _ = tokenize_transformers(args.gguf, val_rows, args.max_tokens, args.chunk)
    soft_tokens, compression = choose_soft_tokens(args, training)
    print(json.dumps({"event": "compression", **compression}, ensure_ascii=False), flush=True)

    model = load_frozen_model(args.gguf, args.device, args.dtype)
    width = model.get_input_embeddings().weight.shape[1]
    encoder = HierarchicalEncoder(
        width, soft_tokens=soft_tokens, rank=args.rank,
        group=args.group, stages=args.stages, chunk=args.chunk,
    ).to(device)
    injector = SoftPromptInjector(width, soft_tokens).to(device)
    params = list(encoder.parameters())  # Soft Prompt has no extra params
    print(json.dumps({
        "event": "model_loaded",
        "width": width,
        "soft_tokens": soft_tokens,
        "params_encoder": sum(p.numel() for p in params),
    }, ensure_ascii=False), flush=True)

    def encode_row(row: dict):
        ids = torch.tensor(row["ids"], device=device)
        embeds = model.get_input_embeddings()(ids)
        offset = row["prompt_tokens"]
        prompt_embeds = embeds[:offset]
        soft = encoder.encode_chunks(prompt_embeds.float()[None]).to(dtype=embeds.dtype)[0]
        live = embeds[offset - min(args.chunk, offset):offset]
        conditioned = injector(soft[None], live[None])[0]
        return ids, embeds, offset, prompt_embeds, soft, conditioned

    # Cache frozen-backbone teacher targets per row (backbone is frozen & eval-mode).
    s1_target_cache: dict[int, torch.Tensor] = {}
    s3_teacher_cache: dict[int, torch.Tensor] = {}

    def get_s1_target(row_key: int, prompt_embeds):
        target = s1_target_cache.get(row_key)
        if target is None:
            teacher = teacher_prompt_hidden(model, prompt_embeds)
            target = pool_teacher_to_slots(teacher, soft_tokens).detach().cpu()
            s1_target_cache[row_key] = target
        return target.to(device=device, non_blocking=True)

    def get_s3_teacher_log_probs(row_key: int, embeds, offset: int, response_len: int):
        cached = s3_teacher_cache.get(row_key)
        if cached is None:
            with torch.no_grad():
                teacher = model(inputs_embeds=embeds[:-1][None], use_cache=False).logits[
                    0, offset - 1: offset - 1 + response_len
                ]
                cached = F.log_softmax(teacher.float(), dim=-1).detach().cpu()
            s3_teacher_cache[row_key] = cached
        return cached.to(device=device, non_blocking=True)

    def stage_loss(stage, row, step_index: int):
        ids, embeds, offset, prompt_embeds, soft, conditioned = encode_row(row)
        row_key = id(row)
        parts = {}
        if stage.hidden_weight > 0:
            target = get_s1_target(row_key, prompt_embeds)
            parts["hidden"] = F.mse_loss(soft.float(), target)
        if stage.icae_weight > 0:
            parts["icae"] = icae_span_loss(
                model, soft, prompt_embeds, ids[:offset], stage.icae_span, step_index,
            )
        if stage.recon_mse_weight > 0:
            parts["recon_mse"] = chunk_mse_loss(
                soft, prompt_embeds, args.chunk, soft_tokens, width,
            )
        if stage.ntp_weight > 0 and stage.kl_weight > 0:
            t_lp = get_s3_teacher_log_probs(row_key, embeds, offset, len(ids) - offset)
            parts["ntp"], parts["kl"] = response_ntp_and_kl_loss(
                model, conditioned, embeds, ids, offset, teacher_log_probs=t_lp,
            )
        elif stage.ntp_weight > 0:
            parts["ntp"] = response_ntp_loss(model, conditioned, embeds, ids, offset)
        elif stage.kl_weight > 0:
            t_lp = get_s3_teacher_log_probs(row_key, embeds, offset, len(ids) - offset)
            parts["kl"] = response_kl_loss(
                model, conditioned, embeds, ids, offset, teacher_log_probs=t_lp,
            )
        if stage.consistency_weight > 0:
            parts["consistency"] = encoder.recursive_consistency(prompt_embeds.float()[None])
        if not parts:
            raise ValueError(f"stage {stage.name} has no active losses")
        weights = {
            "hidden": stage.hidden_weight,
            "icae": stage.icae_weight,
            "recon_mse": stage.recon_mse_weight,
            "ntp": stage.ntp_weight,
            "kl": stage.kl_weight,
            "consistency": stage.consistency_weight,
        }
        return weighted_total(weights, parts)

    @torch.no_grad()
    def eval_stage(stage) -> dict:
        totals = []
        for index, row in enumerate(validation):
            bundle = stage_loss(stage, row, step_index=index)
            totals.append(bundle.as_floats())
        keys = totals[0].keys()
        return {key: sum(item[key] for item in totals) / len(totals) for key in keys}

    history = []
    best_state = {k: v.detach().cpu().clone() for k, v in encoder.state_dict().items()}
    global_best = None

    for stage in curriculum.stages:
        if stage.steps <= 0:
            continue
        optimizer = torch.optim.AdamW(params, lr=stage.lr)
        before = eval_stage(stage)
        print(json.dumps({"event": "stage_start", "stage": stage.name, "eval": before},
                         ensure_ascii=False), flush=True)
        best = before["total"]
        stage_best_state = {k: v.detach().cpu().clone() for k, v in encoder.state_dict().items()}
        for step in range(stage.steps):
            optimizer.zero_grad()
            row = training[step % len(training)]
            bundle = stage_loss(stage, row, step_index=step)
            if not torch.isfinite(bundle.total):
                raise ValueError(f"non-finite loss in {stage.name}")
            bundle.total.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            if (step + 1) % args.log_every == 0 or step + 1 == stage.steps:
                score = eval_stage(stage)
                print(json.dumps({
                    "event": "eval",
                    "stage": stage.name,
                    "step": step + 1,
                    "train": bundle.as_floats(),
                    "eval": score,
                }, ensure_ascii=False), flush=True)
                if score["total"] < best:
                    best = score["total"]
                    stage_best_state = {
                        k: v.detach().cpu().clone() for k, v in encoder.state_dict().items()
                    }
        encoder.load_state_dict({k: v.to(device) for k, v in stage_best_state.items()})
        after = eval_stage(stage)
        history.append({"stage": stage.name, "before": before, "after": after})
        if global_best is None or after["total"] < global_best:
            global_best = after["total"]
            best_state = {k: v.detach().cpu().clone() for k, v in encoder.state_dict().items()}

    encoder.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "encoder": encoder.state_dict(),
        "injector": {"kind": "soft_prompt", "soft_tokens": soft_tokens},
        "config": {
            "width": width,
            "soft_tokens": soft_tokens,
            "rank": args.rank,
            "chunk": args.chunk,
            "stages": args.stages,
            "group": args.group,
            "injector": "soft_prompt",
            "compression": compression,
            "curriculum": curriculum.to_dict(),
        },
        "audit": {
            "history": history,
            "train_examples": len(training),
            "validation_examples": len(validation),
            "gguf": str(args.gguf.resolve()),
            "device": str(device),
            "dtype": args.dtype,
        },
    }
    torch.save(payload, args.output)
    report = {
        "output": str(args.output),
        "compression": compression,
        "history": history,
    }
    save_json(args.output.with_suffix(".json"), report)
    print(json.dumps(report, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
