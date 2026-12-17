"""Encoder-only training loop (frozen backbone). ICAE-style recon + next-token loss."""
from __future__ import annotations

import argparse
from collections import OrderedDict
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from photon_adapter.data import load_jsonl, split_prompt_sets
from photon_adapter.encoder import HierarchicalEncoder
from photon_adapter.injector import ConditionInjector

DEFAULT_TEACHER_CACHE_MB = 512


class BoundedTensorCache:
    """LRU cache for frozen teacher/target tensors stored in FP16/BF16 pinned CPU RAM."""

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
    parser.add_argument("--gguf", type=Path, required=True,
                        help="Frozen GGUF used only through Transformers when available")
    parser.add_argument("--worker", type=Path, default=ROOT / ".build" / "photon-core")
    parser.add_argument("--tokenizer-backend", choices=("auto", "native", "transformers"),
                        default="auto",
                        help="auto: native worker if present, else Transformers GGUF tokenizer")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--soft-tokens", type=int, default=16)
    parser.add_argument("--rank", type=int, default=64)
    parser.add_argument("--chunk", type=int, default=64)
    parser.add_argument("--stages", type=int, default=3)
    parser.add_argument("--group", type=int, default=4)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--injector", choices=("soft_prompt", "cross_attention"),
                        default="soft_prompt")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=("float32", "float16", "bfloat16"), default="float32",
                        help="Frozen backbone dtype (float16 recommended on GPU)")
    parser.add_argument("--max-tokens", type=int, default=3072)
    parser.add_argument("--recon-weight", type=float, default=0.5,
                        help="Weight for MSE alignment to pooled chunk means")
    parser.add_argument("--icae-weight", type=float, default=1.0,
                        help="Weight for ICAE prompt-span reconstruction via soft tokens")
    parser.add_argument("--icae-span", type=int, default=128,
                        help="Prompt token span reconstructed from soft prompts")
    parser.add_argument("--consistency-weight", type=float, default=0.1)
    parser.add_argument("--teacher-cache-mb", type=int, default=DEFAULT_TEACHER_CACHE_MB,
                        help="LRU byte budget in MiB for FP16/BF16 CPU pinned teacher target cache (0 disables)")
    parser.add_argument("--log-every", type=int, default=0,
                        help="Print train loss every N steps (0 = steps//10)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Validate data/config and write a plan JSON without loading the LLM")
    return parser


def tokenize_transformers(gguf: Path, rows: list[dict], maximum: int, chunk: int) -> list[dict]:
    """Tokenize prompt/response pairs with the GGUF-embedded tokenizer."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        str(gguf.parent), gguf_file=gguf.name, local_files_only=True,
    )
    encoded = []
    for row in rows:
        prompt_ids = tokenizer.encode(row["prompt"], add_special_tokens=False)
        response_ids = tokenizer.encode(row["response"], add_special_tokens=False)
        if not response_ids:
            raise ValueError("response tokenized to an empty sequence")
        ids = prompt_ids + response_ids
        prompt_tokens = len(prompt_ids)
        if not chunk <= prompt_tokens < len(ids) <= maximum:
            raise ValueError(
                f"example must satisfy {chunk} <= prompt_tokens < total <= {maximum}; "
                f"got prompt_tokens={prompt_tokens}, total={len(ids)}"
            )
        encoded.append({"ids": ids, "prompt_tokens": prompt_tokens})
    return encoded


def prepare_rows(args, rows: list[dict]) -> tuple[list[dict], str]:
    backend = args.tokenizer_backend
    worker_ok = args.worker.exists()
    if backend == "auto":
        backend = "native" if worker_ok else "transformers"
    if backend == "native":
        if not worker_ok:
            raise FileNotFoundError(f"native worker required for tokenization: {args.worker}")
        from calibration_data import tokenize
        return tokenize(args.worker, args.gguf, rows, args.max_tokens, args.chunk), backend
    return tokenize_transformers(args.gguf, rows, args.max_tokens, args.chunk), backend


def dry_run(args: argparse.Namespace) -> dict:
    train = load_jsonl(args.train)
    validation = load_jsonl(args.validation)
    split_prompt_sets(train, validation)
    plan = {
        "mode": "encoder_only",
        "backbone": "frozen",
        "train_examples": len(train),
        "validation_examples": len(validation),
        "soft_tokens": args.soft_tokens,
        "rank": args.rank,
        "chunk": args.chunk,
        "stages": args.stages,
        "group": args.group,
        "steps": args.steps,
        "lr": args.lr,
        "injector": args.injector,
        "losses": [
            "next_token_prediction",
            "chunk_mse_reconstruction",
            "icae_span_reconstruction",
            "recursive_consistency",
        ],
        "icae_weight": args.icae_weight,
        "icae_span": args.icae_span,
        "recon_weight": args.recon_weight,
        "gguf": str(args.gguf),
        "output": str(args.output),
        "status": "dry_run",
        "note": (
            "Full Torch training loads the GGUF via Transformers, freezes it, and "
            "optimizes HierarchicalEncoder + ConditionInjector only."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return plan


def train(args: argparse.Namespace) -> dict:
    try:
        import torch
        from torch.nn import functional as F
        from transformers import AutoModelForCausalLM
    except ImportError as error:
        raise SystemExit(
            "encoder training needs torch and transformers; "
            f"or pass --dry-run to validate config only ({error})"
        ) from error

    train_rows = load_jsonl(args.train)
    val_rows = load_jsonl(args.validation)
    split_prompt_sets(train_rows, val_rows)

    device = torch.device(args.device)
    training, tok_backend = prepare_rows(args, train_rows)
    validation, _ = prepare_rows(args, val_rows)
    print(json.dumps({
        "event": "tokenize_ready",
        "tokenizer_backend": tok_backend,
        "train_examples": len(training),
        "validation_examples": len(validation),
        "device": str(device),
        "gguf": str(args.gguf),
    }, ensure_ascii=False), flush=True)

    dtype = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[args.dtype]
    try:
        model = AutoModelForCausalLM.from_pretrained(
            str(args.gguf.parent), gguf_file=args.gguf.name,
            local_files_only=True, dtype=dtype,
        )
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            str(args.gguf.parent), gguf_file=args.gguf.name,
            local_files_only=True, torch_dtype=dtype,
        )
    model = model.to(device).requires_grad_(False).eval()
    width = model.get_input_embeddings().weight.shape[1]
    print(json.dumps({
        "event": "model_loaded",
        "width": width,
        "dtype": args.dtype,
        "params": sum(p.numel() for p in model.parameters()),
    }, ensure_ascii=False), flush=True)
    encoder = HierarchicalEncoder(
        width, soft_tokens=args.soft_tokens, rank=args.rank,
        group=args.group, stages=args.stages, chunk=args.chunk,
    ).to(device)
    injector = ConditionInjector(
        width, soft_tokens=args.soft_tokens, kind=args.injector,
    ).to(device)
    params = list(encoder.parameters()) + list(injector.parameters())
    optimizer = _build_adamw(torch, params, lr=args.lr, device=device)

    cache_dtype = torch.bfloat16 if dtype == torch.bfloat16 else torch.float16
    teacher_target_cache = BoundedTensorCache(
        max_bytes=max(0, args.teacher_cache_mb) * 1024 * 1024,
        pin_memory=(device.type == "cuda"),
    )

    def row_loss(row: dict, step_index: int = 0) -> tuple:
        ids = torch.tensor(row["ids"], device=device)
        embeds = model.get_input_embeddings()(ids)
        offset = row["prompt_tokens"]
        prompt_embeds = embeds[:offset]
        soft = encoder.encode_chunks(prompt_embeds.float()[None]).to(dtype=embeds.dtype)
        live = embeds[offset - min(args.chunk, offset):]
        conditioned = injector(soft, live[None])
        # Next-token prediction on the response span using conditioned prefix.
        response_start = offset
        response_len = len(ids) - response_start
        inputs = torch.cat((conditioned[0], embeds[response_start:-1]), dim=0)
        logits = model(inputs_embeds=inputs[None], use_cache=False).logits[0, -response_len:]
        ntp = F.cross_entropy(logits.float(), ids[response_start:])
        # Align a coarse reconstruction target from mean-pooled prompt chunks (cached in FP16/BF16).
        cache_key = id(row)
        targets = teacher_target_cache.get(cache_key, device=device, dtype=torch.float32)
        if targets is None:
            pad = (-offset) % args.chunk
            padded = F.pad(prompt_embeds.float(), (0, 0, 0, pad))
            targets = padded.reshape(-1, args.chunk, width).mean(-2)
            if targets.shape[0] >= args.soft_tokens:
                targets = targets[: args.soft_tokens]
            else:
                targets = F.pad(targets, (0, 0, 0, args.soft_tokens - targets.shape[0]))
            targets = targets.detach()
            teacher_target_cache.put(cache_key, targets, cache_dtype=cache_dtype)
        recon = F.mse_loss(soft[0].float(), targets)
        # ICAE-style: soft tokens must let the frozen LLM reconstruct a prompt span.
        span = min(args.icae_span, offset)
        if span >= 2 and args.icae_weight > 0:
            # Rotate the reconstructed window so early/mid/late facts all get pressure.
            start = (step_index * 37) % max(1, offset - span + 1)
            span_embeds = prompt_embeds[start:start + span]
            span_ids = ids[start:start + span]
            icae_inputs = torch.cat((soft[0], span_embeds[:-1]), dim=0)
            icae_logits = model(inputs_embeds=icae_inputs[None], use_cache=False).logits[0, -span:]
            icae = F.cross_entropy(icae_logits.float(), span_ids)
        else:
            icae = soft.new_zeros(())
        consistency = encoder.recursive_consistency(prompt_embeds.float()[None])
        total = (
            ntp
            + args.recon_weight * recon
            + args.icae_weight * icae
            + args.consistency_weight * consistency
        )
        return total, ntp.detach(), recon.detach(), icae.detach()

    @torch.no_grad()
    def eval_nll() -> tuple[float, float, float, float]:
        total = torch.zeros((), device=device, dtype=torch.float32)
        ntp_sum = torch.zeros((), device=device, dtype=torch.float32)
        recon_sum = torch.zeros((), device=device, dtype=torch.float32)
        icae_sum = torch.zeros((), device=device, dtype=torch.float32)
        for index, row in enumerate(validation):
            loss, ntp, recon, icae = row_loss(row, step_index=index)
            total = total + loss.detach().float()
            ntp_sum = ntp_sum + ntp.float()
            recon_sum = recon_sum + recon.float()
            icae_sum = icae_sum + icae.float()
        n = len(validation)
        return (
            float(total.item()) / n,
            float(ntp_sum.item()) / n,
            float(recon_sum.item()) / n,
            float(icae_sum.item()) / n,
        )

    before, before_ntp, before_recon, before_icae = eval_nll()
    print(json.dumps({
        "event": "eval", "step": 0, "validation_loss": before,
        "validation_ntp": before_ntp, "validation_recon": before_recon,
        "validation_icae": before_icae,
    }, ensure_ascii=False), flush=True)
    best = before
    best_state = {
        "encoder": {k: v.detach().cpu().clone() for k, v in encoder.state_dict().items()},
        "injector": {k: v.detach().cpu().clone() for k, v in injector.state_dict().items()},
    }
    log_every = args.log_every or max(1, args.steps // 10)
    all_finite = torch.tensor(True, device=device)
    for step in range(args.steps):
        optimizer.zero_grad(set_to_none=True)
        row = training[step % len(training)]
        loss, ntp, recon, icae = row_loss(row, step_index=step)
        all_finite = all_finite & torch.isfinite(loss.detach())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        if (step + 1) % log_every == 0 or step + 1 == args.steps:
            if not bool(all_finite.item()):
                raise ValueError("non-finite encoder training loss")
            all_finite = torch.tensor(True, device=device)
            score, val_ntp, val_recon, val_icae = eval_nll()
            print(json.dumps({
                "event": "eval",
                "step": step + 1,
                "train_loss": float(loss.detach().item()),
                "train_ntp": float(ntp.item()),
                "train_recon": float(recon.item()),
                "train_icae": float(icae.item()),
                "validation_loss": score,
                "validation_ntp": val_ntp,
                "validation_recon": val_recon,
                "validation_icae": val_icae,
                "best_validation_loss": min(best, score),
            }, ensure_ascii=False), flush=True)
            if score < best:
                best = score
                best_state = {
                    "encoder": {k: v.detach().cpu().clone() for k, v in encoder.state_dict().items()},
                    "injector": {k: v.detach().cpu().clone() for k, v in injector.state_dict().items()},
                }

    encoder.load_state_dict({k: v.to(device) for k, v in best_state["encoder"].items()})
    injector.load_state_dict({k: v.to(device) for k, v in best_state["injector"].items()})
    after = best
    rolled_back = False
    if not (after <= before):
        # Empty encoder init is safer than a worsened adapter.
        encoder = HierarchicalEncoder(
            width, soft_tokens=args.soft_tokens, rank=args.rank,
            group=args.group, stages=args.stages, chunk=args.chunk,
        ).to(device)
        injector = ConditionInjector(
            width, soft_tokens=args.soft_tokens, kind=args.injector,
        ).to(device)
        after = before
        rolled_back = True

    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "encoder": encoder.state_dict(),
        "injector": injector.state_dict(),
        "config": {
            "width": width,
            "soft_tokens": args.soft_tokens,
            "rank": args.rank,
            "chunk": args.chunk,
            "stages": args.stages,
            "group": args.group,
            "injector": args.injector,
        },
        "audit": {
            "validation_loss_initial": before,
            "validation_loss_final": after,
            "validation_ntp_initial": before_ntp,
            "validation_icae_initial": before_icae,
            "validation_ntp_final": None,
            "validation_icae_final": None,
            "rolled_back": rolled_back,
            "train_examples": len(training),
            "validation_examples": len(validation),
            "steps": args.steps,
            "icae_weight": args.icae_weight,
            "icae_span": args.icae_span,
            "recon_weight": args.recon_weight,
            "tokenizer_backend": tok_backend,
            "gguf": str(args.gguf.resolve()),
            "device": str(device),
        },
    }
    # Refresh component metrics with the selected checkpoint.
    with torch.no_grad():
        _, final_ntp, final_recon, final_icae = eval_nll()
    payload["audit"]["validation_ntp_final"] = final_ntp
    payload["audit"]["validation_recon_final"] = final_recon
    payload["audit"]["validation_icae_final"] = final_icae
    torch.save(payload, args.output)
    audit = {"output": str(args.output), **payload["audit"], "config": payload["config"]}
    print(json.dumps(audit, ensure_ascii=False), flush=True)
    return audit


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.dry_run:
        print(json.dumps(dry_run(args), ensure_ascii=False), flush=True)
        return 0
    train(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
