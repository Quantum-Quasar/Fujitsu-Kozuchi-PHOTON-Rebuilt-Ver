"""Shared model/tokenizer helpers for PHOTON-Adapter trainers and benches."""
from __future__ import annotations

import bisect
import json
from pathlib import Path

from photon_adapter.data import load_jsonl, split_prompt_sets


def _spans_from_offsets(
    document: str, offsets: list[tuple[int, int]], fact_lines: list[str]
) -> list[list[int]]:
    """Map fact_lines to exact [start, end) token spans via fast-tokenizer offsets (zero decode)."""
    spans: list[list[int]] = []
    if not fact_lines or not offsets:
        return spans
    n = len(offsets)
    starts = [int(o[0]) for o in offsets]
    for line in fact_lines:
        needle = line.strip()
        if not needle:
            continue
        c0 = document.find(needle)
        if c0 < 0:
            continue
        c1 = c0 + len(needle)
        s = max(0, bisect.bisect_right(starts, c0) - 1)
        e = max(s + 1, min(n, bisect.bisect_left(starts, c1)))
        if e > s:
            spans.append([s, e])
    return spans


def tokenize_transformers(
    gguf: Path,
    rows: list[dict],
    maximum: int,
    chunk: int,
    tokenizer=None,
) -> tuple[list[dict], object]:
    if tokenizer is None:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            str(gguf.parent), gguf_file=gguf.name, local_files_only=True,
        )
    if not rows:
        return [], tokenizer

    # Batch-tokenize via Rust backend when callable; fall back to .encode() for minimal mocks.
    can_batch = callable(tokenizer)
    if can_batch:
        resp_batch = tokenizer([r["response"] for r in rows], add_special_tokens=False)["input_ids"]
    else:
        resp_batch = [tokenizer.encode(r["response"], add_special_tokens=False) for r in rows]

    all_split = all("document" in r and "question" in r for r in rows)
    doc_batch = q_batch = offsets_batch = prompt_batch = None
    if all_split and can_batch:
        use_offsets = bool(getattr(tokenizer, "is_fast", False))
        try:
            doc_enc = tokenizer(
                [r["document"] for r in rows],
                add_special_tokens=False,
                return_offsets_mapping=use_offsets,
            )
            doc_batch = doc_enc["input_ids"]
            offsets_batch = doc_enc.get("offset_mapping") if use_offsets else None
            q_batch = tokenizer([r["question"] for r in rows], add_special_tokens=False)["input_ids"]
        except TypeError:
            doc_batch = None
    elif not all_split and can_batch and all("document" not in r for r in rows):
        prompt_batch = tokenizer([r["prompt"] for r in rows], add_special_tokens=False)["input_ids"]

    encoded = []
    for idx, row in enumerate(rows):
        response_ids = resp_batch[idx]
        if not response_ids:
            raise ValueError("response tokenized to an empty sequence")
        if "document" in row and "question" in row:
            document_ids = (
                doc_batch[idx]
                if doc_batch is not None
                else tokenizer.encode(row["document"], add_special_tokens=False)
            )
            question_ids = (
                q_batch[idx]
                if q_batch is not None
                else tokenizer.encode(row["question"], add_special_tokens=False)
            )
            if len(document_ids) < chunk:
                raise ValueError(
                    f"document must reach chunk={chunk} tokens; got {len(document_ids)}"
                )
            total = len(document_ids) + len(question_ids) + len(response_ids)
            if total > maximum:
                raise ValueError(
                    f"example exceeds max_tokens={maximum}; got total={total}"
                )
            fact_lines = list(row.get("fact_lines") or [])
            if offsets_batch is not None:
                fact_spans = _spans_from_offsets(row["document"], offsets_batch[idx], fact_lines)
            else:
                fact_spans = _fact_token_spans(tokenizer, row["document"], document_ids, fact_lines)
            encoded.append({
                "document_ids": document_ids,
                "question_ids": question_ids,
                "response_ids": response_ids,
                "ids": document_ids + question_ids + response_ids,
                "prompt_tokens": len(document_ids) + len(question_ids),
                "document": row["document"],
                "question": row["question"],
                "response": row["response"],
                "fact_lines": fact_lines,
                "fact_spans": fact_spans,
            })
            continue
        prompt_ids = (
            prompt_batch[idx]
            if prompt_batch is not None
            else tokenizer.encode(row["prompt"], add_special_tokens=False)
        )
        ids = prompt_ids + response_ids
        prompt_tokens = len(prompt_ids)
        if not chunk <= prompt_tokens < len(ids) <= maximum:
            raise ValueError(
                f"example must satisfy {chunk} <= prompt_tokens < total <= {maximum}; "
                f"got prompt_tokens={prompt_tokens}, total={len(ids)}"
            )
        encoded.append({
            "ids": ids,
            "prompt_tokens": prompt_tokens,
            "prompt": row["prompt"],
            "response": row["response"],
        })
    return encoded, tokenizer


def _fact_token_spans(tokenizer, document: str, document_ids: list[int], fact_lines: list[str]) -> list[list[int]]:
    """Map fact_lines to approximate [start, end) token spans inside document_ids."""
    spans: list[list[int]] = []
    if not fact_lines or not document_ids:
        return spans

    n = len(document_ids)
    # Fast path: O(N) cumulative single-token decoded lengths + O(log N) bisect per fact.
    # Cache per-token decoded lengths to avoid redundant decode([tid]) FFI calls on repeated IDs.
    tok_len_cache: dict[int, int] = {}
    cum = [0] * (n + 1)
    acc = 0
    for idx, tid in enumerate(document_ids, 1):
        tlen = tok_len_cache.get(tid)
        if tlen is None:
            tlen = len(tokenizer.decode([tid], skip_special_tokens=True))
            tok_len_cache[tid] = tlen
        acc += tlen
        cum[idx] = acc
    full_len = len(tokenizer.decode(document_ids, skip_special_tokens=True))
    use_fast = (acc == full_len)

    for line in fact_lines:
        needle = line.strip()
        if not needle or needle not in document:
            continue
        char_start = document.index(needle)
        char_end = char_start + len(needle)
        if use_fast:
            lo = bisect.bisect_left(cum, char_end, 0, n)
            end_tok = max(1, min(n, lo))
            lo2 = bisect.bisect_right(cum, char_start, 0, end_tok)
            start_tok = max(0, min(end_tok - 1, lo2 - 1))
        else:
            lo, hi = 0, n
            while lo < hi:
                mid = (lo + hi) // 2
                prefix = tokenizer.decode(document_ids[:mid], skip_special_tokens=True)
                if len(prefix) < char_end:
                    lo = mid + 1
                else:
                    hi = mid
            end_tok = max(1, min(n, lo))
            lo, hi = 0, end_tok
            while lo < hi:
                mid = (lo + hi) // 2
                prefix = tokenizer.decode(document_ids[:mid], skip_special_tokens=True)
                if len(prefix) <= char_start:
                    lo = mid + 1
                else:
                    hi = mid
            start_tok = max(0, min(end_tok - 1, lo - 1))
        if end_tok > start_tok:
            spans.append([start_tok, end_tok])
    return spans


def load_frozen_model(gguf: Path, device: str, dtype_name: str):
    import torch
    from transformers import AutoModelForCausalLM

    dtype = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }[dtype_name]
    try:
        model = AutoModelForCausalLM.from_pretrained(
            str(gguf.parent),
            gguf_file=gguf.name,
            local_files_only=True,
            dtype=dtype,
            low_cpu_mem_usage=True,
        )
    except TypeError:
        try:
            model = AutoModelForCausalLM.from_pretrained(
                str(gguf.parent),
                gguf_file=gguf.name,
                local_files_only=True,
                torch_dtype=dtype,
                low_cpu_mem_usage=True,
            )
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(
                str(gguf.parent), gguf_file=gguf.name, local_files_only=True, torch_dtype=dtype,
            )
    return model.to(torch.device(device)).requires_grad_(False).eval()


def load_split_jsonl(train: Path, validation: Path) -> tuple[list[dict], list[dict]]:
    train_rows = load_jsonl(train)
    val_rows = load_jsonl(validation)
    split_prompt_sets(train_rows, val_rows)
    return train_rows, val_rows


def save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
