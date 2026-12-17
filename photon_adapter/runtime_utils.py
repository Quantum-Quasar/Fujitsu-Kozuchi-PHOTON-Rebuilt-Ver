"""Shared model/tokenizer helpers for PHOTON-Adapter trainers and benches."""
from __future__ import annotations

import json
import bisect
from pathlib import Path

from photon_adapter.data import load_jsonl, split_prompt_sets


def tokenize_transformers(gguf: Path, rows: list[dict], maximum: int, chunk: int,
                          tokenizer=None) -> tuple[list[dict], object]:
    if tokenizer is None:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            str(gguf.parent), gguf_file=gguf.name, local_files_only=True,
        )
    len_cache: dict[int, int] = getattr(tokenizer, "_photon_decoded_len_cache", None)
    if len_cache is None:
        len_cache = {}
        try:
            setattr(tokenizer, "_photon_decoded_len_cache", len_cache)
        except Exception:
            pass
    encoded = []
    for row in rows:
        response_ids = tokenizer.encode(row["response"], add_special_tokens=False)
        if not response_ids:
            raise ValueError("response tokenized to an empty sequence")
        if "document" in row and "question" in row:
            document_ids = tokenizer.encode(row["document"], add_special_tokens=False)
            question_ids = tokenizer.encode(row["question"], add_special_tokens=False)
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
            fact_spans = _fact_token_spans(
                tokenizer, row["document"], document_ids, fact_lines, len_cache=len_cache,
            )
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
        prompt_ids = tokenizer.encode(row["prompt"], add_special_tokens=False)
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


def _fact_token_spans(tokenizer, document: str, document_ids: list[int],
                      fact_lines: list[str],
                      len_cache: dict[int, int] | None = None) -> list[list[int]]:
    """Map fact_lines to approximate [start, end) token spans inside document_ids."""
    spans: list[list[int]] = []
    if not fact_lines or not document_ids:
        return spans

    n = len(document_ids)
    # Fast path: O(N) cumulative single-token decoded lengths + O(log N) bisect per fact.
    # Cache tid -> decoded_len across calls on the same tokenizer to avoid repeated
    # single-token decode calls on recurring vocabulary IDs.
    if len_cache is None:
        len_cache = getattr(tokenizer, "_photon_decoded_len_cache", None)
        if len_cache is None:
            len_cache = {}
            try:
                setattr(tokenizer, "_photon_decoded_len_cache", len_cache)
            except Exception:
                pass
    decode = tokenizer.decode
    cum = [0] * (n + 1)
    acc = 0
    for idx, tid in enumerate(document_ids, 1):
        tlen = len_cache.get(tid)
        if tlen is None:
            tlen = len(decode([tid], skip_special_tokens=True))
            if len(len_cache) < 262144:
                len_cache[tid] = tlen
        acc += tlen
        cum[idx] = acc
    full_len = len(decode(document_ids, skip_special_tokens=True))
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
                prefix = decode(document_ids[:mid], skip_special_tokens=True)
                if len(prefix) < char_end:
                    lo = mid + 1
                else:
                    hi = mid
            end_tok = max(1, min(n, lo))
            lo, hi = 0, end_tok
            while lo < hi:
                mid = (lo + hi) // 2
                prefix = decode(document_ids[:mid], skip_special_tokens=True)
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
            str(gguf.parent), gguf_file=gguf.name, local_files_only=True, dtype=dtype,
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
