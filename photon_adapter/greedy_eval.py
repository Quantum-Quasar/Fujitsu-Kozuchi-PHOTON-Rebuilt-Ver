"""Greedy fact-recall evaluation for ICAE memory slots (document blocked).

Includes length-sorted bucketing (``make_length_buckets``) and batched KV-cached
greedy decoding with active-row EOS compaction (``greedy_continue_batched``) that
guarantees bit-exact parity with ``batch_size=1``.
"""
from __future__ import annotations

from typing import Callable

import numpy as np

from photon_adapter.icae_encoder import ICAEEncoder
from photon_adapter.kv_cache import select_batch_kv
from photon_adapter.lora_inject import set_lora_enabled
from photon_adapter.metrics import fact_recall_scores, summarize_scores


def _extract_stop_ids(model) -> set:
    config = getattr(model, "generation_config", None)
    eos = getattr(config, "eos_token_id", None)
    if eos is None:
        eos = getattr(getattr(model, "config", None), "eos_token_id", None)
    if eos is None:
        return set()
    return set(eos) if isinstance(eos, (list, tuple, set)) else {eos}


def _past_seq_len(past_key_values) -> int:
    if past_key_values is None:
        return 0
    if hasattr(past_key_values, "get_seq_length"):
        return int(past_key_values.get_seq_length())
    legacy = past_key_values.to_legacy_cache() if hasattr(past_key_values, "to_legacy_cache") else past_key_values
    if legacy and isinstance(legacy[0], (tuple, list)) and len(legacy[0]) >= 2:
        return int(legacy[0][0].shape[-2])
    return 0


def _concat_batch_kv(past_list: list):
    """Concatenate a list of single-row (B=1) past_key_values along batch axis 0."""
    if not past_list or all(p is None for p in past_list):
        return None
    is_dynamic = hasattr(past_list[0], "to_legacy_cache")
    legacies = [p.to_legacy_cache() if hasattr(p, "to_legacy_cache") else p for p in past_list]
    num_layers = len(legacies[0])
    merged = []
    for layer_idx in range(num_layers):
        ks = [leg[layer_idx][0] for leg in legacies]
        vs = [leg[layer_idx][1] for leg in legacies]
        if isinstance(ks[0], np.ndarray):
            merged.append((np.concatenate(ks, axis=0), np.concatenate(vs, axis=0)))
        else:
            import torch

            merged.append((torch.cat(ks, dim=0), torch.cat(vs, dim=0)))
    merged_t = tuple(merged)
    if not is_dynamic:
        return merged_t
    try:
        from transformers import DynamicCache
    except ImportError:
        return merged_t
    if hasattr(DynamicCache, "from_legacy_cache"):
        return DynamicCache.from_legacy_cache(merged_t)
    cache = DynamicCache()
    for layer_idx, (k, v) in enumerate(merged_t):
        cache.update(k, v, layer_idx)
    return cache


def _row_length(row: dict) -> int:
    if "document_ids" in row or "question_ids" in row:
        return len(row.get("document_ids", ())) + len(row.get("question_ids", ()))
    if "prefix_len" in row:
        return int(row["prefix_len"])
    text = row.get("prompt") or ((row.get("document") or "") + (row.get("question") or ""))
    return len(text)


def make_length_buckets(
    rows: list[dict],
    batch_size: int,
    *,
    key_fn: Callable[[dict], int] | None = None,
) -> list[list[tuple[int, dict]]]:
    """Sort rows by sequence length and group into contiguous buckets of ``batch_size``.

    Returns a list of buckets, where each bucket is a list of ``(original_index, row)``
    tuples so callers can scatter decoded outputs back to the original row order.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    if not rows:
        return []
    len_fn = key_fn if key_fn is not None else _row_length
    indexed = sorted(enumerate(rows), key=lambda item: (int(len_fn(item[1])), item[0]))
    return [indexed[i : i + batch_size] for i in range(0, len(indexed), batch_size)]


def greedy_continue(
    model,
    prefix_embeds,
    max_new_tokens: int,
    lora_modules=None,
    past_key_values=None,
):
    """Greedy decode. Soft-prompt: grow embeds. KV: grow past_key_values."""
    import torch

    if max_new_tokens <= 0:
        return []
    stop_ids = _extract_stop_ids(model)
    generated = []
    if lora_modules is not None:
        set_lora_enabled(lora_modules, False)

    # Use KV-cached decoding for both soft-prompt (past_key_values=None) and KV-injected
    # modes to avoid O(T^2) full-prefix re-encoding on every generated token.
    call_kwargs = {"inputs_embeds": prefix_embeds[None], "use_cache": True}
    if past_key_values is not None:
        call_kwargs["past_key_values"] = past_key_values
    out = model(**call_kwargs)
    past = getattr(out, "past_key_values", None)
    token = int(out.logits[0, -1].argmax().item())
    if token in stop_ids:
        return generated
    generated.append(token)
    if past is None:
        # Fallback for minimal mock models that do not return past_key_values.
        embeds = prefix_embeds
        for _ in range(max_new_tokens - 1):
            next_embed = model.get_input_embeddings()(
                torch.tensor([token], device=embeds.device)
            )[0]
            embeds = torch.cat((embeds, next_embed[None]), dim=0)
            logits = model(inputs_embeds=embeds[None], use_cache=False).logits[0, -1]
            token = int(logits.argmax().item())
            if token in stop_ids:
                break
            generated.append(token)
        return generated

    embed_layer = model.get_input_embeddings()
    for _ in range(max_new_tokens - 1):
        next_embed = embed_layer(
            torch.tensor([[token]], device=prefix_embeds.device)
        )
        out = model(inputs_embeds=next_embed, past_key_values=past, use_cache=True)
        past = out.past_key_values
        token = int(out.logits[0, -1].argmax().item())
        if token in stop_ids:
            break
        generated.append(token)
    return generated


def greedy_continue_batched(
    model,
    prefix_embeds_list: list,
    max_new_tokens: int,
    lora_modules=None,
    past_key_values=None,
) -> list[list[int]]:
    """Batched KV-cached greedy decode with left-padding and active-row EOS compaction.

    Works on both pure-NumPy mock models (when ``prefix_embeds_list`` contains
    ``np.ndarray`` elements of shape ``(seq_i, width)``) and PyTorch models (when
    elements are ``torch.Tensor`` of shape ``(seq_i, width)``).

    Rows that emit an EOS token are immediately compacted out of ``past_key_values``
    and ``attention_mask`` via ``select_batch_kv``, avoiding wasted compute while
    guaranteeing bit-exact token parity with ``batch_size=1``.
    """
    batch = len(prefix_embeds_list)
    if batch == 0:
        return []
    if max_new_tokens <= 0:
        return [[] for _ in range(batch)]

    if lora_modules is not None:
        set_lora_enabled(lora_modules, False)
    stop_ids = _extract_stop_ids(model)
    is_numpy = isinstance(prefix_embeds_list[0], np.ndarray)
    lengths = [int(p.shape[0]) for p in prefix_embeds_list]
    max_len = max(lengths)
    width = int(prefix_embeds_list[0].shape[-1])
    past_len = _past_seq_len(past_key_values)

    if is_numpy:
        dtype = prefix_embeds_list[0].dtype
        padded = np.zeros((batch, max_len, width), dtype=dtype)
        attn_mask = np.zeros((batch, past_len + max_len), dtype=np.int64)
        if past_len > 0:
            attn_mask[:, :past_len] = 1
        for i, emb in enumerate(prefix_embeds_list):
            seq_i = emb.shape[0]
            padded[i, max_len - seq_i :, :] = emb
            attn_mask[i, past_len + (max_len - seq_i) :] = 1
    else:
        import torch

        device = prefix_embeds_list[0].device
        dtype = prefix_embeds_list[0].dtype
        padded = torch.zeros((batch, max_len, width), device=device, dtype=dtype)
        attn_mask = torch.zeros((batch, past_len + max_len), device=device, dtype=torch.long)
        if past_len > 0:
            attn_mask[:, :past_len] = 1
        for i, emb in enumerate(prefix_embeds_list):
            seq_i = emb.shape[0]
            padded[i, max_len - seq_i :, :] = emb
            attn_mask[i, past_len + (max_len - seq_i) :] = 1

    call_kwargs = {
        "inputs_embeds": padded,
        "attention_mask": attn_mask,
        "use_cache": True,
    }
    if past_key_values is not None:
        call_kwargs["past_key_values"] = past_key_values
    out = model(**call_kwargs)
    past = getattr(out, "past_key_values", None)

    if is_numpy:
        next_tokens = np.argmax(out.logits[:, -1, :], axis=-1).astype(np.int64)
        tok_list = [int(t) for t in next_tokens.tolist()]
    else:
        next_tokens = out.logits[:, -1, :].argmax(dim=-1)
        tok_list = [int(t) for t in next_tokens.tolist()]

    results: list[list[int]] = [[] for _ in range(batch)]
    active_orig = list(range(batch))
    keep_local: list[int] = []
    for local_i, tok in enumerate(tok_list):
        if tok not in stop_ids:
            results[active_orig[local_i]].append(tok)
            keep_local.append(local_i)

    if not keep_local:
        return results

    if past is None:
        # Fallback for minimal mock models without KV cache: finish per active row.
        embed_layer = model.get_input_embeddings()
        for local_i in keep_local:
            orig_i = active_orig[local_i]
            tok = tok_list[local_i]
            embeds = prefix_embeds_list[orig_i]
            for _ in range(max_new_tokens - 1):
                if is_numpy:
                    next_emb = embed_layer(np.asarray([tok], dtype=np.int64))[0]
                    embeds = np.concatenate((embeds, next_emb[None]), axis=0)
                    logits = model(inputs_embeds=embeds[None], use_cache=False).logits[0, -1]
                    tok = int(np.argmax(logits))
                else:
                    import torch

                    next_emb = embed_layer(torch.tensor([tok], device=embeds.device))[0]
                    embeds = torch.cat((embeds, next_emb[None]), dim=0)
                    logits = model(inputs_embeds=embeds[None], use_cache=False).logits[0, -1]
                    tok = int(logits.argmax().item())
                if tok in stop_ids:
                    break
                results[orig_i].append(tok)
        return results

    # Compact finished rows immediately after prefill.
    if len(keep_local) < len(active_orig):
        past = select_batch_kv(past, keep_local)
        if is_numpy:
            idx_np = np.asarray(keep_local, dtype=np.int64)
            attn_mask = attn_mask[idx_np]
            next_tokens = next_tokens[idx_np]
        else:
            import torch

            idx_t = torch.tensor(keep_local, dtype=torch.long, device=attn_mask.device)
            attn_mask = attn_mask.index_select(0, idx_t)
            next_tokens = next_tokens.index_select(0, idx_t)
        active_orig = [active_orig[i] for i in keep_local]

    embed_layer = model.get_input_embeddings()
    for _ in range(max_new_tokens - 1):
        if not active_orig:
            break
        if is_numpy:
            step_emb = embed_layer(next_tokens[:, None])
            ones = np.ones((len(active_orig), 1), dtype=attn_mask.dtype)
            attn_mask = np.concatenate((attn_mask, ones), axis=1)
        else:
            import torch

            step_emb = embed_layer(next_tokens[:, None])
            ones = torch.ones((len(active_orig), 1), device=attn_mask.device, dtype=attn_mask.dtype)
            attn_mask = torch.cat((attn_mask, ones), dim=1)

        out = model(
            inputs_embeds=step_emb,
            attention_mask=attn_mask,
            past_key_values=past,
            use_cache=True,
        )
        past = out.past_key_values
        if is_numpy:
            next_tokens = np.argmax(out.logits[:, -1, :], axis=-1).astype(np.int64)
            tok_list = [int(t) for t in next_tokens.tolist()]
        else:
            next_tokens = out.logits[:, -1, :].argmax(dim=-1)
            tok_list = [int(t) for t in next_tokens.tolist()]

        keep_local = []
        for local_i, tok in enumerate(tok_list):
            if tok not in stop_ids:
                results[active_orig[local_i]].append(tok)
                keep_local.append(local_i)

        if not keep_local:
            break
        if len(keep_local) < len(active_orig):
            past = select_batch_kv(past, keep_local)
            if is_numpy:
                idx_np = np.asarray(keep_local, dtype=np.int64)
                attn_mask = attn_mask[idx_np]
                next_tokens = next_tokens[idx_np]
            else:
                import torch

                idx_t = torch.tensor(keep_local, dtype=torch.long, device=attn_mask.device)
                attn_mask = attn_mask.index_select(0, idx_t)
                next_tokens = next_tokens.index_select(0, idx_t)
            active_orig = [active_orig[i] for i in keep_local]

    return results


def score_isolated_qa_row(
    model,
    encoder,
    embed,
    row: dict,
    tokenizer,
    *,
    soft_tokens: int | None = None,
    width: int | None = None,
    zero_memory: bool = False,
    max_new_tokens: int = 48,
) -> dict:
    """Run greedy decode on isolated QA and score against gold response."""
    import torch

    device = next(model.parameters()).device
    soft = soft_tokens if soft_tokens is not None else encoder.soft_tokens
    dim = width if width is not None else encoder.width
    doc_ids = torch.tensor(row["document_ids"], device=device)
    q_ids = torch.tensor(row["question_ids"], device=device)
    doc_emb = embed(doc_ids)
    q_emb = embed(q_ids)
    past = None
    if getattr(encoder, "inject", "soft_prompt") == "kv" and not zero_memory:
        past, memory = encoder.encode_kv(doc_emb[None])
    elif zero_memory:
        memory = torch.zeros(1, soft, dim, device=device, dtype=doc_emb.dtype)
        if getattr(encoder, "inject", "soft_prompt") == "kv":
            # Empty past: question-only baseline (no memory KV).
            past = None
    else:
        memory = encoder.encode(doc_emb[None])
    prefix = encoder.qa_prefix(memory, q_emb[None])[0]
    pred_ids = greedy_continue(
        model, prefix, max_new_tokens, encoder.lora_modules, past_key_values=past,
    )
    pred = tokenizer.decode(pred_ids, skip_special_tokens=True)
    gold = row["response"]
    scores = fact_recall_scores(pred, gold)
    scores.update({
        "pred": pred,
        "gold": gold,
        "zero_summary": zero_memory,
        "prompt_tokens": len(row["document_ids"]),
        "inject": getattr(encoder, "inject", "soft_prompt"),
    })
    return scores


def evaluate_greedy_fact(
    model,
    encoder,
    embed,
    rows: list[dict],
    tokenizer,
    *,
    limit: int = 0,
    max_new_tokens: int = 48,
    zero_memory: bool = False,
    batch_size: int = 1,
) -> dict:
    """Aggregate greedy fact-recall on validation rows (isolated QA)."""
    import torch

    subset = rows[:limit] if limit and limit > 0 else rows
    with torch.no_grad():
        if batch_size <= 1 or len(subset) <= 1:
            scored = [
                score_isolated_qa_row(
                    model, encoder, embed, row, tokenizer,
                    zero_memory=zero_memory, max_new_tokens=max_new_tokens,
                )
                for row in subset
            ]
        else:
            device = next(model.parameters()).device
            soft = encoder.soft_tokens
            dim = encoder.width
            inject_mode = getattr(encoder, "inject", "soft_prompt")
            scored_by_idx: list[dict | None] = [None] * len(subset)
            buckets = make_length_buckets(subset, batch_size)
            for bucket in buckets:
                prefixes = []
                pasts = []
                for _orig_idx, row in bucket:
                    doc_ids = torch.tensor(row["document_ids"], device=device)
                    q_ids = torch.tensor(row["question_ids"], device=device)
                    doc_emb = embed(doc_ids)
                    q_emb = embed(q_ids)
                    past = None
                    if inject_mode == "kv" and not zero_memory:
                        past, memory = encoder.encode_kv(doc_emb[None])
                    elif zero_memory:
                        memory = torch.zeros(1, soft, dim, device=device, dtype=doc_emb.dtype)
                    else:
                        memory = encoder.encode(doc_emb[None])
                    prefixes.append(encoder.qa_prefix(memory, q_emb[None])[0])
                    pasts.append(past)

                batched_past = _concat_batch_kv(pasts)
                pred_id_lists = greedy_continue_batched(
                    model,
                    prefixes,
                    max_new_tokens,
                    encoder.lora_modules,
                    past_key_values=batched_past,
                )
                for (orig_idx, row), pred_ids in zip(bucket, pred_id_lists):
                    pred = tokenizer.decode(pred_ids, skip_special_tokens=True)
                    gold = row["response"]
                    scores = fact_recall_scores(pred, gold)
                    scores.update({
                        "pred": pred,
                        "gold": gold,
                        "zero_summary": zero_memory,
                        "prompt_tokens": len(row["document_ids"]),
                        "inject": inject_mode,
                    })
                    scored_by_idx[orig_idx] = scores
            scored = [s for s in scored_by_idx if s is not None]

    summary = summarize_scores(scored)
    summary["metric"] = "greedy_fact_recall"
    summary["inject"] = getattr(encoder, "inject", "soft_prompt")
    summary["samples"] = [
        {"pred": r["pred"], "gold": r["gold"], "primary_score": r["primary_score"]}
        for r in scored[:3]
    ]
    return summary
