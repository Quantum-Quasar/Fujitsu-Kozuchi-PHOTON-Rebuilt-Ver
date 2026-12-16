"""Greedy fact-recall evaluation for ICAE memory slots (document blocked)."""
from __future__ import annotations

from photon_adapter.icae_encoder import ICAEEncoder, shallow_copy_kv
from photon_adapter.lora_inject import set_lora_enabled
from photon_adapter.metrics import fact_recall_scores, summarize_scores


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
    config = getattr(model, "generation_config", None)
    eos = getattr(config, "eos_token_id", None)
    if eos is None:
        eos = getattr(getattr(model, "config", None), "eos_token_id", None)
    stop_ids = set(eos) if isinstance(eos, (list, tuple, set)) else {eos}
    generated = []
    if lora_modules is not None:
        set_lora_enabled(lora_modules, False)

    # Use KV-cached decoding for both soft-prompt (past_key_values=None) and KV-injected
    # modes to avoid O(T^2) full-prefix re-encoding on every generated token.
    call_kwargs = {"inputs_embeds": prefix_embeds[None], "use_cache": True}
    if past_key_values is not None:
        past_copy = shallow_copy_kv(past_key_values)
        call_kwargs["past_key_values"] = past_copy
        rope_offset = getattr(past_copy, "_photon_rope_offset", None)
        if rope_offset is not None and rope_offset > 0:
            past_len = past_copy.get_seq_length() if hasattr(past_copy, "get_seq_length") else 0
            start = int(rope_offset) + int(past_len)
            call_kwargs["position_ids"] = torch.arange(
                start, start + prefix_embeds.shape[0], device=prefix_embeds.device, dtype=torch.long
            ).unsqueeze(0)
    else:
        rope_offset = None

    # Only project the last hidden state through lm_head during prefill (saves 99%+ lm_head FLOPs).
    use_split_head = hasattr(model, "model") and hasattr(model, "lm_head")
    if use_split_head:
        try:
            out = model.model(**call_kwargs)
        except TypeError:
            call_kwargs.pop("position_ids", None)
            out = model.model(**call_kwargs)
        past = getattr(out, "past_key_values", None)
        last_logits = model.lm_head(out.last_hidden_state[:, -1:, :])[0, 0]
    else:
        try:
            out = model(**call_kwargs)
        except TypeError:
            call_kwargs.pop("position_ids", None)
            out = model(**call_kwargs)
        past = getattr(out, "past_key_values", None)
        last_logits = out.logits[0, -1]

    next_tok_t = last_logits.argmax().view(1, 1)
    token = int(next_tok_t.item())
    if token in stop_ids:
        return generated
    generated.append(token)
    if past is None:
        # Fallback for minimal mock models that do not return past_key_values.
        embeds = prefix_embeds
        embed_layer = model.get_input_embeddings()
        for _ in range(max_new_tokens - 1):
            next_embed = embed_layer(next_tok_t.view(1))[0]
            embeds = torch.cat((embeds, next_embed[None]), dim=0)
            logits = model(inputs_embeds=embeds[None], use_cache=False).logits[0, -1]
            next_tok_t = logits.argmax().view(1, 1)
            token = int(next_tok_t.item())
            if token in stop_ids:
                break
            generated.append(token)
        return generated

    embed_layer = model.get_input_embeddings()
    cur_pos = (
        int(rope_offset) + (past.get_seq_length() if hasattr(past, "get_seq_length") else 0)
        if rope_offset is not None and rope_offset > 0
        else None
    )
    for _ in range(max_new_tokens - 1):
        # Keep next_tok_t on-device to avoid per-step CPU->GPU tensor allocation.
        next_embed = embed_layer(next_tok_t)
        step_kwargs = {"inputs_embeds": next_embed, "past_key_values": past, "use_cache": True}
        if cur_pos is not None:
            step_kwargs["position_ids"] = torch.tensor(
                [[cur_pos]], device=prefix_embeds.device, dtype=torch.long
            )
            cur_pos += 1
        if use_split_head:
            try:
                out = model.model(**step_kwargs)
            except TypeError:
                step_kwargs.pop("position_ids", None)
                out = model.model(**step_kwargs)
            past = out.past_key_values
            last_logits = model.lm_head(out.last_hidden_state[:, -1:, :])[0, 0]
        else:
            try:
                out = model(**step_kwargs)
            except TypeError:
                step_kwargs.pop("position_ids", None)
                out = model(**step_kwargs)
            past = out.past_key_values
            last_logits = out.logits[0, -1]
        next_tok_t = last_logits.argmax().view(1, 1)
        token = int(next_tok_t.item())
        if token in stop_ids:
            break
        generated.append(token)
    return generated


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
    q_ids = torch.tensor(row["question_ids"], device=device)
    q_emb = embed(q_ids)
    past = None
    if zero_memory:
        # Skip doc_ids H2D transfer and embedding lookup for zero_memory baselines.
        emb_dtype = getattr(getattr(embed, "weight", None), "dtype", q_emb.dtype)
        memory = torch.zeros(1, soft, dim, device=device, dtype=emb_dtype)
        if getattr(encoder, "inject", "soft_prompt") == "kv":
            # Empty past: question-only baseline (no memory KV).
            past = None
    else:
        doc_ids = torch.tensor(row["document_ids"], device=device)
        doc_emb = embed(doc_ids)
        if getattr(encoder, "inject", "soft_prompt") == "kv":
            past, memory = encoder.encode_kv(doc_emb[None])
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
) -> dict:
    """Aggregate greedy fact-recall on validation rows (isolated QA)."""
    import torch

    subset = rows[:limit] if limit and limit > 0 else rows
    with torch.inference_mode():
        scored = [
            score_isolated_qa_row(
                model, encoder, embed, row, tokenizer,
                zero_memory=zero_memory, max_new_tokens=max_new_tokens,
            )
            for row in subset
        ]
    summary = summarize_scores(scored)
    summary["metric"] = "greedy_fact_recall"
    summary["inject"] = getattr(encoder, "inject", "soft_prompt")
    summary["samples"] = [
        {"pred": r["pred"], "gold": r["gold"], "primary_score": r["primary_score"]}
        for r in scored[:3]
    ]
    return summary
