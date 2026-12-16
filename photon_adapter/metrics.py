"""Diagnostics: greedy fact recall, reconstruction EM/F1, compression stats."""
from __future__ import annotations

import re
from collections import Counter


_INTEGER = re.compile(r"[+\-]?[0-9]+")
# Capture a whole numeric expression (not a substring of an identifier,
# decimal, or thousands-formatted number).
_NUMERIC_RUN = re.compile(r"(?<![\w+\-.,])[+\-]?[0-9]+(?:[.,][0-9]+)*(?!\w|[.,][0-9])")
_FIELD_RE = re.compile(r"(CODE|AGENT|CITY|DAY)=([^;]+)")


def normalize_text(text: str) -> str:
    return " ".join(text.lower().split())


def exact_match(pred: str, gold: str) -> float:
    return 1.0 if normalize_text(pred) == normalize_text(gold) else 0.0


def _token_f1_norm(p_norm: str, g_norm: str) -> float:
    pred_toks = p_norm.split()
    gold_toks = g_norm.split()
    if not pred_toks and not gold_toks:
        return 1.0
    if not pred_toks or not gold_toks:
        return 0.0
    common = Counter(pred_toks) & Counter(gold_toks)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_toks)
    recall = overlap / len(gold_toks)
    return 2 * precision * recall / (precision + recall)


def token_f1(pred: str, gold: str) -> float:
    return _token_f1_norm(normalize_text(pred), normalize_text(gold))


def contains_gold(pred: str, gold: str) -> float:
    """1 if normalized gold appears as a substring of pred (partial fact hit)."""
    g = normalize_text(gold)
    if not g:
        return 0.0
    if _INTEGER.fullmatch(g):
        return float(_NUMERIC_RUN.findall(normalize_text(pred)) == [g])
    return 1.0 if g in normalize_text(pred) else 0.0


def digit_em(pred: str, gold: str) -> float:
    """A short numeric answer must contain exactly one matching whole number."""
    expected = normalize_text(gold)
    if not _INTEGER.fullmatch(expected):
        return 1.0 if normalize_text(pred) == expected else 0.0
    return float(_NUMERIC_RUN.findall(normalize_text(pred)) == [expected])


def field_em(pred: str, gold: str) -> dict[str, float]:
    """Parse CODE=/AGENT=/CITY=/DAY= style recon answers when present."""
    pred_map = {k.upper(): v.strip() for k, v in _FIELD_RE.findall(pred)}
    gold_map = {k.upper(): v.strip() for k, v in _FIELD_RE.findall(gold)}
    em = exact_match(pred, gold)
    if not gold_map:
        return {"full_em": em}
    keys = sorted(gold_map)
    hits = [exact_match(pred_map.get(k, ""), gold_map[k]) for k in keys]
    return {
        "full_em": em,
        "field_em_mean": sum(hits) / len(hits),
        **{f"em_{k.lower()}": hits[i] for i, k in enumerate(keys)},
    }


def fact_recall_scores(pred: str, gold: str) -> dict[str, float]:
    """Primary greedy-fact bundle used to rank compression / injector recipes."""
    p_norm = normalize_text(pred)
    g_norm = normalize_text(gold)
    em = 1.0 if p_norm == g_norm else 0.0

    pred_map = {k.upper(): v.strip() for k, v in _FIELD_RE.findall(pred)}
    gold_map = {k.upper(): v.strip() for k, v in _FIELD_RE.findall(gold)}
    field_scores: dict[str, float] = {}
    if gold_map:
        keys = sorted(gold_map)
        hits = [
            1.0 if normalize_text(pred_map.get(k, "")) == normalize_text(gold_map[k]) else 0.0
            for k in keys
        ]
        field_mean = sum(hits) / len(hits)
        for i, k in enumerate(keys):
            field_scores[f"em_{k.lower()}"] = hits[i]
    else:
        field_mean = em

    is_int = bool(_INTEGER.fullmatch(g_norm))
    if is_int:
        digits = float(_NUMERIC_RUN.findall(p_norm) == [g_norm])
        contain = digits if g_norm else 0.0
        f1 = _token_f1_norm(p_norm, g_norm) if digits else 0.0
    else:
        digits = em
        contain = (1.0 if g_norm in p_norm else 0.0) if g_norm else 0.0
        f1 = _token_f1_norm(p_norm, g_norm)

    # Soft primary: EM dominates, then field/digit/contains/F1 for partial credit.
    primary = (
        0.45 * em
        + 0.25 * field_mean
        + 0.15 * digits
        + 0.10 * contain
        + 0.05 * f1
    )
    return {
        "exact_match": em,
        "token_f1": f1,
        "contains_gold": contain,
        "digit_em": digits,
        "field_em_mean": field_mean,
        "primary_score": primary,
        **field_scores,
    }


def rank_recipes(rows: list[dict], key: str = "primary_score") -> list[dict]:
    """Sort recipe sweep rows by higher-is-better greedy fact metric."""
    return sorted(rows, key=lambda row: float(row.get(key, 0.0)), reverse=True)


def compression_report(prompt_tokens: int, soft_tokens: int, target_ratio: float = 4.0) -> dict:
    ratio = prompt_tokens / max(soft_tokens, 1)
    return {
        "prompt_tokens": prompt_tokens,
        "soft_tokens": soft_tokens,
        "ratio": ratio,
        "target_ratio": target_ratio,
        "within_sweet_spot": ratio <= target_ratio * 2,
        "note": (
            "~4x is the ICAE-like sweet spot; >8x needs strong AE pretraining"
            if ratio > 8
            else "compression within a practical operating range"
        ),
    }


def summarize_scores(rows: list[dict]) -> dict:
    if not rows:
        return {"n": 0}
    # bool is a subclass of int — exclude flags/strings explicitly.
    keys = [
        k for k, v in rows[0].items()
        if type(v) in (int, float) and k != "prompt_tokens"
    ]
    out = {"n": len(rows)}
    for key in keys:
        values = [float(row[key]) for row in rows if type(row.get(key)) in (int, float)]
        if values:
            out[key] = sum(values) / len(values)
    if "prompt_tokens" in rows[0]:
        out["prompt_tokens_mean"] = sum(float(row["prompt_tokens"]) for row in rows) / len(rows)
    return out
