"""Diagnostics: greedy fact recall, reconstruction EM/F1, compression stats."""
from __future__ import annotations

import re
from collections import Counter

_WS = re.compile(r"\s+")
_FIELD = re.compile(r"(CODE|AGENT|CITY|DAY)=([^;]+)")
_INTEGER = re.compile(r"[+\-]?[0-9]+")
# Capture a whole numeric expression (not a substring of an identifier,
# decimal, or thousands-formatted number).
_NUMERIC_RUN = re.compile(r"(?<![\w+\-.,])[+\-]?[0-9]+(?:[.,][0-9]+)*(?!\w|[.,][0-9])")


def normalize_text(text: str) -> str:
    return _WS.sub(" ", text.strip().lower())


def exact_match(pred: str, gold: str) -> float:
    return 1.0 if normalize_text(pred) == normalize_text(gold) else 0.0


def _token_f1_norm(norm_pred: str, norm_gold: str) -> float:
    pred_toks = norm_pred.split()
    gold_toks = norm_gold.split()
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


def _digit_em_norm(norm_pred: str, norm_gold: str, gold_is_int: bool) -> float:
    if not gold_is_int:
        return 1.0 if norm_pred == norm_gold else 0.0
    return float(_NUMERIC_RUN.findall(norm_pred) == [norm_gold])


def contains_gold(pred: str, gold: str) -> float:
    """1 if normalized gold appears as a substring of pred (partial fact hit)."""
    g = normalize_text(gold)
    if not g:
        return 0.0
    p = normalize_text(pred)
    if _INTEGER.fullmatch(g):
        return float(_NUMERIC_RUN.findall(p) == [g])
    return 1.0 if g in p else 0.0


def digit_em(pred: str, gold: str) -> float:
    """A short numeric answer must contain exactly one matching whole number."""
    expected = normalize_text(gold)
    return _digit_em_norm(normalize_text(pred), expected, bool(_INTEGER.fullmatch(expected)))


def _field_em_with_norm(pred: str, gold: str, full_em: float) -> dict[str, float]:
    gold_matches = _FIELD.findall(gold)
    if not gold_matches:
        return {"full_em": full_em}
    gold_map = {k.upper(): v.strip() for k, v in gold_matches}
    pred_map = {k.upper(): v.strip() for k, v in _FIELD.findall(pred)}
    keys = sorted(gold_map)
    hits = [
        1.0 if normalize_text(pred_map.get(k, "")) == normalize_text(gold_map[k]) else 0.0
        for k in keys
    ]
    return {
        "full_em": full_em,
        "field_em_mean": sum(hits) / len(hits),
        **{f"em_{k.lower()}": hits[i] for i, k in enumerate(keys)},
    }


def field_em(pred: str, gold: str) -> dict[str, float]:
    """Parse CODE=/AGENT=/CITY=/DAY= style recon answers when present."""
    return _field_em_with_norm(pred, gold, exact_match(pred, gold))


def fact_recall_scores(pred: str, gold: str) -> dict[str, float]:
    """Primary greedy-fact bundle used to rank compression / injector recipes."""
    norm_pred = normalize_text(pred)
    norm_gold = normalize_text(gold)
    em = 1.0 if norm_pred == norm_gold else 0.0
    gold_is_int = bool(_INTEGER.fullmatch(norm_gold))
    fields = _field_em_with_norm(pred, gold, em)
    digits = _digit_em_norm(norm_pred, norm_gold, gold_is_int)
    if not norm_gold:
        contain = 0.0
    elif gold_is_int:
        contain = digits
    else:
        contain = 1.0 if norm_gold in norm_pred else 0.0
    if gold_is_int and not digits:
        # A wrong/ambiguous integer is not partial credit for text overlap.
        f1 = 0.0
    else:
        f1 = _token_f1_norm(norm_pred, norm_gold)
    field_mean = float(fields.get("field_em_mean", em))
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
        **{k: v for k, v in fields.items() if k.startswith("em_")},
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
