"""Unit tests for Round 5 photon_adapter bug fixes and optimizations (no torch required)."""
from __future__ import annotations

from pathlib import Path

from photon_adapter.data import load_jsonl
from photon_adapter.metrics import (
    contains_gold,
    digit_em,
    exact_match,
    fact_recall_scores,
    field_em,
    normalize_text,
    token_f1,
)
from photon_adapter.runtime_utils import _spans_from_offsets


def test_load_jsonl_preserves_fact_lines_on_real_dataset():
    train_path = Path(__file__).resolve().parents[1] / "data" / "train.jsonl"
    rows = load_jsonl(train_path)
    assert len(rows) > 0
    with_facts = [r for r in rows if r.get("fact_lines")]
    assert len(with_facts) == len(rows), "load_jsonl must preserve fact_lines for all split rows"
    assert all(isinstance(s, str) and s for s in rows[0]["fact_lines"])


def test_spans_from_offsets_exact_alignment():
    doc = "Alpha beta CODE=4291; CITY=Tokyo gamma"
    # Tokenize by whitespace with exact char offsets
    offsets = []
    pos = 0
    for tok in doc.split(" "):
        start = doc.index(tok, pos)
        end = start + len(tok)
        offsets.append((start, end))
        pos = end
    spans = _spans_from_offsets(doc, offsets, ["CODE=4291; CITY=Tokyo"])
    assert spans == [[2, 4]]


def test_metrics_fact_recall_scores_parity():
    cases = [
        ("42", "42"),
        ("The answer is 42.", "42"),
        ("42 and 99", "42"),
        ("CODE=AX9; AGENT=Kiro; CITY=Osaka; DAY=Mon", "CODE=AX9; AGENT=Kiro; CITY=Osaka; DAY=Mon"),
        ("CODE=AX9; AGENT=Other; CITY=Osaka; DAY=Tue", "CODE=AX9; AGENT=Kiro; CITY=Osaka; DAY=Mon"),
        ("  Hello   WORLD \n", "hello world"),
        ("", "42"),
    ]
    for pred, gold in cases:
        got = fact_recall_scores(pred, gold)
        fields = field_em(pred, gold)
        em = exact_match(pred, gold)
        digits = digit_em(pred, gold)
        contain = contains_gold(pred, gold)
        f1 = token_f1(pred, gold)
        if normalize_text(gold).lstrip("+-").isdigit() and not digits:
            f1 = 0.0
        assert got["exact_match"] == em
        assert got["digit_em"] == digits
        assert got["contains_gold"] == contain
        assert abs(got["token_f1"] - f1) < 1e-12
        assert abs(got["field_em_mean"] - float(fields.get("field_em_mean", em))) < 1e-12
