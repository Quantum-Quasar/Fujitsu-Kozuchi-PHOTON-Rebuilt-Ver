"""Unit tests for Round 2 adapter performance optimizations (CPU-only, no torch required)."""
from __future__ import annotations

import unittest

from photon_adapter.runtime_utils import _fact_token_spans


class _AdditiveTokenizer:
    def __init__(self, pieces: list[str]):
        self.pieces = pieces

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return "".join(self.pieces[i] for i in ids)


class _NonAdditiveTokenizer:
    """Simulates a tokenizer that strips leading whitespace on multi-token decode."""

    def __init__(self, pieces: list[str]):
        self.pieces = pieces

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return "".join(self.pieces[i] for i in ids).lstrip()


def _reference_fact_token_spans(tokenizer, document: str, document_ids: list[int], fact_lines: list[str]):
    spans = []
    for line in fact_lines:
        needle = line.strip()
        if not needle or needle not in document:
            continue
        char_start = document.index(needle)
        char_end = char_start + len(needle)
        lo, hi = 0, len(document_ids)
        while lo < hi:
            mid = (lo + hi) // 2
            if len(tokenizer.decode(document_ids[:mid], skip_special_tokens=True)) < char_end:
                lo = mid + 1
            else:
                hi = mid
        end_tok = max(1, min(len(document_ids), lo))
        lo, hi = 0, end_tok
        while lo < hi:
            mid = (lo + hi) // 2
            if len(tokenizer.decode(document_ids[:mid], skip_special_tokens=True)) <= char_start:
                lo = mid + 1
            else:
                hi = mid
        start_tok = max(0, min(end_tok - 1, lo - 1))
        if end_tok > start_tok:
            spans.append([start_tok, end_tok])
    return spans


class TestFactTokenSpans(unittest.TestCase):
    def test_additive_fast_path_matches_reference(self):
        pieces = ["Record ", "A: ", "42\n", "Note: ", "filler ", "text\n", "Record ", "B: ", "99\n"]
        tok = _AdditiveTokenizer(pieces)
        ids = list(range(len(pieces)))
        doc = tok.decode(ids)
        facts = ["Record A: 42", "Record B: 99", "missing line"]
        self.assertEqual(
            _fact_token_spans(tok, doc, ids, facts),
            _reference_fact_token_spans(tok, doc, ids, facts),
        )

    def test_non_additive_fallback_matches_reference(self):
        pieces = [" ", "Record ", "A: ", "42\n", "Record ", "B: ", "99\n"]
        tok = _NonAdditiveTokenizer(pieces)
        ids = list(range(len(pieces)))
        doc = tok.decode(ids)
        facts = ["Record A: 42", "Record B: 99"]
        self.assertEqual(
            _fact_token_spans(tok, doc, ids, facts),
            _reference_fact_token_spans(tok, doc, ids, facts),
        )

    def test_empty_inputs(self):
        tok = _AdditiveTokenizer(["a"])
        self.assertEqual(_fact_token_spans(tok, "", [], ["a"]), [])
        self.assertEqual(_fact_token_spans(tok, "a", [0], []), [])


if __name__ == "__main__":
    unittest.main()
