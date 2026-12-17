"""JSONL loaders and difficulty annotation for PHOTON-Adapter encoder training."""
from __future__ import annotations

import json
import re
from pathlib import Path

_DIGIT_RE = re.compile(r"\d+")
_FIELD_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\s*=")


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            example = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"{path}:{line_no}: invalid JSON") from error
        if not (isinstance(example.get("response"), str) and example["response"]):
            raise ValueError(f"{path}:{line_no}: requires nonempty response string")
        has_split = all(
            isinstance(example.get(key), str) and example[key]
            for key in ("document", "question")
        )
        has_prompt = isinstance(example.get("prompt"), str) and example["prompt"]
        if not (has_split or has_prompt):
            raise ValueError(
                f"{path}:{line_no}: requires prompt/response or document/question/response"
            )
        row = {"response": example["response"]}
        if has_split:
            row["document"] = example["document"]
            row["question"] = example["question"]
            row["prompt"] = example.get("prompt") or (
                example["document"] + "\n" + example["question"]
            )
        else:
            row["prompt"] = example["prompt"]
        rows.append(row)
    if not rows:
        raise ValueError(f"{path} contains no examples")
    return rows


def split_prompt_sets(train: list[dict], validation: list[dict]) -> None:
    key = "document" if "document" in train[0] else "prompt"
    overlap = {row[key] for row in train} & {row[key] for row in validation}
    if overlap:
        raise ValueError("train and validation prompts must be distinct")


def _raw_difficulty(row: dict) -> float:
    """Compute an unnormalized scalar difficulty heuristic for a single example."""
    context = row.get("document") or row.get("prompt") or ""
    question = row.get("question") or ""
    response = row.get("response") or ""
    ctx_words = len(context.split())
    resp_words = len(response.split())
    q_words = len(question.split())
    digits = len(_DIGIT_RE.findall(response)) + 0.25 * len(_DIGIT_RE.findall(context))
    fields = len(_FIELD_RE.findall(response))
    return float(ctx_words) + 2.0 * float(resp_words) + 0.5 * float(q_words) + 4.0 * float(digits) + 5.0 * float(fields)


def annotate_difficulty(rows: list[dict], *, num_buckets: int = 3) -> list[dict]:
    """Return copies of ``rows`` annotated with ``difficulty_score`` in [0, 1] and ``difficulty_bucket``.

    Bucket ``0`` is easiest and ``num_buckets - 1`` is hardest. Uses rank-quantile
    bucketing so buckets are balanced even when raw lengths are skewed.
    """
    if num_buckets < 1:
        raise ValueError("num_buckets must be >= 1")
    if not rows:
        return []

    raw_scores = [_raw_difficulty(row) for row in rows]
    lo = min(raw_scores)
    hi = max(raw_scores)
    span = hi - lo

    n = len(rows)
    order = sorted(range(n), key=lambda idx: (raw_scores[idx], idx))
    bucket_by_idx = [0] * n
    for rank, idx in enumerate(order):
        bucket_by_idx[idx] = min(num_buckets - 1, (rank * num_buckets) // n)

    annotated: list[dict] = []
    for idx, row in enumerate(rows):
        copy = dict(row)
        norm = 0.0 if span <= 0.0 else (raw_scores[idx] - lo) / span
        copy["difficulty_score"] = float(norm)
        copy["difficulty_bucket"] = int(bucket_by_idx[idx])
        annotated.append(copy)
    return annotated
