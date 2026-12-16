"""JSONL loaders for PHOTON-Adapter encoder training."""
from __future__ import annotations

import json
from pathlib import Path


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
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
            row: dict = {"response": example["response"]}
            if has_split:
                row["document"] = example["document"]
                row["question"] = example["question"]
                row["prompt"] = example.get("prompt") or (
                    example["document"] + "\n" + example["question"]
                )
                raw_facts = example.get("fact_lines")
                if isinstance(raw_facts, list):
                    facts = [s for s in raw_facts if isinstance(s, str) and s]
                    if facts:
                        row["fact_lines"] = facts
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
