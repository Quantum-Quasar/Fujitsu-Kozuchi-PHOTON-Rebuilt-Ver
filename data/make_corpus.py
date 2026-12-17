"""Corpus with document / question / response for ICAE P0 (+ fact_lines for AE bias).

Mix of short (easy) and mid-length docs so local greedy digit_em can move before Vast.
"""
from __future__ import annotations

import argparse
from collections.abc import Iterable, Iterator
import json
from pathlib import Path

_IO_BUFFER_BYTES = 1024 * 1024  # 1 MiB buffered streaming write

CITIES = (
    "Kyoto", "Osaka", "Nagoya", "Sapporo", "Fukuoka", "Sendai", "Kobe", "Yokohama",
    "Hiroshima", "Naha", "Kanazawa", "Matsuyama",
)
AGENTS = (
    "Haru", "Rin", "Sora", "Mei", "Kai", "Yui", "Ren", "Aoi", "Nao", "Kou", "Mika", "Tou",
)
PRODUCTS = (
    "cedar crate", "iron latch", "silk ribbon", "oak pallet", "brass seal", "linen wrap",
)

_SLOTS = ("start", "middle", "early_end")
_QA_QUESTION = (
    "What is the access code for the green locker? Reply with only the three digits."
)
_RECON_QUESTION = (
    "Rewrite the three buried records in order as: "
    "CODE=<digits>; AGENT=<name>; CITY=<city>; DAY=<number>."
)

# Precomputed filler templates: (city, agent, product) cycles every 12 indices,
# and batch number cycles every 97 indices.
_LOG_PREFIX: tuple[str, ...] = tuple(f"Log {i:03d}: agent " for i in range(128))
_FILLER_BODY: tuple[tuple[str, ...], ...] = tuple(
    tuple(
        f"{AGENTS[(seed_mod * 3 + i_mod) % 12]} checked a "
        f"{PRODUCTS[(seed_mod + 2 * i_mod) % 6]} at depot "
        f"{CITIES[(seed_mod + i_mod) % 12]}; status=ok batch="
        for i_mod in range(12)
    )
    for seed_mod in range(12)
)
_BATCH_SUFFIX: tuple[str, ...] = tuple(f"{batch}." for batch in range(97))


def filler_lines(n: int, seed: int) -> list[str]:
    body_row = _FILLER_BODY[seed % 12]
    batch_suffix = _BATCH_SUFFIX
    if n <= len(_LOG_PREFIX):
        prefixes = _LOG_PREFIX
        return [
            prefixes[i] + body_row[i % 12] + batch_suffix[(seed + i) % 97]
            for i in range(n)
        ]
    return [
        f"Log {i:03d}: agent {body_row[i % 12]}{batch_suffix[(seed + i) % 97]}"
        for i in range(n)
    ]


def place(fact: str, fillers: list[str], slot: str) -> list[str]:
    if slot == "start":
        return [fact] + fillers
    if slot == "middle":
        mid = max(1, len(fillers) // 2)
        return fillers[:mid] + [fact] + fillers[mid:]
    cut = max(0, len(fillers) - 3)
    return fillers[:cut] + [fact] + fillers[cut:]


def pack(document: str, question: str, response: str, fact_lines: list[str]) -> dict:
    prompt = f"<|im_start|>user\n{document}\n{question}<|im_end|>\n<|im_start|>assistant\n"
    return {
        "document": document,
        "question": question,
        "response": response,
        "fact_lines": fact_lines,
        "prompt": prompt,
    }


def qa_example(idx: int, code: int, lines: int) -> dict:
    slot = _SLOTS[idx % 3]
    fact = f"Record: the access code for the green locker is {code}."
    body = "\n".join(place(fact, filler_lines(lines, code), slot))
    return pack(body, _QA_QUESTION, f"{code}", [fact])


def recon_example(idx: int, code: int, lines: int) -> dict:
    city = CITIES[code % len(CITIES)]
    agent = AGENTS[(code // 3) % len(AGENTS)]
    product = PRODUCTS[(code // 5) % len(PRODUCTS)]
    day = (code % 28) + 1
    facts = [
        f"Record: the access code for the green locker is {code}.",
        f"Memo: lead agent {agent} sealed the {product} bound for {city}.",
        f"Note: shipment window closes on day {day}.",
    ]
    body = filler_lines(lines, code + 17)
    span = max(3, int(len(body) * 0.7))
    positions = sorted({0, span // 3, (2 * span) // 3})
    for fact, pos in zip(facts, positions):
        body.insert(min(pos, len(body)), fact)
    response = f"CODE={code}; AGENT={agent}; CITY={city}; DAY={day}"
    return pack("\n".join(body), _RECON_QUESTION, response, facts)


def iter_rows(scale: int = 1) -> Iterator[dict]:
    """Stream corpus rows in constant memory (``scale=1`` matches default corpus)."""
    for rep in range(scale):
        code_offset = rep * 1000
        # Easy short docs (still >= ~64 tokens with ~10 log lines).
        for idx, base_code in enumerate(range(101, 141)):
            code = base_code + code_offset
            lines = 10 + (idx % 3)
            yield qa_example(idx, code, lines)
            if idx % 2 == 0:
                yield recon_example(idx, code + 400, lines + 4)
        # Mid-length (previous regime).
        for idx, base_code in enumerate(range(201, 261)):
            code = base_code + code_offset
            lines = 22 + (idx % 5) * 3
            yield qa_example(idx + 100, code, lines)
            yield recon_example(idx + 100, code + 300, lines)


def build_rows() -> list[dict]:
    return list(iter_rows())


def write_corpus_streaming(
    out_dir: Path,
    rows: Iterable[dict] | None = None,
    *,
    buffer_size: int = _IO_BUFFER_BYTES,
) -> dict:
    """Write ``train.jsonl`` and ``val.jsonl`` in a single buffered streaming pass."""
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    source = iter_rows() if rows is None else rows
    encode = json.JSONEncoder(ensure_ascii=False).encode

    train_count = 0
    val_count = 0
    easy = 0

    train_path = root / "train.jsonl"
    val_path = root / "val.jsonl"
    with (
        open(train_path, "w", encoding="utf-8", buffering=buffer_size) as train_fp,
        open(val_path, "w", encoding="utf-8", buffering=buffer_size) as val_fp,
    ):
        for i, row in enumerate(source):
            if row["document"].count("\n") < 20:
                easy += 1
            line = encode(row) + "\n"
            if i % 5 == 4:
                val_fp.write(line)
                val_count += 1
            else:
                train_fp.write(line)
                train_count += 1

    return {
        "train": train_count,
        "val": val_count,
        "total": train_count + val_count,
        "easy_approx": easy,
        "out_dir": str(root),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()
    root = args.out_dir or Path(__file__).resolve().parent
    summary = write_corpus_streaming(root)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
