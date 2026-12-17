"""JSONL loaders and length-bucketed batching for PHOTON-Adapter encoder training."""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Iterator, Sequence
import json
from pathlib import Path
import random

_IO_BUFFER_BYTES = 1024 * 1024  # 1 MiB buffered streaming I/O
_JSONL_CACHE_MAX_ENTRIES = 32
_JSONL_CACHE: OrderedDict[tuple[str, int, int], list[dict]] = OrderedDict()


def clear_jsonl_cache() -> None:
    """Clear the in-memory stat-keyed JSONL file cache."""
    _JSONL_CACHE.clear()


def _parse_jsonl_line(path: Path, line_no: int, raw_line: bytes) -> dict:
    try:
        example = json.loads(raw_line)
    except json.JSONDecodeError as error:
        raise ValueError(f"{path}:{line_no}: invalid JSON") from error
    if not (isinstance(example.get("response"), str) and example["response"]):
        raise ValueError(f"{path}:{line_no}: requires nonempty response string")
    doc = example.get("document")
    question = example.get("question")
    has_split = isinstance(doc, str) and bool(doc) and isinstance(question, str) and bool(question)
    prompt = example.get("prompt")
    has_prompt = isinstance(prompt, str) and bool(prompt)
    if not (has_split or has_prompt):
        raise ValueError(
            f"{path}:{line_no}: requires prompt/response or document/question/response"
        )
    row = {"response": example["response"]}
    if has_split:
        row["document"] = doc
        row["question"] = question
        row["prompt"] = prompt or (doc + "\n" + question)
    else:
        row["prompt"] = prompt
    if "fact_lines" in example and isinstance(example["fact_lines"], list):
        row["fact_lines"] = example["fact_lines"]
    return row


def iter_jsonl(path: Path) -> Iterator[dict]:
    """Stream validated JSONL rows using a 1 MiB binary read buffer."""
    file_path = Path(path)
    with open(file_path, "rb", buffering=_IO_BUFFER_BYTES) as handle:
        for line_no, raw_line in enumerate(handle, 1):
            if not raw_line.strip():
                continue
            yield _parse_jsonl_line(file_path, line_no, raw_line)


def load_jsonl(path: Path, *, use_cache: bool = True) -> list[dict]:
    """Load JSONL examples via buffered streaming with stat-keyed LRU caching."""
    file_path = Path(path)
    cache_key: tuple[str, int, int] | None = None
    if use_cache:
        stat = file_path.stat()
        cache_key = (str(file_path.resolve()), stat.st_mtime_ns, stat.st_size)
        cached = _JSONL_CACHE.get(cache_key)
        if cached is not None:
            _JSONL_CACHE.move_to_end(cache_key)
            return [dict(row) for row in cached]

    rows = list(iter_jsonl(file_path))
    if not rows:
        raise ValueError(f"{file_path} contains no examples")

    if use_cache and cache_key is not None:
        _JSONL_CACHE[cache_key] = rows
        while len(_JSONL_CACHE) > _JSONL_CACHE_MAX_ENTRIES:
            _JSONL_CACHE.popitem(last=False)
        return [dict(row) for row in rows]
    return rows


def split_prompt_sets(train: list[dict], validation: list[dict]) -> None:
    key = "document" if "document" in train[0] else "prompt"
    overlap = {row[key] for row in train} & {row[key] for row in validation}
    if overlap:
        raise ValueError("train and validation prompts must be distinct")


class LengthBucketSampler:
    """Deterministic seeded batch sampler that groups similar-length examples.

    Partitions shuffled sample indices into mega-batches of
    ``batch_size * mega_batch_mult`` items, sorts each mega-batch by sequence
    length, slices contiguous batches of ``batch_size``, and deterministically
    shuffles batch order. Compatible with ``torch.utils.data.DataLoader``
    (as ``batch_sampler``) and usable without ``torch`` installed.
    """

    def __init__(
        self,
        lengths: Sequence[int],
        batch_size: int,
        *,
        seed: int = 0,
        mega_batch_mult: int = 50,
        drop_last: bool = False,
        epoch: int = 0,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        if mega_batch_mult < 1:
            raise ValueError("mega_batch_mult must be >= 1")
        self.lengths = tuple(int(length) for length in lengths)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.mega_batch_mult = int(mega_batch_mult)
        self.drop_last = bool(drop_last)
        self.epoch = int(epoch)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        n = len(self.lengths)
        if self.drop_last:
            return n // self.batch_size
        return (n + self.batch_size - 1) // self.batch_size

    def __iter__(self) -> Iterator[list[int]]:
        n = len(self.lengths)
        if n == 0:
            return
        rng = random.Random(self.seed + self.epoch)
        indices = list(range(n))
        rng.shuffle(indices)

        mega_size = self.batch_size * self.mega_batch_mult
        lengths = self.lengths
        batches: list[list[int]] = []

        for start in range(0, n, mega_size):
            mega = indices[start : start + mega_size]
            mega.sort(key=lengths.__getitem__)
            for b_start in range(0, len(mega), self.batch_size):
                batch = mega[b_start : b_start + self.batch_size]
                if self.drop_last and len(batch) < self.batch_size:
                    continue
                batches.append(batch)

        rng.shuffle(batches)
        yield from batches


def _default_row_length(row) -> int:
    if isinstance(row, dict):
        if "ids" in row:
            return len(row["ids"])
        if "document_ids" in row:
            return len(row["document_ids"])
        if "prompt" in row:
            return len(row["prompt"]) + len(row.get("response", ""))
    return len(row)


def length_bucket_batches(
    rows: Sequence,
    batch_size: int,
    *,
    length_fn: Callable | None = None,
    seed: int = 0,
    epoch: int = 0,
    mega_batch_mult: int = 50,
    drop_last: bool = False,
) -> list[list]:
    """Group ``rows`` into length-bucketed batches with deterministic shuffling."""
    fn = length_fn or _default_row_length
    lengths = [fn(row) for row in rows]
    sampler = LengthBucketSampler(
        lengths,
        batch_size,
        seed=seed,
        mega_batch_mult=mega_batch_mult,
        drop_last=drop_last,
        epoch=epoch,
    )
    return [[rows[idx] for idx in batch] for batch in sampler]
