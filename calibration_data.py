"""Shared input and sidecar I/O for PHOTON calibrators."""
from collections import OrderedDict
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

try:
    from gguf import GGUFWriter
except ImportError:  # pragma: no cover
    GGUFWriter = None
import numpy as np

_IO_BUFFER_BYTES = 1024 * 1024  # 1 MiB buffered streaming I/O
_EXAMPLES_CACHE_MAX_ENTRIES = 32
_TOKENIZE_CACHE_MAX_ENTRIES = 16
_EXAMPLES_CACHE: OrderedDict[tuple[str, int, int], list[dict]] = OrderedDict()
_TOKENIZE_CACHE: OrderedDict[tuple, list[dict]] = OrderedDict()


class TorchBackendUnavailable(ValueError):
    """The installed Transformers backend cannot load the frozen GGUF."""


def clear_caches() -> None:
    """Clear in-memory JSONL example and tokenization caches."""
    _EXAMPLES_CACHE.clear()
    _TOKENIZE_CACHE.clear()


def examples(file, *, use_cache: bool = True):
    file_path = Path(file)
    cache_key = None
    if use_cache:
        stat = file_path.stat()
        cache_key = (str(file_path.resolve()), stat.st_mtime_ns, stat.st_size)
        cached = _EXAMPLES_CACHE.get(cache_key)
        if cached is not None:
            _EXAMPLES_CACHE.move_to_end(cache_key)
            return [{"prompt": row["prompt"], "response": row["response"]} for row in cached]

    rows = []
    with open(file_path, "rb", buffering=_IO_BUFFER_BYTES) as handle:
        for raw_line in handle:
            if not raw_line.strip():
                continue
            example = json.loads(raw_line)
            prompt = example.get("prompt")
            response = example.get("response")
            if not (isinstance(prompt, str) and prompt and isinstance(response, str) and response):
                raise ValueError(f"{file} requires nonempty prompt and response strings")
            rows.append({"prompt": prompt, "response": response})
    if not rows:
        raise ValueError(f"{file} contains no examples")

    if use_cache and cache_key is not None:
        _EXAMPLES_CACHE[cache_key] = rows
        while len(_EXAMPLES_CACHE) > _EXAMPLES_CACHE_MAX_ENTRIES:
            _EXAMPLES_CACHE.popitem(last=False)
        return [{"prompt": row["prompt"], "response": row["response"]} for row in rows]
    return rows


def _stat_fingerprint(path_like) -> tuple[str, int, int]:
    path = Path(path_like)
    try:
        st = path.stat()
        return (str(path.resolve()), st.st_mtime_ns, st.st_size)
    except OSError:
        return (str(path), 0, 0)


def _rows_fingerprint(rows) -> str:
    hasher = hashlib.sha256()
    for row in rows:
        hasher.update(json.dumps(row, ensure_ascii=False, sort_keys=True).encode("utf-8"))
        hasher.update(b"\n")
    return hasher.hexdigest()


def _clone_encoded(encoded: list[dict]) -> list[dict]:
    cloned = []
    for item in encoded:
        copy = dict(item)
        if isinstance(copy.get("ids"), list):
            copy["ids"] = list(copy["ids"])
        cloned.append(copy)
    return cloned


def encode_examples(worker, source, rows, *, use_cache: bool = True):
    cache_key = None
    if use_cache:
        cache_key = (
            _stat_fingerprint(worker),
            _stat_fingerprint(source),
            _rows_fingerprint(rows),
        )
        cached = _TOKENIZE_CACHE.get(cache_key)
        if cached is not None:
            _TOKENIZE_CACHE.move_to_end(cache_key)
            return _clone_encoded(cached)

    # Deduplicate identical rows before spawning the native tokenizer subprocess.
    unique_rows = []
    unique_index = {}
    row_to_unique = []
    dumps = json.JSONEncoder(ensure_ascii=False, sort_keys=True).encode
    for row in rows:
        sig = dumps(row)
        idx = unique_index.get(sig)
        if idx is None:
            idx = len(unique_rows)
            unique_index[sig] = idx
            unique_rows.append(row)
        row_to_unique.append(idx)

    raw = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in unique_rows)
    call = subprocess.run([str(Path(worker).resolve()), "tokenize-portable", str(source)],
                          input=raw, encoding="utf-8", capture_output=True, timeout=240,
                          env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
    if call.returncode:
        raise ValueError(call.stderr.strip().splitlines()[-1])
    unique_encoded = [json.loads(line) for line in call.stdout.splitlines()]
    if len(unique_encoded) != len(unique_rows):
        raise ValueError("tokenizer returned an incomplete calibration batch")

    encoded = [unique_encoded[idx] for idx in row_to_unique]
    if use_cache and cache_key is not None:
        _TOKENIZE_CACHE[cache_key] = encoded
        while len(_TOKENIZE_CACHE) > _TOKENIZE_CACHE_MAX_ENTRIES:
            _TOKENIZE_CACHE.popitem(last=False)
    return _clone_encoded(encoded)


def tokenize(worker, source, rows, maximum, chunk, *, use_cache: bool = True):
    encoded = encode_examples(worker, source, rows, use_cache=use_cache)
    if any(
            not chunk <= row["prompt_tokens"] < len(row["ids"]) <= maximum for row in encoded):
        raise ValueError("every calibration prompt must reach its first chunk and fit the token budget")
    return encoded


def write_sidecar(path, source, config, audit, tensors):
    if GGUFWriter is None:
        raise ImportError("write_sidecar requires the 'gguf' package to be installed")
    if path.exists():
        raise FileExistsError(path)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        temporary = Path(tmp) / "sidecar.gguf"
        writer = GGUFWriter(temporary, "photon_hiergen")
        try:
            writer.add_string("photon.source_sha256", source)
            for key, value in config.items():
                writer.add_uint32("photon." + key, value)
            writer.add_string("photon.calibration", json.dumps(audit, ensure_ascii=False, sort_keys=True))
            for name, tensor in tensors.items():
                writer.add_tensor("photon." + name, np.ascontiguousarray(tensor, dtype=np.float32))
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_tensors_to_file()
        finally:
            writer.close()
        if os.name == "nt":
            os.rename(temporary, path)
        else:
            os.link(temporary, path)
