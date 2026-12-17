"""Inspect GGUF models and automatically package trained PHOTON HierGen weights."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading
import numpy as np

try:
    from gguf import GGUFReader, GGUFWriter, GGMLQuantizationType, GGUFValueType
except ImportError:  # pragma: no cover - optional when gguf-py is not installed
    GGUFReader = GGUFWriter = GGMLQuantizationType = GGUFValueType = None

from gpu import add_arguments, arguments as gpu_arguments, require_gpu

FORMATS = {"inkling2_photon", "photon_hiergen"}
PORTABLE = "photon-hiergen-portable-v1"
DEFAULT_WORKER = Path(__file__).resolve().parent / ".build" / ("photon-core.exe" if os.name == "nt" else "photon-core")
IO_BUFFER_SIZE = 4 * 1024 * 1024  # 4 MiB streaming I/O buffer
_GGUF_MAGIC = b"GGUF"

_CACHE_LOCK = threading.Lock()
_DIGEST_CACHE: dict[tuple[str, int, int], str] = {}
_METADATA_CACHE: dict[tuple[str, int, int], dict] = {}


def _require_gguf():
    if GGUFReader is None or GGUFWriter is None:
        raise ImportError("gguf package is required for GGUF inspection and conversion")


def _file_stat_key(path: Path) -> tuple[str, int, int]:
    resolved = path.resolve()
    st = resolved.stat()
    return (str(resolved), st.st_size, st.st_mtime_ns)


def clear_digest_cache() -> None:
    """Clear cached file SHA-256 digests and sidecar metadata."""
    with _CACHE_LOCK:
        _DIGEST_CACHE.clear()
        _METADATA_CACHE.clear()


def get(reader, key):
    field = reader.get_field(key)
    if field is None:
        raise ValueError(f"GGUF metadata is missing {key}")
    return field.contents()


def digest(path, *, use_cache: bool = True, buffer_size: int = IO_BUFFER_SIZE) -> str:
    """Compute SHA-256 hex digest using chunked 4 MiB buffered streaming I/O.

    Caches digests in-process keyed by (resolved_path, size, mtime_ns) to avoid
    redundant full-file re-reads across inspect/convert/sidecar steps.
    """
    file_path = Path(path)
    cache_key = _file_stat_key(file_path) if use_cache else None
    if cache_key is not None:
        with _CACHE_LOCK:
            cached = _DIGEST_CACHE.get(cache_key)
            if cached is not None:
                return cached

    with file_path.open("rb", buffering=buffer_size) as stream:
        if hasattr(hashlib, "file_digest"):
            hex_digest = hashlib.file_digest(stream, "sha256").hexdigest()
        else:  # pragma: no cover - Python < 3.11 fallback
            hasher = hashlib.sha256()
            buf = bytearray(buffer_size)
            view = memoryview(buf)
            while True:
                n = stream.readinto(buf)
                if not n:
                    break
                hasher.update(view[:n])
            hex_digest = hasher.hexdigest()

    if cache_key is not None:
        with _CACHE_LOCK:
            _DIGEST_CACHE[cache_key] = hex_digest
    return hex_digest


def stream_copy_file(src, dst, *, buffer_size: int = IO_BUFFER_SIZE) -> int:
    """Copy a file using zero-copy os.sendfile when available, falling back to 4 MiB streaming I/O."""
    src_path = Path(src)
    dst_path = Path(dst)
    total_bytes = src_path.stat().st_size
    if total_bytes == 0:
        dst_path.write_bytes(b"")
        return 0

    sendfile = getattr(os, "sendfile", None)
    with src_path.open("rb", buffering=buffer_size) as fin, dst_path.open("wb", buffering=buffer_size) as fout:
        if sendfile is not None:
            try:
                in_fd = fin.fileno()
                out_fd = fout.fileno()
                offset = 0
                chunk = max(buffer_size, 64 * 1024 * 1024)
                while offset < total_bytes:
                    sent = sendfile(out_fd, in_fd, offset, min(chunk, total_bytes - offset))
                    if sent == 0:
                        break
                    offset += sent
                if offset == total_bytes:
                    return offset
                # Fall through to buffered copy for any remaining bytes.
                fin.seek(offset)
                fout.seek(offset)
            except OSError:
                fin.seek(0)
                fout.seek(0)

        buf = bytearray(buffer_size)
        view = memoryview(buf)
        copied = fin.tell()
        while True:
            n = fin.readinto(buf)
            if not n:
                break
            fout.write(view[:n])
            copied += n
        return copied


def is_gguf_file(path: Path) -> bool:
    """Quick 4-byte magic check to skip non-GGUF files without full mmap parsing."""
    try:
        with Path(path).open("rb") as stream:
            return stream.read(4) == _GGUF_MAGIC
    except OSError:
        return False


def validate_tensor_finiteness(array: np.ndarray, *, chunk_elems: int = 1024 * 1024) -> bool:
    """Cache-friendly chunked SIMD finiteness check with bounded temporary allocation and early exit."""
    flat = np.asarray(array).ravel()
    size = flat.size
    if size == 0:
        return True
    if size <= chunk_elems:
        return bool(np.isfinite(flat).all())
    for offset in range(0, size, chunk_elems):
        if not np.isfinite(flat[offset:offset + chunk_elems]).all():
            return False
    return True


def project_embeddings_batch(
    embeddings: np.ndarray,
    down_weight: np.ndarray,
    up_weight: np.ndarray,
    bias: np.ndarray | None = None,
) -> np.ndarray:
    """Vectorized NumPy BLAS two-stage projection for HierGen embedding batches."""
    x = np.ascontiguousarray(embeddings, dtype=np.float32)
    w_down = np.ascontiguousarray(down_weight, dtype=np.float32)
    w_up = np.ascontiguousarray(up_weight, dtype=np.float32)
    projected = (x @ w_down) @ w_up
    if bias is not None:
        projected += np.asarray(bias, dtype=np.float32)
    return projected


def read_source(path):
    _require_gguf()
    try:
        return GGUFReader(path)
    except ValueError as error:
        if "is not a valid GGMLQuantizationType" not in str(error):
            raise
        raise ValueError(f"{error}. Install gguf-py from the llama.cpp source used to build the worker.") from error


def source_readers(path):
    reader = read_source(path)
    count = reader.get_field("split.count")
    if count is None or count.contents() == 1:
        return [reader]
    count = count.contents()
    match = re.fullmatch(r"(.+)-(\d{5})-of-(\d{5})\.gguf", path.name, re.IGNORECASE)
    if not match or not 2 <= count <= 99999 or int(match[3]) != count:
        raise ValueError("invalid split GGUF filename or shard count")
    readers = []
    for index in range(count):
        shard = path.with_name(f"{match[1]}-{index + 1:05d}-of-{count:05d}{path.suffix}")
        if not shard.is_file():
            raise ValueError(f"missing GGUF shard: {shard.name}")
        part = reader if shard == path else read_source(shard)
        if (get(part, "split.no") != index or get(part, "split.count") != count
                or part.endianess != reader.endianess):
            raise ValueError(f"inconsistent GGUF shard metadata: {shard.name}")
        readers.append(part)
    expected = get(readers[0], "split.tensors.count")
    names = [tensor.name for part in readers for tensor in part.tensors]
    if len(names) != expected or len(names) != len(set(names)):
        raise ValueError("split GGUF tensor count or names do not match the shard metadata")
    return readers


def inspect_readers(path, readers):
    architecture = get(readers[0], "general.architecture")
    tensors = {t.name: t for reader in readers for t in reader.tensors}
    embedding = tensors.get("token_embd.weight")
    role = ("photon_weights" if architecture in FORMATS else
            "embedding_schema_present" if embedding is not None else "unrecognized_embedding_schema")
    return {"path": str(path.resolve()), "architecture": architecture, "role": role,
            "embedding_shape": list(map(int, embedding.shape)) if embedding is not None else None,
            "tensor_count": len(tensors),
            "tensor_types": sorted({tensor.tensor_type.name for tensor in tensors.values()}),
            "shards": len(readers)}


def inspect(path):
    return inspect_readers(path, source_readers(path))


def merge_source(readers, path):
    _require_gguf()
    source = readers[0]
    writer = GGUFWriter(path, get(source, "general.architecture"), endianess=source.endianess)
    writer.data_alignment = source.alignment
    try:
        for field in source.fields.values():
            if (not field.types or field.name == "general.architecture"
                    or field.name.startswith(("split.", "GGUF."))):
                continue
            subtype = field.types[1] if len(field.types) > 1 else None
            writer.add_key_value(field.name, field.contents(), field.types[0], subtype)
        for part in readers:
            for tensor in part.tensors:
                writer.add_tensor_info(tensor.name, tensor.data.shape, tensor.data.dtype,
                                       tensor.n_bytes, raw_dtype=tensor.tensor_type)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_ti_data_to_file()
        for part in readers:
            for tensor in part.tensors:
                writer.write_tensor_data(tensor.data, tensor_endianess=part.endianess)
    finally:
        writer.close()


def metadata(weights):
    _require_gguf()
    reader = GGUFReader(weights)
    architecture = get(reader, "general.architecture")
    if architecture not in FORMATS:
        raise ValueError(f"{weights} does not contain supported trained HierGen weights")
    source = get(reader, "photon.source_sha256")
    if not isinstance(source, str) or not re.fullmatch("[0-9a-f]{64}", source):
        raise ValueError("invalid source GGUF fingerprint in PHOTON weights")
    info = {"source_sha256": source}
    for name in ("chunk_size", "prefix_tokens", "training_steps", "rank", "prompt_tail_tokens"):
        field = reader.get_field("photon." + name)
        if field is None and name == "prompt_tail_tokens":
            info[name] = 0
        elif field is None or field.types != [GGUFValueType.UINT32]:
            raise ValueError(f"invalid unsigned integer metadata for photon.{name}")
        else:
            info[name] = int(field.contents())
    for name, default in (("mtp_steps", 0), ("mtp_rank", info["rank"]), ("salience_heads", 1), ("nonlinear_mlp", 0)):
        field = reader.get_field("photon." + name)
        if field is None:
            info[name] = default
        elif field.types != [GGUFValueType.UINT32]:
            raise ValueError(f"invalid unsigned integer metadata for photon.{name}")
        else:
            info[name] = int(field.contents())
    return reader, info


def _cached_metadata_info(path: Path) -> dict:
    key = _file_stat_key(path)
    with _CACHE_LOCK:
        cached = _METADATA_CACHE.get(key)
        if cached is not None:
            return cached
    reader, info = metadata(path)
    del reader
    with _CACHE_LOCK:
        _METADATA_CACHE[key] = info
    return info


def find_sidecar(source, explicit, directories, required_mtp_steps=0, salience_heads=None, nonlinear_mlp=None):
    if explicit is not None:
        return explicit.resolve()
    matched = []
    for directory in sorted({p.resolve() for p in directories}):
        for path in sorted(directory.glob("*.gguf")):
            if not is_gguf_file(path):
                continue
            try:
                info = _cached_metadata_info(path)
            except (ValueError, OSError, TypeError, OverflowError):
                continue
            if (info["source_sha256"] == source and info["mtp_steps"] == required_mtp_steps
                    and (salience_heads is None or info["salience_heads"] == salience_heads)
                    and (nonlinear_mlp is None or bool(info["nonlinear_mlp"]) == nonlinear_mlp)):
                matched.append((info["training_steps"], path.resolve()))
    if not matched:
        return None
    newest = max(step for step, _ in matched)
    best = {path for step, path in matched if step == newest}
    if len(best) > 1:
        raise ValueError("multiple equally ranked weight files; select one with --sidecar")
    return next(iter(best))


def validate_weights(reader, info, width):
    _require_gguf()
    chunk, prefix, rank, tail = (info[k] for k in ("chunk_size", "prefix_tokens", "rank", "prompt_tail_tokens"))
    mtp_steps, mtp_rank = info.get("mtp_steps", 0), info.get("mtp_rank", rank)
    if not (4 <= chunk <= 2048 and chunk % 4 == 0 and 2 <= prefix <= 32 and 1 <= rank <= 256
            and 0 <= tail < chunk and info["training_steps"] > 0
            and 0 <= mtp_steps <= 4 and (mtp_steps == 0 or 1 <= mtp_rank <= 256)):
        raise ValueError("unsupported HierGen training dimensions")
    heads = info.get("salience_heads", 1)
    if not 1 <= heads <= 8 or width % heads or info.get("nonlinear_mlp", 0) not in (0, 1):
        raise ValueError("unsupported HierGen salience or nonlinear MLP metadata")
    shapes = {
        "chunk_weights": (chunk,), "chunk_down": (width * 4, rank), "chunk_up": (rank, width),
        "converter_down": (width, rank), "converter_up": (rank, width * prefix),
        "converter_gate": (width, prefix), "converter_bias": (width, prefix), "embedding_rms": (1,),
    }
    tensors = {t.name: t for t in reader.tensors}
    if "photon.salience" in tensors or heads > 1:
        shapes["salience"] = (width,) if heads == 1 else (width, heads)
    if mtp_steps > 0:
        shapes["mtp_down"] = (2 * width, mtp_rank)
        shapes["mtp_up"] = (mtp_rank, mtp_steps * width)
    for name, shape in shapes.items():
        tensor = tensors.get("photon." + name)
        if tensor is None or tuple(tensor.shape) != shape or tensor.tensor_type != GGMLQuantizationType.F32:
            raise ValueError(f"PHOTON tensor photon.{name} must be F32 with GGUF shape {shape}")
        if not validate_tensor_finiteness(tensor.data):
            raise ValueError(f"PHOTON tensor photon.{name} has non-finite values")
    weights = tensors["photon.chunk_weights"].data
    scale = tensors["photon.embedding_rms"].data.reshape(-1)[0]
    if (weights < 0).any() or abs(float(weights.sum(dtype=np.float64)) - 1.0) >= 1e-4 or scale <= 0:
        raise ValueError("invalid HierGen chunk weights or embedding scale")


def convert(args):
    if args.output.suffix.lower() != ".photon":
        raise ValueError("output path must end in .photon")
    if args.output.exists():
        raise FileExistsError(args.output)
    source_path = args.gguf.resolve()
    readers = source_readers(source_path)
    layout = inspect_readers(source_path, readers)
    if layout["role"] != "embedding_schema_present":
        raise ValueError(f"{layout['architecture']} needs a decoder adapter exposing token embeddings")
    if not args.sidecar and not args.sidecar_dir:
        args.sidecar_dir = [source_path.parent]
    if len(readers) == 1:
        del readers
        return convert_source(args, source_path, layout)
    with tempfile.TemporaryDirectory(prefix="photon-gguf-", dir=args.output.parent) as folder:
        merged = Path(folder) / "base.gguf"
        merge_source(readers, merged)
        del readers
        return convert_source(args, merged, layout)


def convert_source(args, source_path, layout):
    from bundle import pack
    source_hash = digest(source_path)
    heads = getattr(args, "salience_heads", None)
    nonlinear = getattr(args, "nonlinear_mlp", None)
    # Auto-selection should not silently activate optional experimental formats.
    sidecar = find_sidecar(source_hash, args.sidecar, args.sidecar_dir, getattr(args, "mtp_steps", 0),
                           heads or 1, bool(nonlinear))
    check = subprocess.run([str(args.worker.resolve()), "check-portable", str(source_path)],
                           encoding="utf-8", capture_output=True, check=False, timeout=240,
                           shell=False, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
    if check.returncode:
        errors = check.stderr.rstrip().splitlines()
        reason = next((line for line in reversed(errors) if "error loading model:" in line),
                      errors[-1] if errors else "native compatibility check failed")
        raise ValueError(reason)
    parity = json.loads(check.stdout)
    with tempfile.TemporaryDirectory() as temporary:
        calibration = None
        if sidecar is None:
            args.calibration_max_tokens = min(args.calibration_max_tokens, parity["context"])
            sidecar = Path(temporary) / "hierarchy.gguf"
            if args.train is None:
                args.train, args.validation = auto_corpus(
                    Path(temporary), args.chunk, args.calibration_max_tokens, args.worker, source_path)
            calibration = calibrate(args, source_path, source_hash, sidecar, parity)
        reader, info = metadata(sidecar)
        try:
            requested_mtp_steps = getattr(args, "mtp_steps", 0)
            if requested_mtp_steps and info["mtp_steps"] != requested_mtp_steps:
                raise ValueError("sidecar MTP steps do not match --mtp-steps")
            if heads is not None and info["salience_heads"] != heads:
                raise ValueError("sidecar salience heads do not match --salience-heads")
            if nonlinear is not None and bool(info["nonlinear_mlp"]) != nonlinear:
                raise ValueError("sidecar MLP does not match --nonlinear-mlp")
            if info["source_sha256"] != source_hash:
                raise ValueError("trained PHOTON weights do not match the source GGUF SHA-256")
            validate_weights(reader, info, layout["embedding_shape"][0])
            inkling_profile = (layout["architecture"] == "inkling2_loop"
                               and get(reader, "general.architecture") == "inkling2_photon")
        finally:
            del reader  # Windows cannot remove a calibration file while it is mapped.
        retrieval = args.retrieval_tokens if args.retrieval_tokens is not None else 32
        hierarchy = {k: v for k, v in info.items() if k not in ("rank", "mtp_rank") and (k != "mtp_steps" or v > 0)}
        hierarchy.update(weights=str(sidecar), retrieval_tokens=retrieval,
                         tool_context_tokens=768 if inkling_profile else 0,
                         active_turn_tokens=384 if inkling_profile else 0,
                         weights_sha256=digest(sidecar))
        manifest = {"format": PORTABLE, "source": parity["source"], "hierarchy": hierarchy,
                    "compatibility": {k: v for k, v in parity.items() if k != "source"}}
        if calibration:
            manifest["calibration"] = calibration
        print(pack(manifest, args.output))


def calibrate(args, source, source_hash, sidecar, parity):
    from calibration_data import TorchBackendUnavailable
    mtp_steps = getattr(args, "mtp_steps", 0)
    token_conditioned = parity.get("embedding_interface") == "token-conditioned"
    extended = bool(getattr(args, "nonlinear_mlp", False) or (getattr(args, "salience_heads", None) or 1) > 1)
    if extended and (token_conditioned or args.calibration_backend == "native"):
        raise ValueError("--salience-heads > 1 and --nonlinear-mlp require the torch calibration backend")
    if mtp_steps > 0 and (token_conditioned or args.calibration_backend == "native"):
        raise ValueError("--mtp-steps requires the torch calibration backend")
    if token_conditioned and args.calibration_backend == "torch":
        raise ValueError("this model requires native calibration for its token-conditioned inputs")
    if not token_conditioned and args.calibration_backend != "native":
        try:
            from calibrate import train
            return train(args, source, source_hash, sidecar)
        except (ImportError, TorchBackendUnavailable):
            if args.calibration_backend == "torch" or mtp_steps > 0 or extended:
                raise
    from calibrate_native import train
    return train(args, source, source_hash, sidecar)


def auto_corpus(directory, chunk, maximum, worker, source):
    import random
    from calibration_data import encode_examples

    rng = random.Random(1778)
    codes = []
    while len(codes) < 12:
        code = rng.randrange(100, 1000)
        if code not in codes:
            codes.append(code)

    # Vary fact placement across start, middle, and late archive positions and
    # rotate short factual note, status log, and multi-detail record templates
    # so pooling weights and salience do not overfit to position 0 of one string.
    templates = (
        ("Note: the active package code is {code}.\n",
         "Item {i}: review complete.\n",
         "Question: What is the active package code?\nAnswer:\n"),
        ("Status log: build tag {code} verified.\n",
         "Log {i}: check passed ok.\n",
         "Question: Which build tag was verified?\nAnswer:\n"),
        ("Record: depot east, batch {code}, ready.\n",
         "Entry {i}: archive synced.\n",
         "Question: What is the ready batch number?\nAnswer:\n"),
    )

    if not 4 <= chunk <= 2048 or maximum <= chunk:
        raise ValueError("automatic calibration requires a chunk of 4–2048 tokens and room for its answer")
    low, high = 0, chunk
    lines = chunk // 5 + 2
    while low <= high:
        rows = []
        for index, code in enumerate(codes):
            fact_fmt, filler_fmt, question = templates[(index + index // 3) % len(templates)]
            slot = index % 3
            if slot == 0:
                before = 0
            elif slot == 1:
                before = lines // 2
            else:
                before = lines - (lines // 4)
            head = "".join(filler_fmt.format(i=i) for i in range(before))
            tail = "".join(filler_fmt.format(i=i) for i in range(before, lines))
            rows.append({"prompt": head + fact_fmt.format(code=code) + tail + question,
                         "response": f"{code}.\n"})
        encoded = encode_examples(worker, source, rows)
        if any(len(row["ids"]) > maximum for row in encoded):
            high = lines - 1
        elif any(row["prompt_tokens"] < chunk for row in encoded):
            low = lines + 1
        else:
            break
        lines = (low + high) // 2
    else:
        raise ValueError(f"automatic calibration examples cannot fit chunk {chunk} "
                         f"and token budget {maximum}; supply --train and --validation "
                         "or adjust the calibration dimensions")

    for split, batch in (("train", rows[:8]), ("validation", rows[8:])):
        payload = "".join(json.dumps(row) + "\n" for row in batch)
        (directory / (split + ".jsonl")).write_text(payload, encoding="utf-8")
    return directory / "train.jsonl", directory / "validation.jsonl"


def run(args):
    from bundle import resolve
    config = resolve(args.bundle, args.bundle_cache)
    with subprocess.Popen([str(args.worker.resolve()), "run-internal",
                           str(args.max_tokens), str(args.threads), args.device,
                           *gpu_arguments(args)],
                          stdin=subprocess.PIPE, encoding="utf-8", shell=False) as process:
        process.communicate(json.dumps(config, ensure_ascii=False) + "\n" + sys.stdin.read())
        return process.returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path, default=DEFAULT_WORKER)
    commands = parser.add_subparsers(dest="command", required=True)
    view = commands.add_parser("inspect", help="Read model information without allocating inference memory")
    view.add_argument("gguf", type=Path)
    make = commands.add_parser("convert", help="Convert a GGUF into a single .photon file")
    make.add_argument("gguf", type=Path)
    make.add_argument("output", type=Path)
    make.add_argument("--sidecar", type=Path, help="Explicit hierarchy weights; selecting an MTP sidecar opts in to MTP")
    make.add_argument("--sidecar-dir", type=Path, action="append", default=[])
    make.add_argument("--retrieval-tokens", type=int, choices=range(65), metavar="0–64")
    make.add_argument("--train", type=Path)
    make.add_argument("--validation", type=Path)
    make.add_argument("--chunk", type=int, default=64)
    make.add_argument("--tail", type=int, default=16)
    make.add_argument("--prefix", type=int, default=4)
    make.add_argument("--rank", type=int, default=16)
    make.add_argument("--steps", type=int, default=8)
    make.add_argument("--lr", type=float, default=3e-4)
    make.add_argument("--calibration-device", default="cpu")
    make.add_argument("--calibration-backend", choices=("auto", "torch", "native"), default="auto")
    make.add_argument("--calibration-max-tokens", type=int, default=1024)
    make.add_argument("--salience-heads", type=int, choices=range(1, 9), metavar="1–8")
    make.add_argument("--nonlinear-mlp", action="store_true", default=None)
    make.add_argument("--mtp-steps", type=int, default=0, choices=range(5), metavar="0–4")
    start = commands.add_parser("run", help="Generate from stdin using a .photon file")
    start.add_argument("bundle", type=Path)
    start.add_argument("--bundle-cache", type=Path, default=Path(".photon/bundles"))
    start.add_argument("--device", choices=("cpu", "cuda", "gpu"), default="cpu")
    add_arguments(start)
    start.add_argument("--threads", type=int, default=4)
    start.add_argument("--max-tokens", type=int, default=128)
    args = parser.parse_args()
    try:
        if args.command == "run":
            require_gpu(parser, args)
        if args.command == "inspect":
            print(json.dumps(inspect(args.gguf), ensure_ascii=False, indent=2))
        elif args.command == "convert":
            if bool(args.train) != bool(args.validation):
                parser.error("--train and --validation must be supplied together")
            convert(args)
        else:
            return run(args)
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, ImportError, subprocess.TimeoutExpired) as error:
        print(f"photon-converter: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
