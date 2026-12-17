"""Inspect GGUF models, transcode quantized tensors, and package PHOTON HierGen weights."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import mmap
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from gpu import add_arguments, arguments as gpu_arguments, require_gpu
from photon_common import DEFAULT_WORKER, PORTABLE, digest

FORMATS = {"inkling2_photon", "photon_hiergen"}
SIDECAR_MAX_BYTES = 256 * 1024 * 1024
TRANSCODE_CHUNK_BYTES = 4 * 1024 * 1024
Q8_0_BLOCK_ELEMS = 32
Q8_0_BLOCK_BYTES = 34
Q4_0_BLOCK_ELEMS = 32
Q4_0_BLOCK_BYTES = 18

_SIDECAR_REQUIRED_U32 = ("chunk_size", "prefix_tokens", "training_steps", "rank")
_SIDECAR_OPTIONAL_U32 = ("prompt_tail_tokens", "mtp_steps", "mtp_rank", "salience_heads", "nonlinear_mlp")
_SIDECAR_KV_KEYS = frozenset(
    {"general.architecture", "photon.source_sha256"}
    | {f"photon.{k}" for k in _SIDECAR_REQUIRED_U32}
    | {f"photon.{k}" for k in _SIDECAR_OPTIONAL_U32}
)


def _import_gguf():
    import gguf

    return gguf


def _import_numpy():
    import numpy as np

    return np


def _resolve_workers(max_workers):
    if max_workers is not None:
        return max(1, int(max_workers))
    return max(1, min(os.cpu_count() or 1, 8))


def _run_chunks(fn, total, step, max_workers):
    if total <= 0:
        return
    ranges = [(s, min(s + step, total)) for s in range(0, total, step)]
    workers = _resolve_workers(max_workers)
    if len(ranges) <= 1 or workers <= 1:
        for s, e in ranges:
            fn(s, e)
        return
    with ThreadPoolExecutor(max_workers=min(workers, len(ranges))) as pool:
        futures = [pool.submit(fn, s, e) for s, e in ranges]
        for fut in futures:
            fut.result()


def quantize_q8_0_chunked(data, *, chunk_bytes=TRANSCODE_CHUNK_BYTES, max_workers=None):
    """Vectorized, cache-resident chunked F32 -> ggml Q8_0 (34B/32-elem block) quantizer."""
    np = _import_numpy()
    arr = np.ascontiguousarray(data, dtype=np.float32)
    if arr.ndim == 0 or arr.shape[-1] % Q8_0_BLOCK_ELEMS != 0:
        raise ValueError(f"Q8_0 requires trailing dimension divisible by {Q8_0_BLOCK_ELEMS}")
    n_blocks = arr.size // Q8_0_BLOCK_ELEMS
    flat = arr.reshape(n_blocks, Q8_0_BLOCK_ELEMS)
    block_dtype = np.dtype([("d", "<f2"), ("qs", "i1", (Q8_0_BLOCK_ELEMS,))])
    out = np.empty(n_blocks, dtype=block_dtype)
    out_d = out["d"]
    out_qs = out["qs"]
    blocks_per_chunk = max(1, int(chunk_bytes) // (Q8_0_BLOCK_ELEMS * 4))

    def _work(start, end):
        blk = flat[start:end]
        amax = np.max(np.abs(blk), axis=1)
        d = amax * np.float32(1.0 / 127.0)
        inv_d = np.zeros_like(d)
        nz = d != 0.0
        inv_d[nz] = np.float32(1.0) / d[nz]
        q = np.rint(blk * inv_d[:, None])
        np.clip(q, -127.0, 127.0, out=q)
        out_d[start:end] = d.astype(np.float16)
        out_qs[start:end] = q.astype(np.int8)

    _run_chunks(_work, n_blocks, blocks_per_chunk, max_workers)
    out_shape = arr.shape[:-1] + ((arr.shape[-1] // Q8_0_BLOCK_ELEMS) * Q8_0_BLOCK_BYTES,)
    return out.view(np.uint8).reshape(out_shape)


def dequantize_q8_0_chunked(raw, *, shape=None, chunk_bytes=TRANSCODE_CHUNK_BYTES, max_workers=None):
    """Vectorized, cache-resident chunked ggml Q8_0 -> F32 dequantizer."""
    np = _import_numpy()
    inferred_shape = None
    if isinstance(raw, np.ndarray):
        buf = np.ascontiguousarray(raw).view(np.uint8)
        if shape is None and buf.ndim >= 1 and buf.shape[-1] % Q8_0_BLOCK_BYTES == 0:
            inferred_shape = buf.shape[:-1] + (
                (buf.shape[-1] // Q8_0_BLOCK_BYTES) * Q8_0_BLOCK_ELEMS,
            )
        flat_bytes = buf.reshape(-1)
    else:
        flat_bytes = np.frombuffer(raw, dtype=np.uint8)
    if flat_bytes.size % Q8_0_BLOCK_BYTES != 0:
        raise ValueError(f"Q8_0 buffer length must be a multiple of {Q8_0_BLOCK_BYTES}")
    n_blocks = flat_bytes.size // Q8_0_BLOCK_BYTES
    block_dtype = np.dtype([("d", "<f2"), ("qs", "i1", (Q8_0_BLOCK_ELEMS,))])
    blocks = flat_bytes.view(block_dtype)
    in_d = blocks["d"]
    in_qs = blocks["qs"]
    out = np.empty((n_blocks, Q8_0_BLOCK_ELEMS), dtype=np.float32)
    blocks_per_chunk = max(1, int(chunk_bytes) // (Q8_0_BLOCK_ELEMS * 4))

    def _work(start, end):
        d = in_d[start:end].astype(np.float32)[:, None]
        np.multiply(in_qs[start:end].astype(np.float32), d, out=out[start:end])

    _run_chunks(_work, n_blocks, blocks_per_chunk, max_workers)
    target_shape = shape if shape is not None else (inferred_shape or (n_blocks * Q8_0_BLOCK_ELEMS,))
    return out.reshape(target_shape)


def quantize_q4_0_chunked(data, *, chunk_bytes=TRANSCODE_CHUNK_BYTES, max_workers=None):
    """Vectorized, cache-resident chunked F32 -> ggml Q4_0 (18B/32-elem split-half nibbles)."""
    np = _import_numpy()
    arr = np.ascontiguousarray(data, dtype=np.float32)
    if arr.ndim == 0 or arr.shape[-1] % Q4_0_BLOCK_ELEMS != 0:
        raise ValueError(f"Q4_0 requires trailing dimension divisible by {Q4_0_BLOCK_ELEMS}")
    n_blocks = arr.size // Q4_0_BLOCK_ELEMS
    flat = arr.reshape(n_blocks, Q4_0_BLOCK_ELEMS)
    block_dtype = np.dtype([("d", "<f2"), ("qs", "u1", (16,))])
    out = np.empty(n_blocks, dtype=block_dtype)
    out_d = out["d"]
    out_qs = out["qs"]
    blocks_per_chunk = max(1, int(chunk_bytes) // (Q4_0_BLOCK_ELEMS * 4))

    def _work(start, end):
        blk = flat[start:end]
        idx = np.argmax(np.abs(blk), axis=1)
        signed_max = blk[np.arange(blk.shape[0]), idx]
        d = signed_max * np.float32(-1.0 / 8.0)
        inv_d = np.zeros_like(d)
        nz = d != 0.0
        inv_d[nz] = np.float32(1.0) / d[nz]
        scaled = blk * inv_d[:, None]
        scaled += np.float32(8.5)
        np.floor(scaled, out=scaled)
        np.clip(scaled, 0.0, 15.0, out=scaled)
        q = scaled.astype(np.uint8)
        out_d[start:end] = d.astype(np.float16)
        out_qs[start:end] = q[:, :16] | (q[:, 16:] << np.uint8(4))

    _run_chunks(_work, n_blocks, blocks_per_chunk, max_workers)
    out_shape = arr.shape[:-1] + ((arr.shape[-1] // Q4_0_BLOCK_ELEMS) * Q4_0_BLOCK_BYTES,)
    return out.view(np.uint8).reshape(out_shape)


def dequantize_q4_0_chunked(raw, *, shape=None, chunk_bytes=TRANSCODE_CHUNK_BYTES, max_workers=None):
    """Vectorized, cache-resident chunked ggml Q4_0 (split-half nibbles) -> F32 dequantizer."""
    np = _import_numpy()
    inferred_shape = None
    if isinstance(raw, np.ndarray):
        buf = np.ascontiguousarray(raw).view(np.uint8)
        if shape is None and buf.ndim >= 1 and buf.shape[-1] % Q4_0_BLOCK_BYTES == 0:
            inferred_shape = buf.shape[:-1] + (
                (buf.shape[-1] // Q4_0_BLOCK_BYTES) * Q4_0_BLOCK_ELEMS,
            )
        flat_bytes = buf.reshape(-1)
    else:
        flat_bytes = np.frombuffer(raw, dtype=np.uint8)
    if flat_bytes.size % Q4_0_BLOCK_BYTES != 0:
        raise ValueError(f"Q4_0 buffer length must be a multiple of {Q4_0_BLOCK_BYTES}")
    n_blocks = flat_bytes.size // Q4_0_BLOCK_BYTES
    block_dtype = np.dtype([("d", "<f2"), ("qs", "u1", (16,))])
    blocks = flat_bytes.view(block_dtype)
    in_d = blocks["d"]
    in_qs = blocks["qs"]
    out = np.empty((n_blocks, Q4_0_BLOCK_ELEMS), dtype=np.float32)
    blocks_per_chunk = max(1, int(chunk_bytes) // (Q4_0_BLOCK_ELEMS * 4))

    def _work(start, end):
        d = in_d[start:end].astype(np.float32)[:, None]
        qs = in_qs[start:end]
        low = (qs & np.uint8(0x0F)).astype(np.int8) - np.int8(8)
        high = (qs >> np.uint8(4)).astype(np.int8) - np.int8(8)
        np.multiply(low.astype(np.float32), d, out=out[start:end, :16])
        np.multiply(high.astype(np.float32), d, out=out[start:end, 16:])

    _run_chunks(_work, n_blocks, blocks_per_chunk, max_workers)
    target_shape = shape if shape is not None else (inferred_shape or (n_blocks * Q4_0_BLOCK_ELEMS,))
    return out.reshape(target_shape)


def cast_f32_to_f16_chunked(data, *, chunk_bytes=TRANSCODE_CHUNK_BYTES, max_workers=None):
    """Cache-resident chunked F32 -> F16 (<f2) cast with ThreadPoolExecutor parallelism."""
    np = _import_numpy()
    arr = np.ascontiguousarray(data, dtype=np.float32)
    out = np.empty(arr.shape, dtype="<f2")
    src_flat = arr.reshape(-1)
    dst_flat = out.reshape(-1)
    elems_per_chunk = max(1, int(chunk_bytes) // 4)

    def _work(start, end):
        dst_flat[start:end] = src_flat[start:end]

    _run_chunks(_work, src_flat.size, elems_per_chunk, max_workers)
    return out


def get(reader, key):
    field = reader.get_field(key)
    if field is None:
        raise ValueError(f"GGUF metadata is missing {key}")
    return field.contents()


def read_source(path):
    gguf = _import_gguf()
    try:
        return gguf.GGUFReader(path)
    except ValueError as error:
        if "is not a valid GGMLQuantizationType" not in str(error):
            raise
        raise ValueError(
            f"{error}. Install gguf-py from the llama.cpp source used to build the worker."
        ) from error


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
        if (
            get(part, "split.no") != index
            or get(part, "split.count") != count
            or part.endianess != reader.endianess
        ):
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
    role = (
        "photon_weights"
        if architecture in FORMATS
        else "embedding_schema_present"
        if embedding is not None
        else "unrecognized_embedding_schema"
    )
    return {
        "path": str(path.resolve()),
        "architecture": architecture,
        "role": role,
        "embedding_shape": list(map(int, embedding.shape)) if embedding is not None else None,
        "tensor_count": len(tensors),
        "tensor_types": sorted({tensor.tensor_type.name for tensor in tensors.values()}),
        "shards": len(readers),
    }


def inspect(path):
    return inspect_readers(path, source_readers(path))


def merge_source(readers, path):
    gguf = _import_gguf()
    source = readers[0]
    writer = gguf.GGUFWriter(path, get(source, "general.architecture"), endianess=source.endianess)
    writer.data_alignment = source.alignment
    try:
        for field in source.fields.values():
            if (
                not field.types
                or field.name == "general.architecture"
                or field.name.startswith(("split.", "GGUF."))
            ):
                continue
            subtype = field.types[1] if len(field.types) > 1 else None
            writer.add_key_value(field.name, field.contents(), field.types[0], subtype)
        for part in readers:
            for tensor in part.tensors:
                writer.add_tensor_info(
                    tensor.name,
                    tensor.data.shape,
                    tensor.data.dtype,
                    tensor.n_bytes,
                    raw_dtype=tensor.tensor_type,
                )
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_ti_data_to_file()
        for part in readers:
            for tensor in part.tensors:
                writer.write_tensor_data(tensor.data, tensor_endianess=part.endianess)
    finally:
        writer.close()


def _parse_sidecar_kv(kv_typed, weights):
    from bundle import GGUF_TYPE_STRING, GGUF_TYPE_UINT32

    arch_entry = kv_typed.get("general.architecture")
    if arch_entry is None or arch_entry[0] != GGUF_TYPE_STRING or arch_entry[1] not in FORMATS:
        raise ValueError(f"{weights} does not contain supported trained HierGen weights")
    src_entry = kv_typed.get("photon.source_sha256")
    if (
        src_entry is None
        or src_entry[0] != GGUF_TYPE_STRING
        or not isinstance(src_entry[1], str)
        or not re.fullmatch("[0-9a-f]{64}", src_entry[1])
    ):
        raise ValueError("invalid source GGUF fingerprint in PHOTON weights")
    info = {"source_sha256": src_entry[1]}
    for name in ("chunk_size", "prefix_tokens", "training_steps", "rank", "prompt_tail_tokens"):
        entry = kv_typed.get("photon." + name)
        if entry is None and name == "prompt_tail_tokens":
            info[name] = 0
        elif entry is None or entry[0] != GGUF_TYPE_UINT32:
            raise ValueError(f"invalid unsigned integer metadata for photon.{name}")
        else:
            info[name] = int(entry[1])
    for name, default in (
        ("mtp_steps", 0),
        ("mtp_rank", info["rank"]),
        ("salience_heads", 1),
        ("nonlinear_mlp", 0),
    ):
        entry = kv_typed.get("photon." + name)
        if entry is None:
            info[name] = default
        elif entry[0] != GGUF_TYPE_UINT32:
            raise ValueError(f"invalid unsigned integer metadata for photon.{name}")
        else:
            info[name] = int(entry[1])
    return info


def _fast_sidecar_metadata(path):
    """Pure-Python mmap skip-array GGUF KV scanner for sidecar discovery."""
    from bundle import read_gguf_kv_subset

    with Path(path).open("rb") as stream:
        size = os.fstat(stream.fileno()).st_size
        if size < 24:
            raise ValueError("file too small to be a GGUF sidecar")
        try:
            with mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as mm:
                kv = read_gguf_kv_subset(mm, _SIDECAR_KV_KEYS, return_types=True)
        except (OSError, ValueError):
            stream.seek(0)
            kv = read_gguf_kv_subset(stream, _SIDECAR_KV_KEYS, return_types=True)
    return _parse_sidecar_kv(kv, path)


def metadata(weights):
    gguf = _import_gguf()
    reader = gguf.GGUFReader(weights)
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
        elif field is None or field.types != [gguf.GGUFValueType.UINT32]:
            raise ValueError(f"invalid unsigned integer metadata for photon.{name}")
        else:
            info[name] = int(field.contents())
    for name, default in (
        ("mtp_steps", 0),
        ("mtp_rank", info["rank"]),
        ("salience_heads", 1),
        ("nonlinear_mlp", 0),
    ):
        field = reader.get_field("photon." + name)
        if field is None:
            info[name] = default
        elif field.types != [gguf.GGUFValueType.UINT32]:
            raise ValueError(f"invalid unsigned integer metadata for photon.{name}")
        else:
            info[name] = int(field.contents())
    return reader, info


def find_sidecar(
    source,
    explicit,
    directories,
    required_mtp_steps=0,
    salience_heads=None,
    nonlinear_mlp=None,
    *,
    max_bytes=SIDECAR_MAX_BYTES,
):
    if explicit is not None:
        return explicit.resolve()
    matched = []
    for directory in sorted({p.resolve() for p in directories}):
        for path in sorted(directory.glob("*.gguf")):
            try:
                if max_bytes is not None and path.stat().st_size > max_bytes:
                    continue
                info = _fast_sidecar_metadata(path)
            except (ValueError, OSError, TypeError, OverflowError):
                continue
            if (
                info["source_sha256"] == source
                and info["mtp_steps"] == required_mtp_steps
                and (salience_heads is None or info["salience_heads"] == salience_heads)
                and (nonlinear_mlp is None or bool(info["nonlinear_mlp"]) == nonlinear_mlp)
            ):
                matched.append((info["training_steps"], path.resolve()))
    if not matched:
        return None
    newest = max(step for step, _ in matched)
    best = {path for step, path in matched if step == newest}
    if len(best) > 1:
        raise ValueError("multiple equally ranked weight files; select one with --sidecar")
    return next(iter(best))


def validate_weights(reader, info, width):
    gguf = _import_gguf()
    np = _import_numpy()
    chunk, prefix, rank, tail = (
        info[k] for k in ("chunk_size", "prefix_tokens", "rank", "prompt_tail_tokens")
    )
    mtp_steps, mtp_rank = info.get("mtp_steps", 0), info.get("mtp_rank", rank)
    if not (
        4 <= chunk <= 2048
        and chunk % 4 == 0
        and 2 <= prefix <= 32
        and 1 <= rank <= 256
        and 0 <= tail < chunk
        and info["training_steps"] > 0
        and 0 <= mtp_steps <= 4
        and (mtp_steps == 0 or 1 <= mtp_rank <= 256)
    ):
        raise ValueError("unsupported HierGen training dimensions")
    heads = info.get("salience_heads", 1)
    if not 1 <= heads <= 8 or width % heads or info.get("nonlinear_mlp", 0) not in (0, 1):
        raise ValueError("unsupported HierGen salience or nonlinear MLP metadata")
    shapes = {
        "chunk_weights": (chunk,),
        "chunk_down": (width * 4, rank),
        "chunk_up": (rank, width),
        "converter_down": (width, rank),
        "converter_up": (rank, width * prefix),
        "converter_gate": (width, prefix),
        "converter_bias": (width, prefix),
        "embedding_rms": (1,),
    }
    tensors = {t.name: t for t in reader.tensors}
    if "photon.salience" in tensors or heads > 1:
        shapes["salience"] = (width,) if heads == 1 else (width, heads)
    if mtp_steps > 0:
        shapes["mtp_down"] = (2 * width, mtp_rank)
        shapes["mtp_up"] = (mtp_rank, mtp_steps * width)
    for name, shape in shapes.items():
        tensor = tensors.get("photon." + name)
        if (
            tensor is None
            or tuple(tensor.shape) != shape
            or tensor.tensor_type != gguf.GGMLQuantizationType.F32
        ):
            raise ValueError(f"PHOTON tensor photon.{name} must be F32 with GGUF shape {shape}")
        if not np.isfinite(tensor.data).all():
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
    sidecar = find_sidecar(
        source_hash,
        args.sidecar,
        args.sidecar_dir,
        getattr(args, "mtp_steps", 0),
        heads or 1,
        bool(nonlinear),
    )
    check = subprocess.run(
        [str(args.worker.resolve()), "check-portable", str(source_path)],
        encoding="utf-8",
        capture_output=True,
        check=False,
        timeout=240,
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
    )
    if check.returncode:
        errors = check.stderr.rstrip().splitlines()
        reason = next(
            (line for line in reversed(errors) if "error loading model:" in line),
            errors[-1] if errors else "native compatibility check failed",
        )
        raise ValueError(reason)
    parity = json.loads(check.stdout)
    with tempfile.TemporaryDirectory() as temporary:
        calibration = None
        if sidecar is None:
            args.calibration_max_tokens = min(args.calibration_max_tokens, parity["context"])
            sidecar = Path(temporary) / "hierarchy.gguf"
            if args.train is None:
                args.train, args.validation = auto_corpus(
                    Path(temporary), args.chunk, args.calibration_max_tokens, args.worker, source_path
                )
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
            inkling_profile = (
                layout["architecture"] == "inkling2_loop"
                and get(reader, "general.architecture") == "inkling2_photon"
            )
        finally:
            del reader  # Windows cannot remove a calibration file while it is mapped.
        retrieval = args.retrieval_tokens if args.retrieval_tokens is not None else 32
        hierarchy = {
            k: v for k, v in info.items() if k not in ("rank", "mtp_rank") and (k != "mtp_steps" or v > 0)
        }
        hierarchy.update(
            weights=str(sidecar),
            retrieval_tokens=retrieval,
            tool_context_tokens=768 if inkling_profile else 0,
            active_turn_tokens=384 if inkling_profile else 0,
            weights_sha256=digest(sidecar),
        )
        manifest = {
            "format": PORTABLE,
            "source": parity["source"],
            "hierarchy": hierarchy,
            "compatibility": {k: v for k, v in parity.items() if k != "source"},
        }
        if calibration:
            manifest["calibration"] = calibration
        print(pack(manifest, args.output))


def calibrate(args, source, source_hash, sidecar, parity):
    from calibration_data import TorchBackendUnavailable

    mtp_steps = getattr(args, "mtp_steps", 0)
    token_conditioned = parity.get("embedding_interface") == "token-conditioned"
    extended = bool(
        getattr(args, "nonlinear_mlp", False) or (getattr(args, "salience_heads", None) or 1) > 1
    )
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
        (
            "Note: the active package code is {code}.\n",
            "Item {i}: review complete.\n",
            "Question: What is the active package code?\nAnswer:\n",
        ),
        (
            "Status log: build tag {code} verified.\n",
            "Log {i}: check passed ok.\n",
            "Question: Which build tag was verified?\nAnswer:\n",
        ),
        (
            "Record: depot east, batch {code}, ready.\n",
            "Entry {i}: archive synced.\n",
            "Question: What is the ready batch number?\nAnswer:\n",
        ),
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
            rows.append(
                {
                    "prompt": head + fact_fmt.format(code=code) + tail + question,
                    "response": f"{code}.\n",
                }
            )
        encoded = encode_examples(worker, source, rows)
        if any(len(row["ids"]) > maximum for row in encoded):
            high = lines - 1
        elif any(row["prompt_tokens"] < chunk for row in encoded):
            low = lines + 1
        else:
            break
        lines = (low + high) // 2
    else:
        raise ValueError(
            f"automatic calibration examples cannot fit chunk {chunk} "
            f"and token budget {maximum}; supply --train and --validation "
            "or adjust the calibration dimensions"
        )

    for split, batch in (("train", rows[:8]), ("validation", rows[8:])):
        with (directory / (split + ".jsonl")).open("w", encoding="utf-8") as stream:
            for row in batch:
                stream.write(json.dumps(row) + "\n")
    return directory / "train.jsonl", directory / "validation.jsonl"


def run(args):
    from bundle import resolve

    config = resolve(args.bundle, args.bundle_cache)
    with subprocess.Popen(
        [
            str(args.worker.resolve()),
            "run-internal",
            str(args.max_tokens),
            str(args.threads),
            args.device,
            *gpu_arguments(args),
        ],
        stdin=subprocess.PIPE,
        encoding="utf-8",
    ) as process:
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
    make.add_argument(
        "--sidecar",
        type=Path,
        help="Explicit hierarchy weights; selecting an MTP sidecar opts in to MTP",
    )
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
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        RuntimeError,
        ImportError,
        subprocess.TimeoutExpired,
    ) as error:
        print(f"photon-converter: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
