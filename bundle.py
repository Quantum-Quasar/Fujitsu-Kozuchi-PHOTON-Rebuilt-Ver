"""PHOTON v1 single-file container."""
import hashlib
import json
import os
from pathlib import Path
import queue
import struct
import tempfile
import threading


MAGIC = b"PHOTON1\n"
ALIGNMENT = 4096
HEADER_LIMIT = 128 * 1024
PARTS = ("base.gguf", "hierarchy.gguf")
RECEIPT_NAME = ".photon-cache-receipt.json"
SAMPLE_BYTES = 1024 * 1024
COPY_CHUNK_BYTES = 4 * 1024 * 1024


def aligned(offset):
    return (offset + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT


def sha(data):
    return hashlib.sha256(data).hexdigest()


def _sample_slices(size):
    if size <= 4 * SAMPLE_BYTES:
        return [(0, size)]
    span = size - SAMPLE_BYTES
    slices = []
    for frac in (0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0):
        offset = max(0, min(span, int(frac * span)))
        slices.append((offset, offset + SAMPLE_BYTES))
    return slices


def sampled_fingerprint(path, size):
    """Hash up to four 1 MiB slices (start, 33%, 66%, end) for O(1) warm-cache checks."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        if size <= 4 * SAMPLE_BYTES:
            while data := stream.read(SAMPLE_BYTES):
                digest.update(data)
            return digest.hexdigest()
        span = size - SAMPLE_BYTES
        for frac in (0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0):
            offset = max(0, min(span, int(frac * span)))
            stream.seek(offset)
            data = stream.read(SAMPLE_BYTES)
            if len(data) != SAMPLE_BYTES:
                raise ValueError("truncated cached PHOTON payload")
            digest.update(data)
    return digest.hexdigest()


def _build_receipt(folder, entries, precomputed_samples=None):
    receipt = {"version": 1, "entries": {}}
    pre = precomputed_samples or {}
    for entry in entries:
        path = folder / entry["name"]
        st = path.stat()
        sample = pre.get(entry["name"])
        if sample is None:
            sample = sampled_fingerprint(path, entry["size"])
        receipt["entries"][entry["name"]] = {
            "size": entry["size"],
            "mtime_ns": st.st_mtime_ns,
            "ino": st.st_ino,
            "sha256": entry["sha256"],
            "sampled_sha256": sample,
        }
    return receipt


def _write_receipt(folder, entries, precomputed_samples=None):
    receipt = _build_receipt(folder, entries, precomputed_samples=precomputed_samples)
    tmp = folder / (RECEIPT_NAME + ".tmp")
    tmp.write_text(json.dumps(receipt, separators=(",", ":")), encoding="utf-8")
    os.replace(tmp, folder / RECEIPT_NAME)


def _fast_verify_cached(folder, entries):
    receipt_path = folder / RECEIPT_NAME
    if not receipt_path.is_file():
        return False
    try:
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(receipt, dict) or receipt.get("version") != 1:
        return False
    rec_entries = receipt.get("entries")
    if not isinstance(rec_entries, dict):
        return False
    for entry in entries:
        rec = rec_entries.get(entry["name"])
        if not isinstance(rec, dict):
            return False
        path = folder / entry["name"]
        st = path.stat()
        if st.st_size != entry["size"]:
            raise ValueError(f"cached PHOTON payload fingerprint mismatch: {path.name}")
        if (
            rec.get("size") != entry["size"]
            or rec.get("sha256") != entry["sha256"]
            or rec.get("mtime_ns") != st.st_mtime_ns
            or rec.get("ino") != st.st_ino
        ):
            return False
        if sampled_fingerprint(path, entry["size"]) != rec.get("sampled_sha256"):
            raise ValueError(f"cached PHOTON payload fingerprint mismatch: {path.name}")
    return True


def copy_verified_with_sample(source, destination, length, expected):
    """Pipelined copy+SHA-256 returning the sampled_fingerprint inline without re-reading."""
    if hasattr(os, "posix_fallocate") and length > 0:
        try:
            os.posix_fallocate(destination.fileno(), destination.tell(), length)
        except OSError:
            pass

    slices = _sample_slices(length)
    digest = hashlib.sha256()
    sample_digest = hashlib.sha256()

    # Small payloads do not benefit from thread spawn overhead.
    if length <= COPY_CHUNK_BYTES:
        remaining = length
        pos = 0
        while remaining:
            data = source.read(min(remaining, COPY_CHUNK_BYTES))
            if not data:
                raise ValueError("truncated PHOTON payload")
            n = len(data)
            digest.update(data)
            end = pos + n
            mv = memoryview(data)
            for lo, hi in slices:
                a, b = max(pos, lo), min(end, hi)
                if a < b:
                    sample_digest.update(mv[a - pos : b - pos])
            destination.write(data)
            pos = end
            remaining -= n
        if digest.hexdigest() != expected:
            raise ValueError("PHOTON payload fingerprint mismatch")
        return sample_digest.hexdigest()

    # Pipelined ring of 3 reusable bytearrays: main thread reads & hashes while
    # background thread writes (both SHA-256 and file I/O release the GIL).
    work_q: queue.Queue = queue.Queue(maxsize=2)
    free_q: queue.Queue = queue.Queue(maxsize=3)
    for _ in range(3):
        free_q.put(bytearray(COPY_CHUNK_BYTES))
    write_err: list[BaseException] = []

    def _writer():
        try:
            while True:
                item = work_q.get()
                if item is None:
                    break
                buf, n = item
                destination.write(memoryview(buf)[:n])
                free_q.put(buf)
        except BaseException as exc:  # pragma: no cover
            write_err.append(exc)
            # Drain to unblock producer if needed.
            while True:
                try:
                    if work_q.get_nowait() is None:
                        break
                except queue.Empty:
                    break

    writer = threading.Thread(target=_writer, daemon=True)
    writer.start()
    remaining = length
    pos = 0
    try:
        while remaining:
            if write_err:
                raise write_err[0]
            buf = free_q.get()
            want = min(remaining, COPY_CHUNK_BYTES)
            n = source.readinto(memoryview(buf)[:want])
            if not n:
                free_q.put(buf)
                raise ValueError("truncated PHOTON payload")
            mv = memoryview(buf)[:n]
            digest.update(mv)
            end = pos + n
            for lo, hi in slices:
                a, b = max(pos, lo), min(end, hi)
                if a < b:
                    sample_digest.update(mv[a - pos : b - pos])
            work_q.put((buf, n))
            pos = end
            remaining -= n
    finally:
        work_q.put(None)
        writer.join()
    if write_err:
        raise write_err[0]
    if digest.hexdigest() != expected:
        raise ValueError("PHOTON payload fingerprint mismatch")
    return sample_digest.hexdigest()


def copy_verified(source, destination, length, expected):
    copy_verified_with_sample(source, destination, length, expected)


def pack(manifest, destination):
    from converter import PORTABLE

    if manifest.get("format") != PORTABLE:
        raise ValueError("pack expects a portable HierGen manifest")
    if destination.suffix.lower() != ".photon":
        raise ValueError("output path must end in .photon")
    hierarchy = dict(manifest["hierarchy"])
    files = [Path(manifest["source"]["path"]), Path(hierarchy["weights"])]
    fingerprints = [hierarchy["source_sha256"], hierarchy["weights_sha256"]]
    hierarchy["weights"] = PARTS[1]
    manifest = {**manifest, "source": {**manifest["source"], "path": PARTS[0]}, "hierarchy": hierarchy}
    entries = []
    offset = 0
    for name, path, checksum in zip(PARTS, files, fingerprints, strict=True):
        length = path.stat().st_size
        entries.append({"name": name, "offset": offset, "size": length, "sha256": checksum})
        offset = aligned(offset + length)
    header = json.dumps(
        {"format": "photon-container", "version": 1, "entries": entries, "runtime": manifest},
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    if len(header) > HEADER_LIMIT:
        raise ValueError("PHOTON header exceeds limit")
    if destination.exists():
        raise FileExistsError(destination)
    with tempfile.TemporaryDirectory(dir=destination.parent) as folder:
        temporary = Path(folder) / "output.photon"
        with temporary.open("wb") as output:
            output.write(MAGIC + struct.pack("<Q", len(header)) + header)
            origin = aligned(output.tell())
            for entry, path in zip(entries, files, strict=True):
                output.seek(origin + entry["offset"])
                with path.open("rb") as source:
                    copy_verified(source, output, entry["size"], entry["sha256"])
                    if source.read(1):
                        raise ValueError(f"file grew while packing: {path}")
            output.flush()
            os.fsync(output.fileno())
        if os.name == "nt":
            os.rename(temporary, destination)
        else:
            os.link(temporary, destination)
    return destination.resolve()


def inspect(stream):
    from converter import PORTABLE

    prefix = stream.read(16)
    if len(prefix) != 16 or prefix[:8] != MAGIC:
        raise ValueError("invalid PHOTON v1 file header")
    length = struct.unpack("<Q", prefix[8:])[0]
    if not 1 <= length <= HEADER_LIMIT:
        raise ValueError("invalid PHOTON header length")
    raw = stream.read(length)
    if len(raw) != length:
        raise ValueError("truncated PHOTON header")
    header = json.loads(raw)
    if (
        not isinstance(header, dict)
        or header.get("format") != "photon-container"
        or type(header.get("version")) is not int
        or header["version"] != 1
    ):
        raise ValueError("unsupported PHOTON container version")
    entries = header["entries"]
    if tuple(x["name"] for x in entries) != PARTS:
        raise ValueError("invalid PHOTON payload list")
    runtime = header["runtime"]
    if runtime["format"] != PORTABLE:
        raise ValueError("unsupported PHOTON runtime configuration")
    hierarchy = runtime["hierarchy"]
    source = runtime["source"]
    checksums = (hierarchy["source_sha256"], hierarchy["weights_sha256"])
    if (source["path"], hierarchy["weights"]) != PARTS:
        raise ValueError("invalid PHOTON managed paths")
    offset = 0
    for entry, checksum in zip(entries, checksums, strict=True):
        if (
            type(entry["size"]) is not int
            or entry["size"] <= 0
            or type(entry["offset"]) is not int
            or entry["offset"] != offset
        ):
            raise ValueError("invalid PHOTON payload extent")
        if (
            entry["sha256"] != checksum
            or not isinstance(checksum, str)
            or len(checksum) != 64
            or any(c not in "0123456789abcdef" for c in checksum)
        ):
            raise ValueError("invalid PHOTON payload fingerprint")
        offset = aligned(offset + entry["size"])
    start = aligned(16 + length)
    expected = start + entries[-1]["offset"] + entries[-1]["size"]
    stream.seek(0, os.SEEK_END)
    if stream.tell() != expected or entries[0]["size"] != source["bytes"]:
        raise ValueError("unexpected PHOTON file size")
    return header, start, sha(raw)


def resolve(bundle, cache, *, verify_cache=False):
    from converter import digest

    if bundle.suffix.lower() != ".photon":
        raise ValueError("runtime input must be a .photon file")
    with bundle.open("rb") as stream:
        header, start, key = inspect(stream)
        cache.mkdir(parents=True, exist_ok=True)
        folder = cache / key
        if not folder.exists():
            with tempfile.TemporaryDirectory(dir=cache) as temporary:
                new = Path(temporary) / "bundle"
                new.mkdir()
                samples = {}
                for entry in header["entries"]:
                    stream.seek(start + entry["offset"])
                    with (new / entry["name"]).open("xb") as output:
                        samples[entry["name"]] = copy_verified_with_sample(
                            stream, output, entry["size"], entry["sha256"]
                        )
                _write_receipt(new, header["entries"], precomputed_samples=samples)
                try:
                    new.rename(folder)
                except OSError:
                    if not folder.is_dir():
                        raise
                else:
                    return runtime_config(header, folder)
        if not verify_cache and _fast_verify_cached(folder, header["entries"]):
            return runtime_config(header, folder)
        for entry in header["entries"]:
            path = folder / entry["name"]
            if path.stat().st_size != entry["size"] or digest(path) != entry["sha256"]:
                raise ValueError(f"cached PHOTON payload fingerprint mismatch: {path.name}")
        try:
            _write_receipt(folder, header["entries"])
        except OSError:
            pass
    return runtime_config(header, folder)


def runtime_config(header, folder):
    runtime = header["runtime"]
    runtime["source"]["path"] = str((folder / PARTS[0]).resolve())
    runtime["hierarchy"]["weights"] = str((folder / PARTS[1]).resolve())
    return runtime
