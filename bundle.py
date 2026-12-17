"""PHOTON v1 single-file container with zero-extraction mmap reader and deduplicated cache."""
import contextlib
import hashlib
import io
import json
import mmap
import os
from pathlib import Path
import struct
import sys
import tempfile
import threading

from photon_common import PORTABLE, digest as _default_digest

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows
    fcntl = None


MAGIC = b"PHOTON1\n"
ALIGNMENT = 4096
HEADER_LIMIT = 128 * 1024
PARTS = ("base.gguf", "hierarchy.gguf")
RECEIPT_NAME = ".photon-cache-receipt.json"
SAMPLE_BYTES = 1024 * 1024
COPY_BUFFER_BYTES = 8 * 1024 * 1024
BLOBS_DIR_NAME = "blobs"

# Linux ioctl constants for copy-on-write reflink cloning (Btrfs / XFS / bcachefs).
_FICLONE = 0x40049409
_FICLONERANGE = 0x4020940D

# GGUF v2/v3 binary value type tags.
GGUF_MAGIC = b"GGUF"
GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12

_GGUF_SCALAR_FORMATS = {
    GGUF_TYPE_UINT8: ("B", 1),
    GGUF_TYPE_INT8: ("b", 1),
    GGUF_TYPE_UINT16: ("H", 2),
    GGUF_TYPE_INT16: ("h", 2),
    GGUF_TYPE_UINT32: ("I", 4),
    GGUF_TYPE_INT32: ("i", 4),
    GGUF_TYPE_FLOAT32: ("f", 4),
    GGUF_TYPE_BOOL: ("?", 1),
    GGUF_TYPE_UINT64: ("Q", 8),
    GGUF_TYPE_INT64: ("q", 8),
    GGUF_TYPE_FLOAT64: ("d", 8),
}


def aligned(offset):
    return (offset + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT


def sha(data):
    return hashlib.sha256(data).hexdigest()


def _resolve_digest():
    """Return converter.digest if converter is already imported (test monkeypatch compatibility),
    otherwise use zero-dependency photon_common.digest."""
    converter_mod = sys.modules.get("converter")
    if converter_mod is not None and hasattr(converter_mod, "digest"):
        return converter_mod.digest
    return _default_digest


def _sample_windows(size):
    """Return sorted non-overlapping (offset, length) windows for sampled_fingerprint."""
    if size <= 4 * SAMPLE_BYTES:
        return [(0, size)]
    span = size - SAMPLE_BYTES
    return [
        (max(0, min(span, int(frac * span))), SAMPLE_BYTES)
        for frac in (0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0)
    ]


def sampled_fingerprint(path, size):
    """Hash up to four 1 MiB slices (start, 33%, 66%, end) for O(1) warm-cache checks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        if size <= 4 * SAMPLE_BYTES:
            buf = bytearray(min(size, SAMPLE_BYTES) if size > 0 else 1)
            view = memoryview(buf)
            while True:
                n = stream.readinto(view)
                if not n:
                    break
                digest.update(view[:n])
            return digest.hexdigest()
        buf = bytearray(SAMPLE_BYTES)
        view = memoryview(buf)
        for offset, length in _sample_windows(size):
            stream.seek(offset)
            read_total = 0
            while read_total < length:
                n = stream.readinto(view[read_total:length])
                if not n:
                    raise ValueError("truncated cached PHOTON payload")
                read_total += n
            digest.update(view[:length])
    return digest.hexdigest()


def _sampled_fingerprint_fd(fd, base_offset, size):
    """Compute sampled_fingerprint directly from an open fd slice via os.pread."""
    digest = hashlib.sha256()
    has_pread = hasattr(os, "pread")
    if size <= 4 * SAMPLE_BYTES:
        pos = 0
        while pos < size:
            to_read = min(SAMPLE_BYTES, size - pos)
            if has_pread:
                data = os.pread(fd, to_read, base_offset + pos)
            else:
                os.lseek(fd, base_offset + pos, os.SEEK_SET)
                data = os.read(fd, to_read)
            if not data:
                raise ValueError("truncated PHOTON payload")
            digest.update(data)
            pos += len(data)
        return digest.hexdigest()
    for offset, length in _sample_windows(size):
        pos = 0
        while pos < length:
            to_read = length - pos
            if has_pread:
                data = os.pread(fd, to_read, base_offset + offset + pos)
            else:
                os.lseek(fd, base_offset + offset + pos, os.SEEK_SET)
                data = os.read(fd, to_read)
            if not data:
                raise ValueError("truncated PHOTON payload")
            digest.update(data)
            pos += len(data)
    return digest.hexdigest()


def _build_receipt(folder, entries, *, sampled_digests=None):
    receipt = {"version": 1, "entries": {}}
    for entry in entries:
        name = entry["name"]
        path = folder / name
        st = path.stat()
        sampled = (
            sampled_digests[name]
            if sampled_digests is not None and name in sampled_digests
            else sampled_fingerprint(path, entry["size"])
        )
        receipt["entries"][name] = {
            "size": entry["size"],
            "mtime_ns": st.st_mtime_ns,
            "ino": st.st_ino,
            "sha256": entry["sha256"],
            "sampled_sha256": sampled,
        }
    return receipt


def _write_receipt(folder, entries, *, sampled_digests=None):
    """Write receipt atomically using a unique temporary file + fsync + os.replace."""
    receipt = _build_receipt(folder, entries, sampled_digests=sampled_digests)
    payload = json.dumps(receipt, separators=(",", ":"))
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=folder,
            prefix=RECEIPT_NAME + ".",
            suffix=".tmp",
            delete=False,
        ) as tmp:
            tmp_path = tmp.name
            tmp.write(payload)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp_path, folder / RECEIPT_NAME)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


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
        try:
            st = path.stat()
        except OSError:
            return False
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


def _try_ficlonerange(src_fd, src_offset, dst_fd, length, dst_offset=0):
    """Best-effort Linux FICLONERANGE reflink ioctl for 4 KiB-aligned ranges."""
    if fcntl is None or not sys.platform.startswith("linux"):
        return False
    if src_offset % ALIGNMENT != 0 or dst_offset % ALIGNMENT != 0:
        return False
    try:
        arg = struct.pack("<qQQQ", src_fd, src_offset, length, dst_offset)
        fcntl.ioctl(dst_fd, _FICLONERANGE, arg)
        return True
    except OSError:
        return False


def _try_ficlone(src_fd, dst_fd):
    """Best-effort Linux FICLONE whole-file reflink ioctl."""
    if fcntl is None or not sys.platform.startswith("linux"):
        return False
    try:
        fcntl.ioctl(dst_fd, _FICLONE, src_fd)
        return True
    except OSError:
        return False


def copy_verified(source, destination, length, expected, *, return_sampled=False):
    """Stream-copy `length` bytes using a reusable 8 MiB bytearray + readinto(),
    verifying full SHA-256 and optionally capturing the sampled fingerprint inline."""
    full_digest = hashlib.sha256()
    small_payload = length <= 4 * SAMPLE_BYTES
    windows = None if (not return_sampled or small_payload) else _sample_windows(length)
    sampled_digest = None if (not return_sampled or small_payload) else hashlib.sha256()

    buf_size = min(length, COPY_BUFFER_BYTES) if length > 0 else 1
    buf = bytearray(buf_size)
    view = memoryview(buf)
    has_readinto = hasattr(source, "readinto")

    pos = 0
    remaining = length
    win_idx = 0
    num_windows = len(windows) if windows is not None else 0

    while remaining:
        to_read = min(remaining, COPY_BUFFER_BYTES)
        if has_readinto:
            n = source.readinto(view[:to_read])
            if not n:
                raise ValueError("truncated PHOTON payload")
            chunk = view[:n]
        else:
            data = source.read(to_read)
            if not data:
                raise ValueError("truncated PHOTON payload")
            n = len(data)
            chunk = memoryview(data)

        full_digest.update(chunk)
        if sampled_digest is not None:
            chunk_end = pos + n
            while win_idx < num_windows:
                w_start, w_len = windows[win_idx]
                w_end = w_start + w_len
                if chunk_end <= w_start:
                    break
                if pos < w_end:
                    s_off = max(0, w_start - pos)
                    e_off = min(n, w_end - pos)
                    sampled_digest.update(chunk[s_off:e_off])
                if chunk_end >= w_end:
                    win_idx += 1
                else:
                    break

        destination.write(chunk)
        pos += n
        remaining -= n

    full_hex = full_digest.hexdigest()
    if full_hex != expected:
        raise ValueError("PHOTON payload fingerprint mismatch")
    if return_sampled:
        return full_hex if small_payload else sampled_digest.hexdigest()
    return None


class SliceIO(io.RawIOBase):
    """Read-only io.RawIOBase view over a byte slice of an open file descriptor using os.pread."""

    def __init__(self, fd, base_offset, size, *, lock=None):
        super().__init__()
        self._fd = fd
        self._base_offset = int(base_offset)
        self._size = int(size)
        self._pos = 0
        self._lock = lock or threading.Lock()
        self._has_pread = hasattr(os, "pread")

    def readable(self):
        return True

    def seekable(self):
        return True

    def writable(self):
        return False

    def tell(self):
        if self.closed:
            raise ValueError("I/O operation on closed file")
        return self._pos

    def seek(self, offset, whence=os.SEEK_SET):
        if self.closed:
            raise ValueError("I/O operation on closed file")
        if whence == os.SEEK_SET:
            new_pos = offset
        elif whence == os.SEEK_CUR:
            new_pos = self._pos + offset
        elif whence == os.SEEK_END:
            new_pos = self._size + offset
        else:
            raise ValueError(f"invalid whence: {whence}")
        if new_pos < 0:
            raise ValueError("negative seek position")
        self._pos = new_pos
        return self._pos

    def _pread_bytes(self, n):
        if self._pos >= self._size or n <= 0:
            return b""
        to_read = min(n, self._size - self._pos)
        file_pos = self._base_offset + self._pos
        if self._has_pread:
            data = os.pread(self._fd, to_read, file_pos)
        else:
            with self._lock:
                os.lseek(self._fd, file_pos, os.SEEK_SET)
                data = os.read(self._fd, to_read)
        self._pos += len(data)
        return data

    def read(self, size=-1):
        if self.closed:
            raise ValueError("I/O operation on closed file")
        if size is None or size < 0:
            return self.readall()
        return self._pread_bytes(size)

    def readinto(self, b):
        if self.closed:
            raise ValueError("I/O operation on closed file")
        mv = memoryview(b).cast("B")
        data = self._pread_bytes(len(mv))
        n = len(data)
        mv[:n] = data
        return n

    def close(self):
        # Underlying fd is owned by PhotonBundle; only mark this slice closed.
        super().close()


class PhotonBundle:
    """Zero-extraction reader for .photon v1 containers using SliceIO and aligned mmap."""

    def __init__(self, path):
        self.path = Path(path)
        self._file = self.path.open("rb")
        self._lock = threading.Lock()
        try:
            self.header, self.data_start, self.key = inspect(self._file)
        except Exception:
            self._file.close()
            raise
        self._fd = self._file.fileno()
        self.runtime = self.header["runtime"]
        self.entry_list = list(self.header["entries"])
        self.entries = {entry["name"]: entry for entry in self.entry_list}

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def close(self):
        if self._file is not None and not self._file.closed:
            self._file.close()

    def _get_entry(self, name):
        if self._file.closed:
            raise ValueError("PhotonBundle is closed")
        entry = self.entries.get(name)
        if entry is None:
            raise KeyError(f"unknown PHOTON bundle entry: {name}")
        return entry

    def entry_info(self, name):
        entry = self._get_entry(name)
        return {**entry, "file_offset": self.data_start + entry["offset"]}

    def open_entry(self, name, *, buffered=True):
        entry = self._get_entry(name)
        raw = SliceIO(
            self._fd,
            self.data_start + entry["offset"],
            entry["size"],
            lock=self._lock,
        )
        return io.BufferedReader(raw, buffer_size=65536) if buffered else raw

    @contextlib.contextmanager
    def entry_view(self, name):
        """Yield a zero-copy read-only memoryview backed by mmap aligned to ALLOCATIONGRANULARITY."""
        entry = self._get_entry(name)
        file_offset = self.data_start + entry["offset"]
        size = entry["size"]
        gran = mmap.ALLOCATIONGRANULARITY
        aligned_offset = (file_offset // gran) * gran
        delta = file_offset - aligned_offset
        mm = mmap.mmap(
            self._fd,
            delta + size,
            access=mmap.ACCESS_READ,
            offset=aligned_offset,
        )
        mv = memoryview(mm)[delta : delta + size]
        try:
            yield mv
        finally:
            mv.release()
            mm.close()

    def sampled_verify(self, name=None, *, expected_sampled=None):
        """Compute O(1) sampled SHA-256 directly on .photon payloads without extraction.
        For payloads <= 4 MiB, also verifies full SHA-256 against the container header."""
        targets = [self._get_entry(name)] if name is not None else self.entry_list
        results = {}
        for entry in targets:
            ename = entry["name"]
            sampled = _sampled_fingerprint_fd(
                self._fd, self.data_start + entry["offset"], entry["size"]
            )
            if entry["size"] <= 4 * SAMPLE_BYTES and sampled != entry["sha256"]:
                raise ValueError(f"PHOTON payload fingerprint mismatch: {ename}")
            if expected_sampled is not None and ename in expected_sampled:
                if sampled != expected_sampled[ename]:
                    raise ValueError(f"PHOTON sampled fingerprint mismatch: {ename}")
            results[ename] = sampled
        return results

    def full_verify_mmap(self, name=None):
        """Verify full SHA-256 of payloads directly via zero-copy mmap without extraction."""
        targets = [self._get_entry(name)] if name is not None else self.entry_list
        results = {}
        for entry in targets:
            ename = entry["name"]
            with self.entry_view(ename) as mv:
                h = hashlib.sha256()
                step = COPY_BUFFER_BYTES
                for off in range(0, len(mv), step):
                    h.update(mv[off : off + step])
                actual = h.hexdigest()
            if actual != entry["sha256"]:
                raise ValueError(f"PHOTON payload fingerprint mismatch: {ename}")
            results[ename] = actual
        return results


def _read_exact(stream, n):
    data = stream.read(n)
    if data is None or len(data) != n:
        raise ValueError("truncated GGUF stream")
    return data


def _skip_gguf_value(stream, vtype, endian):
    scalar = _GGUF_SCALAR_FORMATS.get(vtype)
    if scalar is not None:
        stream.seek(scalar[1], os.SEEK_CUR)
        return
    if vtype == GGUF_TYPE_STRING:
        (slen,) = struct.unpack(endian + "Q", _read_exact(stream, 8))
        stream.seek(slen, os.SEEK_CUR)
        return
    if vtype == GGUF_TYPE_ARRAY:
        elem_type, count = struct.unpack(endian + "IQ", _read_exact(stream, 12))
        elem_scalar = _GGUF_SCALAR_FORMATS.get(elem_type)
        if elem_scalar is not None:
            stream.seek(count * elem_scalar[1], os.SEEK_CUR)
            return
        if elem_type == GGUF_TYPE_STRING:
            q_fmt = endian + "Q"
            for _ in range(count):
                (slen,) = struct.unpack(q_fmt, _read_exact(stream, 8))
                stream.seek(slen, os.SEEK_CUR)
            return
        for _ in range(count):
            _skip_gguf_value(stream, elem_type, endian)
        return
    raise ValueError(f"unsupported GGUF value type: {vtype}")


def _read_gguf_value(stream, vtype, endian, *, wanted_indices=None):
    scalar = _GGUF_SCALAR_FORMATS.get(vtype)
    if scalar is not None:
        fmt, size = scalar
        return struct.unpack(endian + fmt, _read_exact(stream, size))[0]
    if vtype == GGUF_TYPE_STRING:
        (slen,) = struct.unpack(endian + "Q", _read_exact(stream, 8))
        return _read_exact(stream, slen).decode("utf-8")
    if vtype == GGUF_TYPE_ARRAY:
        elem_type, count = struct.unpack(endian + "IQ", _read_exact(stream, 12))
        if wanted_indices is not None:
            wanted = {i for i in wanted_indices if 0 <= i < count}
            picked = {}
            if not wanted:
                elem_scalar = _GGUF_SCALAR_FORMATS.get(elem_type)
                if elem_scalar is not None:
                    stream.seek(count * elem_scalar[1], os.SEEK_CUR)
                elif elem_type == GGUF_TYPE_STRING:
                    q_fmt = endian + "Q"
                    for _ in range(count):
                        (slen,) = struct.unpack(q_fmt, _read_exact(stream, 8))
                        stream.seek(slen, os.SEEK_CUR)
                else:
                    for _ in range(count):
                        _skip_gguf_value(stream, elem_type, endian)
                return picked
            max_idx = max(wanted)
            elem_scalar = _GGUF_SCALAR_FORMATS.get(elem_type)
            if elem_scalar is not None:
                fmt, esize = elem_scalar
                arr_start = stream.tell()
                for idx in sorted(wanted):
                    stream.seek(arr_start + idx * esize, os.SEEK_SET)
                    picked[idx] = struct.unpack(endian + fmt, _read_exact(stream, esize))[0]
                stream.seek(arr_start + count * esize, os.SEEK_SET)
                return picked
            q_fmt = endian + "Q"
            for idx in range(count):
                if idx in wanted:
                    picked[idx] = _read_gguf_value(stream, elem_type, endian)
                elif elem_type == GGUF_TYPE_STRING:
                    (slen,) = struct.unpack(q_fmt, _read_exact(stream, 8))
                    stream.seek(slen, os.SEEK_CUR)
                else:
                    _skip_gguf_value(stream, elem_type, endian)
            return picked

        elem_scalar = _GGUF_SCALAR_FORMATS.get(elem_type)
        if elem_scalar is not None:
            fmt, esize = elem_scalar
            raw = _read_exact(stream, count * esize)
            return list(struct.unpack(endian + f"{count}{fmt}", raw))
        return [_read_gguf_value(stream, elem_type, endian) for _ in range(count)]
    raise ValueError(f"unsupported GGUF value type: {vtype}")


def read_gguf_kv_subset(stream, keys, *, array_indices=None, return_types=False):
    """Pure-Python GGUF v2/v3 KV reader that skips unwanted keys and arrays without
    importing `gguf` or decoding 65K-token vocabularies.

    `stream` may be any seekable binary stream (including SliceIO) or bytes-like object.
    """
    if isinstance(stream, (bytes, bytearray, memoryview, mmap.mmap)):
        stream = io.BytesIO(stream)
    stream.seek(0)
    magic = _read_exact(stream, 4)
    if magic != GGUF_MAGIC:
        raise ValueError("not a GGUF file")
    raw_ver = _read_exact(stream, 4)
    ver_le = struct.unpack("<I", raw_ver)[0]
    if ver_le in (2, 3):
        endian = "<"
    else:
        ver_be = struct.unpack(">I", raw_ver)[0]
        if ver_be in (2, 3):
            endian = ">"
        else:
            raise ValueError(f"unsupported GGUF version: {ver_le}")

    _tensor_count, kv_count = struct.unpack(endian + "QQ", _read_exact(stream, 16))
    target_keys = set(keys) if keys is not None else None
    idx_map = array_indices or {}
    found = {}

    if target_keys is not None and not target_keys:
        return found

    q_fmt = endian + "Q"
    i_fmt = endian + "I"

    for _ in range(kv_count):
        (klen,) = struct.unpack(q_fmt, _read_exact(stream, 8))
        key = _read_exact(stream, klen).decode("utf-8")
        (vtype,) = struct.unpack(i_fmt, _read_exact(stream, 4))
        if target_keys is None or key in target_keys:
            val = _read_gguf_value(
                stream, vtype, endian, wanted_indices=idx_map.get(key)
            )
            found[key] = (vtype, val) if return_types else val
            if target_keys is not None and len(found) == len(target_keys):
                break
        else:
            _skip_gguf_value(stream, vtype, endian)

    return found


def pack(manifest, destination):
    if manifest.get("format") != PORTABLE:
        raise ValueError("pack expects a portable HierGen manifest")
    if destination.suffix.lower() != ".photon":
        raise ValueError("output path must end in .photon")
    hierarchy = dict(manifest["hierarchy"])
    files = [Path(manifest["source"]["path"]), Path(hierarchy["weights"])]
    fingerprints = [hierarchy["source_sha256"], hierarchy["weights_sha256"]]
    hierarchy["weights"] = PARTS[1]
    manifest = {
        **manifest,
        "source": {**manifest["source"], "path": PARTS[0]},
        "hierarchy": hierarchy,
    }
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


def _blob_path(cache, sha256_hex):
    return cache / BLOBS_DIR_NAME / sha256_hex[:2] / f"{sha256_hex}.gguf"


def _link_or_clone_blob(blob, dest):
    """Hardlink a content-addressed blob into `dest`, falling back to FICLONE reflink or copy."""
    try:
        os.link(blob, dest)
        return True
    except OSError:
        pass
    try:
        with blob.open("rb") as src, dest.open("xb") as dst:
            if _try_ficlone(src.fileno(), dst.fileno()):
                return True
    except OSError:
        try:
            dest.unlink()
        except OSError:
            pass
    return False


def _materialize_entry_via_blob(stream, start, entry, cache, dest):
    """Extract `entry` into content-addressed `cache/blobs/<sha[:2]>/<sha>.gguf` (if absent)
    and hardlink it into `dest`. Returns the inline-captured sampled_sha256 (or None if reused)."""
    checksum = entry["sha256"]
    size = entry["size"]
    blob = _blob_path(cache, checksum)

    if blob.is_file():
        try:
            if blob.stat().st_size == size and _link_or_clone_blob(blob, dest):
                return None
        except OSError:
            pass

    blob.parent.mkdir(parents=True, exist_ok=True)
    tmp_blob = None
    sampled = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=blob.parent,
            prefix=f".{checksum[:12]}.",
            suffix=".tmp",
            delete=False,
        ) as out:
            tmp_blob = Path(out.name)
            stream.seek(start + entry["offset"])
            sampled = copy_verified(
                stream, out, size, checksum, return_sampled=True
            )
            out.flush()
            os.fsync(out.fileno())

        # Publish blob without clobbering an existing identical blob's inode so concurrent
        # extractors converge on the exact same st_ino.
        published = False
        if os.name != "nt":
            try:
                os.link(tmp_blob, blob)
                published = True
            except FileExistsError:
                published = True
            except OSError:
                published = False
        if published:
            try:
                tmp_blob.unlink()
            except OSError:
                pass
            tmp_blob = None
        else:
            os.replace(tmp_blob, blob)
            tmp_blob = None
    finally:
        if tmp_blob is not None:
            try:
                tmp_blob.unlink()
            except OSError:
                pass

    if _link_or_clone_blob(blob, dest):
        return sampled

    # Last-resort fallback if neither hardlink nor reflink is available on this filesystem.
    stream.seek(start + entry["offset"])
    with dest.open("xb") as output:
        sampled = copy_verified(stream, output, size, checksum, return_sampled=True)
        output.flush()
        os.fsync(output.fileno())
    return sampled


def resolve(bundle, cache, *, verify_cache=False):
    bundle = Path(bundle)
    cache = Path(cache)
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
                sampled_digests = {}
                for entry in header["entries"]:
                    sampled = _materialize_entry_via_blob(
                        stream, start, entry, cache, new / entry["name"]
                    )
                    if sampled is not None:
                        sampled_digests[entry["name"]] = sampled
                _write_receipt(new, header["entries"], sampled_digests=sampled_digests)
                try:
                    new.rename(folder)
                except OSError:
                    if not folder.is_dir():
                        raise
                else:
                    return runtime_config(header, folder)
        if not verify_cache and _fast_verify_cached(folder, header["entries"]):
            return runtime_config(header, folder)
        digest_fn = _resolve_digest()
        for entry in header["entries"]:
            path = folder / entry["name"]
            if path.stat().st_size != entry["size"] or digest_fn(path) != entry["sha256"]:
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
