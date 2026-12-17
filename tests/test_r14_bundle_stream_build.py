"""Round 14 PR 3 tests: lazy CLI imports, zero-extract PhotonBundle mmap/SliceIO,
pure-Python GGUF KV reader, deduplicated blob cache, vectorized chunked Q8_0/Q4_0/F16
transcoders, fast find_sidecar, and SIMD/LTO/PGO/stamp build pipeline.

100% pure-Python + NumPy (no torch, transformers, gguf, cmake, or GPU required).
"""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import time
import tracemalloc
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import build
import bundle
import converter
import photon
import photon_common


# ---------------------------------------------------------------------------
# Pure-Python GGUF v3 binary builder helper (no `gguf` dependency)
# ---------------------------------------------------------------------------

def _pack_gguf_str(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _build_synthetic_gguf(kvs: list[tuple[str, int, object]], payload: bytes = b"") -> bytes:
    """Build a minimal valid GGUF v3 binary stream with arbitrary KV entries."""
    out = bytearray()
    out += b"GGUF"
    out += struct.pack("<I", 3)  # version 3
    out += struct.pack("<Q", 0)  # tensor_count = 0
    out += struct.pack("<Q", len(kvs))

    for key, vtype, val in kvs:
        out += _pack_gguf_str(key)
        out += struct.pack("<I", vtype)
        if vtype == bundle.GGUF_TYPE_UINT32:
            out += struct.pack("<I", int(val))
        elif vtype == bundle.GGUF_TYPE_INT32:
            out += struct.pack("<i", int(val))
        elif vtype == bundle.GGUF_TYPE_FLOAT32:
            out += struct.pack("<f", float(val))
        elif vtype == bundle.GGUF_TYPE_BOOL:
            out += struct.pack("<?", bool(val))
        elif vtype == bundle.GGUF_TYPE_STRING:
            out += _pack_gguf_str(str(val))
        elif vtype == bundle.GGUF_TYPE_ARRAY:
            elem_type, items = val
            out += struct.pack("<IQ", elem_type, len(items))
            if elem_type == bundle.GGUF_TYPE_STRING:
                for item in items:
                    out += _pack_gguf_str(str(item))
            elif elem_type == bundle.GGUF_TYPE_FLOAT32:
                out += struct.pack(f"<{len(items)}f", *items)
            elif elem_type == bundle.GGUF_TYPE_UINT32:
                out += struct.pack(f"<{len(items)}I", *items)
            else:
                raise ValueError(f"unsupported test array elem_type {elem_type}")
        else:
            raise ValueError(f"unsupported test vtype {vtype}")

    out += payload
    return bytes(out)


def _pack_test_bundle(tmpdir: Path, base_bytes: bytes, hier_bytes: bytes, name: str = "model.photon") -> Path:
    base = tmpdir / f"{name}.base.gguf"
    hier = tmpdir / f"{name}.hier.gguf"
    base.write_bytes(base_bytes)
    hier.write_bytes(hier_bytes)
    manifest = {
        "format": photon_common.PORTABLE,
        "source": {"path": str(base), "bytes": len(base_bytes)},
        "hierarchy": {
            "weights": str(hier),
            "source_sha256": photon_common.digest(base),
            "weights_sha256": photon_common.digest(hier),
        },
    }
    out = tmpdir / name
    bundle.pack(manifest, out)
    return out


# ---------------------------------------------------------------------------
# Reference ggml Q8_0 and Q4_0 implementations for bit-exact parity testing
# ---------------------------------------------------------------------------

def _ref_quantize_q8_0(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32).reshape(-1, 32)
    out = bytearray()
    for row in x:
        amax = float(np.max(np.abs(row)))
        d = np.float32(amax / 127.0)
        inv_d = np.float32(1.0 / d) if d != 0.0 else np.float32(0.0)
        qs = np.clip(np.rint(row * inv_d), -127, 127).astype(np.int8)
        out += np.float16(d).astype("<f2").tobytes()
        out += qs.tobytes()
    return np.frombuffer(bytes(out), dtype=np.uint8)


def _ref_dequantize_q8_0(raw: bytes) -> np.ndarray:
    n_blocks = len(raw) // 34
    out = np.empty((n_blocks, 32), dtype=np.float32)
    for i in range(n_blocks):
        blk = raw[i * 34 : (i + 1) * 34]
        d = np.frombuffer(blk[:2], dtype="<f2")[0].astype(np.float32)
        qs = np.frombuffer(blk[2:], dtype=np.int8).astype(np.float32)
        out[i] = qs * d
    return out.reshape(-1)


def _ref_quantize_q4_0(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32).reshape(-1, 32)
    out = bytearray()
    for row in x:
        idx = int(np.argmax(np.abs(row)))
        signed_max = float(row[idx])
        d = np.float32(signed_max / -8.0)
        inv_d = np.float32(1.0 / d) if d != 0.0 else np.float32(0.0)
        q = np.clip(np.floor(row * inv_d + np.float32(8.5)), 0, 15).astype(np.uint8)
        packed = (q[:16] | (q[16:] << np.uint8(4))).astype(np.uint8)
        out += np.float16(d).astype("<f2").tobytes()
        out += packed.tobytes()
    return np.frombuffer(bytes(out), dtype=np.uint8)


def _ref_dequantize_q4_0(raw: bytes) -> np.ndarray:
    n_blocks = len(raw) // 18
    out = np.empty((n_blocks, 32), dtype=np.float32)
    for i in range(n_blocks):
        blk = raw[i * 18 : (i + 1) * 18]
        d = np.frombuffer(blk[:2], dtype="<f2")[0].astype(np.float32)
        qs = np.frombuffer(blk[2:], dtype=np.uint8)
        out[i, :16] = ((qs & 0x0F).astype(np.int8) - 8).astype(np.float32) * d
        out[i, 16:] = ((qs >> 4).astype(np.int8) - 8).astype(np.float32) * d
    return out.reshape(-1)


# ---------------------------------------------------------------------------
# Test Cases
# ---------------------------------------------------------------------------

class TestLazyImportsAndCommon(unittest.TestCase):
    def test_photon_common_exports_and_reexports(self):
        self.assertEqual(converter.PORTABLE, photon_common.PORTABLE)
        self.assertEqual(converter.DEFAULT_WORKER, photon_common.DEFAULT_WORKER)
        self.assertIs(converter.digest, photon_common.digest)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "sample.bin"
            payload = b"photon-common-digest-test" * 100
            p.write_bytes(payload)
            self.assertEqual(
                photon_common.digest(p), hashlib.sha256(payload).hexdigest()
            )

    def test_lazy_imports_block_gguf_numpy_jinja2(self):
        code = (
            "import sys\n"
            "class Blocker:\n"
            "    def find_spec(self, fullname, path, target=None):\n"
            "        if fullname.split('.')[0] in ('gguf', 'numpy', 'jinja2'):\n"
            "            raise ImportError(f'blocked {fullname}')\n"
            "sys.meta_path.insert(0, Blocker())\n"
            "import photon_common, bundle, converter, photon\n"
            "assert bundle.PORTABLE == photon_common.PORTABLE\n"
            "assert converter.PORTABLE == photon_common.PORTABLE\n"
            "assert photon.DEFAULT_WORKER == photon_common.DEFAULT_WORKER\n"
            "print('OK')\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertEqual(proc.stdout.strip(), "OK")

    def test_photon_help_cold_start_and_no_heavy_deps(self):
        # Measure photon.py --help cold start with gguf/numpy/jinja2 blocked.
        wrapper = (
            "import sys\n"
            "class Blocker:\n"
            "    def find_spec(self, fullname, path, target=None):\n"
            "        if fullname.split('.')[0] in ('gguf', 'numpy', 'jinja2'):\n"
            "            raise ImportError(f'blocked {fullname}')\n"
            "sys.meta_path.insert(0, Blocker())\n"
            "sys.argv = ['photon.py', '--help']\n"
            "import photon\n"
            "photon.main()\n"
        )
        times_ms = []
        for _ in range(3):
            t0 = time.perf_counter()
            proc = subprocess.run(
                [sys.executable, "-c", wrapper],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertIn("Shino Engine", proc.stdout)
            times_ms.append(dt_ms)
        # Verify fast startup (< 150 ms even under CI/sandbox CPU contention; typical ~25-45 ms)
        self.assertLess(min(times_ms), 150.0, msg=f"slow startup times: {times_ms}")


class TestPhotonBundleZeroExtractAndGGUFKV(unittest.TestCase):
    def test_sliceio_mmap_roundtrip_and_verification(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            base_bytes = b"GGUF" + os.urandom(12345)
            hier_bytes = b"GGUF" + os.urandom(7777)
            photon_path = _pack_test_bundle(tmp, base_bytes, hier_bytes)

            with bundle.PhotonBundle(photon_path) as pb:
                # SliceIO buffered & raw reads + seek/tell
                with pb.open_entry("base.gguf", buffered=False) as raw:
                    self.assertEqual(raw.tell(), 0)
                    head = raw.read(16)
                    self.assertEqual(head, base_bytes[:16])
                    raw.seek(-32, os.SEEK_END)
                    tail = raw.read(64)
                    self.assertEqual(tail, base_bytes[-32:])
                    raw.seek(0)
                    buf = bytearray(len(base_bytes))
                    n = raw.readinto(buf)
                    self.assertEqual(n, len(base_bytes))
                    self.assertEqual(bytes(buf), base_bytes)

                with pb.open_entry("hierarchy.gguf", buffered=True) as hstream:
                    self.assertEqual(hstream.read(), hier_bytes)

                # mmap entry_view bit-exact roundtrip
                with pb.entry_view("base.gguf") as mv_base:
                    self.assertEqual(len(mv_base), len(base_bytes))
                    self.assertEqual(bytes(mv_base), base_bytes)
                with pb.entry_view("hierarchy.gguf") as mv_hier:
                    self.assertEqual(len(mv_hier), len(hier_bytes))
                    self.assertEqual(bytes(mv_hier), hier_bytes)

                # sampled_verify & full_verify_mmap succeed
                sampled = pb.sampled_verify()
                full = pb.full_verify_mmap()
                self.assertEqual(full["base.gguf"], hashlib.sha256(base_bytes).hexdigest())
                self.assertEqual(full["hierarchy.gguf"], hashlib.sha256(hier_bytes).hexdigest())
                self.assertEqual(sampled["base.gguf"], full["base.gguf"])

            # Corrupt 1 byte inside base.gguf payload and verify detection
            raw_photon = bytearray(photon_path.read_bytes())
            raw_photon[bundle.ALIGNMENT + 100] ^= 0xFF
            photon_path.write_bytes(bytes(raw_photon))
            with bundle.PhotonBundle(photon_path) as pb:
                with self.assertRaises(ValueError):
                    pb.sampled_verify("base.gguf")
                with self.assertRaises(ValueError):
                    pb.full_verify_mmap("base.gguf")

    def test_pure_python_gguf_kv_reader_and_zero_extract_chat_template(self):
        template_str = (
            "{{ bos_token }}{% for m in messages %}"
            "<|{{ m['role'] }}|>{{ m['content'] }}{{ eos_token }}"
            "{% endfor %}<|assistant|>"
        )
        # Include a 65536-token vocabulary array BEFORE the chat_template to verify fast skipping
        vocab = [f"tok_{i}" for i in range(65536)]
        vocab[1] = "<BOS>"
        vocab[2] = "<EOS>"
        base_gguf = _build_synthetic_gguf(
            [
                ("general.architecture", bundle.GGUF_TYPE_STRING, "llama"),
                ("tokenizer.ggml.tokens", bundle.GGUF_TYPE_ARRAY, (bundle.GGUF_TYPE_STRING, vocab)),
                ("tokenizer.ggml.scores", bundle.GGUF_TYPE_ARRAY, (bundle.GGUF_TYPE_FLOAT32, [0.0] * 1024)),
                ("tokenizer.ggml.bos_token_id", bundle.GGUF_TYPE_UINT32, 1),
                ("tokenizer.ggml.eos_token_id", bundle.GGUF_TYPE_UINT32, 2),
                ("tokenizer.chat_template", bundle.GGUF_TYPE_STRING, template_str),
            ]
        )
        hier_gguf = _build_synthetic_gguf(
            [("general.architecture", bundle.GGUF_TYPE_STRING, "photon_hiergen")]
        )

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            photon_path = _pack_test_bundle(tmp, base_gguf, hier_gguf)

            # Direct KV subset read via SliceIO
            with bundle.PhotonBundle(photon_path) as pb:
                with pb.open_entry("base.gguf") as stream:
                    kv = bundle.read_gguf_kv_subset(
                        stream,
                        {"general.architecture", "tokenizer.chat_template", "tokenizer.ggml.bos_token_id"},
                    )
                    self.assertEqual(kv["general.architecture"], "llama")
                    self.assertEqual(kv["tokenizer.chat_template"], template_str)
                    self.assertEqual(kv["tokenizer.ggml.bos_token_id"], 1)

                    picked = bundle.read_gguf_kv_subset(
                        stream,
                        {"tokenizer.ggml.tokens"},
                        array_indices={"tokenizer.ggml.tokens": {1, 2}},
                    )
                    self.assertEqual(picked["tokenizer.ggml.tokens"], {1: "<BOS>", 2: "<EOS>"})

            # Zero-extract chat_template() directly on .photon without gguf installed
            render = photon.chat_template(photon_path)
            self.assertIsNotNone(render)
            rendered = render([{"role": "user", "content": "Hello PHOTON"}])
            self.assertEqual(rendered, "<BOS><|user|>Hello PHOTON<EOS><|assistant|>")
            self.assertFalse(render.preserve_inkling)

            # Ensure no extraction directory was created
            self.assertFalse((tmp / ".photon").exists())


class TestBlobDedupAndConcurrentResolve(unittest.TestCase):
    def test_multi_sidecar_hardlink_dedup_st_ino(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            shared_base = b"GGUF" + os.urandom(32768)
            hier_a = b"GGUF" + b"A" * 4096
            hier_b = b"GGUF" + b"B" * 4096
            bundle_a = _pack_test_bundle(tmp, shared_base, hier_a, name="sidecar_a.photon")
            bundle_b = _pack_test_bundle(tmp, shared_base, hier_b, name="sidecar_b.photon")
            cache = tmp / "cache"

            cfg_a = bundle.resolve(bundle_a, cache)
            cfg_b = bundle.resolve(bundle_b, cache)

            base_a = Path(cfg_a["source"]["path"])
            base_b = Path(cfg_b["source"]["path"])
            hier_a_p = Path(cfg_a["hierarchy"]["weights"])
            hier_b_p = Path(cfg_b["hierarchy"]["weights"])

            self.assertNotEqual(base_a, base_b)
            # Hardlink deduplication: identical inode for shared base.gguf!
            self.assertEqual(base_a.stat().st_ino, base_b.stat().st_ino)
            self.assertNotEqual(hier_a_p.stat().st_ino, hier_b_p.stat().st_ino)

            # Blob exists at cache/blobs/<sha[:2]>/<sha>.gguf with matching inode
            base_sha = hashlib.sha256(shared_base).hexdigest()
            blob_path = cache / "blobs" / base_sha[:2] / f"{base_sha}.gguf"
            self.assertTrue(blob_path.is_file())
            self.assertEqual(blob_path.stat().st_ino, base_a.stat().st_ino)

    def test_copy_verified_inline_sampled_matches_sampled_fingerprint_large(self):
        # > 4 MiB payload exercises the 4-window inline sampled-fingerprint path
        size = 5 * 1024 * 1024 + 137
        payload = os.urandom(size)
        expected_sha = hashlib.sha256(payload).hexdigest()
        with tempfile.TemporaryDirectory() as td:
            dst = Path(td) / "out.bin"
            with dst.open("wb") as out:
                inline_sampled = bundle.copy_verified(
                    io.BytesIO(payload), out, size, expected_sha, return_sampled=True
                )
            disk_sampled = bundle.sampled_fingerprint(dst, size)
            self.assertEqual(inline_sampled, disk_sampled)

    def test_concurrent_8_thread_resolve_receipt_safety(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            base_bytes = b"GGUF" + os.urandom(65536)
            hier_bytes = b"GGUF" + os.urandom(8192)
            photon_path = _pack_test_bundle(tmp, base_bytes, hier_bytes)
            cache = tmp / "cache"

            def _worker(_idx):
                return bundle.resolve(photon_path, cache)

            with ThreadPoolExecutor(max_workers=8) as pool:
                results = list(pool.map(_worker, range(8)))

            paths = {r["source"]["path"] for r in results}
            self.assertEqual(len(paths), 1)
            folder = Path(next(iter(paths))).parent
            receipt_path = folder / bundle.RECEIPT_NAME
            self.assertTrue(receipt_path.is_file())
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
            self.assertEqual(receipt["version"], 1)
            self.assertEqual(set(receipt["entries"].keys()), {"base.gguf", "hierarchy.gguf"})
            # No stray temp receipt files left behind
            leftover_tmps = list(folder.glob("*.tmp"))
            self.assertEqual(leftover_tmps, [])

            # Also stress concurrent receipt healing when receipt is deleted
            receipt_path.unlink()
            with ThreadPoolExecutor(max_workers=8) as pool:
                healed = list(pool.map(_worker, range(8)))
            self.assertEqual({r["source"]["path"] for r in healed}, paths)
            self.assertTrue(receipt_path.is_file())
            self.assertEqual(list(folder.glob("*.tmp")), [])


class TestChunkedTranscodersAndFastSidecar(unittest.TestCase):
    def test_q8_0_q4_0_f16_bit_exact_parity_vs_reference(self):
        rng = np.random.default_rng(2026)
        # Include edge cases: all zeros, uniform negative, mixed magnitudes, multi-row
        rows = np.vstack(
            [
                np.zeros((2, 64), dtype=np.float32),
                np.full((2, 64), -3.5, dtype=np.float32),
                rng.standard_normal((128, 64)).astype(np.float32) * 5.0,
            ]
        )

        # Q8_0 parity (multi-chunk, single & multi-threaded)
        ref_q8 = _ref_quantize_q8_0(rows).reshape(rows.shape[0], -1)
        got_q8_1 = converter.quantize_q8_0_chunked(rows, chunk_bytes=4096, max_workers=1)
        got_q8_4 = converter.quantize_q8_0_chunked(rows, chunk_bytes=4096, max_workers=4)
        np.testing.assert_array_equal(got_q8_1, ref_q8)
        np.testing.assert_array_equal(got_q8_4, ref_q8)

        ref_dq8 = _ref_dequantize_q8_0(ref_q8.tobytes()).reshape(rows.shape)
        got_dq8 = converter.dequantize_q8_0_chunked(got_q8_4, chunk_bytes=4096, max_workers=4)
        np.testing.assert_array_equal(got_dq8, ref_dq8)

        # Q4_0 parity (split-half nibbles, multi-chunk, single & multi-threaded)
        ref_q4 = _ref_quantize_q4_0(rows).reshape(rows.shape[0], -1)
        got_q4_1 = converter.quantize_q4_0_chunked(rows, chunk_bytes=4096, max_workers=1)
        got_q4_4 = converter.quantize_q4_0_chunked(rows, chunk_bytes=4096, max_workers=4)
        np.testing.assert_array_equal(got_q4_1, ref_q4)
        np.testing.assert_array_equal(got_q4_4, ref_q4)

        ref_dq4 = _ref_dequantize_q4_0(ref_q4.tobytes()).reshape(rows.shape)
        got_dq4 = converter.dequantize_q4_0_chunked(got_q4_4, chunk_bytes=4096, max_workers=4)
        np.testing.assert_array_equal(got_dq4, ref_dq4)

        # F16 parity
        ref_f16 = rows.astype("<f2")
        got_f16 = converter.cast_f32_to_f16_chunked(rows, chunk_bytes=4096, max_workers=4)
        np.testing.assert_array_equal(got_f16.view(np.uint16), ref_f16.view(np.uint16))

    def test_chunked_ram_savings_vs_whole_tensor_q8_0(self):
        rng = np.random.default_rng(7)
        # 16 MiB float32 tensor (4M floats)
        tensor = rng.standard_normal((128 * 1024, 32)).astype(np.float32)

        def _naive_whole_tensor(x):
            amax = np.max(np.abs(x), axis=1)
            d = amax / np.float32(127.0)
            inv_d = np.where(d != 0.0, np.float32(1.0) / d, np.float32(0.0))
            q = np.clip(np.rint(x * inv_d[:, None]), -127.0, 127.0).astype(np.int8)
            out = np.empty(x.shape[0], dtype=np.dtype([("d", "<f2"), ("qs", "i1", (32,))]))
            out["d"] = d.astype(np.float16)
            out["qs"] = q
            return out.view(np.uint8)

        tracemalloc.start()
        _ = _naive_whole_tensor(tensor)
        _, naive_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        tracemalloc.start()
        _ = converter.quantize_q8_0_chunked(tensor, chunk_bytes=1024 * 1024, max_workers=1)
        _, chunked_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        # Chunked pre-allocated output uses substantially less transient peak RAM
        self.assertLess(chunked_peak, naive_peak)

    def test_fast_find_sidecar_skips_huge_base_and_65k_arrays(self):
        source_sha = "a" * 64
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            # 1) A base model with a 65K-token array (wrong architecture)
            vocab = [f"v{i}" for i in range(65536)]
            base_with_vocab = tmp / "base_model.gguf"
            base_with_vocab.write_bytes(
                _build_synthetic_gguf(
                    [
                        ("tokenizer.ggml.tokens", bundle.GGUF_TYPE_ARRAY, (bundle.GGUF_TYPE_STRING, vocab)),
                        ("general.architecture", bundle.GGUF_TYPE_STRING, "llama"),
                    ]
                )
            )
            # 2) An oversized file skipped by st_size pre-filter
            huge_fake = tmp / "huge_base.gguf"
            with huge_fake.open("wb") as f:
                f.truncate(2 * 1024 * 1024)  # 2 MiB; we'll pass max_bytes=1 MiB below

            # 3) Two valid sidecars with different training_steps
            for step in (100, 400):
                sc = tmp / f"sidecar_{step}.gguf"
                sc.write_bytes(
                    _build_synthetic_gguf(
                        [
                            ("general.architecture", bundle.GGUF_TYPE_STRING, "photon_hiergen"),
                            ("photon.source_sha256", bundle.GGUF_TYPE_STRING, source_sha),
                            ("photon.chunk_size", bundle.GGUF_TYPE_UINT32, 64),
                            ("photon.prefix_tokens", bundle.GGUF_TYPE_UINT32, 4),
                            ("photon.training_steps", bundle.GGUF_TYPE_UINT32, step),
                            ("photon.rank", bundle.GGUF_TYPE_UINT32, 16),
                        ]
                    )
                )

            found = converter.find_sidecar(
                source_sha, None, [tmp], max_bytes=1024 * 1024
            )
            self.assertEqual(found, (tmp / "sidecar_400.gguf").resolve())


class TestBuildPipelineFlagsAndStamp(unittest.TestCase):
    def test_linux_flags_portable_pgo_lto_and_tools(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            headers = tmp / "llama"
            library = tmp / "lib"
            binary = tmp / "photon-core"

            # Default native + LTO + FP fast flags
            cmd = build.build_linux_command(
                headers=headers,
                library=library,
                binary=binary,
                tools={"launcher": "/usr/bin/ccache", "ninja": None, "lld": "/usr/bin/ld.lld"},
            )
            self.assertEqual(cmd[0], "/usr/bin/ccache")
            self.assertEqual(cmd[1], "g++")
            for flag in (
                "-O3",
                "-march=native",
                "-ffp-contract=fast",
                "-fno-math-errno",
                "-fno-trapping-math",
                "-fno-signed-zeros",
                "-fassociative-math",
                "-flto=auto",
                "-fuse-ld=lld",
            ):
                self.assertIn(flag, cmd)

            # --portable removes -march=native
            cmd_portable = build.build_linux_command(
                headers=headers,
                library=library,
                binary=binary,
                portable=True,
                tools={"launcher": None, "ninja": None, "lld": None},
            )
            self.assertNotIn("-march=native", cmd_portable)
            self.assertIn("-ffp-contract=fast", cmd_portable)
            self.assertIn("-flto=auto", cmd_portable)

            # --pgo-generate
            cmd_gen = build.build_linux_command(
                headers=headers,
                library=library,
                binary=binary,
                pgo_generate=True,
                pgo_dir=tmp / "pgo",
                tools={"launcher": None, "ninja": None, "lld": None},
            )
            self.assertTrue(any(f.startswith("-fprofile-generate=") for f in cmd_gen))

            # --pgo-use
            cmd_use = build.build_linux_command(
                headers=headers,
                library=library,
                binary=binary,
                pgo_use=tmp / "pgo",
                tools={"launcher": None, "ninja": None, "lld": None},
            )
            self.assertTrue(any(f.startswith("-fprofile-use=") for f in cmd_use))
            self.assertIn("-fprofile-correction", cmd_use)

    def test_cmake_commands_and_ram_bounded_jobs(self):
        # RAM-bounded jobs: 16 CPUs, 4.5 GB RAM, 1.5 GB/job -> 3 jobs
        self.assertEqual(
            build.compute_parallel_jobs(None, cpu_count=16, mem_bytes=4_500_000_000),
            3,
        )
        # Explicit --jobs overrides RAM bound
        self.assertEqual(
            build.compute_parallel_jobs(6, cpu_count=16, mem_bytes=1_000_000_000),
            6,
        )

        cfg, bld = build.build_cmake_commands(
            root=ROOT,
            build_dir=Path("/tmp/b"),
            headers=Path("/tmp/llama"),
            binary_parent=Path("/tmp/out"),
            worker_name="photon-core",
            platform_options=["-DGGML_METAL=OFF"],
            portable=False,
            lto=True,
            jobs=3,
            tools={"launcher": "/usr/bin/sccache", "ninja": "/usr/bin/ninja", "lld": None},
            use_ninja=True,
        )
        self.assertIn("-G", cfg)
        self.assertIn("Ninja", cfg)
        self.assertIn("-DSHINO_NATIVE=ON", cfg)
        self.assertIn("-DCMAKE_INTERPROCEDURAL_OPTIMIZATION=ON", cfg)
        self.assertIn("-DCMAKE_CXX_COMPILER_LAUNCHER=/usr/bin/sccache", cfg)
        self.assertIn("--parallel", bld)
        self.assertIn("3", bld)

    def test_incremental_stamp_skip_and_invalidation(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            src = tmp / "worker.cpp"
            src.write_text("int main() { return 0; }\n", encoding="utf-8")
            binary = tmp / "photon-core"
            stamp_path = build.stamp_path_for(binary)
            self.assertEqual(stamp_path.name, ".photon-core.stamp")

            cmd = ["g++", "-O3", "-march=native", str(src), "-o", str(binary)]
            stamp1 = build.compute_build_stamp([src], cmd)
            # Not up to date before binary & stamp exist
            self.assertFalse(build.is_build_up_to_date(binary, stamp_path, stamp1))

            binary.write_bytes(b"ELF-fake")
            build.write_build_stamp(stamp_path, stamp1)
            self.assertTrue(build.is_build_up_to_date(binary, stamp_path, stamp1))

            # Modifying source invalidates stamp
            src.write_text("int main() { return 1; }\n", encoding="utf-8")
            stamp2 = build.compute_build_stamp([src], cmd)
            self.assertNotEqual(stamp1, stamp2)
            self.assertFalse(build.is_build_up_to_date(binary, stamp_path, stamp2))

            # Changing flags invalidates stamp
            cmd_portable = ["g++", "-O3", str(src), "-o", str(binary)]
            stamp3 = build.compute_build_stamp([src], cmd_portable)
            self.assertNotEqual(stamp2, stamp3)

    def test_cmakelists_contains_native_and_ipo(self):
        cmake_text = (ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
        self.assertIn("option(SHINO_NATIVE", cmake_text)
        self.assertIn("CheckIPOSupported", cmake_text)
        self.assertIn("INTERPROCEDURAL_OPTIMIZATION", cmake_text)
        self.assertIn("-ffp-contract=fast", cmake_text)


if __name__ == "__main__":
    unittest.main()
