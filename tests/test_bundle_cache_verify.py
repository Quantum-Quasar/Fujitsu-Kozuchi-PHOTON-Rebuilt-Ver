"""Tests for fast warm-cache verification in bundle.py."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Allow running without gguf installed by stubbing converter.PORTABLE and converter.digest.
if "converter" not in sys.modules:
    stub = types.ModuleType("converter")
    stub.PORTABLE = "photon-hiergen-portable-v1"

    def _digest(path):
        h = hashlib.sha256()
        with Path(path).open("rb") as f:
            while chunk := f.read(8 * 1024 * 1024):
                h.update(chunk)
        return h.hexdigest()

    stub.digest = _digest
    sys.modules["converter"] = stub

import bundle
import converter


class BundleCacheVerifyTests(unittest.TestCase):
    def _make_bundle(self, tmpdir: Path):
        base = tmpdir / "orig_base.gguf"
        hier = tmpdir / "orig_hier.gguf"
        base.write_bytes(b"GGUF" + b"A" * 8192)
        hier.write_bytes(b"GGUF" + b"B" * 2048)
        manifest = {
            "format": converter.PORTABLE,
            "source": {"path": str(base), "bytes": base.stat().st_size},
            "hierarchy": {
                "weights": str(hier),
                "source_sha256": converter.digest(base),
                "weights_sha256": converter.digest(hier),
            },
        }
        out = tmpdir / "model.photon"
        bundle.pack(manifest, out)
        return out

    def test_warm_cache_skips_full_digest_and_verify_cache_forces_it(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            photon_file = self._make_bundle(tmp)
            cache = tmp / "cache"

            # First resolve extracts & writes receipt.
            cfg1 = bundle.resolve(photon_file, cache)
            folder = Path(cfg1["source"]["path"]).parent
            self.assertTrue((folder / bundle.RECEIPT_NAME).is_file())

            calls = []
            orig_digest = converter.digest

            def counting_digest(path):
                calls.append(Path(path).name)
                return orig_digest(path)

            converter.digest = counting_digest
            try:
                # Warm resolve should use receipt without calling full digest().
                cfg2 = bundle.resolve(photon_file, cache)
                self.assertEqual(cfg1["source"]["path"], cfg2["source"]["path"])
                self.assertEqual(calls, [])

                # verify_cache=True must force full SHA-256 verification.
                bundle.resolve(photon_file, cache, verify_cache=True)
                self.assertEqual(calls, ["base.gguf", "hierarchy.gguf"])
            finally:
                converter.digest = orig_digest

    def test_corrupted_cached_file_raises(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            photon_file = self._make_bundle(tmp)
            cache = tmp / "cache"
            cfg = bundle.resolve(photon_file, cache)
            cached_base = Path(cfg["source"]["path"])
            data = bytearray(cached_base.read_bytes())
            data[100] ^= 0xFF
            cached_base.write_bytes(bytes(data))
            with self.assertRaises(ValueError):
                bundle.resolve(photon_file, cache)

    def test_missing_receipt_falls_back_and_heals(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            photon_file = self._make_bundle(tmp)
            cache = tmp / "cache"
            cfg = bundle.resolve(photon_file, cache)
            receipt = Path(cfg["source"]["path"]).parent / bundle.RECEIPT_NAME
            receipt.unlink()
            bundle.resolve(photon_file, cache)
            self.assertTrue(receipt.is_file())


if __name__ == "__main__":
    unittest.main()
