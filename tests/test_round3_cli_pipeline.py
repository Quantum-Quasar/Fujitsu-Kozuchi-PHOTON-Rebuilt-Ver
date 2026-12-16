"""CPU-only unit tests for persistent TokenizerSession and overlapped startup."""
from __future__ import annotations

import json
import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

# Stub gguf if unavailable so calibration_data can be imported on minimal CPU VMs.
if "gguf" not in sys.modules:
    import types

    stub = types.ModuleType("gguf")
    stub.GGUFWriter = object
    sys.modules["gguf"] = stub

from calibration_data import TokenizerSession, tokenize_pair


class TestTokenizerSession(unittest.TestCase):
    def _make_fake_worker(self, directory: Path) -> Path:
        script = directory / "fake_worker.py"
        script.write_text(
            "#!/usr/bin/env python3\n"
            "import json, sys\n"
            "assert sys.argv[1] == 'tokenize-portable'\n"
            "for line in sys.stdin:\n"
            "    row = json.loads(line)\n"
            "    p = len(row['prompt'].split())\n"
            "    r = len(row['response'].split())\n"
            "    print(json.dumps({'ids': list(range(p + r)), 'prompt_tokens': p}), flush=True)\n",
            encoding="utf-8",
        )
        script.chmod(script.stat().st_mode | stat.S_IEXEC)
        return script

    def test_persistent_session_handles_multiple_batches(self):
        with tempfile.TemporaryDirectory() as tmp:
            worker = self._make_fake_worker(Path(tmp))
            with TokenizerSession(worker, Path(tmp) / "model.gguf") as session:
                b1 = session.encode([{"prompt": "a b c d", "response": "ok"}])
                b2 = session.encode([
                    {"prompt": "one two three four", "response": "yes"},
                    {"prompt": "w x y z", "response": "no"},
                ])
            self.assertEqual(b1[0]["prompt_tokens"], 4)
            self.assertEqual(len(b1[0]["ids"]), 5)
            self.assertEqual(len(b2), 2)
            self.assertEqual(b2[1]["prompt_tokens"], 4)

    def test_tokenize_pair_splits_train_and_eval(self):
        with tempfile.TemporaryDirectory() as tmp:
            worker = self._make_fake_worker(Path(tmp))
            train = [{"prompt": "a b c d", "response": "1"}]
            val = [{"prompt": "e f g h i", "response": "2"}]
            tr_enc, va_enc = tokenize_pair(worker, Path(tmp) / "m.gguf", train, val, 32, 4)
            self.assertEqual(len(tr_enc), 1)
            self.assertEqual(len(va_enc), 1)
            self.assertEqual(tr_enc[0]["prompt_tokens"], 4)
            self.assertEqual(va_enc[0]["prompt_tokens"], 5)


if __name__ == "__main__":
    unittest.main()
