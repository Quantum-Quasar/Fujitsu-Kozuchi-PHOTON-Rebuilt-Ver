"""Shared input and sidecar I/O for PHOTON calibrators."""
import json
import os
from pathlib import Path
import subprocess
import tempfile

from gguf import GGUFWriter
import numpy as np


class TorchBackendUnavailable(ValueError):
    """The installed Transformers backend cannot load the frozen GGUF."""


def examples(file):
    rows = []
    for line in file.read_text(encoding="utf-8").splitlines():
        example = json.loads(line)
        if not all(isinstance(example[k], str) and example[k] for k in ("prompt", "response")):
            raise ValueError(f"{file} requires nonempty prompt and response strings")
        rows.append({key: example[key] for key in ("prompt", "response")})
    if not rows:
        raise ValueError(f"{file} contains no examples")
    return rows


class TokenizerSession:
    """Persistent `tokenize-portable` worker that avoids reloading GGUF vocab per batch."""

    def __init__(self, worker, source):
        self.worker = Path(worker).resolve()
        self.source = str(source)
        self._proc = None

    def __enter__(self):
        self._proc = subprocess.Popen(
            [str(self.worker), "tokenize-portable", self.source],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            encoding="utf-8",
            bufsize=1,
            env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
        )
        return self

    def encode(self, rows):
        if self._proc is None:
            raise RuntimeError("TokenizerSession must be used as a context manager")
        if not rows:
            return []
        payload = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        try:
            self._proc.stdin.write(payload)
            self._proc.stdin.flush()
        except BrokenPipeError:
            pass
        encoded = []
        for _ in rows:
            line = self._proc.stdout.readline()
            if not line:
                err = self._proc.stderr.read().strip().splitlines()
                raise ValueError(err[-1] if err else "tokenizer returned an incomplete calibration batch")
            encoded.append(json.loads(line))
        return encoded

    def __exit__(self, exc_type, exc, tb):
        if self._proc is not None:
            try:
                if self._proc.stdin and not self._proc.stdin.closed:
                    self._proc.stdin.close()
                self._proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
                    self._proc.wait()
            finally:
                self._proc = None


def encode_examples(worker, source, rows):
    raw = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    call = subprocess.run([str(worker.resolve()), "tokenize-portable", str(source)],
                          input=raw, encoding="utf-8", capture_output=True, timeout=240,
                          env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
    if call.returncode:
        raise ValueError(call.stderr.strip().splitlines()[-1])
    encoded = [json.loads(line) for line in call.stdout.splitlines()]
    if len(encoded) != len(rows):
        raise ValueError("tokenizer returned an incomplete calibration batch")
    return encoded


def _validate_encoded(encoded, maximum, chunk):
    if any(
            not chunk <= row["prompt_tokens"] < len(row["ids"]) <= maximum for row in encoded):
        raise ValueError("every calibration prompt must reach its first chunk and fit the token budget")
    return encoded


def tokenize(worker, source, rows, maximum, chunk):
    return _validate_encoded(encode_examples(worker, source, rows), maximum, chunk)


def tokenize_pair(worker, source, train_rows, eval_rows, maximum, chunk):
    """Tokenize train and validation splits in a single worker invocation."""
    combined = encode_examples(worker, source, list(train_rows) + list(eval_rows))
    split = len(train_rows)
    return (
        _validate_encoded(combined[:split], maximum, chunk),
        _validate_encoded(combined[split:], maximum, chunk),
    )


def write_sidecar(path, source, config, audit, tensors):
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
