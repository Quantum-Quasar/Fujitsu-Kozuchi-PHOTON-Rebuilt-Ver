"""Unit tests for pipelined bundle.py copy/receipt and replay.py mmap row lookup."""
from __future__ import annotations

import hashlib
import importlib.util
import io
import json
from pathlib import Path

import bundle


def test_copy_verified_with_sample_matches_sampled_fingerprint(tmp_path: Path):
    # Test both small (< COPY_CHUNK_BYTES) and multi-chunk (> COPY_CHUNK_BYTES) payloads.
    for size in (128 * 1024, 5 * 1024 * 1024 + 137):
        raw = bytes(((i * 31) & 0xFF) for i in range(4096)) * (size // 4096 + 1)
        payload = raw[:size]
        expected_sha = hashlib.sha256(payload).hexdigest()

        src_path = tmp_path / f"src_{size}.bin"
        dst_path = tmp_path / f"dst_{size}.bin"
        src_path.write_bytes(payload)

        with src_path.open("rb") as src, dst_path.open("wb") as dst:
            inline_sample = bundle.copy_verified_with_sample(src, dst, size, expected_sha)

        assert dst_path.read_bytes() == payload
        assert inline_sample == bundle.sampled_fingerprint(dst_path, size)


def test_replay_mmap_row_lookup_and_template(tmp_path: Path):
    replay_path = Path(__file__).resolve().parents[1] / "research/header-first-replay/replay.py"
    spec = importlib.util.spec_from_file_location("replay_mod", replay_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    # Avoid importing gguf via photon when only testing helpers
    import sys, types
    fake_photon = types.ModuleType("photon")
    fake_photon.chat_template = lambda p: None
    old_photon = sys.modules.get("photon")
    sys.modules["photon"] = fake_photon
    try:
        spec.loader.exec_module(mod)
    finally:
        if old_photon is None:
            sys.modules.pop("photon", None)
        else:
            sys.modules["photon"] = old_photon

    rows = [
        {"_id": f"row-{i}", "context": f"Doc {i} " + ("x" * 2000), "question": f"Q{i}",
         "choice_A": "A", "choice_B": "B", "choice_C": "C", "choice_D": "D"}
        for i in range(25)
    ]
    ds = tmp_path / "dataset.json"
    ds.write_text(json.dumps(rows), encoding="utf-8")
    found = mod.load_dataset_row(ds, "row-19")
    assert found["_id"] == "row-19"
    assert found["question"] == "Q19"

    tpl = "Question: $Q$\nA:$C_A$ B:$C_B$ C:$C_C$ D:$C_D$\nDoc: $DOC$"
    rendered = mod.render_template_content(tpl, found)
    assert rendered.startswith("Question: Q19\nA:A B:B C:C D:D\nDoc: Doc 19 ")
