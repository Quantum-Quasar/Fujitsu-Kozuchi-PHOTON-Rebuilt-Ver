"""Replay a frozen, label-free header-order measurement on the diagnostic worker."""
import argparse
import hashlib
import json
import mmap
import os
from pathlib import Path
import struct
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from bundle import resolve
from photon import chat_template


def digest(ids):
    return hashlib.sha256(struct.pack(f"<{len(ids)}i", *ids)).hexdigest()


def load_dataset_row(path: Path, row_id: str) -> dict:
    """Locate a single JSON object by `_id` via mmap without parsing the entire dataset."""
    needle = json.dumps(row_id).encode("utf-8")
    decoder = json.JSONDecoder()
    with path.open("rb") as fh:
        size = os.fstat(fh.fileno()).st_size
        if size > 0:
            with mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
                pos = mm.find(needle)
                while pos != -1:
                    start = mm.rfind(b"{", 0, pos)
                    while start != -1:
                        win = 512 * 1024
                        while True:
                            end = min(size, start + win)
                            chunk = mm[start:end].decode("utf-8", errors="ignore")
                            try:
                                obj, _ = decoder.raw_decode(chunk)
                                if isinstance(obj, dict) and obj.get("_id") == row_id:
                                    return obj
                                break
                            except json.JSONDecodeError:
                                if end >= size:
                                    break
                                win *= 2
                        # In case a nested `{` preceded the `_id`, step back to outer `{`.
                        start = mm.rfind(b"{", 0, start)
                    pos = mm.find(needle, pos + len(needle))
    return next(r for r in json.loads(path.read_text(encoding="utf-8")) if r["_id"] == row_id)


def render_template_content(template_text: str, row: dict) -> str:
    """Substitute short placeholders before `$DOC$` to avoid scanning the full document 5x."""
    content = template_text.replace("$Q$", row["question"].strip())
    for choice in "ABCD":
        content = content.replace("$C_" + choice + "$", row["choice_" + choice].strip())
    return content.replace("$DOC$", row["context"].strip())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "worker", "dataset", "template"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--bundle-cache", type=Path, default=Path(".photon/bundles"))
    parser.add_argument("--shim", type=Path, default=None, help="Optional shino-photon-mmap.so path")
    args = parser.parse_args()

    fixture = json.loads(Path(__file__).with_name("frozen-case.json").read_text())
    config = resolve(args.bundle, args.bundle_cache)

    env = os.environ.copy()
    shim = args.shim or (ROOT / "runtime/build/shino-photon-mmap.so")
    if shim.is_file():
        shim_str = str(shim.resolve())
        env["LD_PRELOAD"] = f"{shim_str}:{env['LD_PRELOAD']}" if env.get("LD_PRELOAD") else shim_str

    # Spawn worker immediately and send config so CUDA/model init overlaps with dataset/template prep.
    with subprocess.Popen([str(args.worker.resolve()), "serve-internal", "65536", "8", "cuda",
                           "--gpu-layers", "999", "--split-mode", "none", "--main-gpu", "0"],
                          encoding="utf-8", stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env) as worker:
        assert worker.stdin is not None and worker.stdout is not None
        worker.stdin.write(json.dumps(config, ensure_ascii=False) + "\n")
        worker.stdin.flush()

        row = load_dataset_row(args.dataset, fixture["id"])
        content = render_template_content(args.template.read_text(), row)
        render = chat_template(Path(config["source"]["path"]))
        prompt = render([{"role": "user", "content": content}])
        if hashlib.sha256(prompt.encode()).hexdigest() != fixture["prompt_sha"]:
            raise RuntimeError("Rendered prompt differs from the frozen fixture")

        def send(payload):
            worker.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
            worker.stdin.flush()
            reply = json.loads(worker.stdout.readline())
            if "error" in reply:
                raise RuntimeError(reply["error"])
            return reply

        ready_reply = json.loads(worker.stdout.readline())
        if "error" in ready_reply:
            raise RuntimeError(ready_reply["error"])
        if not ready_reply.get("ready"):
            raise RuntimeError("Diagnostic worker did not start")

        req = dict(prompt=prompt, budget=256, temperature=0, top_p=1, seed=42, stop_at_text_end=False)
        plan = send(dict(req, bench_plan=True))
        ids = plan["prompt_ids"]
        if digest(ids) != fixture["input_token_sha"]:
            raise RuntimeError("Tokenized prompt differs from the frozen fixture")
        restored = [token for lo, hi in fixture["ranges"] for token in ids[lo:hi]]
        if digest(restored) != fixture["restored_sha"]:
            raise RuntimeError("Restored token IDs differ from the frozen fixture")
        result = send(dict(req, bench_arc_ranges=fixture["ranges"], bench_task_spans=fixture["task_spans"],
                           bench_expected_count=len(restored), audit_restore_ids=True,
                           isotropic_mode="identity", header_order="header_first"))
        audit = result["header_audit"]
        if (result.pop("audit_restored_ids") != restored or audit["header_ids"] != fixture["header_ids"]
                or audit["prefix_sha"] != fixture["prefix_sha"] or result["tokens"] != fixture["generated_ids"]):
            raise RuntimeError("Diagnostic replay differs from the frozen header, prefix, restoration, or output")
        worker.stdin.close()
        if worker.wait() != 0:
            raise RuntimeError("Diagnostic worker did not exit cleanly")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
