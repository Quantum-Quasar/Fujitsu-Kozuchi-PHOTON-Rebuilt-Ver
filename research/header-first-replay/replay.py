"""Replay a frozen, label-free header-order measurement on the diagnostic worker."""
import argparse
import hashlib
import json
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "worker", "dataset", "template"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--bundle-cache", type=Path, default=Path(".photon/bundles"))
    args = parser.parse_args()
    fixture = json.loads(Path(__file__).with_name("frozen-case.json").read_text())
    row = next(r for r in json.loads(args.dataset.read_text()) if r["_id"] == fixture["id"])
    content = args.template.read_text().replace("$DOC$", row["context"].strip()).replace("$Q$", row["question"].strip())
    for choice in "ABCD":
        content = content.replace("$C_" + choice + "$", row["choice_" + choice].strip())
    config = resolve(args.bundle, args.bundle_cache)
    render = chat_template(Path(config["source"]["path"]))
    prompt = render([{"role": "user", "content": content}])
    if hashlib.sha256(prompt.encode()).hexdigest() != fixture["prompt_sha"]:
        raise RuntimeError("Rendered prompt differs from the frozen fixture")
    req = dict(prompt=prompt, budget=256, temperature=0, top_p=1, seed=42, stop_at_text_end=False)
    with subprocess.Popen([str(args.worker.resolve()), "serve-internal", "65536", "8", "cuda",
                           "--gpu-layers", "999", "--split-mode", "none", "--main-gpu", "0"],
                          encoding="utf-8", stdin=subprocess.PIPE, stdout=subprocess.PIPE) as worker:
        def send(payload):
            worker.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
            worker.stdin.flush()
            reply = json.loads(worker.stdout.readline())
            if "error" in reply:
                raise RuntimeError(reply["error"])
            return reply

        if not send(config).get("ready"):
            raise RuntimeError("Diagnostic worker did not start")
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
