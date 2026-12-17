"""Convert GGUF models and run .photon bundles with Shino Engine."""
import argparse
import codecs
from datetime import datetime
import json
from pathlib import Path
from uuid import uuid4
import re
import subprocess
import sys

from bundle import PhotonBundle, read_gguf_kv_subset, resolve
from gpu import add_arguments, arguments as gpu_arguments, require_gpu
from photon_common import DEFAULT_WORKER


def _jinja_error_types():
    jinja2_mod = sys.modules.get("jinja2")
    if jinja2_mod is not None and hasattr(jinja2_mod, "TemplateError"):
        return (jinja2_mod.TemplateError,)
    return ()


def _read_template_kv(stream):
    base_keys = {
        "tokenizer.chat_template",
        "general.architecture",
        "tokenizer.ggml.bos_token_id",
        "tokenizer.ggml.eos_token_id",
    }
    kv = read_gguf_kv_subset(stream, base_keys)
    pattern = kv.get("tokenizer.chat_template")
    if pattern is None:
        return None, None, {}
    if not isinstance(pattern, str):
        raise ValueError("the GGUF's default chat template must be a string")

    wanted_ids = {}
    for token in ("bos", "eos"):
        tid = kv.get(f"tokenizer.ggml.{token}_token_id")
        if tid is not None and f"{token}_token" in pattern:
            wanted_ids[f"{token}_token"] = int(tid)

    extra = {}
    if wanted_ids:
        tok_kv = read_gguf_kv_subset(
            stream,
            {"tokenizer.ggml.tokens"},
            array_indices={"tokenizer.ggml.tokens": set(wanted_ids.values())},
        )
        vocab = tok_kv.get("tokenizer.ggml.tokens")
        if isinstance(vocab, dict):
            for name, tid in wanted_ids.items():
                if tid in vocab:
                    extra[name] = vocab[tid]

    return pattern, kv.get("general.architecture"), extra


def chat_template(source):
    """Build a sandboxed chat template renderer directly from a .photon bundle,
    a .gguf file, or a seekable GGUF binary stream without importing gguf."""
    if hasattr(source, "read") and hasattr(source, "seek"):
        pattern, architecture, extra = _read_template_kv(source)
    else:
        path = Path(source)
        if path.suffix.lower() == ".photon":
            with PhotonBundle(path) as bundle_reader:
                with bundle_reader.open_entry("base.gguf") as stream:
                    pattern, architecture, extra = _read_template_kv(stream)
        else:
            with path.open("rb") as stream:
                pattern, architecture, extra = _read_template_kv(stream)

    if pattern is None:
        return None

    from jinja2.sandbox import ImmutableSandboxedEnvironment

    environment = ImmutableSandboxedEnvironment()

    def raise_exception(message):
        raise ValueError(message)

    environment.globals.update(
        raise_exception=raise_exception,
        strftime_now=lambda fmt: datetime.now().strftime(fmt),
    )
    pattern = re.sub(r"\{%-?\s*(?:end)?generation\s*-?%\}", "", pattern)
    template = environment.from_string(pattern)
    if architecture == "inkling2_loop":
        extra["reasoning_effort"] = "none"

    def render(history):
        text = template.render(
            messages=history,
            tools=[],
            documents=[],
            add_generation_prompt=True,
            enable_thinking=False,
            **extra,
        )
        if architecture == "inkling2_loop" and text.endswith("<|end_message|>"):
            text += "<|message_model|><|content_text|>"
        return text

    render.preserve_inkling = architecture == "inkling2_loop"
    return render


def render_request(render, history, *, header_first=False):
    if render is None:
        return {"messages": history}
    text = render(history)
    request = {"prompt": text}
    inkling = getattr(render, "preserve_inkling", False)
    if inkling and not header_first:
        return request
    # Use the GGUF's actual rendering, not an architecture-name whitelist.
    # Do not send a modified prompt, and fall back if the template changes it.
    last = next(
        (i for i in range(len(history) - 1, -1, -1) if history[i]["role"] == "user"),
        None,
    )
    if last is None:
        return request
    content = history[last]["content"].strip()
    if not content:
        return request
    nonce = uuid4().hex
    start, end = f"PHOTON{nonce}START", f"PHOTON{nonce}END"
    body = history[last]["content"]
    left, right = len(body) - len(body.lstrip()), len(body.rstrip())
    probe_history = list(history)
    probe_history[last] = {
        **history[last],
        "content": body[:left] + start + body[left:right] + end + body[right:],
    }
    try:
        probe = render(probe_history)
    except (ValueError, TypeError, *_jinja_error_types()):
        return request
    if probe.count(start) != 1 or probe.count(end) != 1:
        return request
    before, marked = probe.split(start)
    middle, after = marked.split(end) if end in marked else ("", "")
    if not middle or before + middle + after != text:
        return request
    bounds_key = "header_user_bytes" if inkling else "rendered_user_bytes"
    request[bounds_key] = [
        len(before.encode("utf-8")),
        len((before + middle).encode("utf-8")),
    ]
    return request


def chat(
    worker,
    config,
    context,
    device,
    threads,
    max_tokens,
    prompt,
    render,
    gpu_options,
    *,
    header_first=False,
    compact_kv=False,
    fast_prefill=False,
):
    command = [
        str(worker.resolve()),
        "serve-internal",
        str(context),
        str(threads),
        device,
        *gpu_options,
    ]
    with subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        encoding="utf-8",
        bufsize=1,
    ) as proc:
        try:
            proc.stdin.write(json.dumps(config, ensure_ascii=False) + "\n")
            proc.stdin.flush()
            first = proc.stdout.readline()
            ready = json.loads(first) if first else {}
            if not ready.get("ready"):
                raise RuntimeError("Shino Engine worker failed during startup")
            if header_first and not ready.get("header_first"):
                raise RuntimeError(
                    "--header-first requires an α1.4-compatible worker and a bundle with a learned converter"
                )
            if compact_kv and not ready.get("compact_kv"):
                raise RuntimeError(
                    "--compact-kv requires a bundle with learned HierGen weights and a compatible worker"
                )
            if fast_prefill and not ready.get("fast_prefill"):
                raise RuntimeError(
                    "--fast-prefill requires a bundle with learned HierGen weights and a compatible worker"
                )
            history = []
            while True:
                if prompt is None:
                    try:
                        text = input("You> ").strip()
                    except EOFError:
                        break
                    if text in ("/exit", "/quit"):
                        break
                    if text == "/clear":
                        history.clear()
                        continue
                    if not text:
                        continue
                else:
                    text = prompt
                history.append({"role": "user", "content": text})
                document = render_request(render, history, header_first=header_first)
                request = {
                    **document,
                    "budget": max_tokens,
                    "stream": True,
                    "temperature": 0,
                    "top_p": 1,
                    "seed": 42,
                }
                if header_first:
                    request["header_first"] = True
                if compact_kv:
                    request["compact_kv"] = True
                if fast_prefill:
                    request["fast_prefill"] = True
                proc.stdin.write(json.dumps(request, ensure_ascii=False) + "\n")
                proc.stdin.flush()
                decoder = codecs.getincrementaldecoder("utf-8")("replace")
                print("Shino Engine> ", end="", flush=True)
                for line in proc.stdout:
                    result = json.loads(line)
                    if "piece" in result:
                        piece = decoder.decode(bytes(result["piece"]))
                        print(piece, end="", flush=True)
                        proc.stdin.write("continue\n")
                        proc.stdin.flush()
                    elif "error" in result:
                        raise RuntimeError(result["error"])
                    elif "tokens" in result:
                        print(decoder.decode(b"", final=True))
                        history.append({"role": "assistant", "content": result["text"]})
                        break
                else:
                    raise RuntimeError("Shino Engine worker exited during generation")
                if prompt is not None:
                    break
        finally:
            proc.stdin.close()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.terminate()
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def chat_command(argv):
    parser = argparse.ArgumentParser(
        prog=f"{Path(sys.argv[0]).name} chat",
        description="Start a Shino Engine session with a .photon model.",
    )
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--worker", type=Path, default=DEFAULT_WORKER)
    parser.add_argument("--device", choices=("cpu", "cuda", "gpu"), default="cpu")
    add_arguments(parser)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--context", type=int, default=65536)
    parser.add_argument("--prompt")
    parser.add_argument(
        "--header-first",
        action="store_true",
        help="Prefill eligible chat role tokens before the learned HierGen prefix",
    )
    parser.add_argument(
        "--compact-kv",
        action="store_true",
        help="Use Q8_0 K/V cache on the learned HierGen path",
    )
    parser.add_argument(
        "--fast-prefill",
        action="store_true",
        help="Opt in to grouped final-token prefill (can change generated tokens)",
    )
    parser.add_argument("--bundle-cache", type=Path, default=Path(".photon/bundles"))
    parser.add_argument(
        "--verify-cache",
        action="store_true",
        help="Recompute full SHA-256 digests of cached payloads on startup",
    )
    args = parser.parse_args(argv)
    require_gpu(parser, args)
    render = chat_template(args.bundle)
    config = resolve(args.bundle, args.bundle_cache, verify_cache=args.verify_cache)
    chat(
        args.worker,
        config,
        args.context,
        args.device,
        args.threads,
        args.max_tokens,
        args.prompt,
        render,
        gpu_arguments(args),
        header_first=args.header_first,
        compact_kv=args.compact_kv,
        fast_prefill=args.fast_prefill,
    )
    return 0


def devices_command(argv):
    parser = argparse.ArgumentParser(
        prog=f"{Path(sys.argv[0]).name} devices",
        description="List the inference devices visible to Shino Engine.",
    )
    parser.add_argument("--worker", type=Path, default=DEFAULT_WORKER)
    args = parser.parse_args(argv)
    return subprocess.run([str(args.worker.resolve()), "devices"], check=False).returncode


def main():
    if sys.argv[1:2] == ["devices"]:
        try:
            return devices_command(sys.argv[2:])
        except (OSError, ValueError, TypeError, RuntimeError, KeyboardInterrupt) as error:
            print(f"shino-engine: {error}", file=sys.stderr)
            return 1
    if sys.argv[1:2] == ["chat"]:
        try:
            return chat_command(sys.argv[2:])
        except (
            OSError,
            ValueError,
            TypeError,
            KeyError,
            RuntimeError,
            EOFError,
            KeyboardInterrupt,
            *_jinja_error_types(),
        ) as error:
            print(f"shino-engine: {error}", file=sys.stderr)
            return 1
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Subcommands: 'chat MODEL [--device cpu|cuda|gpu]' to run a model, "
        "'devices' to list inference devices",
    )
    parser.add_argument("gguf", nargs="?", type=Path)
    parser.add_argument("--worker", type=Path, default=DEFAULT_WORKER)
    parser.add_argument("--output-dir", type=Path, default=Path(".photon"))
    parser.add_argument("--sidecar", type=Path)
    parser.add_argument("--calibration-device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--calibration-backend", choices=("auto", "torch", "native"), default="auto")
    parser.add_argument("-o", "--output", type=Path, help="Path for the resulting .photon file")
    args = parser.parse_args()
    try:
        entry = args.gguf or Path(input("GGUF> ").strip())
        source = entry.expanduser().resolve()
        if not source.is_file():
            raise ValueError(f"GGUF file not found: {source}")
        if not args.worker.is_file():
            raise ValueError("build the worker with python3 build.py first")
        output = args.output or args.output_dir / (source.stem + ".photon")
        if output.suffix.lower() != ".photon":
            raise ValueError("output path must end in .photon")
        output.parent.mkdir(parents=True, exist_ok=True)
        converter = Path(__file__).with_name("converter.py")
        command = [
            sys.executable,
            "-X",
            "utf8",
            str(converter),
            "--worker",
            str(args.worker),
            "convert",
            str(source),
            str(output),
            "--calibration-device",
            args.calibration_device,
            "--calibration-backend",
            args.calibration_backend,
        ]
        if args.sidecar:
            command += ["--sidecar", str(args.sidecar)]
        else:
            command += ["--sidecar-dir", str(source.parent)]
            local_weights = (
                Path.home() / "ShinoEngine/artifacts/inkling-nipek-photon/hiergen-completion-pilot"
            )
            if local_weights.is_dir():
                command += ["--sidecar-dir", str(local_weights)]
        return subprocess.run(command, check=False).returncode
    except (OSError, ValueError, KeyError, RuntimeError, EOFError, KeyboardInterrupt) as error:
        print(f"shino-engine: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
