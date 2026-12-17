"""Convert GGUF models and run .photon bundles with Shino Engine."""
import os
from pathlib import Path
import struct
import subprocess
import sys

DEFAULT_WORKER = (
    Path(__file__).resolve().parent
    / ".build"
    / ("photon-core.exe" if os.name == "nt" else "photon-core")
)

_GGUF_MAGIC = b"GGUF"
_GGUF_TYPE_UINT8 = 0
_GGUF_TYPE_INT8 = 1
_GGUF_TYPE_UINT16 = 2
_GGUF_TYPE_INT16 = 3
_GGUF_TYPE_UINT32 = 4
_GGUF_TYPE_INT32 = 5
_GGUF_TYPE_FLOAT32 = 6
_GGUF_TYPE_BOOL = 7
_GGUF_TYPE_STRING = 8
_GGUF_TYPE_ARRAY = 9
_GGUF_TYPE_UINT64 = 10
_GGUF_TYPE_INT64 = 11
_GGUF_TYPE_FLOAT64 = 12

_GGUF_SCALAR_FMT = {
    _GGUF_TYPE_UINT8: ("<B", 1),
    _GGUF_TYPE_INT8: ("<b", 1),
    _GGUF_TYPE_UINT16: ("<H", 2),
    _GGUF_TYPE_INT16: ("<h", 2),
    _GGUF_TYPE_UINT32: ("<I", 4),
    _GGUF_TYPE_INT32: ("<i", 4),
    _GGUF_TYPE_FLOAT32: ("<f", 4),
    _GGUF_TYPE_BOOL: ("<B", 1),
    _GGUF_TYPE_UINT64: ("<Q", 8),
    _GGUF_TYPE_INT64: ("<q", 8),
    _GGUF_TYPE_FLOAT64: ("<d", 8),
}


def _read_exact(stream, size):
    data = stream.read(size)
    if len(data) != size:
        raise ValueError("unexpected end of GGUF header")
    return data


def _read_gguf_string(stream):
    (length,) = struct.unpack("<Q", _read_exact(stream, 8))
    return _read_exact(stream, length).decode("utf-8", errors="replace")


def _skip_gguf_string(stream):
    (length,) = struct.unpack("<Q", _read_exact(stream, 8))
    stream.seek(length, os.SEEK_CUR)


def _read_gguf_value(stream, value_type, *, selected_indices=None):
    scalar = _GGUF_SCALAR_FMT.get(value_type)
    if scalar is not None:
        fmt, size = scalar
        (val,) = struct.unpack(fmt, _read_exact(stream, size))
        return bool(val) if value_type == _GGUF_TYPE_BOOL else val
    if value_type == _GGUF_TYPE_STRING:
        return _read_gguf_string(stream)
    if value_type == _GGUF_TYPE_ARRAY:
        elem_type, count = struct.unpack("<IQ", _read_exact(stream, 12))
        elem_scalar = _GGUF_SCALAR_FMT.get(elem_type)
        if selected_indices is not None:
            wanted = {i for i in selected_indices if 0 <= i < count}
            out = {}
            if not wanted:
                _skip_gguf_array_body(stream, elem_type, count)
                return out
            if elem_scalar is not None:
                fmt, size = elem_scalar
                base_pos = stream.tell()
                for idx in sorted(wanted):
                    stream.seek(base_pos + idx * size, os.SEEK_SET)
                    (val,) = struct.unpack(fmt, _read_exact(stream, size))
                    out[idx] = bool(val) if elem_type == _GGUF_TYPE_BOOL else val
                stream.seek(base_pos + count * size, os.SEEK_SET)
                return out
            max_idx = max(wanted)
            for idx in range(count):
                if idx in wanted:
                    out[idx] = _read_gguf_value(stream, elem_type)
                elif idx > max_idx:
                    # Skip remaining elements in one pass.
                    _skip_gguf_array_body(stream, elem_type, count - idx)
                    break
                else:
                    _skip_gguf_value(stream, elem_type)
            return out
        if elem_scalar is not None:
            fmt, size = elem_scalar
            raw = _read_exact(stream, size * count)
            vals = list(struct.unpack(f"<{count}{fmt[1]}", raw)) if count else []
            return [bool(v) for v in vals] if elem_type == _GGUF_TYPE_BOOL else vals
        return [_read_gguf_value(stream, elem_type) for _ in range(count)]
    raise ValueError(f"unsupported GGUF metadata value type: {value_type}")


def _skip_gguf_array_body(stream, elem_type, count):
    elem_scalar = _GGUF_SCALAR_FMT.get(elem_type)
    if elem_scalar is not None:
        _, size = elem_scalar
        stream.seek(size * count, os.SEEK_CUR)
        return
    if elem_type == _GGUF_TYPE_STRING:
        for _ in range(count):
            _skip_gguf_string(stream)
        return
    if elem_type == _GGUF_TYPE_ARRAY:
        for _ in range(count):
            _skip_gguf_value(stream, _GGUF_TYPE_ARRAY)
        return
    raise ValueError(f"unsupported GGUF metadata array element type: {elem_type}")


def _skip_gguf_value(stream, value_type):
    scalar = _GGUF_SCALAR_FMT.get(value_type)
    if scalar is not None:
        _, size = scalar
        stream.seek(size, os.SEEK_CUR)
        return
    if value_type == _GGUF_TYPE_STRING:
        _skip_gguf_string(stream)
        return
    if value_type == _GGUF_TYPE_ARRAY:
        elem_type, count = struct.unpack("<IQ", _read_exact(stream, 12))
        _skip_gguf_array_body(stream, elem_type, count)
        return
    raise ValueError(f"unsupported GGUF metadata value type: {value_type}")


def read_gguf_kv(source, keys=None, *, array_indices=None):
    """Selectively parse GGUF v2/v3 KV metadata using stdlib struct only.

    Skips non-requested keys and never reads tensor info tables.
    When ``array_indices`` maps a key to a collection of integer indices,
    only those elements of that array are decoded (returned as ``dict[int, val]``).
    """
    wanted = set(keys) if keys is not None else None
    index_map = array_indices or {}
    result = {}
    with Path(source).open("rb") as stream:
        magic = _read_exact(stream, 4)
        if magic != _GGUF_MAGIC:
            raise ValueError(f"not a GGUF file: {source}")
        (version,) = struct.unpack("<I", _read_exact(stream, 4))
        if version not in (2, 3):
            raise ValueError(f"unsupported GGUF version: {version}")
        _tensor_count, kv_count = struct.unpack("<QQ", _read_exact(stream, 16))
        for _ in range(kv_count):
            key = _read_gguf_string(stream)
            (value_type,) = struct.unpack("<I", _read_exact(stream, 4))
            if wanted is not None and key not in wanted:
                _skip_gguf_value(stream, value_type)
                continue
            result[key] = _read_gguf_value(
                stream, value_type, selected_indices=index_map.get(key)
            )
            if wanted is not None and len(result) == len(wanted):
                break
    return result


def chat_template(source):
    meta = read_gguf_kv(
        source,
        keys={
            "tokenizer.chat_template",
            "general.architecture",
            "tokenizer.ggml.bos_token_id",
            "tokenizer.ggml.eos_token_id",
        },
    )
    if "tokenizer.chat_template" not in meta:
        return None
    pattern = meta["tokenizer.chat_template"]
    if not isinstance(pattern, str):
        raise ValueError("the GGUF's default chat template must be a string")
    from datetime import datetime
    import re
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
    extra = {}
    needed_tokens = {}
    for token in ("bos", "eos"):
        key = f"tokenizer.ggml.{token}_token_id"
        if key in meta and f"{token}_token" in pattern:
            needed_tokens[token] = int(meta[key])
    if needed_tokens:
        vocab_meta = read_gguf_kv(
            source,
            keys={"tokenizer.ggml.tokens"},
            array_indices={"tokenizer.ggml.tokens": set(needed_tokens.values())},
        )
        vocab = vocab_meta.get("tokenizer.ggml.tokens")
        if isinstance(vocab, dict):
            for token, idx in needed_tokens.items():
                if idx in vocab:
                    extra[f"{token}_token"] = vocab[idx]
    architecture = meta.get("general.architecture")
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
    from uuid import uuid4

    nonce = uuid4().hex
    start, end = f"PHOTON{nonce}START", f"PHOTON{nonce}END"
    body = history[last]["content"]
    left, right = len(body) - len(body.lstrip()), len(body.rstrip())
    probe_history = list(history)
    probe_history[last] = {
        **history[last],
        "content": body[:left] + start + body[left:right] + end + body[right:],
    }
    jinja2_mod = sys.modules.get("jinja2")
    template_errors = (ValueError, TypeError)
    if jinja2_mod is not None and hasattr(jinja2_mod, "TemplateError"):
        template_errors = (jinja2_mod.TemplateError, ValueError, TypeError)
    try:
        probe = render(probe_history)
    except template_errors:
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
    import codecs
    import json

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
                        # Pipeline IPC: release C++ to generate the next token
                        # before decoding and flushing terminal output.
                        proc.stdin.write("continue\n")
                        proc.stdin.flush()
                        piece = decoder.decode(bytes(result["piece"]))
                        print(piece, end="", flush=True)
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
    import argparse
    from bundle import resolve
    from gpu import add_arguments, arguments as gpu_arguments, require_gpu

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
    config = resolve(args.bundle, args.bundle_cache, verify_cache=args.verify_cache)
    render = chat_template(Path(config["source"]["path"]))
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
    import argparse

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
        ) as error:
            print(f"shino-engine: {error}", file=sys.stderr)
            return 1
        except Exception as error:
            jinja2_mod = sys.modules.get("jinja2")
            if jinja2_mod is not None and isinstance(error, jinja2_mod.TemplateError):
                print(f"shino-engine: {error}", file=sys.stderr)
                return 1
            raise
    import argparse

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
    parser.add_argument(
        "--calibration-backend", choices=("auto", "torch", "native"), default="auto"
    )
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
                Path.home()
                / "ShinoEngine/artifacts/inkling-nipek-photon/hiergen-completion-pilot"
            )
            if local_weights.is_dir():
                command += ["--sidecar-dir", str(local_weights)]
        return subprocess.run(command, check=False).returncode
    except (OSError, ValueError, KeyError, RuntimeError, EOFError, KeyboardInterrupt) as error:
        print(f"shino-engine: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
