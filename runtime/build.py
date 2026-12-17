"""Build the Shino Engine CUDA worker and its memory-mapping helper."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import subprocess

IO_BUFFER_SIZE = 4 * 1024 * 1024


def default_jobs(jobs: int | None = None) -> int:
    """Return the parallel compiler job count (defaults to os.cpu_count())."""
    if jobs is not None:
        if jobs < 1:
            raise ValueError("jobs must be >= 1")
        return int(jobs)
    return max(1, os.cpu_count() or 1)


def compute_build_fingerprint(sources, command) -> str:
    """Compute a deterministic SHA-256 fingerprint over compiler flags and source files."""
    hasher = hashlib.sha256()
    for arg in command:
        hasher.update(str(arg).encode("utf-8"))
        hasher.update(b"\x00")
    hasher.update(b"\x01")
    for source in sorted((Path(s) for s in sources), key=lambda p: str(p)):
        hasher.update(str(source.name).encode("utf-8"))
        hasher.update(b"\x00")
        if source.is_file():
            with source.open("rb", buffering=IO_BUFFER_SIZE) as stream:
                if hasattr(hashlib, "file_digest"):
                    file_hex = hashlib.file_digest(stream, "sha256").hexdigest()
                else:  # pragma: no cover - Python < 3.11 fallback
                    file_hasher = hashlib.sha256()
                    buf = bytearray(IO_BUFFER_SIZE)
                    view = memoryview(buf)
                    while True:
                        n = stream.readinto(buf)
                        if not n:
                            break
                        file_hasher.update(view[:n])
                    file_hex = file_hasher.hexdigest()
            hasher.update(file_hex.encode("ascii"))
        else:
            hasher.update(b"MISSING")
        hasher.update(b"\x00")
    return hasher.hexdigest()


def needs_rebuild(output_path: Path, stamp_path: Path, fingerprint: str, *, force: bool = False) -> bool:
    """Return True iff the target binary must be recompiled."""
    if force:
        return True
    if not output_path.is_file() or not stamp_path.is_file():
        return True
    try:
        return stamp_path.read_text(encoding="utf-8").strip() != fingerprint
    except OSError:
        return True


def build_target(
    name: str,
    command: list[str],
    sources: list[Path],
    output_path: Path,
    stamp_path: Path,
    *,
    force: bool = False,
    runner=subprocess.run,
) -> bool:
    """Build a single target if its source/flag fingerprint changed. Returns True if compiled."""
    fingerprint = compute_build_fingerprint(sources, command)
    if not needs_rebuild(output_path, stamp_path, fingerprint, force=force):
        return False
    runner(command, check=True, shell=False)
    tmp_stamp = stamp_path.with_suffix(stamp_path.suffix + ".tmp")
    tmp_stamp.write_text(fingerprint + "\n", encoding="utf-8")
    tmp_stamp.replace(stamp_path)
    return True


def build_targets_spec(root: Path, engine: Path) -> list[dict]:
    """Construct build specifications for the runtime worker and mmap shim."""
    llama = engine / "src/llama.cpp"
    libraries = engine / "bin-unlock-parallel"
    cuda = engine / "cuda/lib"
    output = root / "build"
    src_dir = root / "src"

    worker_out = output / "shino-engine-photon"
    worker_sources = [
        src_dir / "probe.cpp",
        src_dir / "convert_unlock.cpp",
        src_dir / "hiergen_model.h",
        src_dir / "photon_retrofit.h",
    ]
    worker_cmd = [
        "g++", "-std=c++17", "-O3", "-Wall", "-Wextra",
        "-I", str(llama / "include"),
        "-I", str(llama / "ggml/include"),
        "-I", str(llama / "vendor"),
        str(src_dir / "probe.cpp"),
        "-L", str(libraries),
        f"-Wl,-rpath,{libraries}",
        f"-Wl,-rpath-link,{cuda}",
        "-lllama", "-lggml", "-lggml-base",
        "-o", str(worker_out),
    ]

    shim_out = output / "shino-photon-mmap.so"
    shim_sources = [src_dir / "photon_mmap.c"]
    shim_cmd = [
        "gcc", "-O3", "-Wall", "-Wextra", "-fPIC", "-shared",
        str(src_dir / "photon_mmap.c"),
        "-ldl",
        "-o", str(shim_out),
    ]

    return [
        {
            "name": "shino-engine-photon",
            "command": worker_cmd,
            "sources": worker_sources,
            "output_path": worker_out,
            "stamp_path": output / ".shino-engine-photon.sha256",
        },
        {
            "name": "shino-photon-mmap.so",
            "command": shim_cmd,
            "sources": shim_sources,
            "output_path": shim_out,
            "stamp_path": output / ".shino-photon-mmap.so.sha256",
        },
    ]


def build_all(root: Path, engine: Path, *, jobs: int | None = None, force: bool = False, runner=subprocess.run) -> dict[str, bool]:
    """Compile all runtime targets in parallel using incremental SHA-256 fingerprint skipping."""
    output = root / "build"
    output.mkdir(exist_ok=True)
    targets = build_targets_spec(root, engine)
    worker_count = min(len(targets), default_jobs(jobs))

    results: dict[str, bool] = {}
    if worker_count <= 1:
        for spec in targets:
            results[spec["name"]] = build_target(
                spec["name"],
                spec["command"],
                spec["sources"],
                spec["output_path"],
                spec["stamp_path"],
                force=force,
                runner=runner,
            )
        return results

    with ThreadPoolExecutor(max_workers=worker_count) as pool:
        future_map = {
            pool.submit(
                build_target,
                spec["name"],
                spec["command"],
                spec["sources"],
                spec["output_path"],
                spec["stamp_path"],
                force=force,
                runner=runner,
            ): spec["name"]
            for spec in targets
        }
        for future, name in future_map.items():
            results[name] = future.result()
    return results


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("-j", "--jobs", type=int, default=None,
                        help="Parallel compiler jobs (default: os.cpu_count())")
    parser.add_argument("--force", action="store_true",
                        help="Force recompilation even when source/flag fingerprints match")
    args = parser.parse_args()
    build_all(root, args.engine.resolve(), jobs=args.jobs, force=args.force)


if __name__ == "__main__":
    main()
