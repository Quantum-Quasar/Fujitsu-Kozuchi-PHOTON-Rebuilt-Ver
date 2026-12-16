"""Build the Shino Engine CUDA worker and its memory-mapping helper."""
import argparse
from pathlib import Path
import subprocess


def _is_stale(target: Path, sources: list[Path]) -> bool:
    if not target.is_file():
        return True
    target_mtime = target.stat().st_mtime_ns
    return any(p.is_file() and p.stat().st_mtime_ns > target_mtime for p in sources)


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--force", action="store_true", help="Force rebuild even if outputs are newer than sources")
    parser.add_argument("--portable", action="store_true", help="Omit -march=native for portable binaries")
    args = parser.parse_args()
    engine = args.engine.resolve()
    llama = engine / "src/llama.cpp"
    libraries = engine / "bin-unlock-parallel"
    cuda = engine / "cuda/lib"
    output = root / "build"
    output.mkdir(exist_ok=True)

    worker_bin = output / "shino-engine-photon"
    shim_so = output / "shino-photon-mmap.so"
    worker_sources = [
        root / "src/probe.cpp",
        root / "src/convert_unlock.cpp",
        root / "src/hiergen_model.h",
        root / "src/photon_retrofit.h",
        llama / "include/llama.h",
    ]
    opt_flags = ["-O3", "-fno-math-errno", "-fno-trapping-math"]
    if not args.portable:
        opt_flags.append("-march=native")

    procs: list[subprocess.Popen] = []
    if args.force or _is_stale(worker_bin, worker_sources):
        procs.append(subprocess.Popen([
            "g++", "-std=c++17", *opt_flags, "-I", str(llama / "include"),
            "-I", str(llama / "ggml/include"), "-I", str(llama / "vendor"),
            str(root / "src/probe.cpp"), "-L", str(libraries),
            f"-Wl,-rpath,{libraries}:{cuda}", f"-Wl,-rpath-link,{cuda}",
            "-lllama", "-lggml", "-lggml-base", "-o", str(worker_bin),
        ]))
    if args.force or _is_stale(shim_so, [root / "src/photon_mmap.c"]):
        procs.append(subprocess.Popen([
            "gcc", "-O3", "-fPIC", "-shared", str(root / "src/photon_mmap.c"),
            "-ldl", "-o", str(shim_so),
        ]))
    for proc in procs:
        if proc.wait() != 0:
            raise subprocess.CalledProcessError(proc.returncode, proc.args)


if __name__ == "__main__":
    main()
