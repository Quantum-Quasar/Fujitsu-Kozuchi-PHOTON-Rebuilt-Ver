"""Build the Shino Engine worker with SIMD/FMA/LTO/PGO flags and incremental content-hash stamps."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
DEFAULT_PGO_DIR = ROOT / ".build" / "pgo-profiles"
BYTES_PER_COMPILE_JOB = 1_500_000_000  # 1.5 GB per parallel C++ LTO job

FP_FAST_FLAGS = (
    "-ffp-contract=fast",
    "-fno-math-errno",
    "-fno-trapping-math",
    "-fno-signed-zeros",
    "-fassociative-math",
)


def detect_memory_bytes():
    """Return total system RAM in bytes if detectable, else None."""
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        try:
            for line in meminfo.read_text(encoding="utf-8").splitlines():
                if line.startswith("MemTotal:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return int(parts[1]) * 1024
        except (OSError, ValueError):
            pass
    if hasattr(os, "sysconf"):
        try:
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            if pages > 0 and page_size > 0:
                return int(pages) * int(page_size)
        except (OSError, ValueError):
            pass
    return None


def compute_parallel_jobs(
    requested=None,
    *,
    cpu_count=None,
    mem_bytes=None,
    bytes_per_job=BYTES_PER_COMPILE_JOB,
):
    """Return a RAM-bounded parallel build job count (>= 1)."""
    if requested is not None:
        if int(requested) < 1:
            raise ValueError("--jobs must be >= 1")
        return int(requested)
    cpus = max(1, int(cpu_count if cpu_count is not None else (os.cpu_count() or 1)))
    if mem_bytes is None:
        mem_bytes = detect_memory_bytes()
    if mem_bytes is None or bytes_per_job <= 0:
        return cpus
    ram_limit = max(1, int(mem_bytes) // int(bytes_per_job))
    return max(1, min(cpus, ram_limit))


def detect_build_tools(which=shutil.which):
    """Detect optional compiler cache, Ninja generator, and lld linker."""
    launcher = None
    for candidate in ("sccache", "ccache"):
        found = which(candidate)
        if found:
            launcher = found
            break
    ninja = which("ninja")
    lld = which("ld.lld") or which("lld")
    return {
        "launcher": launcher,
        "ninja": ninja,
        "lld": lld,
    }


def linux_compile_flags(
    *,
    portable=False,
    pgo_generate=False,
    pgo_use=None,
    lto=True,
    lld=False,
    pgo_dir=DEFAULT_PGO_DIR,
):
    """Construct GCC/Clang compile and link flags for Linux native worker builds."""
    if pgo_generate and pgo_use is not None:
        raise ValueError("--pgo-generate and --pgo-use are mutually exclusive")
    compile_flags = ["-std=c++17", "-O3"]
    link_flags = []
    if not portable:
        compile_flags.append("-march=native")
    compile_flags.extend(FP_FAST_FLAGS)
    if lto:
        compile_flags.append("-flto=auto")
        link_flags.append("-flto=auto")
    if lld:
        link_flags.append("-fuse-ld=lld")
    if pgo_generate:
        flag = f"-fprofile-generate={Path(pgo_dir)}"
        compile_flags.append(flag)
        link_flags.append(flag)
    elif pgo_use is not None:
        compile_flags.extend([f"-fprofile-use={Path(pgo_use)}", "-fprofile-correction"])
        link_flags.append(f"-fprofile-use={Path(pgo_use)}")
    return compile_flags, link_flags


def build_linux_command(
    *,
    headers,
    library,
    binary,
    cuda=None,
    portable=False,
    pgo_generate=False,
    pgo_use=None,
    lto=True,
    tools=None,
    root=ROOT,
    pgo_dir=DEFAULT_PGO_DIR,
):
    """Assemble the complete Linux g++ compilation command."""
    tools = tools if tools is not None else detect_build_tools()
    compile_flags, link_flags = linux_compile_flags(
        portable=portable,
        pgo_generate=pgo_generate,
        pgo_use=pgo_use,
        lto=lto,
        lld=bool(tools.get("lld")),
        pgo_dir=pgo_dir,
    )
    search_paths = [library]
    cuda_runtime = []
    if cuda is not None and all(
        (cuda / f"lib{name}.so").exists() for name in ("cudart", "cublas", "cublasLt")
    ):
        search_paths.append(cuda)
        cuda_runtime = [
            "-Wl,--no-as-needed",
            "-L",
            str(cuda),
            "-lcudart",
            "-lcublas",
            "-lcublasLt",
            "-Wl,--as-needed",
        ]
    search_path = ":".join(map(str, search_paths))
    prefix = [tools["launcher"]] if tools.get("launcher") else []
    return [
        *prefix,
        "g++",
        *compile_flags,
        "-I",
        str(headers / "include"),
        "-I",
        str(headers / "ggml/include"),
        "-I",
        str(headers / "vendor"),
        str(root / "src/convert_unlock.cpp"),
        "-L",
        str(library),
        "-Wl,--disable-new-dtags",
        f"-Wl,-rpath,{search_path}",
        f"-Wl,-rpath-link,{search_path}",
        *link_flags,
        "-lllama",
        "-lggml",
        "-lggml-base",
        *cuda_runtime,
        "-o",
        str(binary),
    ]


def build_cmake_commands(
    *,
    root,
    build_dir,
    headers,
    binary_parent,
    worker_name,
    platform_options,
    portable=False,
    lto=True,
    jobs=1,
    tools=None,
    use_ninja=True,
):
    """Assemble CMake configure and build commands with optional Ninja, ccache/sccache, and LTO."""
    tools = tools if tools is not None else detect_build_tools()
    configure = ["cmake", "-S", str(root), "-B", str(build_dir)]
    if use_ninja and tools.get("ninja"):
        configure.extend(["-G", "Ninja"])
    configure.extend(platform_options)
    configure.extend(
        [
            "-DCMAKE_BUILD_TYPE=Release",
            "-DBUILD_SHARED_LIBS=OFF",
            f"-DSHINO_NATIVE={'OFF' if portable else 'ON'}",
            f"-DSHINO_LTO={'ON' if lto else 'OFF'}",
            f"-DCMAKE_INTERPROCEDURAL_OPTIMIZATION={'ON' if lto else 'OFF'}",
            f"-DSHINO_LLAMA_SOURCE={headers}",
            f"-DSHINO_WORKER_DIR={binary_parent}",
            f"-DSHINO_WORKER_NAME={worker_name}",
        ]
    )
    if tools.get("launcher"):
        configure.extend(
            [
                f"-DCMAKE_C_COMPILER_LAUNCHER={tools['launcher']}",
                f"-DCMAKE_CXX_COMPILER_LAUNCHER={tools['launcher']}",
            ]
        )
    build = [
        "cmake",
        "--build",
        str(build_dir),
        "--config",
        "Release",
        "--target",
        "photon-core",
        "--parallel",
        str(jobs),
    ]
    return configure, build


def stamp_path_for(binary):
    """Return the content-hash stamp path (e.g. .build/.photon-core.stamp)."""
    binary = Path(binary)
    return binary.parent / f".{binary.name}.stamp"


def collect_build_sources(root=ROOT):
    """Collect local source and build-definition files that affect the compiled worker."""
    root = Path(root)
    files = []
    src_dir = root / "src"
    if src_dir.is_dir():
        for path in sorted(src_dir.rglob("*")):
            if path.is_file() and path.suffix.lower() in (".c", ".cc", ".cpp", ".h", ".hpp", ".inc"):
                files.append(path)
    for extra in (root / "CMakeLists.txt", root / "build.py"):
        if extra.is_file():
            files.append(extra)
    return files


def compute_build_stamp(sources, command, *, extra=None):
    """Compute a deterministic SHA-256 stamp over source file contents and build command/flags."""
    h = hashlib.sha256()
    meta = {"command": list(command), "extra": extra or {}}
    h.update(json.dumps(meta, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    h.update(b"\0")
    for path in sorted(Path(p) for p in sources):
        h.update(str(path.name).encode("utf-8"))
        h.update(b"\0")
        if path.is_file():
            with path.open("rb") as stream:
                h.update(hashlib.file_digest(stream, "sha256").digest())
        else:
            h.update(b"MISSING")
        h.update(b"\0")
    return h.hexdigest()


def is_build_up_to_date(binary, stamp_path, expected_stamp):
    binary = Path(binary)
    stamp_path = Path(stamp_path)
    if not binary.is_file() or not stamp_path.is_file():
        return False
    try:
        return stamp_path.read_text(encoding="utf-8").strip() == expected_stamp
    except OSError:
        return False


def write_build_stamp(stamp_path, stamp):
    stamp_path = Path(stamp_path)
    stamp_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=stamp_path.parent,
            prefix=stamp_path.name + ".",
            suffix=".tmp",
            delete=False,
        ) as tmp:
            tmp_path = tmp.name
            tmp.write(stamp + "\n")
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp_path, stamp_path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    layout = parser.add_mutually_exclusive_group()
    layout.add_argument("--llama-source", type=Path, help="llama.cpp checkout directory")
    layout.add_argument("--engine", type=Path, help="ShinoEngine directory")
    parser.add_argument("--llama-lib", type=Path, help="Directory containing the llama.cpp shared libraries")
    parser.add_argument("--cuda-lib", type=Path, help="Optional CUDA library directory")
    gpu = parser.add_mutually_exclusive_group()
    gpu.add_argument("--vulkan", action="store_true", help="Windows: build the worker with llama.cpp's Vulkan backend")
    gpu.add_argument("--cuda", action="store_true", help="Windows: build the worker with llama.cpp's CUDA backend (CUDA Toolkit required)")
    gpu.add_argument("--metal", action="store_true", help="Apple Silicon: build with llama.cpp Metal offload")
    parser.add_argument("--portable", action="store_true", help="Disable -march=native / SHINO_NATIVE for portable binaries")
    pgo = parser.add_mutually_exclusive_group()
    pgo.add_argument("--pgo-generate", action="store_true", help="Instrument the worker binary for PGO profile collection")
    pgo.add_argument(
        "--pgo-use",
        nargs="?",
        const=DEFAULT_PGO_DIR,
        type=Path,
        default=None,
        help="Optimize the worker binary using collected PGO profile data (optional directory)",
    )
    parser.add_argument("--no-lto", action="store_true", help="Disable Link-Time Optimization")
    parser.add_argument("-j", "--jobs", type=int, default=None, help="Parallel build jobs (default: RAM-bounded CPU count)")
    parser.add_argument("--force", action="store_true", help="Force rebuild even when content-hash stamp matches")
    native_name = "photon-core.exe" if os.name == "nt" else "photon-core"
    parser.add_argument("--output", type=Path, default=ROOT / ".build" / native_name)
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.metal and (sys.platform != "darwin" or platform.machine().lower() != "arm64"):
        parser.error("--metal requires Apple Silicon macOS")
    if args.vulkan and os.name != "nt":
        parser.error("--vulkan is for the Windows build; elsewhere build llama.cpp with GGML_VULKAN=ON")
    if args.cuda and os.name != "nt":
        parser.error("--cuda is for the Windows build; on Linux follow CUDA.md and pass --cuda-lib")
    if args.jobs is not None and args.jobs < 1:
        parser.error("--jobs must be >= 1")

    if args.llama_source is not None:
        headers = args.llama_source.resolve()
        library = args.llama_lib or headers / "build/bin"
        cuda = args.cuda_lib
    else:
        engine = (args.engine or Path.home() / "ShinoEngine").resolve()
        headers = engine / "src/llama.cpp"
        library = args.llama_lib or engine / "bin-unlock-parallel"
        cuda = args.cuda_lib or engine / "cuda/lib"

    library = library.resolve()
    cuda = cuda.resolve() if cuda is not None else None
    binary = args.output.resolve()
    binary.parent.mkdir(parents=True, exist_ok=True)
    tools = detect_build_tools()
    jobs = compute_parallel_jobs(args.jobs)
    lto = not args.no_lto
    sources = collect_build_sources(ROOT)
    stamp_path = stamp_path_for(binary)

    if os.name == "nt" or sys.platform == "darwin":
        if args.llama_lib is not None or args.cuda_lib is not None:
            parser.error("the Windows and macOS builds use the llama.cpp source via CMake")
        if os.name == "nt":
            if binary.suffix.lower() != ".exe":
                parser.error("Windows output must be an .exe file")
            arm64 = platform.machine().upper() in ("ARM64", "AARCH64")
            build_dir = ROOT / ".build" / ("vk" if args.vulkan else "cuda" if args.cuda else "windows")
            if args.vulkan and len(str(build_dir)) > 80:
                parser.error(f"move the checkout to a shorter path: {build_dir} is too long for the Vulkan build")
            platform_options = [
                "-A",
                "ARM64" if arm64 else "x64",
                f"-DGGML_VULKAN={'ON' if args.vulkan else 'OFF'}",
                f"-DGGML_CUDA={'ON' if args.cuda else 'OFF'}",
                f"-DGGML_NATIVE={'ON' if (arm64 and not args.portable) else 'OFF'}",
            ]
            worker_name = binary.stem
            use_ninja = False
        else:
            build_dir = ROOT / ".build" / ("macos-metal" if args.metal else "macos")
            platform_options = [
                f"-DGGML_METAL={'ON' if args.metal else 'OFF'}",
                "-DGGML_BLAS=OFF",
                "-DGGML_CUDA=OFF",
            ]
            worker_name = binary.name
            use_ninja = True

        configure_cmd, build_cmd = build_cmake_commands(
            root=ROOT,
            build_dir=build_dir,
            headers=headers,
            binary_parent=binary.parent,
            worker_name=worker_name,
            platform_options=platform_options,
            portable=args.portable,
            lto=lto,
            jobs=jobs,
            tools=tools,
            use_ninja=use_ninja,
        )
        stamp = compute_build_stamp(sources, [*configure_cmd, "--", *build_cmd])
        if not args.force and is_build_up_to_date(binary, stamp_path, stamp):
            print(f"build.py: up to date ({binary})")
            return 0
        subprocess.run(configure_cmd, check=True)
        subprocess.run(build_cmd, check=True)
        write_build_stamp(stamp_path, stamp)
        return 0

    if not (headers / "include/llama.h").is_file() or not (library / "libllama.so").is_file():
        parser.error("specify the matching llama.cpp checkout and shared build with --llama-source and --llama-lib")

    if args.pgo_generate:
        DEFAULT_PGO_DIR.mkdir(parents=True, exist_ok=True)
    cmd = build_linux_command(
        headers=headers,
        library=library,
        binary=binary,
        cuda=cuda,
        portable=args.portable,
        pgo_generate=args.pgo_generate,
        pgo_use=args.pgo_use,
        lto=lto,
        tools=tools,
        root=ROOT,
    )
    stamp = compute_build_stamp(sources, cmd)
    if not args.force and is_build_up_to_date(binary, stamp_path, stamp):
        print(f"build.py: up to date ({binary})")
        return 0
    subprocess.run(cmd, check=True)
    write_build_stamp(stamp_path, stamp)
    return 0


if __name__ == "__main__":
    sys.exit(main())
