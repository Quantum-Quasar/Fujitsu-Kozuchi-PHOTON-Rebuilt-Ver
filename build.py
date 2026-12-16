"""Build the Shino Engine worker with a compatible llama.cpp checkout."""
import argparse
import hashlib
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def main():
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
    parser.add_argument("--portable", action="store_true", help="Build a portable binary without host-specific -march=native / GGML_NATIVE")
    parser.add_argument("--force", action="store_true", help="Force full reconfigure/rebuild even when outputs are up to date")
    native_name = "photon-core.exe" if os.name == "nt" else "photon-core"
    parser.add_argument("--output", type=Path, default=ROOT / ".build" / native_name)
    args = parser.parse_args()
    if args.metal and (sys.platform != "darwin" or platform.machine().lower() != "arm64"):
        parser.error("--metal requires Apple Silicon macOS")
    if args.vulkan and os.name != "nt":
        parser.error("--vulkan is for the Windows build; elsewhere build llama.cpp with GGML_VULKAN=ON")
    if args.cuda and os.name != "nt":
        parser.error("--cuda is for the Windows build; on Linux follow CUDA.md and pass --cuda-lib")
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
    if os.name == "nt" or sys.platform == "darwin":
        if args.llama_lib is not None or args.cuda_lib is not None:
            parser.error("the Windows and macOS builds use the llama.cpp source via CMake")
        native = "OFF" if args.portable else "ON"
        if os.name == "nt":
            if binary.suffix.lower() != ".exe":
                parser.error("Windows output must be an .exe file")
            # Build for the machine Python runs on: x64, or ARM64 (where MSVC's ggml-cpu needs GGML_NATIVE).
            arm64 = platform.machine().upper() in ("ARM64", "AARCH64")
            build_dir = ROOT / ".build" / ("vk" if args.vulkan else "cuda" if args.cuda else "windows")
            # Vulkan's shader generator builds in a nested CMake project whose deepest paths are
            # about 180 characters below the build directory, and MSBuild stops at 260.
            if args.vulkan and len(str(build_dir)) > 80:
                parser.error(f"move the checkout to a shorter path: {build_dir} is too long for the Vulkan build")
            platform_options = [
                "-A", "ARM64" if arm64 else "x64",
                f"-DGGML_VULKAN={'ON' if args.vulkan else 'OFF'}",
                f"-DGGML_CUDA={'ON' if args.cuda else 'OFF'}",
                f"-DGGML_NATIVE={'ON' if arm64 else native}",
                *(["-DGGML_CPU_ALL_VARIANTS=ON"] if args.portable and not arm64 else []),
            ]
            worker_name = binary.stem
        else:
            build_dir = ROOT / ".build" / ("macos-metal" if args.metal else "macos")
            gen = ["-G", "Ninja"] if shutil.which("ninja") else []
            platform_options = [
                *gen,
                f"-DGGML_METAL={'ON' if args.metal else 'OFF'}",
                "-DGGML_BLAS=ON",
                "-DGGML_CUDA=OFF",
                f"-DGGML_NATIVE={native}",
            ]
            worker_name = binary.name
        cfg_cmd = [
            "cmake", "-S", str(ROOT), "-B", str(build_dir), *platform_options,
            "-DCMAKE_BUILD_TYPE=Release", "-DBUILD_SHARED_LIBS=OFF",
            f"-DSHINO_LLAMA_SOURCE={headers}", f"-DSHINO_WORKER_DIR={binary.parent}",
            f"-DSHINO_WORKER_NAME={worker_name}",
        ]
        build_dir.mkdir(parents=True, exist_ok=True)
        stamp = build_dir / ".shino-cmake.stamp"
        cfg_key = hashlib.sha256("\0".join(cfg_cmd).encode("utf-8")).hexdigest()
        if args.force or not (build_dir / "CMakeCache.txt").is_file() or (stamp.read_text(encoding="utf-8") if stamp.is_file() else "") != cfg_key:
            subprocess.run(cfg_cmd, check=True)
            stamp.write_text(cfg_key, encoding="utf-8")
        subprocess.run(["cmake", "--build", str(build_dir), "--config", "Release",
                        "--target", "photon-core", "--parallel"], check=True)
        return
    if not (headers / "include/llama.h").is_file() or not (library / "libllama.so").is_file():
        parser.error("specify the matching llama.cpp checkout and shared build with --llama-source and --llama-lib")
    search_paths = [library]
    cuda_runtime = []
    if cuda is not None and all((cuda / f"lib{name}.so").exists() for name in ("cudart", "cublas", "cublasLt")):
        search_paths.append(cuda)
        cuda_runtime = ["-Wl,--no-as-needed", "-L", str(cuda), "-lcudart", "-lcublas", "-lcublasLt", "-Wl,--as-needed"]
    search_path = ":".join(map(str, search_paths))
    opt_flags = ["-O3", "-fno-math-errno", "-flto=auto"]
    if not args.portable:
        opt_flags.append("-march=native")
    cmd = [
        "g++", "-std=c++17", *opt_flags, "-I", str(headers / "include"),
        "-I", str(headers / "ggml/include"), "-I", str(headers / "vendor"),
        str(ROOT / "src/convert_unlock.cpp"), "-L", str(library),
        "-Wl,--disable-new-dtags", f"-Wl,-rpath,{search_path}", f"-Wl,-rpath-link,{search_path}",
        "-lllama", "-lggml", "-lggml-base", *cuda_runtime,
        "-o", str(binary),
    ]
    sources = [ROOT / "src/convert_unlock.cpp", *(ROOT / "src").glob("*.h"), headers / "include/llama.h"]
    newest_src = max((p.stat().st_mtime_ns for p in sources if p.is_file()), default=0)
    stamp = binary.with_suffix(binary.suffix + ".stamp")
    sig = hashlib.sha256("\0".join(cmd).encode("utf-8")).hexdigest()
    if (
        not args.force
        and binary.is_file()
        and binary.stat().st_mtime_ns >= newest_src
        and stamp.is_file()
        and stamp.read_text(encoding="utf-8") == sig
    ):
        return
    subprocess.run(cmd, check=True)
    stamp.write_text(sig, encoding="utf-8")


if __name__ == "__main__":
    main()
