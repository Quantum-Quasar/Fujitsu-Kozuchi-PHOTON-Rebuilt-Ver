"""Round 8 Track 4 tests for converter.py, gpu.py, runtime/build.py, runtime/run.py, and runtime/src/probe.cpp."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import time
from types import SimpleNamespace

import numpy as np
import pytest

import converter
import gpu
from runtime import build as runtime_build
from runtime import run as runtime_run


ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# 1. gpu.py: cached single-call probe & 64-row-aligned bandwidth split
# ---------------------------------------------------------------------------

def test_gpu_probe_caches_single_subprocess_call():
    gpu.clear_gpu_probe_cache()
    calls = []

    def fake_runner(cmd, **kwargs):
        calls.append((cmd, kwargs))
        return SimpleNamespace(
            returncode=0,
            stdout=(
                "0, NVIDIA GeForce RTX 4090, 24564, 24000\n"
                "1, NVIDIA GeForce RTX 3090, 24576, 23500\n"
            ),
        )

    first = gpu.probe_gpus(runner=fake_runner)
    second = gpu.probe_gpus(runner=fake_runner)
    third = gpu.probe_gpus(runner=fake_runner)

    assert len(calls) == 1
    assert calls[0][1].get("shell") is False
    assert first == second == third
    assert len(first) == 2
    assert first[0].memory_bandwidth_gbps == 1008.0
    assert first[1].memory_bandwidth_gbps == 936.0

    # refresh=True forces a fresh subprocess call
    refreshed = gpu.probe_gpus(refresh=True, runner=fake_runner)
    assert len(calls) == 2
    assert refreshed == first
    gpu.clear_gpu_probe_cache()


def test_gpu_bandwidth_row_split_symmetric_and_asymmetric():
    # Symmetric GPUs: exact equal 64-row-aligned split
    sym = [
        gpu.GPUInfo(0, "NVIDIA H100 SXM", 81920, 80000, 3350.0),
        gpu.GPUInfo(1, "NVIDIA H100 SXM", 81920, 80000, 3350.0),
        gpu.GPUInfo(2, "NVIDIA H100 SXM", 81920, 80000, 3350.0),
        gpu.GPUInfo(3, "NVIDIA H100 SXM", 81920, 80000, 3350.0),
    ]
    sym_split = gpu.compute_bandwidth_row_split(sym, total_rows=4096, align=64)
    assert sym_split == [1024, 1024, 1024, 1024]
    assert sum(sym_split) == 4096
    assert all(r % 64 == 0 for r in sym_split)

    # Asymmetric GPUs (2:1 bandwidth ratio): 64-row-aligned proportional split
    asym = [
        gpu.GPUInfo(0, "NVIDIA RTX 4090", 24576, 24000, 1008.0),
        gpu.GPUInfo(1, "NVIDIA RTX 4070", 12288, 12000, 504.0),
    ]
    asym_split = gpu.compute_bandwidth_row_split(asym, total_rows=4096, align=64)
    assert sum(asym_split) == 4096
    assert all(r % 64 == 0 for r in asym_split)
    assert asym_split[0] > asym_split[1]
    assert abs((asym_split[0] / asym_split[1]) - 2.0) < 0.05

    # VRAM fallback when bandwidth is unknown
    vram_only = [
        {"name": "Custom GPU A", "memory_total_mib": 49152},
        {"name": "Custom GPU B", "memory_total_mib": 16384},
    ]
    vram_split = gpu.compute_bandwidth_row_split(vram_only, total_rows=4096, align=64)
    assert vram_split == [3072, 1024]
    assert all(r % 64 == 0 for r in vram_split)

    # Non-multiple total_rows preserves exact sum
    odd_split = gpu.compute_bandwidth_row_split(asym, total_rows=1000, align=64)
    assert sum(odd_split) == 1000
    assert odd_split[1] % 64 == 0

    # format_tensor_split produces valid --tensor-split argument
    ratio_str = gpu.format_tensor_split(vram_split)
    assert ratio_str == "0.75,0.25"


def test_gpu_cli_compatibility():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    gpu.add_arguments(parser)
    args = parser.parse_args(["--gpu-layers", "32", "--split-mode", "row", "--tensor-split", "0.75,0.25"])
    gpu.require_gpu(parser, args)
    assert gpu.arguments(args) == [
        "--gpu-layers", "32", "--split-mode", "row", "--tensor-split", "0.75,0.25"
    ]


# ---------------------------------------------------------------------------
# 2. converter.py: streaming 4 MiB I/O, sendfile copy, caching & vectorized ops
# ---------------------------------------------------------------------------

def test_converter_digest_caching_and_streaming_copy(tmp_path, monkeypatch):
    converter.clear_digest_cache()
    payload_size = 16 * 1024 * 1024  # 16 MiB
    src = tmp_path / "model.bin"
    dst = tmp_path / "model_copy.bin"
    dst_fallback = tmp_path / "model_copy_fallback.bin"

    chunk = os.urandom(1024 * 1024)
    with src.open("wb") as f:
        for _ in range(16):
            f.write(chunk)

    expected = hashlib.sha256(src.read_bytes()).hexdigest()

    t0 = time.perf_counter()
    h1 = converter.digest(src)
    uncached_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    h2 = converter.digest(src)
    cached_s = time.perf_counter() - t1

    assert h1 == expected
    assert h2 == expected
    assert cached_s < uncached_s

    # Test sendfile streaming copy
    t2 = time.perf_counter()
    copied = converter.stream_copy_file(src, dst)
    copy_s = time.perf_counter() - t2
    assert copied == payload_size
    assert converter.digest(dst) == expected

    # Test buffered fallback when os.sendfile raises OSError
    def failing_sendfile(*_args, **_kwargs):
        raise OSError("sendfile unsupported")

    monkeypatch.setattr(os, "sendfile", failing_sendfile, raising=False)
    copied_fb = converter.stream_copy_file(src, dst_fallback)
    assert copied_fb == payload_size
    assert converter.digest(dst_fallback) == expected

    # Cache invalidates when file content changes
    src.write_bytes(b"GGUFupdated")
    assert converter.is_gguf_file(src) is True
    assert converter.digest(src) == hashlib.sha256(b"GGUFupdated").hexdigest()
    assert converter.is_gguf_file(tmp_path / "nonexistent.gguf") is False

    # Sanity check throughput metrics are positive
    assert (payload_size / (1024 * 1024)) / max(uncached_s, 1e-9) > 10.0
    assert (payload_size / (1024 * 1024)) / max(copy_s, 1e-9) > 10.0


def test_converter_vectorized_finiteness_and_projection():
    rng = np.random.default_rng(42)
    finite = rng.standard_normal((128, 256), dtype=np.float32)
    assert converter.validate_tensor_finiteness(finite) is True

    with_nan = finite.copy()
    with_nan[10, 20] = np.nan
    assert converter.validate_tensor_finiteness(with_nan) is False

    with_inf_pair = finite.copy()
    with_inf_pair[0, 0] = np.inf
    with_inf_pair[0, 1] = -np.inf
    assert converter.validate_tensor_finiteness(with_inf_pair) is False

    # Vectorized BLAS projection matches naive row-by-row projection
    x = rng.standard_normal((64, 128), dtype=np.float32)
    w_down = rng.standard_normal((128, 32), dtype=np.float32)
    w_up = rng.standard_normal((32, 128), dtype=np.float32)
    bias = rng.standard_normal((128,), dtype=np.float32)

    fast = converter.project_embeddings_batch(x, w_down, w_up, bias=bias)
    naive = np.stack([(row @ w_down) @ w_up + bias for row in x], axis=0)
    np.testing.assert_allclose(fast, naive, rtol=1e-4, atol=1e-4)


# ---------------------------------------------------------------------------
# 3. runtime/build.py: parallel jobs & SHA-256 incremental fingerprint skip
# ---------------------------------------------------------------------------

def test_runtime_build_incremental_fingerprint_and_parallel_jobs(tmp_path):
    assert runtime_build.default_jobs() == max(1, os.cpu_count() or 1)
    assert runtime_build.default_jobs(2) == 2
    with pytest.raises(ValueError):
        runtime_build.default_jobs(0)

    root = tmp_path / "runtime"
    src_dir = root / "src"
    src_dir.mkdir(parents=True)
    for fname in ("probe.cpp", "convert_unlock.cpp", "hiergen_model.h", "photon_retrofit.h", "photon_mmap.c"):
        (src_dir / fname).write_text(f"// {fname} v1\n", encoding="utf-8")

    engine = tmp_path / "engine"
    engine.mkdir()

    invocations = []

    def fake_compiler(cmd, **kwargs):
        assert kwargs.get("shell") is False
        assert kwargs.get("check") is True
        out_path = Path(cmd[cmd.index("-o") + 1])
        out_path.write_bytes(b"ELF_BINARY")
        invocations.append(cmd)
        return SimpleNamespace(returncode=0)

    # First build compiles both targets
    res1 = runtime_build.build_all(root, engine, jobs=2, runner=fake_compiler)
    assert res1 == {"shino-engine-photon": True, "shino-photon-mmap.so": True}
    assert len(invocations) == 2

    # Second build skips both targets (0 compiler calls)
    res2 = runtime_build.build_all(root, engine, jobs=2, runner=fake_compiler)
    assert res2 == {"shino-engine-photon": False, "shino-photon-mmap.so": False}
    assert len(invocations) == 2

    # Modifying only photon_mmap.c rebuilds only shino-photon-mmap.so
    (src_dir / "photon_mmap.c").write_text("// photon_mmap.c v2\n", encoding="utf-8")
    res3 = runtime_build.build_all(root, engine, jobs=2, runner=fake_compiler)
    assert res3 == {"shino-engine-photon": False, "shino-photon-mmap.so": True}
    assert len(invocations) == 3

    # force=True rebuilds both targets
    res4 = runtime_build.build_all(root, engine, jobs=2, force=True, runner=fake_compiler)
    assert res4 == {"shino-engine-photon": True, "shino-photon-mmap.so": True}
    assert len(invocations) == 5


# ---------------------------------------------------------------------------
# 4. runtime/run.py: cached path resolution & shell=False launch
# ---------------------------------------------------------------------------

def test_runtime_run_cached_paths_and_shell_false(tmp_path):
    runtime_run.clear_path_cache()
    engine = tmp_path / "engine"
    engine.mkdir()
    shim = tmp_path / "shim.so"
    shim.write_bytes(b"shim")
    worker = tmp_path / "worker"
    worker.write_bytes(b"worker")
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}\n", encoding="utf-8")

    env = runtime_run.build_runtime_env(engine, shim, base_env={"PATH": "/usr/bin"})
    assert env["LD_PRELOAD"] == str(shim.resolve())
    assert env["LD_LIBRARY_PATH"] == f"{engine.resolve() / 'bin-unlock-parallel'}:{engine.resolve() / 'cuda/lib'}"

    # Cached resolution returns identical string
    p1 = runtime_run.resolve_binary_path(worker, strict=True)
    p2 = runtime_run.resolve_binary_path(worker, strict=True)
    assert p1 == p2 == str(worker.resolve())

    recorded = []

    def fake_runner(argv, **kwargs):
        recorded.append((argv, kwargs))
        return SimpleNamespace(returncode=0)

    rc = runtime_run.launch_worker(worker, manifest, env, runner=fake_runner)
    assert rc == 0
    assert len(recorded) == 1
    assert recorded[0][0] == [str(worker.resolve()), str(manifest)]
    assert recorded[0][1]["shell"] is False
    assert recorded[0][1]["close_fds"] is True


# ---------------------------------------------------------------------------
# 5. runtime/src/probe.cpp: clean -O3 -Wall -Wextra -Werror compile check
# ---------------------------------------------------------------------------

_PROBE_STUB_HEADER = r"""
#pragma once
#include <cstdint>
#include <functional>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

enum ggml_log_level { GGML_LOG_LEVEL_INFO = 2 };
struct llama_model {};
struct llama_vocab {};
using llama_token = int32_t;
using llama_log_callback = void (*)(enum ggml_log_level, const char *, void *);

static inline void llama_backend_init() {}
static inline void llama_backend_free() {}
static inline void llama_log_set(llama_log_callback, void *) {}
static inline const llama_vocab * llama_model_get_vocab(const llama_model *) { return nullptr; }
static inline int32_t llama_tokenize(
    const llama_vocab *, const char *, int32_t, llama_token *, int32_t, bool, bool) { return 1; }

struct json {
    std::string str_val;
    int int_val = 0;
    bool bool_val = false;
    double dbl_val = 0.0;
    std::size_t size_val = 0;

    json() = default;
    json(std::nullptr_t) {}
    json(bool b) : bool_val(b) {}
    json(int i) : int_val(i) {}
    json(std::size_t s) : size_val(s) {}
    json(double d) : dbl_val(d) {}
    json(const char * s) : str_val(s) {}
    json(const std::string & s) : str_val(s) {}
    json(std::initializer_list<std::pair<const char *, json>>) {}

    static json parse(const std::string &) { return json{}; }
    const json & at(const char *) const { return *this; }
    json & operator[](const char *) { return *this; }
    template <typename T> T value(const char *, T def) const { return def; }
    template <typename T> T get_ref() const { return str_val; }
    operator int() const { return int_val; }
    operator bool() const { return bool_val; }
    std::size_t size() const { return size_val; }
};

struct TextBoundary {
    llama_token end_message = 0;
    llama_token content_thinking = 0;
    llama_token content_text = 0;
    bool fixed_length = false;
};

using TokenObserver = std::function<bool(const std::vector<llama_token> &)>;

static inline void require(bool ok, const char * msg) {
    if (!ok) throw std::runtime_error(msg);
}
static inline void write_json(const json &) {}
static inline std::vector<llama_token> tokenize(llama_model *, const std::string &, int) { return {}; }
static inline json full_context(
    llama_model *, const std::vector<llama_token> &, int, int, void *, const TextBoundary &, const TokenObserver &) {
    return json{};
}

class Runtime {
public:
    Runtime(const char *, bool) {}
    llama_model * get() { return &model_; }
    json generate(
        const std::vector<llama_token> &, int, int, void *, const TextBoundary &, const TokenObserver &) {
        return json{};
    }
private:
    llama_model model_{};
};
"""


def test_probe_cpp_compiles_cleanly_with_o3_wall_wextra(tmp_path):
    stub_header = tmp_path / "stub_worker.hpp"
    stub_header.write_text(_PROBE_STUB_HEADER, encoding="utf-8")
    obj_out = tmp_path / "probe_r8.o"

    proc = subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O3",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{tmp_path}",
            '-DPHOTON_PROBE_WORKER_HEADER="stub_worker.hpp"',
            "-c",
            str(ROOT / "runtime/src/probe.cpp"),
            "-o",
            str(obj_out),
        ],
        capture_output=True,
        text=True,
        check=False,
        shell=False,
    )
    assert proc.returncode == 0, f"g++ failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert proc.stderr.strip() == ""
    assert obj_out.is_file()
