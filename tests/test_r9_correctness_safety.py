"""Round 9 Track 1: Correctness, numerical safety, and resource safety tests.

Runs without torch, transformers, gguf, or a GPU. Compiles and runs a small
C++17 verification binary for the numerical and RAII invariants, and exercises
the Python resource/concurrency/boundary fixes directly.
"""
from __future__ import annotations

import concurrent.futures
import errno
import hashlib
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
from unittest import mock

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# 1. Compiled C++17 verification of NaN rejection, softcap, RAII rollback,
#    and ifstream clear()-before-seekg recovery
# ---------------------------------------------------------------------------

CPP_HARNESS = r"""
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

static void require(bool ok, const char * message) {
    if (!ok) {
        throw std::runtime_error(message);
    }
}

static std::vector<double> softmax_top_p(const std::vector<float> & logits, float temperature, float top_p) {
    require(!logits.empty() && temperature > 0.0f && top_p > 0.0f && top_p <= 1.0f,
            "invalid stochastic sampling distribution parameters");
    float peak = -std::numeric_limits<float>::infinity();
    for (size_t i = 0; i < logits.size(); ++i) {
        require(!std::isnan(logits[i]), "model returned a NaN logit");
        if (logits[i] > peak) {
            peak = logits[i];
        }
    }
    require(std::isfinite(peak), "model returned a non-finite logit");
    const double inv_temp = 1.0 / static_cast<double>(temperature);
    std::vector<double> probs(logits.size(), 0.0);
    double sum = 0.0;
    for (size_t i = 0; i < logits.size(); ++i) {
        if (std::isfinite(logits[i])) {
            const double weight = std::exp((static_cast<double>(logits[i]) - peak) * inv_temp);
            probs[i] = weight;
            sum += weight;
        }
    }
    require(std::isfinite(sum) && sum > 0.0, "invalid softmax normalizer");
    const double inv_sum = 1.0 / sum;
    for (double & p : probs) {
        p *= inv_sum;
    }
    return probs;
}

static int greedy_argmax(const std::vector<float> & row) {
    require(!row.empty(), "model returned empty logits");
    float peak = -std::numeric_limits<float>::infinity();
    size_t best_idx = 0;
    for (size_t i = 0; i < row.size(); ++i) {
        require(!std::isnan(row[i]), "model returned a NaN logit");
        if (row[i] > peak) {
            peak = row[i];
            best_idx = i;
        }
    }
    require(std::isfinite(peak), "model returned a non-finite logit");
    return static_cast<int>(best_idx);
}

static void apply_softcap(std::vector<float> & row, float cap) {
    if (cap > 0.0f) {
        for (float & v : row) {
            v = std::tanh(v / cap) * cap;
        }
    }
}

struct FakeHandle {
    int id;
};

struct AllocTracker {
    std::vector<std::string> frees;
    int live_count = 0;
    FakeHandle * alloc(const std::string & name) {
        ++live_count;
        return new FakeHandle{static_cast<int>(name.size())};
    }
    void release(FakeHandle * h, const std::string & name) {
        if (h) {
            frees.push_back(name);
            --live_count;
            delete h;
        }
    }
};

struct SimulatedWeights {
    FakeHandle * out_backend = nullptr;
    FakeHandle * out_galloc = nullptr;
    FakeHandle * out_ctx = nullptr;
    FakeHandle * out_buffer = nullptr;
    FakeHandle * out_weight = nullptr;
    AllocTracker & tracker;

    explicit SimulatedWeights(AllocTracker & t) : tracker(t) {}
    ~SimulatedWeights() {
        tracker.release(out_galloc, "galloc");
        tracker.release(out_buffer, "buffer");
        tracker.release(out_ctx, "ctx");
        tracker.release(out_backend, "backend");
    }

    void ensure_output_projection(int fail_stage) {
        if (out_weight) return;
        FakeHandle * local_backend = nullptr;
        FakeHandle * local_galloc = nullptr;
        FakeHandle * local_ctx = nullptr;
        FakeHandle * local_buffer = nullptr;
        FakeHandle * local_weight = nullptr;

        struct Guard {
            AllocTracker & tracker;
            FakeHandle *& backend;
            FakeHandle *& galloc;
            FakeHandle *& ctx;
            FakeHandle *& buffer;
            bool committed = false;
            ~Guard() {
                if (!committed) {
                    if (galloc) tracker.release(galloc, "galloc");
                    if (buffer) tracker.release(buffer, "buffer");
                    if (ctx) tracker.release(ctx, "ctx");
                    if (backend) tracker.release(backend, "backend");
                }
            }
        } guard{tracker, local_backend, local_galloc, local_ctx, local_buffer};

        local_backend = tracker.alloc("backend");
        if (fail_stage == 1) throw std::runtime_error("galloc fail");
        local_galloc = tracker.alloc("galloc");
        if (fail_stage == 2) throw std::runtime_error("ctx fail");
        local_ctx = tracker.alloc("ctx");
        local_weight = local_ctx; // tensor owned by ctx
        if (fail_stage == 3) throw std::runtime_error("buffer OOM");
        local_buffer = tracker.alloc("buffer");
        if (fail_stage == 4) throw std::runtime_error("load_tensor I/O fail");

        out_backend = local_backend;
        out_galloc = local_galloc;
        out_ctx = local_ctx;
        out_buffer = local_buffer;
        out_weight = local_weight;
        guard.committed = true;
    }
};

template <typename Fn>
static bool throws_runtime_error(Fn && fn) {
    try {
        fn();
        return false;
    } catch (const std::runtime_error &) {
        return true;
    }
}

int main(int argc, char ** argv) {
    const float nan_val = std::numeric_limits<float>::quiet_NaN();
    const float inf_val = std::numeric_limits<float>::infinity();

    // 1. Demonstrate std::max_element silently ignores NaN when logits[0] is finite,
    //    whereas softmax_top_p and greedy_argmax explicitly reject it.
    std::vector<float> sneaky_nan = {1.5f, nan_val, 0.5f};
    assert(std::isfinite(*std::max_element(sneaky_nan.begin(), sneaky_nan.end())));
    assert(throws_runtime_error([&] { softmax_top_p(sneaky_nan, 1.0f, 1.0f); }));
    assert(throws_runtime_error([&] { greedy_argmax(sneaky_nan); }));

    // NaN at index 0 and last index
    assert(throws_runtime_error([&] { softmax_top_p({nan_val, 1.0f}, 1.0f, 1.0f); }));
    assert(throws_runtime_error([&] { greedy_argmax({1.0f, 2.0f, nan_val}); }));

    // +Inf and all -Inf rejected
    assert(throws_runtime_error([&] { softmax_top_p({1.0f, inf_val}, 1.0f, 1.0f); }));
    assert(throws_runtime_error([&] { greedy_argmax({1.0f, inf_val}); }));
    assert(throws_runtime_error([&] { softmax_top_p({-inf_val, -inf_val}, 1.0f, 1.0f); }));
    assert(throws_runtime_error([&] { greedy_argmax({-inf_val, -inf_val}); }));

    // Valid inputs including -Inf masked entries and tie-breaking
    assert(greedy_argmax({-5.0f, -2.0f, -2.0f, -inf_val}) == 1);
    auto probs = softmax_top_p({0.0f, 0.0f, -inf_val}, 1.0f, 1.0f);
    assert(std::fabs(probs[0] - 0.5) < 1e-12);
    assert(std::fabs(probs[1] - 0.5) < 1e-12);
    assert(probs[2] == 0.0);

    // 2. final_logit_softcap exactness (Gemma 2/3/4 cap = 30.0)
    std::vector<float> logits = {-100.0f, -30.0f, 0.0f, 15.0f, 30.0f, 100.0f};
    std::vector<float> uncapped = logits;
    apply_softcap(uncapped, 0.0f);
    assert(uncapped == logits);

    const float cap = 30.0f;
    apply_softcap(logits, cap);
    const std::vector<float> raw = {-100.0f, -30.0f, 0.0f, 15.0f, 30.0f, 100.0f};
    for (size_t i = 0; i < logits.size(); ++i) {
        const float expected = std::tanh(raw[i] / cap) * cap;
        assert(std::fabs(logits[i] - expected) <= 1e-6f);
        assert(logits[i] >= -cap && logits[i] <= cap);
    }

    // 3. RAII rollback on failure at every stage, followed by clean retry
    {
        AllocTracker tracker;
        SimulatedWeights w(tracker);
        for (int stage = 1; stage <= 4; ++stage) {
            tracker.frees.clear();
            assert(throws_runtime_error([&] { w.ensure_output_projection(stage); }));
            assert(w.out_weight == nullptr);
            assert(w.out_backend == nullptr);
            assert(w.out_buffer == nullptr);
            assert(tracker.live_count == 0);
        }
        // Retry succeeds cleanly and commits
        w.ensure_output_projection(0);
        assert(w.out_weight != nullptr);
        assert(tracker.live_count == 4);
    }

    // 4. ifstream clear() before seekg() recovers from eofbit/failbit
    if (argc > 1) {
        std::ifstream f(argv[1], std::ios::binary);
        assert(bool(f));
        char buf[16];
        f.read(buf, sizeof(buf)); // shorter file -> sets eofbit | failbit
        assert(!f);
        f.clear();
        f.seekg(0);
        char first = 0;
        assert(bool(f.read(&first, 1)));
        assert(first == 'P');
    }

    std::cout << "CPP_ALL_OK\n";
    return 0;
}
"""


def test_cpp_numerical_and_raii_invariants(tmp_path: Path):
    src = tmp_path / "verify_r9.cpp"
    exe = tmp_path / "verify_r9"
    sample = tmp_path / "sample.bin"
    src.write_text(CPP_HARNESS, encoding="utf-8")
    sample.write_bytes(b"PHOTON")

    compile_res = subprocess.run(
        ["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", str(src), "-o", str(exe)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert compile_res.returncode == 0, compile_res.stderr
    assert compile_res.stderr == "", f"unexpected compiler warnings: {compile_res.stderr}"

    run_res = subprocess.run([str(exe), str(sample)], capture_output=True, text=True, check=False)
    assert run_res.returncode == 0, run_res.stderr
    assert "CPP_ALL_OK" in run_res.stdout


def test_cpp_source_contains_all_r9_fixes():
    convert_src = (REPO_ROOT / "src" / "convert_unlock.cpp").read_text(encoding="utf-8")
    hiergen_src = (REPO_ROOT / "src" / "hiergen_model.h").read_text(encoding="utf-8")
    retrofit_src = (REPO_ROOT / "src" / "photon_retrofit.h").read_text(encoding="utf-8")

    # convert_unlock.cpp checks
    assert "OutputProjectionGuard" in convert_src
    assert "projection_gpu_devices" in convert_src
    assert "preferred_main_gpu" in convert_src
    assert "mtp_projection_device" in convert_src
    assert ".final_logit_softcapping" in convert_src
    assert "std::tanh(v / cap) * cap" in convert_src
    assert convert_src.count("file.clear();") >= 3
    # Dead final step removed in full_context
    assert "if (!stopped && !tokens.empty() && target->position < static_cast<llama_pos>(prompt.size()) + room)" not in convert_src
    # Batched recgen prompt tail
    assert "local.append(prompt.data() + tail_start, static_cast<int>(tail_count));" in convert_src

    # hiergen_model.h checks
    assert 'require(!std::isnan(logits[i]), "model returned a NaN logit");' in hiergen_src
    assert 'require(!std::isnan(row[i]), "model returned a NaN logit");' in hiergen_src
    assert "if (budget > 0) {" in hiergen_src
    assert 'result["mtp_projection_device"] = weights.mtp_projection_device;' in hiergen_src

    # photon_retrofit.h checks
    assert "if (!slots.empty()) {" in retrofit_src


# ---------------------------------------------------------------------------
# 2. BrokenPipeError cleanup in photon.py and calibrate_native.py
# ---------------------------------------------------------------------------

def test_photon_chat_broken_pipe_does_not_mask_error(tmp_path: Path):
    fake_gguf = types.ModuleType("gguf")
    fake_gguf.GGUFReader = object
    fake_gguf.GGUFWriter = object
    fake_gguf.dequantize = lambda data, qtype: data
    fake_gguf.GGMLQuantizationType = types.SimpleNamespace(F32=0, F16=1)
    fake_gguf.GGUFValueType = types.SimpleNamespace(STRING=8, UINT32=4)

    with mock.patch.dict(sys.modules, {"gguf": fake_gguf}):
        sys.modules.pop("photon", None)
        photon = importlib.import_module("photon")
    wait_calls = []

    class FakeStdin:
        def write(self, _data):
            return len(_data)

        def flush(self):
            pass

        def close(self):
            raise BrokenPipeError("worker exited early")

    class FakeProc:
        def __init__(self):
            self.stdin = FakeStdin()
            import io
            self.stdout = io.StringIO(json.dumps({"ready": True}) + "\n" + json.dumps({"error": "original worker failure"}) + "\n")

        def wait(self, timeout=None):
            wait_calls.append(timeout)
            return 1

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

    worker = tmp_path / "photon-core"
    worker.write_text("", encoding="utf-8")
    with mock.patch.object(photon.subprocess, "Popen", return_value=FakeProc()):
        with pytest.raises(RuntimeError, match="original worker failure"):
            photon.chat(
                worker=worker,
                config={"format": "photon-hiergen-portable-v1"},
                context=4096,
                device="cpu",
                threads=2,
                max_tokens=8,
                prompt="hello",
                render=lambda messages: "hello",
                gpu_options=[],
            )
    assert wait_calls == [10]


def test_calibrate_native_broken_pipe_does_not_mask_error(tmp_path: Path):
    import numpy as np

    class FakeTensor:
        name = "token_embd.weight"
        shape = (4, 8)
        data = np.ones((8, 4), dtype=np.float32)
        tensor_type = 0

    class FakeReader:
        def __init__(self, _path):
            self.tensors = [FakeTensor()]

    fake_gguf = types.ModuleType("gguf")
    fake_gguf.GGUFReader = FakeReader
    fake_gguf.GGUFWriter = object
    fake_gguf.dequantize = lambda data, qtype: data
    fake_gguf.GGMLQuantizationType = types.SimpleNamespace(F32=0, F16=1)
    fake_gguf.GGUFValueType = types.SimpleNamespace(STRING=8, UINT32=4)

    with mock.patch.dict(sys.modules, {"gguf": fake_gguf}):
        sys.modules.pop("calibrate_native", None)
        calibrate_native = importlib.import_module("calibrate_native")

        wait_calls = []

        class FakeStdin:
            def write(self, _data):
                return len(_data)

            def flush(self):
                pass

            def close(self):
                raise BrokenPipeError("engine died")

        class FakeEngine:
            def __init__(self):
                self.stdin = FakeStdin()
                self.stdout = types.SimpleNamespace(
                    readline=lambda: json.dumps({"error": "original calibration failure"}) + "\n"
                )

            def wait(self, timeout=None):
                wait_calls.append(timeout)
                return 1

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

        args = types.SimpleNamespace(
            worker=tmp_path / "photon-core",
            calibration_device="cpu",
            calibration_max_tokens=64,
            chunk=4,
            prefix=2,
            rank=2,
            tail=1,
            steps=2,
            train=tmp_path / "train.jsonl",
            validation=tmp_path / "val.jsonl",
        )
        args.worker.write_text("", encoding="utf-8")
        args.train.write_text('{"prompt":"p1","response":"r1"}\n', encoding="utf-8")
        args.validation.write_text('{"prompt":"p2","response":"r2"}\n', encoding="utf-8")

        fake_row = {"ids": [1, 2, 3, 4, 5], "prompt_tokens": 4}
        with (
            mock.patch.object(calibrate_native, "tokenize", return_value=[fake_row]),
            mock.patch.object(calibrate_native, "write_sidecar"),
            mock.patch.object(calibrate_native.subprocess, "Popen", return_value=FakeEngine()),
        ):
            with pytest.raises(ValueError, match="original calibration failure"):
                calibrate_native.train(
                    args=args,
                    source=tmp_path / "model.gguf",
                    source_sha="0" * 64,
                    output=tmp_path / "out.gguf",
                )
        assert wait_calls == [10]


# ---------------------------------------------------------------------------
# 3. Concurrent _write_receipt and os.link fallback in bundle.py & calibration_data.py
# ---------------------------------------------------------------------------

def test_bundle_write_receipt_concurrent(tmp_path: Path):
    import bundle

    p1 = tmp_path / "base.gguf"
    p2 = tmp_path / "hierarchy.gguf"
    p1.write_bytes(b"A" * 64)
    p2.write_bytes(b"B" * 64)
    entries = [
        {"name": "base.gguf", "size": 64, "sha256": hashlib.sha256(b"A" * 64).hexdigest()},
        {"name": "hierarchy.gguf", "size": 64, "sha256": hashlib.sha256(b"B" * 64).hexdigest()},
    ]

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(bundle._write_receipt, tmp_path, entries) for _ in range(32)]
        for fut in futs:
            fut.result()

    receipt_path = tmp_path / bundle.RECEIPT_NAME
    assert receipt_path.is_file()
    parsed = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert parsed["version"] == 1
    assert set(parsed["entries"].keys()) == {"base.gguf", "hierarchy.gguf"}
    leftovers = [p for p in tmp_path.iterdir() if p.name.endswith(".tmp")]
    assert leftovers == []


@pytest.mark.parametrize("err_no", [errno.EPERM, errno.ENOTSUP, errno.EXDEV])
def test_bundle_pack_os_link_fallback(tmp_path: Path, err_no: int):
    import bundle

    base = tmp_path / "base.gguf"
    weights = tmp_path / "weights.gguf"
    base.write_bytes(b"BASE-DATA")
    weights.write_bytes(b"WEIGHTS-DATA")
    base_sha = hashlib.sha256(b"BASE-DATA").hexdigest()
    weights_sha = hashlib.sha256(b"WEIGHTS-DATA").hexdigest()

    fake_converter = types.ModuleType("converter")
    fake_converter.PORTABLE = "photon-hiergen-portable-v1"
    manifest = {
        "format": "photon-hiergen-portable-v1",
        "source": {"path": str(base)},
        "hierarchy": {
            "weights": str(weights),
            "source_sha256": base_sha,
            "weights_sha256": weights_sha,
        },
    }
    dest = tmp_path / f"out_{err_no}.photon"

    def fail_link(_src, _dst):
        raise OSError(err_no, "hard links unsupported")

    with (
        mock.patch.dict(sys.modules, {"converter": fake_converter}),
        mock.patch.object(bundle.os, "link", side_effect=fail_link),
    ):
        result = bundle.pack(manifest, dest)

    assert result == dest.resolve()
    assert dest.is_file()
    assert dest.read_bytes().startswith(bundle.MAGIC)


@pytest.mark.parametrize("err_no", [errno.EPERM, errno.ENOTSUP, errno.EXDEV])
def test_calibration_data_write_sidecar_os_link_fallback(tmp_path: Path, err_no: int):
    class FakeWriter:
        def __init__(self, path, _arch):
            self.path = Path(path)

        def add_string(self, *_args):
            pass

        def add_uint32(self, *_args):
            pass

        def add_tensor(self, *_args):
            pass

        def write_header_to_file(self):
            self.path.write_bytes(b"GGUF-FAKE")

        def write_kv_data_to_file(self):
            pass

        def write_tensors_to_file(self):
            pass

        def close(self):
            pass

    fake_gguf = types.ModuleType("gguf")
    fake_gguf.GGUFWriter = FakeWriter
    fake_np = types.ModuleType("numpy")
    fake_np.float32 = float
    fake_np.ascontiguousarray = lambda x, dtype=None: x

    def fail_link(_src, _dst):
        raise OSError(err_no, "hard links unsupported")

    with mock.patch.dict(sys.modules, {"gguf": fake_gguf, "numpy": fake_np}):
        sys.modules.pop("calibration_data", None)
        calibration_data = importlib.import_module("calibration_data")
        dest = tmp_path / f"sidecar_{err_no}.gguf"
        with mock.patch.object(calibration_data.os, "link", side_effect=fail_link):
            calibration_data.write_sidecar(dest, "0" * 64, {"chunk_size": 16}, {"ok": True}, {"w": [1.0]})
        assert dest.is_file()
        assert dest.read_bytes() == b"GGUF-FAKE"


# ---------------------------------------------------------------------------
# 4. archived < 1 and response_start < 1 boundary guards
# ---------------------------------------------------------------------------

def test_losses_rejects_response_start_lt_1():
    from photon_adapter import losses

    for bad_start in (0, -1, -5):
        with pytest.raises(ValueError, match="response_start must be >= 1"):
            losses.response_kl_loss(None, None, None, [1, 2, 3], bad_start)
        with pytest.raises(ValueError, match="response_start must be >= 1"):
            losses.response_ntp_and_kl_loss(None, None, None, [1, 2, 3], bad_start)
        with pytest.raises(ValueError, match="response_start must be >= 1"):
            losses.isolated_qa_kl(None, None, None, bad_start, [2, 3])


def test_calibrate_rejects_archived_lt_1():
    class FakeNoGrad:
        def __enter__(self):
            return None

        def __exit__(self, *_args):
            return False

    fake_torch = types.ModuleType("torch")
    fake_torch.nn = types.SimpleNamespace(Module=object, functional=types.SimpleNamespace())
    fake_torch.no_grad = lambda: FakeNoGrad()
    fake_torch.tensor = lambda x, device=None: x

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoModelForCausalLM = object
    fake_gguf = types.ModuleType("gguf")
    fake_gguf.GGUFWriter = object
    fake_np = types.ModuleType("numpy")

    with mock.patch.dict(
        sys.modules,
        {
            "torch": fake_torch,
            "torch.nn": fake_torch.nn,
            "torch.nn.functional": fake_torch.nn.functional,
            "transformers": fake_transformers,
            "gguf": fake_gguf,
            "numpy": fake_np,
        },
    ):
        sys.modules.pop("calibrate", None)
        calibrate = importlib.import_module("calibrate")

        fake_weight = types.SimpleNamespace(shape=(16, 4))
        fake_emb = types.SimpleNamespace(weight=fake_weight)
        fake_model = types.SimpleNamespace(
            get_output_embeddings=lambda: fake_emb,
            get_input_embeddings=lambda: (lambda ids: ids),
        )
        # prompt_tokens == tail -> archived == 0
        bad_row = {"ids": [1, 2, 3, 4], "prompt_tokens": 2}
        with pytest.raises(ValueError, match="archived prompt prefix must be >= 1"):
            calibrate.teacher_targets(fake_model, [bad_row], chunk=4, tail=2, device="cpu")

        fake_hierarchy = types.SimpleNamespace(chunk=4)
        with pytest.raises(ValueError, match="archived prompt prefix must be >= 1"):
            calibrate.nll(fake_model, fake_hierarchy, bad_row, tail=2, device="cpu")
