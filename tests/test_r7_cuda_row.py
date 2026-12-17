"""Tests for Track 3 CUDA row-split optimizations (fusion guard, MMVQ/MMQ, P2P, FP16/BF16 wire, 64-row partitioning)."""
from __future__ import annotations

import py_compile
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
CUDA_ROW_DIR = REPO_ROOT / "experimental" / "cuda-row"
APPLY_ROW_PY = CUDA_ROW_DIR / "apply-row.py"
BUFFER_INC = CUDA_ROW_DIR / "row-split-buffer.inc"
MATMUL_INC = CUDA_ROW_DIR / "row-split-matmul.inc"
PINNED_LLAMA_CUDA = Path("/working_dir/c_409c5edb8a8ed505/llama.cpp/ggml/src/ggml-cuda/ggml-cuda.cu")


SYNTHETIC_GGML_CUDA = """\
// Synthetic ggml-cuda.cu fixture containing all patch anchors for apply-row.py

// Communication context for multi-GPU AllReduce
struct ggml_backend_cuda_comm_context {};

// returns true if a scaled matmul applied its weight scale in-kernel (mmvq/mmq epilogue or cuBLASLt fp8 fold),
static bool ggml_cuda_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    return false;
}

static bool ggml_cuda_compute_forward(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    switch (dst->op) {
        case GGML_OP_MUL_MAT: {
                const bool scale_folded = ggml_cuda_mul_mat(ctx, dst->src[0], dst->src[1], dst);
                (void) scale_folded;
        } break;
    }
    return true;
}

static bool ggml_backend_cuda_device_supports_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    // check if all the sources are allocated on this device
    return true;
}

static bool ggml_backend_cuda_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    return (ggml_backend_buft_is_cuda(buft) && buft->device == dev);
}

static void * ggml_backend_cuda_reg_get_proc_address(ggml_backend_reg_t reg, const char * name) {
    GGML_UNUSED(reg);
    if (strcmp(name, "ggml_backend_comm_init") == 0) return nullptr;
    return nullptr;
}

static void ggml_cuda_graph_evaluate_and_capture(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph) {
    bool graph_evaluated_or_captured = false;
    for (int i = 0; i < cgraph->n_nodes; i++) {
        int nodes_to_skip = ggml_cuda_fusion_disabled() ? 0 : ggml_cuda_try_fuse(cuda_ctx, cgraph, i);
        (void) nodes_to_skip;
        assert(node->src[j]->buffer->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) ||
               false);
    }
    if (graph->is_enabled()) {
        // graph->uid
    }
    (void) graph_evaluated_or_captured;
}

static void ggml_backend_cuda_graph_optimize(ggml_backend_t backend, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    ggml_backend_cuda_context * cuda_ctx = nullptr;
    (void) cuda_ctx;
}
"""


def _strip_cpp_comments_and_strings(src: str) -> str:
    """Strip C/C++ comments and string/char literals for accurate delimiter checking."""
    out: list[str] = []
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if ch == "/" and nxt == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
        elif ch == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                i += 1
            i += 2
        elif ch in ('"', "'"):
            quote = ch
            out.append(quote)
            i += 1
            while i < n:
                if src[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if src[i] == quote:
                    out.append(quote)
                    i += 1
                    break
                i += 1
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _check_balanced_delimiters(src: str) -> None:
    stripped = _strip_cpp_comments_and_strings(src)
    pairs = {"(": ")", "{": "}", "[": "]"}
    closing = {v: k for k, v in pairs.items()}
    stack: list[tuple[str, int]] = []
    line = 1
    for ch in stripped:
        if ch == "\n":
            line += 1
        elif ch in pairs:
            stack.append((ch, line))
        elif ch in closing:
            assert stack, f"Unmatched closing {ch!r} at line {line}"
            top, top_line = stack.pop()
            assert top == closing[ch], (
                f"Mismatched {top!r} (line {top_line}) closed by {ch!r} (line {line})"
            )
    assert not stack, f"Unclosed delimiters: {stack}"


def _photon_row_align_boundary(n: int, frac: float, align: int = 64) -> int:
    """Python reference model matching photon_row_align_boundary in row-split-buffer.inc."""
    if n <= 0 or frac <= 0.0:
        return 0
    if frac >= 1.0:
        return n
    raw = int(float(n) * frac + 0.5)
    if n < align:
        return max(0, min(n, raw))
    max_aligned = (n // align) * align
    aligned = ((raw + align // 2) // align) * align
    aligned = min(aligned, max_aligned)
    if n >= 2 * align:
        if aligned == 0:
            aligned = align
        elif aligned == n:
            aligned = ((n - 1) // align) * align
    return aligned


def _partition_rows(n: int, weights: list[float]) -> list[tuple[int, int]]:
    total = sum(max(0.0, w) for w in weights)
    devices = len(weights)
    boundary = [0.0] * (devices + 1)
    for i in range(devices):
        boundary[i + 1] = (
            min(1.0, boundary[i] + max(0.0, weights[i]) / total)
            if total > 0.0
            else float(i + 1) / devices
        )
    boundary[devices] = 1.0
    spans: list[tuple[int, int]] = []
    for d in range(devices):
        lo = 0 if d == 0 else _photon_row_align_boundary(n, boundary[d])
        hi = n if d + 1 == devices else _photon_row_align_boundary(n, boundary[d + 1])
        spans.append((lo, max(lo, hi)))
    return spans


def test_apply_row_py_compile():
    py_compile.compile(str(APPLY_ROW_PY), doraise=True)


def test_apply_row_on_synthetic_fixture(tmp_path: Path):
    src = tmp_path / "ggml-cuda.cu"
    dst = tmp_path / "ggml-cuda.patched.cu"
    src.write_text(SYNTHETIC_GGML_CUDA)

    res = subprocess.run(
        [sys.executable, str(APPLY_ROW_PY), str(src), str(dst)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"apply-row.py failed: {res.stderr}"
    patched = dst.read_text()

    assert '#include "row-split-buffer.inc"' in patched
    assert '#include "row-split-matmul.inc"' in patched
    assert "if (photon_row_tensor(dst->src[0])) { photon_row_matmul(ctx,dst); break; }" in patched
    # Per-node fusion guard must replace the global || row_split disable.
    assert "photon_row_blocks_fusion(cgraph, i)" in patched
    assert "|| row_split" not in patched
    assert "const bool row_split = photon_row_graph(cgraph);" not in patched


@pytest.mark.skipif(
    not PINNED_LLAMA_CUDA.exists(),
    reason="Pinned llama.cpp ggml-cuda.cu not present on this host",
)
def test_apply_row_on_pinned_llama_cpp_copy(tmp_path: Path):
    """Apply apply-row.py to a temporary copy of pinned llama.cpp (never touching original)."""
    src_copy = tmp_path / "ggml-cuda.cu"
    dst = tmp_path / "ggml-cuda.patched.cu"
    original_bytes = PINNED_LLAMA_CUDA.read_bytes()
    src_copy.write_bytes(original_bytes)

    res = subprocess.run(
        [sys.executable, str(APPLY_ROW_PY), str(src_copy), str(dst)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"apply-row.py failed on pinned llama.cpp: {res.stderr}"
    patched = dst.read_text()

    assert patched.count('#include "row-split-buffer.inc"') == 1
    assert patched.count('#include "row-split-matmul.inc"') == 1
    assert patched.count("photon_row_blocks_fusion(cgraph, i)") == 1
    assert "|| row_split" not in patched
    assert "if (photon_row_tensor(dst->src[0])) { photon_row_matmul(ctx,dst); break; }" in patched
    # Confirm original llama.cpp file was not touched.
    assert PINNED_LLAMA_CUDA.read_bytes() == original_bytes


@pytest.mark.parametrize("inc_path", [BUFFER_INC, MATMUL_INC])
def test_inc_syntax_and_no_blocking_barriers(inc_path: Path):
    text = inc_path.read_text()
    _check_balanced_delimiters(text)

    stripped = _strip_cpp_comments_and_strings(text)
    # No blocking cudaDeviceSynchronize() or synchronous cudaMemcpy() calls anywhere.
    assert "cudaDeviceSynchronize(" not in stripped
    assert re.search(r"\bcudaMemcpy\s*\(", stripped) is None
    assert re.search(r"\bcudaMemcpy2D\s*\(", stripped) is None


def test_mmvq_mmq_dispatch_and_quant_support():
    buf_text = BUFFER_INC.read_text()
    mm_text = MATMUL_INC.read_text()

    for qtype in ("GGML_TYPE_Q8_0", "GGML_TYPE_Q4_K", "GGML_TYPE_Q5_K", "GGML_TYPE_Q6_K"):
        assert qtype in buf_text, f"{qtype} missing from photon_row_supported"

    assert "photon_row_dispatch_matmul" in mm_text
    assert "ggml_cuda_should_use_mmvq" in mm_text
    assert "ggml_cuda_mul_mat_vec_q" in mm_text
    assert "ggml_cuda_should_use_mmq_few" in mm_text
    assert "ggml_cuda_mul_mat_q_few" in mm_text
    assert "ggml_cuda_should_use_mmq" in mm_text
    assert "ggml_cuda_mul_mat_q" in mm_text
    # Ensure MMVQ/MMQ check happens before cuBLAS fallback inside photon_row_dispatch_matmul.
    assert mm_text.index("ggml_cuda_mul_mat_vec_q") < mm_text.index("ggml_cuda_mul_mat_cublas")
    assert mm_text.index("ggml_cuda_mul_mat_q(") < mm_text.index("ggml_cuda_mul_mat_cublas")


def test_p2p_events_pinned_fallback_and_wire_compression_paths():
    buf_text = BUFFER_INC.read_text()
    mm_text = MATMUL_INC.read_text()

    # P2P + event-based stream handoff + pinned fallback
    for token in (
        "cudaDeviceCanAccessPeer",
        "cudaDeviceEnablePeerAccess",
        "cudaMemcpyPeerAsync",
        "cudaEventCreateWithFlags",
        "cudaEventDisableTiming",
        "cudaEventRecord",
        "cudaStreamWaitEvent",
        "cudaHostAlloc",
        "cudaHostAllocPortable",
        "cudaFreeHost",
    ):
        assert token in mm_text, f"Missing expected P2P/async/pinned token: {token}"

    # FP16/BF16 wire compression + FP32 fallback
    for token in ("PHOTON_ROW_WIRE_FP16", "PHOTON_ROW_WIRE_DTYPE", "photon_row_wire_dtype"):
        assert token in buf_text
    for token in (
        "ggml_get_to_fp16_cuda",
        "ggml_get_to_bf16_cuda",
        "ggml_get_to_fp32_cuda",
        "photon_row_wire_dtype::FP16",
        "photon_row_wire_dtype::BF16",
        "photon_row_wire_dtype::FP32",
    ):
        assert token in mm_text

    # Overlapped async H2D weight upload
    assert "cudaStreamCreateWithFlags" in buf_text
    assert "cudaStreamNonBlocking" in buf_text
    assert "cudaMemcpyAsync" in buf_text


def test_per_node_fusion_guard_structure():
    buf_text = BUFFER_INC.read_text()
    assert "photon_row_node(" in buf_text
    assert "photon_row_blocks_fusion(" in buf_text
    # Guard must inspect MUL_MAT / MUL_MAT_ID / CONCAT / RMS_NORM->CONCAT multi-op windows
    assert "GGML_OP_MUL_MAT" in buf_text
    assert "GGML_OP_MUL_MAT_ID" in buf_text
    assert "GGML_OP_CONCAT" in buf_text
    assert "GGML_OP_RMS_NORM" in buf_text


@pytest.mark.parametrize(
    "n_rows,weights",
    [
        (4096, [1.0, 1.0]),
        (4096, [1792.0, 360.0]),  # RTX 5090 + RTX 3060 bandwidth ratio
        (2048, [99.0, 1.0]),      # extreme 99:1 split still gives 64-row aligned shard
        (2048, [100.0, 0.0]),     # explicit zero weight gives empty shard
        (14336, [3.0, 2.0, 1.0]),
        (8192, [1.0, 1.0, 1.0, 1.0]),
        (128, [0.4, 0.4, 0.2]),
        (100, [0.5, 0.5]),        # non-multiple-of-64 total rows
        (64, [0.5, 0.5]),         # single 64-row block
    ],
)
def test_64_row_aligned_bandwidth_partitioning_invariants(n_rows: int, weights: list[float]):
    buf_text = BUFFER_INC.read_text()
    assert "PHOTON_ROW_ALIGN = 64" in buf_text
    assert "cudaDevAttrMemoryClockRate" in buf_text
    assert "cudaDevAttrGlobalMemoryBusWidth" in buf_text
    assert "PHOTON_ROW_BW_WEIGHTS" in buf_text

    spans = _partition_rows(n_rows, weights)
    # Exact contiguous partition of [0, n_rows) with zero gaps or overlaps.
    assert spans[0][0] == 0
    assert spans[-1][1] == n_rows
    total = 0
    for idx, (lo, hi) in enumerate(spans):
        assert 0 <= lo <= hi <= n_rows
        total += hi - lo
        if idx > 0:
            assert lo == spans[idx - 1][1]
            # Every interior split boundary is 64-row aligned when n_rows >= 64.
            if n_rows >= 64:
                assert lo % 64 == 0, f"Interior cut {lo} not 64-row aligned for n={n_rows}, w={weights}"
        if n_rows % 64 == 0:
            assert (hi - lo) % 64 == 0
    assert total == n_rows

    # Specific sanity checks for asymmetric splits
    if n_rows == 4096 and weights == [1792.0, 360.0]:
        r0 = spans[0][1] - spans[0][0]
        r1 = spans[1][1] - spans[1][0]
        assert r0 > r1 * 4  # proportional to ~4.98x bandwidth ratio
    if n_rows == 2048 and weights == [99.0, 1.0]:
        assert spans[1] == (1984, 2048)  # non-empty 64-row shard on minority GPU
    if n_rows == 2048 and weights == [100.0, 0.0]:
        assert spans[1] == (2048, 2048)  # zero-weight GPU gets empty shard
