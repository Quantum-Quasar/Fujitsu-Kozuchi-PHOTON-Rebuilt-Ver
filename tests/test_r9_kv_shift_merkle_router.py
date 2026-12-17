"""Round 9 Track 4 tests: left-aligned Merkle CoarseSessionCache, KV-shift rollover,
CPU_REPACK, Roofline --mode auto router, full_context cliff fix, and selective MADV_RANDOM.
"""
import ast
import ctypes
import mmap
from pathlib import Path
import re

import pytest

import photon

ROOT = Path(__file__).resolve().parent.parent
HIERGEN_H = ROOT / "src" / "hiergen_model.h"
CONVERT_CPP = ROOT / "src" / "convert_unlock.cpp"
PHOTON_PY = ROOT / "photon.py"
PHOTON_MMAP_C = ROOT / "runtime" / "src" / "photon_mmap.c"

MASK64 = (1 << 64) - 1


def splitmix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & MASK64
    return (x ^ (x >> 31)) & MASK64


def merkle_chunk_hash(prev: tuple[int, int], tokens: list[int], sidecar_fp: int) -> tuple[int, int]:
    """Exact 128-bit chained FNV-1a / SplitMix64 Merkle hash matching src/hiergen_model.h."""
    prev_lo, prev_hi = prev
    count = len(tokens)
    lo = (0xCBF29CE484222325 ^ prev_lo ^ sidecar_fp) & MASK64
    lo = (lo * 0x100000001B3) & MASK64
    lo = (lo ^ count) & MASK64
    lo = (lo * 0x100000001B3) & MASK64

    hi = splitmix64(prev_hi ^ splitmix64(sidecar_fp) ^ ((count * 0x9E3779B97F4A7C15) & MASK64))
    for tok in tokens:
        t = tok & 0xFFFFFFFF
        lo = ((lo ^ t) * 0x100000001B3) & MASK64
        hi = splitmix64(hi ^ ((t + 0x9E3779B97F4A7C15) & MASK64))
    lo = splitmix64(lo ^ hi)
    hi = splitmix64(hi ^ lo)
    return (lo, hi)


def chunk_spans(archive: int, chunk: int, *, left_aligned: bool) -> list[tuple[int, int]]:
    partial = archive % chunk
    spans = []
    offset = 0
    i = 0
    while offset < archive:
        if left_aligned:
            count = min(chunk, archive - offset)
        else:
            count = partial if (i == 0 and partial) else chunk
        spans.append((offset, count))
        offset += count
        i += 1
    return spans


def simulate_multiturn_merkle_cache(
    turns_added_tokens: list[int],
    chunk: int = 64,
    *,
    left_aligned: bool = True,
    sidecar_fp: int = 0xDEADBEEFCAFEBABE,
) -> tuple[int, int, float]:
    """Simulate a multi-turn conversation and return (hit_chunks, total_subsequent_chunks, hit_rate)."""
    prompt: list[int] = []
    cached_hashes: list[tuple[int, int]] = []
    hit_chunks = 0
    total_subsequent_chunks = 0
    next_tok = 1000

    for turn_idx, added in enumerate(turns_added_tokens):
        prompt.extend(range(next_tok, next_tok + added))
        next_tok += added
        archive = len(prompt)
        spans = chunk_spans(archive, chunk, left_aligned=left_aligned)
        assert sum(c for _, c in spans) == archive

        target_hashes: list[tuple[int, int]] = []
        running = (0, 0)
        for off, cnt in spans:
            running = merkle_chunk_hash(running, prompt[off : off + cnt], sidecar_fp)
            target_hashes.append(running)

        common = 0
        limit = min(len(cached_hashes), len(target_hashes))
        while common < limit and cached_hashes[common] == target_hashes[common]:
            common += 1

        if turn_idx > 0:
            hit_chunks += common
            total_subsequent_chunks += len(target_hashes)

        cached_hashes = target_hashes

    hit_rate = (hit_chunks / total_subsequent_chunks) if total_subsequent_chunks else 0.0
    return hit_chunks, total_subsequent_chunks, hit_rate


# ---------------------------------------------------------------------------
# 1. Left-aligned tail-partial chunking & 128-bit Merkle CoarseSessionCache
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("archive", [0, 1, 63, 64, 65, 127, 128, 129, 511, 1000])
def test_left_aligned_chunk_exact_token_coverage(archive: int):
    chunk = 64
    spans = chunk_spans(archive, chunk, left_aligned=True)
    expected_complete = (archive + chunk - 1) // chunk
    assert len(spans) == expected_complete
    covered = []
    for idx, (off, cnt) in enumerate(spans):
        assert 0 < cnt <= chunk
        if idx < len(spans) - 1:
            assert cnt == chunk, "all non-tail chunks must be full size C"
        covered.extend(range(off, off + cnt))
    assert covered == list(range(archive))


def test_multiturn_10_turn_merkle_prefix_hit_rate():
    # 10-turn conversation where each turn appends 137 tokens (coprime to chunk=64),
    # guaranteeing archive % 64 changes on every single turn.
    # Start with a 1024-token system/context prefix + 137 tokens on turn 1, then 9 follow-ups.
    turns = [1024 + 137] + [137] * 9
    front_hits, front_total, front_rate = simulate_multiturn_merkle_cache(
        turns, chunk=64, left_aligned=False
    )
    left_hits, left_total, left_rate = simulate_multiturn_merkle_cache(
        turns, chunk=64, left_aligned=True
    )

    assert front_hits == 0
    assert front_rate == 0.0
    assert left_total == front_total
    # Across 9 follow-up turns, left-aligned tail-partial achieves ~89.9% prefix cache hit rate
    assert left_rate >= 0.85, f"Expected >= 85% hit rate, got {left_rate:.4%}"
    assert left_hits > 0


def test_merkle_hash_sidecar_fingerprint_and_edit_invalidation():
    tokens = list(range(1, 257))  # 4 full chunks of 64
    spans = chunk_spans(len(tokens), 64, left_aligned=True)

    def chain(toks, fp):
        h = (0, 0)
        out = []
        for off, cnt in spans:
            h = merkle_chunk_hash(h, toks[off : off + cnt], fp)
            out.append(h)
        return out

    h_a = chain(tokens, 0x1111111111111111)
    h_b = chain(tokens, 0x2222222222222222)
    # Different sidecar fingerprint invalidates chunk 0 and all chained chunks
    assert h_a[0] != h_b[0]
    assert all(a != b for a, b in zip(h_a, h_b))

    # Editing a token in chunk 2 preserves chunks 0 and 1, invalidates chunks 2 and 3
    edited = list(tokens)
    edited[140] = 999999
    h_edit = chain(edited, 0x1111111111111111)
    assert h_edit[0] == h_a[0]
    assert h_edit[1] == h_a[1]
    assert h_edit[2] != h_a[2]
    assert h_edit[3] != h_a[3]


# ---------------------------------------------------------------------------
# 2. Roofline N* crossover math monotonicity & --mode auto routing
# ---------------------------------------------------------------------------


def test_roofline_crossover_monotonicity():
    base = photon.estimate_roofline_crossover(
        n_layers=32,
        n_kv_heads=8,
        head_dim=128,
        kv_bytes_per_el=2.0,
        vram_budget_bytes=4 * (1 << 30),
        model_weight_bytes=4_500_000_000,
        chunk=64,
        local_overhead=128,
        kv_shift_rollover=False,
    )

    # Higher VRAM budget -> higher n_star_vram
    more_vram = photon.estimate_roofline_crossover(
        n_layers=32,
        n_kv_heads=8,
        head_dim=128,
        kv_bytes_per_el=2.0,
        vram_budget_bytes=16 * (1 << 30),
        model_weight_bytes=4_500_000_000,
        chunk=64,
        local_overhead=128,
        kv_shift_rollover=False,
    )
    assert more_vram.n_star_vram > base.n_star_vram

    # Compact KV (Q8_0: 1 byte/el vs F16: 2 bytes/el) -> 2x n_star_vram
    compact = photon.estimate_roofline_crossover(
        n_layers=32,
        n_kv_heads=8,
        head_dim=128,
        kv_bytes_per_el=1.0,
        vram_budget_bytes=4 * (1 << 30),
        model_weight_bytes=4_500_000_000,
        chunk=64,
        local_overhead=128,
        kv_shift_rollover=False,
    )
    assert compact.n_star_vram == 2 * base.n_star_vram
    assert compact.kv_bytes_per_token == base.kv_bytes_per_token / 2.0

    # Deeper model (more layers) -> lower n_star_vram and lower n_star_tpot (at fixed W)
    deeper = photon.estimate_roofline_crossover(
        n_layers=64,
        n_kv_heads=8,
        head_dim=128,
        kv_bytes_per_el=2.0,
        vram_budget_bytes=4 * (1 << 30),
        model_weight_bytes=4_500_000_000,
        chunk=64,
        local_overhead=128,
        kv_shift_rollover=False,
    )
    assert deeper.n_star_vram < base.n_star_vram
    assert deeper.n_star_tpot < base.n_star_tpot

    # Larger chunk size -> lower n_star_ttft (at fixed local_overhead) and lower n_star_tpot
    larger_chunk = photon.estimate_roofline_crossover(
        n_layers=32,
        n_kv_heads=8,
        head_dim=128,
        kv_bytes_per_el=2.0,
        vram_budget_bytes=4 * (1 << 30),
        model_weight_bytes=4_500_000_000,
        chunk=128,
        local_overhead=128,
        kv_shift_rollover=False,
    )
    assert larger_chunk.n_star_ttft <= base.n_star_ttft
    assert larger_chunk.n_star_tpot < base.n_star_tpot

    # Enabling kv_shift_rollover reduces rollover penalty rho (2.0 -> 1.0), lowering n_star_tpot
    with_shift = photon.estimate_roofline_crossover(
        n_layers=32,
        n_kv_heads=8,
        head_dim=128,
        kv_bytes_per_el=2.0,
        vram_budget_bytes=4 * (1 << 30),
        model_weight_bytes=4_500_000_000,
        chunk=64,
        local_overhead=128,
        kv_shift_rollover=True,
    )
    assert with_shift.n_star_tpot < base.n_star_tpot


@pytest.mark.parametrize(
    "name,params",
    [
        (
            "8B_GPU_24GB",
            dict(
                n_layers=32,
                n_kv_heads=8,
                head_dim=128,
                kv_bytes_per_el=2.0,
                vram_budget_bytes=16 * (1 << 30),
                model_weight_bytes=4_500_000_000,
                chunk=64,
                local_overhead=128,
                kv_shift_rollover=True,
            ),
        ),
        (
            "8B_CPU_16GB",
            dict(
                n_layers=32,
                n_kv_heads=8,
                head_dim=128,
                kv_bytes_per_el=2.0,
                vram_budget_bytes=8 * (1 << 30),
                model_weight_bytes=4_500_000_000,
                chunk=64,
                local_overhead=128,
                kv_shift_rollover=False,
            ),
        ),
        (
            "32B_GPU_24GB",
            dict(
                n_layers=64,
                n_kv_heads=8,
                head_dim=128,
                kv_bytes_per_el=2.0,
                vram_budget_bytes=3 * (1 << 30),
                model_weight_bytes=19_000_000_000,
                chunk=64,
                local_overhead=128,
                kv_shift_rollover=True,
            ),
        ),
        (
            "32B_CPU_32GB",
            dict(
                n_layers=64,
                n_kv_heads=8,
                head_dim=128,
                kv_bytes_per_el=2.0,
                vram_budget_bytes=10 * (1 << 30),
                model_weight_bytes=19_000_000_000,
                chunk=64,
                local_overhead=128,
                kv_shift_rollover=False,
            ),
        ),
    ],
)
def test_auto_router_profiles_8b_32b_gpu_cpu(name: str, params: dict):
    xover = photon.estimate_roofline_crossover(**params)
    assert xover.n_star > 0, f"{name}: expected positive crossover"
    assert photon.select_auto_mode(128, xover) == "full_context"
    assert photon.select_auto_mode(xover.n_star, xover) == "full_context"
    assert photon.select_auto_mode(xover.n_star + 1, xover) == "hiergen"
    assert photon.select_auto_mode(32768, xover) == "hiergen"


def test_auto_router_tight_vram_forces_hiergen():
    # Tight 64 MiB KV budget on 32B (256 KiB/tok -> n_star_vram = 256)
    xover = photon.estimate_roofline_crossover(
        n_layers=64,
        n_kv_heads=8,
        head_dim=128,
        kv_bytes_per_el=2.0,
        vram_budget_bytes=64 * (1 << 20),
        model_weight_bytes=19_000_000_000,
        chunk=64,
        local_overhead=128,
        kv_shift_rollover=False,
    )
    assert xover.n_star == xover.n_star_vram == 256
    assert photon.select_auto_mode(256, xover) == "full_context"
    assert photon.select_auto_mode(257, xover) == "hiergen"


# ---------------------------------------------------------------------------
# 3. Source & AST invariants across C++, C, and Python files
# ---------------------------------------------------------------------------


def test_cpp_cpu_repack_invariants():
    src = CONVERT_CPP.read_text(encoding="utf-8")
    assert "params.use_extra_bufts = true;" in src
    assert "params.use_extra_bufts = false;" not in src
    assert "params.no_host = partial_gpu_offload;" in src
    assert "const bool partial_gpu_offload = options.gpu && options.gpu_layers >= 0;" in src


def test_cpp_kv_shift_rollover_and_coalesced_append_invariants():
    cpp = CONVERT_CPP.read_text(encoding="utf-8")
    hdr = HIERGEN_H.read_text(encoding="utf-8")

    # Session::can_shift and shift_rollover_kv gated by llama_memory_can_shift
    assert "llama_memory_can_shift(llama_get_memory(ctx.get()))" in cpp
    assert "bool shift_rollover_kv(" in cpp
    assert "if (!llama_memory_can_shift(mem))" in cpp
    assert "llama_memory_seq_rm(mem, 0, prefix_start, prefix_start + prefix_len)" in cpp
    assert "llama_memory_seq_rm(mem, 0, live_start, live_start + evict_count)" in cpp
    assert "llama_memory_seq_add(mem, 0, live_start + evict_count, old_pos - 1, -evict_count)" in cpp

    # hiergen_model.h gates zero-copy rollover on local.can_shift() and falls back to apply_parent(true, ...)
    assert "local.can_shift()" in hdr
    assert "local.shift_rollover_kv(" in hdr
    assert "apply_parent(true, &remaining_current);" in hdr
    # Coalesced single local.append in apply_parent
    assert "post_tokens.insert(post_tokens.end(), tail_tokens->begin(), tail_tokens->end());" in hdr


def test_cpp_selective_madv_random_only_on_token_embd():
    cpp = CONVERT_CPP.read_text(encoding="utf-8")
    c_src = PHOTON_MMAP_C.read_text(encoding="utf-8")

    # Must NEVER apply MADV_RANDOM to the entire GGUF mapping
    assert not re.search(r"madvise\s*\([^)]*mapped_size\s*,\s*MADV_RANDOM", cpp)
    assert not re.search(r"madvise\s*\([^)]*length\s*,\s*MADV_RANDOM", c_src)

    # Must apply MADV_RANDOM strictly to token_embd.weight slice
    assert "embd_end - embd_start, MADV_RANDOM" in cpp
    assert "embd_end - embd_start, MADV_RANDOM" in c_src
    # Must apply MADV_HUGEPAGE and MADV_WILLNEED to transformer layers slice
    assert "MADV_HUGEPAGE" in cpp and "MADV_WILLNEED" in cpp
    assert "MADV_HUGEPAGE" in c_src and "MADV_WILLNEED" in c_src


def test_cpp_full_context_cliff_fix_and_auto_router_telemetry():
    cpp = CONVERT_CPP.read_text(encoding="utf-8")
    # 512-token hardcoded upfront cap is gone
    assert "int room = std::min(budget, 512);" not in cpp
    assert "const int available_room = std::max(1, effective_ctx - static_cast<int>(prompt.size()));" in cpp
    assert "int room = std::min(budget, available_room);" in cpp

    # Auto router telemetry fields recorded in worker()
    assert 'result["routed_mode"]' in cpp
    assert 'result["crossover_n_star"]' in cpp
    assert 'routing_mode == "auto"' in cpp


def test_photon_py_ast_cli_and_router_wiring():
    src = PHOTON_PY.read_text(encoding="utf-8")
    tree = ast.parse(src)
    func_names = {node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
    assert "estimate_roofline_crossover" in func_names
    assert "select_auto_mode" in func_names
    assert "--kv-shift-rollover" in src
    assert '"--mode"' in src


def test_photon_mmap_shared_lib_selective_madvise():
    so_path = Path("/tmp/test_mmap_r9.so")
    if not so_path.exists():
        pytest.skip("/tmp/test_mmap_r9.so not built")
    lib = ctypes.CDLL(str(so_path))
    lib.photon_madvise_token_embd.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
    ]
    lib.photon_madvise_token_embd.restype = ctypes.c_int

    buf_size = 2 * 1024 * 1024  # 2 MiB anonymous mmap
    mm = mmap.mmap(-1, buf_size, prot=mmap.PROT_READ | mmap.PROT_WRITE)
    try:
        addr = ctypes.addressof(ctypes.c_char.from_buffer(mm))
        # Valid token_embd slice inside the mapping -> returns 0
        rc = lib.photon_madvise_token_embd(addr, buf_size, 4096, 65536)
        assert rc == 0
        # Invalid zero-length slice -> returns -1
        assert lib.photon_madvise_token_embd(addr, buf_size, 4096, 0) == -1
    finally:
        mm.close()
