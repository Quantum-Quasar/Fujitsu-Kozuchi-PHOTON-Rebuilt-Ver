"""Round 14 PR 2 verification & benchmark suite for src/kv_scheduler.h and photon.py.

Compiles and runs a C++17 -O3 -Wall -Wextra -Werror harness against src/kv_scheduler.h
to verify correctness invariants and measure performance for:
  1. RadixPrefixTree (mid-edge splits, ref-count pinning, LRU leaf eviction, multi-turn hit/savings)
  2. ChunkedPrefillBatcher (output_logits mask invariants, p99 TBT reduction vs monolithic prefill)
  3. BitsetSlotAllocator + ContinuousBatchScheduler (O(1) slot reuse, SJF+aging, preemption w/ 0 OOMs, >3x throughput)
  4. KvExtentCompactor (contiguous layout, lazy watermark skipping, >50% fewer seq_add shifts vs eager)
  5. photon.py opt-in CLI flags (--prefix-cache, --chunk-prefill-size) backward compatibility
"""

from __future__ import annotations

import json
import py_compile
import subprocess
import sys
import tempfile
import types
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"

CPP_HARNESS = r"""
#include "kv_scheduler.h"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <tuple>
#include <vector>

using namespace photon::kv;

static double percentile(std::vector<double> v, double p) {
    assert(!v.empty());
    std::sort(v.begin(), v.end());
    const double idx = p * static_cast<double>(v.size() - 1);
    const size_t lo = static_cast<size_t>(std::floor(idx));
    const size_t hi = static_cast<size_t>(std::ceil(idx));
    const double frac = idx - static_cast<double>(lo);
    return v[lo] * (1.0 - frac) + v[hi] * frac;
}

int main() {
    // ========================================================================
    // 1. RadixPrefixTree: mid-edge splits, ref-count pinning, LRU eviction
    // ========================================================================
    {
        RadixPrefixTree tree;
        std::vector<int32_t> p1 = {10, 20, 30, 40, 50, 60, 70, 80, 90, 100};
        const int32_t leaf1 = tree.insert_prefix(p1, /*seq_id=*/1, /*base_pos=*/0);
        assert(tree.total_cached_tokens() == 10);
        assert(tree.lru_leaf_count() == 1);

        // Mid-edge split via match_prefix
        std::vector<int32_t> q_mid = {10, 20, 30, 40, 50, 999, 1000};
        auto m1 = tree.match_prefix(q_mid);
        assert(m1.matched_len == 5);
        assert(m1.seq_id == 1);
        assert(m1.pos_start == 0 && m1.pos_end == 5);
        assert(tree.stats().splits == 1);

        // Original leaf1 handle must still be valid and hold [60..100] at [5, 10)
        assert(tree.node(leaf1).pos_start == 5 && tree.node(leaf1).pos_end == 10);
        assert(tree.node(leaf1).tokens.size() == 5 && tree.node(leaf1).tokens[0] == 60);

        // Insert diverging branch under the split node
        const int32_t leaf2 = tree.insert_prefix(q_mid, /*seq_id=*/2, /*base_pos=*/0);
        assert(tree.total_cached_tokens() == 12);
        assert(tree.lru_leaf_count() == 2);

        // Pin leaf1 path (locks leaf1 AND its shared parent [10..50])
        tree.lock_path(leaf1);
        assert(tree.lru_leaf_count() == 1);  // only leaf2 is evictable

        // Attempt to evict 100 tokens: only leaf2 (2 tokens) can be evicted; leaf1 & parent are pinned
        std::vector<std::tuple<int32_t, int32_t, int32_t>> evicted_ranges;
        const size_t ev1 = tree.evict_for(100, [&](int32_t sid, int32_t ps, int32_t pe) {
            evicted_ranges.emplace_back(sid, ps, pe);
        });
        assert(ev1 == 2);
        assert(evicted_ranges.size() == 1);
        assert(std::get<0>(evicted_ranges[0]) == 2 &&
               std::get<1>(evicted_ranges[0]) == 5 &&
               std::get<2>(evicted_ranges[0]) == 7);
        assert(tree.total_cached_tokens() == 10);

        // Unlock leaf1: now leaf1 is evictable, and evicting it exposes its parent [10..50] to LRU too
        tree.unlock_path(leaf1);
        assert(tree.lru_leaf_count() == 1);
        const size_t ev2 = tree.evict_for(10, [&](int32_t sid, int32_t ps, int32_t pe) {
            evicted_ranges.emplace_back(sid, ps, pe);
        });
        assert(ev2 == 10);
        assert(tree.total_cached_tokens() == 0);
        assert(tree.lru_leaf_count() == 0);

        // Verify strict LRU order: insert A then B, touch A -> B must be evicted first
        std::vector<int32_t> a = {1, 2, 3, 4};
        std::vector<int32_t> b = {5, 6, 7, 8};
        tree.insert_prefix(a, 10, 0);
        tree.insert_prefix(b, 11, 0);
        auto ma = tree.match_prefix(a);
        assert(ma.matched_len == 4);
        int32_t first_evicted_seq = -1;
        tree.evict_for(1, [&](int32_t sid, int32_t, int32_t) {
            if (first_evicted_seq == -1) first_evicted_seq = sid;
        });
        assert(first_evicted_seq == 11);
        (void)leaf2;
    }

    // Multi-turn RadixPrefixTree benchmark
    double radix_hit_rate = 0.0;
    double radix_token_savings = 0.0;
    double radix_lookup_us = 0.0;
    {
        RadixPrefixTree tree;
        std::mt19937 rng(42);
        std::uniform_int_distribution<int32_t> tok_dist(100, 50000);

        // Shared 1024-token system prompt + 8 conversations x 8 turns (128 new tokens/turn)
        std::vector<int32_t> sys_prompt(1024);
        for (auto & t : sys_prompt) t = tok_dist(rng);
        tree.insert_prefix(sys_prompt, /*seq_id=*/0, 0);

        std::vector<std::vector<int32_t>> convs(8, sys_prompt);
        auto t0 = std::chrono::steady_clock::now();
        int32_t next_seq = 1;
        for (int turn = 0; turn < 8; ++turn) {
            for (size_t c = 0; c < convs.size(); ++c) {
                for (int k = 0; k < 128; ++k) {
                    convs[c].push_back(tok_dist(rng));
                }
                auto m = tree.match_prefix(convs[c]);
                assert(m.matched_len >= 1024);
                tree.insert_prefix(convs[c], next_seq++, 0);
            }
        }
        auto t1 = std::chrono::steady_clock::now();
        radix_hit_rate = tree.hit_rate();
        radix_token_savings = tree.token_savings_rate();
        const double total_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        radix_lookup_us = total_us / static_cast<double>(tree.stats().queries);
        assert(radix_hit_rate > 0.95);
        assert(radix_token_savings > 0.70);
    }

    // ========================================================================
    // 2. ChunkedPrefillBatcher: output_logits invariants + p99 TBT reduction
    // ========================================================================
    double chunked_p99_tbt_ms = 0.0;
    double monolithic_p99_tbt_ms = 0.0;
    double tbt_reduction_pct = 0.0;
    {
        ChunkedPrefillBatcher batcher(/*default_token_budget=*/256);

        // Exact output_logits mask invariant check
        std::vector<ChunkedPrefillBatcher::SequenceWork> work;
        // Two decoding sequences
        work.push_back({0, {101, 102, 103}, 0, 500, true});
        work.push_back({1, {201, 202, 203}, 0, 600, true});
        // One long prefill sequence (600 tokens -> spans 3 chunks at budget=256)
        std::vector<int32_t> long_prompt(600);
        std::iota(long_prompt.begin(), long_prompt.end(), 1000);
        work.push_back({2, long_prompt, 0, 0, false});

        int prefill_final_logits_seen = 0;
        for (int step = 0; step < 3; ++step) {
            auto plan = batcher.plan_step(work, 256);
            assert(static_cast<int32_t>(plan.tokens.size()) <= 256);
            assert(plan.n_decode_tokens == 2);
            bool seen_prefill = false;
            for (const auto & bt : plan.tokens) {
                if (bt.is_decode) {
                    assert(!seen_prefill);  // Decode tokens always packed first
                    assert(bt.output_logits);
                } else {
                    seen_prefill = true;
                    if (bt.output_logits) {
                        prefill_final_logits_seen += 1;
                        assert(step == 2);  // Only on final token of final chunk
                        assert(bt.pos == 599);
                    }
                }
            }
            if (step < 2) {
                assert(plan.completed_prefill_seqs.empty());
                assert(plan.n_output_logits == 2);
            } else {
                assert(plan.completed_prefill_seqs.size() == 1 && plan.completed_prefill_seqs[0] == 2);
                assert(plan.n_output_logits == 3);
                assert(work[2].is_decode);
            }
        }
        assert(prefill_final_logits_seen == 1);

        // TBT simulation: 8 active decoding streams while 8 x 4096-token prompts arrive periodically.
        // Cost model (calibrated per-token forward latency): step_ms = 6.0 + 0.045 * n_tokens
        // Monolithic prefill stalls all decodes for an entire 4096-token pass (~190 ms).
        // Sarathi-Serve chunked prefill (budget=256) caps every step at <= 256 tokens (~17.5 ms).
        constexpr double base_ms = 6.0;
        constexpr double per_tok_ms = 0.045;
        std::vector<double> mono_tbts;
        std::vector<double> chunk_tbts;

        // Monolithic baseline
        for (int step = 0; step < 160; ++step) {
            double dt = base_ms + per_tok_ms * 8.0;  // 8 decode tokens
            if (step % 20 == 5) {
                // Monolithic 4096-token prefill stalls ongoing decodes
                dt += base_ms + per_tok_ms * 4096.0;
            }
            mono_tbts.push_back(dt);
        }

        // Chunked prefill with ChunkedPrefillBatcher (budget = 256)
        std::vector<ChunkedPrefillBatcher::SequenceWork> sim_work;
        for (int s = 0; s < 8; ++s) {
            sim_work.push_back({s, std::vector<int32_t>(160, 7), 0, 512, true});
        }
        int next_p_seq = 8;
        for (int step = 0; step < 160; ++step) {
            if (step % 20 == 5) {
                sim_work.push_back({next_p_seq++, std::vector<int32_t>(4096, 9), 0, 0, false});
            }
            auto plan = batcher.plan_step(sim_work, 256);
            // Keep newly completed prefills out of the decode stream count for apples-to-apples TBT
            for (int32_t sid : plan.completed_prefill_seqs) {
                for (auto & sw : sim_work) {
                    if (sw.seq_id == sid) sw.cursor = sw.pending_tokens.size();
                }
            }
            const double dt = base_ms + per_tok_ms * static_cast<double>(plan.tokens.size());
            chunk_tbts.push_back(dt);
        }

        monolithic_p99_tbt_ms = percentile(mono_tbts, 0.99);
        chunked_p99_tbt_ms = percentile(chunk_tbts, 0.99);
        tbt_reduction_pct = 100.0 * (1.0 - chunked_p99_tbt_ms / monolithic_p99_tbt_ms);
        assert(tbt_reduction_pct > 75.0);
    }

    // ========================================================================
    // 3. BitsetSlotAllocator + ContinuousBatchScheduler
    // ========================================================================
    double continuous_throughput_gain = 0.0;
    uint64_t sched_preemptions = 0;
    uint64_t sched_ooms = 0;
    {
        // BitsetSlotAllocator exhaustive 64-slot test
        BitsetSlotAllocator alloc(64);
        assert(alloc.capacity() == 64 && alloc.free_count() == 64 && alloc.active_count() == 0);
        for (int32_t i = 0; i < 64; ++i) {
            assert(alloc.allocate() == i);
        }
        assert(alloc.allocate() == -1);
        assert(alloc.active_count() == 64 && alloc.free_count() == 0);
        assert(alloc.release(17) && !alloc.release(17));  // double-free rejected
        assert(alloc.release(5));
        assert(alloc.allocate() == 5);   // lowest freed slot reused first
        assert(alloc.allocate() == 17);
        assert(alloc.allocate() == -1);

        // SJF + Preemption-to-coarse-KV under tight KV budget (0 OOMs)
        ContinuousBatchScheduler tight_sched(/*max_slots=*/8, /*kv_budget=*/1200, /*aging_weight=*/2.0);
        for (uint64_t i = 0; i < 12; ++i) {
            ContinuousBatchScheduler::Request req;
            req.req_id = i + 1;
            req.prompt_len = (i % 3 == 0) ? 400 : 180;
            req.max_new_tokens = (i % 3 == 0) ? 80 : 30;
            tight_sched.enqueue(req);
        }
        tight_sched.admit();
        // Verify shortest jobs were admitted first (SJF)
        bool saw_short = false;
        for (const auto & r : tight_sched.active_requests()) {
            if (r.prompt_len == 180) saw_short = true;
        }
        assert(saw_short);

        uint64_t cb_calls = 0;
        int guard = 0;
        while (!tight_sched.empty() && guard++ < 5000) {
            tight_sched.step([&](int32_t seq_id, uint64_t, int32_t kv_toks) {
                assert(seq_id >= 0 && kv_toks > 0);
                cb_calls += 1;
            });
            assert(tight_sched.live_kv_tokens() <= tight_sched.kv_budget());
        }
        assert(tight_sched.empty());
        assert(tight_sched.stats().completed == 12);
        assert(tight_sched.stats().oom_events == 0);
        assert(cb_calls > 0 && cb_calls == tight_sched.stats().preemptions);
        sched_preemptions = tight_sched.stats().preemptions;
        sched_ooms = tight_sched.stats().oom_events;

        // Throughput benchmark: Continuous batching (16 slots) vs Synchronous batching (16 slots)
        // Mixed workload: 64 requests with bimodal output lengths (16 tokens vs 256 tokens).
        // Sync batching wastes all 15 finished slots waiting for the slowest 256-token request in each wave.
        std::vector<int32_t> out_lens(64);
        for (size_t i = 0; i < out_lens.size(); ++i) {
            out_lens[i] = (i % 8 == 0) ? 256 : 16;
        }
        const int64_t total_gen_tokens = std::accumulate(out_lens.begin(), out_lens.end(), int64_t{0});

        // Synchronous static batching steps (batch_size = 16 -> 4 waves, each wave takes max(out_len) = 256)
        int64_t sync_steps = 0;
        for (size_t wave = 0; wave < out_lens.size(); wave += 16) {
            int32_t wave_max = 0;
            for (size_t j = wave; j < std::min(wave + 16, out_lens.size()); ++j) {
                wave_max = std::max(wave_max, out_lens[j]);
            }
            sync_steps += wave_max;
        }

        // Continuous batching with zero-stall slot recycling
        ContinuousBatchScheduler cont_sched(/*max_slots=*/16, /*kv_budget=*/65536, /*aging_weight=*/1.0);
        for (size_t i = 0; i < out_lens.size(); ++i) {
            ContinuousBatchScheduler::Request req;
            req.req_id = i + 1;
            req.prompt_len = 64;
            req.max_new_tokens = out_lens[i];
            cont_sched.enqueue(req);
        }
        cont_sched.admit();
        int64_t cont_steps = 0;
        while (!cont_sched.empty()) {
            cont_sched.step();
            cont_steps += 1;
        }
        assert(cont_sched.stats().completed == 64);
        const double sync_tps = static_cast<double>(total_gen_tokens) / static_cast<double>(sync_steps);
        const double cont_tps = static_cast<double>(total_gen_tokens) / static_cast<double>(cont_steps);
        continuous_throughput_gain = cont_tps / sync_tps;
        assert(continuous_throughput_gain > 3.0);
    }

    // ========================================================================
    // 4. KvExtentCompactor: contiguous layout + >50% fewer seq_add shifts
    // ========================================================================
    uint64_t eager_shifts = 0;
    uint64_t lazy_shifts = 0;
    double shift_reduction_pct = 0.0;
    {
        // Correctness check
        KvExtentCompactor comp(/*pool_capacity=*/2048, /*tau=*/0.25);
        assert(comp.allocate_extent(0, 0, 200) == 0);
        assert(comp.allocate_extent(1, 0, 100) == 200);
        assert(comp.allocate_extent(2, 0, 300) == 300);
        assert(comp.allocate_extent(3, 0, 400) == 600);
        assert(comp.is_contiguous());

        // Remove seq 1 (100 tokens -> F = 100/1000 = 0.10 < 0.25): lazy compact skips!
        assert(comp.remove_extent(1));
        assert(comp.fragmentation() < 0.25);
        auto skipped_ops = comp.compact();
        assert(skipped_ops.empty());
        assert(comp.stats().skipped_compactions == 1);

        // Remove seq 2 (300 tokens -> F = 400/1000 = 0.40 >= 0.25): compacts with minimal displacement!
        assert(comp.remove_extent(2));
        assert(comp.fragmentation() >= 0.25);
        auto ops = comp.compact();
        // Only seq 3 moves (from 600 -> 200, delta = -400); seq 0 stays at 0 (0 ops for seq 0!)
        assert(ops.size() == 1);
        assert(ops[0].seq_id == 3 && ops[0].delta == -400 &&
               ops[0].old_phys_start == 600 && ops[0].new_phys_start == 200);
        assert(comp.is_contiguous());
        assert(comp.high_water_mark() == 600 && comp.live_tokens() == 600);

        // Workload benchmark: 200 churn cycles (allocate/remove) comparing eager vs lazy (tau=0.25)
        KvExtentCompactor eager(/*pool_capacity=*/4096, /*tau=*/0.0);
        KvExtentCompactor lazy(/*pool_capacity=*/4096, /*tau=*/0.25);
        std::mt19937 rng(123);
        std::uniform_int_distribution<int32_t> len_dist(64, 192);
        std::vector<int32_t> live_ids;
        int32_t next_id = 0;

        for (int step = 0; step < 200; ++step) {
            if (live_ids.size() < 12) {
                const int32_t len = len_dist(rng);
                const int32_t id = next_id++;
                const int32_t p_e = eager.allocate_extent(id, 0, len);
                const int32_t p_l = lazy.allocate_extent(id, 0, len);
                assert(p_e >= 0 && p_l >= 0);
                live_ids.push_back(id);
            } else {
                // Remove a non-tail extent to create realistic internal fragmentation
                const size_t idx = rng() % (live_ids.size() - 1);
                const int32_t id = live_ids[idx];
                live_ids.erase(live_ids.begin() + static_cast<std::ptrdiff_t>(idx));
                assert(eager.remove_extent(id));
                assert(lazy.remove_extent(id));
                eager.compact(/*force=*/true);
                lazy.compact(/*force=*/false);
            }
        }
        // Final compaction verifies exact contiguous layout
        lazy.compact(/*force=*/true);
        assert(lazy.is_contiguous());
        assert(eager.is_contiguous());
        assert(lazy.live_tokens() == eager.live_tokens());

        eager_shifts = eager.stats().shift_ops;
        lazy_shifts = lazy.stats().shift_ops;
        shift_reduction_pct = 100.0 * (1.0 - static_cast<double>(lazy_shifts) / static_cast<double>(eager_shifts));
        assert(shift_reduction_pct > 50.0);
    }

    // Emit machine-readable JSON summary
    std::cout << "{"
              << "\"radix_hit_rate\":" << radix_hit_rate << ","
              << "\"radix_token_savings\":" << radix_token_savings << ","
              << "\"radix_lookup_us\":" << radix_lookup_us << ","
              << "\"monolithic_p99_tbt_ms\":" << monolithic_p99_tbt_ms << ","
              << "\"chunked_p99_tbt_ms\":" << chunked_p99_tbt_ms << ","
              << "\"tbt_reduction_pct\":" << tbt_reduction_pct << ","
              << "\"continuous_throughput_gain\":" << continuous_throughput_gain << ","
              << "\"sched_preemptions\":" << sched_preemptions << ","
              << "\"sched_ooms\":" << sched_ooms << ","
              << "\"eager_shifts\":" << eager_shifts << ","
              << "\"lazy_shifts\":" << lazy_shifts << ","
              << "\"shift_reduction_pct\":" << shift_reduction_pct
              << "}\n";
    return 0;
}
"""


@pytest.fixture(scope="module")
def kv_scheduler_metrics() -> dict:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        src_file = tmp / "test_kv_scheduler.cpp"
        bin_file = tmp / "test_kv_scheduler"
        src_file.write_text(CPP_HARNESS, encoding="utf-8")

        compile_cmd = [
            "g++",
            "-std=c++17",
            "-O3",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{SRC_DIR}",
            str(src_file),
            "-o",
            str(bin_file),
        ]
        comp = subprocess.run(compile_cmd, capture_output=True, text=True, check=False)
        assert comp.returncode == 0, f"g++ failed:\nSTDOUT:\n{comp.stdout}\nSTDERR:\n{comp.stderr}"

        run = subprocess.run([str(bin_file)], capture_output=True, text=True, check=False)
        assert run.returncode == 0, f"binary failed:\nSTDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}"
        return json.loads(run.stdout.strip())


def test_radix_prefix_tree_invariants_and_benchmark(kv_scheduler_metrics: dict) -> None:
    assert kv_scheduler_metrics["radix_hit_rate"] > 0.95
    assert kv_scheduler_metrics["radix_token_savings"] > 0.70
    assert kv_scheduler_metrics["radix_lookup_us"] >= 0.0


def test_chunked_prefill_batcher_invariants_and_tbt(kv_scheduler_metrics: dict) -> None:
    assert kv_scheduler_metrics["tbt_reduction_pct"] > 75.0
    assert kv_scheduler_metrics["chunked_p99_tbt_ms"] < kv_scheduler_metrics["monolithic_p99_tbt_ms"]


def test_continuous_batch_scheduler_and_bitset_allocator(kv_scheduler_metrics: dict) -> None:
    assert kv_scheduler_metrics["sched_ooms"] == 0
    assert kv_scheduler_metrics["sched_preemptions"] > 0
    assert kv_scheduler_metrics["continuous_throughput_gain"] > 3.0


def test_kv_extent_compactor_invariants_and_shift_reduction(kv_scheduler_metrics: dict) -> None:
    assert kv_scheduler_metrics["shift_reduction_pct"] > 50.0
    assert kv_scheduler_metrics["lazy_shifts"] < kv_scheduler_metrics["eager_shifts"]


def test_photon_cli_opt_in_flags_backward_compatible(monkeypatch: pytest.MonkeyPatch) -> None:
    py_compile.compile(str(REPO_ROOT / "photon.py"), doraise=True)

    # Stub optional runtime deps (gguf, jinja2) if not installed in this environment
    if "gguf" not in sys.modules:
        fake_gguf = types.ModuleType("gguf")
        fake_gguf.GGUFReader = object
        fake_gguf.GGUFWriter = object
        fake_gguf.GGMLQuantizationType = object
        fake_gguf.GGUFValueType = object
        monkeypatch.setitem(sys.modules, "gguf", fake_gguf)
    if "jinja2" not in sys.modules:
        fake_jinja2 = types.ModuleType("jinja2")
        fake_jinja2.TemplateError = Exception
        fake_sandbox = types.ModuleType("jinja2.sandbox")
        fake_sandbox.ImmutableSandboxedEnvironment = object
        monkeypatch.setitem(sys.modules, "jinja2", fake_jinja2)
        monkeypatch.setitem(sys.modules, "jinja2.sandbox", fake_sandbox)

    import photon  # noqa: PLC0415

    captured: dict = {}

    def fake_resolve(*args, **kwargs):
        return {"source": {"path": "dummy.gguf"}}

    def fake_chat_template(path):
        return None

    def fake_chat(*args, **kwargs):
        captured["kwargs"] = kwargs

    monkeypatch.setattr(photon, "resolve", fake_resolve)
    monkeypatch.setattr(photon, "chat_template", fake_chat_template)
    monkeypatch.setattr(photon, "chat", fake_chat)

    # Default invocation (100% backward compatible)
    assert photon.chat_command(["model.photon"]) == 0
    assert captured["kwargs"]["prefix_cache"] is False
    assert captured["kwargs"]["chunk_prefill_size"] == 0

    # Opt-in flags enabled
    assert photon.chat_command(["model.photon", "--prefix-cache", "--chunk-prefill-size", "256"]) == 0
    assert captured["kwargs"]["prefix_cache"] is True
    assert captured["kwargs"]["chunk_prefill_size"] == 256

    # Invalid negative --chunk-prefill-size rejected
    with pytest.raises(SystemExit):
        photon.chat_command(["model.photon", "--chunk-prefill-size", "-1"])
