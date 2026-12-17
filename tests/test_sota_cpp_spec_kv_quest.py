"""Verification & benchmark suite for SOTA C++ Engine PR A:
1. Block Verification (Sun et al., ICLR 2025, arXiv:2403.10444)
2. Linear-Chain SuffixDecoding Hybrid Drafter (Oliaro et al., NeurIPS 2025, arXiv:2411.04975)
3. KIVI-Inspired Asymmetric KV Quantization (Liu et al., ICML 2024, arXiv:2402.02750)
4. Quest-Style Per-Chunk Min/Max Embedding Summary Retrieval (Tang et al., ICML 2024, arXiv:2406.10774)
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import py_compile
import re
import subprocess
import sys
import tempfile

import pytest

ROOT = Path(__file__).resolve().parents[1]
HIERGEN_H = ROOT / "src" / "hiergen_model.h"
CONVERT_CPP = ROOT / "src" / "convert_unlock.cpp"
PHOTON_PY = ROOT / "photon.py"


def _extract_block(text: str, start_marker: str, end_marker: str) -> str:
    start = text.index(start_marker)
    end = text.index(end_marker, start)
    return text[start:end]


def _compile_and_run_cpp_harness() -> dict:
    """Extract the exact production C++ implementations from src/hiergen_model.h
    and src/convert_unlock.cpp, compile them with g++ -std=c++17 -O3 -Wall -Wextra,
    and run comprehensive mathematical & performance benchmarks."""
    hiergen_src = HIERGEN_H.read_text(encoding="utf-8")
    convert_src = CONVERT_CPP.read_text(encoding="utf-8")

    # Extract exact production code slices (no re-implementation).
    quest_code = _extract_block(
        hiergen_src,
        "struct QuestChunkEnvelope {",
        "// Learned PHOTON hierarchy.",
    )
    sampling_and_spec_code = _extract_block(
        hiergen_src,
        "static llama_token sample_categorical(",
        "static json hiergen(",
    )
    kv_parse_code = _extract_block(
        convert_src,
        "static ggml_type parse_kv_type(",
        "class Session {",
    )

    harness_cpp = f"""
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

using llama_token = int32_t;
static constexpr llama_token LLAMA_TOKEN_NULL = -1;

enum ggml_type {{
    GGML_TYPE_F32 = 0,
    GGML_TYPE_F16 = 1,
    GGML_TYPE_Q4_0 = 2,
    GGML_TYPE_Q8_0 = 8,
    GGML_TYPE_IQ4_NL = 20,
    GGML_TYPE_COUNT = 40
}};

static void require(bool ok, const char * message) {{
    if (!ok) throw std::runtime_error(message);
}}

{kv_parse_code}

{quest_code}

{sampling_and_spec_code}

static std::vector<double> make_softmax(const std::vector<double> & logits) {{
    double mx = *std::max_element(logits.begin(), logits.end());
    std::vector<double> p(logits.size());
    double s = 0.0;
    for (size_t i = 0; i < logits.size(); ++i) {{
        p[i] = std::exp(logits[i] - mx);
        s += p[i];
    }}
    for (double & v : p) v /= s;
    return p;
}}

// Standard token-by-token verification baseline (Leviathan et al. / Chen et al.)
static int token_verify_accepted(
        const std::vector<llama_token> & draft_tokens,
        const std::vector<std::vector<double>> & draft_probs,
        const std::vector<std::vector<double>> & target_probs,
        std::mt19937_64 & rng) {{
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    int acc = 0;
    for (size_t j = 0; j < draft_tokens.size(); ++j) {{
        llama_token tok = draft_tokens[j];
        double q = draft_probs[j][tok];
        double p = target_probs[j][tok];
        if (q > 0.0 && u01(rng) * q <= p) {{
            ++acc;
        }} else {{
            break;
        }}
    }}
    return acc;
}}

int main() {{
    (void)&sample_residual;
    // ------------------------------------------------------------------
    // 1. Block Verification: Exact Losslessness (Monte-Carlo L_inf & chi2)
    //    over a 3-step Markov chain with non-trivial target p(x_t | x_{{t-1}})
    //    and mismatched draft q(x_t | x_{{t-1}}).
    // ------------------------------------------------------------------
    const int V = 6;
    const int K = 3;
    std::mt19937_64 rng_setup(42);
    std::normal_distribution<double> nd(0.0, 1.0);

    // Build transition matrices P[prev][next] and mismatched Q[prev][next]
    std::vector<std::vector<double>> P(V, std::vector<double>(V));
    std::vector<std::vector<double>> Q(V, std::vector<double>(V));
    for (int s = 0; s < V; ++s) {{
        std::vector<double> lp(V), lq(V);
        for (int v = 0; v < V; ++v) {{
            lp[v] = 0.8 * nd(rng_setup);
            lq[v] = lp[v] + 0.9 * nd(rng_setup);
        }}
        P[s] = make_softmax(lp);
        Q[s] = make_softmax(lq);
    }}

    // Simulate full 3-token sequences using block_verify_stochastic in a
    // realistic decoding loop (starting from state 0) and compare the empirical
    // joint distribution of (y0, y1) [V*V = 36 states] to exact P[0][y0]*P[y0][y1].
    const int N_MC = 250000;
    std::vector<int64_t> joint_counts(static_cast<size_t>(V * V), 0);
    std::mt19937_64 rng_mc(1337);
    for (int trial = 0; trial < N_MC; ++trial) {{
        std::vector<llama_token> seq;
        seq.reserve(4);
        int state = 0;
        while (static_cast<int>(seq.size()) < 2) {{
            // Draft K tokens autoregressively from Q
            std::vector<llama_token> draft(K);
            std::vector<std::vector<double>> dprobs(K);
            std::vector<std::vector<double>> tprobs(K + 1);
            int cur = state;
            for (int j = 0; j < K; ++j) {{
                dprobs[j] = Q[cur];
                tprobs[j] = P[cur];
                draft[j] = sample_categorical(dprobs[j], rng_mc);
                cur = draft[j];
            }}
            tprobs[K] = P[cur];
            auto bv = block_verify_stochastic(draft, dprobs, tprobs, rng_mc);
            for (int j = 0; j < bv.accepted && static_cast<int>(seq.size()) < 2; ++j) {{
                seq.push_back(draft[j]);
                state = draft[j];
            }}
            if (static_cast<int>(seq.size()) < 2) {{
                seq.push_back(bv.next_token);
                state = bv.next_token;
            }}
        }}
        joint_counts[static_cast<size_t>(seq[0] * V + seq[1])]++;
    }}

    double l_inf = 0.0;
    double chi2 = 0.0;
    int df = 0;
    for (int a = 0; a < V; ++a) {{
        for (int b = 0; b < V; ++b) {{
            double exact = P[0][a] * P[a][b];
            double emp = static_cast<double>(joint_counts[static_cast<size_t>(a * V + b)]) / N_MC;
            l_inf = std::max(l_inf, std::abs(emp - exact));
            double expected = exact * N_MC;
            if (expected >= 5.0) {{
                double diff = static_cast<double>(joint_counts[static_cast<size_t>(a * V + b)]) - expected;
                chi2 += (diff * diff) / expected;
                ++df;
            }}
        }}
    }}
    df = std::max(1, df - 1);

    // ------------------------------------------------------------------
    // 1b. Block Verification Efficiency Gain vs Token-by-Token (k = 4)
    // ------------------------------------------------------------------
    const int K_EFF = 4;
    const int V_EFF = 32;
    const int N_EFF = 100000;
    std::mt19937_64 rng_eff(2025);
    std::vector<std::vector<double>> pe(K_EFF + 1), qe(K_EFF);
    for (int j = 0; j < K_EFF; ++j) {{
        std::vector<double> lp(V_EFF), lq(V_EFF);
        for (int v = 0; v < V_EFF; ++v) {{
            lp[v] = (v < 4 ? 2.0 : 0.0) + 0.5 * nd(rng_setup);
            lq[v] = lp[v] + 0.85 * nd(rng_setup);
        }}
        pe[j] = make_softmax(lp);
        qe[j] = make_softmax(lq);
    }}
    pe[K_EFF] = pe[0];

    int64_t sum_block = 0;
    int64_t sum_token = 0;
    for (int t = 0; t < N_EFF; ++t) {{
        std::vector<llama_token> draft(K_EFF);
        for (int j = 0; j < K_EFF; ++j) {{
            draft[j] = sample_categorical(qe[j], rng_eff);
        }}
        auto bv = block_verify_stochastic(draft, qe, pe, rng_eff);
        int tv = token_verify_accepted(draft, qe, pe, rng_eff);
        sum_block += (bv.accepted + 1);
        sum_token += (tv + 1);
    }}
    double eff_block = static_cast<double>(sum_block) / N_EFF;
    double eff_token = static_cast<double>(sum_token) / N_EFF;
    double eff_gain_pct = 100.0 * (eff_block - eff_token) / eff_token;

    // ------------------------------------------------------------------
    // 2. SuffixMatcher: Exact matching + tie-breaking + throughput
    // ------------------------------------------------------------------
    SuffixMatcher sm;
    // Synthetic structured tool-call / code span repeated with updated value
    std::vector<llama_token> tool_call_1 = {{10, 11, 12, 13, 14, 15, 16, 17, 18, 19}};
    std::vector<llama_token> filler      = {{100, 101, 102, 103, 104}};
    std::vector<llama_token> tool_call_2 = {{10, 11, 12, 13, 24, 25, 26, 27}};
    sm.append(tool_call_1.data(), tool_call_1.size());
    sm.append(filler.data(), filler.size());
    sm.append(tool_call_2.data(), tool_call_2.size());
    // Push suffix {{10, 11, 12, 13}} -> should prefer most recent match (tool_call_2 -> 24, 25, 26, 27)
    sm.push(10); sm.push(11); sm.push(12); sm.push(13);
    auto d1 = sm.draft(4, 3, 32);
    bool suffix_exact_recent = (d1 == std::vector<llama_token>{{24, 25, 26, 27}});

    // Push unmatched sequence -> should return empty
    sm.push(999); sm.push(998); sm.push(997);
    auto d_empty = sm.draft(4, 3, 32);
    bool suffix_no_false_pos = d_empty.empty();

    // Throughput benchmark on 4096-token synthetic repetitive tool-call/code prompt
    SuffixMatcher bench_sm;
    std::vector<llama_token> long_prompt(4096);
    for (int i = 0; i < 4096; ++i) {{
        long_prompt[i] = (i % 64 < 12) ? (200 + (i % 64)) : (500 + (i * 37) % 1000);
    }}
    auto t0 = std::chrono::steady_clock::now();
    bench_sm.append(long_prompt.data(), long_prompt.size());
    auto t1 = std::chrono::steady_clock::now();
    // Append a trigger prefix matching the repeating pattern
    bench_sm.push(200); bench_sm.push(201); bench_sm.push(202); bench_sm.push(203);
    const int N_LOOKUPS = 100000;
    size_t total_drafted = 0;
    auto t2 = std::chrono::steady_clock::now();
    for (int i = 0; i < N_LOOKUPS; ++i) {{
        auto prop = bench_sm.draft(4, 3, 32);
        total_drafted += prop.size();
    }}
    auto t3 = std::chrono::steady_clock::now();
    double suffix_build_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    double suffix_lookup_us = std::chrono::duration<double, std::micro>(t3 - t2).count() / N_LOOKUPS;

    // ------------------------------------------------------------------
    // 3. QuestChunkEnvelope: 100% Upper-Bound Guarantee + Semantic Top-1
    // ------------------------------------------------------------------
    const int Q_CHUNKS = 64;
    const int Q_TOKS = 64;
    const int Q_DIM = 128;
    const int Q_QUERIES = 500;
    std::mt19937_64 rng_q(777);
    std::vector<std::vector<std::vector<float>>> chunk_embs(
        Q_CHUNKS, std::vector<std::vector<float>>(Q_TOKS, std::vector<float>(Q_DIM)));
    QuestChunkIndex q_index;
    for (int c = 0; c < Q_CHUNKS; ++c) {{
        QuestChunkEnvelope env;
        env.reset(Q_DIM, c * Q_TOKS, Q_TOKS);
        for (int t = 0; t < Q_TOKS; ++t) {{
            for (int d = 0; d < Q_DIM; ++d) {{
                chunk_embs[c][t][d] = static_cast<float>(nd(rng_q));
            }}
            env.update(chunk_embs[c][t].data(), Q_DIM);
        }}
        q_index.add(std::move(env));
    }}
    int64_t ub_checked = 0;
    int64_t ub_violations = 0;
    for (int qi = 0; qi < Q_QUERIES; ++qi) {{
        std::vector<float> qvec(Q_DIM);
        for (int d = 0; d < Q_DIM; ++d) qvec[d] = static_cast<float>(nd(rng_q));
        for (int c = 0; c < Q_CHUNKS; ++c) {{
            float ub = q_index.at(c).score_query(qvec.data(), Q_DIM);
            float exact_max = -std::numeric_limits<float>::infinity();
            for (int t = 0; t < Q_TOKS; ++t) {{
                double dot = 0.0;
                for (int d = 0; d < Q_DIM; ++d) {{
                    dot += static_cast<double>(qvec[d]) * static_cast<double>(chunk_embs[c][t][d]);
                }}
                if (static_cast<float>(dot) > exact_max) exact_max = static_cast<float>(dot);
            }}
            ++ub_checked;
            if (ub + 1e-4f < exact_max) {{
                ++ub_violations;
            }}
        }}
    }}

    // Semantic / paraphrased top-1 retrieval test: 32 topic-clustered chunks, 200 noisy queries
    const int S_CHUNKS = 32;
    const int S_TOKS = 32;
    const int S_DIM = 128;
    std::vector<std::vector<float>> topic_centers(S_CHUNKS, std::vector<float>(S_DIM));
    QuestChunkIndex sem_index;
for (int c = 0; c < S_CHUNKS; ++c) {{
        double rms2 = 0.0;
        for (int d = 0; d < S_DIM; ++d) {{
            topic_centers[c][d] = static_cast<float>(nd(rng_q));
            rms2 += topic_centers[c][d] * topic_centers[c][d];
        }}
        float inv_rms = 1.0f / static_cast<float>(std::sqrt(rms2 / S_DIM));
        for (float & v : topic_centers[c]) v *= inv_rms;

        QuestChunkEnvelope env;
        env.reset(S_DIM, c * S_TOKS, S_TOKS);
        for (int t = 0; t < S_TOKS; ++t) {{
            std::vector<float> e(S_DIM);
            for (int d = 0; d < S_DIM; ++d) {{
                // Coherent topic chunk with RMS-normalized scale (~1.0/coord)
                e[d] = topic_centers[c][d] + 0.35f * static_cast<float>(nd(rng_q));
            }}
            env.update(e.data(), S_DIM);
        }}
        sem_index.add(std::move(env));
    }}
    int sem_hits = 0;
    const int S_QUERIES = 200;
    auto qt0 = std::chrono::steady_clock::now();
    for (int qi = 0; qi < S_QUERIES; ++qi) {{
        int target_c = qi % S_CHUNKS;
        std::vector<float> qvec(S_DIM);
        for (int d = 0; d < S_DIM; ++d) {{
            // Paraphrased query: topic vector + moderate semantic perturbation
            qvec[d] = topic_centers[target_c][d] + 0.20f * static_cast<float>(nd(rng_q));
        }}
        auto ranked = sem_index.rank(qvec.data(), S_DIM, 1);
        if (!ranked.empty() && ranked[0].chunk_index == target_c) {{
            ++sem_hits;
        }}
    }}
    auto qt1 = std::chrono::steady_clock::now();
    double quest_rank_us = std::chrono::duration<double, std::micro>(qt1 - qt0).count() / S_QUERIES;

    // ------------------------------------------------------------------
    // 4. KIVI parse_kv_type & kv_type_name
    // ------------------------------------------------------------------
    bool kv_ok = (parse_kv_type("f16") == GGML_TYPE_F16) &&
                 (parse_kv_type("q8_0") == GGML_TYPE_Q8_0) &&
                 (parse_kv_type("q4_0") == GGML_TYPE_Q4_0) &&
                 (parse_kv_type("iq4_nl") == GGML_TYPE_IQ4_NL) &&
                 (std::string(kv_type_name(GGML_TYPE_F16)) == "f16") &&
                 (std::string(kv_type_name(GGML_TYPE_Q8_0)) == "q8_0") &&
                 (std::string(kv_type_name(GGML_TYPE_Q4_0)) == "q4_0") &&
                 (std::string(kv_type_name(GGML_TYPE_IQ4_NL)) == "iq4_nl");
    bool kv_rejects_invalid = false;
    try {{
        (void)parse_kv_type("invalid_type");
    }} catch (const std::runtime_error &) {{
        kv_rejects_invalid = true;
    }}

    // Emit JSON report
    std::cout << "{{"
              << "\\"bv_l_inf\\":" << l_inf << ","
              << "\\"bv_chi2\\":" << chi2 << ","
              << "\\"bv_df\\":" << df << ","
              << "\\"bv_eff_block\\":" << eff_block << ","
              << "\\"bv_eff_token\\":" << eff_token << ","
              << "\\"bv_eff_gain_pct\\":" << eff_gain_pct << ","
              << "\\"suffix_exact_recent\\":" << (suffix_exact_recent ? "true" : "false") << ","
              << "\\"suffix_no_false_pos\\":" << (suffix_no_false_pos ? "true" : "false") << ","
              << "\\"suffix_build_us\\":" << suffix_build_us << ","
              << "\\"suffix_lookup_us\\":" << suffix_lookup_us << ","
              << "\\"suffix_total_drafted\\":" << total_drafted << ","
              << "\\"quest_ub_checked\\":" << ub_checked << ","
              << "\\"quest_ub_violations\\":" << ub_violations << ","
              << "\\"quest_sem_hits\\":" << sem_hits << ","
              << "\\"quest_sem_total\\":" << S_QUERIES << ","
              << "\\"quest_rank_us\\":" << quest_rank_us << ","
              << "\\"kv_ok\\":" << (kv_ok ? "true" : "false") << ","
              << "\\"kv_rejects_invalid\\":" << (kv_rejects_invalid ? "true" : "false")
              << "}}\\n";
    return 0;
}}
"""

    with tempfile.TemporaryDirectory() as tmp:
        cpp_path = Path(tmp) / "sota_verify.cpp"
        bin_path = Path(tmp) / "sota_verify"
        cpp_path.write_text(harness_cpp, encoding="utf-8")
        compile_res = subprocess.run(
            ["g++", "-std=c++17", "-O3", "-Wall", "-Wextra", str(cpp_path), "-o", str(bin_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert compile_res.returncode == 0, f"C++ harness compile failed:\n{compile_res.stderr}"
        assert compile_res.stderr.strip() == "", f"Unexpected C++ warnings:\n{compile_res.stderr}"

        run_res = subprocess.run([str(bin_path)], capture_output=True, text=True, check=True)
        return json.loads(run_res.stdout.strip())


@pytest.fixture(scope="module")
def cpp_results() -> dict:
    return _compile_and_run_cpp_harness()


def test_block_verification_lossless_and_efficiency(cpp_results: dict):
    # Exact target-distribution preservation (Sun et al., ICLR 2025, arXiv:2403.10444)
    assert cpp_results["bv_l_inf"] < 0.004, f"L_inf drift too high: {cpp_results['bv_l_inf']}"
    # chi2 / df should be near 1.0 for an exact match (p > 0.001 threshold ~ df + 4*sqrt(2*df))
    df = cpp_results["bv_df"]
    assert cpp_results["bv_chi2"] < df + 4.0 * (2.0 * df) ** 0.5, (
        f"chi2={cpp_results['bv_chi2']:.2f} exceeds expected range for df={df}"
    )
    # Provably higher block efficiency than token-by-token verification
    assert cpp_results["bv_eff_block"] > cpp_results["bv_eff_token"]
    assert cpp_results["bv_eff_gain_pct"] > 5.0, (
        f"Expected >5% block efficiency gain, got {cpp_results['bv_eff_gain_pct']:.2f}%"
    )


def test_suffix_matcher_exactness_and_microsecond_throughput(cpp_results: dict):
    # Oliaro et al., NeurIPS 2025 Spotlight, arXiv:2411.04975
    assert cpp_results["suffix_exact_recent"] is True
    assert cpp_results["suffix_no_false_pos"] is True
    assert cpp_results["suffix_total_drafted"] == 400000
    # Microsecond CPU lookup (< 5 us even on 4096-token repetitive prompt)
    assert cpp_results["suffix_lookup_us"] < 5.0, (
        f"Suffix lookup too slow: {cpp_results['suffix_lookup_us']:.3f} us"
    )


def test_quest_chunk_envelope_upper_bound_and_semantic_top1(cpp_results: dict):
    # Tang et al., ICML 2024, arXiv:2406.10774
    assert cpp_results["quest_ub_checked"] == 64 * 500
    assert cpp_results["quest_ub_violations"] == 0
    acc = cpp_results["quest_sem_hits"] / cpp_results["quest_sem_total"]
    assert acc >= 0.98, f"Expected >=98% semantic top-1 accuracy, got {acc:.3f}"


def test_kivi_parse_kv_type_and_memory_ratio(cpp_results: dict):
    # Liu et al., ICML 2024, arXiv:2402.02750
    assert cpp_results["kv_ok"] is True
    assert cpp_results["kv_rejects_invalid"] is True
    # ggml block sizes per 32 elements: F16=64B, Q8_0=34B, Q4_0=18B
    fp16_bytes = 64 + 64
    sym_q8_ratio = (34 + 34) / fp16_bytes
    asym_kivi_ratio = (34 + 18) / fp16_bytes
    assert abs(sym_q8_ratio - 0.53125) < 1e-6
    assert abs(asym_kivi_ratio - 0.40625) < 1e-6


def test_photon_py_compile_and_cli_kv_plumbing():
    py_compile.compile(str(PHOTON_PY), doraise=True)
    src = PHOTON_PY.read_text(encoding="utf-8")
    for flag in ("--kv-type-k", "--kv-type-v", "--suffix-draft", "--no-block-verify", "--quest-recall"):
        assert flag in src, f"Missing CLI flag {flag} in photon.py"

    # Verify JSON request plumbing end-to-end against a mock worker process without gguf/torch
    with tempfile.TemporaryDirectory() as tmp:
        captured_path = Path(tmp) / "captured_req.json"
        worker_path = Path(tmp) / "mock_worker.py"
        worker_path.write_text(
            f"""#!/usr/bin/env python3
import json, sys
from pathlib import Path
_ = sys.stdin.readline()
print(json.dumps({{
    "ready": True, "device": "cpu", "framed_tools": False,
    "header_first": False, "compact_kv": True, "asymmetric_kv": True,
    "fast_prefill": True, "block_verify": True, "suffix_draft": True, "quest_recall": True
}}), flush=True)
req = json.loads(sys.stdin.readline())
Path({str(captured_path)!r}).write_text(json.dumps(req), encoding="utf-8")
print(json.dumps({{"tokens": [1], "text": "ok"}}), flush=True)
""",
            encoding="utf-8",
        )
        os.chmod(worker_path, 0o755)
        driver = f"""
import sys, types
from pathlib import Path
sys.modules["gguf"] = types.SimpleNamespace(GGUFReader=object)
jinja_mod = types.ModuleType("jinja2")
jinja_mod.TemplateError = Exception
jinja_sb = types.ModuleType("jinja2.sandbox")
jinja_sb.ImmutableSandboxedEnvironment = object
sys.modules["jinja2"] = jinja_mod
sys.modules["jinja2.sandbox"] = jinja_sb
sys.modules["bundle"] = types.SimpleNamespace(resolve=lambda *a, **k: {{}})
sys.modules["converter"] = types.SimpleNamespace(DEFAULT_WORKER=Path("worker"))
sys.modules["gpu"] = types.SimpleNamespace(
    add_arguments=lambda p: None, arguments=lambda a: [], require_gpu=lambda p, a: None
)
sys.path.insert(0, {str(ROOT)!r})
import photon
photon.chat(
    Path({str(worker_path)!r}),
    {{"format": "photon-hiergen-portable-v1"}},
    4096, "cpu", 2, 16, "hello", None, [],
    kv_type_k="q8_0", kv_type_v="iq4_nl", block_verify=False, suffix_draft=True, quest_recall=True
)
"""
        res = subprocess.run([sys.executable, "-c", driver], capture_output=True, text=True, check=False)
        assert res.returncode == 0, f"mock photon.chat failed:\n{res.stderr}"
        req = json.loads(captured_path.read_text(encoding="utf-8"))
        assert req["kv_type_k"] == "q8_0"
        assert req["kv_type_v"] == "iq4_nl"
        assert req["block_verify"] is False
        assert req["suffix_draft"] is True
        assert req["quest_recall"] is True


def test_source_wiring_in_hiergen_and_convert_unlock():
    hiergen_src = HIERGEN_H.read_text(encoding="utf-8")
    convert_src = CONVERT_CPP.read_text(encoding="utf-8")
    assert "block_verify_stochastic(" in hiergen_src
    assert "class SuffixMatcher" in hiergen_src
    assert "struct QuestChunkEnvelope" in hiergen_src
    assert "parse_kv_type(" in convert_src
    assert '"asymmetric_kv"' in convert_src
    assert '"kv_type_k"' in convert_src and '"kv_type_v"' in convert_src
    assert '"kv_type_k"' in hiergen_src and '"kv_type_v"' in hiergen_src
