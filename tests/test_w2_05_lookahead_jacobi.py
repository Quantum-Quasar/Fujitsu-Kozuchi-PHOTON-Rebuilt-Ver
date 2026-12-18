import os
import subprocess
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
HEADER = REPO_ROOT / "src" / "photon_lookahead_jacobi.h"

CPP_HARNESS = r"""
#include <cassert>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <random>
#include <vector>
#include "photon_lookahead_jacobi.h"

using namespace photon::lookahead;

// Deterministic context-dependent oracle model (simulating exact target LLM argmax).
// Combines structured repeating motifs (like JSON/code/RAG copy spans) + trigram hash.
struct SyntheticTargetOracle {
    int vocab_size = 256;
    std::vector<int32_t> structured_doc;

    SyntheticTargetOracle() {
        // Build a structured code/JSON-like token stream with repeating patterns
        const int motif1[] = {10, 20, 30, 40, 50, 60, 70, 80};
        const int motif2[] = {15, 25, 35, 45, 55, 65, 75, 85};
        for (int rep = 0; rep < 32; ++rep) {
            const int* m = (rep % 2 == 0) ? motif1 : motif2;
            for (int i = 0; i < 8; ++i) structured_doc.push_back(m[i]);
            structured_doc.push_back(100 + (rep % 5));
        }
    }

    int32_t predict_next(const std::vector<int32_t>& prefix) const {
        if (prefix.empty()) return 10;
        // Exact suffix match against structured_doc (length 2..4)
        for (int len = 4; len >= 2; --len) {
            if (static_cast<int>(prefix.size()) < len) continue;
            for (size_t i = 0; i + len < structured_doc.size(); ++i) {
                bool ok = true;
                for (int j = 0; j < len; ++j) {
                    if (structured_doc[i + j] != prefix[prefix.size() - len + j]) {
                        ok = false;
                        break;
                    }
                }
                if (ok) return structured_doc[i + len];
            }
        }
        // Fallback deterministic trigram hash
        uint64_t h = 1469598103934665603ULL;
        size_t start = prefix.size() > 3 ? prefix.size() - 3 : 0;
        for (size_t i = start; i < prefix.size(); ++i) {
            h ^= static_cast<uint64_t>(prefix[i] + 1);
            h *= 1099511628211ULL;
        }
        return static_cast<int32_t>(h % static_cast<uint64_t>(vocab_size));
    }
};

// Evaluate a LookaheadBatch against the oracle respecting the exact 2D causal mask!
std::vector<int32_t> eval_batch_with_oracle(
    const SyntheticTargetOracle& oracle,
    const std::vector<int32_t>& committed_prefix,
    const LookaheadBatch& batch) {
    const int T = static_cast<int>(batch.tokens.size());
    std::vector<int32_t> argmax_out(T, 0);
    for (int q = 0; q < T; ++q) {
        std::vector<int32_t> eff_prefix = committed_prefix;
        for (int k = 0; k < T; ++k) {
            if (batch.attn_mask[static_cast<size_t>(q) * T + k]) {
                eff_prefix.push_back(batch.tokens[k]);
            }
        }
        argmax_out[q] = oracle.predict_next(eff_prefix);
    }
    return argmax_out;
}

int main() {
    SyntheticTargetOracle oracle;

    // 1. Test 100% exact lossless greedy equivalence on structured workload
    std::vector<int32_t> prompt(oracle.structured_doc.begin(), oracle.structured_doc.begin() + 48);
    const int gen_len = 160;

    // Autoregressive baseline
    std::vector<int32_t> ar_seq = prompt;
    for (int i = 0; i < gen_len; ++i) {
        ar_seq.push_back(oracle.predict_next(ar_seq));
    }

    // Lookahead Decoding
    LookaheadConfig cfg;
    cfg.n_gram = 5;
    cfg.window_size = 7;
    cfg.max_verify_grams = 7;
    LookaheadDecoder dec(cfg);
    dec.reset(prompt);

    std::vector<int32_t> la_seq = prompt;
    // Pop last token to pass as current_token at base_pos = prompt.size() - 1
    int32_t cur_tok = la_seq.back();
    la_seq.pop_back();

    auto t0 = std::chrono::steady_clock::now();
    while (static_cast<int>(la_seq.size() + 1 - prompt.size()) < gen_len) {
        auto batch = dec.build_step_batch(cur_tok, static_cast<int32_t>(la_seq.size()));
        auto argmax_toks = eval_batch_with_oracle(oracle, la_seq, batch);
        auto accepted = dec.step_greedy(batch, argmax_toks);

        // Commit cur_tok, then accepted[0..accepted.size()-2]; new cur_tok = accepted.back()
        la_seq.push_back(cur_tok);
        for (size_t i = 0; i + 1 < accepted.size(); ++i) {
            la_seq.push_back(accepted[i]);
        }
        cur_tok = accepted.back();
    }
    la_seq.push_back(cur_tok);
    la_seq.resize(prompt.size() + gen_len);
    auto t1 = std::chrono::steady_clock::now();

    assert(la_seq == ar_seq);
    double mean_tps = dec.stats().mean_tokens_per_step();
    assert(mean_tps > 2.0);

    // 2. Test 100% exact lossless greedy equivalence on random non-repeating workload
    std::vector<int32_t> rand_prompt = {1, 7, 13, 19, 23, 29, 31, 37};
    std::vector<int32_t> ar_rand = rand_prompt;
    for (int i = 0; i < 64; ++i) ar_rand.push_back(oracle.predict_next(ar_rand));

    LookaheadDecoder dec_rand(cfg);
    dec_rand.reset(rand_prompt);
    std::vector<int32_t> la_rand = rand_prompt;
    int32_t rcur = la_rand.back();
    la_rand.pop_back();
    while (static_cast<int>(la_rand.size() + 1 - rand_prompt.size()) < 64) {
        auto batch = dec_rand.build_step_batch(rcur, static_cast<int32_t>(la_rand.size()));
        auto argmax_toks = eval_batch_with_oracle(oracle, la_rand, batch);
        auto accepted = dec_rand.step_greedy(batch, argmax_toks);
        la_rand.push_back(rcur);
        for (size_t i = 0; i + 1 < accepted.size(); ++i) la_rand.push_back(accepted[i]);
        rcur = accepted.back();
    }
    la_rand.push_back(rcur);
    la_rand.resize(rand_prompt.size() + 64);
    assert(la_rand == ar_rand);

    // 3. Microbenchmark build_step_batch + step_greedy overhead (10,000 steps)
    auto m0 = std::chrono::steady_clock::now();
    std::vector<int32_t> dummy_argmax;
    for (int it = 0; it < 10000; ++it) {
        auto b = dec.build_step_batch(10, 128);
        dummy_argmax.assign(b.tokens.size(), 20);
        auto acc = dec.step_greedy(b, dummy_argmax);
        (void)acc;
    }
    auto m1 = std::chrono::steady_clock::now();
    double us_per_step = std::chrono::duration<double, std::micro>(m1 - m0).count() / 10000.0;

    std::cout << "EXACT_MATCH=1"
              << " STRUCTURED_STEPS=" << dec.stats().total_steps
              << " AR_STEPS=" << gen_len
              << " MEAN_TOKENS_PER_STEP=" << mean_tps
              << " VERIFY_HITS=" << dec.stats().total_verify_hits
              << " POOL_KEYS=" << dec.pool().num_keys()
              << " OVERHEAD_US_PER_STEP=" << us_per_step
              << " ELAPSED_MS=" << std::chrono::duration<double, std::milli>(t1 - t0).count()
              << "\n";
    return 0;
}
"""


def test_lookahead_jacobi_cpp_exact_and_benchmark():
    assert HEADER.exists()
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "test_lookahead.cpp"
        exe = Path(tmp) / "test_lookahead"
        src.write_text(CPP_HARNESS)
        cmd = [
            "g++",
            "-std=c++17",
            "-O3",
            "-march=native",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{REPO_ROOT / 'src'}",
            str(src),
            "-o",
            str(exe),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        assert res.stderr == ""
        run = subprocess.run([str(exe)], capture_output=True, text=True, check=True)
        out = run.stdout.strip()
        assert "EXACT_MATCH=1" in out
        print(out)
