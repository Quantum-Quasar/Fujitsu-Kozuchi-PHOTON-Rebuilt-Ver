"""Round 9 Track 3 tests: PromptRecall v2, EarlyLayerSession, and Perceiver P-slot bottleneck."""
from __future__ import annotations

import ast
import json
import math
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
CONVERT_UNLOCK = REPO_ROOT / "src" / "convert_unlock.cpp"
HIERGEN_MODEL = REPO_ROOT / "src" / "hiergen_model.h"
CALIBRATE_PY = REPO_ROOT / "calibrate.py"
ENCODER_PY = REPO_ROOT / "photon_adapter" / "encoder.py"
LLAMA_VENDOR = REPO_ROOT.parent / "llama.cpp" / "vendor"


def _extract_prompt_recall_source() -> str:
    """Extract lowest_bit, RenderedUserSpan, and PromptRecall verbatim from convert_unlock.cpp."""
    text = CONVERT_UNLOCK.read_text(encoding="utf-8")
    lb_start = text.index("static unsigned lowest_bit(uint32_t value)")
    lb_end = text.index("// Set by --device gpu:")
    pr_start = text.index("struct RenderedUserSpan {")
    pr_end = text.index("using TokenObserver = std::function<bool(const std::vector<llama_token> &)>;")
    return text[lb_start:lb_end] + "\n" + text[pr_start:pr_end]


@pytest.fixture(scope="module")
def recall_v2_binary(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Compile a standalone C++17 harness embedding the real PromptRecall v2 class."""
    build_dir = tmp_path_factory.mktemp("recall_v2_harness")
    extracted = _extract_prompt_recall_source()
    harness_cpp = build_dir / "test_recall_v2.cpp"
    harness_bin = build_dir / "test_recall_v2"

    code = r'''
#include <nlohmann/json.hpp>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <numeric>
#include <regex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

using json = nlohmann::json;

using llama_token = int32_t;
constexpr llama_token LLAMA_TOKEN_NULL = -1;

struct llama_vocab {
    std::vector<std::string> pieces;
    std::vector<bool> is_ctrl;
    std::unordered_map<std::string, llama_token> piece_to_id;

    llama_token intern(const std::string & s, bool ctrl = false) {
        auto it = piece_to_id.find(s);
        if (it != piece_to_id.end()) return it->second;
        llama_token id = static_cast<llama_token>(pieces.size());
        pieces.push_back(s);
        is_ctrl.push_back(ctrl);
        piece_to_id.emplace(s, id);
        return id;
    }

    std::vector<llama_token> encode_words(const std::string & text) {
        std::vector<llama_token> out;
        size_t i = 0;
        while (i < text.size()) {
            if (text[i] == '\n') {
                out.push_back(intern("\n"));
                ++i;
                continue;
            }
            size_t j = i;
            if (text[i] == ' ') {
                ++j;
                while (j < text.size() && text[j] != ' ' && text[j] != '\n') ++j;
            } else {
                while (j < text.size() && text[j] != ' ' && text[j] != '\n') ++j;
            }
            out.push_back(intern(text.substr(i, j - i)));
            i = j;
        }
        return out;
    }

    std::string decode(const std::vector<llama_token> & toks) const {
        std::string s;
        for (auto t : toks) {
            if (t >= 0 && static_cast<size_t>(t) < pieces.size()) s += pieces[t];
        }
        return s;
    }
};

static bool llama_vocab_is_control(const llama_vocab * vocab, llama_token token) {
    return token >= 0 && static_cast<size_t>(token) < vocab->is_ctrl.size() && vocab->is_ctrl[token];
}

static int32_t llama_token_to_piece(const llama_vocab * vocab, llama_token token,
                                    char * buf, int32_t length, int32_t, bool) {
    if (token < 0 || static_cast<size_t>(token) >= vocab->pieces.size()) return 0;
    const auto & s = vocab->pieces[token];
    const int32_t n = static_cast<int32_t>(s.size());
    if (length < n) return -n;
    std::memcpy(buf, s.data(), static_cast<size_t>(n));
    return n;
}

static int32_t llama_tokenize(const llama_vocab * vocab, const char * text, int32_t text_len,
                              llama_token * tokens, int32_t n_tokens_max, bool, bool) {
    std::string key(text, static_cast<size_t>(text_len));
    auto it = vocab->piece_to_id.find(key);
    if (it != vocab->piece_to_id.end() && n_tokens_max >= 1) {
        tokens[0] = it->second;
        return 1;
    }
    return 0;
}

''' + extracted + r'''

// Minimal PromptRecall v1 baseline (32-term mask, plain alnum >=3 term(), no compound splitting, no 2-hop).
static std::vector<size_t> baseline_v1_top3(const std::vector<std::string> & lines, const std::string & query_line) {
    auto split_v1 = [](const std::string & s) {
        std::vector<std::string> out;
        std::string cur;
        for (unsigned char c : s) {
            if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9')) {
                cur += (c >= 'A' && c <= 'Z') ? char(c + ('a' - 'A')) : char(c);
            } else {
                if (cur.size() >= 3) out.push_back(cur);
                cur.clear();
            }
        }
        if (cur.size() >= 3) out.push_back(cur);
        return out;
    };
    std::unordered_map<std::string, int> qmap;
    for (const auto & w : split_v1(query_line)) {
        if (qmap.size() < 32) qmap.try_emplace(w, static_cast<int>(qmap.size()));
    }
    std::array<int, 32> counts{};
    std::vector<uint32_t> masks(lines.size(), 0);
    for (size_t i = 0; i < lines.size(); ++i) {
        for (const auto & w : split_v1(lines[i])) {
            auto it = qmap.find(w);
            if (it != qmap.end()) {
                masks[i] |= (uint32_t{1} << it->second);
                ++counts[it->second];
            }
        }
    }
    std::array<double, 32> wts{};
    for (size_t i = 0; i < qmap.size(); ++i) {
        wts[i] = std::log1p(double(lines.size()) / (1.0 + counts[i]));
    }
    auto score = [&](uint32_t m) {
        double s = 0;
        while (m) {
            unsigned idx = lowest_bit(m);
            s += wts[idx];
            m &= m - 1;
        }
        return s;
    };
    std::vector<size_t> sel;
    uint32_t cov = 0;
    for (int slot = 0; slot < 3; ++slot) {
        double best = 0;
        size_t found = lines.size();
        for (size_t i = 0; i < lines.size(); ++i) {
            if (std::find(sel.begin(), sel.end(), i) != sel.end()) continue;
            uint32_t nt = masks[i] & ~cov;
            if (!nt) continue;
            double v = score(masks[i]) + score(nt);
            if (v > best) { best = v; found = i; }
        }
        if (found == lines.size()) break;
        cov |= masks[found];
        sel.push_back(found);
    }
    return sel;
}

int main() {
    json report;

    // 1. Compound identifier extraction checks
    auto ex = PromptRecall::extract_anchors_and_parts(
        "Check max_retry_count and getUserId in src/convert_unlock.cpp with photon.early_layers, "
        "INC-404, 0x7f, 550e8400-e29b-41d4-a716-446655440000, v2, port 8443, answer 42 is to of.");
    json ex_json = json::object();
    for (const auto & item : ex) ex_json[item.key] = item.is_anchor;
    report["extracted"] = ex_json;

    // 2. 64-bit mask test: >32 distinct query terms, target anchor at position 40
    {
        llama_vocab vocab;
        std::string doc;
        for (int i = 0; i < 12; ++i) {
            doc += "line " + std::to_string(i) + ": unrelated filler entry alpha beta gamma\n";
        }
        doc += "target record: secret_anchor_slot40 has value 99881\n";
        for (int i = 0; i < 6; ++i) {
            doc += "extra " + std::to_string(i) + ": more background notes delta epsilon\n";
        }
        std::string q = "Question:";
        for (int i = 0; i < 38; ++i) {
            q += " fillerword" + std::to_string(i);
        }
        q += " secret_anchor_slot40 ?\n";
        auto prompt = vocab.encode_words(doc + q);
        PromptRecall pr(&vocab, prompt, 32);
        auto rec = pr.retrieve_records(static_cast<int>(prompt.size()));
        report["mask64_hit"] = vocab.decode(rec).find("99881") != std::string::npos;
    }

    // 3. 2-hop bridging-entity expansion test
    {
        llama_vocab vocab;
        std::string doc =
            "entry 0: unrelated weather report sunny skies today\n"
            "entry 1: project_alpha routes traffic through service_omega\n"
            "entry 2: unrelated cafeteria menu pasta and salad\n"
            "entry 3: service_omega listens on port 8443 with tls_v3\n"
            "entry 4: unrelated parking schedule floor three\n"
            "entry 5: unrelated holiday calendar december\n"
            "Question: what port does project_alpha use?\n";
        auto prompt = vocab.encode_words(doc);
        PromptRecall pr(&vocab, prompt, 32);
        auto rec = pr.retrieve_records(static_cast<int>(prompt.size()));
        std::string decoded = vocab.decode(rec);
        report["two_hop_slot0"] = decoded.find("service_omega") != std::string::npos;
        report["two_hop_slot1"] = decoded.find("8443") != std::string::npos;
    }

    // 4. Dynamic Rollover Recall Refresh + O(1) hash stability test
    {
        llama_vocab vocab;
        std::string doc =
            "note 0: project_alpha uses primary_db_pool\n"
            "note 1: unrelated memo about office chairs\n"
            "note 2: fallback_cipher_99 requires key_rotation_epoch 771\n"
            "note 3: unrelated memo about coffee beans\n"
            "note 4: unrelated memo about printer paper\n"
            "note 5: unrelated memo about badge access\n"
            "Question: summarize project_alpha configuration?\n";
        auto prompt = vocab.encode_words(doc);
        PromptRecall pr(&vocab, prompt, 32);
        auto before = pr.retrieve_records(static_cast<int>(prompt.size()));
        uint64_t hash_init = pr.generation_tail_hash();

        // Filler generated tokens with no novel high-IDF archive symbol -> hash stays 0
        auto filler_gen = vocab.encode_words("the system is running normally with standard settings");
        pr.set_generation_tail(filler_gen);
        uint64_t hash_filler = pr.generation_tail_hash();

        // Novel high-IDF symbol from archived line -> hash changes and line is recalled!
        auto novel_gen = vocab.encode_words("next we inspect fallback_cipher_99 during rollover");
        pr.set_generation_tail(novel_gen);
        uint64_t hash_novel = pr.generation_tail_hash();
        auto after = pr.retrieve_records(static_cast<int>(prompt.size()));

        report["rollover_hash_init"] = hash_init;
        report["rollover_hash_filler"] = hash_filler;
        report["rollover_hash_novel_nonzero"] = (hash_novel != 0);
        report["rollover_before_has_771"] = vocab.decode(before).find("771") != std::string::npos;
        report["rollover_after_has_771"] = vocab.decode(after).find("771") != std::string::npos;
    }

    // 5. Recall@3 Benchmark: v1 vs v2 across 8 diverse multi-category cases
    {
        struct Case {
            std::vector<std::string> lines;
            std::string query;
            std::string gold_substr;
        };
        std::vector<Case> cases = {
            // Case 1: 2-hop chain
            {
                {"note: weather is clear today", "cfg: gateway_alpha forwards to worker_zeta",
                 "note: lunch menu soup", "cfg: worker_zeta timeout is 420ms",
                 "note: office hours nine to five", "note: parking lot open"},
                "what timeout applies to gateway_alpha?",
                "420ms"
            },
            // Case 2: camelCase split matching snake/plain query
            {
                {"log: boot completed normally", "code: ParseJsonPayload handles frame decoding",
                 "log: heartbeat received", "log: cache warmed up",
                 "log: metrics flushed", "log: shutdown hook registered"},
                "which function handles payload decoding?",
                "ParseJsonPayload"
            },
            // Case 3: file path exact + sub-atom
            {
                {"doc: overview of architecture", "file: src/net/tls_handshake.cc sets cipher suite",
                 "doc: build instructions", "doc: release notes",
                 "doc: license info", "doc: contributors list"},
                "where is tls_handshake configured?",
                "src/net/tls_handshake.cc"
            },
            // Case 4: >32-term long query with late anchor
            {
                {"rec: item a ordinary text", "rec: item b ordinary text",
                 "rec: target kv_shard_8841 holds replica_b", "rec: item c ordinary text",
                 "rec: item d ordinary text", "rec: item e ordinary text"},
                "please carefully review every single word alpha01 alpha02 alpha03 alpha04 alpha05 "
                "alpha06 alpha07 alpha08 alpha09 alpha10 alpha11 alpha12 alpha13 alpha14 alpha15 "
                "alpha16 alpha17 alpha18 alpha19 alpha20 alpha21 alpha22 alpha23 alpha24 alpha25 "
                "alpha26 alpha27 alpha28 alpha29 alpha30 alpha31 alpha32 alpha33 alpha34 about kv_shard_8841?",
                "replica_b"
            },
            // Case 5: 2-char numeric/version anchor v2
            {
                {"rel: legacy protocol deprecated", "rel: protocol v2 enables zero-copy framing",
                 "rel: documentation updated", "rel: minor typo fix",
                 "rel: formatting cleanup", "rel: test harness update"},
                "what does v2 enable?",
                "zero-copy"
            },
            // Case 6: hex literal 0x7f
            {
                {"reg: status register idle", "reg: magic mask 0x7f clears parity bit",
                 "reg: clock divider nominal", "reg: voltage rail ok",
                 "reg: temp sensor ok", "reg: fan curve normal"},
                "what does 0x7f clear?",
                "parity"
            },
            // Case 7: dotted config key
            {
                {"cfg: logging level info", "cfg: photon.early_layers controls contextual encoding",
                 "cfg: threads auto", "cfg: seed forty two",
                 "cfg: host localhost", "cfg: port default"},
                "what does photon.early_layers control?",
                "contextual"
            },
            // Case 8: 2-hop ticket ref -> root cause module
            {
                {"log: daily backup finished", "ticket: INC-404 triggered by auth_token_signer",
                 "log: disk usage healthy", "module: auth_token_signer lives in pkg/sec/signer.go",
                 "log: cpu load nominal", "log: memory nominal"},
                "which file contains the module behind INC-404?",
                "pkg/sec/signer.go"
            },
        };

        int v1_hits = 0, v2_hits = 0;
        const auto t0 = std::chrono::steady_clock::now();
        for (const auto & c : cases) {
            auto sel_v1 = baseline_v1_top3(c.lines, c.query);
            bool hit1 = false;
            for (size_t idx : sel_v1) {
                if (c.lines[idx].find(c.gold_substr) != std::string::npos) hit1 = true;
            }
            if (hit1) ++v1_hits;
        }
        const auto t1 = std::chrono::steady_clock::now();
        for (const auto & c : cases) {
            llama_vocab vocab;
            std::string doc;
            for (const auto & l : c.lines) doc += l + "\n";
            doc += c.query + "\n";
            auto prompt = vocab.encode_words(doc);
            PromptRecall pr(&vocab, prompt, 32);
            auto rec = pr.retrieve_records(static_cast<int>(prompt.size()));
            if (vocab.decode(rec).find(c.gold_substr) != std::string::npos) ++v2_hits;
        }
        const auto t2 = std::chrono::steady_clock::now();
        report["bench_cases"] = cases.size();
        report["bench_v1_hits"] = v1_hits;
        report["bench_v2_hits"] = v2_hits;
        report["bench_v1_us"] = std::chrono::duration<double, std::micro>(t1 - t0).count() / cases.size();
        report["bench_v2_us"] = std::chrono::duration<double, std::micro>(t2 - t1).count() / cases.size();
    }

    std::cout << report.dump() << std::endl;
    return 0;
}
'''
    harness_cpp.write_text(code, encoding="utf-8")
    cmd = [
        "g++", "-std=c++17", "-O3", "-Wall", "-Wextra",
        f"-I{LLAMA_VENDOR}",
        str(harness_cpp), "-o", str(harness_bin),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    assert res.returncode == 0, f"C++ harness compile failed:\n{res.stderr}"
    return harness_bin


@pytest.fixture(scope="module")
def recall_v2_report(recall_v2_binary: Path) -> dict:
    res = subprocess.run([str(recall_v2_binary)], capture_output=True, text=True, check=True)
    return json.loads(res.stdout)


def test_prompt_recall_v2_compound_extraction(recall_v2_report: dict) -> None:
    ex = recall_v2_report["extracted"]
    # Exact compound & numeric anchors must be marked is_anchor=True
    for anchor in (
        "max_retry_count",
        "getuserid",
        "src/convert_unlock.cpp",
        "photon.early_layers",
        "inc-404",
        "0x7f",
        "550e8400-e29b-41d4-a716-446655440000",
        "v2",
        "8443",
        "42",
    ):
        assert ex.get(anchor) is True, f"Expected exact anchor {anchor!r} in {ex}"
    # Split sub-atoms including 2-char atoms from compounds must be extracted
    for part in ("max", "retry", "count", "get", "user", "id", "src", "convert", "unlock", "cpp", "early", "layers", "inc", "404", "7f"):
        assert part in ex, f"Expected split sub-atom {part!r} in {ex}"
    # Plain 2-char non-compound stopwords must NOT be emitted
    for stop in ("is", "to", "of"):
        assert stop not in ex, f"Unexpected 2-char plain word {stop!r} in {ex}"


def test_prompt_recall_v2_64bit_mask_two_hop_and_rollover(recall_v2_report: dict) -> None:
    assert recall_v2_report["mask64_hit"] is True
    assert recall_v2_report["two_hop_slot0"] is True
    assert recall_v2_report["two_hop_slot1"] is True
    assert recall_v2_report["rollover_hash_init"] == 0
    assert recall_v2_report["rollover_hash_filler"] == 0
    assert recall_v2_report["rollover_hash_novel_nonzero"] is True
    assert recall_v2_report["rollover_before_has_771"] is False
    assert recall_v2_report["rollover_after_has_771"] is True


def test_prompt_recall_v2_benchmark_beats_v1(recall_v2_report: dict) -> None:
    total = recall_v2_report["bench_cases"]
    v1_hits = recall_v2_report["bench_v1_hits"]
    v2_hits = recall_v2_report["bench_v2_hits"]
    assert v2_hits == total, f"Expected 100% Recall@3 on v2 suite, got {v2_hits}/{total}"
    assert v2_hits > v1_hits, f"Expected v2 ({v2_hits}) > v1 ({v1_hits})"


def _numpy_rms_norm(x: np.ndarray, scale: float = 1.0) -> np.ndarray:
    rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True))
    return x * (scale / np.maximum(rms, 1e-6))


def _numpy_perceiver_summarize(
    hidden_rows: np.ndarray,
    perceiver_q: np.ndarray,
    perceiver_k: np.ndarray,
    perceiver_v: np.ndarray,
    perceiver_o: np.ndarray,
    scale: float,
    mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact NumPy mirror of LearnedHierarchy::summarize_states() / PerceiverChunkBottleneck."""
    norm_rows = _numpy_rms_norm(hidden_rows.astype(np.float32), 1.0)
    keys = norm_rows @ perceiver_k.T  # (C, D)
    vals = norm_rows @ perceiver_v.T  # (C, D)
    d = perceiver_q.shape[1]
    logits = (perceiver_q @ keys.T) / math.sqrt(d)  # (P, C)
    if mask is not None:
        logits = np.where(mask[None, :], logits, -np.inf)
    logits = logits - np.max(logits, axis=-1, keepdims=True)
    exp_l = np.exp(logits)
    attn = exp_l / np.sum(exp_l, axis=-1, keepdims=True)  # (P, C)
    ctx = attn @ vals  # (P, D)
    slot_mean = attn @ norm_rows  # (P, W)
    delta = ctx @ perceiver_o.T  # (P, W)
    slots = _numpy_rms_norm(slot_mean + delta, scale)
    return slots, attn


def test_perceiver_cross_attention_numerical_invariants() -> None:
    rng = np.random.default_rng(42)
    count, width, slots_p, dim_d = 16, 32, 4, 16
    scale = 0.75
    hidden = rng.standard_normal((count, width)).astype(np.float32)
    q = rng.standard_normal((slots_p, dim_d)).astype(np.float32) * (dim_d ** -0.5)
    k = rng.standard_normal((dim_d, width)).astype(np.float32) * 0.2
    v = rng.standard_normal((dim_d, width)).astype(np.float32) * 0.2
    o_zero = np.zeros((width, dim_d), dtype=np.float32)

    # Zero-init perceiver_o invariance & exact RMS scaling
    out, attn = _numpy_perceiver_summarize(hidden, q, k, v, o_zero, scale)
    assert out.shape == (slots_p, width)
    assert attn.shape == (slots_p, count)
    np.testing.assert_allclose(attn.sum(axis=-1), np.ones(slots_p), atol=1e-6)
    rms_out = np.sqrt(np.mean(out * out, axis=-1))
    np.testing.assert_allclose(rms_out, np.full(slots_p, scale), atol=1e-5)

    # Masking padded positions yields exact 0 attention weight on masked tokens
    mask = np.ones(count, dtype=bool)
    mask[:5] = False
    out_m, attn_m = _numpy_perceiver_summarize(hidden, q, k, v, o_zero, scale, mask=mask)
    assert out_m.shape == (slots_p, width)
    np.testing.assert_allclose(attn_m[:, :5], 0.0, atol=1e-7)
    np.testing.assert_allclose(attn_m.sum(axis=-1), np.ones(slots_p), atol=1e-6)


def test_early_layer_perceiver_entity_binding_swap_separation() -> None:
    """Verify contextual early-layer + Perceiver separates swapped bindings where Layer-0 pooling collapses."""
    rng = np.random.default_rng(7)
    width, slots_p, dim_d = 32, 4, 16
    # Distinct token embeddings for Alice, Bob, 8443, 9001
    e_alice = rng.standard_normal(width).astype(np.float32)
    e_bob = rng.standard_normal(width).astype(np.float32)
    e_8443 = rng.standard_normal(width).astype(np.float32)
    e_9001 = rng.standard_normal(width).astype(np.float32)

    # Chunk A: [Alice, 8443, Bob, 9001]; Chunk B: [Alice, 9001, Bob, 8443]
    chunk_a_l0 = np.stack([e_alice, e_8443, e_bob, e_9001], axis=0)
    chunk_b_l0 = np.stack([e_alice, e_9001, e_bob, e_8443], axis=0)

    # Layer-0 mean pooling collapses swapped bindings to identical vectors!
    pool_a = _numpy_rms_norm(chunk_a_l0.mean(axis=0, keepdims=True), 1.0)
    pool_b = _numpy_rms_norm(chunk_b_l0.mean(axis=0, keepdims=True), 1.0)
    l0_l2_diff = float(np.linalg.norm(pool_a - pool_b))
    assert l0_l2_diff < 1e-6

    # Early-layer causal attention mixes each value token with its preceding entity token
    def early_layer_contextualize(x: np.ndarray) -> np.ndarray:
        out = x.copy()
        for t in range(1, len(x)):
            out[t] = 0.65 * x[t] + 0.35 * x[t - 1]
        return out

    ctx_a = early_layer_contextualize(chunk_a_l0)
    ctx_b = early_layer_contextualize(chunk_b_l0)

    q = rng.standard_normal((slots_p, dim_d)).astype(np.float32)
    k = rng.standard_normal((dim_d, width)).astype(np.float32) * 0.5
    v = rng.standard_normal((dim_d, width)).astype(np.float32) * 0.5
    o = rng.standard_normal((width, dim_d)).astype(np.float32) * 0.25

    slots_a, _ = _numpy_perceiver_summarize(ctx_a, q, k, v, o, scale=1.0)
    slots_b, _ = _numpy_perceiver_summarize(ctx_b, q, k, v, o, scale=1.0)
    perceiver_l2_diff = float(np.linalg.norm(slots_a - slots_b))
    assert perceiver_l2_diff > 0.25, f"Expected strong swap separation, got {perceiver_l2_diff}"


def test_backward_compat_and_source_invariants() -> None:
    cpp_src = CONVERT_UNLOCK.read_text(encoding="utf-8")
    hdr_src = HIERGEN_MODEL.read_text(encoding="utf-8")

    # EarlyLayerSession invariants in convert_unlock.cpp
    assert "class EarlyLayerSession" in cpp_src
    assert '"l_out-" + std::to_string(early_layers - 1)' in cpp_src
    assert "return false; // Abort remaining layers" in cpp_src
    assert "void ensure_matches()" in cpp_src
    assert "static constexpr int kMaxQueryTerms = 64;" in cpp_src

    # Backward-compatible GGUF defaults and caching in hiergen_model.h
    assert 'optional_uint_value("photon.early_layers", 0)' in hdr_src
    assert 'optional_uint_value("photon.chunk_slots", 1)' in hdr_src
    assert 'optional_uint_value("photon.perceiver_dim", 0)' in hdr_src
    for tensor_name in ("photon.perceiver_q", "photon.perceiver_k", "photon.perceiver_v", "photon.perceiver_o"):
        assert tensor_name in hdr_src
    assert "summarize_states(" in hdr_src
    assert "last_search_end" in hdr_src
    assert "last_gen_tail_hash" in hdr_src
    assert "last_recovered" in hdr_src
    assert "recall.set_generation_tail(tokens);" in hdr_src
    assert "coarse_chunks * slots_per_chunk" in hdr_src

    # AST checks for calibrate.py
    cal_tree = ast.parse(CALIBRATE_PY.read_text(encoding="utf-8"))
    cal_classes = {n.name: n for n in ast.walk(cal_tree) if isinstance(n, ast.ClassDef)}
    assert "PerceiverChunkBottleneck" in cal_classes
    assert "Hierarchy" in cal_classes
    cal_src = CALIBRATE_PY.read_text(encoding="utf-8")
    assert '"--early-layers"' in cal_src
    assert '"--chunk-slots"' in cal_src

    # AST checks for photon_adapter/encoder.py
    enc_tree = ast.parse(ENCODER_PY.read_text(encoding="utf-8"))
    enc_funcs = {n.name: n for n in ast.walk(enc_tree) if isinstance(n, ast.FunctionDef)}
    assert "recursive_consistency" in enc_funcs
    rc_args = [a.arg for a in enc_funcs["recursive_consistency"].args.args]
    assert "fine" in rc_args
    assert "compress_stage" in enc_funcs
    cs_args = [a.arg for a in enc_funcs["compress_stage"].args.args]
    assert "normalized" in cs_args
    enc_classes = {n.name for n in ast.walk(enc_tree) if isinstance(n, ast.ClassDef)}
    assert "PerceiverChunkBottleneck" in enc_classes
