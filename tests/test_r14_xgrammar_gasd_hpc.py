"""Round 14 PR 5 tests: XGrammar CompiledBitmaskFSM + GASD & hpc_agent Pareto/ASHA autotuner."""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hpc_agent.backends.base import Backend, JobHandle, JobResult, JobSpec, JobState
from hpc_agent.backends.slurm_ssh import SlurmSSHBackend
from hpc_agent.cache import FingerprintCache, canonical_fingerprint
from hpc_agent.config import GuardrailConfig, HPCConfig, SSHConfig, load_config
from hpc_agent.early_stop import SequentialWelchStopper
from hpc_agent.history import TrialHistory, TrialRecord
from hpc_agent.researcher import ResearcherAgent
from hpc_agent.sims.toy_ode import run_toy_ode
from hpc_agent.tuner import (
    MultiFidelityParetoTuner,
    RBFGPSurrogate,
    hypervolume_3d,
    pareto_front_indices,
)


CPP_HARNESS = r"""
#include "photon_grammar_fsm.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>

static std::vector<double> softmax_vec(const std::vector<float> & logits) {
    float peak = -std::numeric_limits<float>::infinity();
    for (float v : logits) {
        if (v > peak) peak = v;
    }
    std::vector<double> p(logits.size(), 0.0);
    double sum = 0.0;
    for (size_t i = 0; i < logits.size(); ++i) {
        if (std::isfinite(logits[i])) {
            p[i] = std::exp(static_cast<double>(logits[i] - peak));
            sum += p[i];
        }
    }
    for (double & v : p) v /= sum;
    return p;
}

static int32_t sample_cat(const std::vector<double> & p, std::mt19937_64 & rng) {
    double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
    double acc = 0.0;
    int32_t last = 0;
    for (size_t i = 0; i < p.size(); ++i) {
        if (p[i] > 0.0) {
            last = static_cast<int32_t>(i);
            acc += p[i];
            if (u < acc) return last;
        }
    }
    return last;
}

static int32_t sample_res(const std::vector<double> & target,
                          const std::vector<double> & draft,
                          std::mt19937_64 & rng) {
    std::vector<double> res(target.size(), 0.0);
    double sum = 0.0;
    for (size_t i = 0; i < target.size(); ++i) {
        double d = target[i] - draft[i];
        if (d > 0.0) {
            res[i] = d;
            sum += d;
        }
    }
    if (!(sum > 0.0)) return sample_cat(target, rng);
    for (double & v : res) v /= sum;
    return sample_cat(res, rng);
}

int main() {
    // 1. Bit-for-bit parity across V = 128,256 and non-aligned tail V = 128,273.
    const int32_t vocab_sizes[2] = {128256, 128273};
    std::mt19937_64 rng(42);
    std::uniform_real_distribution<float> dist(-8.0f, 8.0f);
    bool bit_exact = true;
    for (int32_t V : vocab_sizes) {
        const int32_t words = (V + 63) / 64;
        std::vector<uint64_t> mask(static_cast<size_t>(words), 0ULL);
        for (int32_t w = 0; w < words; ++w) {
            if (w % 7 == 0) mask[static_cast<size_t>(w)] = 0ULL;
            else if (w % 7 == 1) mask[static_cast<size_t>(w)] = ~uint64_t(0);
            else mask[static_cast<size_t>(w)] = rng();
        }
        std::vector<float> a(static_cast<size_t>(V));
        for (int32_t i = 0; i < V; ++i) a[static_cast<size_t>(i)] = dist(rng);
        a[0] = -0.0f;
        a[1] = 0.0f;
        std::vector<float> b = a;
        apply_bitmask_scalar(a.data(), mask.data(), V);
        apply_bitmask_avx512(b.data(), mask.data(), V);
        if (std::memcmp(a.data(), b.data(), static_cast<size_t>(V) * sizeof(float)) != 0) {
            bit_exact = false;
        }
    }

    // 2. Median latency benchmark at V = 128,256 (50% sparse mixed words).
    const int32_t V = 128256;
    const int32_t words = (V + 63) / 64;
    std::vector<uint64_t> bench_mask(static_cast<size_t>(words));
    for (int32_t w = 0; w < words; ++w) {
        bench_mask[static_cast<size_t>(w)] = (w % 4 == 0) ? 0ULL : rng();
    }
    std::vector<float> base_logits(static_cast<size_t>(V));
    for (int32_t i = 0; i < V; ++i) base_logits[static_cast<size_t>(i)] = dist(rng);
    std::vector<float> work = base_logits;

    // Warmup
    for (int it = 0; it < 20; ++it) {
        std::memcpy(work.data(), base_logits.data(), base_logits.size() * sizeof(float));
        apply_bitmask_avx512(work.data(), bench_mask.data(), V);
    }

    const int runs = 200;
    std::vector<double> simd_us;
    std::vector<double> scalar_us;
    simd_us.reserve(runs);
    scalar_us.reserve(runs);
    volatile float sink = 0.0f;
    for (int it = 0; it < runs; ++it) {
        std::memcpy(work.data(), base_logits.data(), base_logits.size() * sizeof(float));
        auto t0 = std::chrono::steady_clock::now();
        apply_bitmask_avx512(work.data(), bench_mask.data(), V);
        auto t1 = std::chrono::steady_clock::now();
        sink += work[static_cast<size_t>(it % V)];
        simd_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());

        std::memcpy(work.data(), base_logits.data(), base_logits.size() * sizeof(float));
        auto s0 = std::chrono::steady_clock::now();
        apply_bitmask_scalar(work.data(), bench_mask.data(), V);
        auto s1 = std::chrono::steady_clock::now();
        sink += work[static_cast<size_t>(it % V)];
        scalar_us.push_back(std::chrono::duration<double, std::micro>(s1 - s0).count());
    }
    std::sort(simd_us.begin(), simd_us.end());
    std::sort(scalar_us.begin(), scalar_us.end());
    const double median_simd_us = simd_us[runs / 2];
    const double median_scalar_us = scalar_us[runs / 2];

    // 3. PDA stack + CD online patching + forced token + rollback + GASD test.
    // Grammar over V_small = 64:
    //   State 0: forced '{' (token 1) -> State 1 (push 10)
    //   State 1: forced '"' (token 2) -> State 2
    //   State 2: key tokens [10..18) -> State 3
    //   State 3: forced ':' (token 3) -> State 4
    //   State 4: value tokens [20..28) -> State 5, or nested '{' (token 1) -> State 1 (push 10)
    //   State 5: CD '}' (token 4) if stack_top==10 -> pop, State 6; CI ',' (token 5) -> State 1
    //   State 6: CD '}' (token 4) if stack_top==10 -> pop, State 6; CD EOS (token 0) if stack empty -> State 7 (terminal)
    const int32_t Vs = 64;
    CompiledBitmaskFSM fsm(Vs, 8, 0);
    fsm.add_ci_transition(0, 1, 1, /*push=*/10, false);
    fsm.add_ci_transition(1, 2, 2);
    fsm.add_ci_range(2, 10, 18, 3);
    fsm.add_ci_transition(3, 3, 4);
    fsm.add_ci_range(4, 20, 28, 5);
    fsm.add_ci_transition(4, 1, 1, /*push=*/10, false);
    fsm.add_cd_transition(5, 4, /*req_top=*/10, false, 6, -1, /*pop=*/true);
    fsm.add_ci_transition(5, 5, 1);
    fsm.add_cd_transition(6, 4, /*req_top=*/10, false, 6, -1, /*pop=*/true);
    fsm.add_cd_transition(6, 0, -1, /*req_empty=*/true, 7, -1, false);
    fsm.set_terminal_state(7, true);
    fsm.compile();

    bool pda_ok = (fsm.forced_token() == 1);
    FSMStateSnapshot s0 = fsm.snapshot();
    pda_ok = pda_ok && fsm.advance(1) && (fsm.forced_token() == 2);
    fsm.rollback(s0);
    pda_ok = pda_ok && (fsm.snapshot() == s0) && (fsm.forced_token() == 1);

    // GASD vs naive unconstrained draft-then-verify across 200 rollouts (k=4).
    int gasd_violations = 0;
    int gasd_wasted_verifies = 0;
    int naive_wasted_verifies = 0;
    int total_forced = 0;
    int total_pruned = 0;
    std::normal_distribution<float> norm(0.0f, 2.0f);

    for (int trial = 0; trial < 200; ++trial) {
        FSMStateSnapshot state = fsm.initial_snapshot();
        std::vector<uint64_t> scratch;
        int steps = 0;
        while (!fsm.is_terminal(state) && steps < 24) {
            const int k = 4;
            std::vector<std::vector<float>> draft_logits(k, std::vector<float>(Vs));
            std::vector<std::vector<float>> target_logits(k, std::vector<float>(Vs));
            for (int j = 0; j < k; ++j) {
                for (int v = 0; v < Vs; ++v) {
                    float tval = norm(rng);
                    target_logits[j][v] = tval;
                    draft_logits[j][v] = tval + 0.35f * norm(rng);
                }
            }
            // Count naive unconstrained wasted verify tokens (illegal or post-terminal).
            {
                FSMStateSnapshot naive_s = state;
                for (int j = 0; j < k; ++j) {
                    int32_t dtok = static_cast<int32_t>(
                        std::max_element(draft_logits[j].begin(), draft_logits[j].end()) -
                        draft_logits[j].begin());
                    if (fsm.is_terminal(naive_s) || !fsm.is_legal(naive_s, dtok)) {
                        naive_wasted_verifies += (k - j);
                        break;
                    }
                    fsm.advance_snapshot(naive_s, dtok);
                }
            }

            // GASD draft-and-prune
            auto draft_res = gasd_draft_and_prune(
                fsm, state, draft_logits,
                [](const std::vector<float> & row, int32_t) -> int32_t {
                    return static_cast<int32_t>(
                        std::max_element(row.begin(), row.end()) - row.begin());
                });
            total_forced += draft_res.forced_count;
            total_pruned += draft_res.pruned_count;

            for (size_t j = 0; j < draft_res.tokens.size(); ++j) {
                if (!fsm.is_legal(draft_res.pre_states[j], draft_res.tokens[j])) {
                    ++gasd_violations;
                }
                auto vres = gasd_verify_step(
                    fsm, draft_res.pre_states[j], draft_res.tokens[j],
                    draft_res.was_forced[j] != 0, target_logits[j], scratch,
                    [](const std::vector<float> & masked_t, int32_t dtok) -> std::pair<int32_t, bool> {
                        int32_t best = static_cast<int32_t>(
                            std::max_element(masked_t.begin(), masked_t.end()) - masked_t.begin());
                        return {best, best == dtok};
                    });
                if (!fsm.is_legal(draft_res.pre_states[j], vres.verified_token)) {
                    ++gasd_violations;
                }
                state = vres.next_state;
                ++steps;
                if (!vres.accepted) {
                    // Remaining drafted tokens after a rejection are wasted.
                    gasd_wasted_verifies += static_cast<int>(draft_res.tokens.size() - 1 - j);
                    break;
                }
                if (fsm.is_terminal(state)) {
                    break;
                }
            }
            if (draft_res.tokens.empty()) break;
        }
    }

    // 4. Exact constrained target distribution check (stochastic GASD rejection sampling).
    // At State 2, legal tokens are [10..18). Compare empirical GASD distribution over
    // 20,000 draws against exact masked target softmax.
    FSMStateSnapshot st2 = fsm.initial_snapshot();
    fsm.advance_snapshot(st2, 1);
    fsm.advance_snapshot(st2, 2);
    std::vector<float> fixed_target(Vs, 0.0f);
    std::vector<float> fixed_draft(Vs, 0.0f);
    for (int v = 0; v < Vs; ++v) {
        fixed_target[v] = std::sin(static_cast<float>(v) * 0.7f) * 1.5f;
        fixed_draft[v] = std::cos(static_cast<float>(v) * 0.5f) * 1.2f;
    }
    std::vector<uint64_t> sc;
    std::vector<float> exact_t = fixed_target;
    apply_bitmask_avx512(exact_t.data(), fsm.active_bitmask(st2, sc), Vs);
    std::vector<double> exact_p = softmax_vec(exact_t);

    std::vector<int> counts(Vs, 0);
    const int N_mc = 20000;
    for (int i = 0; i < N_mc; ++i) {
        std::vector<std::vector<float>> d_in = {fixed_draft};
        std::vector<double> q_prob;
        auto dr = gasd_draft_and_prune(
            fsm, st2, d_in,
            [&](const std::vector<float> & row, int32_t) -> int32_t {
                q_prob = softmax_vec(row);
                return sample_cat(q_prob, rng);
            });
        std::vector<float> t_in = fixed_target;
        auto vr = gasd_verify_step(
            fsm, dr.pre_states[0], dr.tokens[0], false, t_in, sc,
            [&](const std::vector<float> & masked_t, int32_t dtok) -> std::pair<int32_t, bool> {
                auto p_prob = softmax_vec(masked_t);
                double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
                if (q_prob[dtok] > 0.0 && u * q_prob[dtok] <= p_prob[dtok]) {
                    return {dtok, true};
                }
                return {sample_res(p_prob, q_prob, rng), false};
            });
        ++counts[static_cast<size_t>(vr.verified_token)];
    }
    double max_l1 = 0.0;
    for (int v = 0; v < Vs; ++v) {
        double emp = static_cast<double>(counts[v]) / static_cast<double>(N_mc);
        max_l1 = std::max(max_l1, std::abs(emp - exact_p[v]));
    }

    const double wasted_reduction =
        naive_wasted_verifies > 0
            ? 1.0 - (static_cast<double>(gasd_wasted_verifies) /
                     static_cast<double>(naive_wasted_verifies))
            : 0.0;

    std::cout << "{"
              << "\"avx512_compiled\":"
#ifdef __AVX512F__
              << "true"
#else
              << "false"
#endif
              << ",\"bit_exact\":" << (bit_exact ? "true" : "false")
              << ",\"median_simd_us\":" << median_simd_us
              << ",\"median_scalar_us\":" << median_scalar_us
              << ",\"pda_ok\":" << (pda_ok ? "true" : "false")
              << ",\"gasd_violations\":" << gasd_violations
              << ",\"gasd_wasted_verifies\":" << gasd_wasted_verifies
              << ",\"naive_wasted_verifies\":" << naive_wasted_verifies
              << ",\"wasted_reduction\":" << wasted_reduction
              << ",\"total_forced\":" << total_forced
              << ",\"total_pruned\":" << total_pruned
              << ",\"max_dist_l1\":" << max_l1
              << ",\"sink\":" << (std::isfinite(sink) ? 1 : 0)
              << "}\n";
    return 0;
}
"""


def _compile_and_run_cpp(extra_flags: list[str], tmp_path: Path, tag: str) -> dict:
    src_file = tmp_path / f"harness_{tag}.cpp"
    bin_file = tmp_path / f"harness_{tag}"
    src_file.write_text(CPP_HARNESS, encoding="utf-8")
    cmd = [
        "g++", "-std=c++17", "-O3", "-Wall", "-Wextra", "-Werror",
        f"-I{ROOT / 'src'}",
        *extra_flags,
        str(src_file), "-o", str(bin_file),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"compile failed ({tag}):\n{res.stderr}"
    run = subprocess.run([str(bin_file)], capture_output=True, text=True, check=True)
    return json.loads(run.stdout.strip())


def test_cpp17_compiled_bitmask_fsm_native_and_scalar_parity_latency_and_gasd(tmp_path: Path):
    native = _compile_and_run_cpp(["-march=native"], tmp_path, "native")
    scalar = _compile_and_run_cpp(["-mno-avx512f"], tmp_path, "scalar")

    for label, stats in (("native", native), ("scalar", scalar)):
        assert stats["bit_exact"] is True, f"{label} failed bit-for-bit parity"
        assert stats["pda_ok"] is True, f"{label} failed PDA/rollback check"
        assert stats["gasd_violations"] == 0, f"{label} had grammar violations"
        assert stats["wasted_reduction"] > 0.70, (
            f"{label} wasted-verify reduction {stats['wasted_reduction']:.3f} <= 0.70"
        )
        assert stats["total_forced"] > 0
        assert stats["max_dist_l1"] < 0.02, (
            f"{label} constrained target distribution L1={stats['max_dist_l1']:.4f} too high"
        )

    assert native["median_simd_us"] < 20.0, (
        f"AVX-512 bitmask median latency {native['median_simd_us']:.2f} us >= 20 us at V=128,256"
    )
    assert scalar["avx512_compiled"] is False


def test_toy_ode_deterministic_sha256_across_processes():
    code = (
        "import json; from hpc_agent.sims.toy_ode import run_toy_ode; "
        "print(json.dumps(run_toy_ode({'k': 1.6180339}, seed=7)))"
    )
    outputs = []
    for hash_seed in ("1", "42", "999999"):
        env = dict(os.environ, PYTHONHASHSEED=hash_seed, PYTHONPATH=str(ROOT))
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True, text=True, check=True, env=env,
        )
        outputs.append(json.loads(proc.stdout.strip()))
    assert outputs[0] == outputs[1] == outputs[2]


def test_fingerprint_cache_hits_zero_budget_and_step_resume(tmp_path: Path):
    fp1 = canonical_fingerprint({"b": 1.0, "a": -0.0}, template="toy_ode", fidelity=1)
    fp2 = canonical_fingerprint({"a": 0.0, "b": 1.0000000001}, template="toy_ode", fidelity=1)
    assert fp1 == fp2 and len(fp1) == 64

    hist_path = tmp_path / "hist.jsonl"
    cfg = HPCConfig(
        backend="mock",
        goal="minimize residual",
        max_agent_steps=4,
        history_path=str(hist_path),
        param_low=0.5,
        param_high=3.0,
        seed=3,
        use_cache=True,
        guardrails=GuardrailConfig(max_jobs=20, max_concurrent_jobs=1, max_node_hours=2.0),
    )
    agent1 = ResearcherAgent(cfg)
    rep1 = agent1.run(steps=4)
    assert rep1["budget"]["jobs_submitted"] == 4
    assert [r["step"] for r in rep1["results"]] == [1, 2, 3, 4]

    # Hydrate a fresh cache from TrialHistory JSONL and verify zero budget charge on replay.
    hist = TrialHistory(hist_path)
    cache = FingerprintCache.from_history(hist, default_template="toy_ode")
    assert len(cache) == 4
    first_params = hist.records[0].parameters
    hit = cache.get(first_params, template="toy_ode")
    assert hit is not None and hit.metrics == hist.records[0].metrics

    # Force a fresh ResearcherAgent to re-propose an already-cached parameter set.
    agent2 = ResearcherAgent(cfg)
    agent2.hypothesize = lambda step: ("replay cached", dict(first_params))
    rep2 = agent2.run(steps=2)
    assert [r["step"] for r in rep2["results"]] == [5, 6]
    assert all(r["cache_hit"] for r in rep2["results"])
    assert rep2["budget"]["jobs_submitted"] == 0
    assert rep2["budget"]["node_hours_used"] == 0.0
    assert rep2["cache"]["hits"] == 2


def test_pareto_front_and_hypervolume_3d_exact_accuracy(tmp_path: Path):
    # Single point (0.2, 0.3, 0.4) with ref (1, 1, 1) -> exact vol = 0.8 * 0.7 * 0.6 = 0.336
    p1 = np.array([[0.2, 0.3, 0.4]])
    assert math.isclose(hypervolume_3d(p1, [1.0, 1.0, 1.0]), 0.336, rel_tol=1e-12, abs_tol=1e-12)

    # Union of two axis-aligned boxes in [0, 1]^3:
    # A = [0.2, 1] x [0.5, 1] x [0.5, 1] -> vol = 0.8 * 0.5 * 0.5 = 0.20
    # B = [0.5, 1] x [0.2, 1] x [0.3, 1] -> vol = 0.5 * 0.8 * 0.7 = 0.28
    # A ∩ B = [0.5, 1] x [0.5, 1] x [0.5, 1] -> vol = 0.5 * 0.5 * 0.5 = 0.125
    # Exact union = 0.20 + 0.28 - 0.125 = 0.355
    # Plus a dominated point (0.6, 0.6, 0.6) that must not change volume or Pareto front.
    pts = np.array([
        [0.2, 0.5, 0.5],
        [0.5, 0.2, 0.3],
        [0.6, 0.6, 0.6],
    ])
    assert pareto_front_indices(pts) == [0, 1]
    hv = hypervolume_3d(pts, [1.0, 1.0, 1.0])
    assert math.isclose(hv, 0.355, rel_tol=1e-12, abs_tol=1e-12)

    # Verify TrialHistory.pareto_front() and Pareto-aware summary().
    hist = TrialHistory(tmp_path / "pareto.jsonl")
    for idx, row in enumerate(pts, start=1):
        hist.append(TrialRecord(
            step=idx, hypothesis=f"p{idx}", parameters={"k": float(idx)},
            metrics={"residual": float(row[0]), "cost": float(row[1]), "latency": float(row[2])},
            job_id=f"j-{idx}", ok=True,
        ))
    front = hist.pareto_front(objectives=("residual", "cost", "latency"))
    assert [r.step for r in front] == [1, 2]
    summary = hist.summary(objectives=("residual", "cost", "latency"))
    assert "pareto_front(2):" in summary


def test_parego_asha_tuner_beats_random_and_supports_batch():
    # 2D -> 3-objective multi-fidelity synthetic benchmark.
    def eval_obj(x1: float, x2: float, fidelity: int) -> dict[str, float]:
        bias = 0.04 / float(fidelity)
        f1 = (x1 - 0.35) ** 2 + (x2 - 0.70) ** 2 + bias
        f2 = (x1 - 0.75) ** 2 + (x2 - 0.25) ** 2 + bias
        f3 = 0.5 * ((x1 - 0.55) ** 2 + (x2 - 0.50) ** 2) + 0.1 * x1 + bias
        return {"f1": f1, "f2": f2, "f3": f3}

    # Verify RBFGPSurrogate accuracy on 1D smooth function.
    gp = RBFGPSurrogate(auto_tune=True)
    X_tr = np.linspace(0.0, 1.0, 12).reshape(-1, 1)
    y_tr = np.sin(2.0 * math.pi * X_tr[:, 0])
    gp.fit(X_tr, y_tr)
    pred_m, pred_s = gp.predict(np.array([[0.25], [0.75]]))
    assert abs(pred_m[0] - 1.0) < 0.15 and abs(pred_m[1] - (-1.0)) < 0.15
    assert np.all(pred_s >= 0.0)

    ref = [1.2, 1.2, 1.2]
    budget = 27
    tuner = MultiFidelityParetoTuner(
        bounds={"x1": (0.0, 1.0), "x2": (0.0, 1.0)},
        objectives=("f1", "f2", "f3"),
        rungs=(1, 3, 9),
        eta=3,
        seed=7,
    )
    tuner_pts = []
    fidelities_seen = set()
    evals = 0
    while evals < budget:
        batch = tuner.propose_batch(min(3, budget - evals))
        assert len(batch) >= 1
        for params in batch:
            fid = int(params["fidelity"])
            fidelities_seen.add(fid)
            m = eval_obj(params["x1"], params["x2"], fid)
            tuner.observe(params, m, fidelity=fid)
            tuner_pts.append([m["f1"], m["f2"], m["f3"]])
            evals += 1

    hv_tuner = hypervolume_3d(np.array(tuner_pts), ref)
    assert 3 in fidelities_seen, "ASHA should promote top configs beyond base rung"

    # Compare against average uniform random search over 10 seeds at the same budget.
    rand_hvs = []
    for s in range(10):
        rng = np.random.default_rng(100 + s)
        r_pts = []
        for _ in range(budget):
            x1, x2 = float(rng.uniform(0.0, 1.0)), float(rng.uniform(0.0, 1.0))
            m = eval_obj(x1, x2, 1)
            r_pts.append([m["f1"], m["f2"], m["f3"]])
        rand_hvs.append(hypervolume_3d(np.array(r_pts), ref))
    mean_rand_hv = float(np.mean(rand_hvs))
    assert hv_tuner > mean_rand_hv, (
        f"ParEGO+ASHA hypervolume {hv_tuner:.4f} did not beat random mean {mean_rand_hv:.4f}"
    )


def test_sequential_welch_stopper_speedup_and_low_false_prune_rate():
    stopper = SequentialWelchStopper(alpha=0.008, max_looks=8, min_samples=5, minimize=True)
    rng = np.random.default_rng(2026)

    # 1. Null hypothesis: candidate and incumbent have identical N(1.0, 0.25^2) distribution.
    # Across 600 sequential trials with 8 interim looks (5, 10, ..., 40 samples),
    # empirical family-wise false-prune rate must stay strictly < 1%.
    n_null = 600
    false_prunes = 0
    look_sizes = [5, 10, 15, 20, 25, 30, 35, 40]
    for _ in range(n_null):
        inc = rng.normal(1.0, 0.25, size=40)
        cand = rng.normal(1.0, 0.25, size=40)
        for look_idx, n_k in enumerate(look_sizes, start=1):
            dec = stopper.should_stop(cand[:n_k], inc[:n_k], look_index=look_idx)
            if dec.stop:
                false_prunes += 1
                break
    fpr = false_prunes / n_null
    assert fpr < 0.01, f"false-prune rate {fpr:.4f} >= 0.01"

    # 2. Clearly inferior candidate: N(1.45, 0.25^2) vs incumbent N(1.0, 0.25^2).
    # Verify > 50% sample reduction (speedup > 2x).
    n_alt = 200
    samples_used = []
    for _ in range(n_alt):
        inc = rng.normal(1.0, 0.25, size=40)
        cand = rng.normal(1.45, 0.25, size=40)
        used = 40
        for look_idx, n_k in enumerate(look_sizes, start=1):
            dec = stopper.should_stop(cand[:n_k], inc[:n_k], look_index=look_idx)
            if dec.stop:
                used = n_k
                break
        samples_used.append(used)
    speedup = 40.0 / float(np.mean(samples_used))
    assert speedup > 2.0, f"SequentialWelchStopper speedup {speedup:.2f}x <= 2.0x"


class _AlwaysFailBackend(Backend):
    def __init__(self):
        self._n = 0

    def submit(self, spec: JobSpec) -> JobHandle:
        self._n += 1
        return JobHandle(job_id=f"fail-{self._n}", spec=spec, state=JobState.FAILED)

    def poll(self, handle: JobHandle) -> JobHandle:
        return handle

    def collect(self, handle: JobHandle) -> JobResult:
        return JobResult(handle=handle, state=JobState.FAILED, stderr="simulated solver crash")

    def cancel(self, handle: JobHandle) -> JobHandle:
        handle.state = JobState.CANCELLED
        return handle


def test_max_consecutive_failures_guardrail_reachable_and_clean(tmp_path: Path):
    cfg = HPCConfig(
        backend="mock",
        goal="test failure guardrail",
        max_agent_steps=10,
        history_path=str(tmp_path / "fail_hist.jsonl"),
        use_cache=False,
        guardrails=GuardrailConfig(
            max_jobs=20,
            max_concurrent_jobs=1,
            max_node_hours=4.0,
            max_consecutive_failures=3,
        ),
    )
    agent = ResearcherAgent(cfg)
    agent.backend = _AlwaysFailBackend()
    report = agent.run()

    assert report["steps_run"] == 3
    assert report["budget"]["consecutive_failures"] == 3
    assert "3 consecutive failures" in report["stopped_reason"]
    assert report["results"][-1]["stopped"] is True
    assert len(TrialHistory(tmp_path / "fail_hist.jsonl").records) == 3


def test_concurrent_dispatch_and_slurm_unique_job_slugs(tmp_path: Path):
    # 1. SlurmSSHBackend rapid identical-name submissions produce unique files & IDs.
    backend = SlurmSSHBackend(
        SSHConfig(host="cluster.invalid", user="u", remote_workdir="~/jobs"),
        dry_run=True,
        local_staging=str(tmp_path / "stage"),
    )
    handles = [
        backend.submit(JobSpec(name="same-name", template="generic_sbatch", parameters={"k": i}))
        for i in range(5)
    ]
    ids = {h.job_id for h in handles}
    paths = {h.remote_path for h in handles}
    assert len(ids) == 5 and len(paths) == 5

    # 2. ResearcherAgent concurrent dispatch with pareto_asha mode.
    cfg = HPCConfig(
        backend="mock",
        goal="concurrent pareto_asha test",
        max_agent_steps=6,
        history_path=str(tmp_path / "conc.jsonl"),
        param_low=0.5,
        param_high=3.0,
        seed=11,
        tuner_mode="pareto_asha",
        guardrails=GuardrailConfig(max_jobs=20, max_concurrent_jobs=3, max_node_hours=2.0),
    )
    report = ResearcherAgent(cfg).run()
    assert report["steps_run"] == 6
    assert report["budget"]["jobs_running"] == 0
    assert report["best"] is not None
    assert report["best"]["metrics"]["residual"] < 0.5
