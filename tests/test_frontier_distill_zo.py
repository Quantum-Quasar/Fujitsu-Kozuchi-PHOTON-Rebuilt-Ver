"""Torch-free verification for Frontier PR 4: DistiLLM-2, HiZOO, and LOZO.

Covers:
1. DistiLLM-2 Contrastive Skew-KL (Ko et al., ICML 2025 Oral, arXiv:2503.07067):
   - Non-negativity, zero iff p == q, finite values & finite gradients under
     disjoint support, strict upper bound log(1/alpha) * T^2 vs diverging
     unskewed KL, dual-trajectory contrastive combination, and CLI/AST wiring
     in photon_adapter/train_icae.py and calibrate.py.
2. HiZOO Diagonal-Hessian Preconditioned ZO (Zhao et al., arXiv:2402.15173):
   - Convergence speedup vs vanilla MeZO/SPSA on an ill-conditioned diagonal
     quadratic (condition number kappa = 1000), diagonal curvature tracking,
     bounds clipping, and --zo-method hizoo wiring in calibrate_native.py.
3. LOZO Low-Rank Perturbation ZO (Chen et al., ICLR 2025, arXiv:2410.07698):
   - Convergence speedup, lower gradient variance, and O((m+n)r) state memory
     vs vanilla MeZO on a low-rank matrix regression calibration problem,
     multi-matrix sidecar parameter support, V-refresh cadence nu, and
     --zo-method lozo wiring in calibrate_native.py.
"""
from __future__ import annotations

import argparse
import ast
import io
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from calibrate_native import HiZOOOptimizer, LOZOOptimizer, add_zo_args
import photon_adapter.losses as losses_mod
from photon_adapter.train_icae import build_parser as icae_build_parser, main as icae_main


ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Minimal NumPy-backed mock-torch for 100% torch-free loss verification
# ---------------------------------------------------------------------------

class _MockTensor:
    def __init__(self, data):
        self.arr = np.asarray(data, dtype=np.float64)

    @property
    def shape(self):
        return self.arr.shape

    def float(self):
        return _MockTensor(self.arr.astype(np.float64))

    def __truediv__(self, other):
        val = other.arr if isinstance(other, _MockTensor) else other
        return _MockTensor(self.arr / val)

    def __mul__(self, other):
        val = other.arr if isinstance(other, _MockTensor) else other
        return _MockTensor(self.arr * val)

    def __rmul__(self, other):
        val = other.arr if isinstance(other, _MockTensor) else other
        return _MockTensor(val * self.arr)

    def __add__(self, other):
        val = other.arr if isinstance(other, _MockTensor) else other
        return _MockTensor(self.arr + val)

    def __sub__(self, other):
        val = other.arr if isinstance(other, _MockTensor) else other
        return _MockTensor(self.arr - val)

    def sum(self, dim=None):
        return _MockTensor(self.arr.sum(axis=dim))

    def mean(self, dim=None):
        return _MockTensor(self.arr.mean(axis=dim))

    def clamp_min(self, min_val):
        return _MockTensor(np.maximum(self.arr, min_val))

    def item(self):
        return float(self.arr)


class _MockF:
    @staticmethod
    def log_softmax(x: _MockTensor, dim: int = -1) -> _MockTensor:
        a = x.arr
        m = np.max(a, axis=dim, keepdims=True)
        shifted = a - m
        lse = np.log(np.sum(np.exp(shifted), axis=dim, keepdims=True))
        return _MockTensor(shifted - lse)


class _MockTorch:
    @staticmethod
    def logaddexp(a: _MockTensor, b: _MockTensor) -> _MockTensor:
        return _MockTensor(np.logaddexp(a.arr, b.arr))

    @staticmethod
    def exp(a: _MockTensor) -> _MockTensor:
        return _MockTensor(np.exp(a.arr))


@pytest.fixture
def mock_torch(monkeypatch):
    monkeypatch.setattr(losses_mod, "torch", _MockTorch)
    monkeypatch.setattr(losses_mod, "F", _MockF)
    monkeypatch.setattr(losses_mod, "_IMPORT_ERROR", None)
    return _MockTensor


# ---------------------------------------------------------------------------
# 1. DistiLLM-2 Contrastive Skew-KL tests
# ---------------------------------------------------------------------------

def test_distillm2_nonnegative_and_zero_iff_equal(mock_torch):
    rng = np.random.default_rng(123)
    logits = rng.normal(size=(8, 32))
    t = mock_torch(logits)
    # Shift by a constant per row: identical softmax distribution => zero loss.
    s_same = mock_torch(logits + rng.normal(size=(8, 1)) * 5.0)

    for alpha in (0.05, 0.1, 0.5):
        sf = losses_mod.skew_forward_kl(s_same, t, alpha=alpha).item()
        sr = losses_mod.skew_reverse_kl(s_same, t, alpha=alpha).item()
        dc = losses_mod.distillm2_contrastive_loss(s_same, t, alpha=alpha).item()
        assert sf == pytest.approx(0.0, abs=1e-12)
        assert sr == pytest.approx(0.0, abs=1e-12)
        assert dc == pytest.approx(0.0, abs=1e-12)

    # Distinct distributions => strictly positive.
    s_diff = mock_torch(logits + rng.normal(scale=0.5, size=(8, 32)))
    for alpha in (0.05, 0.1, 0.5):
        sf = losses_mod.skew_forward_kl(s_diff, t, alpha=alpha).item()
        sr = losses_mod.skew_reverse_kl(s_diff, t, alpha=alpha).item()
        dc = losses_mod.distillm2_contrastive_loss(s_diff, t, alpha=alpha).item()
        assert sf > 0.0
        assert sr > 0.0
        assert dc == pytest.approx(0.5 * sf + 0.5 * sr, rel=1e-12)


def test_distillm2_bounded_loss_and_finite_gradients_on_disjoint_support(mock_torch):
    """Under extreme disjoint support, unskewed KL explodes while skew-KL stays <= log(1/alpha)."""
    alpha = 0.1
    # Teacher puts ~100% mass on token 0; student puts ~100% mass on token 1.
    teacher_np = np.array([[60.0, -60.0, -60.0, -60.0]])
    student_np = np.array([[-60.0, 60.0, -60.0, -60.0]])
    t = mock_torch(teacher_np)
    s = mock_torch(student_np)

    upper_bound = math.log(1.0 / alpha)
    unskewed_fwd = losses_mod.skew_forward_kl(s, t, alpha=0.0).item()
    unskewed_rev = losses_mod.skew_reverse_kl(s, t, alpha=0.0).item()
    skew_fwd = losses_mod.skew_forward_kl(s, t, alpha=alpha).item()
    skew_rev = losses_mod.skew_reverse_kl(s, t, alpha=alpha).item()
    contrastive = losses_mod.distillm2_contrastive_loss(s, t, alpha=alpha).item()

    assert unskewed_fwd > 100.0
    assert unskewed_rev > 100.0
    assert 0.0 < skew_fwd <= upper_bound + 1e-9
    assert 0.0 < skew_rev <= upper_bound + 1e-9
    assert 0.0 < contrastive <= upper_bound + 1e-9
    assert skew_fwd < unskewed_fwd / 40.0
    assert skew_rev < unskewed_rev / 40.0

    # Central finite-difference gradients w.r.t. student logits must be finite and bounded.
    eps = 1e-4
    for fn in (
        lambda x: losses_mod.skew_forward_kl(mock_torch(x), t, alpha=alpha).item(),
        lambda x: losses_mod.skew_reverse_kl(mock_torch(x), t, alpha=alpha).item(),
        lambda x: losses_mod.distillm2_contrastive_loss(mock_torch(x), t, alpha=alpha).item(),
    ):
        grad = np.zeros_like(student_np)
        for j in range(student_np.shape[1]):
            p = student_np.copy()
            m = student_np.copy()
            p[0, j] += eps
            m[0, j] -= eps
            grad[0, j] = (fn(p) - fn(m)) / (2.0 * eps)
        assert np.all(np.isfinite(grad))
        assert float(np.max(np.abs(grad))) <= 2.0


def test_distillm2_dual_trajectory_temperature_and_validation(mock_torch):
    rng = np.random.default_rng(7)
    s_t = mock_torch(rng.normal(size=(4, 16)))
    t_t = mock_torch(rng.normal(size=(4, 16)))
    s_g = mock_torch(rng.normal(size=(4, 16)))
    t_g = mock_torch(rng.normal(size=(4, 16)))

    combined = losses_mod.distillm2_contrastive_loss(
        s_t, t_t, s_g, t_g, alpha=0.2, temperature=2.0, forward_weight=0.6, reverse_weight=0.4,
    ).item()
    expected = (
        0.6 * losses_mod.skew_forward_kl(s_t, t_t, alpha=0.2, temperature=2.0).item()
        + 0.4 * losses_mod.skew_reverse_kl(s_g, t_g, alpha=0.2, temperature=2.0).item()
    )
    assert combined == pytest.approx(expected, rel=1e-12)

    per_tok = losses_mod.skew_forward_kl(s_t, t_t, alpha=0.1, reduction="none").arr
    assert per_tok.shape == (4,)
    assert losses_mod.skew_forward_kl(s_t, t_t, alpha=0.1, reduction="sum").item() == pytest.approx(
        float(per_tok.sum()), rel=1e-12
    )

    with pytest.raises(ValueError):
        losses_mod.skew_forward_kl(s_t, t_t, alpha=1.0)
    with pytest.raises(ValueError):
        losses_mod.skew_reverse_kl(s_t, t_t, alpha=-0.1)
    with pytest.raises(ValueError):
        losses_mod.distillm2_contrastive_loss(s_t, t_t, temperature=0.0)


def test_distillm2_cli_and_ast_wiring(tmp_path):
    # Verify photon_adapter/train_icae.py parser + --dry-run support.
    parser = icae_build_parser()
    parsed = parser.parse_args([
        "--train", "t.jsonl", "--validation", "v.jsonl", "--gguf", "m.gguf",
        "--output", "o.pt", "--distill-loss", "distillm2", "--skew-alpha", "0.2",
    ])
    assert parsed.distill_loss == "distillm2"
    assert parsed.skew_alpha == pytest.approx(0.2)

    train_f = tmp_path / "train.jsonl"
    val_f = tmp_path / "val.jsonl"
    train_f.write_text(json.dumps({"document": "doc1", "question": "q1", "response": "a1"}) + "\n")
    val_f.write_text(json.dumps({"document": "doc2", "question": "q2", "response": "a2"}) + "\n")
    out_pt = tmp_path / "icae.pt"
    rc = icae_main([
        "--train", str(train_f), "--validation", str(val_f), "--gguf", str(tmp_path / "m.gguf"),
        "--output", str(out_pt), "--distill-loss", "distillm2", "--skew-alpha", "0.15", "--dry-run",
    ])
    assert rc == 0
    plan = json.loads(out_pt.with_suffix(".plan.json").read_text())
    assert plan["distill_loss"] == "distillm2"
    assert plan["skew_alpha"] == pytest.approx(0.15)

    # AST verification of calibrate.py (torch-free).
    cal_tree = ast.parse((ROOT / "calibrate.py").read_text(encoding="utf-8"))
    fn_args = {
        node.name: [a.arg for a in node.args.args]
        for node in ast.walk(cal_tree)
        if isinstance(node, ast.FunctionDef)
    }
    assert "add_distill_args" in fn_args
    assert "distill_loss" in fn_args["nll"] and "skew_alpha" in fn_args["nll"]
    assert "distill_loss" in fn_args["mtp_batch_loss"] and "skew_alpha" in fn_args["mtp_batch_loss"]
    cal_src = (ROOT / "calibrate.py").read_text(encoding="utf-8")
    assert "distillm2_contrastive_loss" in cal_src
    assert "--distill-loss" in cal_src and "--skew-alpha" in cal_src


# ---------------------------------------------------------------------------
# 2. HiZOO Diagonal-Hessian Preconditioned ZO tests
# ---------------------------------------------------------------------------

def test_hizoo_speedup_vs_mezo_on_ill_conditioned_quadratic():
    """HiZOO must significantly outperform vanilla MeZO/SPSA on a kappa=1000 quadratic."""
    rng = np.random.default_rng(42)
    dim = 16
    diag_h = np.geomspace(1.0, 1000.0, dim)  # condition number kappa = 1000
    theta_star = rng.normal(size=dim)

    def quad(theta):
        diff = theta - theta_star
        return 0.5 * float(np.sum(diag_h * diff * diff))

    init_loss = quad(np.zeros(dim))
    steps = 1000

    # Vanilla MeZO/SPSA (best stable learning rate on kappa=1000).
    mezo_rng = np.random.default_rng(0)
    th_mezo = np.zeros(dim)
    for _ in range(steps):
        z = mezo_rng.standard_normal(dim)
        g_dir = (quad(th_mezo + 1e-3 * z) - quad(th_mezo - 1e-3 * z)) / 2e-3
        th_mezo = th_mezo - 3e-4 * g_dir * z
    mezo_final = quad(th_mezo)

    # HiZOO (3-point diagonal Hessian + EMA + damping + preconditioned step).
    opt = HiZOOOptimizer(dim=dim, lr=0.01, eps=1e-3, hessian_ema=0.05, damping=1e-3, seed=0)
    th_hizoo = np.zeros(dim)
    for _ in range(steps):
        th_hizoo, _ = opt.step(th_hizoo, quad)
    hizoo_final = quad(th_hizoo)

    assert init_loss > 500.0
    assert hizoo_final < mezo_final / 4.0, (
        f"Expected HiZOO ({hizoo_final:.4f}) to beat MeZO ({mezo_final:.4f}) by >4x"
    )
    # Diagonal Hessian estimate must reflect strong anisotropy (max/min >> 10).
    assert opt.hessian[-1] / opt.hessian[0] > 50.0


def test_hizoo_bounds_and_validation():
    bounds = ((-1.0, 1.0), (0.0, 2.0))
    opt = HiZOOOptimizer(dim=2, lr=0.5, eps=1e-2, bounds=bounds, seed=1)
    th = np.array([0.9, 0.1])
    for _ in range(10):
        th, stats = opt.step(th, lambda x: float((x[0] + 5.0) ** 2 + (x[1] + 5.0) ** 2))
        assert -1.0 <= th[0] <= 1.0
        assert 0.0 <= th[1] <= 2.0
        assert math.isfinite(stats["d2"])
    with pytest.raises(ValueError):
        HiZOOOptimizer(dim=0)
    with pytest.raises(ValueError):
        HiZOOOptimizer(dim=2, hessian_ema=0.0)


# ---------------------------------------------------------------------------
# 3. LOZO Low-Rank Perturbation ZO tests
# ---------------------------------------------------------------------------

def test_lozo_speedup_variance_and_memory_vs_mezo():
    """LOZO must beat MeZO in final loss, raw gradient variance, and state memory."""
    rng = np.random.default_rng(42)
    m, n, true_r = 24, 24, 2
    w_star = (rng.normal(size=(m, true_r)) @ rng.normal(size=(true_r, n))) / math.sqrt(true_r)
    q_x, _ = np.linalg.qr(rng.normal(size=(n, true_r)))
    x_cal = q_x @ rng.normal(size=(true_r, 8))
    y_cal = w_star @ x_cal

    def reg_loss(w):
        res = w @ x_cal - y_cal
        return 0.5 * float(np.mean(res * res))

    w0 = np.zeros((m, n))
    eps = 1e-3

    # 1. Measure raw gradient norm variance at W = 0.
    var_rng = np.random.default_rng(11)
    mezo_norms, lozo_norms = [], []
    lozo_probe = LOZOOptimizer((m, n), rank=4, nu=20, lr=6.0, eps=eps, momentum=0.5, seed=11)
    for _ in range(150):
        zm = var_rng.standard_normal((m, n))
        gm = ((reg_loss(w0 + eps * zm) - reg_loss(w0 - eps * zm)) / (2.0 * eps)) * zm
        mezo_norms.append(float(np.sum(gm * gm)))

        _, z_map = lozo_probe.sample_perturbation()
        zl = z_map["matrix"]
        gl = ((reg_loss(w0 + eps * zl) - reg_loss(w0 - eps * zl)) / (2.0 * eps)) * zl
        lozo_norms.append(float(np.sum(gl * gl)))
    assert float(np.mean(lozo_norms)) < float(np.mean(mezo_norms)) / 100.0

    # 2. Verify convergence speedup over 400 steps (best tuned MeZO vs LOZO).
    steps = 400
    mezo_rng = np.random.default_rng(7)
    w_mezo = np.zeros((m, n))
    for _ in range(steps):
        z = mezo_rng.standard_normal((m, n))
        g_dir = (reg_loss(w_mezo + eps * z) - reg_loss(w_mezo - eps * z)) / (2.0 * eps)
        w_mezo = w_mezo - 0.8 * g_dir * z
    mezo_final = reg_loss(w_mezo)

    lozo = LOZOOptimizer((m, n), rank=4, nu=20, lr=10.0, eps=eps, momentum=0.5, seed=7)
    w_lozo = np.zeros((m, n))
    refreshes = 0
    for _ in range(steps):
        w_lozo, stats = lozo.step(w_lozo, reg_loss)
        if stats["v_refreshed"]:
            refreshes += 1
    lozo_final = reg_loss(w_lozo)

    assert refreshes == (steps - 1) // 20
    assert lozo_final < mezo_final / 3.0, (
        f"Expected LOZO ({lozo_final:.6f}) to beat MeZO ({mezo_final:.6f}) by >3x"
    )
    # State memory must be strictly smaller than full matrix size for r << min(m, n).
    assert lozo.state_memory_elements() < lozo.full_memory_elements()


def test_lozo_sidecar_dict_and_native_cli_wiring(monkeypatch, tmp_path):
    """Verify multi-matrix dict mode and --zo-method hizoo / lozo end-to-end wiring."""
    parser = add_zo_args(argparse.ArgumentParser())
    for method in ("coordinate", "hizoo", "lozo"):
        ns = parser.parse_args(["--zo-method", method])
        assert ns.zo_method == method

    # Multi-matrix sidecar dict mode (chunk_down, chunk_up, converter_down, converter_up).
    shapes = {
        "chunk_down": (4, 32),
        "chunk_up": (8, 4),
        "converter_down": (4, 8),
        "converter_up": (16, 4),
    }
    opt = LOZOOptimizer(shapes, rank=2, nu=5, lr=0.1, eps=1e-2, seed=3)
    params = {k: np.zeros(s, dtype=np.float64) for k, s in shapes.items()}
    targets = {k: np.ones(s, dtype=np.float64) * 0.25 for k, s in shapes.items()}

    def obj(p):
        return sum(float(np.mean((p[k] - targets[k]) ** 2)) for k in shapes)

    loss0 = obj(params)
    for _ in range(25):
        params, _ = opt.step(params, obj)
    assert obj(params) < loss0

    # End-to-end mocked calibrate_native.train for both --zo-method hizoo and lozo.
    import calibrate_native as calibration

    table = SimpleNamespace(name="token_embd.weight", shape=(4,), data=np.ones((4, 4)), tensor_type=None)
    monkeypatch.setattr(calibration, "GGUFReader", lambda _: SimpleNamespace(tensors=[table]))
    monkeypatch.setattr(calibration, "dequantize", lambda sample, _: sample)
    monkeypatch.setattr(calibration, "examples", lambda path: [{"prompt": str(path)}])
    monkeypatch.setattr(calibration, "tokenize", lambda _w, _s, rows, *_: [
        dict(rows[0], ids=list(range(8)), prompt_tokens=4),
    ])
    monkeypatch.setattr(calibration, "digest", lambda _: "digest")
    captured = []
    monkeypatch.setattr(
        calibration,
        "write_sidecar",
        lambda _p, _s, _c, audit, tensors: captured.append((audit, tensors)),
    )

    class _MockEngine:
        def __enter__(self):
            self.stdin = io.StringIO()
            self.stdout = self
            return self

        def __exit__(self, *_):
            pass

        def wait(self, _timeout):
            pass

        def readline(self):
            req = json.loads(self.stdin.getvalue().splitlines()[-1])
            _, tensors = captured[-1]
            gain = float(tensors["converter_gate"][0, 0])
            cd_norm = float(np.linalg.norm(tensors["chunk_down"]))
            nll = 1.5 + (gain - 0.25) ** 2 + 0.1 * abs(cd_norm - 0.1)
            return json.dumps({
                "teacher_prefix_policy": req["teacher_prefix_policy"],
                "nll": nll,
                "tokens": 4,
                "teacher_latent_rows_peak": 0,
                "serving_latent_prefix_eligible": False,
            })

    monkeypatch.setattr(calibration.subprocess, "Popen", lambda *_, **__: _MockEngine())
    for method in ("hizoo", "lozo"):
        args = SimpleNamespace(
            chunk=4, prefix=2, rank=2, tail=0, steps=4,
            train=tmp_path / "train", validation=tmp_path / "val",
            calibration_max_tokens=16, worker=tmp_path / "worker",
            calibration_device="cpu", zo_method=method, zo_lr=0.05, zo_eps=1e-2,
            lozo_rank=2, lozo_nu=2,
        )
        audit = calibration.train(args, "model.gguf", "sha", tmp_path / f"out_{method}.gguf")
        assert audit["zo_method"] == method
        assert math.isfinite(audit["validation_nll_final"])
