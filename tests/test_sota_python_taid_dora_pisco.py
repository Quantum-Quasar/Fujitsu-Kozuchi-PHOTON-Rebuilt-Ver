"""Torch-free verification tests for SOTA Python Adapter & Calibration PR B:
- TAID (ICLR 2025 Spotlight, arXiv:2501.16937)
- DoRA (ICML 2024 Oral, arXiv:2402.09353)
- LoRA+ (ICML 2024, arXiv:2402.12354)
- Schedule-Free AdamW (NeurIPS 2024, arXiv:2405.15682)
- PISCO Self-Distillation (ACL 2025 Findings, arXiv:2501.16075)
- Activation Beacon Ratio Sampling (ICLR 2025, arXiv:2401.03462)
- DuoAttention Sink/Head-Aware KV Cache (ICLR 2025, arXiv:2410.10819)
"""
from __future__ import annotations

import ast
import importlib
import json
import random
import sys
import tempfile
import types
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from photon_adapter.icae_encoder import (
    ICAEEncoder,
    active_soft_tokens_for_ratio,
    sample_beacon_ratio,
)
from photon_adapter.kv_cache import keep_last_kv
from photon_adapter.lora import LoRAConfig, describe_phase3
from photon_adapter.lora_inject import build_lora_plus_param_groups
from photon_adapter.losses import (
    isolated_qa_kl,
    response_kl_loss,
    taid_interpolation_weight,
)
from photon_adapter.train_encoder import main as train_encoder_main
from photon_adapter.train_icae import main as train_icae_main


# ---------------------------------------------------------------------------
# Lightweight NumPy-backed mock torch for executing real torch code paths
# without installing PyTorch.
# ---------------------------------------------------------------------------

class _MockTensor:
    def __init__(self, data, requires_grad: bool = False):
        self._arr = np.array(data, dtype=np.float64, copy=True)
        self.requires_grad = requires_grad
        self.grad: _MockTensor | None = None
        self.dtype = self._arr.dtype

    @property
    def data(self) -> "_MockTensor":
        return self

    @data.setter
    def data(self, value) -> None:
        arr = value._arr if isinstance(value, _MockTensor) else np.asarray(value, dtype=np.float64)
        self._arr[...] = arr

    @property
    def shape(self):
        return self._arr.shape

    @property
    def ndim(self):
        return self._arr.ndim

    def float(self) -> "_MockTensor":
        return _MockTensor(self._arr.astype(np.float64))

    def to(self, dtype=None, device=None) -> "_MockTensor":
        return _MockTensor(self._arr.copy())

    def detach(self) -> "_MockTensor":
        return _MockTensor(self._arr.copy(), requires_grad=False)

    def clone(self) -> "_MockTensor":
        return _MockTensor(self._arr.copy(), requires_grad=self.requires_grad)

    def requires_grad_(self, flag: bool = True) -> "_MockTensor":
        self.requires_grad = bool(flag)
        return self

    def transpose(self, dim0: int, dim1: int) -> "_MockTensor":
        return _MockTensor(np.swapaxes(self._arr, dim0, dim1))

    def norm(self, p: int = 2, dim: int | None = None) -> "_MockTensor":
        return _MockTensor(np.linalg.norm(self._arr, ord=p, axis=dim))

    def clamp_min(self, min_val: float) -> "_MockTensor":
        return _MockTensor(np.maximum(self._arr, min_val))

    def unsqueeze(self, dim: int) -> "_MockTensor":
        return _MockTensor(np.expand_dims(self._arr, axis=dim))

    def expand(self, *sizes) -> "_MockTensor":
        target = [
            self._arr.shape[i] if s == -1 else s
            for i, s in enumerate(sizes)
        ]
        return _MockTensor(np.broadcast_to(self._arr, target).copy())

    def item(self) -> float:
        return float(self._arr.item())

    def numpy(self) -> np.ndarray:
        return self._arr.copy()

    def __getitem__(self, idx):
        return _MockTensor(self._arr[idx])

    def _unwrap(self, other):
        return other._arr if isinstance(other, _MockTensor) else other

    def __add__(self, other):
        return _MockTensor(self._arr + self._unwrap(other))

    def __radd__(self, other):
        return _MockTensor(self._unwrap(other) + self._arr)

    def __sub__(self, other):
        return _MockTensor(self._arr - self._unwrap(other))

    def __rsub__(self, other):
        return _MockTensor(self._unwrap(other) - self._arr)

    def __mul__(self, other):
        return _MockTensor(self._arr * self._unwrap(other))

    def __rmul__(self, other):
        return _MockTensor(self._unwrap(other) * self._arr)

    def __truediv__(self, other):
        return _MockTensor(self._arr / self._unwrap(other))

    def __matmul__(self, other):
        return _MockTensor(self._arr @ self._unwrap(other))

    # In-place ops used by ScheduleFreeAdamW
    def mul_(self, val):
        self._arr *= self._unwrap(val)
        return self

    def addcmul_(self, t1, t2, value: float = 1.0):
        self._arr += value * (self._unwrap(t1) * self._unwrap(t2))
        return self

    def div(self, val):
        return _MockTensor(self._arr / self._unwrap(val))

    def sqrt(self):
        return _MockTensor(np.sqrt(self._arr))

    def add_(self, val, alpha: float = 1.0):
        self._arr += alpha * self._unwrap(val)
        return self

    def add(self, val, alpha: float = 1.0):
        return _MockTensor(self._arr + alpha * self._unwrap(val))

    def sub_(self, val, alpha: float = 1.0):
        self._arr -= alpha * self._unwrap(val)
        return self

    def lerp_(self, end, weight: float):
        self._arr = self._arr + weight * (self._unwrap(end) - self._arr)
        return self


def _build_mock_torch():
    mock_torch = types.ModuleType("torch")
    mock_nn = types.ModuleType("torch.nn")
    mock_F = types.ModuleType("torch.nn.functional")
    mock_init = types.ModuleType("torch.nn.init")
    mock_optim = types.ModuleType("torch.optim")

    class _NoGrad:
        def __call__(self, fn):
            return fn

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    class _Parameter(_MockTensor):
        def __init__(self, data, requires_grad: bool = True):
            super().__init__(data._arr if isinstance(data, _MockTensor) else data, requires_grad=requires_grad)

    class _Module:
        def __init__(self):
            pass

        def parameters(self):
            for val in self.__dict__.values():
                if isinstance(val, _Parameter):
                    yield val
                elif isinstance(val, _Module):
                    yield from val.parameters()

        def __call__(self, *args, **kwargs):
            return self.forward(*args, **kwargs)

    class _Linear(_Module):
        def __init__(self, in_features: int, out_features: int, bias: bool = True):
            super().__init__()
            self.in_features = in_features
            self.out_features = out_features
            rng = np.random.default_rng(1234)
            self.weight = _Parameter(rng.standard_normal((out_features, in_features)) * 0.5)
            self.bias = _Parameter(rng.standard_normal((out_features,)) * 0.1) if bias else None

        def forward(self, x: _MockTensor) -> _MockTensor:
            out = x @ self.weight.transpose(0, 1)
            if self.bias is not None:
                out = out + self.bias
            return out

    class _Optimizer:
        def __init__(self, params, defaults):
            self.defaults = dict(defaults)
            self.state: dict = {}
            self.param_groups = []
            items = list(params)
            if items and isinstance(items[0], dict):
                for group in items:
                    merged = dict(defaults)
                    merged.update(group)
                    merged["params"] = list(group["params"])
                    self.param_groups.append(merged)
            else:
                merged = dict(defaults)
                merged["params"] = items
                self.param_groups.append(merged)
            for group in self.param_groups:
                for p in group["params"]:
                    self.state.setdefault(p, {})

        def zero_grad(self):
            for group in self.param_groups:
                for p in group["params"]:
                    p.grad = None

    def _log_softmax(x: _MockTensor, dim: int = -1) -> _MockTensor:
        arr = x._arr
        m = np.max(arr, axis=dim, keepdims=True)
        shifted = arr - m
        lse = np.log(np.sum(np.exp(shifted), axis=dim, keepdims=True))
        return _MockTensor(shifted - lse)

    def _kl_div(inp: _MockTensor, target: _MockTensor, log_target: bool = False, reduction: str = "batchmean") -> _MockTensor:
        if not log_target:
            raise NotImplementedError("mock kl_div supports log_target=True")
        elem = np.exp(target._arr) * (target._arr - inp._arr)
        if reduction == "sum":
            return _MockTensor(np.sum(elem))
        if reduction == "batchmean":
            return _MockTensor(np.sum(elem) / inp._arr.shape[0])
        if reduction == "none":
            return _MockTensor(elem)
        raise ValueError(f"unsupported reduction: {reduction}")

    def _linear(x: _MockTensor, weight: _MockTensor, bias: _MockTensor | None = None) -> _MockTensor:
        out = x @ weight.transpose(0, 1)
        if bias is not None:
            out = out + bias
        return out

    def _kaiming_uniform_(t: _MockTensor, a: float = 0.0):
        rng = np.random.default_rng(7)
        bound = np.sqrt(6.0 / ((1.0 + a * a) * max(1, t.shape[-1])))
        t._arr[...] = rng.uniform(-bound, bound, size=t.shape)
        return t

    def _zeros_(t: _MockTensor):
        t._arr.fill(0.0)
        return t

    mock_F.log_softmax = _log_softmax
    mock_F.kl_div = _kl_div
    mock_F.linear = _linear

    mock_init.kaiming_uniform_ = _kaiming_uniform_
    mock_init.zeros_ = _zeros_

    mock_nn.Module = _Module
    mock_nn.Parameter = _Parameter
    mock_nn.Linear = _Linear
    mock_nn.functional = mock_F
    mock_nn.init = mock_init

    mock_optim.Optimizer = _Optimizer

    mock_torch.Tensor = _MockTensor
    mock_torch.nn = mock_nn
    mock_torch.optim = mock_optim
    mock_torch.no_grad = _NoGrad
    mock_torch.enable_grad = _NoGrad
    mock_torch.zeros = lambda *shape: _MockTensor(np.zeros(shape, dtype=np.float64))
    mock_torch.zeros_like = lambda t: _MockTensor(np.zeros_like(t._arr))
    mock_torch.randn = lambda *shape: _MockTensor(np.random.default_rng(99).standard_normal(shape))
    mock_torch.cat = lambda tensors, dim=0: _MockTensor(np.concatenate([t._arr for t in tensors], axis=dim))
    mock_torch.float32 = np.float32
    mock_torch.float16 = np.float16
    mock_torch.bfloat16 = np.float32

    return {
        "torch": mock_torch,
        "torch.nn": mock_nn,
        "torch.nn.functional": mock_F,
        "torch.nn.init": mock_init,
        "torch.optim": mock_optim,
    }


@contextmanager
def _with_mock_torch_modules(*module_names: str):
    mock_pkgs = _build_mock_torch()
    saved_torch = {k: sys.modules.get(k) for k in mock_pkgs}
    saved_mods = {name: sys.modules.get(name) for name in module_names}
    try:
        sys.modules.update(mock_pkgs)
        loaded = []
        for name in module_names:
            sys.modules.pop(name, None)
            loaded.append(importlib.import_module(name))
        yield mock_pkgs["torch"], loaded
    finally:
        for name, orig in saved_mods.items():
            if orig is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = orig
        for k, orig in saved_torch.items():
            if orig is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = orig


# ===========================================================================
# 1. TAID Tests (Sakana AI, ICLR 2025 Spotlight, arXiv:2501.16937)
# ===========================================================================

def test_taid_interpolation_weight_and_docstring_fix():
    assert taid_interpolation_weight(0.0, t_start=0.4, t_end=1.0) == pytest.approx(0.4)
    assert taid_interpolation_weight(0.5, t_start=0.4, t_end=1.0) == pytest.approx(0.7)
    assert taid_interpolation_weight(1.0, t_start=0.4, t_end=1.0) == pytest.approx(1.0)
    # Clamping outside [0, 1]
    assert taid_interpolation_weight(-0.5, t_start=0.4, t_end=1.0) == pytest.approx(0.4)
    assert taid_interpolation_weight(2.0, t_start=0.4, t_end=1.0) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        taid_interpolation_weight(0.5, t_start=-0.1, t_end=1.0)

    # Docstring inversion fix in losses.py (lines 106 & 183)
    assert "KL(teacher || student)" in (response_kl_loss.__doc__ or "")
    assert "KL(student || teacher)" not in (response_kl_loss.__doc__ or "")
    assert "KL(teacher || student)" in (isolated_qa_kl.__doc__ or "")
    assert "KL(student || teacher)" not in (isolated_qa_kl.__doc__ or "")


def test_taid_kl_loss_boundary_identities_and_gradient_flow():
    rng = np.random.default_rng(42)
    s_np = rng.standard_normal((6, 11))
    t_np = rng.standard_normal((6, 11)) * 1.5

    def _softmax(x):
        e = np.exp(x - np.max(x, axis=-1, keepdims=True))
        return e / np.sum(e, axis=-1, keepdims=True)

    def _forward_kl(p_target, p_student):
        return float(np.sum(p_target * (np.log(p_target + 1e-30) - np.log(p_student + 1e-30))) / p_target.shape[0])

    with _with_mock_torch_modules("photon_adapter.losses") as (mt, (losses_mod,)):
        s_t = mt.Tensor(s_np)
        t_t = mt.Tensor(t_np)

        # Boundary 1: t = 0 -> student-anchored -> KL == 0
        loss_t0 = losses_mod.taid_kl_loss(s_t, t_t, progress=0.0, t_start=0.0, t_end=1.0).item()
        assert loss_t0 == pytest.approx(0.0, abs=1e-12)

        # Boundary 2: t = 1 -> teacher-anchored -> exact forward KL(teacher || student)
        loss_t1 = losses_mod.taid_kl_loss(s_t, t_t, progress=1.0, t_start=0.4, t_end=1.0).item()
        expected_t1 = _forward_kl(_softmax(t_np), _softmax(s_np))
        assert loss_t1 == pytest.approx(expected_t1, rel=1e-10, abs=1e-12)

        # Interior points: non-negative and smoothly increasing with t
        prev = loss_t0
        for prog in (0.0, 0.25, 0.5, 0.75, 1.0):
            val = losses_mod.taid_kl_loss(s_t, t_t, progress=prog, t_start=0.0, t_end=1.0).item()
            assert val >= 0.0
            assert val >= prev - 1e-12
            prev = val

        # Temperature scaling & reduction="sum"
        tau = 2.0
        loss_tau = losses_mod.taid_kl_loss(s_t, t_t, progress=0.5, t_start=0.4, t_end=1.0, temperature=tau).item()
        p_t_tau = _softmax((0.3 * s_np + 0.7 * t_np) / tau)
        p_s_tau = _softmax(s_np / tau)
        assert loss_tau == pytest.approx(_forward_kl(p_t_tau, p_s_tau) * (tau ** 2), rel=1e-10)

        loss_sum = losses_mod.taid_kl_loss(s_t, t_t, progress=1.0, reduction="sum").item()
        assert loss_sum == pytest.approx(loss_t1 * s_np.shape[0], rel=1e-10)

    # Gradient flow check in NumPy (stop-gradient on interpolated target):
    # d/dz_s [ T^2 * KL(sg(p_t) || p_s) ] = (T / N) * (p_s - p_t)
    t_val = 0.6
    tau = 1.5
    p_target_sg = _softmax(((1.0 - t_val) * s_np + t_val * t_np) / tau)

    def _taid_fixed_target(z_s):
        p_s = _softmax(z_s / tau)
        return _forward_kl(p_target_sg, p_s) * (tau ** 2)

    analytic_grad = (tau / s_np.shape[0]) * (_softmax(s_np / tau) - p_target_sg)
    eps = 1e-6
    for i, j in [(0, 0), (2, 5), (5, 10)]:
        s_plus = s_np.copy()
        s_minus = s_np.copy()
        s_plus[i, j] += eps
        s_minus[i, j] -= eps
        fd_grad = (_taid_fixed_target(s_plus) - _taid_fixed_target(s_minus)) / (2.0 * eps)
        assert fd_grad == pytest.approx(analytic_grad[i, j], rel=1e-5, abs=1e-7)


def test_calibrate_wires_taid_loraplus_schedulefree_ast():
    tree = ast.parse((ROOT / "calibrate.py").read_text(encoding="utf-8"))
    func_names = {node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
    assert {"nll", "mtp_batch_loss", "train_mtp", "train"}.issubset(func_names)
    src = (ROOT / "calibrate.py").read_text(encoding="utf-8")
    assert "taid_kl_loss" in src
    assert "ScheduleFreeAdamW" in src
    assert "build_lora_plus_param_groups" in src


# ===========================================================================
# 2. DoRA Tests (NVIDIA/HKUST, ICML 2024 Oral, arXiv:2402.09353)
# ===========================================================================

def test_lora_config_use_dora_backward_compat():
    default_cfg = LoRAConfig()
    assert default_cfg.use_dora is False
    plan_default = describe_phase3(default_cfg)
    assert plan_default["use_dora"] is False

    dora_cfg = LoRAConfig(rank=16, use_dora=True)
    plan_dora = describe_phase3(dora_cfg)
    assert plan_dora["use_dora"] is True and plan_dora["rank"] == 16


def test_dora_exact_math_and_base_weight_immutability():
    with _with_mock_torch_modules("photon_adapter.lora_inject") as (mt, (lora_mod,)):
        base = mt.nn.Linear(in_features=8, out_features=6, bias=True)
        w0_snapshot = base.weight.numpy().copy()
        b0_snapshot = base.bias.numpy().copy()

        dora = lora_mod.LoRALinear(base, rank=4, alpha=8.0, use_dora=True)
        assert dora.use_dora is True
        assert dora.magnitude is not None
        np.testing.assert_allclose(
            dora.magnitude.numpy(),
            np.linalg.norm(w0_snapshot, ord=2, axis=1),
            rtol=1e-12,
            atol=1e-12,
        )

        x_np = np.random.default_rng(11).standard_normal((3, 8))
        x = mt.Tensor(x_np)

        # At B = 0 init: DoRA output MUST equal base(x) identically!
        y_init = dora(x).numpy()
        y_base = base(x).numpy()
        np.testing.assert_allclose(y_init, y_base, rtol=1e-12, atol=1e-12)

        # After nonzero B and updated magnitude m: matches exact W' = m * (W0 + s*BA) / ||W0 + s*BA||_c
        rng = np.random.default_rng(22)
        dora.lora_B.data = mt.Tensor(rng.standard_normal(dora.lora_B.shape) * 0.25)
        dora.magnitude.data = mt.Tensor(dora.magnitude.numpy() * 1.15)

        y_dora = dora(x).numpy()
        w_eff = w0_snapshot + (dora.lora_B.numpy() @ dora.lora_A.numpy()) * dora.scaling
        w_norm = np.maximum(np.linalg.norm(w_eff, ord=2, axis=1, keepdims=True), 1e-12)
        w_prime = dora.magnitude.numpy()[:, None] * (w_eff / w_norm)
        y_expected = x_np @ w_prime.T + b0_snapshot
        np.testing.assert_allclose(y_dora, y_expected, rtol=1e-11, atol=1e-11)

        # Base weight MUST remain 100% bit-for-bit untouched
        np.testing.assert_array_equal(base.weight.numpy(), w0_snapshot)
        np.testing.assert_array_equal(base.bias.numpy(), b0_snapshot)

        # Disabled mode falls back cleanly to frozen base(x)
        dora.enabled = False
        np.testing.assert_allclose(dora(x).numpy(), y_base, rtol=1e-12, atol=1e-12)


# ===========================================================================
# 3. LoRA+ & Schedule-Free AdamW Tests (ICML 2024 & NeurIPS 2024)
# ===========================================================================

def test_lora_plus_param_group_lr_separation():
    class _FakeParam:
        def __init__(self, tag: str, requires_grad: bool = True):
            self.tag = tag
            self.requires_grad = requires_grad

    named_params = [
        ("memory_embeddings", _FakeParam("mem")),
        ("lora.0.lora_A", _FakeParam("a0")),
        ("lora.0.lora_B", _FakeParam("b0")),
        ("lora.0.magnitude", _FakeParam("m0")),
        ("chunk_down.weight", _FakeParam("cd")),
        ("chunk_up.weight", _FakeParam("cu")),
        ("converter_down.weight", _FakeParam("cvd")),
        ("converter_up.weight", _FakeParam("cvu")),
        ("stage_up.0.weight", _FakeParam("su0")),
        ("frozen.lora_B", _FakeParam("frozen_b", requires_grad=False)),
    ]
    base_lr = 1e-4
    ratio = 8.0
    groups = build_lora_plus_param_groups(named_params, base_lr=base_lr, ratio=ratio)
    assert len(groups) == 2

    by_name = {g["group_name"]: g for g in groups}
    assert by_name["lora_A_base"]["lr"] == pytest.approx(base_lr)
    assert by_name["lora_B_high"]["lr"] == pytest.approx(base_lr * ratio)

    base_tags = {p.tag for p in by_name["lora_A_base"]["params"]}
    high_tags = {p.tag for p in by_name["lora_B_high"]["params"]}
    assert base_tags == {"mem", "a0", "m0", "cd", "cvd"}
    assert high_tags == {"b0", "cu", "cvu", "su0"}
    assert "frozen_b" not in (base_tags | high_tags)

    with pytest.raises(ValueError):
        build_lora_plus_param_groups(named_params, base_lr=0.0, ratio=8.0)
    with pytest.raises(ValueError):
        build_lora_plus_param_groups(named_params, base_lr=1e-4, ratio=0.0)


def test_schedulefree_adamw_convergence_and_mode_switch():
    with _with_mock_torch_modules("photon_adapter.lora_inject") as (mt, (lora_mod,)):
        # Ill-conditioned quadratic: f(w) = 0.5 * (100*w0^2 + 1*w1^2 + 0.1*w2^2)
        hess_diag = np.array([100.0, 1.0, 0.1], dtype=np.float64)
        w = mt.nn.Parameter(np.array([3.0, -4.0, 5.0], dtype=np.float64))
        init_loss = 0.5 * float(np.sum(hess_diag * (w.numpy() ** 2)))

        opt = lora_mod.ScheduleFreeAdamW([w], lr=0.2, betas=(0.9, 0.999), warmup_steps=5)

        for _ in range(400):
            opt.zero_grad()
            w.grad = mt.Tensor(hess_diag * w.numpy())
            opt.step()

        # Verify train <-> eval primal-averaging round-trip identity
        y_before = w.numpy().copy()
        opt.eval()
        x_eval = w.numpy().copy()
        eval_loss = 0.5 * float(np.sum(hess_diag * (x_eval ** 2)))
        opt.train()
        y_after = w.numpy().copy()
        np.testing.assert_allclose(y_after, y_before, rtol=1e-12, atol=1e-12)

        assert eval_loss < init_loss * 1e-4
        assert np.max(np.abs(x_eval)) < 0.05

        # Combined LoRA+ param groups + ScheduleFreeAdamW
        p_a = mt.nn.Parameter(np.array([2.0]))
        p_b = mt.nn.Parameter(np.array([2.0]))
        groups = lora_mod.build_lora_plus_param_groups(
            [("lora.0.lora_A", p_a), ("lora.0.lora_B", p_b)],
            base_lr=0.05,
            ratio=8.0,
        )
        opt2 = lora_mod.ScheduleFreeAdamW(groups, lr=0.05)
        assert opt2.param_groups[0]["lr"] == pytest.approx(0.05)
        assert opt2.param_groups[1]["lr"] == pytest.approx(0.40)


# ===========================================================================
# 4. PISCO, Activation Beacon, & DuoAttention Tests
# ===========================================================================

def test_pisco_and_sota_cli_dry_runs():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        train_p = root / "train.jsonl"
        val_p = root / "val.jsonl"
        train_p.write_text(
            json.dumps({"document": "doc one", "question": "q1", "response": "a1"}) + "\n",
            encoding="utf-8",
        )
        val_p.write_text(
            json.dumps({"document": "doc two", "question": "q2", "response": "a2"}) + "\n",
            encoding="utf-8",
        )

        # PISCO mode defaults ae_steps to 0 and records all SOTA flags
        out_pisco = root / "pisco.pt"
        rc = train_icae_main([
            "--train", str(train_p),
            "--validation", str(val_p),
            "--gguf", str(root / "missing.gguf"),
            "--output", str(out_pisco),
            "--distill-mode", "pisco",
            "--distill-loss", "taid",
            "--use-dora",
            "--optimizer", "schedulefree",
            "--lora-plus-ratio", "8.0",
            "--beacon-ratios", "2,4,8,16",
            "--dry-run",
        ])
        assert rc == 0
        plan = json.loads(out_pisco.with_suffix(".plan.json").read_text(encoding="utf-8"))
        assert plan["mode"] == "pisco_self_distill"
        assert plan["distill_mode"] == "pisco"
        assert plan["distill_loss"] == "taid"
        assert plan["use_dora"] is True
        assert plan["optimizer"] == "schedulefree"
        assert plan["lora_plus_ratio"] == pytest.approx(8.0)
        assert plan["beacon_ratios"] == [2, 4, 8, 16]
        ae_stage = next(s for s in plan["curriculum"]["stages"] if s["name"] == "P0_full_ae")
        assert ae_stage["steps"] == 0

        # Default ICAE mode preserves ae_steps=300 backward compatibility
        out_icae = root / "icae.pt"
        rc2 = train_icae_main([
            "--train", str(train_p),
            "--validation", str(val_p),
            "--gguf", str(root / "missing.gguf"),
            "--output", str(out_icae),
            "--dry-run",
        ])
        assert rc2 == 0
        plan2 = json.loads(out_icae.with_suffix(".plan.json").read_text(encoding="utf-8"))
        assert plan2["mode"] == "icae_p0"
        ae_stage2 = next(s for s in plan2["curriculum"]["stages"] if s["name"] == "P0_full_ae")
        assert ae_stage2["steps"] == 300

        # train_encoder.py dry-run with ScheduleFreeAdamW + LoRA+
        enc_train = root / "enc_train.jsonl"
        enc_val = root / "enc_val.jsonl"
        enc_train.write_text(json.dumps({"prompt": "p1", "response": "r1"}) + "\n", encoding="utf-8")
        enc_val.write_text(json.dumps({"prompt": "p2", "response": "r2"}) + "\n", encoding="utf-8")
        enc_out = root / "enc_plan.json"
        rc3 = train_encoder_main([
            "--train", str(enc_train),
            "--validation", str(enc_val),
            "--gguf", str(root / "missing.gguf"),
            "--output", str(enc_out),
            "--optimizer", "schedulefree",
            "--lora-plus-ratio", "8.0",
            "--dry-run",
        ])
        assert rc3 == 0
        enc_plan = json.loads(enc_out.read_text(encoding="utf-8"))
        assert enc_plan["optimizer"] == "schedulefree"
        assert enc_plan["lora_plus_ratio"] == pytest.approx(8.0)


def test_activation_beacon_ratio_sampling_and_dynamic_slicing():
    rng = random.Random(0)
    draws = {sample_beacon_ratio((2, 4, 8, 16), rng=rng) for _ in range(100)}
    assert draws == {2, 4, 8, 16}
    assert ICAEEncoder.sample_beacon_ratio((4, 8), rng=random.Random(1)) in {4, 8}

    assert active_soft_tokens_for_ratio(seq_len=128, max_soft_tokens=64, ratio=2) == 64
    assert active_soft_tokens_for_ratio(seq_len=128, max_soft_tokens=64, ratio=4) == 32
    assert active_soft_tokens_for_ratio(seq_len=128, max_soft_tokens=64, ratio=16) == 8
    assert active_soft_tokens_for_ratio(seq_len=3, max_soft_tokens=64, ratio=16) == 1

    with pytest.raises(ValueError):
        sample_beacon_ratio(())
    with pytest.raises(ValueError):
        sample_beacon_ratio((0, 4))

    # Execute actual ICAEEncoder.encode with active_soft_tokens < soft_tokens under mock torch
    with _with_mock_torch_modules("photon_adapter.lora_inject", "photon_adapter.icae_encoder") as (
        mt,
        (_lora_mod, icae_mod),
    ):
        class _DummyBackbone:
            def __init__(self, width: int):
                attn = types.SimpleNamespace(
                    q_proj=mt.nn.Linear(width, width, bias=False),
                    v_proj=mt.nn.Linear(width, width, bias=False),
                )
                self.layers = [types.SimpleNamespace(self_attn=attn)]

            def __call__(self, inputs_embeds, use_cache=False):
                return types.SimpleNamespace(last_hidden_state=inputs_embeds)

        model = types.SimpleNamespace(model=_DummyBackbone(width=8))
        enc = icae_mod.ICAEEncoder(model, width=8, soft_tokens=16, lora_rank=4, use_dora=True)
        # DoRA magnitude should be included in trainable parameters
        named = dict(enc.named_trainable_parameters())
        assert "lora.0.magnitude" in named

        ctx = mt.Tensor(np.ones((2, 20, 8)))
        mem_full = enc.encode(ctx)
        assert mem_full.shape == (2, 16, 8)
        mem_dyn = enc.encode(ctx, active_soft_tokens=5)
        assert mem_dyn.shape == (2, 5, 8)


def test_duoattention_keep_last_kv_sink_and_head_routing():
    # Shape: (batch=1, heads=4, seq=12, dim=3)
    rng = np.random.default_rng(77)
    k0 = rng.standard_normal((1, 4, 12, 3))
    v0 = rng.standard_normal((1, 4, 12, 3))
    k1 = rng.standard_normal((1, 4, 12, 3))
    v1 = rng.standard_normal((1, 4, 12, 3))
    past = ((k0, v0), (k1, v1))

    # 1. Backward-compatible default: last `keep` positions only
    out_default = keep_last_kv(past, keep=4)
    assert out_default[0][0].shape == (1, 4, 4, 3)
    np.testing.assert_array_equal(out_default[0][0], k0[:, :, -4:, :])

    # 2. Uniform StreamingLLM sink + recent window (no head mask)
    out_sink = keep_last_kv(past, keep=4, sink_tokens=2)
    assert out_sink[0][0].shape == (1, 4, 6, 3)
    np.testing.assert_array_equal(out_sink[0][0][:, :, :2, :], k0[:, :, :2, :])
    np.testing.assert_array_equal(out_sink[0][0][:, :, 2:, :], k0[:, :, -4:, :])

    # No duplicate tokens when seq_len <= sink_tokens + keep
    out_short = keep_last_kv(past, keep=10, sink_tokens=4)
    assert out_short[0][0].shape == (1, 4, 12, 3)
    np.testing.assert_array_equal(out_short[0][0], k0)

    # 3. DuoAttention 2D per-layer head mask:
    # Layer 0: mixed [True, False, True, False] (heads 0,2 retrieval; heads 1,3 streaming)
    # Layer 1: all streaming [False, False, False, False] -> physically compacted to sink+keep=6
    k0_orig = k0.copy()
    mask_2d = [
        [True, False, True, False],
        [False, False, False, False],
    ]
    out_duo = keep_last_kv(past, keep=4, sink_tokens=2, retrieval_head_mask=mask_2d)

    # Layer 0: retrieval heads keep full 12 slots; streaming heads keep [0:2] & [8:12], zero [2:8]
    l0_k, l0_v = out_duo[0]
    assert l0_k.shape == (1, 4, 12, 3)
    np.testing.assert_array_equal(l0_k[:, [0, 2], :, :], k0[:, [0, 2], :, :])
    np.testing.assert_array_equal(l0_v[:, [0, 2], :, :], v0[:, [0, 2], :, :])
    np.testing.assert_array_equal(l0_k[:, [1, 3], :2, :], k0[:, [1, 3], :2, :])
    np.testing.assert_array_equal(l0_k[:, [1, 3], -4:, :], k0[:, [1, 3], -4:, :])
    np.testing.assert_array_equal(l0_k[:, [1, 3], 2:8, :], np.zeros((1, 2, 6, 3)))
    np.testing.assert_array_equal(l0_v[:, [1, 3], 2:8, :], np.zeros((1, 2, 6, 3)))
    # Caller's original tensor was NOT mutated
    np.testing.assert_array_equal(k0, k0_orig)

    # Layer 1: all streaming -> physically compacted to 2 + 4 = 6 slots
    l1_k, l1_v = out_duo[1]
    assert l1_k.shape == (1, 4, 6, 3)
    np.testing.assert_array_equal(l1_k[:, :, :2, :], k1[:, :, :2, :])
    np.testing.assert_array_equal(l1_k[:, :, 2:, :], k1[:, :, -4:, :])

    # Layer all-retrieval preserves full sequence untouched
    out_all_ret = keep_last_kv(past, keep=4, sink_tokens=2, retrieval_head_mask=[True, True, True, True])
    assert out_all_ret[0][0].shape == (1, 4, 12, 3)
    np.testing.assert_array_equal(out_all_ret[0][0], k0)
