"""Round 8 Track 2 tests for adapter architecture & VRAM optimizations.

Runs cleanly without PyTorch installed using pure-NumPy numerical checks,
micro-benchmarks, AST/source invariants, and a lightweight NumPy-backed mock
of the minimal ``torch`` API surface to exercise real control flow.
"""
from __future__ import annotations

import ast
import importlib.util
import sys
import time
import types
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from photon_adapter.encoder import to_soft_param_stats
from photon_adapter.lora import LoRAConfig, compute_lora_scale, describe_phase3

ADAPTER_DIR = ROOT / "photon_adapter"


def _parse_ast(filename: str) -> ast.Module:
    src = (ADAPTER_DIR / filename).read_text(encoding="utf-8")
    return ast.parse(src, filename=filename)


def _find_class_in_ast(tree: ast.Module, class_name: str) -> ast.ClassDef:
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            # Skip the fallback stub class in the else: branch (only has __init__)
            methods = [n.name for n in node.body if isinstance(n, ast.FunctionDef)]
            if len(methods) > 1:
                return node
    raise AssertionError(f"Class {class_name} not found")


# ---------------------------------------------------------------------------
# Lightweight NumPy-backed mock torch harness (isolated per test)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _MockDevice:
    type: str = "cpu"


_CPU_DEVICE = _MockDevice("cpu")
_DETACH_CALLS: list[int] = []


class _MockTensor:
    def __init__(self, arr: np.ndarray, *, requires_grad: bool = False):
        self._arr = np.asarray(arr)
        self.requires_grad = requires_grad
        self.device = _CPU_DEVICE
        self.detached_count = 0

    @property
    def shape(self):
        return self._arr.shape

    @property
    def ndim(self):
        return self._arr.ndim

    @property
    def dtype(self):
        return self._arr.dtype

    @property
    def data(self):
        return self

    def requires_grad_(self, flag: bool = True):
        self.requires_grad = flag
        return self

    def float(self):
        return _MockTensor(self._arr.astype(np.float32), requires_grad=self.requires_grad)

    def to(self, *, device=None, dtype=None):
        arr = self._arr if dtype is None else self._arr.astype(dtype)
        return _MockTensor(arr, requires_grad=self.requires_grad)

    def detach(self):
        _DETACH_CALLS.append(1)
        out = _MockTensor(self._arr.copy(), requires_grad=False)
        out.detached_count = self.detached_count + 1
        return out

    def contiguous(self):
        return self

    def numpy(self):
        return self._arr

    def copy_(self, other: "_MockTensor"):
        self._arr[...] = other._arr
        return self

    def add_(self, other: "_MockTensor"):
        self._arr = self._arr + other._arr
        return self

    def sub_(self, other: "_MockTensor"):
        self._arr = self._arr - other._arr
        return self

    def unsqueeze(self, dim: int):
        return _MockTensor(np.expand_dims(self._arr, axis=dim), requires_grad=self.requires_grad)

    def squeeze(self, dim: int):
        return _MockTensor(np.squeeze(self._arr, axis=dim), requires_grad=self.requires_grad)

    def view(self, *shape):
        return _MockTensor(self._arr.reshape(*shape), requires_grad=self.requires_grad)

    def reshape(self, *shape):
        return _MockTensor(self._arr.reshape(*shape), requires_grad=self.requires_grad)

    def expand(self, *shape):
        target = tuple(s if s != -1 else self._arr.shape[i] for i, s in enumerate(shape))
        return _MockTensor(np.broadcast_to(self._arr, target), requires_grad=self.requires_grad)

    def transpose(self, d0: int, d1: int):
        return _MockTensor(np.swapaxes(self._arr, d0, d1), requires_grad=self.requires_grad)

    def __getitem__(self, idx):
        return _MockTensor(self._arr[idx], requires_grad=self.requires_grad)

    def __add__(self, other):
        val = other._arr if isinstance(other, _MockTensor) else other
        return _MockTensor(self._arr + val, requires_grad=self.requires_grad)

    def __sub__(self, other):
        val = other._arr if isinstance(other, _MockTensor) else other
        return _MockTensor(self._arr - val, requires_grad=self.requires_grad)

    def __mul__(self, other):
        val = other._arr if isinstance(other, _MockTensor) else other
        return _MockTensor(self._arr * val, requires_grad=self.requires_grad)

    def __rmul__(self, other):
        return self.__mul__(other)

    def __matmul__(self, other):
        val = other._arr if isinstance(other, _MockTensor) else other
        return _MockTensor(self._arr @ val, requires_grad=self.requires_grad)


def _load_module_with_mock_torch(module_filename: str, module_alias: str):
    """Load an adapter module in isolation with a minimal NumPy-backed torch stub."""
    checkpoint_calls: list[dict] = []
    grad_enabled = [True]

    fake_torch = types.ModuleType("torch")
    fake_nn = types.ModuleType("torch.nn")
    fake_init = types.ModuleType("torch.nn.init")
    fake_functional = types.ModuleType("torch.nn.functional")
    fake_utils = types.ModuleType("torch.utils")
    fake_ckpt = types.ModuleType("torch.utils.checkpoint")

    class _Module:
        def __init__(self):
            self.training = True

        def train(self, mode: bool = True):
            self.training = mode
            return self

        def eval(self):
            return self.train(False)

        def parameters(self):
            return []

        def __call__(self, *args, **kwargs):
            return self.forward(*args, **kwargs)

    class _Parameter(_MockTensor):
        def __init__(self, data):
            arr = data._arr if isinstance(data, _MockTensor) else np.asarray(data)
            super().__init__(arr, requires_grad=True)

    class _Linear(_Module):
        def __init__(self, in_features: int, out_features: int, bias: bool = True):
            super().__init__()
            self.in_features = in_features
            self.out_features = out_features
            rng = np.random.default_rng(1234 + in_features + out_features)
            self.weight = _Parameter(rng.standard_normal((out_features, in_features)).astype(np.float32) * 0.05)
            self.bias = _Parameter(np.zeros(out_features, dtype=np.float32)) if bias else None

        def parameters(self):
            return [self.weight] + ([self.bias] if self.bias is not None else [])

        def forward(self, x: _MockTensor) -> _MockTensor:
            out = x._arr @ self.weight._arr.T
            if self.bias is not None:
                out = out + self.bias._arr
            return _MockTensor(out, requires_grad=x.requires_grad)

    @contextmanager
    def _no_grad():
        prev = grad_enabled[0]
        grad_enabled[0] = False
        try:
            yield
        finally:
            grad_enabled[0] = prev

    def _checkpoint(fn, *args, use_reentrant: bool = True):
        checkpoint_calls.append({"fn": fn.__name__, "use_reentrant": use_reentrant, "nargs": len(args)})
        return fn(*args)

    def _cat(tensors, dim=0, out=None):
        arr = np.concatenate([t._arr for t in tensors], axis=dim)
        if out is not None:
            out._arr[...] = arr
            return out
        return _MockTensor(arr, requires_grad=any(t.requires_grad for t in tensors))

    def _split(tensor, split_size, dim=0):
        n = tensor.shape[dim]
        indices = list(range(split_size, n, split_size))
        return tuple(_MockTensor(a, requires_grad=tensor.requires_grad) for a in np.split(tensor._arr, indices, axis=dim))

    def _zeros(*shape, dtype=np.float32, device=None):
        if len(shape) == 1 and isinstance(shape[0], tuple):
            shape = shape[0]
        return _MockTensor(np.zeros(shape, dtype=dtype))

    def _ones(*shape, dtype=np.float32, device=None):
        if len(shape) == 1 and isinstance(shape[0], tuple):
            shape = shape[0]
        return _MockTensor(np.ones(shape, dtype=dtype))

    def _randn(*shape):
        rng = np.random.default_rng(7)
        return _MockTensor(rng.standard_normal(shape).astype(np.float32))

    def _arange(n, device=None, dtype=np.int64):
        return _MockTensor(np.arange(n, dtype=dtype))

    def _matmul(a, b):
        return _MockTensor(a._arr @ b._arr, requires_grad=a.requires_grad or b.requires_grad)

    fake_init.zeros_ = lambda t: t._arr.fill(0.0) or t
    fake_init.kaiming_uniform_ = lambda t, a=0: t

    fake_nn.Module = _Module
    fake_nn.Parameter = _Parameter
    fake_nn.Linear = _Linear
    fake_nn.ModuleList = list
    fake_nn.ParameterList = list
    fake_nn.Sequential = lambda *mods: mods
    fake_nn.MultiheadAttention = object
    fake_nn.LayerNorm = object
    fake_nn.init = fake_init
    fake_nn.functional = fake_functional

    fake_ckpt.checkpoint = _checkpoint
    fake_utils.checkpoint = fake_ckpt

    fake_torch.nn = fake_nn
    fake_torch.utils = fake_utils
    fake_torch.Tensor = _MockTensor
    fake_torch.float32 = np.float32
    fake_torch.long = np.int64
    fake_torch.zeros = _zeros
    fake_torch.ones = _ones
    fake_torch.randn = _randn
    fake_torch.arange = _arange
    fake_torch.cat = _cat
    fake_torch.split = _split
    fake_torch.matmul = _matmul
    fake_torch.no_grad = _no_grad
    fake_torch.is_grad_enabled = lambda: grad_enabled[0]

    saved = {}
    injected = {
        "torch": fake_torch,
        "torch.nn": fake_nn,
        "torch.nn.init": fake_init,
        "torch.nn.functional": fake_functional,
        "torch.utils": fake_utils,
        "torch.utils.checkpoint": fake_ckpt,
    }
    reload_keys = list(injected.keys()) + ["photon_adapter.lora_inject", module_alias]
    for key in reload_keys:
        if key in sys.modules:
            saved[key] = sys.modules[key]
            del sys.modules[key]
    sys.modules.update(injected)
    try:
        if module_filename == "icae_encoder.py":
            li_spec = importlib.util.spec_from_file_location(
                "photon_adapter.lora_inject", ADAPTER_DIR / "lora_inject.py"
            )
            li_mod = importlib.util.module_from_spec(li_spec)
            sys.modules["photon_adapter.lora_inject"] = li_mod
            li_spec.loader.exec_module(li_mod)

        spec = importlib.util.spec_from_file_location(module_alias, ADAPTER_DIR / module_filename)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[module_alias] = mod
        spec.loader.exec_module(mod)
        return mod, fake_torch, checkpoint_calls, grad_enabled
    finally:
        for key in reload_keys:
            sys.modules.pop(key, None)
        sys.modules.update(saved)


# ---------------------------------------------------------------------------
# 1. Low-rank `to_soft` parameter/FLOP reduction & numerical equivalence
# ---------------------------------------------------------------------------


def test_to_soft_low_rank_param_and_flop_reduction():
    width, soft_tokens, bottleneck = 2048, 16, 64
    dense = to_soft_param_stats(width, soft_tokens, bottleneck_dim=None)
    low_rank = to_soft_param_stats(width, soft_tokens, bottleneck_dim=bottleneck)

    expected_dense = width * (soft_tokens * width)
    expected_low_rank = width * bottleneck + bottleneck * (soft_tokens * width)
    assert dense["dense_params"] == expected_dense
    assert dense["active_params"] == expected_dense
    assert dense["param_reduction_ratio"] == pytest.approx(1.0)

    assert low_rank["active_params"] == expected_low_rank
    assert low_rank["dense_flops_per_sample"] == 2 * expected_dense
    assert low_rank["active_flops_per_sample"] == 2 * expected_low_rank
    # 67,108,864 / 2,228,224 = 30.1176x reduction
    assert low_rank["param_reduction_ratio"] == pytest.approx(expected_dense / expected_low_rank)
    assert low_rank["param_reduction_ratio"] > 30.0
    assert low_rank["memory_saved_bytes_fp32"] == (expected_dense - expected_low_rank) * 4

    with pytest.raises(ValueError):
        to_soft_param_stats(width, soft_tokens, bottleneck_dim=0)


def test_to_soft_low_rank_numerical_equivalence_and_benchmark():
    rng = np.random.default_rng(42)
    batch, width, soft_tokens, bottleneck = 8, 512, 16, 32
    x = rng.standard_normal((batch, width)).astype(np.float32)
    w_down = rng.standard_normal((bottleneck, width)).astype(np.float32) * 0.05
    w_up = rng.standard_normal((soft_tokens * width, bottleneck)).astype(np.float32) * 0.05

    # Equivalent dense weight W_eff = W_up @ W_down
    w_eff = w_up @ w_down
    dense_out = (x @ w_eff.T).reshape(batch, soft_tokens, width)
    factored_out = ((x @ w_down.T) @ w_up.T).reshape(batch, soft_tokens, width)
    np.testing.assert_allclose(factored_out, dense_out, rtol=1e-4, atol=1e-5)

    # Benchmark dense vs factored projection in NumPy
    iters = 40
    t0 = time.perf_counter()
    for _ in range(iters):
        _ = x @ w_eff.T
    dense_ms = (time.perf_counter() - t0) * 1000.0 / iters

    t0 = time.perf_counter()
    for _ in range(iters):
        _ = (x @ w_down.T) @ w_up.T
    factored_ms = (time.perf_counter() - t0) * 1000.0 / iters

    assert factored_ms < dense_ms, f"Expected factored ({factored_ms:.3f}ms) < dense ({dense_ms:.3f}ms)"


def test_encoder_tail_pooling_and_matmul_equivalence():
    """Verify zero-pad-free tail chunk pooling and matmul group pooling match references."""
    rng = np.random.default_rng(99)
    batch, seq, width, chunk = 2, 150, 32, 64
    x = rng.standard_normal((batch, seq, width)).astype(np.float32)

    # Reference: F.pad to multiple of chunk, reshape, mean
    pad = (-seq) % chunk
    padded = np.pad(x, ((0, 0), (0, pad), (0, 0)), mode="constant")
    ref_chunks = padded.reshape(batch, -1, chunk, width).mean(axis=-2)

    # Optimized: no full-prefix copy
    rem = seq % chunk
    full_len = seq - rem
    full_chunks = x[:, :full_len, :].reshape(batch, -1, chunk, width).mean(axis=-2)
    tail_chunk = x[:, full_len:, :].sum(axis=-2, keepdims=True) / chunk
    opt_chunks = np.concatenate((full_chunks, tail_chunk), axis=1)
    np.testing.assert_allclose(opt_chunks, ref_chunks, rtol=1e-6, atol=1e-6)

    # Group pooling: matmul(weights[:, None, :], grouped) vs (weights[..., None] * grouped).sum(-2)
    grouped = rng.standard_normal((batch, 4, 4, width)).astype(np.float32)
    logits = rng.standard_normal((batch, 4, 4)).astype(np.float32)
    exp_l = np.exp(logits - logits.max(axis=-1, keepdims=True))
    weights = exp_l / exp_l.sum(axis=-1, keepdims=True)
    ref_pooled = (weights[..., None] * grouped).sum(axis=-2)
    opt_pooled = np.matmul(weights[..., None, :], grouped).squeeze(-2)
    np.testing.assert_allclose(opt_pooled, ref_pooled, rtol=1e-6, atol=1e-6)


# ---------------------------------------------------------------------------
# 2. LoRA pre-scaling, merge/unmerge exactness, idempotency & NumPy speedup
# ---------------------------------------------------------------------------


def test_lora_config_and_phase3_plan():
    cfg = LoRAConfig(rank=8, alpha=16.0)
    assert cfg.scale == pytest.approx(2.0)
    assert compute_lora_scale(32.0, 16) == pytest.approx(2.0)
    plan = describe_phase3(cfg)
    assert plan["phase"] == 3
    assert plan["status"] == "stub"
    assert plan["scale"] == pytest.approx(2.0)
    assert plan["merge_weights_for_eval"] is True
    with pytest.raises(ValueError):
        compute_lora_scale(16.0, 0)


def test_lora_merge_unmerge_exactness_idempotency_and_benchmark():
    rng = np.random.default_rng(2026)
    batch, seq, d_in, d_out, rank = 4, 64, 512, 512, 8
    alpha = 16.0
    scale = compute_lora_scale(alpha, rank)

    x = rng.standard_normal((batch, seq, d_in)).astype(np.float32)
    w = rng.standard_normal((d_out, d_in)).astype(np.float32) * 0.02
    a = rng.standard_normal((rank, d_in)).astype(np.float32) * 0.05
    b = rng.standard_normal((d_out, rank)).astype(np.float32) * 0.05

    # Unfused vs fused low-rank scaling exactness
    unfused = x @ w.T + ((x @ a.T) @ b.T) * scale
    fused = x @ w.T + ((x @ a.T) * scale) @ b.T
    np.testing.assert_allclose(fused, unfused, rtol=1e-5, atol=1e-5)

    # Merged weight exactness: W_merged = W + scale * (B @ A)
    w_merged = w + scale * (b @ a)
    merged_out = x @ w_merged.T
    np.testing.assert_allclose(merged_out, fused, rtol=1e-4, atol=1e-5)

    # Unmerge restores W
    w_restored = w_merged - scale * (b @ a)
    np.testing.assert_allclose(w_restored, w, rtol=1e-6, atol=1e-6)

    # Exercise real LoRALinear class via lightweight mock torch
    lora_mod, fake_torch, _, _ = _load_module_with_mock_torch("lora_inject.py", "_test_lora_inject")
    base = fake_torch.nn.Linear(d_in, d_out, bias=False)
    base.weight = fake_torch.nn.Parameter(w.copy())
    wrapper = lora_mod.LoRALinear(base, rank=rank, alpha=alpha)
    wrapper.lora_A = fake_torch.nn.Parameter(a.copy())
    wrapper.lora_B = fake_torch.nn.Parameter(b.copy())

    x_t = _MockTensor(x)
    out_unmerged = wrapper(x_t).numpy()
    np.testing.assert_allclose(out_unmerged, fused, rtol=1e-5, atol=1e-5)

    # Idempotent merge
    assert wrapper.merge_weights() is True
    assert wrapper.merged is True
    assert wrapper.merge_weights() is False
    out_merged = wrapper(x_t).numpy()
    np.testing.assert_allclose(out_merged, out_unmerged, rtol=1e-4, atol=1e-5)

    # Merged + enabled=False still matches base frozen output
    wrapper.enabled = False
    out_disabled_while_merged = wrapper(x_t).numpy()
    np.testing.assert_allclose(out_disabled_while_merged, x @ w.T, rtol=1e-4, atol=1e-5)
    wrapper.enabled = True

    # Idempotent unmerge + train(True) auto-unmerge
    assert wrapper.unmerge_weights() is True
    assert wrapper.merged is False
    assert wrapper.unmerge_weights() is False
    np.testing.assert_allclose(wrapper.base.weight.numpy(), w, rtol=1e-6, atol=1e-6)

    assert lora_mod.merge_lora_modules([wrapper]) == 1
    assert lora_mod.merge_lora_modules([wrapper]) == 0
    wrapper.train(True)
    assert wrapper.merged is False

    # NumPy inference speedup benchmark: merged vs unmerged LoRA forward
    iters = 80
    t0 = time.perf_counter()
    for _ in range(iters):
        _ = x @ w.T + ((x @ a.T) @ b.T) * scale
    unmerged_ms = (time.perf_counter() - t0) * 1000.0 / iters

    t0 = time.perf_counter()
    for _ in range(iters):
        _ = x @ w_merged.T
    merged_ms = (time.perf_counter() - t0) * 1000.0 / iters

    assert merged_ms < unmerged_ms, f"Expected merged ({merged_ms:.3f}ms) < unmerged ({unmerged_ms:.3f}ms)"


# ---------------------------------------------------------------------------
# 3. ICAE gradient checkpointing & memory-boundary detachment guards
# ---------------------------------------------------------------------------


def test_icae_checkpointing_and_detach_ast_and_runtime():
    tree = _parse_ast("icae_encoder.py")
    cls = _find_class_in_ast(tree, "ICAEEncoder")
    init_fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
    arg_names = [a.arg for a in init_fn.args.args]
    assert "gradient_checkpointing" in arg_names
    assert "detach_memory_between_chunks" in arg_names

    # Verify non-reentrant checkpointing call is present in source AST
    src = (ADAPTER_DIR / "icae_encoder.py").read_text(encoding="utf-8")
    assert "use_reentrant=False" in src
    assert "self.gradient_checkpointing and self.training and torch.is_grad_enabled()" in src

    # Runtime verification with mock torch
    icae_mod, fake_torch, ckpt_calls, grad_enabled = _load_module_with_mock_torch(
        "icae_encoder.py", "_test_icae_encoder"
    )

    seen_seq_lens: list[int] = []
    seen_mask_lens: list[int] = []

    class _FakeBackbone:
        def __init__(self, width: int):
            self.layers = [
                types.SimpleNamespace(
                    self_attn=types.SimpleNamespace(
                        q_proj=fake_torch.nn.Linear(width, width, bias=False),
                        v_proj=fake_torch.nn.Linear(width, width, bias=False),
                    )
                )
            ]

        def __call__(self, *, inputs_embeds, use_cache=False, attention_mask=None):
            seen_seq_lens.append(inputs_embeds.shape[1])
            if attention_mask is not None:
                seen_mask_lens.append(attention_mask.shape[1])
            return types.SimpleNamespace(last_hidden_state=inputs_embeds)

    width, soft_tokens = 16, 4
    model = types.SimpleNamespace(model=_FakeBackbone(width))
    enc = icae_mod.ICAEEncoder(
        model,
        width=width,
        soft_tokens=soft_tokens,
        lora_rank=4,
        gradient_checkpointing=True,
        detach_memory_between_chunks=True,
    )

    ctx = _MockTensor(np.ones((2, 12, width), dtype=np.float32), requires_grad=True)
    mask = _MockTensor(np.ones((2, 12), dtype=np.int64))

    # Training mode + grad enabled -> checkpoint called once per chunk (3 chunks of size 4)
    # and detach() called at each chunk boundary (chunks 1 and 2 = 2 detach calls).
    _DETACH_CALLS.clear()
    enc.train(True)
    out_train = enc.encode(ctx, chunk_size=4, attention_mask=mask)
    assert out_train.shape == (2, soft_tokens, width)
    assert len(ckpt_calls) == 3
    assert all(call["use_reentrant"] is False for call in ckpt_calls)
    assert len(_DETACH_CALLS) == 2
    # Chunk 0: 4 + 4 = 8; Chunks 1 & 2 carry 4 prev_memory slots: 4 + 4 + 4 = 12
    assert seen_seq_lens == [8, 12, 12]
    assert seen_mask_lens == [8, 12, 12]

    # Eval mode -> checkpointing must NOT trigger
    ckpt_calls.clear()
    enc.eval()
    out_eval = enc.encode(ctx, chunk_size=4, attention_mask=mask)
    assert out_eval.shape == (2, soft_tokens, width)
    assert len(ckpt_calls) == 0

    # No-grad mode while training=True -> checkpointing must NOT trigger
    enc.train(True)
    grad_enabled[0] = False
    _ = enc.encode(ctx, chunk_size=4)
    assert len(ckpt_calls) == 0
    grad_enabled[0] = True


# ---------------------------------------------------------------------------
# 4. Injector zero-copy/minimal-alloc slot splicing & buffer caching
# ---------------------------------------------------------------------------


def test_injector_minimal_alloc_and_cached_buffers():
    inj_mod, fake_torch, _, _ = _load_module_with_mock_torch("injector.py", "_test_injector")
    width, soft_tokens = 16, 4
    inj = inj_mod.SoftPromptInjector(width, soft_tokens)

    soft = _MockTensor(np.ones((2, soft_tokens, width), dtype=np.float32))
    live = _MockTensor(np.full((2, 6, width), 2.0, dtype=np.float32))

    # Pre-allocated output buffer path
    out_buf = _MockTensor(np.zeros((2, soft_tokens + 6, width), dtype=np.float32))
    res = inj(soft, live, out=out_buf)
    assert res is out_buf
    np.testing.assert_array_equal(out_buf.numpy()[:, :soft_tokens, :], 1.0)
    np.testing.assert_array_equal(out_buf.numpy()[:, soft_tokens:, :], 2.0)

    # Empty live prompt returns soft directly (zero-copy)
    empty_live = _MockTensor(np.zeros((2, 0, width), dtype=np.float32))
    assert inj(soft, empty_live) is soft

    # Cached position IDs & slot indices reuse underlying buffer without reallocating
    pos1 = inj.position_ids(6, batch_size=2)
    assert pos1.shape == (2, soft_tokens + 6)
    np.testing.assert_array_equal(pos1.numpy()[0], np.arange(soft_tokens + 6))
    buf_id = id(next(iter(inj._pos_cache.values())))
    soft_idx, live_idx = inj.slot_indices(4)
    assert id(next(iter(inj._pos_cache.values()))) == buf_id
    np.testing.assert_array_equal(soft_idx.numpy(), np.arange(soft_tokens))
    np.testing.assert_array_equal(live_idx.numpy(), np.arange(soft_tokens, soft_tokens + 4))

    # Cached attention mask ones buffer
    live_mask = _MockTensor(np.ones((2, 6), dtype=np.int64))
    full_mask = inj.attention_mask(live_mask)
    assert full_mask.shape == (2, soft_tokens + 6)
    np.testing.assert_array_equal(full_mask.numpy(), 1)
    mask_buf_id = id(next(iter(inj._mask_cache.values())))
    _ = inj.attention_mask(live_mask)
    assert id(next(iter(inj._mask_cache.values()))) == mask_buf_id
