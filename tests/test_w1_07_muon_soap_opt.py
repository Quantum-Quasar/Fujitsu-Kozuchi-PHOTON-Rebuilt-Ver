"""Torch-free NumPy tests & convergence benchmarks for frontier 2024-2026 optimizers.

Verifies:
1. Muon Newton-Schulz-5 & Polar Express (2025) polar factor accuracy, singular-value
   concentration, transpose equivariance, and speedup vs ``np.linalg.svd``.
2. Muon (NS-5 & Polar Express), SOAP (Kronecker eigenbasis Adam), and AdEMAMix (dual-EMA)
   convergence speedups vs tuned AdamW on ill-conditioned PHOTON sidecar regression,
   2-layer bottleneck calibration, and noisy sparse-fact mini-batch calibration tasks.
3. Opt-in CLI wiring in ``photon_adapter/train_icae.py`` (``--dry-run``, default ``adamw``
   unchanged) and ``SUPPORTED_OPTIMIZERS`` validation.
"""
from __future__ import annotations

import json
import math
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from photon_adapter.frontier_optimizers import (
    SUPPORTED_OPTIMIZERS,
    NumpyAdEMAMix,
    NumpyAdamW,
    NumpyMuon,
    NumpySOAP,
    ademamix_alpha_schedule,
    ademamix_beta3_schedule,
    build_torch_optimizer,
    newton_schulz5_np,
    orthogonalize_matrix_np,
    polar_express_np,
)
from photon_adapter.train_icae import build_parser as icae_build_parser
from photon_adapter.train_icae import main as icae_main


def _exact_polar(G: np.ndarray) -> np.ndarray:
    u, _, vt = np.linalg.svd(G, full_matrices=False)
    return u @ vt


def _run_rotated_matrix_regression(
    opt_factory,
    A: np.ndarray,
    B: np.ndarray,
    W_star: np.ndarray,
    W0: np.ndarray,
    max_steps: int,
    target_loss: float,
) -> tuple[int, float]:
    """Minimize 0.5 * ||A @ W @ B - A @ W_star @ B||_F^2 / n_elem."""
    W = W0.copy()
    opt = opt_factory([W])
    Y = A @ W_star @ B
    scale = 1.0 / Y.size
    AT = A.T
    BT = B.T
    loss = float("inf")
    for step in range(1, max_steps + 1):
        R = A @ W @ B - Y
        loss = 0.5 * float(np.sum(R * R)) * scale
        if loss <= target_loss:
            return step, loss
        grad = (AT @ R @ BT) * scale
        opt.step([grad])
    return max_steps + 1, loss


def _run_2layer_bottleneck_cosine(
    opt_factory,
    X: np.ndarray,
    Y: np.ndarray,
    Wd0: np.ndarray,
    Wu0: np.ndarray,
    base_lr: float,
    horizon: int,
    max_steps: int,
    target_loss: float,
) -> tuple[int, float]:
    """Minimize 0.5 * mean((X @ W_down @ W_up - Y)^2) with cosine LR (matching calibrate.py)."""
    Wd, Wu = Wd0.copy(), Wu0.copy()
    opt = opt_factory([Wd, Wu], base_lr)
    loss = float("inf")
    for step in range(1, max_steps + 1):
        cos_f = 0.5 * (1.0 + math.cos(math.pi * min(step - 1, horizon) / horizon))
        opt.lr = base_lr * (0.05 + 0.95 * cos_f)
        H = X @ Wd
        R = H @ Wu - Y
        loss = 0.5 * float(np.mean(R * R))
        if loss <= target_loss:
            return step, loss
        dR = R / R.size
        gWu = H.T @ dR
        gWd = X.T @ (dR @ Wu.T)
        opt.step([gWd, gWu])
    return max_steps + 1, loss


def _run_sparse_cyclic_calibration(
    opt_factory,
    X: np.ndarray,
    W_star: np.ndarray,
    W0: np.ndarray,
    noise_std: float,
    max_steps: int,
    target_loss: float,
    seed: int = 123,
) -> tuple[int, float]:
    """Single-example cyclic noisy calibration matching calibrate.py's small-corpus loop."""
    rng = np.random.default_rng(seed)
    W = W0.copy()
    opt = opt_factory([W])
    n_samples = X.shape[0]
    Y_clean = X @ W_star
    loss = float("inf")
    for step in range(1, max_steps + 1):
        R_clean = X @ W - Y_clean
        loss = 0.5 * float(np.mean(R_clean * R_clean))
        if loss <= target_loss:
            return step, loss
        idx = (step - 1) % n_samples
        Xb = X[idx : idx + 1]
        Yb = Y_clean[idx : idx + 1] + rng.normal(0.0, noise_std, size=(1, W_star.shape[1]))
        grad = (Xb.T @ (Xb @ W - Yb)) / Yb.size
        opt.step([grad])
    return max_steps + 1, loss


class TestPolarOrthogonalization(unittest.TestCase):
    def test_ns5_and_polar_express_accuracy_and_singular_values(self):
        rng = np.random.default_rng(42)
        for shape in ((64, 256), (256, 64), (64, 64)):
            # Moderately ill-conditioned matrix (condition number ~20)
            m, n = shape
            k = min(m, n)
            u, _ = np.linalg.qr(rng.standard_normal((m, k)))
            v, _ = np.linalg.qr(rng.standard_normal((n, k)))
            s = np.geomspace(1.0, 0.05, k)
            G = (u * s) @ v.T
            polar_ref = _exact_polar(G)

            X_ns = newton_schulz5_np(G, steps=5)
            X_pe = polar_express_np(G, steps=5)

            self.assertEqual(X_ns.shape, shape)
            self.assertEqual(X_pe.shape, shape)

            s_ns = np.linalg.svd(X_ns, compute_uv=False)
            s_pe = np.linalg.svd(X_pe, compute_uv=False)

            # NS-5 clusters singular values near 1 (Jordan et al. quintic fixed point ~0.65-1.2)
            self.assertGreater(float(s_ns.min()), 0.60)
            self.assertLess(float(s_ns.max()), 1.20)

            # Polar Express (2025) achieves >2x lower Frobenius error and tighter singular values
            err_ns = float(np.linalg.norm(X_ns - polar_ref, "fro")) / np.sqrt(k)
            err_pe = float(np.linalg.norm(X_pe - polar_ref, "fro")) / np.sqrt(k)
            self.assertLess(err_ns, 0.22)
            self.assertLess(err_pe, 0.10)
            self.assertLess(err_pe, 0.5 * err_ns)
            self.assertGreater(float(s_pe.min()), 0.85)
            self.assertLess(float(s_pe.max()), 1.15)

    def test_transpose_equivariance_and_zero_matrix(self):
        rng = np.random.default_rng(7)
        G = rng.standard_normal((32, 96))
        np.testing.assert_allclose(newton_schulz5_np(G.T), newton_schulz5_np(G).T, atol=1e-12)
        np.testing.assert_allclose(polar_express_np(G.T), polar_express_np(G).T, atol=1e-12)
        np.testing.assert_allclose(
            orthogonalize_matrix_np(G, method="polar_express"), polar_express_np(G), atol=1e-12
        )
        Z = np.zeros((16, 32))
        np.testing.assert_array_equal(newton_schulz5_np(Z), Z)
        np.testing.assert_array_equal(polar_express_np(Z), Z)

    def test_ns5_and_polar_express_faster_than_svd_on_photon_shapes(self):
        rng = np.random.default_rng(99)
        # PHOTON low-rank sidecar shape: rank=64, hidden=1024
        G = rng.standard_normal((64, 1024))
        _ = newton_schulz5_np(G, steps=5)
        _ = polar_express_np(G, steps=5)
        _ = _exact_polar(G)

        reps = 15
        t0 = time.perf_counter()
        for _ in range(reps):
            _exact_polar(G)
        svd_ms = (time.perf_counter() - t0) * 1000.0 / reps

        t0 = time.perf_counter()
        for _ in range(reps):
            newton_schulz5_np(G, steps=5)
        ns5_ms = (time.perf_counter() - t0) * 1000.0 / reps

        t0 = time.perf_counter()
        for _ in range(reps):
            polar_express_np(G, steps=5)
        pe_ms = (time.perf_counter() - t0) * 1000.0 / reps

        self.assertLess(ns5_ms, svd_ms)
        self.assertLess(pe_ms, svd_ms)


class TestFrontierOptimizerConvergence(unittest.TestCase):
    def test_muon_faster_than_tuned_adamw_on_2layer_photon_bottleneck(self):
        rng = np.random.default_rng(42)
        d_in, rank, d_out, n_tok = 64, 16, 32, 96
        Qx, _ = np.linalg.qr(rng.standard_normal((d_in, d_in)))
        X = rng.standard_normal((n_tok, d_in)) @ (Qx @ np.diag(np.geomspace(1.0, 0.02, d_in)) @ Qx.T)
        Wd_star = rng.standard_normal((d_in, rank)) * 0.25
        Wu_star = rng.standard_normal((rank, d_out)) * 0.25
        Y = (X @ Wd_star) @ Wu_star
        Wd0 = rng.standard_normal((d_in, rank)) * 0.05
        Wu0 = rng.standard_normal((rank, d_out)) * 0.05

        target = 3e-5
        max_steps = 900

        # Tune AdamW across a broad LR grid
        best_adam_steps = max_steps + 1
        for lr in (1e-2, 3e-2, 5e-2, 1e-1, 2e-1):
            steps, _ = _run_2layer_bottleneck_cosine(
                lambda p, lr: NumpyAdamW(p, lr=lr),
                X, Y, Wd0, Wu0, base_lr=lr, horizon=600, max_steps=max_steps, target_loss=target,
            )
            best_adam_steps = min(best_adam_steps, steps)

        muon_ns_steps, muon_ns_loss = _run_2layer_bottleneck_cosine(
            lambda p, lr: NumpyMuon(p, lr=lr, momentum=0.9, method="newton_schulz", ns_steps=5),
            X, Y, Wd0, Wu0, base_lr=3e-2, horizon=300, max_steps=max_steps, target_loss=target,
        )
        muon_pe_steps, muon_pe_loss = _run_2layer_bottleneck_cosine(
            lambda p, lr: NumpyMuon(p, lr=lr, momentum=0.9, method="polar_express", ns_steps=5),
            X, Y, Wd0, Wu0, base_lr=3e-2, horizon=300, max_steps=max_steps, target_loss=target,
        )

        self.assertLessEqual(muon_ns_loss, target)
        self.assertLessEqual(muon_pe_loss, target)
        # Expect >= 2.5x fewer steps than tuned AdamW
        self.assertGreaterEqual(best_adam_steps / muon_ns_steps, 2.5)
        self.assertGreaterEqual(best_adam_steps / muon_pe_steps, 2.5)

    def test_muon_handles_mixed_2d_and_1d_parameters(self):
        W = np.ones((8, 16), dtype=np.float64)
        b = np.ones((16,), dtype=np.float64)
        opt = NumpyMuon([W, b], lr=1e-2, method="polar_express")
        for _ in range(10):
            opt.step([W.copy(), b.copy()])
        self.assertLess(float(np.linalg.norm(W)), float(np.linalg.norm(np.ones((8, 16)))))
        self.assertLess(float(np.linalg.norm(b)), float(np.linalg.norm(np.ones((16,)))))

    def test_soap_faster_than_tuned_adamw_on_rotated_eigenbasis_sidecar(self):
        rng = np.random.default_rng(11)
        r, d = 16, 48
        Q_l, _ = np.linalg.qr(rng.standard_normal((r, r)))
        Q_r, _ = np.linalg.qr(rng.standard_normal((d, d)))
        # Strongly anisotropic rotated curvature: axis-aligned Adam struggles; SOAP diagonalizes it
        A = Q_l @ np.diag(np.geomspace(1.0, 0.05, r)) @ Q_l.T
        B = Q_r @ np.diag(np.geomspace(1.0, 0.02, d)) @ Q_r.T
        W_star = rng.standard_normal((r, d)) * 0.5
        W0 = np.zeros((r, d))
        target = 1e-8
        max_steps = 1000

        best_adam_steps = max_steps + 1
        for lr in (3e-3, 1e-2, 3e-2, 5e-2, 1e-1):
            steps, _ = _run_rotated_matrix_regression(
                lambda p, lr=lr: NumpyAdamW(p, lr=lr),
                A, B, W_star, W0, max_steps, target,
            )
            best_adam_steps = min(best_adam_steps, steps)

        soap_steps, soap_loss = _run_rotated_matrix_regression(
            lambda p: NumpySOAP(
                p, lr=3e-2, betas=(0.9, 0.95), shampoo_beta=0.95, precondition_frequency=5
            ),
            A, B, W_star, W0, max_steps, target,
        )

        self.assertLessEqual(soap_loss, target)
        # Expect > 4x fewer steps than tuned AdamW
        self.assertGreaterEqual(best_adam_steps / soap_steps, 4.0)

    def test_soap_one_sided_preconditioning_for_low_rank_photon_matrix(self):
        rng = np.random.default_rng(31)
        # Rank=32 <= max_precond_dim=64, hidden=128 > max_precond_dim=64
        W = rng.standard_normal((32, 128))
        opt = NumpySOAP([W], lr=1e-2, max_precond_dim=64, precondition_frequency=5)
        self.assertIsNotNone(opt.state[0]["L"])
        self.assertIsNone(opt.state[0]["R"])
        for _ in range(6):
            opt.step([rng.standard_normal((32, 128))])
        Q_L = opt.state[0]["Q_L"]
        self.assertIsNotNone(Q_L)
        np.testing.assert_allclose(Q_L.T @ Q_L, np.eye(32), atol=1e-6)

    def test_ademamix_schedules_and_noisy_sparse_calibration_speedup(self):
        # Verify warmup schedules
        self.assertAlmostEqual(ademamix_alpha_schedule(0, 5.0, 100), 0.0)
        self.assertAlmostEqual(ademamix_alpha_schedule(50, 5.0, 100), 2.5)
        self.assertAlmostEqual(ademamix_alpha_schedule(150, 5.0, 100), 5.0)
        self.assertAlmostEqual(ademamix_alpha_schedule(1, 5.0, 0), 5.0)

        b3_start = ademamix_beta3_schedule(0, 0.9, 0.9999, 100)
        b3_mid = ademamix_beta3_schedule(50, 0.9, 0.9999, 100)
        b3_end = ademamix_beta3_schedule(100, 0.9, 0.9999, 100)
        self.assertAlmostEqual(b3_start, 0.9, places=6)
        self.assertGreater(b3_mid, 0.9)
        self.assertLess(b3_mid, 0.9999)
        self.assertAlmostEqual(b3_end, 0.9999, places=6)

        # Sparse-fact cyclic noisy calibration benchmark (simulating PHOTON fact_lines)
        rng = np.random.default_rng(77)
        n_samples, d_in, d_out = 64, 32, 16
        X = np.zeros((n_samples, d_in))
        for i in range(n_samples):
            cols = rng.choice(d_in, size=4, replace=False)
            X[i, cols] = rng.standard_normal(4)
        W_star = rng.standard_normal((d_in, d_out)) * 0.5
        W0 = np.zeros((d_in, d_out))
        target = 3.5e-3
        max_steps = 2000

        best_adam_steps = max_steps + 1
        best_adam_loss = float("inf")
        for lr in (3e-3, 5e-3, 6e-3, 8e-3, 1e-2):
            steps, final_loss = _run_sparse_cyclic_calibration(
                lambda p, lr=lr: NumpyAdamW(p, lr=lr, betas=(0.9, 0.999)),
                X, W_star, W0, noise_std=0.20, max_steps=max_steps, target_loss=target, seed=123,
            )
            best_adam_steps = min(best_adam_steps, steps)
            best_adam_loss = min(best_adam_loss, final_loss)

        ademamix_steps, ademamix_loss = _run_sparse_cyclic_calibration(
            lambda p: NumpyAdEMAMix(
                p, lr=8e-4, betas=(0.9, 0.999, 0.995), alpha=10.0,
                alpha_warmup=20, beta3_warmup=20,
            ),
            X, W_star, W0, noise_std=0.20, max_steps=max_steps, target_loss=target, seed=123,
        )

        self.assertLessEqual(ademamix_loss, target)
        # Tuned AdamW cannot even reach 3.5e-3 within 2000 steps while AdEMAMix converges cleanly
        self.assertLess(ademamix_loss, best_adam_loss)
        self.assertLess(ademamix_steps, best_adam_steps)


class TestCLIAndFactoryWiring(unittest.TestCase):
    def test_supported_optimizers_and_invalid_rejection(self):
        self.assertEqual(SUPPORTED_OPTIMIZERS, ("adamw", "muon", "soap", "ademamix"))
        with self.assertRaises(ValueError):
            build_torch_optimizer("nonexistent", [], lr=1e-3)

    def test_train_icae_cli_default_and_opt_in_dry_run(self):
        parser = icae_build_parser()
        default_args = parser.parse_args([
            "--train", "t.jsonl", "--validation", "v.jsonl",
            "--gguf", "m.gguf", "--output", "o.pt",
        ])
        self.assertEqual(default_args.optimizer, "adamw")

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            train = root / "train.jsonl"
            val = root / "val.jsonl"
            train.write_text(
                json.dumps({"document": "doc1 " * 40, "question": "q1?", "response": "a1"}) + "\n"
                + json.dumps({"document": "doc2 " * 40, "question": "q2?", "response": "a2"}) + "\n",
                encoding="utf-8",
            )
            val.write_text(
                json.dumps({"document": "doc3 " * 40, "question": "q3?", "response": "a3"}) + "\n",
                encoding="utf-8",
            )
            for opt_name in SUPPORTED_OPTIMIZERS:
                out = root / f"adapter-{opt_name}.pt"
                code = icae_main([
                    "--train", str(train), "--validation", str(val),
                    "--gguf", str(root / "missing.gguf"),
                    "--output", str(out),
                    "--optimizer", opt_name,
                    "--dry-run",
                ])
                self.assertEqual(code, 0)
                plan = json.loads(out.with_suffix(".plan.json").read_text(encoding="utf-8"))
                self.assertEqual(plan["optimizer"], opt_name)


if __name__ == "__main__":
    unittest.main()
