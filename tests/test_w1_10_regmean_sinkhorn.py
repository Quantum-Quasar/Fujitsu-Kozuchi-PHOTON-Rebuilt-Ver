"""Torch-free NumPy tests for Wave 1 Subagent 10:
RegMean / RegMean++ closed-form Gram-weighted sidecar merging and
Log-Domain Stabilized Sinkhorn-Knopp Optimal-Transport feature alignment.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import calibrate
from photon_adapter.losses import sinkhorn_ot_feature_loss
from photon_adapter.merging_and_ot import (
    SIDECAR_LINEAR_KEYS,
    compute_gram_matrix,
    log_sinkhorn_ot_plan,
    regmean_merge_linear,
    regmean_merge_sidecars,
    sinkhorn_feature_alignment_loss,
)


def _ties_merge(weights: list[np.ndarray], density: float = 0.6) -> np.ndarray:
    """Reference TIES-Merging baseline (Yadav et al., NeurIPS 2023): trim, elect sign, disjoint mean."""
    stacked = np.stack([np.asarray(w, dtype=np.float64) for w in weights], axis=0)
    trimmed = np.zeros_like(stacked)
    for k in range(stacked.shape[0]):
        flat = np.abs(stacked[k]).ravel()
        thresh = np.quantile(flat, 1.0 - density)
        mask = np.abs(stacked[k]) >= thresh
        trimmed[k] = np.where(mask, stacked[k], 0.0)
    elected_sign = np.sign(trimmed.sum(axis=0))
    elected_sign = np.where(elected_sign == 0.0, 1.0, elected_sign)
    agree = (np.sign(trimmed) == elected_sign) & (trimmed != 0.0)
    counts = agree.sum(axis=0)
    summed = np.where(agree, trimmed, 0.0).sum(axis=0)
    return np.where(counts > 0, summed / np.maximum(counts, 1), 0.0)


def _make_heterogeneous_domains(
    rng: np.random.Generator,
    num_domains: int = 3,
    d_in: int = 48,
    d_out: int = 32,
    n_samples: int = 160,
):
    """Build K domain datasets living on distinct dominant subspaces with small cross-talk."""
    block = d_in // num_domains
    xs = []
    ws = []
    grams = []
    # Random orthogonal basis so subspaces are non-axis-aligned (tests off-diagonal Gram structure!).
    q_orth, _ = np.linalg.qr(rng.standard_normal((d_in, d_in)))
    for k in range(num_domains):
        scales = np.full(d_in, 0.08, dtype=np.float64)
        scales[k * block : (k + 1) * block] = 3.0
        z = rng.standard_normal((n_samples, d_in)) * scales[None, :]
        x_k = z @ q_orth.T  # Rotated anisotropic subspace
        # Domain-specialized linear map (PyTorch nn.Linear layout: d_out x d_in)
        w_k = rng.standard_normal((d_out, d_in)) * 0.5
        xs.append(x_k)
        ws.append(w_k)
        grams.append(compute_gram_matrix(x_k))
    return xs, ws, grams


def _multi_domain_activation_mse(w_merged: np.ndarray, xs: list[np.ndarray], ws: list[np.ndarray]) -> float:
    total_sq = 0.0
    total_elems = 0
    for x_k, w_k in zip(xs, ws, strict=True):
        y_ref = x_k @ w_k.T
        y_hat = x_k @ w_merged.T
        diff = y_hat - y_ref
        total_sq += float(np.sum(diff * diff))
        total_elems += diff.size
    return total_sq / float(total_elems)


# ---------------------------------------------------------------------------
# 1. RegMean / RegMean++ Closed-Form Merging Tests
# ---------------------------------------------------------------------------


def test_regmean_dramatically_beats_avg_and_ties_on_heterogeneous_subspaces():
    rng = np.random.default_rng(2026)
    xs, ws, grams = _make_heterogeneous_domains(rng, num_domains=3, d_in=48, d_out=32, n_samples=160)

    w_regmean = regmean_merge_linear(ws, grams, alpha=0.95, ridge=1e-4, layout="out_in")
    w_avg = np.mean(ws, axis=0)
    w_ties = _ties_merge(ws, density=0.6)

    mse_regmean = _multi_domain_activation_mse(w_regmean, xs, ws)
    mse_avg = _multi_domain_activation_mse(w_avg, xs, ws)
    mse_ties = _multi_domain_activation_mse(w_ties, xs, ws)

    ratio_vs_avg = mse_avg / mse_regmean
    ratio_vs_ties = mse_ties / mse_regmean

    assert w_regmean.shape == ws[0].shape
    assert np.all(np.isfinite(w_regmean))
    # RegMean should beat naive weight averaging and TIES by a wide margin (3x-20x+ lower MSE).
    assert ratio_vs_avg >= 10.0, f"expected >=10x lower MSE than avg, got {ratio_vs_avg:.2f}x"
    assert ratio_vs_ties >= 10.0, f"expected >=10x lower MSE than TIES, got {ratio_vs_ties:.2f}x"


def test_regmean_closed_form_global_optimality():
    rng = np.random.default_rng(7)
    xs, ws, grams = _make_heterogeneous_domains(rng, num_domains=3, d_in=24, d_out=16, n_samples=120)

    # Exact RegMean (alpha=1.0, ridge=0.0) must be the global minimizer of sum_k ||X_k W^T - X_k W_k^T||_F^2.
    w_opt = regmean_merge_linear(ws, grams, alpha=1.0, ridge=0.0, layout="out_in")
    opt_mse = _multi_domain_activation_mse(w_opt, xs, ws)

    for scale in (1e-3, 1e-2, 1e-1):
        delta = rng.standard_normal(w_opt.shape) * scale
        pert_mse = _multi_domain_activation_mse(w_opt + delta, xs, ws)
        assert pert_mse > opt_mse, "Exact RegMean solution must strictly beat any nonzero perturbation"


def test_regmean_layouts_and_per_domain_alphas():
    rng = np.random.default_rng(11)
    d_in, d_out = 20, 12
    xs = [rng.standard_normal((80, d_in)) for _ in range(3)]
    grams = [compute_gram_matrix(x) for x in xs]
    ws_in_out = [rng.standard_normal((d_in, d_out)).astype(np.float32) for _ in range(3)]
    ws_out_in = [w.T.copy() for w in ws_in_out]

    m_in_out = regmean_merge_linear(ws_in_out, grams, alpha=[0.85, 0.9, 0.95], ridge=1e-4, layout="auto")
    m_out_in = regmean_merge_linear(ws_out_in, grams, alpha=[0.85, 0.9, 0.95], ridge=1e-4, layout="auto")

    assert m_in_out.dtype == np.float32
    assert m_out_in.dtype == np.float32
    np.testing.assert_allclose(m_in_out.T, m_out_in, rtol=1e-5, atol=1e-5)


def test_regmean_merge_sidecars_full_photon_dict_and_regmean_plusplus_propagation():
    rng = np.random.default_rng(42)
    width, chunk, prefix, rank, mtp_steps, mtp_rank = 12, 8, 4, 8, 2, 6
    num_domains = 3
    n_samples = 96

    # Orthogonal basis for chunk_down input (4 * width)
    d_chunk_in = 4 * width
    q_chunk, _ = np.linalg.qr(rng.standard_normal((d_chunk_in, d_chunk_in)))
    q_conv, _ = np.linalg.qr(rng.standard_normal((width, width)))
    q_mtp, _ = np.linalg.qr(rng.standard_normal((2 * width, 2 * width)))

    sidecars = []
    calib_chunk_in = []
    calib_conv_in = []
    calib_mtp_in = []

    for k in range(num_domains):
        # Distinct dominant subspaces per domain
        sc_chunk = np.full(d_chunk_in, 0.05)
        b_c = d_chunk_in // num_domains
        sc_chunk[k * b_c : (k + 1) * b_c] = 3.0
        calib_chunk_in.append((rng.standard_normal((n_samples, d_chunk_in)) * sc_chunk) @ q_chunk.T)

        sc_conv = np.full(width, 0.05)
        b_v = width // num_domains
        sc_conv[k * b_v : (k + 1) * b_v] = 3.0
        calib_conv_in.append((rng.standard_normal((n_samples, width)) * sc_conv) @ q_conv.T)

        sc_mtp = np.full(2 * width, 0.05)
        b_m = (2 * width) // num_domains
        sc_mtp[k * b_m : (k + 1) * b_m] = 3.0
        calib_mtp_in.append((rng.standard_normal((n_samples, 2 * width)) * sc_mtp) @ q_mtp.T)

        cw = rng.uniform(0.1, 1.0, size=(chunk,)).astype(np.float32)
        cw = cw / cw.sum()
        sidecars.append({
            "chunk_weights": cw,
            "salience": rng.standard_normal((width,)).astype(np.float32),
            "chunk_down": rng.standard_normal((rank, d_chunk_in)).astype(np.float32) * 0.4,
            "chunk_up": rng.standard_normal((width, rank)).astype(np.float32) * 0.4,
            "converter_down": rng.standard_normal((rank, width)).astype(np.float32) * 0.4,
            "converter_up": rng.standard_normal((prefix * width, rank)).astype(np.float32) * 0.4,
            "converter_gate": np.ones((prefix, width), dtype=np.float32) * (0.2 + 0.1 * k),
            "converter_bias": rng.standard_normal((prefix, width)).astype(np.float32) * 0.05,
            "mtp_down": rng.standard_normal((mtp_rank, 2 * width)).astype(np.float32) * 0.4,
            "mtp_up": rng.standard_normal((mtp_steps * width, mtp_rank)).astype(np.float32) * 0.4,
            "embedding_rms": np.array([0.12 + 0.01 * k], dtype=np.float32),
        })

    # RegMean++ sequential merged-prefix propagation via calibration_inputs
    merged = regmean_merge_sidecars(
        sidecars,
        alpha=0.95,
        ridge=1e-4,
        calibration_inputs={
            "chunk_down": calib_chunk_in,
            "converter_down": calib_conv_in,
            "mtp_down": calib_mtp_in,
        },
        nonlinear_mlp=True,
    )

    assert set(merged.keys()) == set(sidecars[0].keys())
    for key in SIDECAR_LINEAR_KEYS:
        assert merged[key].shape == sidecars[0][key].shape
        assert merged[key].dtype == np.float32
        assert np.all(np.isfinite(merged[key]))

    # Simplex preservation on chunk_weights
    assert np.all(merged["chunk_weights"] >= 0.0)
    assert np.isclose(float(merged["chunk_weights"].sum()), 1.0, atol=1e-6)

    # Compare chunk_down activation MSE against naive averaging
    avg_chunk_down = np.mean([sc["chunk_down"] for sc in sidecars], axis=0)
    mse_regmean = _multi_domain_activation_mse(merged["chunk_down"], calib_chunk_in, [sc["chunk_down"] for sc in sidecars])
    mse_avg = _multi_domain_activation_mse(avg_chunk_down, calib_chunk_in, [sc["chunk_down"] for sc in sidecars])
    assert mse_avg / mse_regmean >= 8.0


# ---------------------------------------------------------------------------
# 2. Log-Domain Stabilized Sinkhorn-Knopp OT Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("shape", [(16, 64), (32, 97), (12, 12), (4, 10, 35)])
def test_log_sinkhorn_exact_doubly_stochastic_marginals(shape):
    rng = np.random.default_rng(123)
    cost = rng.uniform(0.0, 1.0, size=shape)
    plan = log_sinkhorn_ot_plan(cost, eps=0.05, max_iters=300, tol=1e-7)

    assert plan.shape == shape
    assert np.all(np.isfinite(plan))
    assert np.all(plan >= 0.0)

    s_len, l_len = shape[-2], shape[-1]
    row_err = float(np.max(np.abs(plan.sum(axis=-1) - 1.0 / s_len)))
    col_err = float(np.max(np.abs(plan.sum(axis=-2) - 1.0 / l_len)))
    assert row_err < 1e-5, f"row marginal error too large: {row_err}"
    assert col_err < 1e-5, f"col marginal error too large: {col_err}"


def test_log_sinkhorn_extreme_eps_numerical_stability():
    """Log-domain Sinkhorn must never overflow or underflow even at tiny eps & huge cost."""
    rng = np.random.default_rng(999)
    cost = rng.uniform(0.0, 50.0, size=(16, 48))
    plan = log_sinkhorn_ot_plan(cost, eps=1e-3, max_iters=200, tol=1e-6)

    assert np.all(np.isfinite(plan))
    assert np.all(plan >= 0.0)
    assert np.isclose(float(plan.sum()), 1.0, atol=1e-5)


@pytest.mark.parametrize("metric", ["cosine", "sqeuclidean"])
def test_sinkhorn_permutation_invariance_and_plan_equivariance(metric):
    rng = np.random.default_rng(31415)
    s_len, l_len, dim = 10, 37, 24
    student = rng.standard_normal((s_len, dim))
    teacher = rng.standard_normal((l_len, dim))

    loss_ref, plan_ref = sinkhorn_feature_alignment_loss(
        student, teacher, eps=0.05, max_iters=100, tol=1e-8, metric=metric, return_plan=True
    )

    perm_s = rng.permutation(s_len)
    perm_l = rng.permutation(l_len)
    loss_perm, plan_perm = sinkhorn_feature_alignment_loss(
        student[perm_s], teacher[perm_l], eps=0.05, max_iters=100, tol=1e-8, metric=metric, return_plan=True
    )

    assert abs(loss_ref - loss_perm) < 1e-6, f"permutation invariance violated: {loss_ref} vs {loss_perm}"
    expected_plan = plan_ref[np.ix_(perm_s, perm_l)]
    np.testing.assert_allclose(plan_perm, expected_plan, rtol=1e-5, atol=1e-6)


def test_sinkhorn_monotonic_decrease_on_shifted_unaligned_sequences():
    """Verify monotonic loss reduction when S != L and teacher tokens are cyclically shifted/unaligned."""
    rng = np.random.default_rng(27182)
    s_len, l_len, dim = 8, 36, 16

    # Build L teacher tokens grouped into S semantic clusters, then cyclically shift them so
    # rigid uniform chunk boundaries are misaligned.
    prototypes = rng.standard_normal((s_len, dim))
    prototypes /= np.sqrt(np.mean(prototypes * prototypes, axis=-1, keepdims=True))
    assignments = np.arange(l_len) % s_len
    teacher = prototypes[assignments] + 0.05 * rng.standard_normal((l_len, dim))
    # Shift teacher sequence by 11 tokens (breaks uniform chunk alignment!)
    teacher_shifted = np.roll(teacher, shift=11, axis=0)

    # Perturb the (permuted) target prototypes with decreasing noise scale sigma: 2.0 -> 0.0.
    # Because Sinkhorn OT is permutation- and shift-invariant, alignment loss decreases
    # strictly monotonically as student slots approach the unaligned teacher prototypes.
    target_slots = prototypes[rng.permutation(s_len)]
    noise = rng.standard_normal((s_len, dim))

    losses = []
    for sigma in (2.0, 1.2, 0.8, 0.5, 0.3, 0.15, 0.05, 0.0):
        slots_s = target_slots + sigma * noise
        loss_s = sinkhorn_feature_alignment_loss(
            slots_s, teacher_shifted, eps=0.05, max_iters=150, tol=1e-7, metric="sqeuclidean"
        )
        losses.append(loss_s)

    for prev, curr in zip(losses[:-1], losses[1:], strict=True):
        assert curr < prev, f"expected strictly decreasing OT loss, got trajectory {losses}"

    # Final aligned OT loss must be near zero despite cyclic shift, permutation, and S != L
    assert losses[-1] < 0.08, f"expected low aligned OT loss despite S!=L & shift, got {losses[-1]}"


# ---------------------------------------------------------------------------
# 3. Opt-In Hooks: photon_adapter.losses & calibrate.py --merge-sidecars
# ---------------------------------------------------------------------------


def test_losses_opt_in_sinkhorn_hook_torch_free():
    rng = np.random.default_rng(55)
    student = rng.standard_normal((6, 16))
    teacher = rng.standard_normal((23, 16))
    loss_hook = sinkhorn_ot_feature_loss(student, teacher, eps=0.05)
    loss_direct = sinkhorn_feature_alignment_loss(student, teacher, eps=0.05)
    assert np.isclose(loss_hook, loss_direct, atol=1e-12)


def test_calibrate_cli_merge_sidecars_end_to_end(tmp_path: Path):
    rng = np.random.default_rng(88)
    xs, ws, grams = _make_heterogeneous_domains(rng, num_domains=2, d_in=16, d_out=8, n_samples=64)

    sc_paths = []
    g_paths = []
    for k in range(2):
        sc_file = tmp_path / f"sidecar_{k}.npz"
        g_file = tmp_path / f"gram_{k}.npz"
        np.savez(
            sc_file,
            chunk_down=ws[k].astype(np.float32),
            chunk_weights=np.full((4,), 0.25, dtype=np.float32),
            embedding_rms=np.array([0.1], dtype=np.float32),
        )
        np.savez(g_file, chunk_down=grams[k].astype(np.float64))
        sc_paths.append(sc_file)
        g_paths.append(g_file)

    out_path = tmp_path / "merged_sidecar.npz"
    repo_root = Path(__file__).resolve().parents[1]
    proc = subprocess.run(
        [
            sys.executable,
            str(repo_root / "calibrate.py"),
            "--merge-sidecars",
            str(sc_paths[0]),
            str(sc_paths[1]),
            "--merge-grams",
            str(g_paths[0]),
            str(g_paths[1]),
            "--merge-alpha",
            "0.95",
            "--merge-ridge",
            "1e-4",
            "--output",
            str(out_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"CLI failed: {proc.stderr}"
    assert out_path.exists()

    with np.load(out_path) as data:
        w_cli = data["chunk_down"]
        assert np.isclose(float(data["chunk_weights"].sum()), 1.0, atol=1e-6)

    w_expected = regmean_merge_linear(
        [w.astype(np.float32) for w in ws], grams, alpha=0.95, ridge=1e-4, layout="out_in"
    )
    np.testing.assert_allclose(w_cli, w_expected, rtol=1e-5, atol=1e-5)

    # Also verify programmatic helper in calibrate.py
    merged_dict = calibrate.merge_sidecars(
        [{"chunk_down": w.astype(np.float32)} for w in ws],
        grams={"chunk_down": grams},
        alpha=0.95,
        ridge=1e-4,
    )
    np.testing.assert_allclose(merged_dict["chunk_down"], w_expected, rtol=1e-5, atol=1e-5)


def test_input_validation_errors():
    w = np.eye(4)
    g = np.eye(4)
    with pytest.raises(ValueError):
        regmean_merge_linear([], [])
    with pytest.raises(ValueError):
        regmean_merge_linear([w], [g], alpha=1.5)
    with pytest.raises(ValueError):
        regmean_merge_linear([w], [g], ridge=-1.0)
    with pytest.raises(ValueError):
        log_sinkhorn_ot_plan(np.zeros((4, 6)), eps=0.0)
    with pytest.raises(ValueError):
        log_sinkhorn_ot_plan(np.zeros((4, 6)), max_iters=0)
