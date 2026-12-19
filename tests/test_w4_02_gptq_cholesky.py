import numpy as np
from photon_adapter.gptq_cholesky import gptq_quantize_matrix


def test_gptq_cholesky_beats_rtn_on_correlated_inputs():
    rng = np.random.default_rng(42)
    out_f, in_f, n_tok = 64, 128, 256
    # Correlated low-rank + noise activations (where Hessian off-diagonals matter!)
    Z = rng.normal(size=(n_tok, 24))
    P = rng.normal(0.0, 0.5, size=(24, in_f))
    X = Z @ P + 0.15 * rng.normal(size=(n_tok, in_f))
    W = rng.normal(0.0, 0.3, size=(out_f, in_f))

    _, mse_rtn, mse_gptq = gptq_quantize_matrix(W, X, bits=3, block_size=32)
    assert mse_gptq < 0.55 * mse_rtn
    print(f"GPTQ_3BIT MSE_RTN={mse_rtn:.6f} MSE_GPTQ={mse_gptq:.6f} REDUCTION={mse_rtn/mse_gptq:.2f}x")
