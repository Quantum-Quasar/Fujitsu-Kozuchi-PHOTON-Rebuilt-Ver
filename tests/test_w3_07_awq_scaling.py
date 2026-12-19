import numpy as np
from photon_adapter.awq_scaling import awq_search_channel_scales


def test_awq_reduces_output_mse_on_salient_channels():
    rng = np.random.default_rng(42)
    out_f, in_f, n_tok = 64, 128, 96
    W = rng.normal(0.0, 0.25, size=(out_f, in_f))
    X = rng.normal(0.0, 0.5, size=(n_tok, in_f))
    # 2% salient activation channels (classic LLM emergent outliers)
    salient = [0, 17, 63]
    X[:, salient] *= 30.0

    scales, alpha, mse_rtn, mse_awq = awq_search_channel_scales(W, X, bits=4, group_size=64)
    assert alpha > 0.0
    assert mse_awq < 0.35 * mse_rtn
    # Salient channels get strictly higher scaling factor than non-salient mean
    assert float(np.mean(scales[salient])) > 2.0 * float(np.mean(scales))
    print(f"AWQ_ALPHA={alpha:.2f} MSE_RTN={mse_rtn:.4f} MSE_AWQ={mse_awq:.4f} REDUCTION={mse_rtn/mse_awq:.2f}x")
