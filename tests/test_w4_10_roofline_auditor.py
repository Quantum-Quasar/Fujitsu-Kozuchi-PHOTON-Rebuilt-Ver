from pathlib import Path
from photon_adapter.roofline_auditor import (
    audit_cpp_hot_loop_allocations,
    certify_linear_roofline,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_roofline_certificate_and_static_cpp_audit():
    # Decode (B=1) vs Prefill (B=64) for PHOTON sidecar 2304 x 2304 FP16
    c_dec = certify_linear_roofline("sidecar_decode", batch_tokens=1, d_in=2304, d_out=2304,
                                    weight_bytes_per_elem=2.0, peak_tflops=2.0, mem_bw_gbs=100.0)
    c_pre = certify_linear_roofline("sidecar_prefill", batch_tokens=64, d_in=2304, d_out=2304,
                                    weight_bytes_per_elem=2.0, peak_tflops=2.0, mem_bw_gbs=100.0)
    assert c_dec.regime == "MEMORY_BOUND"
    assert c_pre.regime == "COMPUTE_BOUND"
    assert c_dec.crossover_batch_size == 20.0

    # Audit real PHOTON C++ header src/hiergen_model.h
    hg = REPO_ROOT / "src" / "hiergen_model.h"
    assert hg.exists()
    findings = audit_cpp_hot_loop_allocations(hg)
    assert isinstance(findings, list)
    print(f"ROOFLINE_B_STAR={c_dec.crossover_batch_size} DECODE_AI={c_dec.arithmetic_intensity:.2f} "
          f"PREFILL_AI={c_pre.arithmetic_intensity:.2f} HIERGEN_LOOP_VEC_FINDINGS={len(findings)}")
