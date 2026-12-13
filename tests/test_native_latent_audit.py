"""Native calibration receipts must not imply serving quality."""
from calibrate_native import latent_serving_audit


def test_teacher_only_latents_cannot_look_like_serving():
    out = latent_serving_audit({"teacher_latent_rows_peak": 4, "serving_latent_prefix_eligible": False})
    assert out == {"teacher_latent_rows_peak": 4, "serving_latent_prefix_eligible": False,
                   "latent_serving_status": "teacher_only_latents"}


def test_raw_only_is_valid_and_serving_eligible_is_not_promoted():
    assert latent_serving_audit({"teacher_latent_rows_peak": 0,
                                 "serving_latent_prefix_eligible": False})["latent_serving_status"] == "raw_only"
    assert latent_serving_audit({"teacher_latent_rows_peak": 4,
                                 "serving_latent_prefix_eligible": True})["latent_serving_status"] == "serving_eligible_unverified"


def test_old_or_malformed_worker_cannot_claim_eligibility():
    for row in ({"nll": 1.0}, {"teacher_latent_rows_peak": True, "serving_latent_prefix_eligible": True},
                {"teacher_latent_rows_peak": -1, "serving_latent_prefix_eligible": False}):
        out = latent_serving_audit(row)
        assert out == {"teacher_latent_rows_peak": None, "serving_latent_prefix_eligible": None,
                       "latent_serving_status": "unverified_worker"}


def test_serving_prefix_audit_requires_opt_in_echo_and_finite_loss():
    import pytest
    from calibrate_native import serving_prefix_nll

    for row in ({"nll": 1.0}, {"teacher_prefix_policy": "experimental", "nll": 1.0},
                {"teacher_prefix_policy": "serving", "nll": float("inf")},
                {"teacher_prefix_policy": "serving", "nll": True}):
        with pytest.raises(ValueError):
            serving_prefix_nll(row, 5)
    receipt = {"teacher_prefix_policy": "serving", "nll": 1.25, "tokens": 5,
               "teacher_latent_rows_peak": 0, "serving_latent_prefix_eligible": False}
    assert serving_prefix_nll(receipt, 5) == 1.25
    assert serving_prefix_nll(dict(receipt, teacher_latent_rows_peak=4,
                                   serving_latent_prefix_eligible=True), 5) == 1.25
    for updates in ({"teacher_latent_rows_peak": 4}, {"teacher_latent_rows_peak": True},
                    {"teacher_latent_rows_peak": -1}, {"serving_latent_prefix_eligible": None},
                    {"serving_latent_prefix_eligible": 0},
                    {"tokens": 4}, {"tokens": 6}, {"tokens": 0}, {"tokens": True},
                    {"tokens": 5.0}):
        with pytest.raises(ValueError):
            serving_prefix_nll(dict(receipt, **updates), 5)
    for missing in ("teacher_latent_rows_peak", "serving_latent_prefix_eligible", "tokens"):
        with pytest.raises(ValueError):
            serving_prefix_nll({k: v for k, v in receipt.items() if k != missing}, 5)


def test_serving_prefix_outcome_preserves_candidate_evidence(monkeypatch, tmp_path):
    """A tied student may preserve experimental gains, but must not look improved in serving."""
    import io
    import json
    from types import SimpleNamespace

    import numpy as np

    import calibrate_native as calibration

    table = SimpleNamespace(name="token_embd.weight", shape=(1,),
                            data=np.ones((1, 1)), tensor_type=None)
    monkeypatch.setattr(calibration, "GGUFReader", lambda _: SimpleNamespace(tensors=[table]))
    monkeypatch.setattr(calibration, "dequantize", lambda sample, _: sample)
    monkeypatch.setattr(calibration, "examples", lambda path: [{"prompt": str(path)}])
    monkeypatch.setattr(calibration, "tokenize", lambda _worker, _source, rows, *_: [
        dict(rows[0], ids=list(range(6)), prompt_tokens=4),
        dict(rows[0], ids=list(range(8)), prompt_tokens=5),
    ])
    monkeypatch.setattr(calibration, "digest", lambda _: "digest")
    writes = []

    def write_sidecar(_path, _source_sha, _config, audit, tensors):
        writes.append((audit, float(tensors["converter_gate"][0, 0])))

    monkeypatch.setattr(calibration, "write_sidecar", write_sidecar)
    args = SimpleNamespace(chunk=4, prefix=2, rank=1, tail=0, steps=1,
                           train=tmp_path / "train", validation=tmp_path / "validation",
                           calibration_max_tokens=10, worker=tmp_path / "worker",
                           calibration_device="cpu", retrieval_tokens=11)

    for baseline_wins, candidate_nll, expected, final_gain, teacher_final, serving_final in (
        (False, 2.0, "candidate_tied", 0.0, 1.0, 2.0),
        (False, 1.5, "candidate_improved", 0.0, 1.0, 1.5),
        (False, 2.5, "candidate_rejected", 1.0, 3.0, 2.0),
        (True, None, "baseline_retained", 1.0, 3.0, 2.0),
    ):
        serving_gains = []

        class Engine:
            def __enter__(self):
                self.stdin = io.StringIO()
                self.stdout = self
                return self

            def __exit__(self, *_):
                pass

            def wait(self, _timeout):
                pass

            def readline(self):
                request = json.loads(self.stdin.getvalue().splitlines()[-1])
                _, gain = writes[-1]
                policy = request["teacher_prefix_policy"]
                if policy == "serving":
                    assert request["hierarchy"]["retrieval_tokens"] == 11
                    serving_gains.append(gain)
                    nll = 2.0 if gain == 1.0 else candidate_nll
                else:
                    nll = 3.0 if gain == 1.0 else (4.0 if baseline_wins else 1.0)
                return json.dumps({"teacher_prefix_policy": policy, "nll": nll, "tokens": 5,
                                   "teacher_latent_rows_peak": 8 if policy == "experimental" and gain == 0 else 0,
                                   "serving_latent_prefix_eligible": False})

        monkeypatch.setattr(calibration.subprocess, "Popen", lambda *_, **__: Engine())
        audit = calibration.train(args, "model.gguf", "source-sha", tmp_path / "out.gguf")
        assert audit["validation_serving_prefix_result"] == expected
        assert audit["validation_serving_prefix_nll_candidate"] == candidate_nll
        assert audit["validation_serving_prefix_nll_initial"] == 2.0
        assert audit["validation_serving_prefix_nll_final"] == serving_final
        assert audit["validation_nll_final"] == teacher_final
        assert audit["validation_serving_prefix_target_tokens"] == 5
        assert audit["validation_serving_prefix_latent_rows_peak_initial"] == 0
        assert audit["validation_serving_prefix_latent_rows_peak_final"] == 0
        assert audit["latent_serving_status"] == (
            "teacher_only_latents" if final_gain == 0 else "raw_only")
        assert writes[-1] == (audit, final_gain)
        assert serving_gains == ([1.0] if baseline_wins else [1.0, 0.0])
