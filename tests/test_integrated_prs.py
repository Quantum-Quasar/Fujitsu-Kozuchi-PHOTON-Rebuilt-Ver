"""Regression coverage for features combined on the integration branch."""
import json
import subprocess

import pytest

from bundle import inspect, resolve
from test_mtp_lossless import converter_cmd, make_synthetic_model, DEFAULT_WORKER


def test_multihead_silu_export_convert_and_generate(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    source, bundle = tmp_path / "base.gguf", tmp_path / "test.photon"
    make_synthetic_model(source, context=512, ascii_output_bias=True)
    converter_cmd("convert", source, bundle, "--calibration-backend", "torch",
                  "--salience-heads", "2", "--nonlinear-mlp", "--chunk", "8",
                  "--tail", "4", "--prefix", "2", "--rank", "4", "--steps", "2")
    with bundle.open("rb") as stream:
        meta = inspect(stream)[0]["runtime"]["hierarchy"]
    assert (meta["salience_heads"], meta["nonlinear_mlp"]) == (2, 1)
    config = resolve(bundle, tmp_path / "cache")
    result = subprocess.run([str(DEFAULT_WORKER), "serve-internal", "512", "2", "cpu"],
                            input=json.dumps(config) + "\n" + json.dumps({
                                "prompt": "Write a short answer. " * 8, "budget": 20,
                                "temperature": 0, "top_p": 1, "seed": 42,
                            }) + "\n", text=True, capture_output=True, timeout=45, check=True)
    ready, output = map(json.loads, result.stdout.splitlines())
    assert ready["compact_kv"]
    assert output["mode"] == "hiergen" and output["prefill_chunks"] > 1 and output["tokens"]
    assert output["kv_type"] == "f16"


def test_pooling_preserves_disjoint_teacher_segments():
    torch = pytest.importorskip("torch")
    from photon_adapter.losses import pool_teacher_to_slots
    for length in (3, 7, 8, 29):
        hidden = torch.arange(length * 2, dtype=torch.float32).view(length, 2)
        expected = (torch.nn.functional.pad(hidden, (0, 0, 0, 4 - length))
                    if length < 4 else torch.stack([
                        hidden[i * length // 4:(i + 1) * length // 4].mean(dim=0)
                        for i in range(4)]))
        torch.testing.assert_close(pool_teacher_to_slots(hidden, 4), expected)


def test_shared_student_forward_preserves_objectives_and_gradient():
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace
    from photon_adapter.losses import response_ntp_and_kl_loss, response_ntp_loss, response_kl_loss

    class FrozenModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.calls = 0
            self.weight = torch.arange(15, dtype=torch.float32).reshape(3, 5) / 13

        def forward(self, inputs_embeds, use_cache=False):
            self.calls += 1
            return SimpleNamespace(logits=inputs_embeds @ self.weight)

    model = FrozenModel()
    ids = torch.tensor([1, 2, 3, 4, 0, 1])
    embeds = torch.arange(18, dtype=torch.float32).reshape(6, 3) / 11
    old = embeds[:3].clone().requires_grad_()
    new = old.detach().clone().requires_grad_()
    ref = (response_ntp_loss(model, old, embeds, ids, 3),
           response_kl_loss(model, old, embeds, ids, 3))
    assert model.calls == 3
    (ref[0] + ref[1]).backward()
    model.calls = 0
    got = response_ntp_and_kl_loss(model, new, embeds, ids, 3)
    assert model.calls == 2
    (got[0] + got[1]).backward()
    torch.testing.assert_close(got, ref)
    torch.testing.assert_close(new.grad, old.grad)
