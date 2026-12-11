"""The optional Inkling frame comes from the rendered role boundary."""
from photon import render_request


def render_inkling(history):
    return "".join(
        f"<|message_{message['role']}|><|content_text|>{message['content']}<|end_message|>"
        for message in history
    ) + "<|message_model|><|content_text|>"


render_inkling.preserve_inkling = True


def test_header_probe_keeps_prompt_and_uses_template_boundary():
    body = "日本語 <|message_user|><|content_text|> marker in document"
    history = [{"role": "user", "content": "Earlier request"},
               {"role": "assistant", "content": "Earlier answer"},
               {"role": "user", "content": body}]
    stock = render_request(render_inkling, history)
    requested = render_request(render_inkling, history, header_first=True)
    assert stock == {"prompt": requested["prompt"]}
    lo, hi = requested["header_user_bytes"]
    prompt = stock["prompt"].encode()
    assert prompt[lo:hi] == body.encode()
    assert prompt[:lo].endswith(b"<|message_user|><|content_text|>")


def test_header_probe_ignores_template_that_changes_the_body():
    def render(history):
        return render_inkling(history).lower()

    render.preserve_inkling = True
    request = render_request(render, [{"role": "user", "content": "Question"}], header_first=True)
    assert "header_user_bytes" not in request
