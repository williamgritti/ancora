"""The adapters call an SDK, so a stand-in client records what they send."""

import sys
from types import SimpleNamespace

import pytest

from ancora import Ancora, AnthropicProvider, EchoProvider, OpenAIProvider, Verdict
from ancora.cli import main


class Client:
    """Takes any ``client.a.b.create(...)`` call and returns a canned response."""

    def __init__(self, response):
        self.response = response
        self.sent = None
        self.messages = self.completions = self
        self.chat = self

    def create(self, **sent):
        self.sent = sent
        return self.response


def anthropic_client(*blocks):
    return Client(SimpleNamespace(content=[SimpleNamespace(**block) for block in blocks]))


def openai_client(content):
    message = SimpleNamespace(content=content)
    return Client(SimpleNamespace(choices=[SimpleNamespace(message=message)]))


TEXT = {"type": "text", "text": " São 5 dias úteis. "}
ADAPTERS = [
    (AnthropicProvider, lambda: anthropic_client({"type": "thinking", "thinking": ""}, TEXT)),
    (OpenAIProvider, lambda: openai_client(" São 5 dias úteis. ")),
]


@pytest.mark.parametrize(("adapter", "client"), ADAPTERS)
def test_sends_no_temperature_by_default(adapter, client):
    # Current models that reason reject it, and so does the anthropic SDK since 1.0.
    client = client()
    assert adapter(client=client).complete("Prazo?", system="Responda.") == "São 5 dias úteis."
    assert "temperature" not in client.sent
    assert "Prazo?" in str(client.sent["messages"])
    assert "Responda." in str(client.sent)


@pytest.mark.parametrize(("adapter", "client"), ADAPTERS)
def test_other_arguments_go_to_the_api(adapter, client):
    client = client()
    adapter("some-model", client, temperature=0, extra_body={"x": 1}).complete("Prazo?")
    assert client.sent["model"] == "some-model"
    assert client.sent["temperature"] == 0
    assert client.sent["extra_body"] == {"x": 1}


def test_anthropic_leaves_room_for_thinking():
    client = anthropic_client(TEXT)
    AnthropicProvider(client=client).complete("Prazo?")
    assert client.sent["max_tokens"] >= 16000
    AnthropicProvider(client=client, max_tokens=300).complete("Prazo?")
    assert client.sent["max_tokens"] == 300


@pytest.mark.parametrize(
    "provider",
    [AnthropicProvider(client=anthropic_client()), OpenAIProvider(client=openai_client(None))],
    ids=["anthropic", "openai"],
)
def test_reply_without_text_is_handed_off(provider):
    kb = Ancora.from_texts({"entrega": "A entrega leva 5 dias úteis."})
    answer = kb.ask("Quanto tempo leva a entrega?", provider=provider)
    assert not answer.is_answerable
    assert answer.verdict is Verdict.NO_EVIDENCE


def test_echo_keeps_the_footnotes_of_a_chunk():
    text = "# Entregas\n\nA entrega leva 5 dias úteis [1].\n[1] No Norte, 12 dias úteis."
    kb = Ancora.from_texts({"entregas": text, "trocas": "A troca da entrega leva 7 dias."})
    answer = kb.ask("Quantos dias úteis leva a entrega?", provider=EchoProvider())
    assert answer.draft == text.partition("\n\n")[2]


@pytest.mark.parametrize("name", ["anthropic", "openai"])
def test_command_line_says_what_to_install(monkeypatch, tmp_path, name):
    (tmp_path / "faq.md").write_text("A entrega leva 5 dias úteis.", encoding="utf-8")
    monkeypatch.setitem(sys.modules, name, None)  # as if it were not installed
    with pytest.raises(SystemExit, match=rf"ancora-rag\[{name}\]"):
        main(["ask", "--kb", str(tmp_path), "--provider", name, "Qual o prazo?"])
