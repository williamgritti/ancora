"""LLM provider protocol plus adapters.

Ancora never imports an SDK at module scope. The protocol is three lines,
the adapters are thin, and the deterministic ``ScriptedProvider`` lets the
whole pipeline be tested without a network call or an API key.
"""

from __future__ import annotations

from typing import Protocol, Sequence, runtime_checkable

__all__ = [
    "Provider",
    "ScriptedProvider",
    "EchoProvider",
    "OpenAIProvider",
    "AnthropicProvider",
    "build_prompt",
]

DEFAULT_SYSTEM_PROMPT = (
    "You answer strictly from the CONTEXT below. "
    "If the context does not contain the answer, reply exactly: INSUFICIENTE. "
    "Never invent numbers, prices, deadlines, names or policies. "
    "Quote figures exactly as they appear in the context. "
    "Answer in the same language as the question. Be brief."
)


def build_prompt(question: str, context_blocks: Sequence[str]) -> str:
    """Assemble the user-side prompt from question and evidence."""
    numbered = "\n\n".join(
        f"[{i + 1}] {block.strip()}" for i, block in enumerate(context_blocks)
    )
    return (
        f"CONTEXT:\n{numbered or '(no context retrieved)'}\n\n"
        f"QUESTION: {question.strip()}\n\n"
        "ANSWER (from context only):"
    )


@runtime_checkable
class Provider(Protocol):
    """Anything that turns a prompt into text."""

    def complete(self, prompt: str, *, system: str = "") -> str:
        ...


class ScriptedProvider:
    """Returns canned responses in order. For tests and demos."""

    def __init__(self, responses: Sequence[str]) -> None:
        self._responses = list(responses)
        self._calls: list[tuple[str, str]] = []

    @property
    def calls(self) -> list[tuple[str, str]]:
        return list(self._calls)

    def complete(self, prompt: str, *, system: str = "") -> str:
        self._calls.append((system, prompt))
        if not self._responses:
            return "INSUFICIENTE"
        return self._responses.pop(0)


class EchoProvider:
    """Returns the highest-ranked context block verbatim.

    Useful as a zero-cost baseline: its text comes straight from the sources, so
    the gate should deliver it whenever it answers the question.

    Leading markdown headings are dropped. A heading is a topic label, not an
    answer, and echoing "# Entregas e Frete" at a customer who asked about
    shipping costs is not a useful baseline.
    """

    @staticmethod
    def _strip_leading_headings(text: str) -> str:
        lines = text.splitlines()
        while lines and (not lines[0].strip() or lines[0].lstrip().startswith("#")):
            lines.pop(0)
        return "\n".join(lines).strip() or text.strip()

    def complete(self, prompt: str, *, system: str = "") -> str:
        body = prompt.split("CONTEXT:", 1)[-1].split("QUESTION:", 1)[0].strip()
        # Up to the marker of the next block, not to a blank line or to any "[1]":
        # a chunk's own text may have blank lines after a heading, and footnotes.
        first = body.removeprefix("[1]").split("\n\n[2] ", 1)[0]
        return self._strip_leading_headings(first.strip())


class OpenAIProvider:
    """Adapter for the ``openai`` SDK. Imported lazily.

    Other keyword arguments go to the API with every call, as in
    ``OpenAIProvider(reasoning_effort="low")``. No ``temperature`` is sent unless you
    give one, because models that reason reject it.
    """

    def __init__(self, model: str = "gpt-6-luna", client: object | None = None, **kwargs: object) -> None:
        self.model = model
        self.kwargs = kwargs
        if client is None:
            try:
                from openai import OpenAI  # type: ignore[import-not-found]
            except ImportError as exc:  # pragma: no cover - env dependent
                raise ImportError(
                    "OpenAIProvider needs the openai package: pip install 'ancora-rag[openai]'"
                ) from exc
            client = OpenAI()
        self.client = client

    def complete(self, prompt: str, *, system: str = "") -> str:
        response = self.client.chat.completions.create(  # type: ignore[attr-defined]
            model=self.model,
            messages=[
                {"role": "system", "content": system or DEFAULT_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            **self.kwargs,
        )
        return (response.choices[0].message.content or "").strip()


class AnthropicProvider:
    """Adapter for the ``anthropic`` SDK. Imported lazily.

    Other keyword arguments go to the API with every call, as in
    ``AnthropicProvider(output_config={"effort": "low"})``. No ``temperature`` is sent
    unless you give one, because current models and SDKs reject it. ``max_tokens`` covers
    the model's thinking too, so a low value can leave no room for the answer. Above
    about 21,000, the SDK asks for a ``timeout`` as well.
    """

    def __init__(self, model: str = "claude-sonnet-5-6", client: object | None = None, **kwargs: object) -> None:
        self.model = model
        self.kwargs = {"max_tokens": 16000, **kwargs}
        if client is None:
            try:
                import anthropic  # type: ignore[import-not-found]
            except ImportError as exc:  # pragma: no cover - env dependent
                raise ImportError(
                    "AnthropicProvider needs the anthropic package: pip install 'ancora-rag[anthropic]'"
                ) from exc
            client = anthropic.Anthropic()
        self.client = client

    def complete(self, prompt: str, *, system: str = "") -> str:
        response = self.client.messages.create(  # type: ignore[attr-defined]
            model=self.model,
            system=system or DEFAULT_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": prompt}],
            **self.kwargs,
        )
        parts = [b.text for b in response.content if getattr(b, "type", "") == "text"]
        return "".join(parts).strip()
