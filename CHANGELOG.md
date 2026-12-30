# Changelog

## Unreleased

### Added
- `rag-hallucination-audit` agent skill, with a script that checks answers a bot
  already gave against its knowledge base. It lives in the repository, not in
  the wheel, and works with the published 0.1.1.

### Changed
- Expect some new handoffs: sentences that used to skip the gate now meet the
  same support and relevance thresholds as any other. That includes
  - customer data repeated back ("Seu pedido é o 48213, certo?"), because no
    source contains it;
  - the part of a closing question before its last comma ("Vou te transferir
    para um atendente, tudo bem?");
  - a customer's full name in lowercase ("Oi, maria silva!"). Capitalise profile
    names before they reach the prompt or template.
- `ClaimCheck.claim` no longer includes the greeting or closing question that
  shared the claim's sentence, and a sentence with emoji between its statements
  yields one `ClaimCheck` for each.
- Unrecognised small talk or a loose paraphrase beside an emoji ("Imprevistos
  acontecem 💙") is now checked on its own and may cause a handoff, as it already
  did beside a full stop. Common reactions ("Que pena", "Excelente escolha") are
  recognised.
- `GroundingChecker.check_claim` accepts an optional `topic` keyword. `check_answer`
  passes it only for a sentence with several statements. A subclass that overrides
  `check_claim` should accept it.

### Fixed
- **A greeting switched the gate off for its whole sentence.** "Olá, o prazo é de
  3 dias úteis" was delivered unchecked because it starts with "Olá". The same
  happened after thanks and "vou verificar", and to a statement followed by a
  closing question ("..., certo?", "... 😊 Posso ajudar em algo mais?"). Greetings,
  small talk and questions are now set aside on their own, and the statement
  beside them is checked. Upgrade if your bot greets customers.
- **An emoji let a true statement vouch for a false one.** In "A troca é sempre
  grátis! 😊 O prazo de entrega é de 5 dias úteis" the two were scored as one
  sentence, and the true half carried the other through. A typed smiley, "•", and a
  full stop followed by bold, quotes, a lowercase letter or no space did the same.
  Each statement is now checked on its own. A figure that does not say what it is
  about ("São apenas 3 dias úteis", "Seu pedido chega em 3 dias") is still checked
  with the words before the emoji. Upgrade if your bot uses emoji.
- Two true facts from different pages, joined by an emoji, are no longer blocked for
  not sharing a source.
- Small talk in a sentence of its own ("Sou a assistente virtual da loja.",
  "Desculpe a demora!") no longer blocks a correct answer.
- README and demo: the motivating example quoted a support score of 0.80 that the
  library never produced (it is 1.00), and comparisons with other checkers that
  were never measured.
- The test suite and CI failed on Python 3.10, which has no `tomllib`. They use
  `tomli` there, as a development dependency only.

## 0.1.1

### Changed
- Distribution name is `ancora-rag`; the import name stays `ancora`. The PyPI
  name `ancora` is held by an empty placeholder (0.0.0.dev0, no summary, no
  author, one release), so it was unavailable.

### Added
- `[project.urls]` so the PyPI page links back to the repository, the issue
  tracker and the changelog. Without it, anyone arriving via `pip install`
  had no route to the source.

## 0.1.0

First release.

### Added
- `Ancora` engine: retrieve → generate → verify → decide.
- `GroundingChecker` with IDF-weighted claim coverage and a hard numeric guard.
- `Policy` for the answer / escalate / refuse decision.
- BM25 retrieval with an optional dense-embedding blend.
- Sentence-aware chunking that preserves character offsets for citations.
- Locale-aware number canonicalisation (pt-BR, it-IT, en-US).
- Light multilingual stemmer for Portuguese, Spanish, Italian and English.
- Provider adapters for OpenAI and Anthropic, plus `ScriptedProvider` and
  `EchoProvider` for deterministic testing.
- `ancora ask` and `ancora audit` command line entry points.
- JSON audit trail on every answer.

### Fixed during development
- Numeric guard checked the union of all retrieved chunks, so an unrelated
  document could license a figure. Scoped to lexically related chunks.
- A claim's own numbers counted toward lexical coverage, letting an invented
  figure select the chunk that would then license it. Numeric tokens are now
  excluded from coverage.
- No stemming, so verbatim source sentences could score 0.0 on retrieval and
  be wrongly escalated.
