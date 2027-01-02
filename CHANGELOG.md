# Changelog

## 0.1.4

### Added
- **A figure has to belong to what the reply says.** "Standard delivery takes 12 business days"
  passed if the page gave 5 days for standard delivery and 12 for the North region, because the
  12 is in the passage. Each figure is now read with what it is said of: its clause, the title
  or question above it, the sentence before, its row and column in a table. The reply is
  `unsafe_numeric` if another line of the retrieved passages has a figure of the same kind and
  fits its words clearly better. `ClaimCheck.reason` quotes both lines, without the title or the
  column that may tell them apart. It works on prices, percentages, times of the day, durations
  (also "24 hours" against "14 days"), sizes and counted things ("10 users"), in Portuguese,
  English, Spanish and Italian.

  The new check does not count these against a reply: what it denies ("it does not take 12
  days"), what it leaves out ("5 days, except in the North region"), what a price includes
  ("€121 including VAT"), a figure of the customer's that is within the limit ("yes, you can
  return it within 10 days", if the page gives 30) and the customer's own plan or product ("on
  the monthly plan, the assessment costs $70").
- `GroundingChecker(match_figures=False)` turns the new check off. It is part of `check_answer`
  and does nothing in `check_claim`.

### Before you upgrade
This only makes the gate stricter: it delivers no reply that was blocked before. Expect a few more
handoffs. A right reply may be blocked when
- its words are closer to another line, such as "bike rental" if the page has "bicycle rental"
  and "bike helmet rental";
- two documents give different figures for the same thing, one of them out of date.

To see what changes for you, run the same replies with and without the new check and read those
that differ. This is the call without it:

```python
checker = GroundingChecker(match_figures=False)
Ancora.from_directory("./kb", checker=checker).ask(question, provider=ScriptedProvider([reply]))
```

`unsupported_numbers` now also lists figures that are in your documents and belong to something
else. Their `reason` contains "for something else". A check takes a little longer, still a few
milliseconds for a usual reply.

It misses most calendar dates, and it does not know synonyms: see "What Ancora is not" in the
README.

## 0.1.3

### Changed
- `AnthropicProvider` and `OpenAIProvider` have new default models. They send a `temperature`
  only if you give one: it used to be 0, which these models reject. Any other keyword argument
  now goes to the API with every call. Before, all but Anthropic's `max_tokens` were ignored.
  That limit is now 16,000 by default, and not 1,024, because the model's thinking counts too.
- `ClaimCheck.claim` may differ from the text of the reply when it comes from a numbered
  list: a number that was left out of the check is not in it, one that was checked is
  written "3: Cancelamento", and an item inside a line is a claim of its own. So are the
  words before the first item, which may now be handed off for lack of support ("As formas de
  pagamento aceitas são: 1) Pix; 2) boleto"). The reply itself is delivered unchanged.
- `ClaimCheck.reason` may say "numbers that count the parts of a source and are not facts in
  it: 3". A reply that has such a number and little support is now `unsafe_numeric` instead of
  `ungrounded`.
- A line with only a figure ("3") is checked. It used to pass as the number of an item.

### Fixed
- **`AnthropicProvider` failed on every call.** Its default model was retired in June 2026, and
  current versions of the SDK do not take the `temperature` that it always sent. The default
  model of `OpenAIProvider` shuts down on 14 January 2027.
- **An empty reply was delivered as `grounded`.** A model that returns no text, because it
  declined or ran out of tokens, now causes a handoff with the verdict `no_evidence`.
- **A wrong figure in italics passed.** A number right after an underscore was not read, so
  "_3 dias úteis_", which is how WhatsApp marks italics, was never compared with the source.
  Figures in italics in your documents are now read too.
- **The number of a clause, step or page backed a wrong figure.** If the documents say "3. A
  entrega leva 5 dias úteis", the reply "A entrega leva 3 dias úteis" passed, because there
  is a 3 in the passage. The numbers that count the parts of a document are no longer facts:
  "3.", "3)", "3 -", "3️⃣", "## 3.", "3.1" followed by "3.2", "Art. 3º", "Cláusula 3",
  "Passo 3:", "Página 3 de 10". A reply may still
  - cite a part that the passage has: "conforme a cláusula 3", "tecle 3", or "o lanche 3" if
    the line above the list is "Lanches da casa";
  - say how many there are, if the passage has the last one: "são 8 etapas".

  The keys of a menu after "tecle:", dates such as "12/05" and "12 DE MAIO", phone numbers,
  footnotes such as "[3]" and the cells of a Markdown table are facts as before. So is any
  other number that is not written like that of a part, such as the 7 of "7 - Independência"
  under a line that only says "Setembro", the 25 of "December 25: closed" and the 3 of
  "Leve 3: R$ 70,00". This only makes the check stricter: it delivers no reply that was
  blocked before. Expect a handoff when a right reply
  - gives a number that the documents only have as the number of a part ("temos 4 lojas", for
    stores 1 to 3 under "Porto Alegre:" and 4 under "Canoas:", or "dia 5 de maio" for
    "5 - Reunião" under "Agenda de maio");
  - numbers the steps of a numbered document in a way that is not listed below: "1º Acesse",
    "1 Acesse", "#1", "[1]" or a column of a table;
  - says "o lanche 9" when the list takes more than one chunk, about 700 characters, and the
    search does not find the one with its title.
- **The numbers of a list were checked as facts.** A correct reply was blocked when it
  numbered its items in most of the ways that models do: "1. **Entrega:** ...", "1) ...",
  "**1.** ...", "1️⃣ ...", "1 - ..." at the start of a line, "Passo 1: ...". A number that
  opens an item and counts 1, 2, 3... is now left out of the check, and the item is judged as
  if it had a "-" in its place. So an item of one word, such as "3) Cheque", is not checked, as
  "- Cheque" never was. The number is still checked when
  - after "1 - " or "1️⃣ " comes another figure, a price or a word in lowercase ("3 - 5
    dias úteis", "2 - camas de solteiro");
  - the sources number everything in the list, as a phone menu or a list of floors does,
    and give that item another number ("9 para Cancelamento");
  - the line before the list says to type it ("No telefone, tecle:", "Ramais:").

  In "1. Entrega" and "**1. Entrega**" the number was never checked, and now it is only
  after a line that says to type it.
- **A short question in English got its own answer blocked as off topic.** In "How long does
  delivery take?" only one word is about the topic, so "Standard delivery takes 5 business
  days" shared too little with it. With the default `min_relevance`, a reply is now on topic
  too if it has more than half of the words left after those that only ask ("how long",
  "does", "take"). To pass this way, it needs a time for "how long", a price for "how much
  is", and any number in the question, as in "the A2 course". Questions without an English
  question word are scored as before.

  No reply that was delivered is now blocked. But two kinds of wrong reply that these
  questions used to block by accident can pass: a true sentence about the same thing that
  does not answer ("Express delivery takes 2 business days" for the question above), and a
  wrong figure that the number check misses because another sentence on the page has it.
- `ancora probe` no longer changes the number of a clause or step and counts it as a leak.
- `EchoProvider` no longer stops at a footnote such as "[1]" that opens a line.
- `ancora` no longer stops with an error when its output cannot take a character such as "✓",
  as when it is redirected on Windows. When an SDK is missing, it says what to install
  instead of printing a traceback.

## 0.1.2

### Added
- `rag-hallucination-audit` agent skill, with a script that checks answers a bot
  already gave against its knowledge base. It lives in the repository, not in
  the wheel, and needs `ancora-rag` 0.1.2 or later.
- `GroundingChecker.check_answer` accepts an optional `question` keyword, which
  `Ancora.ask` fills in. Pass it if you call the checker yourself: without it, a
  reply that is only a figure ("São 3 dias úteis.") passes if any page mentions it.
- `ClaimCheck.context`, also in `Answer.to_dict()`: the statement or question that a
  figure without a subject was read with. Empty for other claims, and when the source
  gives the figure away from the sentences about that subject.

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
- Expect a handoff when a figure without a subject ("São 5 dias úteis.") follows a
  statement or question about something else, or when its unit, currency or condition
  is not in the source ("5 dias corridos" for "5 dias úteis", "5% após a assinatura").
- A reply that is only a figure ("São 5 dias úteis.") is no longer off topic when the
  source gives that figure in the sentence about the customer's question.
- If you subclass `GroundingChecker`: a figure without a subject no longer goes through
  `check_claim`, unless no page is about its subject.
- If you set a threshold on `Answer.confidence`: the `support_score` of such a figure
  measures `context`, not the claim, so correct replies may score lower than before.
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
- **A figure without a subject passed if any page mentioned it.** In "O prazo de
  entrega é ótimo. São 3 dias úteis." the second sentence was checked alone, and a
  payments page with "3 dias úteis" vouched for it. A sentence that gives a figure
  without saying what it is about ("São 3 dias", "It costs $15", "O valor é R$ 15")
  is now compared with what the page about the statement, heading or question before
  it says, or the page about what the customer asked. If no page is about any of them,
  it is checked alone, as before.
- A figure of a single word ("$99.", "São 10%.") was not checked at all.
- A question that ends in a circled number ("Quer o plano ①?") made the gate loop
  forever. This never reached a release.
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
