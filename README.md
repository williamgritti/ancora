# Ancora

**Grounded answers, or an honest escalation. Never a confident guess.**

A dependency-free verification layer that sits between your RAG pipeline and your users.
It checks every sentence a model produces against the retrieved evidence, and refuses to
deliver anything it cannot trace back to a source.

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Zero dependencies](https://img.shields.io/badge/dependencies-0-brightgreen.svg)](pyproject.toml)

---

## The problem this solves

A support bot that answers 95% of questions well and invents a delivery deadline in the
other 5% is not 95% good. It is a liability, because you cannot tell the two apart at
delivery time, and the customer acts on the wrong one.

The damaging hallucination is almost never a vague sentence. It is a **specific number** —
a price, a deadline, a discount, a policy window. That is the one the customer screenshots.

Ancora is built around that observation.

## The case that motivates the whole library

Knowledge base says:

> O prazo de entrega padrão é de **5 dias úteis**.

Model says:

> O prazo de entrega é de **3 dias úteis**.

**Every word** of that sentence is in the source. Only the figure changed, so a check that
measures word overlap has no reason to stop it.

Ancora rejects it:

```
claim:         O prazo de entrega é de 3 dias úteis.
support_score: 1.00
reason:        numbers not present in any relevant source: 3
```

Lexical support was perfect. The number was wrong. **The number decides.**

## Install

```bash
pip install ancora-rag
```

The distribution is `ancora-rag` because `ancora` was already taken on PyPI by an
empty placeholder. The import name is unchanged:

```python
import ancora
```

No transitive dependencies. The core has no imports outside the standard library.
LLM SDKs are optional extras, imported lazily:

```bash
pip install "ancora-rag[anthropic]"   # or [openai]
```

## Quickstart

```python
from ancora import Ancora, AnthropicProvider

kb = Ancora.from_directory("./knowledge-base")
answer = kb.ask("Qual o prazo de entrega para o Norte?", provider=AnthropicProvider())

if answer.is_answerable:
    send_to_customer(answer.text)      # every claim traced to a cited source
else:
    handoff_to_human(answer.draft)     # the operator sees what the model wanted to say
```

`AnthropicProvider` and `OpenAIProvider` take a `model`. Name one in production, because
providers retire models and the defaults change with them. Any other keyword argument goes to
the API with every call, as in `OpenAIProvider(reasoning_effort="low")`.

The `draft` is deliberately preserved on rejection. Your human agent should see the
blocked answer — often it is 90% right and they only need to correct the figure.

### Without any LLM at all

`EchoProvider` returns the top-ranked chunk without the headings above its text. Every word
comes from your documents, which makes it useful as a baseline and as a zero-cost fallback:

```python
from ancora import Ancora, EchoProvider

kb = Ancora.from_texts({"faq": "O frete custa R$ 24,90 e é grátis acima de R$ 199,00."})
print(kb.ask("quanto custa o frete?", provider=EchoProvider()).text)
```

## How it works

```
question
   │
   ├─▶ BM25 retrieval ──────────────▶ evidence chunks (with char offsets)
   │                                        │
   ├─▶ generation (your provider) ──▶ draft answer
   │                                        │
   └─▶ grounding gate ◀─────────────────────┘
          │
          ├─ split draft into statements
          ├─ set aside greetings, small talk and questions, but not the facts beside them
          ├─ read a bare figure ("It takes 3 days") with the statement or question it is about
          ├─ score each claim: IDF-weighted token coverage vs. each chunk
          ├─ NUMERIC GUARD: every figure must appear in a *relevant* chunk, as a fact and
          │  not as the number of a clause, step or page
          ├─ and not as the figure of something else: the North region's 12 days are not
          │  the standard deadline
          ├─ RELEVANCE GATE: does the answer address the question at all?
          │
          └─▶ ANSWER · ESCALATE · REFUSE
```

Six decisions worth explaining:

**Model-free verification.** A second LLM call to check the first one shares the first
one's failure modes and doubles your latency and cost. The gate is deterministic
arithmetic over text, so it is auditable and it never has a bad day.

**IDF-weighted coverage, not raw overlap.** Rare words carry a claim's meaning. Without
weighting, a sentence built from common words scores high against any chunk.

**Locale-aware number canonicalisation.** `R$ 1.500,00`, `$1,500.00` and `1500` all
collapse to the same canonical form, so the guard works across pt-BR, it-IT and en-US
without configuration. This is where naive implementations quietly break.

**A figure belongs to something.** If your page says "Standard delivery: 5 business days.
North region: 12 business days.", both figures are in the passage, and only one of them is
the standard deadline. So each figure is read with what it is said of: its clause, the title
or the question above it, the sentence before, its row and column in a table. A reply is
blocked when another line of the retrieved passages, in the same document or another, has a
figure of the same kind and fits the words of the reply clearly better. The reason quotes
both lines. A reply may still name what it leaves out ("Standard delivery takes 5 days,
except in the North region") and what the customer has ("on the monthly plan, the assessment
costs $70").

**Grounded is not the same as relevant.** A bot can reply with a sentence copied
verbatim from your manual — perfectly traceable — that answers a question nobody asked.
The claim checker cannot see this, because it only ever compares the answer to the
evidence, never to the question. So there is a second gate that scores the answer
against the *question*, deliberately excluding the retrieved evidence from that
comparison: the evidence was fetched for that question, so including it would make
every answer look relevant.

**BM25, not a vector database.** For a knowledge base the size a support bot actually
has, lexical retrieval is competitive, inspectable, and does not silently degrade when an
embedding endpoint is down. A dense `Embedder` hook is available and *blends* with BM25
rather than replacing it: by default it gives 35% of the score, so words shared with the
question still weigh more.

## Tuning the gate

```python
from ancora import Ancora, GroundingChecker, Policy

kb = Ancora.from_directory(
    "./kb",
    checker=GroundingChecker(
        support_threshold=0.55,        # fraction of weighted claim tokens required
        hedged_threshold=0.40,         # lower bar for "geralmente...", "usually..."
        require_numeric_support=True,  # the guard. leave it on.
        match_figures=True,            # a figure must also belong to what the reply says
    ),
    policy=Policy(
        min_retrieval_score=0.12,      # below this the KB is treated as silent
        max_unsupported_claims=0,      # zero is the point of the library
        min_relevance=0.25,            # answer must address the question. 0 disables
        escalate_to_human=True,        # False -> refuse instead of hand off
        refusal_text="Não tenho essa informação confirmada na minha base.",
    ),
)
```

## Measure the gate instead of trusting it

A guardrail nobody has attacked is a guardrail nobody should rely on.
`ancora probe` builds adversarial test cases *from your own knowledge base* — real
sentences with one figure altered, true facts attached to the wrong subject, plausible
policies you never wrote — and reports what got through. Because the probes are derived
from the source, the expected outcome is known without anyone labelling anything.

```bash
ancora probe --kb ./knowledge-base
```

```
probes: 20   accuracy: 95%
hallucinations delivered: 1   correct answers blocked: 0

  fabricated   6/7
  faithful     6/6
  numeric      4/4
  swapped      3/3

hallucinations that got through:
  [fabricated] O atendimento funciona 24 horas por dia, todos os dias.
           policy absent from the knowledge base
```

That output is from the bundled example, and the leak is left in on purpose. The claim
recombines vocabulary and a number that both genuinely appear in the knowledge base
("rastreamento em até 24 horas"), and no document gives the opening hours, so there is
no right figure to compare it with. Reporting it is more useful than tuning the example
until the number reads 100%.

Run it in CI: the command exits non-zero when anything leaks.

### Industry-specific probes

Generic fabrications are weak evidence for a real audit. A clinic does not care whether
the bot invents a shipping policy; it cares about cancellation windows and procedure
prices. A *pack* is a JSON list of fabrications plausible for one industry — and
"plausible" is precisely what makes a hallucination dangerous, so the quality of those
strings is the quality of the audit.

```bash
ancora packs                                   # list what ships
ancora probe --kb ./kb --pack ecommerce        # bundled
ancora probe --kb ./kb --pack ./meu-pack.json  # your own
```

Seven verticals ship in pt-BR: `ecommerce`, `clinica`, `imobiliaria`, `juridico`,
`educacao`, `saas`, `financeiro`. Each is scoped to *administrative and commercial* claims
— the cancellation window, the fee, the SLA — rather than domain claims a support bot has
no business making in the first place.

Swapping the generic pack for the e-commerce one on the bundled example surfaces a
different and far more expensive leak: *"O frete é grátis para toda a região Norte"* — an
invented free-shipping promise assembled from vocabulary that really does appear in the
source. That is the finding a retailer would actually pay to know about.

## Command line

```bash
# answer one question
ancora ask --kb ./knowledge-base "qual o prazo de entrega?"

# full audit record as JSON
ancora ask --kb ./kb --provider anthropic --json "qual o prazo?"

# replay a question list and measure how much the gate blocks
ancora audit --kb ./kb --provider anthropic questions.txt --out audit.jsonl
```

`ancora audit` prints the number that matters in a sales conversation:

```
40 questions | 31 answered | 9 blocked (22% would have been an unverified reply)
```

## Use it from an AI agent

An [agent skill](skills/rag-hallucination-audit/SKILL.md) ships in this repository. It
teaches Claude Code, Codex, Cursor and other `SKILL.md`-compatible agents to check your
bot's real answers against your documents, run the probes and triage what they find.

```bash
npx skills add williamgritti/ancora
```

Or copy `skills/rag-hallucination-audit` into `~/.claude/skills/`. Then ask: *"check these
chatbot answers against our knowledge base"*.

## Audit trail

Every answer flattens to a JSON record with the claim-by-claim verdict, the character
offsets of each citation, and the retrieval scores:

```python
import json
print(json.dumps(answer.to_dict(), ensure_ascii=False, indent=2))
```

For regulated deployments, append `engine.audit_log(answer)` to a JSONL file. Each line
is a complete, replayable account of why a given answer was sent or blocked.

## Putting it in front of customers

An adapter for Evolution API with a Chatwoot-style handoff ships in
`ancora.integrations`. It is framework-agnostic — parse a payload, get a decision — and
still pulls in nothing:

```python
from ancora import Ancora, AnthropicProvider
from ancora.integrations import WhatsAppHandler, ChatwootHandoff

handler = WhatsAppHandler(
    Ancora.from_directory("./kb"),
    AnthropicProvider(),
    handoff=ChatwootHandoff(),   # credentials from the environment
)

reply = handler.handle_webhook(request.json)   # None if not a customer message
if reply and reply.should_send:
    send_whatsapp(reply.text)
```

The customer never sees a blocked draft; the agent always does, attached to the handoff as
a private note. `examples/whatsapp_server.py` is a complete working bot on `http.server`
alone — the whole path, parse to reply, fits on one screen.

Two details that only show up in production, handled here: the bot's own outgoing messages
are filtered out (otherwise it answers itself in a loop), and identifiers are masked in
logs keeping the trailing digits, because masking the last characters of
`5551999998888@s.whatsapp.net` leaves `pp.net` and identifies nothing.

## What Ancora is not

- **Not a retrieval framework.** It ships a competent BM25 so it works standalone. If you
  already have retrieval, wrap the passages it found in `ancora.Chunk` and call
  `GroundingChecker().check_answer(reply, chunks, question=question)`, which returns the check
  of each claim. `Ancora(chunks=...)` is for your own way of splitting documents: it still
  searches those chunks with BM25.
- **Not a semantic entailment model.** It catches invention, changed figures and many figures
  given for the wrong thing. It does not read a "not": "We deliver on Sundays" passes if the
  page says "We do not deliver on Sundays". Nor does it check the unit of a figure: "5 weeks"
  passes for "5 days". It will not catch every claim that recombines the source's own vocabulary
  and figures into something false — see the leaked probe above, which is left in the example
  output deliberately. Nothing cheap does. Nor will it reliably catch a false statement joined
  to a true one by a comma, a colon, a dash, brackets or "and": the two are scored together. A
  figure without a subject ("It takes 3 days") is compared with the sentence of the source that
  best fits the statement or question it goes with. If several fit equally well, any of their
  figures passes. If none has such a figure, others on the page count, and if no page is about
  them, so does any page. One more word ("São 15 dias de antecedência") makes it a claim of its
  own, which any retrieved passage that says so vouches for, unless another one fits the
  question better. A sentence whose only content is one word that is not a figure ("É grátis.")
  is not checked.
- **Not one that knows synonyms.** A figure is matched to its subject by the words alone. It
  takes another figure of the same kind in the retrieved passages, and words that tell the two
  apart. So a figure of something else can still pass if the page says "bicycle" and the reply
  "bike", if the line with the right figure was not retrieved, if a list names the thing only
  once (a line "Tickets for adults: $30" and then a line "Children: $15"), or if nothing but the
  order of the page tells which is which. So can most calendar dates, a figure written as a word
  ("two days") and one of the same thing in another role, such as the deposit given as the
  price. So can a figure that the customer said first: "Yes, you can cancel 15 days before", if
  the page says 30. In the other direction, a right reply in words closer to another line may be
  handed off: "Bike rental costs $10", if the page has "Bicycle rental: $10" and "Bike helmet
  rental: $3". So may a right reply when two documents disagree. `match_figures=False` turns
  this check off and keeps the numeric guard.
- **Not a reader of layouts.** In your documents, the number of a section, item, clause, step
  or page does not back a figure such as "3 days" if it is written in a usual way: "3. Delivery",
  "3 - Delivery", "Art. 3º", "Step 3:", "Page 3". In other ways it still does: "3-Delivery", a
  table of contents, or "3 Delivery" and "Policy 3:" if the passage does not number a 2 or a 4
  the same way. So does any other number in the passage, whatever it stands for: a date, a phone
  number, a footnote "[3]", a cell of a table. A reply may cite any part that the passage has,
  even the wrong one. If it calls an item by a name that the list does not use ("combo 2" for
  the second of "Today's specials"), it is handed off.
- **Not a judge of list numbers.** In a reply, a number that opens an item and counts 1, 2, 3...
  is taken for the number of a list and not checked. Where your documents number everything in
  the list, as a phone menu does, a wrong number is blocked, except in "1. Vendas" and
  "**1. Vendas**" or if the documents spell it as a word. Two numbers that change places pass.
  The same rule can block a right reply that numbers things 1, 2, 3 when the documents give them
  room or floor numbers.
- **Not a parser of small talk.** Greetings and closings are recognised from a fixed list in
  Portuguese and English. Small talk outside it is checked like a fact and may cause a
  needless handoff. So may a customer name in lowercase ("Oi, maria silva!") and the part of
  a closing question before its last comma. Text inside a question, a condition that opens
  one, and a claim run into a thank-you with no punctuation or figure are not checked. The
  one exception: beside other statements, a question may be blocked if the page gives its
  figure for something else ("Did you know that standard delivery takes 12 days?"). A
  customer message that shares no word with your documents, such as "Oi", is handed off
  whatever the reply is, so answer greetings before you call `ask()`.
- **Not a jailbreak or prompt-injection defence.** Different problem, different layer.

Being explicit about the boundary is the point. A guardrail that overstates its coverage
is worse than none, because you stop watching.

## Design principle

> A wrong answer delivered confidently costs more than a handoff.

Every default in this library follows from that. `max_unsupported_claims` is 0. The
numeric guard is on. The refusal path is the well-lit one.

## License

MIT — see [LICENSE](LICENSE).
