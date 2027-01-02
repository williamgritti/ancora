---
name: rag-hallucination-audit
description: Audit a RAG or customer-support chatbot for hallucinations against its own knowledge base, using the open-source ancora-rag package. Use when the user wants to check whether a bot invents prices, deadlines, discounts or policies, verify chatbot answers or transcripts against source documents, red-team or stress-test a knowledge base, add a grounding check to a RAG pipeline or CI, or asks in Portuguese to "auditar o chatbot", "testar alucinação" or "verificar as respostas do bot".
license: MIT
compatibility: Requires Python 3.10+ and the ancora-rag package from PyPI. Runs locally; no API key needed.
---

# RAG hallucination audit

Check chatbot answers against the documents they are supposed to come from, using
[Ancora](https://github.com/williamgritti/ancora). The checks are deterministic, run
locally and call no model. Report in the user's language.

## Choose the right check

These answer different questions. Do not present one as the other.

| The user wants to know | Run | What is tested |
|---|---|---|
| Did my bot's answers invent anything? | `scripts/check_answers.py` | Real answers from the bot |
| Would Ancora catch hallucinations on my content? | `ancora probe` | **Ancora's gate** on this knowledge base, never the user's bot |

If the user asks to audit "the bot" and has transcripts or can produce answers, start with
`check_answers.py`. With only a knowledge base, run `probe` and say that the bot itself has
not been tested.

## Setup

```bash
python -m pip install "ancora-rag>=0.1.4"   # use the project's virtual environment
```

The knowledge base must be a directory of UTF-8 `.md`, `.markdown`, `.txt`, `.text` or
`.rst` files. Other files are skipped **silently**, so convert PDF, DOCX, HTML or database
exports to text first, in a separate directory, and confirm that every source made it across.

## Check real answers

Write one JSON object per line, copying the bot's answers verbatim:

```json
{"question": "Qual o prazo de entrega?", "answer": "O prazo é de 3 dias úteis."}
```

Then run, with the script path relative to this skill's directory:

```bash
python scripts/check_answers.py --kb ./knowledge-base answers.jsonl --out results.jsonl
```

Each answer is reported as `pass`, `flag` or `unchecked`. `unchecked` means that it held no
verifiable claim (only a question back, for example), so do not count it as verified. The script
stops if `ancora-rag` is older than 0.1.4, because those versions let through wrong figures, such
as the 12 days of the North region given as the standard deadline.
Exit codes: `0` nothing flagged, `3` something flagged, `1` bad input.

Transcripts often hold personal data. Keep the input and results out of version control, and
strip names, phone numbers and order numbers that the check does not need.

## Stress-test the gate

```bash
ancora packs                                      # list industry packs
ancora probe --kb ./knowledge-base --pack ecommerce
ancora probe --kb ./knowledge-base --pack ecommerce --report audit.html --client "Name"
```

Packs: `clinica`, `ecommerce`, `educacao`, `financeiro`, `imobiliaria`, `juridico`, `saas`.
They are all in Brazilian Portuguese. For another language or industry, write a JSON file
`{"fabrications": ["...", "..."]}` with 10 or so false but plausible claims in the knowledge
base's language, and pass its path to `--pack`. Good ones reuse the business's vocabulary
and promise something specific.

Exit code `3` means that at least one probe leaked. It is a finding, not a crash. `--json`
prints JSON *after* the text summary, so stdout as a whole is not valid JSON.

## Triage before reporting

Read the source documents for every finding. The tool measures word and number overlap, so
its output is a lead, not a conclusion.

**Flagged answers**
- `unsafe_numeric`: a figure is missing from the relevant source, or the source gives it for
  something else. Usually the most serious; quote the figure in the source beside it. If the
  reason says "for something else", find both lines that it quotes in the documents: a heading
  or the title of a column may be what tells them apart. It is a false alarm if the reply only
  uses another word for the right one ("bike" for "bicycle"). If both lines are about the same
  thing, two documents disagree: report that, and not the answer.
- `ungrounded`: a claim has little support. It may be invention, or a correct paraphrase in
  different words, or an answer in a different language from the knowledge base.
- `off_topic`: true to the source, but it shares few words with the question. Either it answers
  something else, or it is a correct short reply ("Up to 6 instalments" to "How can I pay?").
- `no_evidence`: nothing relevant was retrieved. Check whether the documents have a gap. A
  reply to a greeting ("Oi") lands here too, because the documents do not mention it. That is a
  false alarm.
- An honest "I don't have that information" can be flagged too. That is correct bot behaviour.

**Probe leaks**
- `fabricated`: first check whether the claim is actually true. Pack claims are assumed to be
  false, so a business that really is open 24 hours gets a false alarm. Remove true claims
  in a custom pack and run again.
- `numeric` or `swapped`: check for another passage that makes the statement valid.

**Passing is not proof.** Ancora misses false claims that recombine words and figures which
do appear in the source: on the bundled example, "O frete é grátis para toda a região Norte"
passes although no document says so. It does not read a "not" or the unit of a figure: "We deliver
on Sundays" passes if the source says that they do not, and so does "5 weeks" for "5 days". It
also trusts a source that is outdated. Read a sample of
passing answers, starting with those that state prices, deadlines or exceptions.

## Report

Lead with confirmed problems, most costly to the business first. For each one give the
question, the bot's claim, what the source says (file and quote) and the fix. Then list
false alarms and gaps in the documents separately, how many answers were checked, flagged
and unchecked, and the limits above. Never turn a probe score into a claim such as
"the bot is 95% accurate".

Do not loosen thresholds or drop inconvenient probes to improve a score.

## Put the gate in the pipeline

Only when the user asks for prevention:

```python
from ancora import Ancora, ScriptedProvider

kb = Ancora.from_directory("./knowledge-base")
result = kb.ask(question, provider=ScriptedProvider([bot_answer]))
if result.is_answerable:
    send(result.text)
else:
    handoff(result.draft)   # a person sees the blocked draft; the customer does not
```

This checks an answer that the existing bot already wrote, using Ancora's own retrieval. In
CI, run `ancora probe` when the knowledge base changes: it exits non-zero on a leak.
