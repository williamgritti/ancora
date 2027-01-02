"""The grounding gate: does the evidence actually support the answer?

The gate runs after generation and before delivery. It is deliberately
model-free — a second LLM call to "check" the first one shares the first
one's failure modes and doubles the cost. Instead each claim is verified
against the retrieved text by weighted lexical coverage plus a hard
numeric guard.

The numeric guard is the part that matters commercially. The expensive
hallucination in a support bot is not a vague sentence, it is an invented
price, deadline or percentage. A number that appears in no cited chunk is
rejected outright regardless of how well the rest of the sentence scores.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import replace
from typing import NamedTuple, Sequence

from .attachment import Misplaced, misplaced_figures
from .courtesy import bare_yes, claim_text, opens_politely
from .numbering import bullet_lists
from .outline import numbers_to_check, read_source
from .textutil import (
    condition_words,
    extract_numbers,
    measures,
    split_sentences,
    split_statements,
    subject_words,
    tokenize,
)
from .questions import topic_share
from .types import ClaimCheck, Chunk

__all__ = ["GroundingChecker", "is_checkable_claim"]


# Hedges do not make a sentence unverifiable, but they do lower the bar for
# how confidently it must be supported.
_HEDGE_RE = re.compile(
    r"\b(talvez|possivelmente|geralmente|normalmente|costuma|pode ser|"
    r"maybe|possibly|generally|usually|typically|might|may)\b",
    re.IGNORECASE,
)


def is_checkable_claim(sentence: str, *, min_content_tokens: int = 2) -> bool:
    """Whether a sentence asserts something worth verifying."""
    return bool(_claim_to_check(sentence, min_content_tokens))


# Enough of a statement to tell what the next one is about.
_MAX_CONTEXT = 300
# How many statements back the subject of a figure may be, and how many of the
# things that the customer asks about it may answer.
_MAX_SUBJECTS = 3
_PRICES = {"real", "dollar", "euro", "pound", "percentage"}
# The number of an item that bullet_lists left alone, as in a list that starts at 2.
_LIST_NUMBER_RE = re.compile(r"[\s*]*\d{1,2}[\s*]*[.):][\s*.):]*")
_QUESTION_PARTS_RE = re.compile(r"[?.!;,\n]| (?:e|and) ")
_ASKING_RE = re.compile(
    r"\b(?:qua(?:l|is|ndo)|q(?:ua)?n?t[oa]s?|que horas|como|onde|saber"
    r"|what|which|when|how|where|know)\b",
    re.IGNORECASE,
)


def _claim_to_check(sentence: str, min_content_tokens: int) -> str:
    """The claim a sentence makes, or "" if there is nothing to verify."""
    claim = claim_text(sentence)
    size = len(tokenize(claim))
    if not claim or size >= min_content_tokens:
        return claim
    # "Claro, pode sim!", "Olá, às 16h!": one word is too little to verify, yet
    # it may be the whole answer, so the sentence is held to account as it stands.
    # After a greeting or before a question it is more likely a name ("Oi,
    # querida!"), unless it is a figure.
    if not size or (not extract_numbers(claim) and ("?" in sentence or opens_politely(sentence))):
        return ""
    return sentence if len(tokenize(sentence)) >= min_content_tokens else ""


class _Line(NamedTuple):
    """One sentence of the evidence."""

    chunk_id: str
    words: list[str]
    numbers: set[str]
    measures: set[str]

    def gives(self, kinds: set[str]) -> bool:
        """Whether it has a figure of one of these kinds, or any if there are none."""
        return bool(self.measures & kinds if kinds else self.numbers)


def _figure_alone(text: str) -> bool:
    """Whether a statement gives a figure without saying what it is about."""
    # "São 3:" counts the list that follows.
    return bool(extract_numbers(text)) and not subject_words(text) and not text.endswith(":")


def _reject(found: Sequence[Misplaced], checks: list[ClaimCheck]) -> None:
    """Fail the checks of the claims with a figure that belongs to something else."""
    read = [(set(extract_numbers(check.claim)), set(tokenize(check.claim))) for check in checks]
    for claim, source, expected in found:
        numbers = tuple(dict.fromkeys(extract_numbers(claim.written)))
        words = set(tokenize(claim.text))
        fits = [(len(mine.intersection(numbers)), len(words & said)) for mine, said in read]
        n = fits.index(max(fits))
        reason = (
            f'the source gives {claim.written} for something else ("{_shorten(source.text)}");'
            f' for this it gives {expected.written} ("{_shorten(expected.text)}")'
        )
        # "Did you know that it takes 12 days?" is no claim that was checked, unlike what
        # comes before the "ok?" of "It takes 12 days, ok?".
        if not fits[n][0] or claim.text.endswith("?") and checks[n].claim not in claim.text:
            read.append((set(numbers), words))
            checks.append(
                ClaimCheck(
                    claim=claim.text,
                    supported=False,
                    support_score=0.0,
                    unsupported_numbers=numbers,
                    reason=reason,
                )
            )
        elif checks[n].supported:
            checks[n] = replace(
                checks[n], supported=False, unsupported_numbers=numbers, reason=reason
            )


def _shorten(text: str, size: int = 120) -> str:
    return text if len(text) <= size else text[: size - 1].rstrip() + "…"


def _asked(question: str) -> list[str]:
    """What the customer asks about: not the boleto in "Paguei no boleto, qual o prazo?"."""
    sentences = [s for s in re.findall(r"[^?.!;\n]+\??", question) if claim_text(s.rstrip("?"))]
    asking = [s for s in sentences if "?" in s or _ASKING_RE.search(s)] or sentences
    parts: list[str] = []
    for sentence in asking:
        word = _ASKING_RE.search(sentence)  # what comes before is a remark
        parts += _QUESTION_PARTS_RE.split(sentence[word.start() if word else 0 :])
    parts = [part.strip()[:_MAX_CONTEXT] for part in parts]
    return [part for part in parts if claim_text(part)][-_MAX_SUBJECTS:]


def _best_lines(page: Sequence[_Line], about: Sequence[str]) -> list[int]:
    """Where a page has the most words of a subject.

    Each word counts the same: "Pro" is on more pages than "plans", but
    "Pro: $29" fits "the Pro plan" as well as the heading "Plans" does.
    """
    scores = [len(set(about).intersection(line.words)) for line in page]
    best = max(scores, default=0)
    return [n for n, score in enumerate(scores) if score and score == best]


def _lines_beside(
    page: Sequence[_Line], places: Sequence[int], kinds: set[str], *, strict: bool
) -> list[_Line]:
    """The lines at these places that give such a figure, best with the same unit.

    With ``strict``, a similar unit will not do.
    """
    given = [page[n] for n in places if page[n].gives(kinds)]
    same_unit = [line for line in given if kinds <= line.measures]
    if same_unit or not given:
        return same_unit
    if strict:
        return []
    # "Cancele em até 7 dias. O dinheiro volta em 10 dias úteis."
    after = [page[n + 1] for n in places if n + 1 < len(page)]
    return [line for line in after if kinds <= line.measures] or given


def _next_lines(page: Sequence[_Line], places: Sequence[int], kinds: set[str]) -> list[_Line]:
    """The first line with a figure of one of these kinds after each of these places."""
    found: set[int] = set()
    wanted, following = set(places), -1
    for n in range(len(page) - 1, -1, -1):  # once, however many places there are
        if page[n].gives(kinds):
            following = n
        if n in wanted and following >= 0:
            found.add(following)
    return [page[n] for n in sorted(found)]


def _missing(claimed: Sequence[str], available: set[str]) -> tuple[str, ...]:
    """The numbers of a claim that its source does not have."""
    # A bare percentage is also satisfied by the plain number appearing in the
    # source ("30%" vs "30 por cento").
    return tuple(
        dict.fromkeys(
            n
            for n in claimed
            if n not in available and not (n.endswith("%") and n[:-1] in available)
        )
    )


class GroundingChecker:
    """Verifies candidate answers against retrieved evidence.

    ``support_threshold`` is the fraction of a claim's IDF-weighted content
    tokens that must appear in a single supporting chunk. 0.55 is a
    deliberate default: high enough to reject invention, low enough to
    tolerate paraphrase, which is what you want from a model that is
    summarising rather than quoting.

    ``match_figures`` also rejects a figure that the sources give for something
    else: the deadline of the North region as the standard one. It is part of the
    check of figures, so it does nothing without ``require_numeric_support``. Only
    :meth:`check_answer` does it, as it takes the whole reply.
    """

    match_figures = True

    def __init__(
        self,
        *,
        support_threshold: float = 0.55,
        hedged_threshold: float = 0.40,
        require_numeric_support: bool = True,
        match_figures: bool = True,
        numeric_scope_threshold: float = 0.30,
        min_content_tokens: int = 2,
    ) -> None:
        if not 0.0 <= support_threshold <= 1.0:
            raise ValueError("support_threshold must be between 0 and 1")
        if not 0.0 <= hedged_threshold <= 1.0:
            raise ValueError("hedged_threshold must be between 0 and 1")
        if not 0.0 <= numeric_scope_threshold <= 1.0:
            raise ValueError("numeric_scope_threshold must be between 0 and 1")
        self.support_threshold = support_threshold
        self.hedged_threshold = hedged_threshold
        self.require_numeric_support = require_numeric_support
        self.match_figures = match_figures
        self.numeric_scope_threshold = numeric_scope_threshold
        self.min_content_tokens = min_content_tokens

    # -- internals -------------------------------------------------------

    @staticmethod
    def _idf(chunks: Sequence[Chunk]) -> dict[str, float]:
        """Inverse document frequency over the evidence set.

        Rare words carry the meaning of a claim; without weighting, a
        sentence made of common words scores high against any chunk.
        """
        n = len(chunks) or 1
        df: Counter[str] = Counter()
        for chunk in chunks:
            df.update(set(tokenize(chunk.text)))
        return {term: math.log(1.0 + n / (freq or 1)) for term, freq in df.items()}

    @staticmethod
    def _lexical_tokens(tokens: Sequence[str]) -> list[str]:
        """Drop numeric tokens from a token list.

        Coverage must measure *topical* overlap only. If a claim's own figure
        counts toward selecting the chunk that will then license that figure,
        the guard becomes circular: a payments page containing "3 dias uteis"
        outranks the delivery page for the claim "delivery takes 3 days",
        purely because it shares the invented number.
        """
        return [t for t in tokens if not any(ch.isdigit() for ch in t)]

    def _coverage(
        self, claim_tokens: Sequence[str], chunk_tokens: set[str], idf: dict[str, float]
    ) -> float:
        """IDF-weighted fraction of a claim's non-numeric tokens in the chunk."""
        claim_tokens = self._lexical_tokens(claim_tokens)
        if not claim_tokens:
            return 0.0
        default_idf = math.log(2.0)
        total = sum(idf.get(t, default_idf) for t in claim_tokens)
        if total <= 0:
            return 0.0
        matched = sum(idf.get(t, default_idf) for t in claim_tokens if t in chunk_tokens)
        return matched / total

    @staticmethod
    def _subject(statement: str, text: str, idf: dict[str, float]) -> str:
        """What a statement tells the next one it is about, or ""."""
        # "E a entrega?" claims nothing, but the figure after it answers it.
        # "Olá, tudo bem?" would be left out as a statement too.
        about = (text or claim_text(statement.replace("?", ".")))[-_MAX_CONTEXT:]
        # "Entrega:" is a heading, "Maria!" is a name.
        return about if any(word in idf for word in subject_words(about)) else ""

    @staticmethod
    def _pages(evidence: Sequence[Chunk], *, parts: bool = True) -> list[list[_Line]]:
        """The documents of the evidence, sentence by sentence.

        With ``parts=False``, without the numbers that only count their parts.
        """
        pages: dict[str, list[_Line]] = {}
        for chunk in sorted(evidence, key=lambda chunk: chunk.start):
            for text in split_sentences(chunk.text if parts else read_source(chunk.text).text):
                line = _Line(chunk.id, tokenize(text), set(extract_numbers(text)), measures(text))
                pages.setdefault(chunk.doc_id, []).append(line)
        return list(pages.values())

    def _check_figure(
        self,
        figure: str,
        subjects: Sequence[str],
        questions: Sequence[str],
        pages: Sequence[list[_Line]],
        idf: dict[str, float],
    ) -> ClaimCheck | None:
        """Verify a figure as a claim about what the reply was talking about.

        The nearest of ``subjects`` whose page has figures of that kind (a price, a
        number of days) decides. If none has, the figure may answer any of the
        customer's ``questions``. None means that no page is about them.
        """
        for subject in subjects:
            check = self._check_about(figure, subject, pages, idf)
            if check:
                return check
        answers = [self._check_about(figure, asked, pages, idf) for asked in questions]
        checks = sorted(filter(None, answers), key=lambda check: not check.supported)
        if checks or not subjects:
            return checks[0] if checks else None
        return ClaimCheck(
            claim=figure,
            supported=False,
            support_score=0.0,
            unsupported_numbers=tuple(dict.fromkeys(extract_numbers(figure))),
            reason=f'no relevant source gives such a figure (read with "{subjects[0]}")',
            context=subjects[0],
        )

    def _check_bare(
        self,
        figure: str,
        beside: str,
        subjects: Sequence[str],
        questions: Sequence[str],
        pages: Sequence[list[_Line]],
        idf: dict[str, float],
        *,
        alone: bool,
    ) -> ClaimCheck | None:
        """Verify a figure without a subject. None leaves it to ``check_claim``."""
        check = None
        if beside:
            # "A consulta dura 50 minutos. Custa R$ 200.", but not "O Pix tem
            # 5% de desconto. São 5 dias úteis."
            check = self._check_about(figure, beside, pages, idf, beside=True)
        check = check or self._check_figure(figure, subjects, questions, pages, idf)
        if not check and alone:  # "$99.": too short for check_claim
            check = self._check_alone(figure, pages)
        return check

    @staticmethod
    def _check_alone(figure: str, pages: Sequence[list[_Line]]) -> ClaimCheck | None:
        """Reject a figure that no page has, whatever it is about."""
        numbers = set().union(*(line.numbers for page in pages for line in page))
        missing = _missing(extract_numbers(figure), numbers)
        if not missing:
            return None
        return ClaimCheck(
            claim=figure,
            supported=False,
            support_score=0.0,
            unsupported_numbers=missing,
            reason=f"numbers not present in any relevant source: {', '.join(missing)}",
        )

    def _check_about(
        self,
        figure: str,
        subject: str,
        pages: Sequence[list[_Line]],
        idf: dict[str, float],
        *,
        beside: bool = False,
    ) -> ClaimCheck | None:
        """Look for a figure where the page about a subject gives one of its kind.

        That is in the sentences about the subject, else in the next one that has
        such a figure, else anywhere on the page. With ``beside``, only the first
        will do. None means that there is no such figure to compare with.
        """
        about = subject_words(subject)
        kinds = measures(figure)

        def fit(page: list[_Line]) -> tuple[float, bool, int]:
            words = [word for line in page for word in line.words]
            priced = any(page[n].gives(kinds) for n in _best_lines(page, about))
            # "Refunds: within 30 days of delivery" mentions delivery too, but later.
            first = next((n for n, word in enumerate(words) if word in about), len(words))
            return self._coverage(about, set(words), idf), priced, -first

        page = max(pages, key=fit, default=[])
        near = _best_lines(page, about)
        claimed = extract_numbers(figure)
        price = kinds & _PRICES
        # "Custa R$ 70 e dura 50 minutos": the source may say so in two sentences.
        two = price and kinds - price and len(set(claimed)) > 1
        lines: list[_Line] = []
        close = True
        for wanted in [price, kinds - price] if two else [kinds]:
            given = _lines_beside(page, near, wanted, strict=beside)
            if not given and not beside:
                close = False
                given = _next_lines(page, near, wanted)
                given = given or [line for line in page if line.gives(wanted)]
            lines += given
        if not near or not lines:
            return None

        missing = _missing(claimed, set().union(*(line.numbers for line in lines)))
        found = [line for line in lines if any(not _missing([n], line.numbers) for n in claimed)]
        sources = {line.chunk_id for line in found}
        units = set().union(*(line.measures for line in page if line.chunk_id in sources))
        condition = condition_words(figure)
        if missing:
            reason = "numbers not present in any relevant source: " + ", ".join(missing)
        elif condition and not any(set(condition).intersection(line.words) for line in page):
            reason = "the source does not mention the condition"  # "5% after the signature"
        elif not kinds <= units:
            reason = "the source uses another unit"  # "14 months" for "14 days"
        else:
            reason = ""
        return ClaimCheck(
            claim=figure,
            supported=not reason,
            support_score=fit(page)[0],
            supporting_chunk_ids=() if reason else tuple(sorted(sources)),
            unsupported_numbers=missing,
            reason=reason and f'{reason} (read with "{subject}")',
            context=subject if close else "",
        )

    def _topic(
        self, sentence: str, evidence: Sequence[Chunk], idf: dict[str, float]
    ) -> Chunk | None:
        """The chunk a sentence is about, among those with figures to compare."""
        tokens = tokenize(sentence)
        return max(
            (chunk for chunk in evidence if extract_numbers(chunk.text)),
            key=lambda chunk: self._coverage(tokens, set(tokenize(chunk.text)), idf),
            default=None,
        )

    # -- public API ------------------------------------------------------

    def check_claim(
        self,
        claim: str,
        evidence: Sequence[Chunk],
        idf: dict[str, float] | None = None,
        *,
        topic: Chunk | None = None,
    ) -> ClaimCheck:
        """Verify one sentence against the evidence chunks.

        ``topic`` is the chunk that the text around the claim is about. When it
        fits the claim as well as any other, the claim's figures must be there.
        """
        idf = idf if idf is not None else self._idf(evidence)
        claim_tokens = tokenize(claim)
        threshold = self.hedged_threshold if _HEDGE_RE.search(claim) else self.support_threshold

        scored: list[tuple[float, "Chunk"]] = []
        best_score = 0.0
        supporting: list[str] = []
        for chunk in evidence:
            score = self._coverage(claim_tokens, set(tokenize(chunk.text)), idf)
            scored.append((score, chunk))
            if score > best_score:
                best_score = score
            if score >= threshold:
                supporting.append(chunk.id)

        # Numeric guard: every number asserted must appear in a chunk that is
        # *about the same subject* as the claim.
        #
        # Scoping matters. Checking against the union of all retrieved chunks
        # means an unrelated document licenses any figure it happens to
        # contain: a payments page that mentions "3 dias uteis" would silently
        # authorise "delivery takes 3 days". So only chunks that clear a
        # relaxed lexical bar count, plus the single best chunk, which keeps
        # a fact split across neighbouring chunks of one document verifiable.
        unsupported_numbers: tuple[str, ...] = ()
        reason = "numbers not present in any relevant source: "
        if self.require_numeric_support:
            claimed = extract_numbers(claim)
            if claimed:
                # Relative floor: a chunk only licenses a figure if it is
                # nearly as on-topic as the best match. An absolute threshold
                # alone is too permissive once several documents share generic
                # vocabulary ("dias uteis" appears on both the delivery and
                # the payments page).
                floor = max(self.numeric_scope_threshold, best_score * 0.75)
                in_scope = [c for s, c in scored if s >= floor]
                if not in_scope and scored:
                    in_scope = [max(scored, key=lambda pair: pair[0])[1]]
                # "✅ Aceitamos Pix e cartão ✅ Pix com 10% de desconto": the coupon
                # page has a 10% discount too, but the reply is about payment.
                if topic in in_scope:
                    bar = next(s for s, c in scored if c == topic)
                    in_scope = [c for s, c in scored if c == topic or s > bar]
                facts = set().union(*(read_source(chunk.text).facts for chunk in in_scope))
                unsupported_numbers = _missing(claimed, facts)
                parts = set().union(*(read_source(chunk.text).parts for chunk in in_scope))
                if not parts.isdisjoint(unsupported_numbers):
                    # "O lanche 12": "Lanches da casa" may be in another chunk.
                    docs = {chunk.doc_id for chunk in in_scope}
                    sources = [read_source(c.text) for c in evidence if c.doc_id in docs]
                    quantities = numbers_to_check(claim, sources)
                    unsupported_numbers = tuple(
                        number
                        for number in unsupported_numbers
                        if number in quantities or number not in parts
                    )
                if unsupported_numbers and parts.issuperset(unsupported_numbers):
                    reason = "numbers that count the parts of a source and are not facts in it: "

        if unsupported_numbers:
            return ClaimCheck(
                claim=claim,
                supported=False,
                support_score=best_score,
                supporting_chunk_ids=tuple(supporting),
                unsupported_numbers=unsupported_numbers,
                reason=reason + ", ".join(unsupported_numbers),
            )

        supported = bool(supporting)
        return ClaimCheck(
            claim=claim,
            supported=supported,
            support_score=best_score,
            supporting_chunk_ids=tuple(supporting),
            reason="" if supported else f"lexical support {best_score:.2f} < {threshold:.2f}",
        )

    def relevance(self, question: str, answer: str, evidence: Sequence[Chunk]) -> float:
        """How much of the question's topic the answer actually addresses.

        Groundedness and relevance are different properties. A support bot
        can reply with a sentence copied verbatim from the manual - perfectly
        traceable - that answers a question nobody asked. The claim checker
        cannot see that, because it only ever compares the answer to the
        evidence, never to the question.

        Scored as IDF-weighted coverage of the question's content tokens by
        the *answer alone*. The evidence is deliberately excluded from the
        haystack: it was retrieved for this question, so it covers the
        question by construction and would make every answer look relevant.
        ``evidence`` is used only to weight terms by rarity.

        In a short question most words may only ask, so an answer with more
        than half of its topic counts as relevant too. That says less than the
        same share of every word, so it scores half of it.
        """
        question_tokens = self._lexical_tokens(tokenize(question))
        if not question_tokens:
            return 1.0
        idf = self._idf(evidence) if evidence else {}
        score = self._coverage(question_tokens, set(tokenize(answer)), idf)
        return max(score, topic_share(question, answer) / 2)

    def check_answer(
        self, answer: str, evidence: Sequence[Chunk], *, question: str = ""
    ) -> tuple[ClaimCheck, ...]:
        """Verify every checkable statement of a candidate answer.

        Each claim is reported without the greeting or closing question that
        shared its sentence, so courtesy neither hides nor dilutes it. A reply
        that only says yes ("Claro, sem problemas!") is a claim in itself.

        "São 3 dias úteis." alone is true of any page that mentions three days,
        so it is checked against what the page about the reply's subject, or about
        the customer's ``question``, says on it.
        """
        if not answer or not answer.strip():
            return ()
        answer = bullet_lists(answer, [chunk.text for chunk in evidence])
        idf = self._idf(evidence)
        checks: list[ClaimCheck] = []
        said: list[tuple[str, Chunk | None]] = []  # statement, and what its sentence is about
        for sentence in split_sentences(answer):
            statements = split_statements(sentence, min_tokens=self.min_content_tokens)
            topic = self._topic(sentence, evidence, idf) if len(statements) > 1 else None
            said += [(statement, topic) for statement in statements]

        questions = _asked(question)
        subjects: list[str] = []  # nearest first
        beside = ""  # the statement just before, if it has a figure of its own
        sources = [read_source(chunk.text) for chunk in evidence]
        pages, facts = self._pages(evidence), self._pages(evidence, parts=False)
        for n, (statement, topic) in enumerate(said, 1):
            text = claim_text(statement)
            claim = _claim_to_check(statement, self.min_content_tokens)
            listed = _LIST_NUMBER_RE.fullmatch(text) and n < len(said)
            check = None
            if self.require_numeric_support and _figure_alone(text) and not listed:
                about = beside if measures(text) else "", subjects, questions
                check = raw = self._check_bare(text, *about, pages, idf, alone=not claim)
                # The number of a part may pass only in "É o item 3." or "São 3 etapas."
                if (not raw or raw.supported) and numbers_to_check(text, sources):
                    strict = self._check_bare(text, *about, facts, idf, alone=not claim)
                    if raw and not strict and not claim:
                        strict = self._check_alone(text, [])
                    if not (strict and strict.supported):
                        # The context counts for relevance, so it has to be the one found above.
                        context = raw.context if raw else ""
                        check = strict and replace(strict, context=context)
                if check and (raw or not claim):
                    checks.append(check)
                    continue
            else:
                found = self._subject(statement, text, idf)
                beside = found if extract_numbers(text) else ""
                if found and not beside:
                    subjects = [found, *subjects][:_MAX_SUBJECTS]
                elif text.endswith(":") and not found:
                    subjects = []  # a section that the pages do not name
            if claim:
                # Passed only when needed, for subclasses that override check_claim.
                extra = {"topic": topic} if topic else {}
                result = self.check_claim(claim, evidence, idf, **extra)
                checks.append(check if check and result.supported else result)
        if checks:
            if self.require_numeric_support and self.match_figures:
                _reject(misplaced_figures(answer, evidence, question), checks)
            return tuple(checks)
        yes = bare_yes(answer)
        if len(tokenize(yes)) < max(1, self.min_content_tokens):
            return ()
        return (self.check_claim(yes, evidence, idf),)
