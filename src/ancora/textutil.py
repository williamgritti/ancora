"""Tokenisation, normalisation and number extraction.

Deliberately dependency-free and deterministic: the same input always
produces the same tokens, which is what makes the grounding gate testable
without a model in the loop.

Handles Portuguese, Spanish, Italian and English out of the box, which
covers the accented-Latin cases where naive ``str.split()`` silently
breaks retrieval.
"""

from __future__ import annotations

import re
import unicodedata
from decimal import Decimal, InvalidOperation

__all__ = [
    "normalize",
    "tokenize",
    "split_sentences",
    "split_statements",
    "subject_words",
    "condition_words",
    "plain_words",
    "measures",
    "extract_numbers",
    "canonical_number",
    "stem",
    "STOPWORDS",
]

# Multilingual stopword set. Kept small on purpose: over-aggressive stopword
# removal destroys short factual claims like "o prazo e 5 dias".
STOPWORDS: frozenset[str] = frozenset(
    """
    a an and are as at be by for from has have he her his in is it its of on
    or that the their they this to was were will with you your we our i not
    o os as um uma uns umas de do da dos das em no na nos nas por para com
    que e ou se ao aos que qual quais como quando onde ser estar tem ter foi
    era sao sua seu suas seus mais mas ja nao sim pelo pela pelos pelas
    el la los las un una unos unas del al es son por con para
    il lo gli le dei delle degli nel nella con per che sono e' della
    """.split()
)

_WORD_RE = re.compile(r"[0-9a-z]+(?:[.,][0-9]+)*", re.IGNORECASE)

# Sentence boundaries: a terminator followed by whitespace and a capital or
# digit. Guards against splitting on decimals ("R$ 1.500,00") and on common
# abbreviations.
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?;])\s+(?=[A-ZÀ-ÖØ-Þ0-9])")

_ABBREVIATIONS = {
    "art", "arts", "inc", "ltda", "sr", "sra", "dr", "dra", "prof", "n",
    "no", "num", "pag", "fl", "fls", "cf", "ex", "etc", "vs", "p", "pp",
}

# Numbers with optional thousands separators, decimals, percent or currency.
# Matches: 1.500,00  1,500.00  R$ 250  30%  5  0.75  12h
NUMBER_RE = re.compile(
    r"""
    (?<![^\W_])                       # not mid-word
    (?:R\$\s*|US\$\s*|\$\s*|€\s*)?  # optional currency prefix
    (\d{1,3}(?:[.\s]\d{3})+(?:,\d+)?   # 1.500.000,25  (pt-BR / it)
     |\d{1,3}(?:,\d{3})+(?:\.\d+)?     # 1,500,000.25  (en)
     |\d+(?:[.,]\d+)?)                 # 5  0.75  3,5
    \s*(%|por\s*cento|percent)?
    """,
    re.VERBOSE | re.IGNORECASE,
)


def normalize(text: str) -> str:
    """Lowercase, strip accents, collapse whitespace.

    Accent folding means "prazo" and "práZo" collide, which is what we want
    for matching, while the original text is always preserved elsewhere for
    display and citation offsets.
    """
    if not text:
        return ""
    decomposed = unicodedata.normalize("NFKD", text)
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", stripped.lower()).strip()


# Suffix rules for light stemming, longest first. The goal is *consistency*
# between query and document, not linguistic correctness: as long as both
# sides collapse the same way, retrieval matches. Deliberately small, because
# over-stemming destroys precision faster than under-stemming costs recall.
_SUFFIX_RULES: tuple[tuple[str, int], ...] = (
    ("amento", 6), ("imento", 6),   # pt/it nominalisations
    ("acoes", 5), ("aveis", 5),
    ("ando", 5), ("endo", 5), ("indo", 5),   # pt gerunds
    ("ing", 5), ("ed", 5),                    # en
    ("oes", 4), ("aes", 4), ("eis", 4),
    ("ar", 5), ("er", 5), ("ir", 5),          # pt/es infinitives
    ("am", 5), ("em", 5),                     # pt 3rd person plural
    ("es", 4), ("as", 4), ("os", 4),
    ("s", 4),                                  # generic plural
)

_MIN_STEM = 3


def stem(token: str) -> str:
    """Strip one common inflectional suffix, guarding a minimum stem length.

    Tokens containing digits are returned untouched: stemming a price would
    corrupt the numeric guard.
    """
    if not token or any(ch.isdigit() for ch in token):
        return token
    for suffix, min_len in _SUFFIX_RULES:
        if len(token) >= min_len and token.endswith(suffix):
            candidate = token[: -len(suffix)]
            if len(candidate) >= _MIN_STEM:
                return candidate
    return token


def tokenize(text: str, *, drop_stopwords: bool = True, stemming: bool = True) -> list[str]:
    """Split into normalised word tokens.

    Numbers keep their internal separators so ``1.500,00`` survives as one
    token rather than shattering into ``1``/``500``/``00``, and are never
    stemmed.

    Light stemming is on by default so that "sabado"/"sabados" and
    "entrega"/"entregas"/"entregam" match, which is the difference between
    finding the right chunk and silently returning nothing.
    """
    tokens = _WORD_RE.findall(normalize(text))
    if drop_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    if stemming:
        tokens = [stem(t) for t in tokens]
    return tokens


def _looks_like_abbreviation(fragment: str) -> bool:
    tail = fragment.rstrip()
    if not tail.endswith("."):
        return False
    last = re.split(r"[\s(]", tail[:-1])[-1]
    return normalize(last) in _ABBREVIATIONS


def split_sentences(text: str) -> list[str]:
    """Split text into sentences, keeping abbreviations and decimals intact."""
    if not text or not text.strip():
        return []

    raw = _SENT_SPLIT_RE.split(text.strip())
    merged: list[str] = []
    for part in raw:
        part = part.strip()
        if not part:
            continue
        if merged and _looks_like_abbreviation(merged[-1]):
            merged[-1] = f"{merged[-1]} {part}"
        else:
            merged.append(part)

    # Newline-separated lines (bullet lists) are their own sentences even
    # without terminal punctuation.
    out: list[str] = []
    for sentence in merged:
        for line in sentence.split("\n"):
            line = line.strip(" \t-•*")
            if line:
                out.append(line)
    return out


# Chat replies end a statement with an emoji as readily as with a full stop.
# Arrows are left out: "Prazo → 5 dias" is a label and its value.
EMOJI = r"[•|\u203c\u2049\u2139\u2300-\u27bf\u2b00-\u2bff\U0001f000-\U0001faff]"
_SMILEY = r"[:;=]['’]?-?[)(DP](?!\w)"
_EMOJI_RE = re.compile(f"{EMOJI}|{_SMILEY}")
# Everything that can stand between two statements, quotes and bold included.
# The other branches are "grátis!O prazo" and "grátis.O prazo".
_GAP_RE = re.compile(
    rf"(?:{EMOJI}|{_SMILEY}|[\s\ufe0f\u200d*_~\"'“”‘’«»()\[\]¡¿·–—-])+"
    r"|(?<=[!…])(?=[^\W\d_])|(?<=\?)(?=[A-ZÀ-ÖØ-Þ])|(?<=[a-zß-ÿ][.;])(?=[A-ZÀ-ÖØ-Þ])"
)

# Only consulted before a lowercase letter, where a full stop is less telling.
_SHORT_FORMS = _ABBREVIATIONS | {
    "adv", "ap", "approx", "apto", "aprox", "av", "cel", "cia", "co", "cod", "corp", "doc",
    "docs", "dom", "end", "eng", "est", "excl", "h", "hr", "hrs", "inc", "incl", "max", "min",
    "mr", "mrs", "ms", "obs", "qua", "qui", "ref", "res", "sab", "seg", "sex", "st", "tel",
    "ter", "vol",
}

# Words found beside a figure whatever it is about: units, qualifiers, and the
# verbs and nouns of "seu pedido chega em até" and "you get it within".
_GENERIC = frozenset(
    tokenize(
        "dia dias útil úteis corridos hora horas h hs min minuto minutos semana semanas mês"
        " meses ano anos real reais vez vezes x R$ US$ vista apenas somente só até cerca média"
        " médio normalmente geralmente aproximadamente acima abaixo tudo total você vc vocês"
        " te lhe casa pedido pedidos produto produtos compra compras item itens encomenda"
        " recebe receber receberá chega chegam chegar chegará leva levam levar demora demoram"
        " demorar dura custa custam sai saem sair fica ficam ficar cai vale pode podem entregue"
        " day days hour hours minute minutes week weeks month months year years"
        " only just up per about around over under usually typically normally get gets it it's"
        " takes take arrive arrives expect can may costs cost lasts order orders item items product"
        " products purchase dollars total within door"
    )
)
# After a full stop these do not name a subject either: "O valor é R$ 15.",
# "Ela custa R$ 15.", "The price is $15."
_NAMELESS = _GENERIC | frozenset(
    tokenize(
        "ele ela eles elas isso esse essa este esta prazo tempo período previsão estimativa"
        " valor preço custo taxa menos torno quase exatamente costuma costumam estimamos pronto"
        " they them this that these those time wait price fee roughly approximately exactly"
        " more than should will ll means receive dólar dólares euro euros pounds"
    )
)
# "5 business days", but not "the Business plan".
_WORKING_RE = re.compile(r"\b(?:business|working)(?= (?:days?|hours?)\b)")
_UNITS = {
    token: unit
    for unit, words in {
        "minute": "minuto minutos minute minutes min",
        "hour": "hora horas hour hours h hs",
        "day": "dia dias diária diárias day days daily",
        "week": "semana semanas semanal semanais week weeks weekly",
        "month": "mês meses mensal mensais mensalidade mensalidades month months monthly mo",
        "year": "ano anos anual anuais anuidade anuidades year years yearly annual annually",
        "working": "útil úteis business working",
        "calendar": "corrido corridos calendar",
    }.items()
    for token in tokenize(words)
}
_MEASURE_RES = {
    "real": re.compile(r"r\$|\breais\b"),
    "dollar": re.compile(r"(?<!r)\$|\b(?:dollars?|dolar(?:es)?)\b"),
    "euro": re.compile(r"€|\beuros?\b"),
    "pound": re.compile(r"£|\bpounds?\b"),
    "percentage": re.compile(r"%|\bpor cento\b|\bpercent\b"),
    "hour": re.compile(r"\d ?(?:h(?:\d\d)?|am|pm)\b|\d:\d\d"),
}
# "no máximo", "após a confirmação do pagamento": they qualify the figure too.
_ASIDE_RE = re.compile(
    r"\b(?:(?:no|ao) (?:minimo|maximo|todo|total)|at (?:least|most)|in total"
    r"|(?:apos|depois|a partir|a contar|contad[oa]s?|after|from|once|starting)\b"
    r"(?P<condition>[^,.;:!?]*))"
)
# Lowercase openings that carry on the phrase before an emoji: "A clínica abre
# 🏥 de segunda a sexta", "Our team 👩‍💻 is open".
_CARRIES_ON_RE = re.compile(r"(?:d[aeo]s?|com|é|são|is|are|was|were|of|with|from)\s")
_MAX_CARRIED_WORDS = 3


def split_statements(sentence: str, *, min_tokens: int = 2) -> list[str]:
    """Split one sentence of a chat reply into the statements it makes.

    :func:`split_sentences` needs a full stop, a space and a capital. Replies
    often have an emoji, closing bold or a lowercase letter there instead, and
    a true statement then vouches for the false one it is read with.

    A fragment that does not say what it is about ("São apenas 3 dias úteis")
    stays with its neighbour, because any page that mentions three days would
    vouch for it. Every statement is a slice of the sentence.
    """
    spans: list[tuple[int, int]] = []
    start = begin = words = subjects = 0  # of the statement being read
    has_figure = False
    for gap in [*_GAP_RE.finditer(sentence), None]:
        if gap and not _ends_statement(sentence, gap):
            continue
        end = gap.start() if gap else len(sentence)
        fragment = sentence[begin:end]
        begin = gap.end() if gap else end
        words += len(tokenize(fragment))
        subjects += len(subject_words(fragment, generic=_GENERIC))
        has_figure = has_figure or bool(extract_numbers(fragment))
        if gap and not has_figure and _carries_on(sentence, gap, words):
            continue
        if subjects if has_figure else words >= min_tokens:
            spans.append((start, end))
        elif spans:
            spans[-1] = (spans[-1][0], end)
        elif gap:
            continue  # nothing to join yet
        else:
            spans.append((start, end))
        start, words, subjects, has_figure = begin, 0, 0, False
    return [sentence[start:end] for start, end in spans]


def _ends_statement(sentence: str, gap: re.Match[str]) -> bool:
    start, end = gap.span()
    if start == 0 or end == len(sentence):
        return False
    before = sentence[start - 1]
    if _EMOJI_RE.search(gap.group()):
        return before not in ":,"
    if before not in ".!?;…":
        return False
    if before != ".":
        return True
    word = re.split(r"[\s(]", normalize(sentence[max(0, start - 40) : start]).rstrip("."))[-1]
    if any(ch.isdigit() for ch in word):
        return True
    return len(word) > 1 and "." not in word and word not in _SHORT_FORMS


def _carries_on(sentence: str, gap: re.Match[str], words: int) -> bool:
    return (
        words <= _MAX_CARRIED_WORDS
        and sentence[gap.start() - 1] not in ".!?;…"
        and _CARRIES_ON_RE.match(sentence, gap.end()) is not None
    )


def subject_words(text: str, *, generic: frozenset[str] = _NAMELESS) -> list[str]:
    """The words that could tell what a figure in the text is about.

    Empty for "it takes 3 days" and "o valor é R$ 15", which leave that to the
    sentence before.
    """
    text = _WORKING_RE.sub(" ", _ASIDE_RE.sub(_open_aside, normalize(text)))
    words = tokenize(text)
    return [w for w in words if w not in generic and not _has_digit(w)]


def plain_words(text: str, *, names: frozenset[str] = frozenset()) -> list[str]:
    """The words that name something, those of a condition and of an aside included.

    Not stemmed. ``names`` are words that count here although they are generic elsewhere.
    """
    text = _WORKING_RE.sub(" ", normalize(text))
    return [
        word
        for word in _WORD_RE.findall(text)
        if word in names
        or not (word in STOPWORDS or stem(word) in _NAMELESS or _has_digit(word))
    ]


def condition_words(text: str) -> list[str]:
    """What a figure is said to depend on: "a confirmação do pagamento" in
    "são 5 dias após a confirmação do pagamento"."""
    text = _WORKING_RE.sub(" ", normalize(text))
    found = (aside["condition"] or "" for aside in _ASIDE_RE.finditer(text))
    return [w for w in tokenize(" ".join(found)) if w not in _NAMELESS and not _has_digit(w)]


def _open_aside(aside: re.Match[str]) -> str:
    """Keep "o plano é cancelado" in "Após 10 dias sem pagar o plano é cancelado"."""
    return f" {aside['condition']} " if _has_digit(aside.group()) else " "


def _has_digit(text: str) -> bool:
    return any(ch.isdigit() for ch in text)


def measures(text: str) -> set[str]:
    """What the figures in a text measure: money, a percentage, hours, days..."""
    folded = normalize(text)
    found = {_UNITS[w] for w in tokenize(folded) if w in _UNITS}
    return found | {name for name, pattern in _MEASURE_RES.items() if pattern.search(folded)}


def canonical_number(raw: str) -> str | None:
    """Reduce a number token to a comparable canonical form.

    ``R$ 1.500,00``, ``1500``, ``1,500.00`` and ``1500.0`` all collapse to
    ``1500``. Returns ``None`` when the token cannot be parsed as a number.

    The heuristic for separators: if both ``.`` and ``,`` appear, the *last*
    one is the decimal separator. If only one appears, it is a decimal
    separator when it is followed by exactly one or two digits and the
    integer part is short, otherwise a thousands separator.
    """
    if raw is None:
        return None
    text = re.sub(r"[^\d.,]", "", str(raw)).strip()
    if not text or not any(ch.isdigit() for ch in text):
        return None

    has_dot, has_comma = "." in text, "," in text
    if has_dot and has_comma:
        decimal_sep = "." if text.rfind(".") > text.rfind(",") else ","
        thousands_sep = "," if decimal_sep == "." else "."
        text = text.replace(thousands_sep, "").replace(decimal_sep, ".")
    elif has_comma:
        head, _, tail = text.rpartition(",")
        text = f"{head.replace(',', '')}.{tail}" if len(tail) in (1, 2) else text.replace(",", "")
    elif has_dot:
        head, _, tail = text.rpartition(".")
        # "1.500" is one thousand five hundred; "1.5" is one point five.
        text = text.replace(".", "") if len(tail) == 3 and head else f"{head}.{tail}"

    try:
        value = Decimal(text)
    except (InvalidOperation, ValueError):
        return None

    normalized = value.normalize()
    # Avoid scientific notation for large round numbers (1E+3 -> 1000).
    as_str = format(normalized, "f")
    return as_str.rstrip("0").rstrip(".") if "." in as_str else as_str


def extract_numbers(text: str) -> list[str]:
    """Return canonical forms of every number in ``text``, order preserved.

    Percentages are suffixed with ``%`` so that "30" and "30%" are not
    treated as the same claim.
    """
    found: list[str] = []
    for match in NUMBER_RE.finditer(text or ""):
        canonical = canonical_number(match.group(1))
        if canonical is None:
            continue
        if match.group(2):
            canonical += "%"
        found.append(canonical)
    return found
