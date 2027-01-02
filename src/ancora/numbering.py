"""Tells the numbers that count the items of a reply from the facts in it.

Models number their lists in many ways ("1. **Entrega:** ...", "1) ...",
"1️⃣ ...", "1 - ...", "Passo 1: ..."). No source contains those numbers, so the
numeric guard would reject a correct reply because of them.

A number that is taken out is not checked. So it has to open a line or an item and
belong to a series 1, 2, 3..., and it stays when it may be a fact: "3 - 5 dias
úteis" is a range, "2 - camas de solteiro" a quantity, after "tecle:" it is a key,
and "3) Cancelamento" is wrong in a menu that says "9 para Cancelamento".
"""

from __future__ import annotations

import re
from typing import Iterable, Iterator, NamedTuple

from .textutil import EMOJI, measures, normalize, stem, tokenize

__all__ = ["Marker", "bullet_lists", "list_markers", "series"]

_SPACE = r"[^\S\r\n]"  # models also write no-break spaces: "Passo\u202f1:"
_DASH = r"\u2010-\u2015\u2212-"
_GAP = rf"[*_]{{0,3}}{_SPACE}*"  # bold may close before the punctuation: "**1** - Pix"
_STEP = r"(?:pass?o|passaggio|etapa|step)"
_MARKER = rf"""
    (?P<bold>[*_]{{1,3}})?
    (?:
        (?P<keycap>(?:\d\ufe0f?\u20e3){{1,2}} | \U0001f51f)
      | (?P<step>(?:{_STEP}{_SPACE}+\d{{1,2}} | \d{{1,2}}[ºª°]?{_SPACE}+{_STEP})
            (?:{_GAP}[.:){_DASH}] | (?=[*_]{{1,3}}\s | {_GAP}$)))
      | (?P<paren>\(?\d{{1,2}}[*_]{{0,3}}\.?\))
      | (?P<dot>\d{{1,2}}[*_]{{0,3}}\.(?![\dºª°]))
      | (?P<dash>\d{{1,2}}{_GAP}[:{_DASH}](?=[\s*_]))
    )
    (?:[*_]{{1,3}}(?=\s|$))?
    {_SPACE}*
"""
_FLAGS = re.VERBOSE | re.IGNORECASE
_OPENS_LINE_RE = re.compile(
    rf"(?P<before>(?:{_SPACE} | [>\#*\ufe0f\u200d\u2190-\u21ff{_DASH}] | {EMOJI})*?)"
    rf"(?P<marker>{_MARKER})",
    _FLAGS,
)
_OPENS_ITEM_RE = re.compile(rf"(?<={_SPACE})(?P<marker>{_MARKER})", _FLAGS)
_LINE_RE = re.compile(r"[^\r\n]+")
# What "1 - " and "1️⃣ " stand before when they give a range, a price or a quantity.
_FIGURE_RE = re.compile(
    r"[*_~]*(?:\d|[A-Z]{1,3}\$|(?:USD|BRL|EUR|GBP|ARS|MXN|CLP|COP) ?\d|[$€£]|[a-zß-ÿ])"
)
# "..., 2) pague e 3) retire": what stands before an item inside a line.
_ITEM_ENDS_RE = re.compile(r"(?:[.;!?…,]|\b(?:e|ou|y|o|ed|and|or))[\s*_]*$", re.IGNORECASE)
_LIST_OPENS_RE = re.compile(r"[.;!?…:][\s*_]*$")
_TAIL = 8  # enough for these, and keeps them from searching a long line again and again
# The customer has to type what follows: "No telefone, tecle:", "Ramais:".
_TYPED_RE = re.compile(
    r"\b(?:digit(?:e|ar|ando)|tecl(?:e|ar|ando)|apert(?:e|ar|ando)|pression(?:e|ar|ando)|disque"
    r"|pulse|presion[ea]|oprima|marque|press(?:ing)?|dial(?:ing)?)\b"
    r"(?:[^\w]*$|.{0,40}\b(?:op[çc][õãoi]|tecla|d[íi]gito|ramal|option|key|menu"
    r"|n[úu]mero (?:que|correspond|desej)|n[úu]mero\W*$|number\W*$))"
    r"|\b(?:ramal|ramais|teclas|keypad)\b|^\W*extensions?\W*$",
    re.IGNORECASE,
)
# The two together: where split_sentences cuts after the number.
_SENTENCE_OPENS_RE = re.compile(r"(?:^|[.;!?]\s)[\s*•_-]*$")
_CUT_OFF_RE = re.compile(r"[*_]*\d{1,2}\.\s+[A-ZÀ-ÖØ-Þ0-9]")
_LOOK_BACK = 200


class Marker(NamedTuple):
    """Something that looks like the number of an item."""

    start: int
    end: int
    line: bool  # whether it opens a line
    style: str
    number: int
    first: bool  # whether it may open a list
    later: bool  # whether it may continue one
    typed: bool  # whether the customer has to type it
    cut_off: bool  # "1. Pix", whose number becomes a sentence of its own, never checked
    bullet: str  # what the item starts with instead
    bold: str  # "**1. Pix** ..." keeps its bold


def bullet_lists(text: str, sources: Iterable[str] = ()) -> str:
    """Take out the list numbers that are not facts, and make every item a bullet.

    The numbers that may be facts stay after the bullet, all in the same style
    ("- 3: Cancelamento"), so that the numeric guard sees them. ``sources`` are the
    texts that the reply is checked against.
    """
    lists = [items for items in series(list_markers(text)) if len(items) > 1]
    if not lists:
        return text

    markers = sorted(marker for items in lists for marker in items)
    ends = [marker.start for marker in markers[1:]] + [len(text)]
    contents = {marker: text[marker.end : end] for marker, end in zip(markers, ends)}
    beside = _numbers_beside_words(sources)
    facts: set[Marker] = set()
    for items in lists:
        given = [_numbers_given(contents[marker], beside) for marker in items]
        for marker, numbers in zip(items, given):
            # A menu numbers everything in the list, unlike "crianças até 12 anos".
            other = all(given) and marker.number not in numbers
            if items[0].typed or (other and not marker.cut_off):
                facts.add(marker)

    pieces = [text[: markers[0].start]]
    for marker, content in contents.items():
        if marker in facts:
            pieces += [marker.bullet, f"{marker.number}: ", marker.bold, content.lstrip()]
        else:
            pieces += [marker.bullet, marker.bold, content]
    return "".join(pieces)


def series(markers: Iterable[Marker], *, from_one: bool = True) -> list[list[Marker]]:
    """Put together the markers that count one by one in the same style.

    With ``from_one=False``, a list may start at any number, as in a part of a text.
    """
    lists: list[list[Marker]] = []
    last: dict[tuple[str, int], list[list[Marker]]] = {}  # the open lists, by last item
    for marker in markers:
        previous = last.get((marker.style, marker.number - 1))
        if previous and marker.later:
            items = previous.pop()
            items.append(marker)
        elif marker.first and (marker.number == 1 or not from_one):
            items = [marker]
            lists.append(items)
        else:
            continue
        last.setdefault((marker.style, marker.number), []).append(items)
    return lists


def list_markers(text: str) -> Iterator[Marker]:
    """Find what looks like the number of an item, in the order of the text."""
    line_before = ""
    for line in _LINE_RE.finditer(text):
        start, end = line.span()
        position = start
        match = _OPENS_LINE_RE.match(text, start, end)
        if match:
            # Without a "-" the line would be joined to one that ends in "etc."
            bullet = "" if match["before"].strip() else "- "
            if not _may_be_figure(match):
                typed = bool(_TYPED_RE.search(line_before))
                yield _marker(match, match["before"], True, True, True, typed, bullet)
            position = match.end()
        for match in _OPENS_ITEM_RE.finditer(text, position, end):
            if match["dash"] or _may_be_figure(match):
                continue
            before = text[max(start, match.start() - _LOOK_BACK) : match.start()]
            opens = bool(_LIST_OPENS_RE.search(before[-_TAIL:]))
            if match["paren"] and not match["paren"].startswith("("):  # "Temos 1) Pix 2) boleto"
                first = later = before.rfind("(") <= before.rfind(")")  # not "(no máximo 3)"
            else:
                # Not "Mínimo: 1. Máximo: 2." nor "em até 3️⃣ vezes".
                first, later = opens, bool(_ITEM_ENDS_RE.search(before[-_TAIL:]))
            typed = bool(_TYPED_RE.search(before))
            # The first item may complete what comes before it: "Temos 1) Pix".
            bullet = "\n- " if opens or _number(match) > 1 else ""
            yield _marker(match, before, False, first, later, typed, bullet)
        if line.group().strip():
            line_before = line.group()[-_LOOK_BACK:]


def _marker(
    match: re.Match[str],
    before: str,
    line: bool,
    first: bool,
    later: bool,
    typed: bool,
    bullet: str,
) -> Marker:
    marker, bold = match["marker"], match["bold"] or ""
    closed = any(ch in "*_" for ch in marker[len(bold) :])
    return Marker(
        start=match.start("marker"),
        end=match.end("marker"),
        line=line,
        style=next(name for name in ("keycap", "step", "paren", "dot", "dash") if match[name]),
        number=_number(match),
        first=first,
        later=later,
        typed=typed,
        cut_off=bool(
            _CUT_OFF_RE.match(match.string, match.start("marker"))
            and _SENTENCE_OPENS_RE.search(before[-_TAIL:])
        ),
        bullet=bullet,
        bold="" if closed else bold,
    )


def _number(match: re.Match[str]) -> int:
    digits = "".join(ch for ch in match["marker"] if ch.isdigit())
    return int(digits) if digits else 10  # 🔟


def _may_be_figure(match: re.Match[str]) -> bool:
    """Whether the number may be a quantity: "1 - 5 dias", "1 - R$ 50", "2️⃣ camas"."""
    return bool((match["dash"] or match["keycap"]) and _FIGURE_RE.match(match.string, match.end()))


# -- the numbers that a source gives to things ---------------------------

_PART_RE = re.compile(r"^([^\w\r\n]*)(\d{1,2})[*_]*[.)](?!\w)", re.MULTILINE)
_SENTENCE_RE = re.compile(r"[\r\n]+|[.;!?](?=\s|$)")
_ORDINAL_RE = re.compile(r"(\d)(?:[ºª°]|(?:st|nd|rd|th)\b)")
_WORD_RE = re.compile(r"[0-9a-z]+(?:[.,:/-][0-9]+)*")
_NEXT_WORD_RE = re.compile(r"\W*(\w+)")
_COUNTED_RE = re.compile(r"[ *_]+(\w{3,}s)\b")
_PRICED_RE = re.compile(r"[$€£] ?$")
# "10%", "8 GB", "3 a 5 dias", "(11) 9 8888-7777"
_NOT_ALONE_RE = re.compile(
    r" ?(?:%|(?:[kmgt]b|[kmc]?m|[km]?g|m?l)\b|(?:-|a|as|ate|to) ?\d)|\)? ?(?:9 ?)?\d{3}"
)
# "às 9", "dia 9", "artigo 9"
_NOT_A_NAME = {
    stem(word)
    for word in "as at das from to dia day passo etapa paso passaggio step artigo articulo article"
    " clausula clause secao seccion section capitulo capitolo chapter modulo module release".split()
}
_BEFORE, _AFTER = 8, 4  # words: "9 para falar com o setor de vendas", "vendas, tecle 9"


class _Word(NamedTuple):
    text: str  # stemmed
    number: int | None  # if it may be the number of something, unlike "R$ 9" and "9 dias"
    counts: bool  # "9 quartos"


def _words(sentence: str) -> list[_Word]:
    folded = normalize(_ORDINAL_RE.sub(r"\1 ", sentence))
    words: list[_Word] = []
    for match in _WORD_RE.finditer(folded):
        text, start, end = match.group(), *match.span()
        number = None
        if text.isdigit() and len(text) < 3 and not (words and words[-1].text in _NOT_A_NAME):
            following = _NEXT_WORD_RE.match(folded, end)
            if not (
                _PRICED_RE.search(folded[max(0, start - 2) : start])
                or _NOT_ALONE_RE.match(folded, end)
                or (following and measures(following[1]))
            ):
                number = int(text)
        words.append(_Word(stem(text), number, bool(_COUNTED_RE.match(folded, end))))
    return words


def _numbers_beside_words(sources: Iterable[str]) -> dict[str, set[int]]:
    """The closest numbers to every word of the sources, before and after it."""
    beside: dict[str, set[int]] = {}
    for source in sources:
        for sentence in _SENTENCE_RE.split(_without_part_numbers(source)):
            words = _words(sentence)
            number, last = None, 0  # the number before, and how far it reaches
            for place, word in enumerate(words):
                if number is not None and place <= last:
                    beside.setdefault(word.text, set()).add(number)
                if word.text[0].isdigit():
                    number, last = word.number, place + (_AFTER - 1 if word.counts else _BEFORE)
                    if number is None or word.counts:
                        continue
                    for earlier in reversed(words[max(0, place - _AFTER) : place]):
                        beside.setdefault(earlier.text, set()).add(number)
                        if earlier.text[0].isdigit():
                            break
    return beside


def _without_part_numbers(source: str) -> str:
    """Take out the numbers that only count the parts of a text: "4. Entrega", "5. Trocas".

    A chunk may come without the first parts. A menu is known by its gaps: 1, 2, 9.
    """
    seen: set[int] = set()
    for match in _PART_RE.finditer(source):
        number = int(match[2])
        if seen and number != 1 and number - 1 not in seen:
            return _PART_RE.sub(r"\1\2:", source)  # no full stop, which ends a sentence
        seen.add(number)
    return _PART_RE.sub(r"\1", source)


def _numbers_given(item: str, beside: dict[str, set[int]]) -> set[int]:
    """The numbers that the sources give to the thing that an item is about."""
    title = (item.strip().splitlines() or [""])[0][:_LOOK_BACK]
    given = set().union(*(beside.get(word, ()) for word in tokenize(title)[:2]))
    return given - {word.number for word in _words(title)}
