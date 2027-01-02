"""Tells the numbers that count the parts of a document from the facts in it.

Terms, contracts and FAQs number their parts: "3. A entrega leva 5 dias úteis",
"Art. 3º", "Passo 3:". That 3 says nothing about delivery, and a guard that takes it
for a fact lets "3 dias úteis" pass.

The number of a part still counts for a reply that cites the part ("conforme a
cláusula 3", "tecle 3") or says how many there are ("são 3 etapas").
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Iterable, NamedTuple, Sequence

from .numbering import Marker, list_markers, series
from .textutil import (
    NUMBER_RE,
    STOPWORDS,
    canonical_number,
    extract_numbers,
    measures,
    normalize,
    stem,
    subject_words,
    tokenize,
)

__all__ = ["Source", "read_source", "numbers_to_check"]

_SPACE = r"[^\S\r\n]"
# The words that come with the number of a part, wherever they are: "ver cláusula 3".
_PART = (
    r"(?:sub)?(?:art(?:igos?|[íi]culos?|icol[oi]|icles?|s)?\.?|cl[áa]usulas?|clausol[ae]|clauses?"
    r"|se[çc](?:[ãa]o|[õo]es)|secci[óo]n(?:es)?|sections?|sezion[ei]|cap[íi]tulos?|capitol[oi]"
    r"|chapters?|cap\.|chap?\.|sec\.|se[çc]\.|par[áa]grafos?|p[áa]rrafos?|paragraphs?|incisos?"
    r"|[íi]te(?:m|ns|ms)|numeral(?:es)?|partes?|parts?|t[íi]tulos?|anexos?|annex(?:es)?|allegat[oi]"
    r"|ap[êe]ndices?|append(?:ix|ices)|exhibits?|tabelas?|tablas?|tables?|figuras?|figures?"
    r"|p[áa]g(?:inas?|ine)?\.?|pgs?\.|pages?|folhas?|fls?\.|hojas?|sheets?|pass?os?|passaggi[o]?|etapas?|steps?|§{1,2}"
    r"|t[óo]picos?|topics?|perguntas?|preguntas?|questions?|domand[ae]|regras?|reglas?|regol[ae]"
    r"|rules?|dicas?|tips?|fases?|phases?|m[óo]dul[oi]s?|modules?|apartados?)"
)
_NUMBER = r"(?!24/7\b)(?P<number>\d{1,3}(?:\.\d{1,3})*)(?!\d|[.,]\d)"
_PART_NUMBER_RE = re.compile(_NUMBER)
_PART_RE = re.compile(
    rf"(?<!\w)(?P<word>{_PART}){_SPACE}*(?:n(?:[ºo°]\.?|\.[ºo°]?){_SPACE}*|[#(])?{_NUMBER}",
    re.IGNORECASE,
)
_NTH_PART_RE = re.compile(
    rf"(?<![\w.,])(?P<number>\d{{1,3}})(?:[ºª°]|st|nd|rd|th){_SPACE}+(?P<word>{_PART})(?!\w)",
    re.IGNORECASE,
)
# What separates the number of a part from its title, unlike "3 - 5 kg" and "3-day".
_MARK = rf"[*_]*{_SPACE}*[|)•:‐-―−-](?!\w|{_SPACE}*\d)"
# "Regra 3: ...", one of several lines that open like this.
_NAMED_RE = re.compile(
    rf"^[^\w\r\n]*(?P<word>[^\W\d_]{{3,}}){_SPACE}+(?:n[ºo°]\.?{_SPACE}*)?(?P<number>\d{{1,2}})"
    rf"[ºª°]?(?:\.(?!\w)|{_MARK}|[*_]*{_SPACE}*$)",
    re.MULTILINE,
)
# "3.1 Prazo", "3 PRAZOS", "3 | Prazos", "3º) Prazos", "3️⃣ prazos"
_HEADING_RE = re.compile(
    rf"^(?P<before>[^\w\r\n$€£]*)(?:[nN][ºo°]\.?{_SPACE}*)?"
    rf"(?P<number>\d{{1,2}}(?:\.\d{{1,2}})*)(?!\d|[.,]\d)"
    rf"(?:(?P<mark>\ufe0f?\u20e3|[ºª°]?{_MARK})|(?P<alone>[*_]*{_SPACE}*$))?",
    re.MULTILINE,
)
_TITLE_RE = re.compile(rf"[*_]*{_SPACE}+[*_]*(?P<title>[A-ZÀ-ÖØ-Þ][^\r\n]*)")
_PRICE_RE = re.compile(rf"{_SPACE}*[*_]*[A-Z]{{0,3}}[$€£]")
_MONTH_RE = re.compile(rf"(?:{_SPACE}+(?:de|di|of))?{_SPACE}+([^\W\d_]+)", re.IGNORECASE)
_MONTHS = frozenset(
    "janeiro fevereiro marco abril maio junho julho agosto setembro outubro novembro dezembro"
    " enero febrero marzo mayo junio julio septiembre octubre noviembre diciembre"
    " january february march april may june july august september october november december"
    " jan fev mar abr mai jun jul ago set out nov dez ene feb apr aug sep sept oct dec dic".split()
)
# "Setembro", "## Setembro de 2027": the numbers below are its days.
_MONTH_TITLE_RE = re.compile(
    rf"[\W_]*(?:{'|'.join(sorted(_MONTHS))})(?:\W+(?:(?:de|di|of)\W+)?\d{{4}})?[\W_]*"
)
_COUNTABLE = frozenset(("parcelas", "vezes", "unidades"))  # "12 PARCELAS SEM JUROS"
_TABLE_RE = re.compile(r"^[ :-]*---[ :-]*\|", re.MULTILINE)  # has its "|" between the cells only
_TEXT_BELOW_RE = re.compile(r"\s*[^\s\d]")  # unlike "3 QUARTOS" above "2 VAGAS"
_LINE_RE = re.compile(r"[^\r\n]+")
_SENTENCE_RE = re.compile(r"[.!?]\s+")
# "Leve 3: R$ 70,00", unlike "Zona 3: R$ 30,00"
_BUY = frozenset("leve pegue compre pague lleve lleva compra paga buy get take pay".split())
_POINT_RE = re.compile(r"[.,:;!?]")
_AND_RE = re.compile(
    r"[ºª°]?\s*(?:,(?:\s*(?:e|y|ou|and|or)\b)?|[-–/&]"
    r"|\b(?:e|y|ed|ou|o|or|and|a|à|ao|al|to|through|até|hasta|de|of)\b)\s*",
    re.IGNORECASE,
)
_OF_RE = re.compile(r"[ºª°]? ?(?:/|\b(?:de|di|of)\b) ?", re.IGNORECASE)  # "Passo 1 de 3"
_LEVEL_RE = re.compile(r"\.\d")
_ESCAPE_RE = re.compile(r"(?<=\d)\\(?=[.)]\s)")  # Markdown: "## 3\\. Prazos"
# Nothing else on the line: "- 3 -", "3 de 10", "Página | 3", "3 | P a g e"
_FOOTER_RE = re.compile(
    rf"^{_SPACE}*(?:[‐-―−-]{_SPACE}*(?P<a>\d{{1,3}}){_SPACE}*[‐-―−-]"
    rf"|(?P<b>\d{{1,3}}){_SPACE}(?:de|di|of){_SPACE}(?P<c>\d{{1,3}})"
    rf"|(?:p[áa]gina|page){_SPACE}*[:|]{_SPACE}*(?P<d>\d{{1,3}})"
    rf"|(?P<e>\d{{1,3}}){_SPACE}*\|{_SPACE}*p ?[áa] ?g ?(?:i ?n ?a|e)){_SPACE}*$",
    re.IGNORECASE | re.MULTILINE,
)
_PHONE_RE = re.compile(r"\(\d\d\) ?(?:9 ?)?\d{4}")  # "(11) 4002-8922"
# "O limite de parcelas é\n3. Acima disso, ..."
_LINE_GOES_ON_RE = re.compile(rf"([^\W\d_]+|[$€£]){_SPACE}*\r?\n{_SPACE}*$")
_SHORT = 8  # words on the line of a menu, unlike that of a section
_LOOK_BACK = 200
_MONTH_LOOK_BACK = 1000  # a month may have many days
_DAY_LINE_RE = re.compile(r"[\W_]*\d")
# What the customer types, unlike "escolha 3 sabores".
_TYPED = frozenset(
    stem(word)
    for word in "tecle digite aperte pressione disque marque escolha selecione envie mande responda"
    " pulse presione oprima elija seleccione escriba"
    " press dial key type enter choose select send reply text tap".split()
)
# What a list may give numbers to, unless the source gives them too ("sala 7").
_CALLED = _TYPED | {
    stem(word)
    for word in "opcao opcoes opcion option options tecla teclas ramal ramais extension"
    " linha linea line sala room andar floor versao version codigo code"
    " numero number no".split()  # "nº 3", "fica no 3"
}
_COUNTED = frozenset(
    stem(word)
    for word in "passos etapas pasos passaggi steps itens items coisas things regras reglas rules"
    " perguntas preguntas questions topicos topics clausulas clauses artigos articles secoes"
    " sections".split()
)
# What a reply may call any part: "conforme o ponto 3".
_CITED = frozenset(map(stem, "ponto pontos punto puntos point points questao questoes".split()))
# What a list with one item per line may be of, unlike the sections of a text.
_LISTED = frozenset(
    stem(word)
    for word in "pontos puntos points opcoes opciones options requisitos requirements formas"
    " maneiras ways methods tipos types documentos documents motivos reasons vantagens"
    " beneficios benefits servicos servicios services".split()
)
_PEOPLE = frozenset(map(stem, "pessoas people personas persone lugares seats".split()))
_WORD_BEFORE_RE = re.compile(
    r"([^\W\d_]+)[ºo°]?\.?[\s*_\"“'`(#]*(?:\b(?:o|a|the|el|la)\s+)?$",
    re.IGNORECASE,
)
# "A 9 é para ...", "..., e a 9 ..."
_THE_RE = re.compile(
    r"(?:^|[^\w\s]|\b(?:e|and|y))\s*(?:o|a|the|el|la)\s+$", re.IGNORECASE
)
_IS_RE = re.compile(r"(?:\b(?:é|is|es)|[:=])\s*(?:\b(?:o|a|the|el|la)\s+)?$", re.IGNORECASE)
# "O número máximo de convidados é 3"
_HOW_MANY_RE = re.compile(
    r"\b(?:m[áa]xim[oa]|m[íi]nim[oa]|maximum|minimum|l[íi]mite?|total|quantidade|cantidad"
    r"|n[úu]mero de|number of)\b",
    re.IGNORECASE,
)
_FOR_RE = re.compile(r"\s+(?:para|for|to)\b", re.IGNORECASE)  # "9 para Cancelamento"
_NTH_RE = re.compile(r"[ºª°]|(?:st|nd|rd|th)\b")
# "3x", "3h", "3-day", "3 %", "3:30", "3 GB", but not "3º" and "3rd"
_UNIT_RE = re.compile(
    rf"(?!{_NTH_RE.pattern})-?[^\W\d_]|\s*[%$€£]|:\d\d|\s(?:[kmgt]b|[ckm]?m|[km]?g|m?l)\b",
    re.IGNORECASE,
)
_IN_WORDS_RE = re.compile(r"\s*\([^()\d]*\)")  # "3 (três) dias"
_WORDS_AFTER_RE = re.compile(rf"(?:(?:{_SPACE}|[*_])+[^\W\d_]+){{1,3}}")
# The words that may end a line in the middle of a sentence.
_JOINS = STOPWORDS - {"nao", "sim", "not", "mais", "mas", "ja"} | {
    *("ate", "until", "dia", "day", "minimo", "maximo", "minima", "maxima", "minimum", "maximum"),
    *("$", "€", "£"),
}


class Source(NamedTuple):
    """A text that replies are checked against."""

    text: str  # without the numbers of its parts
    facts: frozenset[str]  # the numbers left in it
    parts: frozenset[str]  # the numbers of its parts
    called: frozenset[str]  # what goes with the number of something: "regr", "opca"
    counts: frozenset[tuple[str, str]]  # how many parts there are: ("3", "etap")


class _Cut(NamedTuple):
    """The number of a part, to be taken out of a source."""

    start: int
    end: int
    instead: str = ""
    called: frozenset[str] = frozenset()  # the "Lanches" that a list is of
    counts: frozenset[tuple[str, str]] = frozenset()
    word: str = ""  # what it comes with, as in "Regra 3"
    listed: bool = False  # in a list with one item per line, which may be a menu


@lru_cache(maxsize=4096)
def read_source(text: str) -> Source:
    """Tell the numbers that count the parts of a text from the facts in it."""
    numbers = frozenset(extract_numbers(text))
    text = _ESCAPE_RE.sub("", text)
    parts: set[str] = set()
    called: set[str] = set()
    counts: set[tuple[str, str]] = set()
    last: dict[str, int] = {}  # the highest number that comes with a word
    listed = False
    for find in (_items, _headings, _named_parts, _cited_parts):
        pieces: list[str] = []
        position = 0
        for cut in find(text):
            found = extract_numbers(text[cut.start : cut.end])
            parts.update(found)
            called |= cut.called
            counts |= cut.counts
            listed = listed or cut.listed
            for noun in _forms(cut.word) if cut.word else ():
                last[noun] = max(last.get(noun, 0), int(float(found[0])))
            pieces += [text[position : cut.start], cut.instead]
            position = cut.end
        text = "".join(pieces) + text[position:]
    counts.update((str(number), noun) for noun, number in last.items())
    counted, numbered = _words_beside_facts(text)
    return Source(
        text,
        # Without a number in "3\n200 g", 200 can be read: no number may come up like that.
        facts=numbers.intersection(extract_numbers(text)),
        parts=numbers.intersection(parts),
        called=frozenset(called.union(last, _CALLED - numbered if listed else ())),
        counts=frozenset(pair for pair in counts if pair[1] not in counted),
    )


def _forms(word: str) -> set[str]:
    """The stems of a word and of its plural."""
    word = normalize(word).rstrip(".")
    word = {"art": "artigo", "pag": "pagina", "§": "paragrafo", "§§": "paragrafo"}.get(word, word)
    plurals = [word + "s", word + "es"]
    plurals += [word[:-2] + "oes"] * word.endswith("ao") + [word[:-1] + "ns"] * word.endswith("m")
    plurals += [word[:-2] + "eis"] * word.endswith("el")
    return {stem(form) for form in (word, *plurals)}


def _words_beside_facts(text: str) -> tuple[set[str], set[str]]:
    """What the numbers of a text count ("2 convidados"), and what has one ("sala 7")."""
    counted: set[str] = set()
    numbered: set[str] = set()
    for match in NUMBER_RE.finditer(text):
        nth = _NTH_RE.match(text, match.end(1))
        after = _words_after(text, nth.end() if nth else match.end(1))
        if nth:
            numbered.update(stem(normalize(word)) for word in after[:1])
        else:
            counted.update(form for word in after for form in _forms(word))
        before = _WORD_BEFORE_RE.search(text, max(0, match.start() - 60), match.start())
        if before:
            numbered.add(stem(normalize(before[1])))
    return counted, numbered


def _items(text: str) -> list[_Cut]:
    """"3. ", "3) ", "3 - ", "3️⃣ " before an item or a section."""
    markers = [
        marker
        for marker in list_markers(text)
        # Not "(11) 4002-8922", nor the "Etapa 3." of "Etapa 3.2".
        if not _PHONE_RE.match(text, marker.start)
        and not _LEVEL_RE.match(text, marker.end - 1)
        and not (marker.style == "dash" and _is_day(text, marker.start))
    ]
    lists = series(markers, from_one=False)
    menus = _menus(lists, text)
    found: list[_Cut] = []
    for items in lists:
        first, last = items[0], items[-1]
        if first.typed or first.style in menus or _are_days(items, text):
            continue
        if first is last and not _opens_alone(first, text):
            continue
        nouns: set[str] = set()
        called: frozenset[str] = frozenset()
        if first.number == 1:  # else the line before is another item
            start = text.rfind("\n", 0, first.start) + 1 if first.line else first.start
            line = text[max(0, start - _LOOK_BACK) : start].rstrip().rpartition("\n")[2]
            line = _SENTENCE_RE.split(line)[-1].rstrip("*_ ")
            nouns.update(word for word in tokenize(line) if not measures(word))
            called = _named_by(line, nouns)
        # "PIZZAS DOCES" and the like may stand between them.
        listed = 2 * sum(_are_lines(pair, text) for pair in zip(items, items[1:])) >= len(items)
        words = nouns | _COUNTED | (_LISTED if listed else set())
        counts = frozenset((str(last.number), noun) for noun in words)
        found += [
            _Cut(m.start, m.end, m.bullet + m.bold, called, counts, listed=listed) for m in items
        ]
    return sorted(found)


def _named_by(title: str, nouns: set[str]) -> frozenset[str]:
    """What the items of a list may be called: "Lanches da casa", "Zonas de entrega:"."""
    if _POINT_RE.search(title.rstrip("*_ :")):
        return frozenset()
    if title.endswith(":"):  # only a plural, unlike "Cada aluno leva:"
        nouns = nouns.intersection(stem(word) for word in re.findall(r"\w+s\b", normalize(title)))
    return frozenset(nouns)


def _menus(lists: list[list[Marker]], text: str) -> set[str]:
    """The styles of numbers that do not count one by one: "1, 2, 9", "4 - Lápis, 2 - Livros"."""
    before: dict[str, Marker] = {}  # the last item of each style
    menus: set[str] = set()
    for items in lists:
        first, last = items[0], before.get(items[0].style)
        if not first.line:
            continue
        if last and first.number > 1 and _are_lines([last, first], text):
            if _is_short(items[-1], text):
                menus.add(first.style)
        before[first.style] = items[-1]
    return menus


def _are_days(items: list[Marker], text: str) -> bool:
    """"24 - Véspera de Natal" and "25 - Natal" on the next line."""
    opens_later = items[0].style == "dash" and items[0].number > 1 and len(items) > 1
    return opens_later and _are_lines(items, text) and all(_is_short(m, text) for m in items)


def _is_day(text: str, start: int) -> bool:
    """Whether a number that opens a line is a day: "7 - Independência" under "Setembro".

    Only other days, and the text right below each, may stand between them.
    """
    end = text.rfind("\n", 0, start) + 1
    below = False  # whether there is text that has to be that of a day
    for line in reversed(text[max(0, end - _MONTH_LOOK_BACK) : end].splitlines()):
        if _DAY_LINE_RE.match(line):
            below = False
        elif below and not line.strip():
            return False
        elif line.strip():
            if _MONTH_TITLE_RE.fullmatch(normalize(line)):
                return not below
            below = True
    return False


def _are_lines(items: Sequence[Marker], text: str) -> bool:
    """Whether each item is on the line after the one before."""
    return all(text.count("\n", a.end, b.start) == 1 for a, b in zip(items, items[1:]))


def _is_short(item: Marker, text: str) -> bool:
    line = _LINE_RE.match(text, item.end)
    return not line or len(line.group().split()) <= _SHORT


def _opens_alone(marker: Marker, text: str) -> bool:
    """Whether a number that no other continues is the number of a part."""
    if not marker.line:
        return marker.cut_off
    line_before = _LINE_GOES_ON_RE.search(text, max(0, marker.start - 80), marker.start)
    return not (line_before and normalize(line_before[1]) in _JOINS)


def _headings(text: str) -> list[_Cut]:
    """"3.1 Prazo", "3.1.2 Multa" and "3 PRAZOS", but not "4.90 Esfiha" or "3 Quartos"."""
    found: set[int] = set()
    listed: set[int] = set()  # one on each line: "5.1 - Login", "5.2 - Modo escuro"
    # The markers that _items has left are keys, days or facts.
    facts = {place for marker in list_markers(text) for place in range(marker.start, marker.end)}
    table = bool(_TABLE_RE.search(text))
    matches = [
        match
        for match in _HEADING_RE.finditer(text)
        if match.start("number") not in facts
        and not (table and "|" in (match["mark"] or ""))
        and not (match["mark"] and _is_day(text, match.start("number")))
        and _may_be_heading(match)
    ]
    levels = [[int(level) for level in match["number"].split(".")] for match in matches]
    for n, match in enumerate(matches):
        if len(levels[n]) > 2 or _stands_out(match):
            found.add(n)
    for n, (a, b) in enumerate(zip(levels, levels[1:])):
        pair = matches[n : n + 2]
        between = text[pair[0].end() : pair[1].start()]
        if between.count("\n") == 1:
            listed |= {n, n + 1}
        alone = any(match["alone"] is not None for match in pair)
        # Not "1 Hora" and "2 Horas" on the next line, nor the cells of a table.
        apart = "\n" in between.strip() and not alone
        if alone or all(match["mark"] for match in pair):
            apart = apart or len(between.split()) > _SHORT
        if b in _next_headings(a) and (len(a) + len(b) > 2 or apart):
            found |= {n, n + 1}
    for n in range(len(matches) - 2):
        if levels[n : n + 3] == [[1], [2], [3]] and all(m["mark"] for m in matches[n : n + 3]):
            found |= {n, n + 1, n + 2}
    last = max((levels[n][0] for n in found if len(levels[n]) == 1), default=0)
    counts = frozenset((str(last), noun) for noun in _COUNTED)
    return [
        _Cut(*matches[n].span("number"), counts=counts | _titled(matches[n]), listed=n in listed)
        for n in sorted(found)
    ]


def _titled(heading: re.Match[str]) -> frozenset[tuple[str, str]]:
    """"2 VAGAS" may be a quantity, so it backs "2 vagas", but not "2 dias"."""
    if "." in heading["number"]:
        return frozenset()
    nouns = _words_after(heading.string, heading.end("number"))[:1]
    return frozenset((str(int(heading["number"])), form) for noun in nouns for form in _forms(noun))


def _may_be_heading(match: re.Match[str]) -> bool:
    text, end = match.string, match.end("number")
    month = _MONTH_RE.match(text, end)
    if _is_measured(text, end) or (month and normalize(month[1]) in _MONTHS):
        return False
    # The cell of a table, and "3 - R$ 90".
    if "|" in match["before"] or (match["mark"] and _PRICE_RE.match(text, match.end())):
        return False
    if "." in match["number"] or match["mark"] or match["alone"] is not None:
        return True
    title = _TITLE_RE.match(text, match.end())
    if title is None:
        return False
    return normalize(title["title"]).partition(" ")[0] not in _COUNTABLE


def _stands_out(heading: re.Match[str]) -> bool:
    """Whether the title has a "#" before it, or is in capitals above a text."""
    title = _TITLE_RE.match(heading.string, heading.end())
    if not title or "#" in heading["before"]:
        return bool(title)
    return title["title"].isupper() and bool(_TEXT_BELOW_RE.match(heading.string, title.end()))


def _next_headings(level: list[int]) -> list[list[int]]:
    """What may come after 3.1: 3.1.1, 3.2 or 4, which may go straight on to 4.1."""
    following = [[*level[:n], level[n] + 1] for n in range(len(level))]
    return [[*level, 1], *following, *([*up, 1] for up in following[:-1])]


def _named_parts(text: str) -> list[_Cut]:
    """"Regra 1: ...", "Regra 2: ...", but not "Pacote 10: ...", "July 4: ..."."""
    found = [
        match
        for match in _NAMED_RE.finditer(text)
        if subject_words(match["word"]) and normalize(match["word"]) not in _BUY | _MONTHS
    ]
    numbers = {(normalize(match["word"]), int(match["number"])) for match in found}
    return [
        _Cut(*match.span("number"), word=match["word"])
        for match in found
        if any((normalize(match["word"]), int(match["number"]) + n) in numbers for n in (-1, 1))
    ]


def _cited_parts(text: str) -> list[_Cut]:
    """"Art. 3º", "3ª etapa", "cláusulas 3 e 4", "página 3 de 10", but not "3 itens 10%"."""
    found = [_Cut(*m.span("number"), word=m["word"]) for m in _NTH_PART_RE.finditer(text)]
    found += [_Cut(*m.span(n)) for m in _FOOTER_RE.finditer(text) for n in m.groupdict() if m[n]]
    for match in _PART_RE.finditer(text):
        number: re.Match[str] | None = match
        word = match["word"].rstrip(".")
        several = word[-1] in "sS§"
        if _is_measured(text, match.end()):
            continue
        # "cap. 15 passageiros", "state of the art. 3 floors"
        if word != match["word"] and _has_noun(text, match.end()):
            continue
        # "cap. 120" is the room for 120 people too.
        people = _PEOPLE if normalize(word) == "cap" else ()
        counts = frozenset((match["number"], person) for person in people)
        while number:
            found.append(_Cut(*number.span("number"), counts=counts, word=word))
            end = number.end()
            link = (_AND_RE if several else _OF_RE).match(text, end)
            number = link and _PART_NUMBER_RE.match(text, link.end())
            # "cláusulas 3 e 4", but not "itens 3, 5 dias após".
            if number and (_is_measured(text, number.end()) or _has_noun(text, number.end())):
                break
    return sorted(found)


# -- what a reply says ---------------------------------------------------


def numbers_to_check(claim: str, sources: Iterable[Source]) -> list[str]:
    """The numbers of a claim that have to be facts in the sources.

    That is all but the number of a part that the sources have ("conforme o item 3")
    and the number of parts ("são 3 etapas").
    """
    sources = list(sources)
    parts = frozenset().union(*(source.parts for source in sources))
    if not parts:
        return extract_numbers(claim)
    counts = frozenset().union(*(source.counts for source in sources))
    called = _CITED.union(*(source.called for source in sources))
    spans = [(part.start, part.end) for part in _cited_parts(claim)]
    spans += [(marker.start, marker.end) for marker in list_markers(claim) if marker.line]
    spans += [m.span("number") for m in _HEADING_RE.finditer(claim) if "." in m["number"]]
    cited = {place for start, end in spans for place in range(start, end)}
    found: list[str] = []
    end, refers = 0, False  # of the number before
    for match in NUMBER_RE.finditer(claim):
        number = canonical_number(match[1])
        if number is None:
            continue
        link = _AND_RE.fullmatch(claim, end, match.start())
        end = match.end(1)
        if match[2]:
            found.append(number + "%")
            refers = False
            continue
        refers = match.start(1) in cited or (
            match.start() == match.start(1)  # not "R$ 3"
            and not _is_measured(claim, end)
            and (
                bool(link and refers and not _has_noun(claim, end))
                or _is_called(claim, match.start(1), end, called)
            )
        )
        if refers and number in parts:
            continue
        if any((number, stem(normalize(word))) in counts for word in _words_after(claim, end)):
            continue
        found.append(number)
    return found


def _is_called(text: str, start: int, end: int, called: frozenset[str]) -> bool:
    """Whether a number is what something is called: "regra 3", "3º andar", "a 3 é para"."""
    nth = _NTH_RE.match(text, end)
    if nth:
        end = nth.end()
        after = _words_after(text, end)
        if after:
            return stem(normalize(after[0])) in called
    before = _WORD_BEFORE_RE.search(text, max(0, start - 60), start)
    names = called.intersection(_forms(before[1])) if before else set()
    if not names <= _TYPED:
        return True
    if _has_noun(text, end):
        return False
    if names:
        return True
    if _THE_RE.search(text, max(0, start - 20), start) or (not start and _FOR_RE.match(text, end)):
        return True
    # "O ramal do agendamento é 22"
    subject = text[max(0, start - _LOOK_BACK) : start]
    if not _IS_RE.search(subject) or _HOW_MANY_RE.search(subject):
        return False
    return not called.isdisjoint(tokenize(subject))


def _is_measured(text: str, end: int) -> bool:
    """Whether a unit follows a number: "3x", "3 dias", "3 business days"."""
    return bool(_UNIT_RE.match(text, end)) or any(map(measures, _words_after(text, end)[:2]))


def _has_noun(text: str, end: int) -> bool:
    """Whether a number counts what follows it: "3 lojas", but not "3 Vermelha"."""
    return any(word.islower() for word in _words_after(text, end)[:1])


def _words_after(text: str, end: int) -> list[str]:
    """Up to three words that follow, as far as a word like "de" or "para"."""
    in_words = _IN_WORDS_RE.match(text, end)
    match = _WORDS_AFTER_RE.match(text, in_words.end() if in_words else end)
    words: list[str] = []
    for word in re.findall(r"[^\W\d_]+", match.group()) if match else ():
        if normalize(word) in STOPWORDS:
            break
        words.append(word)
    return words
